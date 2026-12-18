#!/usr/bin/env python3
"""Matched FP32, static PTQ, and QAT movement-policy experiments.

This module is installed outside ``dreamnav``.  It never changes the running
study's source, checkpoints, normalization, or selection rule.  QAT minimizes
the four-action MSE against the frozen FP32 teacher on training observations;
it is not an additional reinforcement-learning experiment.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import shutil
import socket
import sys
import tempfile
import time
import traceback

import numpy as np
import torch
from torch import nn


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dreamnav_finish.protocol import ARMS, DEFAULTS, PROTOCOL, VARIANT


FORMAT = "dreamnav-static-policy-w8a8-v1"
LAYERS = ((44, 256), (256, 256), (256, 4))


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def _atomic(path, writer, binary=False):
    """Ordinary POSIX rename; no unsupported renameat2 flags on shared storage."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb" if binary else "w") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    _atomic(path, lambda f: f.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"))


def save_torch(path, value):
    _atomic(path, lambda f: torch.save(value, f), binary=True)


def save_npz(path, **arrays):
    _atomic(path, lambda f: np.savez_compressed(f, **arrays), binary=True)


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty result table.")
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _atomic(path, write)


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_record(path):
    path = Path(path)
    return {"sha256": sha256(path), "bytes": path.stat().st_size}


def verify_record(path, record):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or file_record(path) != record:
        raise ValueError("Saved artifact is missing or changed: " + str(path))


def runtime():
    cpu = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": str(np.__version__), "hostname": socket.gethostname(),
            "cpu": cpu, "machine": platform.machine(), "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(), "device": "cpu",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID")}


def select_engine(requested=None):
    supported = set(torch.backends.quantized.supported_engines)
    choices = [requested] if requested else ["x86", "fbgemm", "qnnpack", "onednn"]
    for engine in choices:
        if engine in supported and engine != "none":
            torch.backends.quantized.engine = engine
            return engine
    raise RuntimeError("No supported static INT8 backend: requested={!r}, available={!r}".format(
        requested, sorted(supported)))


def _normalization(mean, std, clip):
    mean, std = [torch.as_tensor(x, dtype=torch.float32).detach().cpu().clone() for x in (mean, std)]
    clip = float(clip)
    if (mean.shape != (44,) or std.shape != (44,) or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all() or not (std > 0).all()
            or not math.isfinite(clip) or clip <= 0):
        raise ValueError("Invalid frozen observation normalization.")
    return mean, std, clip


class LinearIsland(nn.Module):
    """Quantize each linear operator, retaining original floating-point Tanh."""
    def __init__(self, linear):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.linear = copy.deepcopy(linear)
        self.dequant = torch.ao.quantization.DeQuantStub()
        self.activation = nn.Tanh()
        self.activation.qconfig = None

    def forward(self, x):
        return self.activation(self.dequant(self.linear(self.quant(x))))


class StaticActor(nn.Module):
    def __init__(self, policy=None):
        super().__init__()
        if policy is None:
            linears = [nn.Linear(a, b) for a, b in LAYERS]
        else:
            seq = list(policy.net.children())
            if len(seq) != 6 or any(type(seq[i]) is not nn.Tanh for i in (1, 3, 5)):
                raise ValueError("Expected the original three-Linear, three-Tanh movement policy.")
            linears = [seq[i] for i in (0, 2, 4)]
            if any(type(layer) is not nn.Linear or (layer.in_features, layer.out_features) != dims
                   for layer, dims in zip(linears, LAYERS)):
                raise ValueError("Unexpected actor architecture; conversion was not attempted.")
            if any(p.device.type != "cpu" for p in policy.parameters()):
                raise ValueError("Static quantization requires a CPU actor copy.")
        self.blocks = nn.ModuleList([LinearIsland(layer) for layer in linears])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def prepare_actor(policy, engine, qat=False):
    select_engine(engine)
    actor = StaticActor(policy)
    actor.qconfig = (torch.ao.quantization.get_default_qat_qconfig(engine) if qat else
                     torch.ao.quantization.get_default_qconfig(engine))
    for block in actor.blocks:
        block.activation.qconfig = None
    if qat:
        actor.train().requires_grad_(True)
        return torch.ao.quantization.prepare_qat(actor, inplace=True)
    actor.eval()
    return torch.ao.quantization.prepare(actor, inplace=True)


def calibrate(actor, observations, batch=256):
    if observations.ndim != 2 or observations.shape[1] != 44 or not len(observations):
        raise ValueError("Calibration observations must have nonempty shape [N,44].")
    if not torch.isfinite(observations).all():
        raise ValueError("Calibration observations contain nonfinite values.")
    with torch.no_grad():
        for start in range(0, len(observations), batch):
            actor(observations[start:start + batch])


def check_static_execution(actor, probes):
    """Inspect both the module types and actual quantized operator I/O."""
    layers = [block.linear for block in actor.blocks]
    if any(type(layer) is not torch.ao.nn.quantized.Linear for layer in layers):
        raise ValueError("Expected converted static Linear kernels, not fake or dynamic quantization.")
    if any(layer.weight().dtype != torch.qint8 for layer in layers):
        raise ValueError("All three static Linear weights must be qint8.")
    seen = []
    handles = []
    def hook(module, arguments, result):
        incoming = arguments[0]
        if (not incoming.is_quantized or incoming.dtype != torch.quint8
                or not result.is_quantized or result.dtype != torch.quint8):
            raise ValueError("Static Linear did not execute on quantized activations.")
        seen.append({"input_dtype": str(incoming.dtype), "output_dtype": str(result.dtype),
                     "weight_dtype": str(module.weight().dtype), "type": type(module).__module__ + "." + type(module).__name__})
    try:
        handles = [layer.register_forward_hook(hook) for layer in layers]
        with torch.inference_mode():
            output = actor(probes)
        if len(seen) != 3 or not torch.isfinite(output).all() or (output.abs() > 1.000001).any():
            raise ValueError("Invalid output or incomplete static execution trace.")
    finally:
        for handle in handles:
            handle.remove()
    return {"static_linear_layers": 3, "weight_bits": 8, "activation_storage_bits": 8,
            "fp32_nonlinearity": "Tanh", "execution_trace": seen,
            "note": "Three W8A8 Linear islands; quantize/dequantize boundaries and Tanh are included in timings."}


def save_static(path, actor, mean, std, clip, engine, arm, source_sha256):
    if arm not in ("static_ptq", "qat_int8"):
        raise ValueError("Unexpected static policy arm.")
    mean, std, clip = _normalization(mean, std, clip)
    layers = []
    for block in actor.blocks:
        if type(block.linear) is not torch.ao.nn.quantized.Linear:
            raise ValueError("Only converted static models can be saved.")
        layers.append({"weight": block.linear.weight(), "bias": block.linear.bias(),
                       "output_scale": float(block.linear.scale), "output_zero_point": int(block.linear.zero_point),
                       "input_scale": float(block.quant.scale.item()),
                       "input_zero_point": int(block.quant.zero_point.item())})
    payload = {"format": FORMAT, "arm": arm, "engine": engine, "torch": str(torch.__version__),
               "layers": layers, "mean": mean, "std": std, "clip": clip,
               "source_sha256": source_sha256, "precision_note": "Static INT8 Linear operations; FP32 Tanh."}
    save_torch(path, payload)


def load_static(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload.get("format") != FORMAT or payload.get("arm") not in ("static_ptq", "qat_int8")
            or len(payload.get("layers", [])) != 3):
        raise ValueError("Unknown or incomplete static actor checkpoint.")
    select_engine(payload["engine"])
    actor = StaticActor()
    for block, dims, item in zip(actor.blocks, LAYERS, payload["layers"]):
        weight, bias = item["weight"], item["bias"]
        if weight.dtype != torch.qint8 or tuple(weight.shape) != (dims[1], dims[0]):
            raise ValueError("INT8 weight shape or dtype mismatch.")
        if bias is None or bias.shape != (dims[1],) or not torch.isfinite(bias).all():
            raise ValueError("INT8 bias shape or values are invalid.")
        for key in ("input_scale", "output_scale"):
            if not math.isfinite(item[key]) or item[key] <= 0:
                raise ValueError("Invalid static quantizer scale.")
        for key in ("input_zero_point", "output_zero_point"):
            if type(item[key]) is not int or not 0 <= item[key] <= 255:
                raise ValueError("Invalid unsigned activation zero point.")
        block.quant = torch.ao.nn.quantized.Quantize(item["input_scale"], item["input_zero_point"], torch.quint8)
        block.linear = torch.ao.nn.quantized.Linear(*dims, bias_=True, dtype=torch.qint8)
        block.linear.set_weight_bias(weight, bias)
        block.linear.scale, block.linear.zero_point = item["output_scale"], item["output_zero_point"]
        block.dequant = torch.ao.nn.quantized.DeQuantize()
    mean, std, clip = _normalization(payload["mean"], payload["std"], payload["clip"])
    return actor.eval(), mean, std, clip


def normalized(raw, mean, std, clip):
    return ((torch.as_tensor(raw, dtype=torch.float32) - mean) / std).clamp(-clip, clip)


def _load_arm(path, arm):
    if arm == "fp32":
        from dreamnav.policy import load_policy
        policy, mean, std, clip = load_policy(path, "cpu")
        mean, std, clip = _normalization(mean, std, clip)
        return policy.eval(), mean, std, clip
    return load_static(path)


def qat_train(teacher, calibration, train_x, diagnostic_x, engine, settings, state_dir,
              identity, seed, progress=None):
    """Fake-quantized action distillation, checkpointing optimizer and sampler."""
    call_started, prior_active_seconds = time.perf_counter(), 0.0
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "qat_state.pt"
    student = prepare_actor(teacher, engine, qat=True)
    optimizer = torch.optim.Adam(student.parameters(), lr=settings["qat_lr"])
    sampler = torch.Generator().manual_seed(settings["sample_seed"] + 1000 + int(seed))
    teacher.eval().requires_grad_(False)
    with torch.no_grad():
        teacher_y = teacher(train_x).detach()
        diagnostic_y = teacher(diagnostic_x).detach()
    if not torch.isfinite(teacher_y).all():
        raise ValueError("The FP32 teacher returned nonfinite training actions.")
    start, elapsed, calibration_seconds, trace = 0, 0.0, 0.0, []
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("identity") != identity or saved.get("settings") != settings:
            raise ValueError("QAT recovery identity/settings changed; prior evidence was preserved.")
        student.load_state_dict(saved["student"])
        optimizer.load_state_dict(saved["optimizer"])
        sampler.set_state(saved["sampler"])
        start, elapsed = int(saved["iteration"]), float(saved["optimization_seconds"])
        calibration_seconds, trace = float(saved["initial_calibration_seconds"]), saved["trace"]
        prior_active_seconds = float(saved.get("recorded_active_seconds", 0.0))
        if not 0 <= start <= settings["qat_updates"]:
            raise ValueError("QAT recovery iteration is outside its prescribed budget.")
        if len(trace) != start or any(row["update"] != i for i, row in enumerate(trace, 1)):
            raise ValueError("QAT recovery trace does not match its saved iteration.")
        print(f"QAT seed {seed}: resuming saved update {start}/{settings['qat_updates']}", flush=True)
    else:
        begin = time.perf_counter()
        student.apply(torch.ao.quantization.disable_fake_quant)
        calibrate(student, calibration, settings["qat_batch"])
        student.apply(torch.ao.quantization.enable_fake_quant)
        calibration_seconds = time.perf_counter() - begin
    if progress:
        progress(int(seed), start)
    tick = time.perf_counter()
    last_loss = None
    for step in range(start + 1, settings["qat_updates"] + 1):
        if step > settings["qat_freeze_observers_at"]:
            student.apply(torch.ao.quantization.disable_observer)
        indices = torch.randint(len(train_x), (settings["qat_batch"],), generator=sampler)
        prediction = student(train_x[indices])
        loss = torch.nn.functional.mse_loss(prediction, teacher_y[indices])
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite QAT loss; last valid checkpoint preserved.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), settings["qat_clip_grad_norm"])
        if not torch.isfinite(grad_norm):
            raise FloatingPointError("Nonfinite QAT gradient; no optimizer step applied.")
        optimizer.step()
        last_loss = float(loss.detach())
        trace.append({"update": step, "action_mse": last_loss, "gradient_norm_before_clip": float(grad_norm),
                      "observers_enabled": step <= settings["qat_freeze_observers_at"]})
        if step % settings["qat_checkpoint_every"] == 0 or step == settings["qat_updates"]:
            elapsed += time.perf_counter() - tick
            save_torch(path, {"identity": identity, "settings": settings, "iteration": step,
                             "student": student.state_dict(), "optimizer": optimizer.state_dict(),
                             "sampler": sampler.get_state(), "optimization_seconds": elapsed,
                             "initial_calibration_seconds": calibration_seconds, "trace": trace,
                             "recorded_active_seconds": prior_active_seconds + time.perf_counter() - call_started})
            write_csv(state_dir / "qat_training.csv", trace)
            if progress:
                progress(int(seed), step)
            print(f"QAT seed {seed}: update {step}/{settings['qat_updates']}; action MSE={last_loss:.8g}", flush=True)
            tick = time.perf_counter()
    if trace:
        # Repair a termination between the atomic recovery-state and CSV writes.
        write_csv(state_dir / "qat_training.csv", trace)
    student.eval().apply(torch.ao.quantization.disable_observer)
    with torch.no_grad():
        diagnostic_mse = float(torch.nn.functional.mse_loss(student(diagnostic_x), diagnostic_y))
    if not math.isfinite(diagnostic_mse):
        raise FloatingPointError("QAT diagnostic output is nonfinite.")
    begin = time.perf_counter()
    converted = torch.ao.quantization.convert(student, inplace=False).eval()
    conversion_seconds = time.perf_counter() - begin
    return converted, {"updates": settings["qat_updates"], "batch": settings["qat_batch"],
                       "initial_calibration_seconds": calibration_seconds,
                       "optimization_seconds": elapsed, "conversion_seconds": conversion_seconds,
                       "recorded_active_seconds": prior_active_seconds + time.perf_counter() - call_started,
                       "timing_note": "Recorded active time includes model preparation, teacher targets, fitting, recovery I/O and conversion through committed recovery points. Work lost after an unsaved interruption and queue time are excluded; scheduler accounting records charged job time.",
                       "last_minibatch_action_mse": trace[-1]["action_mse"] if trace else last_loss,
                       "diagnostic_action_mse_fake_quantized": diagnostic_mse,
                       "nonzero_gradient_updates": sum(r["gradient_norm_before_clip"] > 0 for r in trace),
                       "objective": "MSE of four action outputs against frozen FP32 teacher; training observations only",
                       "selection": "Fixed final QAT update; no calibration, diagnostic, or evaluation score selects the checkpoint."}


def _input_arrays(windows, settings):
    counts = [settings[x] for x in ("calibration_samples", "qat_samples", "diagnostic_samples")]
    starts = np.asarray(windows.starts, dtype=np.int64)
    if len(starts) < sum(counts) or len(np.unique(starts)) != len(starts):
        raise ValueError("Not enough distinct eligible training observations for the fixed disjoint sample groups.")
    if np.any(np.asarray(windows.layout_id) < 0) or np.any(np.asarray(windows.layout_id) >= 1000000):
        raise ValueError("Calibration/QAT cache contains a non-training course ID.")
    chosen = np.random.default_rng(settings["sample_seed"]).choice(starts, sum(counts), replace=False)
    raw = np.asarray(windows.fed[chosen], dtype=np.float32)
    if raw.shape != (sum(counts), 44) or not np.isfinite(raw).all():
        raise ValueError("Selected training observations are nonfinite or malformed.")
    return {"raw_observations": raw, "flat_index": chosen,
            "group": np.repeat(np.arange(3, dtype=np.int8), counts),
            "layout_id": np.asarray(windows.layout_id[chosen], dtype=np.int64),
            "episode": np.asarray(windows.episode[chosen], dtype=np.int64),
            "step": np.asarray(windows.step[chosen], dtype=np.int64)}


def prepare_inputs(project, output, frozen, settings, integration_test=False):
    from dreamnav.bptt_study import data_identity
    from dreamnav.training_cache import load_windows
    data = [project / "data/flights-challenge/train", project / "data/mpc-train-challenge/train"]
    data_hash, source_rows = data_identity(data)
    if not integration_test and data_hash != frozen["shared_config"]["data_sha256"]:
        raise ValueError("Calibration/QAT training data differs from the matched training study.")
    cache = project / "workflow/cache/start_windows.pt"
    info = read_json(cache.with_suffix(".json"))
    identity = {"data_sha256": data_hash, "cache_sha256": info["cache_sha256"],
                "preprocessing_sha256": info["preprocessing_sha256"],
                "counts": {k: settings[k] for k in ("calibration_samples", "qat_samples", "diagnostic_samples")},
                "sample_seed": settings["sample_seed"], "training_directories": [str(p) for p in data]}
    target, manifest = output / "training_inputs.npz", output / "training_inputs.json"
    if manifest.exists():
        saved = read_json(manifest)
        if saved["identity"] != identity:
            raise ValueError("Training input identity changed; cached input subset was preserved.")
        verify_record(target, saved["artifact"])
        verify_record(output / "training_input_indices.csv", saved["indices_csv"])
        # Revalidate source cache even when the selected subset has already been committed.
        if sha256(cache) != info["cache_sha256"]:
            raise ValueError("Prepared training cache changed.")
        with np.load(target, allow_pickle=False) as archive:
            arrays = {k: archive[k].copy() for k in archive.files}
        return arrays, saved
    windows = load_windows(cache, data, expected_data_hash=data_hash)
    arrays = _input_arrays(windows, settings)
    save_npz(target, **arrays)
    saved = {"identity": identity, "artifact": file_record(target),
             "source_episodes": source_rows,
             "groups": {"0": "PTQ calibration and QAT initialization", "1": "QAT teacher-action fitting",
                        "2": "diagnostic/timing training observations, never checkpoint selection"},
             "protocol": "Distinct sampled rows; no validation/confirmation/quantization-flight observation used for fitting."}
    sample_rows = [{"group": int(arrays["group"][i]), "flat_index": int(arrays["flat_index"][i]),
                    "episode": int(arrays["episode"][i]), "step": int(arrays["step"][i]),
                    "layout_id": int(arrays["layout_id"][i])} for i in range(len(arrays["group"]))]
    write_csv(output / "training_input_indices.csv", sample_rows)
    saved["indices_csv"] = file_record(output / "training_input_indices.csv")
    write_json(manifest, saved)
    return arrays, saved


def validate_courses(project, frozen, settings, training_ids):
    start, count = settings["course_start"], settings["courses"]
    courses = list(range(start, start + count))
    if not 1000000 <= start < start + count <= 2000000:
        raise ValueError("Quantization evaluation courses must use absolute validation-block IDs.")
    prohibited = set(training_ids) | set(frozen["development_spec"]["layout_ids"]) | set(frozen["final_spec"]["layout_ids"])
    prohibited.update(range(1430000, 1430050))
    prohibited.update(range(1440000, 1440150))
    prohibited.update(range(1450000, 1450050))
    prohibited.update(range(1431000, 1431005))
    if prohibited.intersection(courses):
        raise ValueError("Fresh PTQ/QAT courses overlap training or previous experiment ranges.")
    for item in read_json(project / "data/planned-ranges.json"):
        if "challenge" in item["scenarios"] and start <= item["last"] and item["first"] < start + count:
            raise ValueError("Quantization course range overlaps the project ledger: " + item["name"])
    # Respect any earlier dynamic policy experiment that ran a custom range.
    for candidate in (project / "runs/policy-quantization").glob("*/spec.json"):
        used = read_json(candidate).get("courses", {}).get("layout_ids", [])
        if set(courses).intersection(used):
            raise ValueError("Course range already used by " + str(candidate))
    return courses


def export_seed(selection, output, inputs, settings, engine, spec_hash, progress):
    from dreamnav.policy import load_policy
    seed = int(selection["seed"])
    source = Path(selection["checkpoint"])
    root = output / "policies" / f"seed{seed}"
    root.mkdir(parents=True, exist_ok=True)
    paths = {arm: root / arm / "policy.pt" for arm in ARMS}
    info_path = root / "model_info.json"
    if info_path.exists():
        info = read_json(info_path)
        if info["spec_sha256"] != spec_hash or info["source_sha256"] != sha256(source):
            raise ValueError("Previously exported policies belong to different source/settings.")
        for arm in ARMS:
            verify_record(paths[arm], info["artifacts"][arm])
            if sha256(paths[arm].parent / "training.json") != info["training_metadata_sha256"]:
                raise ValueError("Copied training metadata changed after export.")
        progress(seed, settings["qat_updates"])
        return paths, info
    if sha256(source) != selection["policy_sha256"]:
        raise ValueError("Selected source checkpoint changed.")
    fp32, mean, std, clip = load_policy(source, "cpu")
    mean, std, clip = _normalization(mean, std, clip)
    x = normalized(inputs["raw_observations"], mean, std, clip)
    calibration, training, diagnostic = [x[torch.as_tensor(inputs["group"] == i)] for i in range(3)]
    for arm, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source.parent / "training.json", path.parent / "training.json")
    # Atomic byte-for-byte baseline copy; it is never retrained or reserialized.
    _atomic(paths["fp32"], lambda f: f.write(source.read_bytes()), binary=True)
    if sha256(paths["fp32"]) != selection["policy_sha256"]:
        raise ValueError("FP32 export is not byte-identical to the chosen actor.")
    tick = time.perf_counter()
    ptq = prepare_actor(fp32, engine, qat=False)
    prepared_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    calibrate(ptq, calibration, settings["qat_batch"])
    calibration_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    ptq = torch.ao.quantization.convert(ptq, inplace=False).eval()
    conversion_seconds = time.perf_counter() - tick
    save_static(paths["static_ptq"], ptq, mean, std, clip, engine, "static_ptq", selection["policy_sha256"])
    qat_identity = {"spec_sha256": spec_hash, "source_sha256": selection["policy_sha256"],
                    "training_input_sha256": sha256(output / "training_inputs.npz"), "seed": seed,
                    "engine": engine, "torch": str(torch.__version__)}
    qat, qat_cost = qat_train(fp32, calibration, training, diagnostic, engine, settings,
                              root / "qat_work", qat_identity, seed, progress)
    save_static(paths["qat_int8"], qat, mean, std, clip, engine, "qat_int8", selection["policy_sha256"])
    validations = {}
    for arm, converted in (("static_ptq", ptq), ("qat_int8", qat)):
        reloaded, rm, rs, rc = load_static(paths[arm])
        if not torch.equal(mean, rm) or not torch.equal(std, rs) or clip != rc:
            raise ValueError("Observation normalization changed during quantization.")
        probes = diagnostic[:min(128, len(diagnostic))]
        with torch.inference_mode():
            if not torch.equal(converted(probes), reloaded(probes)):
                raise ValueError("Converted INT8 model changed outputs after safe reload.")
            drift = (reloaded(diagnostic) - fp32(diagnostic)).abs()
        validations[arm] = {**check_static_execution(reloaded, probes), "safe_reload_exact": True,
                            "normalization_unchanged": True,
                            "training_diagnostic_action_mae": float(drift.mean()),
                            "training_diagnostic_action_max_error": float(drift.max())}
    if sha256(source) != selection["policy_sha256"]:
        raise ValueError("Source policy changed while copies were being prepared.")
    info = {"seed": seed, "spec_sha256": spec_hash, "source_sha256": selection["policy_sha256"],
            "selected_update": selection["selected_update"], "engine": engine,
            "artifacts": {arm: file_record(path) for arm, path in paths.items()}, "validation": validations,
            "training_metadata_sha256": sha256(source.parent / "training.json"),
            "static_ptq_cost": {"preparation_seconds": prepared_seconds,
                                "calibration_seconds": calibration_seconds,
                                "conversion_seconds": conversion_seconds, "optimizer_updates": 0},
            "qat_cost": qat_cost, "runtime": runtime()}
    write_json(info_path, info)
    return paths, info


@torch.inference_mode()
def benchmark(paths, inputs, settings):
    policies = {arm: _load_arm(path, arm) for arm, path in paths.items()}
    mean, std, clip = policies["fp32"][1:]
    raw = inputs["raw_observations"][inputs["group"] == 2]
    probes = normalized(raw, mean, std, clip)
    if any(not torch.equal(m, mean) or not torch.equal(s, std) or c != clip
           for _, m, s, c in policies.values()):
        raise ValueError("Benchmark normalization differs between arms.")
    samples, summary = [], []
    orders = tuple(itertools.permutations(ARMS))
    for batch in (1, 128):
        if batch > len(probes):
            continue
        x = probes[:batch].contiguous()
        for model, _, _, _ in policies.values():
            for _ in range(settings["benchmark_warmup"]):
                model(x)
        timings = {arm: [] for arm in ARMS}
        for repeat in range(settings["benchmark_repeats"]):
            for position, arm in enumerate(orders[repeat % len(orders)]):
                tick = time.perf_counter_ns()
                y = policies[arm][0](x)
                duration = (time.perf_counter_ns() - tick) / 1e6
                if not torch.isfinite(y).all():
                    raise FloatingPointError("Nonfinite inference output during timing.")
                timings[arm].append(duration)
                samples.append({"batch": batch, "repeat": repeat, "position": position,
                                "arm": arm, "milliseconds": duration})
        for arm in ARMS:
            summary.append({"batch": batch, "arm": arm, "repeats": len(timings[arm]),
                            "median_ms": float(np.median(timings[arm])),
                            "p95_ms": float(np.quantile(timings[arm], .95)),
                            "mean_ms": float(np.mean(timings[arm]))})
    return {"runtime": runtime(), "rows": summary, "raw_samples": samples,
            "definition": "Forward call on fixed normalized training-diagnostic inputs; conversion boundaries and Tanh included. Batch 1 is primary. Normalization/route selection measured separately in flight decision times.",
            "warmup_calls_per_model_per_batch": settings["benchmark_warmup"],
            "order": "Cycle through all six arm permutations."}


def fly_policy(source, exported, arm, config, course):
    """Original environment/controller semantics, with raw decision timings."""
    from dreamnav.env import DreamNavEnv
    from dreamnav.goal_progress import goal_progress
    from dreamnav.route_subgoals import SubgoalPolicyController
    env = DreamNavEnv(config)
    controller = None
    try:
        # The original constructor validates training.json and unchanged config.
        controller = SubgoalPolicyController("policy+subgoal", config, source, seed=course)
        controller.policy, controller.mean, controller.std, controller.clip = _load_arm(exported, arm)
        obs, info = env.reset(seed=course)
        controller.reset()
        latencies, actions = [], []
        total_reward = 0.0
        terminated = truncated = False
        for _ in range(config.max_steps):
            tick = time.perf_counter_ns()
            controller.set_context(env, info)
            action = controller.act(obs)
            latencies.append((time.perf_counter_ns() - tick) / 1e6)
            if np.asarray(action).shape != (4,) or not np.isfinite(action).all():
                raise FloatingPointError("Controller returned an invalid movement action.")
            actions.append(np.array(action, dtype=np.float32, copy=True))
            next_obs, reward, terminated, truncated, info = env.step(action)
            controller.update(obs, action, info)
            obs = next_obs
            total_reward += float(reward)
            if terminated or truncated:
                break
        if not (terminated or truncated):
            raise RuntimeError("Simulator did not report termination or truncation at its step limit.")
        trajectory = np.asarray(env.trajectory, dtype=np.float64)
        row = {"layout_id": int(course), "arm": arm, "success": bool(info["is_success"]),
               "collision": bool(info["collision"]), "timeout": bool(truncated),
               "waypoints_reached": int(info["waypoints_reached"]),
               "gp": float(goal_progress(env.start, env.goals, trajectory, radius=config.goal_radius)),
               "return": total_reward, "path_length_m": float(info["path_length"]),
               "duration_s": float(info["elapsed_seconds"]), "decisions": len(latencies),
               "latency_mean_ms": float(np.mean(latencies)),
               "latency_p95_ms": float(np.quantile(latencies, .95)),
               "deadline_miss_fraction": float(np.mean(np.asarray(latencies) > 1000 / config.navigation_hz))}
        validate_row(row)
        arrays = {"trajectory": trajectory, "decision_ms": np.asarray(latencies, dtype=np.float64),
                  "actions": np.asarray(actions, dtype=np.float32)}
        return row, arrays
    finally:
        if controller is not None:
            controller.close()
        env.close()


def validate_row(row):
    for key in ("return", "gp", "path_length_m", "duration_s", "latency_mean_ms", "latency_p95_ms",
                "deadline_miss_fraction"):
        if not math.isfinite(float(row[key])):
            raise ValueError("Nonfinite flight result: " + key)
    if (not 0 <= row["gp"] <= 1.000001 or row["decisions"] < 1
            or not 0 <= row["deadline_miss_fraction"] <= 1):
        raise ValueError("Invalid goal progress, decision count, or missed-deadline fraction.")
    if row["success"] and (row["collision"] or row["timeout"]):
        raise ValueError("Contradictory success/collision/timeout result.")


def _validate_triplet(record, data_path, seed, course, spec_hash, model_hashes):
    if (record.get("complete") is not True or record.get("spec_sha256") != spec_hash
            or record.get("seed") != seed or record.get("course") != course
            or record.get("model_sha256") != model_hashes):
        raise ValueError("Saved flight triplet identity is inconsistent.")
    verify_record(data_path, record["raw_data"])
    rows = record["rows"]
    if len(rows) != 3 or {r["arm"] for r in rows} != set(ARMS):
        raise ValueError("Matched course must include exactly FP32, static PTQ and QAT.")
    for row in rows:
        if row["seed"] != seed or row["layout_id"] != course:
            raise ValueError("Incorrect seed/course in saved flight record.")
        validate_row(row)
    return rows


def evaluate_triplet(selection, paths, config, course, order, output, spec_hash):
    seed = int(selection["seed"])
    key = f"seed{seed}_course{course}"
    directory = output / "flights"
    directory.mkdir(exist_ok=True)
    marker, data_path = directory / (key + ".json"), directory / (key + ".npz")
    model_hashes = {arm: sha256(path) for arm, path in paths.items()}
    if marker.exists():
        return _validate_triplet(read_json(marker), data_path, seed, course, spec_hash, model_hashes)
    attempt = output / "attempts" / (key + "-" + str(time.time_ns()))
    attempt.mkdir(parents=True, exist_ok=False)
    rows, arrays = [], {}
    for arm in order:
        print(f"Flight seed={seed} course={course} arm={arm}", flush=True)
        row, raw = fly_policy(selection["checkpoint"], paths[arm], arm, config, course)
        row["seed"] = seed
        row["order_position"] = len(rows)
        row["triplet"] = key
        rows.append(row)
        arrays.update({arm + "_" + k: v for k, v in raw.items()})
        # Durable partial evidence; only a complete matched triplet enters analysis.
        save_npz(attempt / (arm + ".npz"), **raw)
        write_json(attempt / (arm + ".json"), row)
        print(f"  success={row['success']} collision={row['collision']} timeout={row['timeout']} gp={row['gp']:.4f}", flush=True)
    if model_hashes != {arm: sha256(path) for arm, path in paths.items()}:
        raise ValueError("Exported model bytes changed during matched flight evaluation.")
    save_npz(data_path, **arrays)
    record = {"complete": True, "seed": seed, "course": course, "spec_sha256": spec_hash,
              "order": list(order), "runtime": runtime(), "rows": rows, "model_sha256": model_hashes,
              "raw_data": file_record(data_path), "committed_utc": utcnow()}
    write_json(marker, record)
    # Complete raw triplets are retained above; partial/failed attempts remain for audit.
    try:
        shutil.rmtree(attempt)
    except OSError:
        # A cleanup problem must not turn a committed, verified triplet into a failure.
        pass
    return _validate_triplet(record, data_path, seed, course, spec_hash, model_hashes)


def aggregate(rows, seeds, courses):
    from dreamnav.bptt_study_eval import paired_course_stats
    expected = {(s, c, a) for s in seeds for c in courses for a in ARMS}
    records = {}
    for row in rows:
        key = (row["seed"], row["layout_id"], row["arm"])
        if key not in expected or key in records:
            raise ValueError("Duplicate or unexpected seed/course/arm result.")
        validate_row(row)
        records[key] = row
    if set(records) != expected:
        raise ValueError("Cannot summarize incomplete matched quantization flights.")
    metrics = ("success", "collision", "timeout", "gp", "return", "latency_mean_ms", "latency_p95_ms",
               "deadline_miss_fraction", "path_length_m", "duration_s")
    summaries, per_seed = {}, []
    for arm in ARMS:
        subset = [r for k, r in records.items() if k[2] == arm]
        summaries[arm] = {"flights": len(subset),
                          "successes": sum(r["success"] for r in subset),
                          "collisions": sum(r["collision"] for r in subset),
                          "timeouts": sum(r["timeout"] for r in subset),
                          **{metric: float(np.mean([float(r[metric]) for r in subset])) for metric in metrics}}
        for seed in seeds:
            group = [records[seed, c, arm] for c in courses]
            per_seed.append({"seed": seed, "arm": arm,
                             **{metric: float(np.mean([float(r[metric]) for r in group])) for metric in metrics}})
    contrasts = {}
    for a, b in (("static_ptq", "fp32"), ("qat_int8", "fp32"), ("qat_int8", "static_ptq")):
        contrasts[a + "_minus_" + b] = {}
        for metric in metrics:
            means = {arm: {c: float(np.mean([float(records[s, c, arm][metric]) for s in seeds]))
                           for c in courses} for arm in (a, b)}
            contrasts[a + "_minus_" + b][metric] = paired_course_stats(means[a], means[b])
    return {"arms": summaries, "per_seed": per_seed, "paired_contrasts": contrasts,
            "course_count": len(courses), "training_seeds": seeds,
            "uncertainty": "Paired bootstrap resamples courses after averaging training seeds; it does not estimate all possible training-seed variability.",
            "latency_definition": "Whole controller decision: context, privileged route subgoal, observation normalization, actor forward (including quantize/dequantize), action conversion. Excludes simulator stepping; equal weight per seed/course."}


def make_report(spec, result):
    rows = ["# Static PTQ and QAT movement-policy comparison", "",
            "**INTEGRATION TEST ONLY; NOT SCIENTIFIC RESULTS.**" if spec["integration_test"] else
            "All three arms used the same frozen, development-selected conditional actor for each training seed.", "",
            "## Method", "",
            "- FP32: byte-identical selected actor, unchanged normalization.",
            "- Static PTQ: calibrate activation ranges on training observations; no optimizer updates.",
            "- QAT: start from the same FP32 actor; fake-quantized action distillation against that frozen teacher, then convert to static INT8.",
            "- All three linear layers execute with INT8 weights and unsigned 8-bit activations. Tanh remains FP32; boundary overhead is included.",
            "- QAT is action-preserving fine-tuning, not renewed reinforcement learning. It adds fitting cost and is not guaranteed to improve navigation.",
            "- Calibration, QAT, and diagnostic samples are disjoint rows from the training recordings. Evaluation observations never enter fitting.",
            f"- QAT: {spec['settings']['qat_updates']} updates, batch {spec['settings']['qat_batch']}, Adam lr {spec['settings']['qat_lr']}; observers freeze after update {spec['settings']['qat_freeze_observers_at']}.",
            f"- Evaluation: {len(spec['training_seeds'])} training seeds × {len(spec['course_ids'])} courses × 3 arms = {result['completed_evaluations']} flights; maximum {spec['settings']['max_steps']} steps per flight.",
            "- Each matched course triplet runs on one CPU allocation, in a balanced arm order. Completed triplets are reused after interruption.", "",
            "## Storage and additional preparation cost", "",
            "| Seed | Selected update | FP32 bytes | Static PTQ bytes | QAT INT8 bytes | PTQ calibration s | QAT recorded active s |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for model in result["models"]:
        sizes = model["artifacts"]
        rows.append(f"| {model['seed']} | {model['selected_update']} | {sizes['fp32']['bytes']} | {sizes['static_ptq']['bytes']} | {sizes['qat_int8']['bytes']} | {model['static_ptq_cost']['calibration_seconds']:.3f} | {model['qat_cost']['recorded_active_seconds']:.3f} |")
    rows += ["", "Serialized checkpoint sizes include normalization/format metadata. Full calibration, conversion, optimization and recovery timing records are in each seed's model_info.json. Recorded QAT time includes setup and committed recovery work; unsaved work lost to termination is accounted for by Slurm job history, not reconstructed from training checkpoints.", "",
             "## Single-observation forward latency", "",
             "| Seed | FP32 median ms | Static PTQ median ms | QAT median ms | FP32/PTQ ratio | FP32/QAT ratio |", "|---:|---:|---:|---:|---:|---:|"]
    for entry in result["benchmarks"]:
        times = {r["arm"]: r["median_ms"] for r in entry["rows"] if r["batch"] == 1}
        rows.append(f"| {entry['seed']} | {times['fp32']:.6f} | {times['static_ptq']:.6f} | {times['qat_int8']:.6f} | {times['fp32']/times['static_ptq']:.3f} | {times['fp32']/times['qat_int8']:.3f} |")
    rows += ["", "A ratio above 1 means the converted actor was faster on this CPU. Raw per-call timings, warm-up, arm order, and CPU identity are saved. Batch-128 measurements are secondary throughput measurements.", "",
             "## Matched navigation", "",
             "| Arm | Successes | Collisions | Timeouts | Mean goal progress | Mean return | Mean decision ms |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, item in result["navigation"]["arms"].items():
        rows.append(f"| {arm} | {item['successes']}/{item['flights']} | {item['collisions']}/{item['flights']} | {item['timeouts']}/{item['flights']} | {item['gp']:.4f} | {item['return']:.4f} | {item['latency_mean_ms']:.5f} |")
    rows += ["", result["navigation"]["latency_definition"], "", "## Paired success differences", "",
             "| Comparison | Difference (percentage points) | 95% course bootstrap interval |", "|---|---:|---|"]
    for name, metrics in result["navigation"]["paired_contrasts"].items():
        s = metrics["success"]
        rows.append(f"| {name} | {100*s['difference']:+.3f} | [{100*s['ci95'][0]:+.3f}, {100*s['ci95'][1]:+.3f}] |")
    rows += ["", result["navigation"]["uncertainty"], "",
             "No automatic equivalence/noninferiority claim is made. Smaller checkpoints alone do not establish faster or equally safe flight. Zero-success comparisons cannot establish useful navigation."]
    if result["navigation"]["arms"]["fp32"]["successes"] == 0:
        rows += ["", "**The selected FP32 policies completed no evaluation course. Compression results do not establish that a useful flight policy has been learned.**"]
    if any(s["selected_update"] == 0 for s in spec["selections"]):
        rows += ["", "**The frozen development rule selected an untrained, zero-update actor for at least one seed. This choice was preserved; it is not described as successful policy learning.**"]
    rows += ["", "## Audit files", "",
             "- spec.json: locked sources, settings, input identity, and evaluation range.",
             "- training_input_indices.csv / training_inputs.npz: exact training rows and split labels.",
             "- policies/seedN: unchanged FP32 checkpoint, separate static_ptq and qat_int8 checkpoints, conversion proof, QAT trace/recovery state.",
             "- benchmarks: raw forward-call timings and environment identity.",
             "- flights: committed matched triplets, actions, trajectories, and every decision latency.",
             "- attempts: any incomplete interrupted triplet evidence, excluded from headline metrics.",
             "- episodes.csv, per_seed.csv, results.json: analysis-ready outcomes and paired comparisons.",
             "- results.json artifacts: SHA-256 and bytes for each committed result file.", ""]
    return "\n".join(rows)


def validate_complete(output, project=None, full=True):
    """Use the same stdlib verifier as the scheduler and archive collector."""
    from dreamnav_finish.validation import validate_complete as verify
    return verify(output, project, full=full, allow_integration=True)


def run(project, output, study=None, integration_test=False):
    project, output = Path(project).resolve(), Path(output).resolve()
    sys.path.insert(0, str(project))
    import dreamnav
    if Path(dreamnav.__file__).resolve().parent != project / "dreamnav":
        raise ValueError("Imported DreamNav does not belong to the requested installed project.")
    from dreamnav.config import EnvConfig, config_dict
    from dreamnav.policy_quantization import study_selection
    from dreamnav.bptt_study import source_identity
    study = Path(study).resolve() if study else project / "runs/bptt-consistency/full"
    if output == study or study in output.parents:
        raise ValueError("New quantization results must be outside the original training study.")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another PTQ/QAT worker is already active for this output.")
        settings = dict(DEFAULTS)
        if integration_test:
            settings.update(calibration_samples=128, qat_samples=256, diagnostic_samples=128,
                            qat_updates=8, qat_freeze_observers_at=6, qat_checkpoint_every=4,
                            qat_batch=32, benchmark_repeats=20, benchmark_warmup=5,
                            course_start=1461000, courses=1, max_steps=8)
        original_threads = torch.get_num_threads()
        torch.set_num_threads(settings["torch_threads"])
        progress = {"status": "preparing", "completed_evaluations": 0,
                    "expected_evaluations": None, "qat_completed_updates": {},
                    "qat_expected_updates_per_seed": settings["qat_updates"], "updated_utc": utcnow()}
        def record_progress():
            progress["updated_utc"] = utcnow()
            write_json(output / "progress.json", progress)
        def qat_progress(seed, update):
            progress["status"] = "preparing_models"
            progress["qat_completed_updates"][str(seed)] = update
            record_progress()
        try:
            if (output / "results.json").exists():
                result = validate_complete(output, project)
                if result["integration_test"] != bool(integration_test):
                    raise ValueError("A smoke output cannot be used as a full quantization experiment.")
                print("STATIC PTQ + QAT COMPLETE: previously committed verified results reused.", flush=True)
                return result
            record_progress()
            frozen, selections = study_selection(study, integration_test)
            current_source, source_rows = source_identity()
            if not integration_test and current_source != frozen["shared_config"]["source_sha256"]:
                raise ValueError("DreamNav source changed since the corrected-math training study. It was not modified by this pack.")
            inputs, input_info = prepare_inputs(project, output, frozen, settings, integration_test)
            course_ids = validate_courses(project, frozen, settings, set(inputs["layout_id"].tolist()))
            config = EnvConfig(**frozen["shared_config"]["env_config"])
            if config.scenario != "challenge" or config.max_steps != 600:
                raise ValueError("Expected the original 600-step challenge study configuration.")
            if integration_test:
                config.max_steps = settings["max_steps"]
            engine = select_engine()
            spec = {"schema_version": 1, "protocol": PROTOCOL, "integration_test": bool(integration_test),
                    "project": str(project), "study": str(study), "variant": VARIANT,
                    "arms": list(ARMS), "settings": settings, "training_seeds": [s["seed"] for s in selections],
                    "selections": selections, "selection_rule": frozen["selection_rule"],
                    "frozen_study_sha256": sha256(study / "frozen_study.json"),
                    "course_ids": course_ids, "env_config": config_dict(config),
                    "engine": engine, "torch": str(torch.__version__), "numpy": str(np.__version__),
                    "implementation_sha256": sha256(__file__), "original_source_sha256": current_source,
                    "original_source_files": source_rows, "training_inputs": input_info,
                    "qat_objective": "Training-observation four-action-output MSE against the frozen selected FP32 actor.",
                    "model_precision": "Static INT8 Linear islands (weights qint8, activations quint8), FP32 Tanh; no dynamic quantization.",
                    "course_scope": "Disjoint from supplied training/development/confirmation/old quantization range records; unseen outside the supplied records cannot be independently established."}
            spec_path = output / "spec.json"
            if spec_path.exists():
                if read_json(spec_path) != spec:
                    raise ValueError("Locked PTQ/QAT protocol or source identity changed; old results were preserved.")
            else:
                write_json(spec_path, spec)
            spec_hash = sha256(spec_path)
            expected = len(selections) * len(course_ids) * 3
            progress["expected_evaluations"] = expected
            record_progress()
            policies, models, benchmarks = {}, [], []
            for selection in selections:
                seed = int(selection["seed"])
                paths, info = export_seed(selection, output, inputs, settings, engine, spec_hash, qat_progress)
                policies[seed] = paths
                models.append(info)
                bpath = output / "benchmarks" / f"seed{seed}.json"
                if bpath.exists():
                    timing = read_json(bpath)
                    if timing["spec_sha256"] != spec_hash or timing["model_sha256"] != {a: sha256(p) for a, p in paths.items()}:
                        raise ValueError("Saved timing source/settings changed.")
                    verify_record(bpath.with_suffix(".csv"), timing["csv_artifact"])
                else:
                    timing = benchmark(paths, inputs, settings)
                    timing.update(seed=seed, spec_sha256=spec_hash,
                                  model_sha256={a: sha256(p) for a, p in paths.items()})
                    write_csv(bpath.with_suffix(".csv"), timing["raw_samples"])
                    timing["csv_artifact"] = file_record(bpath.with_suffix(".csv"))
                    write_json(bpath, timing)
                benchmarks.append(timing)
            rows = []
            orders = tuple(itertools.permutations(ARMS))
            # Interleave seeds within each course; every triplet is contemporaneous.
            progress["status"] = "evaluating"
            for index, course in enumerate(course_ids):
                for seed_index, selection in enumerate(selections):
                    seed = int(selection["seed"])
                    order = orders[(index * len(selections) + seed_index) % len(orders)]
                    rows.extend(evaluate_triplet(selection, policies[seed], config, course, order, output, spec_hash))
                    progress["completed_evaluations"] = len(rows)
                    record_progress()
                    print(f"Quantization evaluation: {len(rows)}/{expected} flights committed.", flush=True)
            if source_identity()[0] != current_source or sha256(study / "frozen_study.json") != spec["frozen_study_sha256"]:
                raise ValueError("Original training source or frozen selections changed during quantization.")
            for selected, info in zip(selections, models):
                if sha256(selected["checkpoint"]) != selected["policy_sha256"]:
                    raise ValueError("A chosen original policy changed during evaluation.")
                for arm, path in policies[selected["seed"]].items():
                    verify_record(path, info["artifacts"][arm])
            rows.sort(key=lambda row: (row["seed"], row["layout_id"], ARMS.index(row["arm"])))
            navigation = aggregate(rows, spec["training_seeds"], course_ids)
            write_csv(output / "episodes.csv", rows)
            write_csv(output / "per_seed.csv", navigation["per_seed"])
            result = {"schema_version": 1, "complete": True, "integration_test": bool(integration_test),
                      "variant": VARIANT, "arms": list(ARMS), "training_seeds": spec["training_seeds"],
                      "course_count": len(course_ids), "spec_sha256": spec_hash,
                      "expected_evaluations": expected, "completed_evaluations": len(rows),
                      "models": models, "benchmarks": benchmarks, "navigation": navigation,
                      "finished_utc": utcnow()}
            _atomic(output / "REPORT.md", lambda f: f.write(make_report(spec, result)))
            artifacts = {}
            for path in sorted(output.rglob("*")):
                relative = path.relative_to(output)
                if (not path.is_file() or path.is_symlink() or any(p.startswith(".") for p in relative.parts)
                        or relative.parts[0] == "attempts" or path.name in ("results.json", "progress.json", "INCOMPLETE.json")):
                    continue
                artifacts[str(relative)] = file_record(path)
            result["artifacts"] = artifacts
            write_json(output / "results.json", result)
            validate_complete(output, project)
            progress["status"] = "complete"
            record_progress()
            print("STATIC PTQ + QAT COMPLETE. Report: " + str(output / "REPORT.md"), flush=True)
            return result
        except BaseException as error:
            progress.update(status="failed", error_type=type(error).__name__, error=str(error))
            record_progress()
            write_json(output / "INCOMPLETE.json", {"complete": False, "updated_utc": utcnow(),
                                                  "error_type": type(error).__name__, "error": str(error)})
            raise
        finally:
            torch.set_num_threads(original_threads)


def self_test():
    """Synthetic conversion/gradient/reload gate; never scientific results."""
    torch.manual_seed(7261)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        engine = select_engine()
        class SmallPolicy(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(44, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                                         nn.Linear(256, 4), nn.Tanh())
            def forward(self, x):
                return self.net(x)
        policy = SmallPolicy().eval()
        observations = torch.randn(256, 44)
        prepared = prepare_actor(policy, engine)
        calibrate(prepared, observations)
        ptq = torch.ao.quantization.convert(prepared, inplace=False).eval()
        with tempfile.TemporaryDirectory(prefix="dreamnav-static-selftest-") as directory:
            path = Path(directory) / "policy.pt"
            save_static(path, ptq, torch.zeros(44), torch.ones(44), 10.0, engine, "static_ptq", "0" * 64)
            loaded, _, _, _ = load_static(path)
            with torch.inference_mode():
                if not torch.equal(ptq(observations), loaded(observations)):
                    raise AssertionError("PTQ reload mismatch.")
            proof = check_static_execution(loaded, observations[:8])
            settings = dict(DEFAULTS, qat_updates=4, qat_batch=32, qat_freeze_observers_at=3,
                            qat_checkpoint_every=2)
            qat, record = qat_train(policy, observations[:64], observations[64:192], observations[192:],
                                     engine, settings, Path(directory) / "qat", {"synthetic": True}, 0)
            if record["nonzero_gradient_updates"] < 1:
                raise AssertionError("QAT had no nonzero gradient update.")
            save_static(path, qat, torch.zeros(44), torch.ones(44), 10.0, engine, "qat_int8", "0" * 64)
            loaded, _, _, _ = load_static(path)
            with torch.inference_mode():
                if not torch.equal(qat(observations), loaded(observations)):
                    raise AssertionError("QAT reload mismatch.")
            check_static_execution(loaded, observations[:8])
            result = {"complete": True, "integration_test": True, "synthetic_only": True,
                      "ptq_reload_exact": True, "qat_reload_exact": True,
                      "qat_nonzero_gradient_updates": record["nonzero_gradient_updates"],
                      "static_execution": proof, "runtime": runtime(),
                      "note": "Runtime plumbing test only; no flight-performance or learning claim."}
            print(json.dumps(result, indent=2), flush=True)
            return result
    finally:
        torch.set_num_threads(old_threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--study", type=Path, help="Alternate marked smoke study; full defaults remain fixed.")
    parser.add_argument("--integration-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.self_test:
            self_test()
        else:
            if args.project is None or args.output is None:
                parser.error("--project and --output are required for an experiment.")
            run(args.project, args.output, args.study, args.integration_test)
    except Exception as error:
        print("\nSTATIC PTQ/QAT STOPPED: " + str(error), file=sys.stderr, flush=True)
        traceback.print_exc()
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
