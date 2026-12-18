"""Post-training CPU INT8 conversion and measurement for the trained GRU world model.

Run ``python -m dreamnav.quantization --help`` for the complete command.  This
does not train a policy or change the original checkpoint.  Quantized files
contain tensors and plain metadata, and are loaded with ``weights_only=True``.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .model import GRUWorldModel, checkpoint_calibration, collision_probability, load_world_model


FORMAT = "dreamnav-gru-dynamic-int8-v1"
QLinear = torch.ao.nn.quantized.dynamic.Linear
QGRU = torch.ao.nn.quantized.dynamic.GRU


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def choose_engine(engine=None):
    """Select an installed CPU quantization implementation; record it in results."""
    supported = set(torch.backends.quantized.supported_engines) - {"none"}
    if engine is None:
        engine = next((x for x in ("x86", "fbgemm", "qnnpack", "onednn") if x in supported), None)
    if engine not in supported:
        raise ValueError(f"Quantized CPU engine {engine!r} is unavailable. Available engines: {sorted(supported)}")
    torch.backends.quantized.engine = engine
    return engine


def quantize_world_model(model, engine=None):
    """Copy a CPU GRU and convert all its Linear layers and its recurrent GRU.

    Inputs, outputs, hidden state, normalization and nonlinear functions remain
    floating point.  The result is for CPU inference, not gradient training.
    """
    if type(model) is not GRUWorldModel:
        raise ValueError("This conversion supports the DreamNav GRU world model only.")
    if any(t.device.type != "cpu" for t in list(model.parameters()) + list(model.buffers())):
        raise ValueError("Move the source world model to CPU before INT8 conversion.")
    engine = choose_engine(engine)
    quantized = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(model).eval(), {nn.Linear, nn.GRU}, dtype=torch.qint8, inplace=True
    )
    # Existing CEMPlanner finds the device through next(model.parameters()).
    # Packed INT8 modules expose no Parameters.  This zero-element anchor stores
    # no learned weight and lets the unchanged planner identify the CPU device.
    quantized.register_parameter("_cpu_device_anchor", nn.Parameter(torch.empty(0), requires_grad=False))
    quantized.quantization_engine = engine
    return quantized.eval()


def quantized_module_names(model):
    return {name: type(module).__name__ for name, module in model.named_modules()
            if isinstance(module, (QLinear, QGRU))}


def save_quantized_world_model(path, model, metadata, source_path=None):
    """Store unpacked INT8 tensors, not pickled GRU packed-parameter objects."""
    modules = {}
    for name, module in model.named_modules():
        if isinstance(module, QGRU):
            modules[name] = {"kind": "GRU", "weights": module.get_weight(), "biases": module.get_bias(),
                             "version": module.version}
        elif isinstance(module, QLinear):
            modules[name] = {"kind": "Linear", "weight": module.weight(), "bias": module.bias(),
                             "version": module.version}
    if "gru" not in modules:
        raise ValueError("The model has not been converted to a dynamic INT8 GRU.")
    saved_metadata = copy.deepcopy({key: value for key, value in metadata.items() if key != "model"})
    saved_metadata.update({"architecture": "gru", "lead_steps": model.lead_steps})
    payload = {
        "quantization_format": FORMAT,
        "engine": model.quantization_engine,
        "torch_version": str(torch.__version__),
        "metadata": saved_metadata,
        "buffers": {name: tensor.detach().cpu().clone() for name, tensor in model.named_buffers()},
        "modules": modules,
        "source_checkpoint": str(source_path) if source_path is not None else None,
        "source_sha256": sha256(source_path) if source_path is not None else None,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return payload


def load_quantized_world_model(path, device="cpu", *, payload=None):
    """Load this module's safe INT8 format; return (model, original metadata)."""
    if torch.device(device).type != "cpu":
        raise ValueError("Dynamic INT8 GRU checkpoints run on CPU. Use device='cpu'.")
    if payload is None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("quantization_format") != FORMAT:
        raise ValueError("Unsupported DreamNav quantized checkpoint format.")
    metadata = copy.deepcopy(payload["metadata"])
    model = quantize_world_model(GRUWorldModel(lead_steps=metadata.get("lead_steps")), payload["engine"])
    if set(payload["modules"]) != set(quantized_module_names(model)):
        raise ValueError("Quantized checkpoint modules do not match the GRU architecture.")
    for name, state in payload["modules"].items():
        module = model.get_submodule(name)
        if isinstance(module, QGRU) and state["kind"] == "GRU":
            module.version = state["version"]
            module.set_weight_bias({**state["weights"], **state["biases"]})
        elif isinstance(module, QLinear) and state["kind"] == "Linear":
            module.version = state["version"]
            module.set_weight_bias(state["weight"], state["bias"])
        else:
            raise ValueError(f"Quantized checkpoint module type mismatch: {name}")
    buffers = dict(model.named_buffers())
    if set(buffers) != set(payload["buffers"]):
        raise ValueError("Quantized checkpoint normalization buffers do not match the model.")
    with torch.no_grad():
        for name, value in payload["buffers"].items():
            buffers[name].copy_(value)
    metadata["quantization"] = {"format": FORMAT, "engine": payload["engine"],
                                "source_checkpoint": payload["source_checkpoint"],
                                "source_sha256": payload["source_sha256"],
                                "export_torch_version": payload["torch_version"]}
    return model.eval(), metadata


def _episode_paths(directories, limit):
    records = []
    for directory in directories:
        directory = Path(directory)
        if not (directory / "manifest.json").is_file() and (directory / "val" / "manifest.json").is_file():
            directory = directory / "val"
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest.get("split") not in {"val", "test"}:
            raise ValueError(f"Use validation or test episodes, not training data: {directory}")
        paths = sorted(directory.glob("episode-*.npz"))
        if not paths:
            raise ValueError(f"No episode-*.npz files found in {directory}")
        if limit:
            paths = paths[:limit]
        records.extend((path, manifest["split"]) for path in paths)
    return records


@torch.inference_mode()
def compare_predictions(fp32, int8, metadata, episode_paths):
    """Replay identical recorded observations/actions, resetting at goal changes.

    This measures one-step forecast accuracy.  It does not measure navigation
    success, because neither model selects the actions in this replay.
    """
    a, b, _ = checkpoint_calibration(metadata)
    sums = {key: 0.0 for key in ("fp32_lidar", "int8_lidar", "prediction_lidar_drift",
                                "fp32_velocity", "int8_velocity", "fp32_brier", "int8_brier")}
    n_steps = n_rays = positives = 0
    probability_differences, episode_records, input_observations, input_actions = [], [], [], []
    trained = set(metadata.get("train_layout_ids", []))
    validated = set(metadata.get("val_layout_ids", []))
    for path, split in episode_paths:
        with np.load(path, allow_pickle=False) as archive:
            ep = {key: archive[key] for key in archive.files}
        layout_id = int(ep["layout_id"])
        if layout_id in trained or (split == "test" and layout_id in validated):
            raise ValueError(f"Evaluation layout {layout_id} overlaps model training/selection data: {path}")
        obs = torch.as_tensor(ep["observations"], dtype=torch.float32)
        act = torch.as_tensor(ep["actions"], dtype=torch.float32)
        target = torch.as_tensor(ep["next_observations"], dtype=torch.float32)
        valid = torch.as_tensor(ep["sensor_validity"], dtype=torch.bool)
        truth = torch.as_tensor(ep["collisions"], dtype=torch.float32)
        ends = np.asarray(ep["goal_changed"] | ep["terminated"] | ep["truncated"], dtype=bool)
        h_fp32 = h_int8 = None
        for t in range(len(act)):
            p, logits, h_fp32 = fp32.step(obs[t:t + 1], act[t:t + 1], h_fp32)
            q, q_logits, h_int8 = int8.step(obs[t:t + 1], act[t:t + 1], h_int8)
            p, q = p[0], q[0]
            mask = valid[t]
            sums["fp32_lidar"] += float((p[:32][mask] - target[t, :32][mask]).square().sum())
            sums["int8_lidar"] += float((q[:32][mask] - target[t, :32][mask]).square().sum())
            sums["prediction_lidar_drift"] += float((p[:32][mask] - q[:32][mask]).square().sum())
            sums["fp32_velocity"] += float((p[32:35] - target[t, 32:35]).square().sum())
            sums["int8_velocity"] += float((q[32:35] - target[t, 32:35]).square().sum())
            prob, q_prob = collision_probability(logits, a, b), collision_probability(q_logits, a, b)
            probability_differences.append(float((prob - q_prob).abs()))
            sums["fp32_brier"] += float((prob - truth[t]).square())
            sums["int8_brier"] += float((q_prob - truth[t]).square())
            n_rays += int(mask.sum())
            if ends[t]:
                h_fp32 = h_int8 = None
        n_steps += len(act)
        positives += int(truth.sum())
        episode_records.append({"path": str(path), "sha256": sha256(path), "layout_id": layout_id,
                                "split": split, "transitions": len(act)})
        if sum(len(x) for x in input_actions) < 2048:
            input_observations.append(obs[:2048])
            input_actions.append(act[:2048])
    if not n_steps or not n_rays:
        raise ValueError("Evaluation needs nonempty episodes with valid LiDAR observations.")
    drift = np.asarray(probability_differences)
    result = {
        "episodes": len(episode_records), "transitions": n_steps, "valid_lidar_rays": n_rays,
        "collision_transitions": positives,
        "fp32_lidar_rmse_m": (sums["fp32_lidar"] / n_rays) ** .5,
        "int8_lidar_rmse_m": (sums["int8_lidar"] / n_rays) ** .5,
        "fp32_int8_lidar_prediction_rmse_m": (sums["prediction_lidar_drift"] / n_rays) ** .5,
        "fp32_velocity_rmse_m_s": (sums["fp32_velocity"] / (3 * n_steps)) ** .5,
        "int8_velocity_rmse_m_s": (sums["int8_velocity"] / (3 * n_steps)) ** .5,
        "fp32_collision_brier": sums["fp32_brier"] / n_steps,
        "int8_collision_brier": sums["int8_brier"] / n_steps,
        "collision_probability_absolute_change_mean": float(drift.mean()),
        "collision_probability_absolute_change_p95": float(np.percentile(drift, 95)),
        "collision_probability_absolute_change_max": float(drift.max()),
        "previous_validation_layouts": len({record["layout_id"] for record in episode_records} & validated),
        "episode_files": episode_records,
        "method": "One-step predictions from real observations/actions; separate recurrent states; reset at goal changes and episode ends; original collision calibration frozen.",
    }
    return result, torch.cat(input_observations)[:2048], torch.cat(input_actions)[:2048]


@torch.inference_mode()
def benchmark_steps(fp32, int8, observations, actions, repeats=200, warmup=25):
    """Time the same single model step; these are not whole-flight latencies."""
    rows = []
    for batch_size in (1, 128):
        index = torch.arange(batch_size) % len(observations)
        obs, act = observations[index].contiguous(), actions[index].contiguous()
        hidden = torch.zeros(1, batch_size, 128)
        models = {"fp32": fp32, "int8": int8}
        timings = {key: [] for key in models}
        for _ in range(warmup):
            for model in models.values():
                model.step(obs, act, hidden)
        for iteration in range(repeats):
            order = ("fp32", "int8") if iteration % 2 == 0 else ("int8", "fp32")
            for name in order:
                start = time.perf_counter_ns()
                models[name].step(obs, act, hidden)
                timings[name].append((time.perf_counter_ns() - start) / 1e6)
        row = {"batch_size": batch_size, "repeats": repeats, "warmup": warmup,
               "fp32_median_ms": float(np.median(timings["fp32"])),
               "int8_median_ms": float(np.median(timings["int8"])),
               "fp32_p95_ms": float(np.percentile(timings["fp32"], 95)),
               "int8_p95_ms": float(np.percentile(timings["int8"], 95))}
        row["speedup_fp32_over_int8"] = row["fp32_median_ms"] / row["int8_median_ms"]
        rows.append(row)
    return rows


def write_report(path, results):
    accuracy, sizes = results["prediction_comparison"], results["file_sizes"]
    splits = {record["split"] for record in accuracy["episode_files"]}
    data_description = "validation" if splits == {"val"} else "test" if splits == {"test"} else "validation and test"
    lines = ["# GRU world-model quantization results", "",
             "## What was done", "",
             "An existing trained GRU world model was copied and converted to dynamic INT8 for CPU inference. "
             "No model or policy was retrained. The original checkpoint was preserved. "
             "The GRU and all Linear layers use quantized weights. Observations, actions, normalization, "
             "hidden state, biases and outputs remain floating point.", "",
             f"Source: `{results['source_checkpoint']}`.", "",
             f"Source SHA-256: `{results['source_sha256']}`.", "",
             f"Runtime: PyTorch {results['runtime']['torch']}; engine {results['runtime']['engine']}; "
             f"{results['runtime']['threads']} CPU thread(s); {results['runtime']['machine']}.", "",
             "## File size", "",
             "Both exports retain the same training/calibration metadata; the INT8 file also records its conversion. "
             "These are measured file sizes, including metadata and serialization overhead.", "",
             "| File | Bytes |", "|---|---:|",
             f"| Original trained checkpoint | {sizes['source_checkpoint_bytes']:,} |",
             f"| FP32 inference export | {sizes['fp32_export_bytes']:,} |",
             f"| INT8 inference export | {sizes['int8_export_bytes']:,} |", "",
             f"INT8 is {sizes['size_reduction_percent']:.2f}% smaller than the FP32 export "
             f"({sizes['fp32_to_int8_size_ratio']:.2f} times smaller).", "",
             "## Prediction accuracy on recorded flights", "",
             f"The comparison used {accuracy['episodes']} {data_description} episodes, "
             f"{accuracy['transitions']:,} recorded transitions, and {accuracy['collision_transitions']} "
             "collision transitions. The exact files and their hashes are recorded in results.json. "
             "Both models received the same recorded observations and actions. Each kept its own memory state, "
             "reset at goal changes and episode ends. The existing collision calibration was kept unchanged. "
             f"{accuracy['previous_validation_layouts']} evaluated layouts were already listed in the source "
             "checkpoint's validation data; a replay of those layouts is not a fresh final test.", "",
             "RMSE means root mean square error. A smaller value means predictions were closer to the recorded next observation.", "",
             "| Measurement | FP32 | INT8 |", "|---|---:|---:|",
             f"| Next LiDAR range RMSE, meters | {accuracy['fp32_lidar_rmse_m']:.6f} | {accuracy['int8_lidar_rmse_m']:.6f} |",
             f"| Next velocity RMSE, meters/second | {accuracy['fp32_velocity_rmse_m_s']:.6f} | {accuracy['int8_velocity_rmse_m_s']:.6f} |",
             f"| Collision probability squared error (Brier score) | {accuracy['fp32_collision_brier']:.8f} | {accuracy['int8_collision_brier']:.8f} |", "",
             f"Mean absolute change in collision probability: {accuracy['collision_probability_absolute_change_mean']:.6f}; "
             f"95th percentile: {accuracy['collision_probability_absolute_change_p95']:.6f}; "
             f"maximum: {accuracy['collision_probability_absolute_change_max']:.6f}. "
             "Probabilities run from 0 to 1. These measure prediction changes, not additional crashes.", "",
             "## CPU model-step latency", "",
             "Each timed call predicts one next observation. Batch 1 represents one observation; batch 128 "
             "represents a typical MPC candidate batch. Calls use the same fixed recorded inputs, zero initial "
             "memory, warmup calls and alternating measurement order. This does not include the full planner "
             "or simulator. Speedup above 1 means INT8 was faster; below 1 means it was slower.", "",
             "| Batch | FP32 median, ms | INT8 median, ms | FP32 / INT8 |", "|---:|---:|---:|---:|"]
    for row in results["model_step_latency"]:
        lines.append(f"| {row['batch_size']} | {row['fp32_median_ms']:.4f} | {row['int8_median_ms']:.4f} | {row['speedup_fp32_over_int8']:.3f} |")
    lines.extend(["", "## What this establishes", "",
                  "Conversion, safe reload, artifact size, one-step prediction changes and local CPU model-step "
                  "latency have been measured. A smaller file does not imply a faster planner or safer flights. "
                  "Navigation quality requires running FP32 and INT8 inside the same controller on the same "
                  "courses with the same planner settings and seeds. Results from such paired flights must "
                  "be reported separately.", "",
                  "## Output files", "",
                  "- `world-fp32.pt` is the unchanged floating-point model in a fresh checkpoint file.",
                  "- `world-int8.pt` is the CPU quantized model, loadable through `dreamnav.model.load_world_model`.",
                  "- `results.json` contains measurements, runtime details, module coverage and data hashes.",
                  "- `REPORT.md` is this explanation of the measurements.", "",
                  "The INT8 model is for inference. Keep the floating-point checkpoint for further gradient training. "
                  "PyTorch's legacy eager quantization APIs are deprecated in newer releases; this report records "
                  "the exact version used so the measured setup can be reproduced.", ""])
    Path(path).write_text("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", "--checkpoint", dest="checkpoint", required=True, help="Existing trained GRU checkpoint; never overwritten.")
    parser.add_argument("--data", "--data-dir", dest="data_dir", nargs="+", required=True, help="Validation/test episode directories (or roots containing val/).")
    parser.add_argument("--output", default="runs/quantization-gru", help="New directory for model exports and the report.")
    parser.add_argument("--max-episodes-per-directory", type=int, default=0, help="0 uses all episodes; otherwise first N sorted files per directory.")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--engine", default=None)
    args = parser.parse_args(argv)
    if args.threads < 1 or args.repeats < 1 or args.max_episodes_per_directory < 0:
        parser.error("threads/repeats must be positive; max-episodes-per-directory must be nonnegative")
    checkpoint, output = Path(args.checkpoint), Path(args.output)
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output directory is not empty: {output}. Choose a new --output directory to preserve earlier results.")
    episodes = _episode_paths(args.data_dir, args.max_episodes_per_directory)
    torch.set_num_threads(args.threads)
    fp32, metadata = load_world_model(checkpoint, "cpu")
    int8 = quantize_world_model(fp32, args.engine)
    output.mkdir(parents=True, exist_ok=True)
    fp32_path, int8_path = output / "world-fp32.pt", output / "world-int8.pt"
    torch.save({**metadata, "model": fp32.state_dict()}, fp32_path)
    save_quantized_world_model(int8_path, int8, metadata, checkpoint)
    # All subsequent measurements use the reloaded artifact that the user receives.
    int8, _ = load_world_model(int8_path, "cpu")
    print(f"Exported FP32 and INT8 models. Comparing predictions on {len(episodes)} episodes...", flush=True)
    accuracy, observations, actions = compare_predictions(fp32, int8, metadata, episodes)
    sizes = {"source_checkpoint_bytes": checkpoint.stat().st_size,
             "fp32_export_bytes": fp32_path.stat().st_size, "int8_export_bytes": int8_path.stat().st_size}
    sizes["fp32_to_int8_size_ratio"] = sizes["fp32_export_bytes"] / sizes["int8_export_bytes"]
    sizes["size_reduction_percent"] = 100 * (1 - sizes["int8_export_bytes"] / sizes["fp32_export_bytes"])
    results = {"source_checkpoint": str(checkpoint), "source_sha256": sha256(checkpoint),
               "runtime": {"torch": str(torch.__version__), "python": platform.python_version(),
                           "machine": platform.machine(), "processor": platform.processor(),
                           "threads": torch.get_num_threads(), "engine": int8.quantization_engine},
               "quantized_modules": quantized_module_names(int8),
               "float_parameter_count": sum(p.numel() for p in fp32.parameters()),
               "file_sizes": sizes, "prediction_comparison": accuracy,
               "model_step_latency": benchmark_steps(fp32, int8, observations, actions, args.repeats),
               "quantized_artifact_sha256": sha256(int8_path)}
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    write_report(output / "REPORT.md", results)
    print(f"Finished. Read {output / 'REPORT.md'}", flush=True)
    return results


if __name__ == "__main__":
    main()
