"""Verify the entire ordered workflow in a fresh folder using short CPU training.

This is an integration check, never the full scientific experiment. It trains
four policies for 100 updates, evaluates/selects them, then quantizes the selected
corrected policy and compares its two precisions. All flights use the normal
600-step limit. Existing result folders are never overwritten.
"""
from pathlib import Path
import argparse
import csv
import json
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dreamnav.bptt_consistency import VARIANTS
from dreamnav.bptt_study import DEFAULT_WORLD, check_calculation, train_variant
from dreamnav.bptt_study_eval import evaluate_study, freeze_study, confirm_study, summarize_study
from dreamnav.config import EnvConfig, save_json
from dreamnav.policy_quantization import run as quantize_selected_policies


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "contribution/results/ordered_workflow_check")
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}. Use a new output directory to retain earlier evidence.")
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    notice = {"purpose": "Short ordered integration test only", "training_seeds": [0],
              "training_episodes": 32, "actor_updates_per_arm": 100, "batch_size": 32, "horizon": 16,
              "device": "cpu", "python": platform.python_version(), "python_executable": sys.executable,
              "development_courses": [1459080, 1459081], "confirmation_courses": [1459090, 1459091],
              "policy_quantization_courses": [1459100, 1459101], "full_mission_step_limit": 600,
              "scientific_full_study_executed": False,
              "interpretation": "Verifies code, dependency setup, training, evaluation, development selection, "
                                "checkpoint conversion, and post-conversion flights in their intended order. "
                                "The short-trained policies cannot establish corrected-model performance, "
                                "quantization quality, or GPU compatibility. Timing is integration evidence only."}
    save_json(output / "SMOKE_ONLY.json", notice)
    print("STAGE 1/6: Verify the corrected arithmetic.", flush=True)
    check_calculation(output / "calculation")
    print("STAGE 2/6: Train all four short policy variants from the same starting condition.", flush=True)
    for variant in VARIANTS:
        train_variant(EnvConfig(scenario="challenge"), output / variant / "seed0", ROOT / DEFAULT_WORLD,
                      [ROOT / "contribution/smoke_data/challenge/train"], variant=variant,
                      seed=0, n=32, horizon=16, iterations=100, device="cpu", threads=1,
                      checkpoint_iterations=(0, 25, 100), resume=False, log_every=25)
    print("STAGE 3/6: Evaluate saved policies on the development courses.", flush=True)
    evaluate_study(output, course_start=1459080, episodes=2, max_steps=600)
    print("STAGE 4/6: Freeze development-only checkpoint choices, then run separate confirmation courses.", flush=True)
    freeze_study(output, course_start=1459090, episodes=2, expected_seeds=(0,), max_steps=600)
    confirm_study(output)
    print("STAGE 5/6: Generate the measured policy-training report.", flush=True)
    summary = summarize_study(output)
    print("STAGE 6/6: Quantize the selected corrected policy and fly both precisions.", flush=True)
    quantized = quantize_selected_policies(output, output / "policy_quantization", episodes=2,
                                          course_start=1459100, integration_test=True, repeats=10)
    completed = {"complete": True, "integration_test_only": True,
                 "elapsed_seconds": time.perf_counter() - started,
                 "python_executable": sys.executable, "training_run_count": len(summary["training_runs"]),
                 "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                 "working_directory": str(Path.cwd()),
                 "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                             "numpy": str(np.__version__), "device": "cpu", "training_threads": 1},
                 "training_settings": {"variants": list(VARIANTS), "seeds": [0], "updates_per_variant": 100,
                                       "batch_size": 32, "horizon": 16, "checkpoint_updates": [0, 25, 100],
                                       "dataset": str(ROOT / "contribution/smoke_data/challenge/train"),
                                       "recorded_episode_files": len(list((ROOT / "contribution/smoke_data/challenge/train").glob("episode-*.npz"))),
                                       "prediction_checkpoint": str(ROOT / DEFAULT_WORLD)},
                 "evaluation_settings": {"development_courses": [1459080, 1459081],
                                         "confirmation_courses": [1459090, 1459091], "max_steps_per_flight": 600},
                 "quantization_settings": {"variant": "conditional", "selected_by": "frozen development rule",
                                           "courses": [1459100, 1459101], "precision_versions": ["fp32", "int8"],
                                           "benchmark_repeats": 10, "benchmark_warmups_per_model": 25,
                                           "timing_interpretation": "integration only; not a controlled performance claim"},
                 "training_report": "REPORT.md", "policy_quantization_report": "policy_quantization/REPORT.md",
                 "policy_quantization_complete": quantized["complete"],
                 "stages_in_order": ["calculation_check", "policy_training", "development_flights",
                                     "frozen_selection", "confirmation_flights", "training_report",
                                     "selected_policy_quantization", "paired_precision_flights", "quantization_report"]}
    counts = {stage: sum(len(list(csv.DictReader(path.open())))
                         for path in (output / "evaluation" / stage).rglob("episodes.csv"))
              for stage in ("development", "confirmation")}
    with (output / "policy_quantization/episodes.csv").open() as stream:
        counts["policy_precision_flights"] = len(list(csv.DictReader(stream)))
    counts["total"] = sum(counts.values())
    completed["actual_flight_counts"] = counts
    frozen = json.loads((output / "frozen_study.json").read_text())
    completed["quantization_settings"]["selected_update"] = frozen["selections"]["conditional/seed0"]["selected"]["iterations"]
    save_json(output / "flight_counts.json", counts)
    save_json(output / "ordered_workflow_verified.json", completed)
    print(f"ORDERED INTEGRATION CHECK PASSED. Read {output / 'ordered_workflow_verified.json'}", flush=True)
    return completed


if __name__ == "__main__":
    main()
