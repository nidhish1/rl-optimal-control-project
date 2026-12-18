"""Short, real-data integration run. This cannot test late-training collapse.

From the project root, after installing dependencies:
    python contribution/run_local_smoke.py

The included smoke data contain 32 actual training episodes. Every variant uses
the supplied trained GRU, 100 actor updates, 32 starting states and H=16. All saved
policies fly the same two development courses with the normal 600-step limit.
Two additional courses exercise the freeze/confirmation code. No course from
the proposed 150-course scientific confirmation set is opened by this script.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dreamnav.bptt_consistency import VARIANTS
from dreamnav.bptt_study import DEFAULT_WORLD, check_calculation, train_variant
from dreamnav.bptt_study_eval import evaluate_study, freeze_study, confirm_study, summarize_study
from dreamnav.config import EnvConfig, save_json


def main():
    output = ROOT / "contribution/results/local_smoke"
    check_calculation(ROOT / "contribution/results/calculation")
    for variant in VARIANTS:
        directory = output / variant / "seed0"
        train_variant(EnvConfig(scenario="challenge"), directory, ROOT / DEFAULT_WORLD,
                      [ROOT / "contribution/smoke_data/challenge/train"], variant=variant,
                      seed=0, n=32, horizon=16, iterations=100, device="cpu", threads=1,
                      checkpoint_iterations=(0, 25, 100), resume=(directory / "run.json").exists(),
                      log_every=25)
    if not (output / "frozen_study.json").exists():
        evaluate_study(output, course_start=1_430_000, episodes=2, max_steps=600)
        freeze_study(output, course_start=1_430_010, episodes=2, expected_seeds=(0,), max_steps=600)
    confirm_study(output)
    result = summarize_study(output)
    notice = {"purpose": "Integration only", "training_seeds": [0], "training_episodes": 32,
              "actor_updates_per_arm": 100, "imagined_transitions_per_arm": 51200,
              "development_courses": 2, "full_mission_step_limit": 600,
              "confirmation_pipeline_tested_on_two_extra_courses": True,
              "scientific_final_confirmation_flown": False,
              "reserved_final_courses_untouched": [1440000, 1440149],
              "interpretation": "Verifies all four trainers, checkpoint loads, full simulator episodes, matched evaluation and output generation. It cannot establish a navigation advantage or prevention of late collapse."}
    save_json(output / "SMOKE_ONLY.json", notice)
    print("Integration run complete. See contribution/results/local_smoke/results.json.")
    return result


if __name__ == "__main__":
    main()
