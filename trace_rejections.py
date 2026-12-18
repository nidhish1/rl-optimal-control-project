"""First failing prediction step and joint rule mask for every candidate entry."""
import csv
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.planner import CEMPlanner


class RejectionPlanner(CEMPlanner):
    names = ("nonfinite", "goal_delta", "speed", "range_low", "range_high")

    def _rollout(self, observation, actions):
        counts = Counter()

        def inspect(step, valid_before, passed):
            code = sum((~mask).long() << i for i, mask in enumerate(passed))
            newly_invalid = code[valid_before & (code != 0)].tolist()
            counts.update((step, mask) for mask in newly_invalid)

        scores, predictions, risks = super()._rollout(observation, actions, inspect)
        valid = int(torch.isfinite(scores).sum())
        extra = len(scores) - valid - counts.total()
        if extra < 0:
            raise ValueError("A candidate was counted twice")
        if extra:
            counts[(0, -1)] = extra  # Passed all checks, final score was nonfinite.
        if valid:
            counts[(0, 0)] = valid
        self.counts.update(counts)
        return scores, predictions, risks

    def act(self, observation):
        self.counts = Counter()
        action = super().act(observation)
        self.trace.append(self.counts)
        return action

    @classmethod
    def label(cls, mask):
        if mask == -1:
            return "nonfinite_score"
        return "+".join(name for i, name in enumerate(cls.names) if mask & (1 << i)) or "valid"


def replay(reference, out):
    from dreamnav.env import DreamNavEnv
    from dreamnav.evaluate import Controller, run_episode

    torch.set_num_threads(1)
    cfg, mpc = EnvConfig(scenario="blocked"), MPCConfig(horizon=10)
    ctrl = Controller("mpc", cfg, reference/"world-head.pt", mpc, seed=300)
    prior = reference/"blocked-head"
    with (prior/"episodes.csv").open() as f:
        expected = {int(r["layout_id"]): r for r in csv.DictReader(f)}
    env = DreamNavEnv(cfg)
    try:
        with np.load(prior/"trajectories.npz") as paths:
            for i in range(10):
                seed = 2000300 + i
                if seed == 2000309:
                    # Preserve the random stream consumed on the previous nine maps.
                    previous = ctrl.planner
                    ctrl.planner = RejectionPlanner(previous.model, cfg, mpc, seed=300)
                    ctrl.planner.generator.set_state(previous.generator.get_state())
                    ctrl.planner.trace = []
                episode, path = run_episode(env, ctrl, seed)
                np.testing.assert_allclose(path, paths[f"mpc_{i}"], atol=1e-5, rtol=0)
                if episode["fallbacks"] != int(expected[seed]["fallbacks"]):
                    raise ValueError(f"Replay mismatch on {seed}")
    finally:
        env.close()
        ctrl.close()
    trace = ctrl.planner.trace
    invalid = [not row[(0, 0)] for row in trace]
    if len(trace) != 600 or sum(invalid) != 569 or not all(invalid[-567:]) or invalid[-568]:
        raise ValueError("Replay does not reproduce the recorded rejection streak")
    total = Counter()
    with (out/"first-failures.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("decision_1based", "all_invalid", "rollout_step_1based", "first_failure_combination", "entries"))
        for decision, counts in enumerate(trace, 1):
            assert counts.total() == mpc.candidates * mpc.iterations
            if invalid[decision-1]:
                total.update(counts)
            for (step, mask), n in sorted(counts.items()):
                w.writerow((decision, int(invalid[decision-1]), step, RejectionPlanner.label(mask), n))
    lines = ["Layout 2000309, matched history. All-invalid decisions only.",
             "", "| First failure step | Rule combination | Candidate entries | Share |",
             "|---:|---|---:|---:|"]
    for (step, mask), n in sorted(total.items(), key=lambda item: -item[1]):
        lines.append(f"| {step} | {RejectionPlanner.label(mask)} | {n} | {n/total.total():.2%} |")
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
