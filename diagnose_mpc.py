"""Replay the first three blocked maps with the original planner RNG stream."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.planner import CEMPlanner


class TracedPlanner(CEMPlanner):
    def _rollout(self, observation, actions):
        result = super()._rollout(observation, actions)
        self.valid_count += int(torch.isfinite(result[0]).sum())
        return result

    def act(self, obs):
        self.valid_count = 0
        previous = self.fallbacks
        action = super().act(obs)
        reason = "planned"
        if self.fallbacks > previous:
            if not np.isfinite(obs).all():
                reason = "invalid_observation"
            elif self.valid_count == 0:
                reason = "no_valid_sequence"
            else:
                reason = "first_step_risk"
        self.trace.append((len(self.trace), reason, self.valid_count))
        return action


def replay(reference, output, head_timeouts=False):
    from dreamnav.env import DreamNavEnv
    from dreamnav.evaluate import Controller, run_episode

    checkpoint = reference / "world-head.pt" if head_timeouts else "runs/world/world.pt"
    planner_seed = 300 if head_timeouts else 0
    if head_timeouts:
        reference = reference / "blocked-head"
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    config = EnvConfig(scenario="blocked")
    ctrl = Controller("mpc", config, checkpoint, MPCConfig(), seed=planner_seed)
    ctrl.planner = TracedPlanner(ctrl.planner.model, config, MPCConfig(), seed=planner_seed)
    env = DreamNavEnv(config)
    lines = ["| 地图 | 与原轨迹匹配 | 无有效序列 | 首步风险过高 | 输入非有限 |",
             "|---|---|---:|---:|---:|"]
    with (reference/"episodes.csv").open() as f:
        expected = {int(r["layout_id"]): r for r in csv.DictReader(f) if r["controller"] == "mpc"}
    targets = ({s for s, r in expected.items() if r["timeout"] == "True"}
               if head_timeouts else set(range(2000000, 2000003)))
    first = 2000000 + planner_seed
    if head_timeouts and (len(targets) != 13 or sum(int(expected[s]["fallbacks"]) for s in targets) != 7192):
        raise ValueError("Unexpected reference timeout count or fallback total")
    totals = np.zeros(3, dtype=int)
    try:
        with np.load(reference/"trajectories.npz") as tracks, (output/"decisions.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("layout_id", "step", "decision", "valid_sequences_across_iterations"))
            for index in range(max(targets) - first + 1):
                seed = first + index
                ctrl.planner.trace = []
                row, path = run_episode(env, ctrl, seed)
                prior = tracks[f"mpc_{index}"]
                match = (path.shape == prior.shape and np.allclose(path, prior, atol=1e-5, rtol=0)
                         and row["fallbacks"] == int(expected[seed]["fallbacks"]))
                if head_timeouts and (not match or row["timeout"] != (seed in targets)):
                    raise ValueError(f"Replay mismatch on layout {seed}")
                if seed not in targets:
                    continue
                reasons = [reason for _, reason, _ in ctrl.planner.trace]
                counts = [reasons.count(kind) for kind in ("no_valid_sequence", "first_step_risk", "invalid_observation")]
                assert sum(counts) == row["fallbacks"]
                totals += counts
                writer.writerows((seed, *step) for step in ctrl.planner.trace)
                cells = [f"{n} ({n/sum(counts):.1%})" if head_timeouts else str(n) for n in counts]
                lines.append(f"| {seed} | {'是' if match else '否'} | " + " | ".join(cells) + " |")
    finally:
        env.close()
        ctrl.close()
    if head_timeouts:
        assert totals.sum() == 7192
        lines.append("| 合计 | 是 | " + " | ".join(f"{n} ({n/totals.sum():.1%})" for n in totals) + " |")
    (output/"report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]), "--head-timeouts" in sys.argv[3:])
