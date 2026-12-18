"""Score the same candidate batches and executed actions with both GRUs."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.env import DreamNavEnv
from dreamnav.evaluate import Controller, run_episode
from dreamnav.planner import CEMPlanner


class ComparedPlanner(CEMPlanner):
    def _rollout(self, observation, actions):
        result = super()._rollout(observation, actions)
        if self.record:
            other_scores = self.frozen._rollout(observation, actions)[0]
            self.valid[0] += int(torch.isfinite(other_scores).sum())
            self.valid[1] += int(torch.isfinite(result[0]).sum())
        return result

    def act(self, obs):
        self.valid = [0, 0]
        return super().act(obs)


class ReplayController(Controller):
    def reset(self):
        super().reset()
        self.planner.frozen.reset()
        self.rows = []

    @torch.inference_mode()
    def update(self, obs, action, info):
        p = self.planner
        if p.record:
            row = dict(step=len(self.rows) + 1, collision=int(info["collision"]),
                       fallback=int(p.last_predictions is None),
                       frozen_valid=p.valid[0], adapted_valid=p.valid[1])
            for name, planner in (("frozen", p.frozen), ("adapted", p)):
                _, logits, _ = planner.model.step(torch.as_tensor(obs)[None],
                                                  torch.as_tensor(action)[None], planner.hidden)
                row[name + "_risk"] = float(torch.sigmoid(logits).item())
            self.rows.append(row)
            p.frozen.observe_transition(obs, action, info["goal_changed"])
        super().update(obs, action, info)


def replay(previous, output):
    torch.set_num_threads(1)
    def records(name):
        with (previous / f"eval-blocked-{name}/episodes.csv").open() as stream:
            return {int(r["layout_id"]): r for r in csv.DictReader(stream)}
    frozen, adapted = records("frozen"), records("blocked")
    targets = {k for k in frozen if frozen[k]["timeout"] == adapted[k]["collision"] == "True"}
    if targets != {2000101, 2000105, 2000116, 2000119}:
        raise ValueError(f"Unexpected reference maps: {targets}")
    cfg, mpc = EnvConfig(scenario="blocked"), MPCConfig(horizon=10)
    ctrl = ReplayController("mpc", cfg, previous/"adapt-blocked/world.pt", mpc, seed=100)
    ctrl.planner = ComparedPlanner(ctrl.planner.model, cfg, mpc, seed=100)
    ctrl.planner.frozen = Controller("mpc", cfg, "runs/world/world.pt", mpc, seed=100).planner
    env = DreamNavEnv(cfg)
    report = ["Both models score the adapted flight history, executed action and sampled sequences.",
              "Valid counts include repeated candidates across four CEM iterations (512 entries per decision).",
              "", "| Map | Impact step | Fallback at impact | Frozen / adapted valid | Frozen / adapted next-step risk |",
              "|---|---:|---:|---|---|"]
    rows = []
    try:
        with np.load(previous/"eval-blocked-blocked/trajectories.npz") as paths:
            for index, seed in enumerate(range(2000100, max(targets) + 1)):
                ctrl.planner.record = seed in targets
                episode, path = run_episode(env, ctrl, seed)
                np.testing.assert_allclose(path, paths[f"mpc_{index}"], rtol=0, atol=1e-5)
                if episode["fallbacks"] != int(adapted[seed]["fallbacks"]):
                    raise ValueError(f"Fallback count mismatch on {seed}")
                if seed in targets:
                    final = ctrl.rows[-1]
                    assert final["collision"] and sum(r["collision"] for r in ctrl.rows) == 1
                    rows.extend(dict(layout_id=seed, **r) for r in ctrl.rows)
                    report.append(f"| {seed} | {final['step']} | {final['fallback']} | "
                                  f"{final['frozen_valid']} / {final['adapted_valid']} | "
                                  f"{final['frozen_risk']:.4f} / {final['adapted_risk']:.4f} |")
    finally:
        env.close()
        ctrl.close()
    with (output/"paired-decisions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (output/"report.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
