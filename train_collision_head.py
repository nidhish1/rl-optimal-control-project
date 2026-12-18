"""Refit only the collision readout on transitions from the fixed adapted MPC."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from dreamnav.config import EnvConfig, MPCConfig, save_json
from dreamnav.env import DreamNavEnv
from dreamnav.evaluate import Controller, evaluate
from dreamnav.model import load_world_model


@torch.inference_mode()
def collect(checkpoint, start, episodes):
    cfg = EnvConfig(scenario="blocked")
    ctrl = Controller("mpc", cfg, checkpoint, MPCConfig(), seed=0)
    env = DreamNavEnv(cfg)
    features, labels, layouts = [], [], []
    try:
        for layout in range(start, start + episodes):
            obs, _ = env.reset(seed=layout)
            ctrl.reset()
            while True:
                action = ctrl.act(obs)
                # For this one-layer GRU, the last hidden state is the collision-head input.
                _, _, hidden = ctrl.planner.model.step(torch.from_numpy(obs)[None],
                    torch.from_numpy(action)[None], ctrl.planner.hidden)
                next_obs, _, done, truncated, info = env.step(action)
                features.append(hidden[0, 0].numpy().copy())
                labels.append(int(info["collision"]))
                layouts.append(layout)
                ctrl.update(obs, action, info)
                obs = next_obs
                if done or truncated:
                    break
    finally:
        env.close()
        ctrl.close()
    return np.stack(features), np.array(labels, dtype=np.float32), np.array(layouts)


def metrics(probabilities, labels):
    positive = labels == 1
    result = {"samples": len(labels), "positives": int(positive.sum()),
              "brier": float(np.mean((probabilities-labels)**2))}
    for threshold in (.5, .85):
        predicted = probabilities > threshold
        hits = int((positive & predicted).sum())
        result[str(threshold)] = {
            "recall": hits / int(positive.sum()) if positive.any() else None,
            "precision": hits / int(predicted.sum()) if predicted.any() else None,
            "false_positives": int((predicted & ~positive).sum())}
    return result


def run(reference, out):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    prior = reference / "adapt-blocked/world.pt"
    model, metadata = load_world_model(prior)
    train_ids = set(range(60000, 60096))
    if train_ids.intersection(metadata["train_layout_ids"]):
        raise ValueError("Head training layouts overlap prior training")
    x, y, _ = collect(prior, 60000, 96)
    vx, vy, ids = collect(prior, 1000300, 30)
    if not 0 < y.sum() < len(y):
        raise ValueError("Both collision and ordinary transitions are needed")
    x, y, vx = map(torch.from_numpy, (x, y, vx))
    model.requires_grad_(False)
    head = model.collision.requires_grad_(True)
    before = head(vx).detach().sigmoid().flatten().numpy()
    opt = torch.optim.Adam(head.parameters(), lr=.001)
    for _ in range(200):
        loss = F.binary_cross_entropy_with_logits(head(x).flatten(), y, pos_weight=torch.tensor(20.))
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = head(vx).detach().sigmoid().flatten().numpy()
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, metadata["model"][k])}
    if changed != {"collision.weight", "collision.bias"}:
        raise ValueError(f"Unexpected modified parameters: {changed}")
    metadata["model"] = model.state_dict()
    metadata["train_layout_ids"] = sorted(train_ids.union(metadata["train_layout_ids"]))
    metadata["train_transitions"] += len(y)
    metadata["head_training"] = dict(steps=200, lr=.001, samples=len(y), positives=int(y.sum()), seed=0)
    new = out / "world-head.pt"
    torch.save(metadata, new)
    validation = {"parent": metrics(before, vy), "head": metrics(after, vy)}
    save_json(out/"diagnostics.json", dict(training=metadata["head_training"], validation=validation))
    with (out/"validation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layout", "collision", "parent_risk", "head_risk"])
        w.writerows(zip(ids, vy, before, after))
    report = ["| Scene | Model | Success / 30 | Collision | Timeout | Fallbacks |",
              "|---|---|---:|---:|---:|---:|"]
    for scene in ("sparse", "blocked"):
        for name, checkpoint in (("parent", prior), ("head", new)):
            folder = out/f"{scene}-{name}"
            evaluate(EnvConfig(scenario=scene), folder, ["mpc"], world=checkpoint,
                     mpc_config=MPCConfig(), episodes=30, seed=300)
            with (folder/"episodes.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert [int(r["layout_id"]) for r in rows] == list(range(2000300,2000330))
            counts = [sum(r[k]=="True" for r in rows) for k in ("success","collision","timeout")]
            assert sum(counts) == 30
            report.append(f"| {scene} | {name} | {counts[0]} | {counts[1]} | {counts[2]} | "
                          f"{sum(int(r['fallbacks']) for r in rows)} |")
    (out/"report.md").write_text("\n".join(report)+"\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
