"""Compare sparse and blocked GRU fine-tuning with the same optimizer budget."""
import csv
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

from dreamnav.config import EnvConfig, MPCConfig, save_json
from dreamnav.data import collect, EpisodeWindows, read_episodes
from dreamnav.evaluate import evaluate
from dreamnav.model import load_world_model
from dreamnav.train import batch_loss, seed_everything


def fine_tune(scenario, data, output, original, weight):
    seed_everything(0)
    model, metadata = load_world_model(original)
    model.train()
    episodes = read_episodes(data / "train")
    ids = {int(ep["layout_id"]) for ep in episodes}
    assert ids.isdisjoint(metadata["train_layout_ids"]) and all(0 <= i < 1000000 for i in ids)
    windows = EpisodeWindows(episodes, 32)
    loader = DataLoader(windows, batch_size=64, shuffle=True, drop_last=True)
    if not len(loader):
        raise ValueError("Too few full batches for adaptation")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    losses = []
    while len(losses) < 200:
        for batch in loader:
            loss = batch_loss(model, batch, weight, rollout_steps=5)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite adaptation loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(loss.item())
            if len(losses) == 200:
                break
    total = sum(len(ep["actions"]) for ep in episodes)
    metadata.update(model=model.state_dict(), train_layout_ids=sorted(ids | set(metadata["train_layout_ids"])),
                    train_transitions=metadata["train_transitions"] + total)
    # The original best epoch and validation loss belong only to the parent checkpoint.
    metadata.pop("val_loss", None)
    metadata.pop("epoch", None)
    metadata["adaptation"] = dict(scenario=scenario, steps=len(losses), transitions=total, seed=0)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(metadata, output / "world.pt")
    save_json(output / "adaptation.json", dict(**metadata["adaptation"], losses=losses,
              collision_positives=int(sum(ep["collisions"].sum() for ep in episodes)),
              positive_weight=weight.item(), batch_size=64, learning_rate=1e-4))


def run(output):
    original = Path("runs/world/world.pt")
    weight = torch.tensor(json.loads(Path("runs/world/training.json").read_text())["positive_weight"])
    models = {"frozen": original}
    for scenario in ("sparse", "blocked"):
        folder = output / f"adapt-{scenario}"
        data = output.parent.parent / "training-data" / output.name / scenario
        manifest = collect(data, EnvConfig(scenario=scenario), "train", transitions=12000, seed=50028)
        fine_tune(scenario, data, folder, original, weight)
        save_json(folder / "collection.json", manifest)
        models[scenario] = folder / "world.pt"
    lines = ["| Model | Scenario | Success / 30 | Collision | Timeout | Fallbacks |",
             "|---|---|---:|---:|---:|---:|"]
    for scenario in ("blocked", "sparse"):
        for name, checkpoint in models.items():
            folder = output / f"eval-{scenario}-{name}"
            evaluate(EnvConfig(scenario=scenario), folder, ["mpc"], world=checkpoint,
                     mpc_config=MPCConfig(horizon=10), episodes=30, seed=100, split="test")
            with (folder / "episodes.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert [int(r["layout_id"]) for r in rows] == list(range(2000100, 2000130))
            counts = [sum(r[key] == "True" for r in rows) for key in ("success", "collision", "timeout")]
            assert sum(counts) == 30
            lines.append(f"| {name} | {scenario} | {counts[0]} | {counts[1]} | {counts[2]} | "
                         f"{sum(int(r['fallbacks']) for r in rows)} |")
    (output / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
