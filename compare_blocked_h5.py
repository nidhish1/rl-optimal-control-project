"""Compare H=5 flights with job 24418300 on the same maps and checkpoint."""
import csv
import hashlib
import json
from pathlib import Path
import sys


def read_rows(folder):
    with (folder/"episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["layout_id"]) for r in rows] != list(range(2000300, 2000330)):
        raise ValueError(f"Unexpected test maps in {folder}")
    return rows


def outcome(row):
    status, = [key for key in ("success", "collision", "timeout") if row[key] == "True"]
    return status


def summarize(reference, out):
    report = ["| Scene | Horizon | Success | Collision | Timeout | Fallbacks | Decisions |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    with (out/"paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scenario","layout_id","H10","H5","fallbacks_H10","fallbacks_H5"])
        for scene in ("blocked", "sparse"):
            old = read_rows(reference/f"{scene}-head")
            new = read_rows(out/scene)
            for horizon, rows in ((10, old), (5, new)):
                statuses = [outcome(r) for r in rows]
                values = [statuses.count(k) for k in ("success", "collision", "timeout")]
                decisions = sum(round(float(r["duration_s"])*10) for r in rows)
                fallbacks = sum(int(r["fallbacks"]) for r in rows)
                report.append(f"| {scene} | {horizon} | {values[0]} | {values[1]} | {values[2]} | {fallbacks} | {decisions} |")
            for a,b in zip(old,new):
                writer.writerow([scene,a["layout_id"],outcome(a),outcome(b),a["fallbacks"],b["fallbacks"]])
    (out/"report.md").write_text("\n".join(report)+"\n", encoding="utf-8")


def run(reference, out):
    from dreamnav.config import EnvConfig, MPCConfig
    from dreamnav.evaluate import evaluate

    weights = reference/"world-head.pt"
    (out/"world-head.sha256").write_text(hashlib.sha256(weights.read_bytes()).hexdigest()+"\n")
    for scene in ("blocked", "sparse"):
        source = json.loads((reference/f"{scene}-head"/"summary.json").read_text())
        config = EnvConfig(**source["env_config"])
        planner = dict(source["mpc_config"])
        assert config.scenario == scene and planner["horizon"] == 10
        planner["horizon"] = 5
        evaluate(config, out/scene, ["mpc"], world=weights, mpc_config=MPCConfig(**planner),
                 episodes=30, seed=300, split="test")
    summarize(reference, out)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
