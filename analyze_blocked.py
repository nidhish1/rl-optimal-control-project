"""Analyze saved blocked-path episodes; no simulator or checkpoints required."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from dreamnav.config import EnvConfig
from dreamnav.layout import make_layout


def analyze(folder, output):
    output.mkdir(parents=True, exist_ok=True)
    config = EnvConfig(**json.loads((folder / "summary.json").read_text())["env_config"])
    first = json.loads((folder / "first_course.json").read_text())
    rows = list(csv.DictReader((folder / "episodes.csv").open()))
    data = []
    examples = {}
    with np.load(folder / "trajectories.npz") as tracks:
        for row in rows:
            seed, controller = int(row["layout_id"]), row["controller"]
            start, goals, boxes, _ = make_layout(config, seed)
            if seed == first["layout_id"]:
                np.testing.assert_allclose(goals, first["goals"])
                for (c, h), saved in zip(boxes, first["obstacles"]):
                    np.testing.assert_allclose(c, saved["center"])
                    np.testing.assert_allclose(h, saved["half_extents"])
            original = make_layout(EnvConfig(scenario="sparse", waypoints=config.waypoints), seed)[2]
            (center, half), = [box for box, other in zip(boxes, original)
                              if not np.array_equal(box[0], other[0])]
            path = tracks[f"{controller}_{seed - first['layout_id']}"]
            np.testing.assert_allclose(path[0], start)
            steps = len(path) - 1
            assert steps == round(float(row["duration_s"]) * config.navigation_hz)
            outcome = "success" if row["success"] == "True" else "collision" if row["collision"] == "True" else "timeout"
            data.append(dict(controller=controller, layout_id=seed, outcome=outcome,
                             waypoints=int(row["waypoints_reached"]), steps=steps, fallbacks=int(row["fallbacks"]),
                             duration_s=row["duration_s"],
                             end_gap_m=np.linalg.norm(np.maximum(abs(path[-1] - center) - half, 0)),
                             final_5s_axis_span_m=np.ptp(path[-51:], axis=0).max() if steps >= 50 else ""))
            if controller == "mpc" and outcome not in examples:
                examples[outcome] = seed
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True, sharey=True)
        for ax, outcome in zip(axes, ("success", "collision", "timeout")):
            seed = examples[outcome]
            start, goals, boxes, _ = make_layout(config, seed)
            for c, h in boxes:
                ax.add_patch(Rectangle(c[:2]-h[:2], * (2*h[:2]), color="#9aa6b2", alpha=.7))
            for name, color in (("guided", "#11875d"), ("mpc", "#185cbe"), ("ppo", "#c04523")):
                path = tracks[f"{name}_{seed - first['layout_id']}"]
                reached = np.flatnonzero(np.linalg.norm(path-goals[0], axis=1) < config.goal_radius)
                if len(reached):
                    path = path[:reached[0]+1]
                ax.plot(*path[:, :2].T, color=color, label=name.upper(), lw=2)
                ax.scatter(*path[-1,:2], color=color, s=22, zorder=4)
            ax.scatter(*goals[0,:2], marker="*", s=100, color="black", label="Waypoint 1")
            ax.set(xlim=(-3.65,-.55), ylim=(-.9,1.85), aspect="equal",
                   title=f"{seed}  |  MPC {outcome}", xlabel="World x (m)")
        axes[0].set_ylabel("World y (m)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
        fig.tight_layout(rect=(0,.10,1,1))
        fig.savefig(output/"first-leg.png", dpi=160)
        plt.close(fig)
    assert len({(r["controller"], r["layout_id"]) for r in data}) == len(data) == 90
    with (output/"episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), Path(sys.argv[2]))
