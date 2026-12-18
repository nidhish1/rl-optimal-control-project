"""Plot the supplied team's phase-13 records; no new experiment is run.

Run from the project root:
    python contribution/plot_team_results.py

Only curves13.json and score13.json are read. The development curves select
the earlier checkpoint by maximum recorded goal progress; the right panel
reads its separately recorded fresh-course result from score13.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_figure(project_root: Path, output: Path) -> None:
    source = project_root / "docs/phases/13-frozen-gru-speed"
    curves = json.loads((source / "curves13.json").read_text())
    scores = json.loads((source / "score13.json").read_text())
    colors = ["#007C83", "#BB6800", "#875694"]
    ink, muted, grid = "#172A38", "#52616B", "#E3E8EC"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.edgecolor": "#CAD3DA",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.8, 7.5))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.255, top=0.715, wspace=0.29)
    fig.suptitle("Why investigate this training method?", x=0.075, y=0.95,
                 ha="left", fontsize=24, fontweight="bold")
    fig.text(0.075, 0.886, "Direct-gradient training in a learned simulator",
             fontsize=15, color=ink)
    fig.text(0.075, 0.847, "Team's supplied phase 13 records  |  December 4, 2026",
             fontsize=11, color=muted)

    selected, finals, populations = [], [], []
    for seed, color in enumerate(colors):
        run = f"bwm-s{seed}"
        rows = sorted((row for row in curves["runs"][run] if row["in_curve"]),
                      key=lambda row: row["minute"])
        if not rows:
            raise ValueError(f"No development curve for {run}")
        x = [row["minute"] for row in rows]
        y = [row["gp"] for row in rows]
        left.plot(x, y, marker="o", markersize=4.5, linewidth=2.25,
                  color=color, label=f"Run {seed + 1}")
        peak = max(rows, key=lambda row: row["gp"])
        left.scatter([peak["minute"]], [peak["gp"]], s=125, facecolors="white",
                     edgecolors=color, linewidth=2.2, zorder=5)
        early = scores["table"][f"fresh/{run}-sel"]
        final = scores["table"][f"fresh/{run}"]
        if early["n"] != final["n"] or early["n"] != 150:
            raise ValueError("Expected matched 150-course records")
        populations.append(early["n"])
        selected.append(round(early["S"] * early["n"]))
        finals.append(round(final["S"] * final["n"]))

    left.set_title("1. More training reduced navigation progress",
                   loc="left", pad=27, fontsize=12.5, fontweight="bold")
    left.set_xlim(0, 29)
    left.set_ylim(0, 1)
    left.set_xticks([0, 5, 10, 15, 20, 25])
    left.set_yticks(np.linspace(0, 1, 6))
    left.set_xlabel("Training time (minutes; includes setup)", labelpad=10)
    left.set_ylabel("Goal progress: 0 = none, 1 = full progress", labelpad=10)
    left.grid(axis="y", color=grid, linewidth=0.8)
    left.set_axisbelow(True)
    left.legend(loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=3,
                frameon=False, fontsize=9.5, handlelength=1.5, columnspacing=1.25,
                borderaxespad=0)
    left.text(0.0, -0.22, "Each line is an independently trained policy.\n"
              "Hollow circles mark each run's best saved version.\n"
              "Progress was measured on 50 development courses.",
              transform=left.transAxes, va="top", fontsize=10, color=muted, linespacing=1.5)

    positions = np.arange(3)
    width = 0.32
    earlier_color, final_color = "#007C83", "#A8B2BA"
    bars_early = right.bar(positions - width / 2, selected, width,
                           color=earlier_color, label="Earlier selected policy")
    bars_final = right.bar(positions + width / 2, finals, width,
                           color=final_color, label="Final policy")
    for bar, value in zip(bars_early, selected):
        right.text(bar.get_x() + bar.get_width() / 2, value + 5, str(value),
                   ha="center", va="bottom", fontsize=15, fontweight="bold", color=earlier_color)
    for bar, value in zip(bars_final, finals):
        center = bar.get_x() + bar.get_width() / 2
        right.plot([center - width * 0.42, center + width * 0.42], [0, 0],
                   color=final_color, linewidth=5, solid_capstyle="butt", clip_on=False)
        right.text(center, value + 5, str(value), ha="center", va="bottom",
                   fontsize=15, fontweight="bold", color="#626F79")
    right.set_title("2. Final policies completed zero fresh courses",
                    loc="left", pad=27, fontsize=12.5, fontweight="bold")
    right.set_xticks(positions, ["Run 1", "Run 2", "Run 3"])
    right.set_ylim(0, 150)
    right.set_yticks([0, 30, 60, 90, 120, 150])
    right.set_ylabel("Successful flights out of 150", labelpad=10)
    right.grid(axis="y", color=grid, linewidth=0.8)
    right.set_axisbelow(True)
    right.legend(loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=2,
                 frameon=False, fontsize=9.5, handlelength=1.2, columnspacing=1.0,
                 borderaxespad=0)
    right.text(0.0, -0.22, "Earlier policies were chosen on development courses.\n"
               "Both saved versions then flew the same 150 fresh courses.\n"
               "The earlier versions completed 98, 103 and 100 flights.",
               transform=right.transAxes, va="top", fontsize=10, color=muted, linespacing=1.5)

    fig.text(0.075, 0.065, "HISTORICAL TEAM RESULTS ONLY  |  No result from the proposed correction is shown.",
             fontsize=10, color=ink, fontweight="bold")
    fig.text(0.075, 0.029,
             "Sources: docs/phases/13-frozen-gru-speed/curves13.json and score13.json",
             fontsize=9, color=muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Created {output}")
    print(f"Fresh-course successes: earlier={selected}; final={finals}; courses={populations}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.project_root / "contribution/results/team_recorded_results.png"
    make_figure(args.project_root, output)


if __name__ == "__main__":
    main()
