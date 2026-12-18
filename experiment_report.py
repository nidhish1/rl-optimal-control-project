"""Summarize completed paired DreamNav evaluations using only the standard library."""
import csv
from pathlib import Path
from statistics import mean, median
import sys


def episodes(path, controller):
    with path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["controller"] == controller]
    by_map = {int(r["layout_id"]): r for r in rows}
    if len(rows) != 30 or set(by_map) != set(range(2000000, 2000030)):
        raise ValueError(f"Incomplete or duplicate maps in {path} for {controller}")
    return by_map


def summarize(rows):
    successes = [r for r in rows if r["success"] == "True"]
    def fmt(key, sample):
        return f"{mean(float(r[key]) for r in sample):.3f}" if sample else "—"
    values = [len(rows), sum(int(r["waypoints_reached"]) >= 1 for r in rows), len(successes),
              sum(r["collision"] == "True" for r in rows), sum(r["timeout"] == "True" for r in rows),
              fmt("duration_s", successes), fmt("path_length_m", successes), fmt("latency_mean_ms", rows)]
    return " | ".join(map(str, values))


def report(mode, root):
    lines = ["| 配置 | 回合 | 到达第一航点 | 全程成功 | 碰撞 | 超时 | 成功回合用时 (s) | 成功回合路径 (m) | act 均值 (ms) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    if mode == "horizon":
        data = {}
        for h in (5, 10, 20):
            data[h] = episodes(root / f"H{h}/episodes.csv", "mpc")
            lines.append(f"| H={h} | {summarize(data[h].values())} |")
        diffs = [round(float(r["duration_s"]) - float(data[10][k]["duration_s"]), 6)
                 for k, r in data[5].items() if r["success"] == data[10][k]["success"] == "True"]
        if diffs:
            lines += ["", f"H=5 相对 H=10，在共同成功地图上更快 / 持平 / 更慢为 "
                      f"{sum(d < 0 for d in diffs)} / {diffs.count(0)} / {sum(d > 0 for d in diffs)}，"
                      f"配对时间差中位数 {median(diffs):+.2f} s。"]
    elif mode == "blocked":
        for scenario in ("sparse", "blocked"):
            for controller in ("guided", "mpc", "ppo"):
                rows = episodes(root / scenario / "episodes.csv", controller)
                lines.append(f"| {scenario} / {controller} | {summarize(rows.values())} |")
    else:
        raise ValueError(mode)
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    report(sys.argv[1], Path(sys.argv[2]))
