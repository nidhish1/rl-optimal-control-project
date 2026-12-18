"""Audit paired results from saved episode tables, with no simulator or dependencies."""
import csv
import json
import math
import statistics
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
OUTCOMES = ("success", "collision", "timeout")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(study, start, count, arms):
    groups = {arm: {} for arm in arms.split()}
    with (DATA / f"p{study}.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["layout_id"])
            group = groups[row["arm"]]
            require(key not in group, (study, key, "duplicate"))
            flags = [row[k] for k in OUTCOMES]
            require(sorted(flags) == ["False", "False", "True"], (study, key, flags))
            group[key] = row
    for arm, group in groups.items():
        require(set(group) == set(range(start, start + count)), (study, arm, "IDs"))
    return groups


def paired(a, b, outcome="success"):
    x, y = [sum(u[i][outcome] == "True" and v[i][outcome] == "False" for i in u)
            for u, v in ((a, b), (b, a))]
    n = x + y
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2**n)
    return x, y, p


def main():
    trials = {
        7: read(7, 2001100, 100, "h10 h5 low k5"),
        9: read(9, 2001300, 100, "h10 low clip"),
        11: read(11, 2001500, 100, "short0 short1 short2 clip0 clip1 clip2"),
        12: read(12, 2001600, 200, "128x4 64x2"),
        13: read(13, 2001800, 400, "128x4 64x4 128x2 64x2 ppo"),
    }
    archived = json.loads((DATA / "p13-results.json").read_text())
    print("Study  arm       success collision timeout   median ms")
    for study, arms in trials.items():
        for arm, rows in arms.items():
            totals = [sum(r[k] == "True" for r in rows.values()) for k in OUTCOMES]
            ms = statistics.median(float(r["latency_mean_ms"]) for r in rows.values())
            print(f"P{study:<4}  {arm:<9}", *(f"{n:>7}" for n in totals), f"{ms:>11.3f}")
            if study == 13:
                ref = archived["arms"][arm]
                require(totals == [ref[k] for k in OUTCOMES], (arm, "totals"))
                require(math.isclose(ms, ref["median_ms"]), (arm, "timing"))
    checks = [
        (7, "low", "h10", "success", 49, 4),
        (9, "clip", "h10", "success", 41, 3),
        (11, "short2", "short0", "collision", 1, 39),
        (11, "clip2", "clip0", "collision", 3, 33),
        (12, "64x2", "128x4", "success", 6, 23),
        (13, "64x4", "128x2", "success", 51, 31),
        (13, "ppo", "128x4", "success", 40, 6),
    ]
    for study, left, right, outcome, expected_x, expected_y in checks:
        x, y, p = paired(trials[study][left], trials[study][right], outcome)
        require((x, y) == (expected_x, expected_y), (study, left, right))
        print(f"P{study} {outcome} {left} vs {right}: {x}/{y}, p={p:.8g}")
    print("Verified all 3,700 closed-loop episodes and seven paired contrasts.")


if __name__ == "__main__":
    main()
