"""Turn saved study measurements into a readable report; never run experiments."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path


LABELS = {
    "legacy": "Original training rule",
    "conditional": "Future-reward correction",
    "weighted": "Training-weight change",
    "conditional_weighted": "Both changes",
}


def _read_optional(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def _rows(result, key, path):
    """JSON is the primary record; CSV supports older exported summaries."""
    if key in result:
        return result[key]
    if path.is_file():
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))
    return []


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _integer(value):
    value = _number(value)
    return int(value) if value is not None and value.is_integer() else None


def _text(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def _label(value):
    return LABELS.get(value, _text(value))


def _link(root, relative, label=None):
    relative = str(relative)
    label = _text(label or relative)
    target = (root / relative).resolve()
    if target.is_relative_to(root) and target.exists():
        return f"[{label}](<{relative}>)"
    return f"`{_text(relative)}` (file absent from this copy)"


def _course_text(spec, fallback=None):
    count = _integer(spec.get("episodes", fallback))
    if count is None:
        return "The number of courses is not recorded."
    text = f"{count} courses per policy"
    ids = spec.get("layout_ids", [])
    if ids:
        if len(ids) <= 4:
            text += " (course IDs " + ", ".join(map(str, ids)) + ")"
        elif ids == list(range(ids[0], ids[0] + len(ids))):
            text += f" (course IDs {ids[0]}–{ids[-1]})"
    if spec.get("max_steps") is not None:
        text += f", with at most {spec['max_steps']} simulator steps per flight"
    return text + "."


def _aggregate(rows, field):
    counts = [_integer(row.get("episodes")) for row in rows]
    rates = [_number(row.get(field)) for row in rows]
    if not rows or any(n is None or n <= 0 for n in counts) or any(r is None for r in rates):
        return None, None
    total = sum(counts)
    return sum(n * r for n, r in zip(counts, rates)) / total, total


def _outcomes(rows, field):
    rate, total = _aggregate(rows, field)
    if rate is None:
        return "Not recorded"
    events = rate * total
    if abs(events - round(events)) < 1e-6:
        return f"{round(events)} / {total} ({100 * rate:.1f}%)"
    # A rounded rate is insufficient evidence for an exact event count.
    return f"{100 * rate:.1f}% of {total} flights (count not recoverable)"


def _comparison_text(stats, integration):
    interval = stats.get("ci95")
    if integration:
        return "Integration-test result; no performance conclusion."
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        return "An uncertainty interval was not recorded."
    low, high = map(_number, interval)
    if low is None or high is None:
        return "An uncertainty interval was not recorded."
    if low > 0:
        return "Higher success on the evaluated courses; the interval excludes zero."
    if high < 0:
        return "Lower success on the evaluated courses; the interval excludes zero."
    return "The interval includes zero; it does not establish a difference."


def write_study_report(root):
    """Write REPORT.md from results.json and its recorded study metadata.

    The evaluation module verifies evidence before writing results.json. This
    renderer reports that evidence and does not replace provenance verification.
    It also works on archived summaries without importing Torch or the simulator.
    """
    root = Path(root).resolve()
    result = json.loads((root / "results.json").read_text())
    smoke = _read_optional(root / "SMOKE_ONLY.json")
    integration = bool(smoke) or root.name == "local_smoke"
    development = _rows(result, "development", root / "development_curves.csv")
    confirmation = _rows(result, "confirmation", root / "confirmation_table.csv")
    frozen = _read_optional(root / "frozen_study.json")
    dev_spec = _read_optional(root / "development_spec.json") or frozen.get("development_spec", {})
    final_spec = frozen.get("final_spec", {})
    runs = result.get("training_runs", [])
    complete = result.get("final_confirmation_complete") is True and bool(confirmation)
    selections = result.get("selections", frozen.get("selections", {}))
    lines = ["# Movement-policy training comparison", ""]

    if integration:
        lines += ["**This is an integration test, not evidence that a training change improves navigation.**",
                  "It exercises training, saving policies, simulator evaluation, and result generation. "
                  "Its short training runs and small course set cannot establish better performance or prevention of late training failure.", ""]
        if complete:
            lines += ["The small test's confirmation stage is complete. The `final_confirmation_complete` flag refers to this test's own course set. "
                      "It does not mean the planned full experiment has been run.", ""]
        if smoke.get("scientific_final_confirmation_flown") is False:
            lines += ["The smoke-test record explicitly states that the reserved final research courses were not evaluated.", ""]
    elif complete:
        lines += ["**The saved results include completed training and confirmation flights on courses held out from checkpoint selection.**", ""]
    else:
        lines += ["**A completed confirmation evaluation is not recorded.** "
                  "The available development measurements do not establish how the policies perform on the held-out courses.", ""]

    final_rows = [row for row in confirmation if row.get("kind") == "final"] if complete else []
    if final_rows and all(_number(row.get("success_rate")) == 0 for row in final_rows):
        lines += ["**None of the final policies completed a confirmation flight successfully.** "
                  "Saving a checkpoint does not by itself produce a useful navigation policy.", ""]

    lines += ["## What this experiment does", "",
              "The movement policy is the network that chooses the drone's next movement. "
              "The prediction network estimates what will happen after a proposed movement. "
              "These experiments reuse the prediction network while training four versions of the movement policy.", "",
              "The original version provides the comparison. The future-reward correction changes how the trainer values later rewards when a flight may already have ended. "
              "The training-weight correction reduces the influence of imagined states the drone is unlikely to reach. "
              "The fourth version applies both changes. These are changes to policy training; this report contains no model-quantization experiment.", "",
              "## What has actually run", ""]
    if runs:
        lines += [f"The results record **{len(runs)} completed training runs**. "
                  "A seed is the number used to repeat a particular random training setup; different seeds test how much training outcomes vary.", "",
                  "| Training setting | Seed | Training updates | Starting states per update | Imagined steps per state |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for run in runs:
            lines.append("| " + " | ".join([
                _label(run.get("variant", "Not recorded")),
                *[_text(run.get(key, "Not recorded")) for key in ("seed", "iterations", "n", "horizon")],
            ]) + " |")
        lines += ["", "A training update changes the policy's learned numbers. "
                  "The imagined steps are predictions used for training, not successful simulator flights.", ""]
    elif development:
        count = len({(row.get("variant"), row.get("seed")) for row in development})
        lines += [f"Development measurements cover {count} training-run identifiers. "
                  "Completed-run metadata is absent, so this report cannot certify how many training runs finished.", ""]
    else:
        lines += ["No completed training-run metadata or development rows are recorded.", ""]
    lines += ["**Development evaluation:** " + _course_text(dev_spec),
              "", "**Confirmation evaluation:** " + _course_text(final_spec, result.get("final_course_count")), ""]

    lines += ["## Navigation results", "",
              "A success means the drone completed the navigation task. A collision means it hit an obstacle. "
              "A timeout means it reached the step limit before finishing. "
              "Mean goal progress measures how far it advanced toward the goal on a scale from 0 to 1; progress alone is not a completed mission.", ""]
    if complete:
        lines += ["The following counts combine the recorded training seeds for each setting. "
                  "Each saved policy is evaluated on the same course set, so these totals include repeated courses. "
                  "The selected and final rows may also evaluate identical policy weights; they are not independent experiments.", "",
                  "| Policy version | Training setting | Seeds | Successes / flights | Collisions / flights | Timeouts / flights | Mean goal progress |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for kind in ("final", "selected"):
            variants = list(dict.fromkeys(row["variant"] for row in confirmation if row.get("kind") == kind))
            for variant in variants:
                rows = [row for row in confirmation if row.get("kind") == kind and row["variant"] == variant]
                gp, _ = _aggregate(rows, "mean_gp")
                cells = [kind.capitalize(), _label(variant), str(len({str(r.get("seed")) for r in rows})),
                         *[_outcomes(rows, field) for field in ("success_rate", "collision_rate", "timeout_rate")],
                         f"{gp:.3f}" if gp is not None else "Not recorded"]
                lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    else:
        lines += ["No completed confirmation results are available to put in this table. "
                  "Development measurements, when present, are in `development_curves.csv`; they were used to choose saved policies.", ""]

    lines += ["## How certain is the comparison?", ""]
    paired = result.get("paired_success", {}) if complete else {}
    comparisons = [(kind, name, stats) for kind in ("final", "selected")
                   for name, stats in paired.get(kind, {}).items() if name.endswith("-minus-legacy")]
    if comparisons:
        lines += ["Each difference compares a changed training rule with the original rule on matching courses. "
                  "A difference of +10 percentage points means ten more successes per hundred flights. "
                  "The program averages training seeds within each course, then repeatedly resamples courses to estimate the 95% interval. "
                  "This interval describes uncertainty across courses; it does not capture all variation across possible training seeds.", "",
                  "| Policy version | Change versus original | Difference (percentage points) | 95% course interval | Courses | Interpretation |",
                  "| --- | --- | ---: | --- | ---: | --- |"]
        for kind, name, stats in comparisons:
            difference = _number(stats.get("difference"))
            ci = stats.get("ci95", [])
            valid_ci = isinstance(ci, (list, tuple)) and len(ci) == 2 and all(_number(v) is not None for v in ci)
            lines.append("| " + " | ".join([
                kind.capitalize(), _label(name.removesuffix("-minus-legacy")),
                f"{100 * difference:+.1f}" if difference is not None else "Not recorded",
                f"[{100 * float(ci[0]):+.1f}, {100 * float(ci[1]):+.1f}]" if valid_ci else "Not recorded",
                _text(stats.get("n_courses", "Not recorded")), _comparison_text(stats, integration),
            ]) + " |")
        lines += ["", "An interval of [0, 0] from identical outcomes on a small course set does not prove the methods are equivalent. "
                  "The raw JSON also records the interaction comparison between the two corrections.", ""]
    else:
        lines += ["Paired success-rate differences and their uncertainty intervals are not recorded. "
                  "No statistical comparison can be reported from missing measurements.", ""]

    lines += ["## Which saved policy is being evaluated?", "",
              "A checkpoint is a saved copy of a network's learned numbers. "
              "The **final** checkpoint is the policy at the last scheduled training update. "
              "The **selected** checkpoint is the earlier-or-final policy with the highest mean goal progress on the development courses. "
              "Ties use the smaller update count and then the checkpoint name. Selection is frozen before confirmation flights, so confirmation outcomes do not choose the winner.", ""]
    if selections:
        lines += ["| Training run | Selected checkpoint | Selected update | Final checkpoint | Final update | Same policy weights? |",
                  "| --- | --- | ---: | --- | ---: | --- |"]
        for name, entry in selections.items():
            selected, final = entry.get("selected", {}), entry.get("final", {})
            paths = []
            for record in (selected, final):
                path = record.get("checkpoint")
                paths.append(_link(root, f"{path}/policy.pt", path) if path else "Not recorded")
            same = "Not recorded"
            if selected.get("policy_sha256") and final.get("policy_sha256"):
                same = "Yes" if selected["policy_sha256"] == final["policy_sha256"] else "No"
            lines.append("| " + " | ".join([_text(name), paths[0], _text(selected.get("iterations", "Not recorded")),
                                             paths[1], _text(final.get("iterations", "Not recorded")), same]) + " |")
        lines.append("")
    else:
        lines += ["Checkpoint selection has not been frozen in the saved results.", ""]

    lines += ["## What these results do not demonstrate", ""]
    if integration:
        lines.append("- This integration test does not demonstrate a navigation improvement, faster training, or prevention of late training failure. A longer matched study with repeated training seeds and the reserved courses is still required.")
    elif not complete:
        lines.append("- The recorded development results do not establish performance on the held-out confirmation courses.")
    lines += ["- Progress toward the goal and successful mission completion are different measurements. A higher progress score does not establish a higher success rate.",
              "- An elapsed-time curve alone does not establish a speed improvement at equal navigation quality. The success and collision results must support that comparison too.",
              "- These are simulator measurements. They do not demonstrate performance on a physical drone.",
              "- This training report does not measure quantization. The subsequent policy-quantization stage compares the selected corrected movement policies in floating-point (FP32) and 8-bit integer (INT8) form and writes its own REPORT.md.", "",
              "## Files containing the evidence", ""]
    outputs = {
        "results.json": "All recorded measurements and comparisons",
        "development_curves.csv": "Development measurements at each saved training update",
        "confirmation_table.csv": "Confirmation measurements for each setting, seed, and saved policy",
        "development_curves.png": "Development progress, success, and collision curves",
        "frozen_study.json": "Checkpoint choices and evaluation courses fixed before confirmation",
        "confirmation_results.json": "Completed confirmation evaluations and their saved-policy identities",
        "SMOKE_ONLY.json": "The integration test's deliberately limited scope",
        "evaluation/development": "Development flight records",
        "evaluation/confirmation": "Confirmation flight records",
    }
    for name, description in outputs.items():
        if (root / name).exists():
            lines.append(f"- {_link(root, name)}: {description}.")
    lines += ["", "This report is generated from the saved result files. It does not run training or evaluation. "
              "The study evaluator verifies the underlying records before producing its summary; regenerating this readable report alone does not repeat those checks.", ""]
    path = root / "REPORT.md"
    temporary = root / "REPORT.md.tmp"
    temporary.write_text("\n".join(lines))
    temporary.replace(path)
    return path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Write REPORT.md from an existing study's saved results.")
    parser.add_argument("root", type=Path, help="Directory containing results.json")
    print(write_study_report(parser.parse_args().root))
