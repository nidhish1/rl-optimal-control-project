"""Reports must not turn absent or integration-only evidence into a claim."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dreamnav.study_report import write_study_report


class StudyReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def render(self, result):
        self.write("results.json", result)
        return write_study_report(self.root).read_text()

    def test_missing_confirmation_is_not_presented_as_a_completed_comparison(self):
        report = self.render({"development": [{"variant": "legacy", "seed": 0}],
                              "final_confirmation_complete": False})
        self.assertIn("A completed confirmation evaluation is not recorded", report)
        self.assertIn("Completed-run metadata is absent", report)
        self.assertIn("No statistical comparison can be reported from missing measurements", report)
        self.assertNotIn("0 / 0", report)
        self.assertNotIn("[confirmation_table.csv]", report)
        self.assertIn("subsequent policy-quantization stage", report)
        self.assertIn("selected corrected movement policies", report)
        self.assertNotIn("Quantizing the trained prediction network", report)

    def test_smoke_remains_integration_only_even_when_confirmation_is_complete(self):
        self.write("SMOKE_ONLY.json", {"scientific_final_confirmation_flown": False})
        report = self.render({
            "final_confirmation_complete": True,
            "training_runs": [{"variant": "legacy", "seed": 0, "iterations": 100, "n": 32, "horizon": 16}],
            "confirmation": [{"variant": "legacy", "seed": 0, "kind": "final", "episodes": 2,
                              "success_rate": 0, "collision_rate": 1, "timeout_rate": 0, "mean_gp": .125}],
            "paired_success": {"final": {"conditional-minus-legacy": {
                "difference": 0, "ci95": [0, 0], "n_courses": 2}}},
        })
        self.assertIn("This is an integration test", report)
        self.assertIn("It does not mean the planned full experiment has been run", report)
        self.assertIn("None of the final policies completed", report)
        self.assertIn("0 / 2 (0.0%) | 2 / 2 (100.0%) | 0 / 2 (0.0%) | 0.125", report)
        self.assertIn("Integration-test result; no performance conclusion", report)
        self.assertIn("does not prove the methods are equivalent", report)

    def test_real_counts_intervals_and_frozen_choices_are_preserved(self):
        selected = "conditional/seed0/ckpt-i000025"
        final = "conditional/seed0/ckpt-final"
        for path in (selected, final):
            checkpoint = self.root / path
            checkpoint.mkdir(parents=True)
            (checkpoint / "policy.pt").write_bytes(b"fixture")
        report = self.render({
            "final_confirmation_complete": True,
            "confirmation": [{"variant": "conditional", "seed": 0, "kind": "final", "episodes": 4,
                              "success_rate": .5, "collision_rate": .25, "timeout_rate": .25, "mean_gp": .75}],
            "selections": {"conditional/seed0": {
                "selected": {"checkpoint": selected, "iterations": 25, "policy_sha256": "a"},
                "final": {"checkpoint": final, "iterations": 100, "policy_sha256": "b"}}},
            "paired_success": {"final": {"conditional-minus-legacy": {
                "difference": .25, "ci95": [-.1, .5], "n_courses": 4}}},
        })
        self.assertIn("2 / 4 (50.0%) | 1 / 4 (25.0%) | 1 / 4 (25.0%) | 0.750", report)
        self.assertIn("+25.0 | [-10.0, +50.0] | 4", report)
        self.assertIn("The interval includes zero; it does not establish a difference", report)
        self.assertIn(f"[{selected}](<{selected}/policy.pt>) | 25", report)
        self.assertIn(f"[{final}](<{final}/policy.pt>) | 100 | No", report)

    def test_csv_fallback_does_not_invent_counts_from_rounded_rates(self):
        with (self.root / "confirmation_table.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["variant", "seed", "kind", "episodes",
                                                       "success_rate", "collision_rate", "timeout_rate", "mean_gp"])
            writer.writeheader()
            writer.writerow({"variant": "legacy", "seed": 0, "kind": "final", "episodes": 3,
                             "success_rate": .333, "collision_rate": .667, "timeout_rate": 0, "mean_gp": .3})
        report = self.render({"final_confirmation_complete": True})
        self.assertIn("33.3% of 3 flights (count not recoverable)", report)
        self.assertNotIn("1 / 3 (33.3%)", report)
        self.assertIn("[confirmation_table.csv](<confirmation_table.csv>)", report)


if __name__ == "__main__":
    unittest.main()
