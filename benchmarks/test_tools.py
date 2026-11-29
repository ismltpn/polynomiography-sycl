import csv
import json
from pathlib import Path
import tempfile
import unittest

from summarize import artifact, summarize
from validate import digest, validate


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.rows = []
        cases = []
        for evaluation, timings in [("direct", [2, 100, 4]), ("horner", [1, 3, 2])]:
            cases.append({"id": evaluation, "kind": "evaluation", "variant": evaluation,
                          "backend": "cpu", "threads": 1, "degree": 3, "width": 2, "height": 2,
                          "evaluation": evaluation, "csv": "measurements.csv", "csv_case_id": evaluation,
                          "repeats": 3, "sha256": {}, "source_commit": "fixture",
                          "binary_sha256": "a" * 64, "library_sha256": "b" * 64,
                          "metadata": {"source_commit": "fixture"}})
            for run, value in enumerate(timings):
                self.rows.append({"case_id": evaluation, "run": run, "backend": "cpu", "threads": 1,
                                  "evaluation": evaluation, "degree": 3, "points": 4,
                                  "compute_ms": value, "solve_ms": value / 2,
                                  "kernel_ms": "", "max_relative_error": 1e-15})
        self.manifest = {"schema_version": 1, "historical": False, "cases": cases}
        self.save()

    def save(self):
        path = self.folder / "measurements.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        self.manifest["sha256"] = {"measurements.csv": digest(path)}
        (self.folder / "manifest.json").write_text(json.dumps(self.manifest))

    def test_median_and_case_selection(self):
        result = summarize(self.folder)["cases"]
        self.assertEqual(result["direct"]["metrics"]["compute_ms"]["median"], 4)
        self.assertEqual(result["horner"]["metrics"]["compute_ms"]["median"], 2)
        self.assertNotIn("kernel_ms", result["direct"]["metrics"])
        self.assertEqual(validate(self.folder)["validated_cases"], 2)

    def test_changed_measurements_are_rejected(self):
        path = self.folder / "measurements.csv"
        path.write_text(path.read_text().replace("100", "101"))
        with self.assertRaisesRegex(ValueError, "Artifact changed"):
            validate(self.folder)

    def test_nonfinite_measurement_is_rejected(self):
        self.rows[0]["compute_ms"] = "nan"
        self.save()
        with self.assertRaisesRegex(ValueError, "Invalid compute_ms"):
            summarize(self.folder)

    def test_missing_repeat_is_rejected(self):
        self.rows.pop()
        self.save()
        with self.assertRaisesRegex(ValueError, "Missing or repeated runs"):
            summarize(self.folder)

    def test_evaluation_error_is_rejected(self):
        self.rows[0]["max_relative_error"] = 1e-3
        self.save()
        with self.assertRaisesRegex(ValueError, "Evaluation tolerance exceeded"):
            validate(self.folder)

    def test_artifact_must_stay_in_result_directory(self):
        with self.assertRaises(ValueError):
            artifact(self.folder, "../outside.csv")


if __name__ == "__main__":
    unittest.main()
