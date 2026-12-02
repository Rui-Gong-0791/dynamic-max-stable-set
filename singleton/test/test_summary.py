"""Aggregation tests. All copied-treatment records below are synthetic fixtures."""
import contextlib
import importlib.util
import io
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("singleton_summary", ROOT / "scripts/summarize.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        release = ROOT / "upstream"
        cls.manifest = {r["id"]: r for r in summary.read(release / "data/instances.csv")}
        cls.reference = summary.read(release / "results/reference/instance_summary.csv")
        cls.reference_moments = {r["id"]: r for r in summary.read(release / "results/reference/instance_moments.csv")}
        cls.classes = summary.read(release / "results/reference/class_summary.csv")
        cls.pairs = summary.read(release / "results/reference/paired_policy_comparisons.csv")
        cls.gaps = summary.read(release / "results/reference/gap_summary.csv")

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="singleton-summary-test-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def fixture(self, positive_ids=None):
        """Clone known means at treatments ONLY to check arithmetic, never results."""
        rows, moments = [], []
        for ref in self.reference:
            for pct in summary.LEVELS:
                if pct and positive_ids is not None and ref["id"] not in positive_ids:
                    continue
                source = self.manifest[ref["id"]]
                n = int(source["n"])
                count = (pct * n + 50) // 100
                row = dict(ref, case_id=f"{ref['id']}__p{pct:02d}", nominal_percent=str(pct),
                           singleton_count=str(count), realized_percent=str(100 * count / n),
                           instance_hash=source["instance_hash"], bank_hash=source["bank_hash"],
                           source="evaluated" if pct else "reference")
                if pct:
                    # Julia vcat(...; cols=:union) leaves these unused legacy
                    # columns blank in new cases; do not require them downstream.
                    for field in ("mu_pes_bound", "alpha_pes_over_pstar", "dual1", "dual2",
                                  "ds_initial_cache_hits", "cd_initial_cache_hits"):
                        row.pop(field)
                sample = dict(self.reference_moments[ref["id"]], case_id=row["case_id"], nominal_percent=str(pct))
                rows.append(row)
                moments.append(sample)
        summary.write_csv(self.directory / "instance_summary.csv", rows)
        summary.write_csv(self.directory / "instance_moments.csv", moments)
        return rows, moments

    def test_full_output_reproduces_publication_aggregation(self):
        self.fixture()
        with contextlib.redirect_stdout(io.StringIO()):
            report = summary.main(["--directory", str(self.directory)])
        self.assertEqual(report["status"], "COMPLETE")
        self.assertEqual(report["matched_base_instances_used"], 360)
        self.assertEqual(report["class_rows"], 108)
        self.assertEqual(report["paired_comparisons"], 1620)
        self.assertEqual(report["paper_table_rows"], 6)
        actual = summary.read(self.directory / "class_summary.csv")
        reference = {summary.group_key(r): r for r in self.classes}
        for row in actual:
            expected = reference[summary.group_key(row)]
            for field in row.keys() & expected.keys() - set(summary.GROUP):
                self.assertAlmostEqual(float(row[field]), float(expected[field]), delta=1e-9,
                                       msg=f"{field}, {summary.group_key(row)}")
        expected_pairs = {(summary.group_key(r), r["policy_a"], r["policy_b"]): r for r in self.pairs}
        for row in summary.read(self.directory / "paired_policy_comparisons.csv"):
            expected = expected_pairs[(summary.group_key(row), row["policy_a"], row["policy_b"])]
            for field in ("mean_difference", "paired_mcse", "ci95_low", "ci95_high",
                          "difference_over_expected_stability", "normalized_paired_mcse"):
                self.assertAlmostEqual(float(row[field]), float(expected[field]), delta=1e-9)
        expected_gaps = {r["series"]: r for r in self.gaps}
        for row in summary.read(self.directory / "gap_summary.csv"):
            if row["convention"] == "equal_class_ratio_of_means":
                expected = expected_gaps[row["series"]]
                for field in ("mean_signed_gap_percent", "mean_absolute_gap_percent"):
                    self.assertAlmostEqual(float(row[field]), float(expected[field]), delta=1e-9)
        self.assertTrue((self.directory / "section5_replacement_sentences.txt").is_file())
        prose = (self.directory / "section5_replacement_sentences.txt").read_text()
        self.assertGreaterEqual(len(prose.split()), 120)
        self.assertLessEqual(len(prose.split()), 180)
        ET.parse(self.directory / "singleton_sensitivity.svg")

    def test_partial_data_refused_by_default(self):
        self.fixture({self.reference[0]["id"]})
        with self.assertRaisesRegex(ValueError, "Incomplete full study"):
            summary.load_inputs(self.directory, False)
        self.assertFalse((self.directory / "paper_table.csv").exists())

    def test_pilot_matches_ids_instead_of_using_whole_baseline(self):
        ids = {self.reference[i]["id"] for i in range(4)}
        self.fixture(ids)
        with contextlib.redirect_stdout(io.StringIO()):
            report = summary.main(["--directory", str(self.directory), "--pilot"])
        self.assertEqual(report["status"], "PILOT_ONLY")
        self.assertEqual(report["input_case_count"], 368)
        self.assertEqual(report["matched_base_instances_used"], 4)
        self.assertEqual(report["unmatched_cases_excluded"], 356)
        self.assertEqual(report["missing_full_cases"], 712)
        self.assertFalse((self.directory / "section5_replacement_sentences.txt").exists())
        rows = summary.read(self.directory / "class_summary.csv")
        self.assertEqual({int(r["instances"]) for r in rows}, {4})
        self.assertIn("PILOT", (self.directory / "singleton_sensitivity.svg").read_text())

    def test_changed_baseline_is_rejected(self):
        rows, _ = self.fixture({self.reference[0]["id"]})
        rows[0]["dsrse_ratio"] = str(float(rows[0]["dsrse_ratio"]) - 0.01)
        summary.write_csv(self.directory / "instance_summary.csv", rows)
        with self.assertRaisesRegex(ValueError, "Changed reference value"):
            summary.load_inputs(self.directory, True)

    def test_mcse_must_agree_with_covariance(self):
        rows, _ = self.fixture({self.reference[0]["id"]})
        rows[1]["dsrse_ratio_mcse"] = "0.12345"
        summary.write_csv(self.directory / "instance_summary.csv", rows)
        with self.assertRaisesRegex(ValueError, "MCSE"):
            summary.load_inputs(self.directory, True)

    def test_paired_optimum_check(self):
        rows, _ = self.fixture({self.reference[0]["id"]})
        rows[1]["dsrse_weight"] = str(float(rows[1]["expected_stability"]) + 0.01)
        summary.write_csv(self.directory / "instance_summary.csv", rows)
        with self.assertRaisesRegex(ValueError, "exceeds its paired"):
            summary.load_inputs(self.directory, True)

    def test_invalid_treatment_count_rejected(self):
        rows, _ = self.fixture({self.reference[0]["id"]})
        rows[1]["singleton_count"] = "0"
        rows[1]["realized_percent"] = "0"
        summary.write_csv(self.directory / "instance_summary.csv", rows)
        with self.assertRaisesRegex(ValueError, "rounding rule"):
            summary.load_inputs(self.directory, True)


if __name__ == "__main__":
    unittest.main()
