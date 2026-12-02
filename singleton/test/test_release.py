"""Release checks: read-only recomputation and detection of altered results."""
import contextlib
import copy
import hashlib
import io
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_release as verify


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = verify.verify_results(verify.REFERENCE, check_reward_table=True)

    def test_verification_is_read_only(self):
        def checksums():
            return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for folder in (ROOT / "results/reference", ROOT / "data", ROOT / "upstream")
                    for p in folder.rglob("*") if p.is_file()}
        before = checksums()
        with contextlib.redirect_stdout(io.StringIO()):
            verify.main([])
        self.assertEqual(before, checksums())

    def test_changed_derived_gap_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="singleton-release-test-") as name:
            directory = Path(name) / "reference"
            shutil.copytree(verify.REFERENCE, directory)
            path = directory / "gap_summary.csv"
            rows = verify.summary.read(path)
            rows[0]["mean_absolute_gap_percent"] = str(float(rows[0]["mean_absolute_gap_percent"]) + 0.01)
            verify.summary.write_csv(path, rows)
            with self.assertRaisesRegex(ValueError, "gap_summary.csv.*mean_absolute_gap_percent"):
                verify.verify_results(directory)

    def test_duplicate_derived_key_is_rejected(self):
        rows = self.reference[2]["paper_table.csv"]
        with self.assertRaisesRegex(ValueError, "duplicate row keys"):
            verify.compare_rows(rows + [rows[0]], rows, verify.TABLE_KEYS["paper_table.csv"], "paper table")

    def test_rerun_ignores_timing_but_rejects_changed_covariance(self):
        rerun = copy.deepcopy(self.reference)
        for row in rerun[0]:
            row["total_policy_seconds"] = "999.0"
            row["code_hash"] = "different-platform-metadata"
            row["source"] = "evaluated"
        verify.compare_rerun(rerun, self.reference)
        first = next(iter(rerun[1].values()))
        first["cov_1_2"] = str(float(first["cov_1_2"]) + 0.01)
        with self.assertRaisesRegex(ValueError, "rerun covariances.*cov_1_2"):
            verify.compare_rerun(rerun, self.reference)

    def test_exact_integer_metadata_is_not_rounded_to_float(self):
        rerun = copy.deepcopy(self.reference)
        rerun[0][0]["seed"] = str(int(rerun[0][0]["seed"]) + 1)
        with self.assertRaisesRegex(ValueError, "Rerun metadata differs.*seed"):
            verify.compare_rerun(rerun, self.reference)


if __name__ == "__main__":
    unittest.main()
