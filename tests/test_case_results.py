import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fp_research.config import archive_root, archived
from fp_research.evaluation import case_results


class CaseResultChecks(unittest.TestCase):
    def test_external_archive_override_and_logical_mapping(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, JBI_FPPD_ARCHIVE=directory
        ):
            self.assertEqual(archive_root(), Path(directory).resolve())
            self.assertEqual(
                archived("experimental_results/a/b.csv"), Path(directory).resolve() / "a/b.csv"
            )
            with self.assertRaises(ValueError):
                archived("outside/a.csv")
            with self.assertRaises(ValueError):
                archived("experimental_results/../outside.csv")

    def test_all_published_workbooks_are_complete(self):
        result = case_results.verify()
        self.assertEqual((result["files"], result["worksheets"], result["cases"]), (18, 162, 1570))

    def test_unexpected_results_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "extra.log").write_text("unexpected")
            with self.assertRaisesRegex(ValueError, "遗漏或额外"):
                case_results.verify(root)


if __name__ == "__main__":
    unittest.main()
