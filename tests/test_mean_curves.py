import importlib.util
from pathlib import Path
import unittest
import tempfile
import numpy as np
import pandas as pd


def script(name):
    path = Path(__file__).resolve().parents[1] / "tools" / name
    spec = importlib.util.spec_from_file_location(name[:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MeanCurveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roc, cls.pr = script("plot_roc_nature.py"), script("plot_pr_with_fill.py")
        cls.temporary = None
        if not cls.roc.INPUT_CSV.exists():
            from fp_research.config import archive_root

            if not (archive_root() / "system_case_results/20261201/index.csv").is_file():
                raise unittest.SkipTest("曲线集成核验需要仓库外的原始预测归档")
            from fp_research.evaluation.publication import main

            cls.temporary = tempfile.TemporaryDirectory()
            output = Path(cls.temporary.name) / "paper"
            main(["--output", str(output)])
            cls.roc.INPUT_CSV = cls.pr.INPUT_CSV = output / "single_curve_input.csv"
        cls.data, cls.diagnostics = cls.roc.load_common_scores(cls.roc.INPUT_CSV)

    @classmethod
    def tearDownClass(cls):
        if cls.temporary is not None:
            cls.temporary.cleanup()

    def test_same_common_data_and_figure_size(self):
        data, diagnostics = self.pr.load_common_scores(self.pr.INPUT_CSV)
        pd.testing.assert_frame_equal(data, self.data)
        self.assertEqual(diagnostics, self.diagnostics)
        self.assertEqual(self.roc.FIGURE_SIZE, self.pr.FIGURE_SIZE)
        self.assertEqual(self.roc.DPI, self.pr.DPI)
        self.assertEqual(len(data), 11404 * 3)
        exam = next(r for r in diagnostics if r["system"] == "examdb")
        self.assertEqual(
            (exam["original_positives"], exam["excluded_positives"], exam["positives"]), (1, 1, 0)
        )

    def test_micro_uses_six_systems_macro_only_five(self):
        for module in [self.roc, self.pr]:
            _, micro = module.compute_curves(self.data, "micro")
            _, macro = module.compute_curves(self.data, "macro")
            self.assertTrue(
                all(
                    r["system_count"] == 6 and r["evaluated_configurations"] == 11404 for r in micro
                )
            )
            self.assertTrue(
                all(r["system_count"] == 5 and "examdb" not in r["systems"] for r in macro)
            )
            self.assertTrue(all(r["evaluated_folds"] == 25 for r in macro))

    def test_auc_and_average_precision_match_hand_calculation(self):
        frame = pd.DataFrame(
            [
                dict(
                    system="bank",
                    version="v",
                    configuration=str(i),
                    method=m,
                    fold="f",
                    label=y,
                    score=s,
                )
                for m in self.roc.METHODS
                for i, (y, s) in enumerate([(1, 0.9), (0, 0.8), (1, 0.7), (0, 0.1)])
            ]
        )
        _, roc_rows = self.roc.compute_curves(frame, "micro")
        curves, pr_rows = self.pr.compute_curves(frame, "micro")
        for r in roc_rows:
            self.assertAlmostEqual(r["roc_auc"], 0.75)
        for r in pr_rows:
            self.assertAlmostEqual(r["average_precision"], 5 / 6)
        for x, y, ap in curves.values():
            self.assertAlmostEqual(float(np.sum(np.diff(x) * y[1:])), ap)


if __name__ == "__main__":
    unittest.main()
