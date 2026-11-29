import importlib.util
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from fp_research.evaluation.paper_assets import class_metrics


class PaperAssetsTests(unittest.TestCase):
    def test_two_class_metrics_have_correct_polarity(self):
        rows = class_metrics([1, 1, 0, 0, 0], [1, 0, 1, 0, 0])
        self.assertAlmostEqual(rows[1]['precision'], .5)
        self.assertAlmostEqual(rows[1]['recall'], .5)
        self.assertAlmostEqual(rows[0]['precision'], 2 / 3)
        self.assertAlmostEqual(rows[0]['recall'], 2 / 3)
        self.assertAlmostEqual(rows[0]['accuracy'], .6)

    def test_roc_never_invents_missing_positive_score(self):
        path = Path(__file__).resolve().parents[1] / 'tools/plot_roc_tosem.py'
        spec = importlib.util.spec_from_file_location('roc_plot', path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        data = pd.DataFrame([dict(system='examdb', version='v', configuration=c, fold='f', method=m,
            label=y, score=score) for m in ['CLAP', 'PULP']
            for c, y, score in [('positive', 1, np.nan if m == 'CLAP' else .9), ('negative', 0, .1)]])
        result, summary, _ = module.curves(data, ['CLAP', 'PULP'], 'fold-mean')
        self.assertEqual(result, {})
        self.assertTrue(summary.auc_mean.isna().all())
        self.assertTrue(summary.common_positives.eq(0).all())
        self.assertTrue(summary.loc[summary.system.isin(['examdb', 'all']), 'excluded_missing_scores'].eq(1).all())


if __name__ == '__main__': unittest.main()
