"""核验单/多缺陷的指标隔离、案例等量汇总及五公式名单。"""
import unittest
import pandas as pd

from fp_research.evaluation.group_split import METHODS, tables


class SplitRankingTests(unittest.TestCase):
    def test_single_exam_is_case_average_not_ratio_of_totals(self):
        single = pd.DataFrame([
            dict(system='bank', version='a', method='JBI-FPPD', rank=1, exam_pct=50.),
            dict(system='email', version='b', method='JBI-FPPD', rank=2, exam_pct=20.)])
        a, b = tables(single, pd.DataFrame())
        r = a[a.system == 'all'].iloc[0]
        self.assertEqual(r.mean_rank, 1.5)
        self.assertEqual(r.mean_exam_pct, 35.)
        self.assertFalse(any(c.startswith('mean_pbl') for c in a))
        self.assertTrue(b.empty)

    def test_multiple_pools_cases_instead_of_equal_stratum_averages(self):
        records = [dict(system='bank', version=str(i), stratum=n, method='JBI-FPPD',
                        **{f'pbl{b}_pct': value for b in (1, 3, 5, 10)})
                   for i, (n, value) in enumerate([(2, 50.), (2, 50.), (3, 0.)])]
        a, b = tables(pd.DataFrame(), pd.DataFrame(records))
        r = b[b.system == 'all'].iloc[0]
        self.assertAlmostEqual(r.mean_pbl1_pct, 100 / 3)
        self.assertEqual(r.cases, 3)
        self.assertNotIn('mean_rank', b)
        self.assertNotIn('mean_exam_pct', b)
        self.assertTrue(a.empty)

    def test_duplicate_cases_are_rejected(self):
        r = dict(system='bank', version='same', method='JBI-FPPD', rank=1, exam_pct=10.)
        with self.assertRaises(ValueError):
            tables(pd.DataFrame([r, r]), pd.DataFrame())

    def test_only_requested_formulas_are_admitted(self):
        self.assertEqual(set(METHODS), {'JBI-FPPD', 'Barinel', 'Dstar', 'Ochiai', 'Op2', 'Tarantula'})
        r = dict(system='bank', version='v', method='Jaccard', rank=1, exam_pct=10.)
        with self.assertRaises(ValueError):
            tables(pd.DataFrame([r]), pd.DataFrame())


if __name__ == '__main__':
    unittest.main()
