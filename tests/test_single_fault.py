import unittest
from fp_research.data.coverage import Observation
from fp_research.detection.single_fault import infer


class HistoricalSingleFaultTests(unittest.TestCase):
    def test_manual_equal_posterior_and_threshold(self):
        a, b = ('F.A', '1'), ('F.A', '2')
        records = [Observation('failed', 1, 0, {a, b}, {a: 1}, {}),
                   Observation('passed_a', 0, 1, {a}, {}, {a: 1}),
                   Observation('passed_b', 0, 1, {b}, {}, {b: 1})]
        rows = [r for r in infer(records, 'manual') if r['method'] == 'statement']
        # 背景失败概率1/4；两候选的积分似然均为3/32，后验各为1/2。
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertAlmostEqual(row['score'], .5, places=12)
            self.assertEqual(row['prediction'], 1)

    def test_no_common_candidate_is_explicit_failure(self):
        a, b = ('F.A', '1'), ('H.B', '2')
        records = [Observation('failed_a', 1, 0, {a}, {a: 1}, {}),
                   Observation('failed_b', 1, 0, {b}, {b: 1}, {}),
                   Observation('passed', 0, 1, {a}, {}, {a: 1})]
        with self.assertRaisesRegex(ValueError, '没有所有失败配置共有'):
            infer(records, 'two_faults')

    def test_distinct_faults_can_both_be_excluded_by_intersection(self):
        a, b, c = ('F.A', '1'), ('H.B', '2'), ('Base.C', '3')
        records = [Observation('failed_a', 1, 0, {a, c}, {a: 1, c: 1}, {}),
                   Observation('failed_b', 1, 0, {b, c}, {b: 1, c: 1}, {}),
                   Observation('passed', 0, 1, {c}, {}, {c: 1})]
        row = next(r for r in infer(records, 'two_faults') if r['method'] == 'statement')
        self.assertEqual(row['candidates'], 1)
        self.assertEqual(row['leading'], 'Base.C:3')
        self.assertEqual(row['score'], 1.)


if __name__ == '__main__': unittest.main()
