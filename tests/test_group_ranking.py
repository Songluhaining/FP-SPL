"""手算谱分数、并列、候选外缺陷及多缺陷预算，防止定位评价失真。"""
import unittest
import numpy as np
from fp_research.evaluation.group_ranking import metrics, spectrum_scores


class GroupRankingTests(unittest.TestCase):
    def test_manual_spectrum_and_permutation(self):
        a = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
        passed, failed = np.array([2, 3, 7]), np.array([1, 2, 0])
        s = spectrum_scores(a, passed, failed)
        self.assertAlmostEqual(s["Ochiai"][0], 3 / np.sqrt(3 * 8))
        self.assertAlmostEqual(s["Tarantula"][0], 1 / (1 + 5 / 12))
        self.assertAlmostEqual(s["Dstar2"][0], 9 / 5)
        self.assertAlmostEqual(s["Op2"][0], 3 - 5 / 13)
        self.assertAlmostEqual(s["Barinel"][0], 3 / 8)
        self.assertAlmostEqual(s["Jaccard"][0], 3 / 8)
        for name, value in spectrum_scores(a[::-1], passed[::-1], failed[::-1]).items():
            np.testing.assert_array_equal(s[name], value)

    def test_worst_ties_and_expected_budget(self):
        r, best, worst = metrics([0.9, 0.9, 0.8, 0.7], [True, False, True, False])
        self.assertEqual((r["rank"], r["exam_pct"]), (2, 50))
        self.assertEqual(r["pbl1_pct"], 0)
        self.assertEqual(r["pbl1_expected_pct"], 25)
        self.assertEqual(r["pbl3_pct"], 100)
        self.assertEqual(r["rank_expected_ties"], 1.5)
        self.assertEqual(list(best), [1, 1, 3, 4])
        self.assertEqual(list(worst), [2, 2, 3, 4])

    def test_two_bugs_in_same_tie_first_expected(self):
        r, _, _ = metrics([1, 1, 1], [True, True, False])
        self.assertEqual(r["rank"], 3)
        self.assertAlmostEqual(r["rank_expected_ties"], 4 / 3)
        self.assertEqual(r["pbl1_pct"], 0)
        self.assertAlmostEqual(r["pbl1_expected_pct"], 100 / 3)

    def test_empty_truth_not_reported_as_perfect_localization(self):
        r, _, _ = metrics([1, 0], [False, False])
        self.assertIsNone(r["rank"])
        self.assertIsNone(r["exam_pct"])
        self.assertIsNone(r["pbl5_pct"])

    def test_zero_dstar_denominator_does_not_use_finite_sentinel(self):
        s = spectrum_scores(np.array([[1, 1], [0, 1]]), np.array([0, 1]), np.array([2, 0]))
        self.assertTrue(np.isposinf(s["Dstar2"][0]))
        self.assertEqual(s["Dstar2"][1], 4)

    def test_equivalent_fractions_preserve_mathematical_ties(self):
        a = np.array([[1, 1], [0, 1], [1, 1], [0, 1]])
        s = spectrum_scores(a, np.array([0, 0, 3, 3]), np.array([1, 1, 0, 0]))
        self.assertEqual(s["Tarantula"][0], s["Tarantula"][1])
        self.assertEqual(s["Barinel"][0], s["Barinel"][1])
        self.assertEqual(metrics(s["Tarantula"], [True, False])[0]["rank"], 2)
        self.assertEqual(metrics(s["Barinel"], [True, False])[0]["rank"], 2)


if __name__ == "__main__":
    unittest.main()
