import unittest
import numpy as np
from fp_research.baselines.classic import fit_model, predict_model, tune, mean_positive_distance


class ClassicClassifierTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0.0, 0.0], [0.1, 0.1], [0.2, 0.0], [8.0, 8.0], [9.0, 8.0], [8.0, 9.0]])
        self.fail = np.array([True, True, False, False, False, False])

    def test_cluster_orientation_uses_only_known_failures(self):
        for method in ["K-Means", "Hierarchical"]:
            model = fit_model(self.x, self.fail, method)
            score, prediction = predict_model(model, np.array([[0.0, 0.0], [9.0, 9.0]]))
            self.assertGreater(score[0], score[1])
            np.testing.assert_array_equal(prediction, [1, 0])

    def test_isolation_contamination_quantile_matches_explicit_fit(self):
        rng = np.random.default_rng(2)
        x = np.r_[rng.normal(size=(30, 2)), np.ones((4, 2)) * 5]
        mask = np.r_[np.ones(30, dtype=bool), np.zeros(4, dtype=bool)]
        model = fit_model(x, mask, "Isolation Forest", 0.3)
        forest = model["estimator"]
        cut = np.percentile(forest.score_samples(x[mask]), 30)
        _, prediction = predict_model(model, x)
        np.testing.assert_array_equal(prediction, (forest.score_samples(x) >= cut).astype(int))

    def test_two_stage_negative_selection_and_class_direction(self):
        model = fit_model(self.x, self.fail, "Two-stage PU", 50)
        self.assertEqual(model["reliable_negatives"], 2)
        score, prediction = predict_model(model, np.array([[0.0, 0.0], [9.0, 9.0]]))
        self.assertGreater(score[0], score[1])
        np.testing.assert_array_equal(prediction, [1, 0])

    def test_single_class_validation_uses_fixed_default(self):
        chosen, records, status = tune(self.x, self.fail, self.x[:2], np.zeros(2), "One-class SVM")
        self.assertEqual(chosen, 0.4)
        self.assertEqual(records, [])
        self.assertIn("predeclared_default", status)

    def test_chunked_distance_matches_direct_computation(self):
        expected = np.linalg.norm(
            self.x[~self.fail, None, :] - self.x[None, self.fail, :], axis=2
        ).mean(axis=1)
        np.testing.assert_allclose(
            mean_positive_distance(self.x[~self.fail], self.x[self.fail]), expected
        )


if __name__ == "__main__":
    unittest.main()
