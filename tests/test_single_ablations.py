"""RQ4：手算及枚举核对四个变体，不依赖真实案例的评价标签。"""
import unittest
from itertools import product

import numpy as np
from scipy.special import softmax

from fp_research.detection.model import JointEvidence, exact, prior_table, risks
from fp_research.detection.ablations import (
    independent_risks,
    unbalanced_prior,
    likelihood_of_states,
    importance_only,
    mean_field_setup,
    mean_field_conditional,
    mean_field,
)


def evidence(groups=2):
    a = np.array(list(product((0.0, 1.0), repeat=groups)))
    membership = np.array(list(product((0.0, 0.5, 1.0), repeat=groups)))
    return JointEvidence(
        a,
        np.arange(1, len(a) + 1, dtype=float),
        np.array([0.0] + [1.0] * (len(a) - 1)),
        membership,
        membership.copy(),
        membership.copy(),
        np.arange(1, groups + 1, dtype=float) / sum(range(1, groups + 1)),
    )


class SingleAblationTests(unittest.TestCase):
    def test_machine_rounding_is_clipped_but_invalid_probability_rejected(self):
        e = evidence()
        self.assertEqual(independent_risks(np.array([1 + 2e-16, 0.0]), e)["score"][-1], 1.0)
        with self.assertRaises(ValueError):
            independent_risks(np.array([1.01, 0.0]), e)

    def test_independent_product_removes_only_dependence(self):
        e = evidence()
        states = np.array([[1, 0], [0, 1]])
        full = risks(states, e)
        reduced = independent_risks(full["inclusion"], e)
        self.assertEqual(full["score"][-1], 1.0)
        self.assertEqual(reduced["score"][-1], 0.75)
        np.testing.assert_array_equal(full["inclusion"], [0.5, 0.5])

    def test_uniform_statement_prior_preserves_mapping_and_expected_count(self):
        e = evidence(3)
        updated, lam, target = unbalanced_prior(e, [2, 9, 1])
        np.testing.assert_allclose(updated.class_mass, [2 / 12, 9 / 12, 1 / 12])
        self.assertIs(updated.membership, e.membership)
        self.assertIs(updated.execution, e.execution)
        self.assertAlmostEqual((-np.expm1(-lam * updated.class_mass)).sum(), target, places=12)
        self.assertAlmostEqual(target, (-np.expm1(-1.5 * e.class_mass)).sum(), places=12)

    def test_identical_prior_is_unchanged(self):
        e = evidence()
        updated, lam, _ = unbalanced_prior(e, [1, 2])
        self.assertEqual(lam, 1.5)
        np.testing.assert_array_equal(updated.class_mass, e.class_mass)

    def test_one_step_weights_are_likelihood_not_double_counted_prior(self):
        e = evidence()
        out = importance_only(e, particles=128, points=3, seed=42)
        ll = likelihood_of_states(out["states"], e, points=3)
        np.testing.assert_allclose(out["weights"], softmax(ll), atol=1e-15)
        for key in ("score", "lower", "upper"):
            mapping = getattr(e, "membership" if key == "score" else key + "_membership")
            expected = np.array(
                [
                    sum(
                        w * (1 - np.prod(1 - row * (s > 0)))
                        for w, s in zip(out["weights"], out["states"])
                    )
                    for row in mapping
                ]
            )
            np.testing.assert_allclose(out[key], expected, atol=1e-14)
        self.assertGreaterEqual(out["ess"], 1.0)
        self.assertLessEqual(out["ess"], 128 + 1e-12)

    def test_mean_field_conditional_matches_brute_force(self):
        e = evidence(3)
        setup = mean_field_setup(e, points=3)
        rng = np.random.default_rng(42)
        probabilities = rng.dirichlet(np.ones(4), size=3)
        for group in range(3):
            actual = mean_field_conditional(setup, probabilities, group)
            expected = []
            others = [j for j in range(3) if j != group]
            combinations = list(product(range(4), repeat=2))
            for value in range(4):
                states = np.zeros((len(combinations), 3), dtype=int)
                weights = []
                states[:, group] = value
                for n, values in enumerate(combinations):
                    states[n, others] = values
                    weights.append(np.prod([probabilities[j, v] for j, v in zip(others, values)]))
                expected.append(likelihood_of_states(states, e, points=3) @ weights)
            np.testing.assert_allclose(
                actual - actual[0], np.array(expected) - expected[0], atol=1e-9, rtol=0
            )

    def test_single_group_mean_field_equals_exact_joint(self):
        e = evidence(1)
        actual = mean_field(e, points=3)
        expected = exact(e, points=3)
        self.assertTrue(actual["converged"])
        np.testing.assert_allclose(actual["score"], expected["score"], atol=1e-12, rtol=0)

    def test_elbo_matches_full_enumeration_and_is_monotone(self):
        e = evidence(3)
        out = mean_field(e, points=3)
        q = out["probabilities"]
        states = np.array(list(product(range(4), repeat=3)))
        weights = np.prod(q[np.arange(3), states], axis=1)
        lp = prior_table(e, 3, 1.5)[np.arange(3), states].sum(axis=1)
        expected = float(
            (likelihood_of_states(states, e, 3) + lp) @ weights - np.sum(q * np.log(q))
        )
        self.assertAlmostEqual(out["history"][-1]["elbo"], expected, places=8)
        self.assertTrue(
            all(b["elbo"] >= a["elbo"] - 1e-7 for a, b in zip(out["history"], out["history"][1:]))
        )
        np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-15)
        self.assertLess(out["conditional_error_bound"], 1e-10)


if __name__ == "__main__":
    unittest.main()
