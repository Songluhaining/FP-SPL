import unittest
import numpy as np

from fp_research.detection.model import (
    JointEvidence,
    exact,
    infer_joint,
    risks,
    conditional_likelihood,
    log_likelihood,
    levels,
)


class JointFaultTests(unittest.TestCase):
    def test_conditional_sufficient_counts_match_full_likelihood(self):
        rng = np.random.default_rng(91)
        e = self.evidence()
        e.execution = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
        e.passed = np.array([30.0, 2.0, 50.0, 0.0])
        e.failed = np.array([4.0, 0.0, 7.0, 3.0])
        base = -rng.uniform(0.01, 4, size=(20, 4))
        logs = np.log1p(-levels(9))
        for j in range(2):
            partial = conditional_likelihood(base, e.execution[:, j], e.passed, e.failed, logs)
            full = np.column_stack([log_likelihood(base + x * e.execution[:, j], e) for x in logs])
            np.testing.assert_allclose(
                partial - partial[:, 0, None], full - full[:, 0, None], rtol=1e-12, atol=1e-12
            )

    def evidence(self):
        return JointEvidence(
            np.array([[1, 0], [0, 1], [0, 0]], dtype=float),
            np.array([1.0, 1.0, 20.0]),
            np.array([8.0, 8.0, 0.0]),
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]]),
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]]),
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]]),
            np.array([0.5, 0.5]),
        )

    def test_two_disjoint_faults_can_coexist(self):
        r = exact(self.evidence())
        self.assertTrue(np.all(r["inclusion"] > 0.99))
        self.assertGreater(r["expected_mechanisms"], 1.98)
        self.assertEqual(r["score"][3], 0)

    def test_joint_risk_not_product_of_marginals(self):
        e = self.evidence()
        states = np.array([[1, 0], [0, 1]])
        r = risks(states, e)
        self.assertEqual(r["score"][2], 1)
        self.assertNotEqual(r["score"][2], 1 - np.prod(1 - r["inclusion"]))

    def test_identification_interval_contains_allocations(self):
        e = JointEvidence(
            np.array([[1.0]]),
            np.array([1.0]),
            np.array([5.0]),
            np.array([[0.3], [1.0], [0.0]]),
            np.array([[0.0], [1.0], [0.0]]),
            np.array([[1.0], [1.0], [0.0]]),
            np.array([1.0]),
        )
        r = exact(e)
        self.assertEqual(r["lower"][0], 0)
        self.assertAlmostEqual(r["upper"][0], r["inclusion"][0])
        self.assertAlmostEqual(r["score"][0], 0.3 * r["inclusion"][0])

    def test_particles_match_exact_and_preserve_order(self):
        e = self.evidence()

        e.execution = np.array([[1.0, 1.0], [0.0, 0.0]])
        e.passed = np.array([1.0, 10.0])
        e.failed = np.array([8.0, 0.0])
        reference = exact(e, points=5)
        for seed in (42, 2026):
            r = infer_joint(e, particles=2048, points=5, seed=seed, sweeps=3)
            np.testing.assert_allclose(r["score"], reference["score"], atol=0.045, rtol=0)
            self.assertAlmostEqual(r["trace"][-1]["beta"], 1)
        order = [1, 0]
        e.execution = e.execution[order]
        e.passed = e.passed[order]
        e.failed = e.failed[order]
        np.testing.assert_allclose(exact(e, points=5)["score"], reference["score"], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
