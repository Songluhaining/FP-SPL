import unittest
import numpy as np
from fp_research.evaluation.audit_projection import independent_risk, MAPPING
from fp_research.detection.model import JointEvidence, risks
from fp_research.evaluation.interpret_projection import enumerate_real, projected_top_scores


class ProjectionAuditTests(unittest.TestCase):
    def test_wrong_localization_can_give_exact_classification(self):
        # 两组在逐测试覆盖上不同，但编入相同产品；第二组是真实故障组。
        states = np.array([[1, 0]] * 9 + [[0, 1]])
        membership = np.array([[1., 1.], [0., 0.]])
        scores = independent_risk(states, membership)
        np.testing.assert_array_equal(scores, [1., 0.])
        self.assertLess((states > 0).mean(axis=0)[1], (states > 0).mean(axis=0)[0])

    def test_independent_projection_matches_production_for_fractional_memberships(self):
        m = np.array([[1., 0., .3], [.2, .7, .8], [0., 0., 0.]])
        e = JointEvidence(np.eye(3), np.ones(3), np.ones(3), m, np.zeros_like(m), np.ones_like(m), np.ones(3) / 3)
        states = np.array([[0, 1, 2], [1, 0, 0], [1, 0, 0], [0, 0, 0]])
        np.testing.assert_allclose(independent_risk(states, m), risks(states, e)['score'], atol=1e-15)

    def test_source_markers_parse_feature_and_original_range(self):
        self.assertEqual(MAPPING.findall('//__feature_mapping__ [Cycle] [32:36]'), [('Cycle', '32', '36')])

    def test_independent_enumeration_matches_analytic_one_group_posterior(self):
        e = dict(class_mass=np.array([1.]), execution=np.array([[1.]]), passed=np.array([1.]),
                 failed=np.array([1.]), membership=np.array([[1.], [0.]]))
        activation = 1 - np.exp(-1.5)
        # 九节点求积准确积分二次多项式：E[r(1-r)]=1/6，无故障时为2/9。
        expected = (activation / 6) / (activation / 6 + (1 - activation) * 2 / 9)
        inclusion, risk = enumerate_real(e)
        self.assertAlmostEqual(inclusion[0], expected, places=12)
        np.testing.assert_allclose(risk, [expected, 0.], atol=1e-12)

    def test_top_ties_project_without_ground_truth(self):
        m = np.array([[1., 0., 0.], [1., 1., 0.], [0., 0., 1.]])
        np.testing.assert_array_equal(projected_top_scores([.8, .8, .2], m), [.5, 1., 0.])


if __name__ == '__main__': unittest.main()
