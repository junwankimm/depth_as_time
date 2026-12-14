"""Hand-derived overlap controls catch pooled confounding and cross-sequence matching."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np


class CommitRetentionTests(unittest.TestCase):
    def implementation(self):
        path = Path.cwd() / 'depth_as_time/summarize_commit_retention.py'
        self.assertTrue(path.exists(), 'joint retention analysis missing')
        spec = importlib.util.spec_from_file_location('retention', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_joint_strata_remove_composition_only_effect(self):
        m = self.implementation()
        # Transition has three easy/one hard tokens, neighbors one easy/three hard.
        # Unadjusted gains .75 vs .25; equal performance within both strata.
        d = np.array([[1, 1, 1, 0, 1, 0, 0, 0.]])
        g = np.array([[1, 1, 1, 1, 0, 0, 0, 0]], bool)
        strata = np.array([[0, 0, 0, 1, 0, 1, 1, 1]])
        r = m.matched_moments(d, g, strata, np.ones_like(g), d)
        np.testing.assert_array_equal(r['weight'], [2])
        np.testing.assert_array_equal(r['transition_sum'], [1])
        np.testing.assert_array_equal(r['neighbor_sum'], [1])

    def test_unmatched_cells_cannot_be_matched_across_sequences(self):
        m = self.implementation()
        d = np.array([[1., 0., 999.], [0., 0., 999.]])
        g = np.array([[True, False, True], [False, False, True]])
        strata = np.array([[0, 0, 1], [1, 1, 0]])
        valid = np.array([[True, True, False], [True, True, False]])
        r = m.matched_moments(d, g, strata, valid, d)
        np.testing.assert_array_equal(r['weight'], [1, 0])
        np.testing.assert_array_equal(r['transition_sum'], [1, 0])
        np.testing.assert_array_equal(r['neighbor_sum'], [0, 0])

    def test_bootstrap_preserves_pairing_and_reports_no_overlap(self):
        m = self.implementation()
        # Gains differ by .5 in each sequence despite unequal sample weights.
        result = m.summarize_moments(np.array([1., 4.]), np.array([0., 2.]),
                                     np.array([2., 4.]), np.array([2., 4.]), n_boot=100)
        self.assertAlmostEqual(result['contrast'], .5)
        np.testing.assert_allclose(result['contrast_ci95'], [.5, .5])
        empty = m.summarize_moments(np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2))
        self.assertIsNone(empty['contrast'])
        self.assertIsNone(empty['contrast_ci95'])


if __name__ == '__main__':
    unittest.main()
