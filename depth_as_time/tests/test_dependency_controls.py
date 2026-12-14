"""Detect direction reversal and confidence-confounding errors in dependency summaries."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np


class DependencyControlTests(unittest.TestCase):
    def load(self):
        path = Path(__file__).resolve().parents[1] / 'summarize_dependency_controls.py'
        self.assertTrue(path.exists(), 'dependency control implementation missing')
        spec = importlib.util.spec_from_file_location('dependency_controls', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_direction_uses_source_first_and_excludes_equal_commit(self):
        m = self.load()
        # Pair (0,1): left is early, effect 6 vs 2. Pair (1,2): right
        # is early, effect 8 vs 4. Pair (0,2) has equal commitment.
        c = np.array([1, 3, 1])
        dep = np.array([[99, 6, 100], [2, 99, 4], [100, 8, 99.]])
        pairs = m.extract_pairs(c, dep, np.array([.7, .7, .7]), max_distance=2)
        np.testing.assert_array_equal(pairs['early_late'], [6, 8])
        np.testing.assert_array_equal(pairs['late_early'], [2, 4])

    def test_matching_cancels_target_confidence_only_directionality(self):
        m = self.load()
        # Identical confidence cell, three left-earlier pairs but only one
        # right-earlier pair. Raw early->late=3.25 vs reverse=1.75.
        # Matching reversal counts removes this pure target vulnerability.
        p = {'left_right': np.array([4., 4., 4., 4.]),
             'right_left': np.array([1., 1., 1., 1.]),
             'left_early': np.array([True, True, True, False]),
             'distance': np.ones(4, dtype=int),
             'left_conf': np.array([.9, .9, .9, .9]),
             'right_conf': np.array([.1, .1, .1, .1])}
        r = m.match_reversals(p, np.array([.5]))
        self.assertAlmostEqual(r['early_late'], 2.5)
        self.assertAlmostEqual(r['late_early'], 2.5)
        self.assertEqual(r['matched_pairs'], 2)

    def test_matching_retains_true_order_signal_and_drops_unmatched_cells(self):
        m = self.load()
        p = {'left_right': np.array([7., 3., 999.]),
             'right_left': np.array([3., 7., 1.]),
             'left_early': np.array([True, False, True]),
             'distance': np.array([1, 1, 2]),
             'left_conf': np.array([.8, .8, .8]),
             'right_conf': np.array([.2, .2, .2])}
        r = m.match_reversals(p, np.array([.5]))
        self.assertAlmostEqual(r['early_late'], 7.)
        self.assertAlmostEqual(r['late_early'], 3.)
        self.assertEqual(r['matched_pairs'], 2)

    def test_summary_weights_sequences_equally_and_resamples_pairs_together(self):
        m = self.load()
        r = m.summarize_directions([2., 6.], [1., 3.], n_boot=100)
        self.assertEqual(r['earlier_to_later_mean'], 4.)
        self.assertEqual(r['later_to_earlier_mean'], 2.)
        self.assertEqual(r['ratio'], 2.)
        np.testing.assert_allclose(r['ratio_ci95'], [2., 2.])


if __name__ == '__main__':
    unittest.main()
