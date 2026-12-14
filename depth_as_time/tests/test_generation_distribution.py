"""Guard paired-diagonal exclusion, fixed calibration, and bootstrap duplicates."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np


def load_module():
    folder = Path(__file__).resolve().parent
    if folder.name == 'tests':
        folder = folder.parent
    path = folder / 'probe_generation_distribution.py'
    if not path.exists():
        raise AssertionError('Distribution probe missing')
    spec = importlib.util.spec_from_file_location('distribution_probe', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GenerationDistributionTests(unittest.TestCase):
    def test_paired_diagonal_is_excluded_without_clipping_negative_estimate(self):
        m = load_module()
        x, y = np.array([[0.], [2.]]), np.array([[1.], [3.]])
        result = m.paired_mmd(x, y, sigma2=1., n_boot=20)
        expected = 2 * np.exp(-2.) - np.exp(-4.5) - np.exp(-.5)
        self.assertAlmostEqual(result['mmd2_u'], expected)
        self.assertLess(result['mmd2_u'], 0)

    def test_bootstrap_excludes_resampled_positions_not_duplicate_original_ids(self):
        m = load_module()
        h = np.array([[2., 4.], [4., 10.]])
        result = m.weighted_u(h, np.array([[2., 0.], [1., 1.], [0., 2.]]))
        np.testing.assert_allclose(result, [2., 4., 10.])

    def test_identical_paired_features_have_zero_estimate_and_interval(self):
        m = load_module()
        x = np.array([[0., 3.], [2., 1.], [-1., 7.]])
        result = m.paired_mmd(x, x, sigma2=3., n_boot=20)
        self.assertAlmostEqual(result['mmd2_u'], 0)
        np.testing.assert_allclose(result['descriptive_sequence_bootstrap_ci95'], [0., 0.])

    def test_bandwidth_is_median_offdiagonal_distance_of_calibration_only(self):
        m = load_module()
        # Distances squared: 1, 9, 4 -> median4; no diagonal zeros included.
        self.assertEqual(m.calibration_bandwidth(np.array([[0.], [1.], [3.]])), 4.)
        with self.assertRaises(ValueError):
            m.calibration_bandwidth(np.zeros((3, 2)))


if __name__ == '__main__':
    unittest.main()
