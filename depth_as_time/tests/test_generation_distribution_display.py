import unittest
import numpy as np


class MMDDisplayTests(unittest.TestCase):
    def test_jackknife_matches_explicit_delete_one_pairs(self):
        from depth_as_time.summarize_generation_distribution import jackknife_standard_error
        x = np.array([[1., 3., 4., 2.], [3., 7., 2., 1.],
                      [4., 2., 9., 5.], [2., 1., 5., 8.]])
        estimates = []
        for i in range(len(x)):
            y = np.delete(np.delete(x, i, 0), i, 1)
            estimates.append((y.sum()-np.trace(y))/(len(y)*(len(y)-1)))
        expected = np.sqrt(3/4 * np.sum((estimates-np.mean(estimates))**2))
        self.assertAlmostEqual(jackknife_standard_error(x), expected)

    def test_reference_has_no_uncertainty_band_and_models_are_descriptive(self):
        from depth_as_time.summarize_generation_distribution import display_row
        row = {'mmd2_u': -.01, 'n_sequence_pairs': 512,
               'descriptive_sequence_bootstrap_ci95': [.01, .02], 'bootstrap_replicates': 1000}
        self.assertNotIn('descriptive_resampling_percentiles_95', display_row(row, reference=True))
        self.assertEqual(display_row(row)['descriptive_resampling_percentiles_95'], [.01, .02])
        self.assertFalse(any('ci' in k.lower() for k in display_row(row)))


if __name__ == '__main__':
    unittest.main()
