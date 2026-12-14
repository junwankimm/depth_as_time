import unittest
import numpy as np

from depth_as_time.toy.train_matched_mse import integrate_endpoint
from depth_as_time.toy import train_matched_mse
from depth_as_time.toy.smoothed_prior import SmoothedCategoricalPrior


class RawTrainingTests(unittest.TestCase):
    def test_actual_evaluation_grid_resolves_continuous_tail(self):
        grid = train_matched_mse.evaluation_times(200)
        self.assertLessEqual(np.diff(grid).max(), .0050000001)
        prior = SmoothedCategoricalPrior([[0, 1]], 2, 'joint')
        z = np.random.default_rng(9).normal(size=(64, 2, 2))
        truth = prior.centers[0] + prior.sigma*z
        actual = integrate_endpoint(prior, z, grid)
        self.assertLess(np.mean((actual-truth)**2)/np.mean(truth**2), 1e-4)

    def test_continuous_flow_takes_last_step_instead_of_categorical_snap(self):
        prior = SmoothedCategoricalPrior([[0, 1]], 2, 'joint')
        z = np.random.default_rng(8).normal(size=(8, 2, 2))
        actual = integrate_endpoint(prior, z, np.linspace(0, 1, 4001))
        expected = prior.centers[0] + prior.sigma*z
        np.testing.assert_allclose(actual, expected, atol=.002)

    def test_categorical_endpoint_snaps_to_exact_denoiser(self):
        prior = SmoothedCategoricalPrior([[0, 1]], 2, 'joint', sigma=0)
        z = np.random.default_rng(8).normal(size=(8, 2, 2))
        actual = integrate_endpoint(prior, z, np.linspace(0, 1, 201))
        np.testing.assert_array_equal(actual, np.broadcast_to(prior.centers[0], z.shape))


if __name__ == '__main__':
    unittest.main()
