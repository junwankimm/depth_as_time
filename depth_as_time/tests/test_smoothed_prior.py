import importlib.util
import unittest
import numpy as np

from depth_as_time.toy.matched_prior import MatchedCategoricalPrior
from depth_as_time.toy.smoothed_prior import SmoothedCategoricalPrior


class SmoothedPriorTests(unittest.TestCase):
    def test_single_gaussian_posterior_matches_closed_form(self):
        prior = SmoothedCategoricalPrior([[0, 1]], 2, 'joint', sigma=.25)
        x = np.random.default_rng(1).normal(size=(5, 2, 2))
        t = np.linspace(0, 1, 5)
        mean = np.eye(2)[[0, 1]]
        variance = (1-t)**2 + t**2 * .25**2
        expected = mean + (t * .25**2 / variance)[:, None, None] * (x - t[:, None, None] * mean)
        np.testing.assert_allclose(prior.denoiser(x, t), expected, atol=1e-12)

    def test_zero_smoothing_and_limit_match_categorical_posterior(self):
        x = np.random.default_rng(7).normal(size=(9, 2, 3))
        t = np.linspace(0, .8, 9)
        for coupling in ('joint', 'product'):
            codebook = [[0, 0], [0, 1], [1, 2], [1, 2]]
            categorical = MatchedCategoricalPrior(codebook, 3, coupling)
            zero = SmoothedCategoricalPrior(codebook, 3, coupling, sigma=0)
            small = SmoothedCategoricalPrior(codebook, 3, coupling, sigma=1e-6)
            np.testing.assert_array_equal(zero.denoiser(x, t), categorical.denoiser(x, t))
            np.testing.assert_allclose(small.denoiser(x, t), categorical.denoiser(x, t), atol=1e-9)

    def test_boundary_prior_mean_and_clean_observation(self):
        x = np.random.default_rng(2).normal(size=(3, 2, 2))
        for coupling in ('joint', 'product'):
            prior = SmoothedCategoricalPrior([[0, 0], [1, 1]], 2, coupling)
            np.testing.assert_allclose(prior.denoiser(x, 0), np.full_like(x, .5))
            np.testing.assert_array_equal(prior.denoiser(x, 1), x)

    def test_mixture_posterior_matches_full_weighted_enumeration(self):
        x = np.random.default_rng(3).normal(size=(7, 2, 3))
        t = np.linspace(.1, .9, 7)
        for coupling in ('joint', 'product'):
            prior = SmoothedCategoricalPrior([[0, 0], [0, 1], [1, 2], [1, 2]], 3, coupling)
            support, masses = prior.center_support()
            centers = np.eye(3)[support]
            variance = (1-t)**2 + t**2 * prior.sigma**2
            distance = ((x[:, None] - t[:, None, None, None] * centers[None])**2).sum((-1, -2))
            score = -distance / (2 * variance[:, None]) + np.log(masses)
            score -= score.max(-1, keepdims=True)
            w = np.exp(score); w /= w.sum(-1, keepdims=True)
            a = (t * prior.sigma**2 / variance)[:, None, None]
            expected = a*x + (1-a*t[:, None, None])*np.einsum('bm,mlv->blv', w, centers)
            np.testing.assert_allclose(prior.denoiser(x, t), expected, atol=1e-12)

    def test_sampling_covariance_matches_joint_vs_product_formula(self):
        for coupling in ('joint', 'product'):
            prior = SmoothedCategoricalPrior([[0, 0], [1, 1]], 2, coupling)
            sample = prior.sample(30000, np.random.default_rng(19)).reshape(30000, 4)
            mean, covariance = prior.moments()
            np.testing.assert_allclose(sample.mean(0), mean.ravel(), atol=.015)
            np.testing.assert_allclose(np.cov(sample.T), covariance, atol=.015)
            self.assertEqual(covariance[0, 2], .25 if coupling == 'joint' else 0)
        joint = SmoothedCategoricalPrior([[0, 0], [1, 1]], 2, 'joint')
        product = SmoothedCategoricalPrior([[0, 0], [1, 1]], 2, 'product')
        np.testing.assert_array_equal(joint.moments()[0], product.moments()[0])
        for position in range(2):
            sl = slice(2*position, 2*(position+1))
            np.testing.assert_array_equal(joint.moments()[1][sl, sl], product.moments()[1][sl, sl])

    def test_velocity_matches_single_gaussian_flow_derivative_including_endpoints(self):
        prior = SmoothedCategoricalPrior([[0, 1]], 2, 'joint')
        z = np.random.default_rng(25).normal(size=(11, 2, 2))
        t = np.linspace(0, 1, 11)
        variance = (1-t)**2 + t**2 * prior.sigma**2
        mean = prior.centers[0]
        x = t[:, None, None]*mean + np.sqrt(variance)[:, None, None]*z
        expected = mean + ((t*prior.sigma**2-(1-t))/np.sqrt(variance))[:, None, None]*z
        np.testing.assert_allclose(prior.velocity(x, t), expected, atol=1e-12)

    def test_smoothing_cells_consume_equal_random_stream_lengths(self):
        generators = [np.random.default_rng(37) for _ in range(4)]
        for rng, (coupling, sigma) in zip(generators, [('joint', 0), ('product', 0), ('joint', .25), ('product', .25)]):
            SmoothedCategoricalPrior([[0, 0], [1, 1]], 2, coupling, sigma).sample(20, rng)
        draws = [rng.normal(size=50) for rng in generators]
        for other in draws[1:]:
            np.testing.assert_array_equal(draws[0], other)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch unavailable on login node')
class TorchSmoothedPriorTests(unittest.TestCase):
    def test_torch_posterior_velocity_and_samples_match_numpy(self):
        import torch
        for coupling in ('joint', 'product'):
            prior = SmoothedCategoricalPrior([[0, 0], [1, 1]], 2, coupling)
            adapter = prior.torch('cpu')
            x = np.random.default_rng(5).normal(size=(8, 2, 2))
            t = np.linspace(0, 1, 8)
            tx, tt = torch.tensor(x), torch.tensor(t)
            np.testing.assert_allclose(adapter.denoiser(tx, tt).numpy(), prior.denoiser(x, t), atol=1e-12)
            np.testing.assert_allclose(adapter.velocity(tx, tt).numpy(), prior.velocity(x, t), atol=1e-12)
            samples = adapter.sample(20, generator=torch.Generator().manual_seed(3))
            self.assertEqual(tuple(samples.shape), (20, 2, 2))
            self.assertTrue(torch.isfinite(samples).all())


if __name__ == '__main__':
    unittest.main()
