import importlib.util
import unittest
import numpy as np

from depth_as_time.toy.matched_prior import MatchedCategoricalPrior


class MatchedPriorTests(unittest.TestCase):
    def setUp(self):
        self.codebook = [[0, 0], [0, 1], [1, 2], [1, 2]]
        self.joint = MatchedCategoricalPrior(self.codebook, 3, 'joint')
        self.product = MatchedCategoricalPrior(self.codebook, 3, 'product')

    def test_duplicate_modes_keep_their_probability_mass(self):
        expected = [[.5, .5, 0], [.25, .25, .5]]
        np.testing.assert_array_equal(self.joint.marginals(), expected)
        np.testing.assert_array_equal(self.product.marginals(), expected)
        support, weights = self.joint.support()
        self.assertEqual(support.tolist(), [[0, 0], [0, 1], [1, 2]])
        np.testing.assert_array_equal(weights, [.25, .25, .5])

    def test_product_and_joint_have_identical_exact_token_marginals(self):
        for prior in (self.joint, self.product):
            support, weights = prior.support()
            actual = np.einsum('m,mlv->lv', weights, np.eye(3)[support])
            np.testing.assert_array_equal(actual, self.joint.marginals())
        self.assertEqual(len(self.product.support()[0]), 6)

    def test_exact_posterior_zero_noise_limit_and_prior_boundary(self):
        clean = np.eye(3)[np.array([[0, 0], [1, 2]])]
        for prior in (self.joint, self.product):
            np.testing.assert_allclose(prior.denoiser(clean, np.zeros(2)), np.broadcast_to(prior.marginals(), clean.shape))
            np.testing.assert_array_equal(prior.denoiser(clean, np.ones(2)), clean)

    def test_analytic_posterior_matches_explicit_weighted_enumeration(self):
        x = np.random.default_rng(12).normal(size=(5, 2, 3))
        t = np.linspace(.1, .8, 5)
        for prior in (self.joint, self.product):
            support, weights = prior.support()
            centers = np.eye(3)[support]
            score = np.einsum('blv,mlv->bm', x, centers) * (t / (1-t)**2)[:, None]
            score += np.log(weights)
            score -= score.max(-1, keepdims=True)
            w = np.exp(score); w /= w.sum(-1, keepdims=True)
            expected = np.einsum('bm,mlv->blv', w, centers)
            np.testing.assert_allclose(prior.denoiser(x, t), expected, atol=1e-12)

    def test_paired_mode_indices_make_sampling_reproducible(self):
        for prior in (self.joint, self.product):
            a = prior.sample_tokens(100, np.random.default_rng(9))
            b = prior.sample_tokens(100, np.random.default_rng(9))
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.shape, (100, 2))
        joint = self.joint.sample_tokens(1000, np.random.default_rng(9))
        self.assertTrue(all(tuple(s) in {(0, 0), (0, 1), (1, 2)} for s in joint))

    def test_joint_product_consume_identical_random_index_streams(self):
        joint_rng, product_rng = np.random.default_rng(27), np.random.default_rng(27)
        self.joint.sample_tokens(512, joint_rng)
        self.product.sample_tokens(512, product_rng)
        np.testing.assert_array_equal(joint_rng.integers(10000, size=20), product_rng.integers(10000, size=20))


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch unavailable on login node')
class TorchPriorTests(unittest.TestCase):
    def test_torch_matches_numpy_posterior_and_samples(self):
        import torch
        for coupling in ('joint', 'product'):
            prior = MatchedCategoricalPrior([[0, 0], [0, 1], [1, 2], [1, 2]], 3, coupling)
            adapter = prior.torch('cpu')
            x = np.random.default_rng(3).normal(size=(7, 2, 3))
            t = np.linspace(0, 1, 7)
            expected = prior.denoiser(x, t)
            actual = adapter.denoiser(torch.tensor(x), torch.tensor(t))
            np.testing.assert_allclose(actual.numpy(), expected, atol=1e-7)
            samples = adapter.sample(100, generator=torch.Generator().manual_seed(3))
            self.assertEqual(tuple(samples.shape), (100, 2, 3))
            torch.testing.assert_close(samples.sum(-1), torch.ones(100, 2))


if __name__ == '__main__':
    unittest.main()
