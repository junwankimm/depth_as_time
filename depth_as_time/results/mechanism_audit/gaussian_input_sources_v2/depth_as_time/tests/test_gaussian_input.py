"""Analytic covariance, coupling, failure, and deployment storage checks."""
import importlib.util
from pathlib import Path
import types
import unittest

import numpy as np


def module():
    path = Path(__file__).resolve().parent
    if path.name == 'tests':
        path = path.parent
    path = path / 'gaussian_input.py'
    if not path.exists():
        raise AssertionError('Gaussian input implementation missing')
    spec = importlib.util.spec_from_file_location('gaussian_input_test_target', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class GaussianInputTests(unittest.TestCase):
    def test_factor_preserves_covariance_including_off_diagonal(self):
        m = module()
        embedding = np.array([[1., 2.], [2., -1.], [3., 1.]])
        factor, info = m.gaussian_factor(embedding)
        np.testing.assert_allclose(factor @ factor.T, [[14., 3.], [3., 6.]], atol=1e-12)
        self.assertLess(info['relative_covariance_error_float64'], 1e-12)

    def test_coupled_recovery_handles_row_vector_orientation(self):
        m = module()
        factor = np.array([[2., 0.], [1., 3.]])
        u = np.array([[[1., 2.], [-2., 3.]]])
        h = np.array([[[2., 7.], [-4., 7.]]])
        np.testing.assert_allclose(m.coupled_standard_noise(h, factor), u, atol=1e-12)

    def test_rank_failure_never_adds_covariance_jitter(self):
        m = module()
        with self.assertRaisesRegex(ValueError, 'rank'):
            m.gaussian_factor(np.array([[1., 1.], [2., 2.]]))

    def test_independent_gaussian_factor_has_expected_empirical_covariance(self):
        m = module()
        factor, _ = m.gaussian_factor(np.array([[1., 2.], [2., -1.], [3., 1.]]))
        x = np.random.default_rng(9).standard_normal((100000, 2)) @ factor.T
        np.testing.assert_allclose(np.cov(x, rowvar=False), [[14., 3.], [3., 6.]], atol=.15)


class GaussianDeploymentTests(unittest.TestCase):
    def test_embedding_is_removed_and_factor_buffer_is_counted(self):
        m = module()
        if m.torch is None:
            self.skipTest('Torch unavailable on login; run in Slurm')
        torch, nn = m.torch, m.torch.nn
        class Embedding(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Parameter(torch.tensor([[1., 2.], [2., -1.], [3., 1.]]))
            def forward(self, z):
                return z @ self.embedding
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.vocab_embed = Embedding()
                self.head = nn.Linear(2, 3)
                self.config = types.SimpleNamespace(algo=types.SimpleNamespace(name='fmlm'))
                self.sigma_map_prime = nn.Identity()
                self.is_di4c = self.causal = False
            def forward(self, x, sigma, sigma_prime):
                return self.head(self.vocab_embed(x))
        original = Model().eval()
        deployed = m.GaussianInputGenerator(original)
        self.assertFalse(any('embedding' in name for name, _ in deployed.named_parameters()))
        self.assertIn('factor', dict(deployed.named_buffers()))
        self.assertIn('factor', deployed.state_dict())
        h = original.vocab_embed(torch.randn(2, 4, 3))
        logits = original.head(h)
        expected = (30 * torch.tanh(logits / 30)).log_softmax(-1)
        self.assertTrue(torch.equal(deployed.forward_hidden(h), expected))
        self.assertEqual(m.storage_counts(deployed)['persistent_buffer_scalars'], 4)
        self.assertEqual(m.storage_counts(deployed)['unique_tensor_bytes'], 52)
        original.is_di4c = True
        with self.assertRaisesRegex(ValueError, 'Di4C'):
            m.GaussianInputGenerator(original)


if __name__ == '__main__':
    unittest.main()
