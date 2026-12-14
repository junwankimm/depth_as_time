from types import SimpleNamespace
import unittest

from depth_as_time.toy.train_matched import sampling_adapter


class SamplingAdapterTests(unittest.TestCase):
    def test_factorized_prior_uses_its_sampler_and_restores_after_error(self):
        original = lambda prior, n: prior.X[:n]
        module = SimpleNamespace(sample_x1=original)
        prior = SimpleNamespace(sample=lambda n: ['factorized'] * n)
        with self.assertRaisesRegex(RuntimeError, 'sentinel'):
            with sampling_adapter(module):
                self.assertEqual(module.sample_x1(prior, 3), ['factorized'] * 3)
                raise RuntimeError('sentinel')
        self.assertIs(module.sample_x1, original)


if __name__ == '__main__':
    unittest.main()
