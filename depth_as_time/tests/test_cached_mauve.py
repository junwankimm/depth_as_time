import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np


class CachedMauveTests(unittest.TestCase):
    def test_generator_preservation_keeps_real_reference_primary_and_excludes_self_baselines(self):
        from depth_as_time.evaluate_cached_mauve import comparison_sets
        real = np.zeros((2, 3))
        original, student, second = np.ones((2, 3)), np.full((2, 3), 2), np.full((2, 3), 3)
        targets = {'original': original, 'student': student, 'real_second_half': second}
        comparisons = comparison_sets(real, targets, preservation=True)
        self.assertIs(comparisons['scores'][0], real)
        self.assertEqual(set(comparisons['scores'][1]), set(targets))
        self.assertIs(comparisons['generator_preservation_scores'][0], original)
        self.assertEqual(set(comparisons['generator_preservation_scores'][1]), {'student'})
        self.assertEqual(set(comparison_sets(real, targets, preservation=False)), {'scores'})

    def test_cache_rejects_wrong_protocol_token_identity_and_invalid_lengths(self):
        from depth_as_time.evaluate_cached_mauve import load_features
        metadata = {'model': 'fixture', 'tokens_sha256': 'abc'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'features.npz'
            np.savez(path, features=np.ones((2, 3), dtype=np.float32), lengths=[1, 2], metadata=json.dumps(metadata))
            features, record = load_features(path, metadata, expected_shape=(2, 3))
            self.assertEqual(features.shape, (2, 3))
            self.assertEqual(record['length_range'], [1, 2])
            for changed in ({**metadata, 'model': 'other'}, {**metadata, 'tokens_sha256': 'wrong'}):
                with self.assertRaisesRegex(ValueError, 'metadata'):
                    load_features(path, changed, expected_shape=(2, 3))
            np.savez(path, features=np.ones((2, 3), dtype=np.float32), lengths=[0, 2], metadata=json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'length'):
                load_features(path, metadata, expected_shape=(2, 3))

    def test_equal_reference_halves_preserve_order_and_disjoint_rows(self):
        from depth_as_time.evaluate_cached_mauve import reference_halves
        original = np.arange(24).reshape(8, 3)
        first, second = reference_halves(original, n=4)
        np.testing.assert_array_equal(first, original[:4])
        np.testing.assert_array_equal(second, original[4:])
        self.assertFalse(np.shares_memory(first, second))
        with self.assertRaises(ValueError):
            reference_halves(original[:7], n=4)

    @unittest.skipUnless(importlib.util.find_spec('mauve'), 'MAUVE isolated CPU dependencies unavailable')
    def test_official_feature_api_identity_and_separation(self):
        import faiss
        from mauve import compute_mauve
        faiss.omp_set_num_threads(1)
        rng = np.random.default_rng(10)
        features = rng.standard_normal((80, 8)).astype(np.float32)
        same = compute_mauve(p_features=features, q_features=features, seed=25)
        shifted = compute_mauve(p_features=features, q_features=features+8, seed=25)
        self.assertAlmostEqual(float(same.mauve), 1., places=10)
        self.assertLess(float(shifted.mauve), float(same.mauve))
        self.assertEqual(same.num_buckets, 8)


if __name__ == '__main__':
    unittest.main()
