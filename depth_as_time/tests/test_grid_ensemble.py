"""Scientific controls for fixed-rank PD ensemble calibration, CPU only."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


class EnsembleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'elf/probe_grid_ensemble.py'
        spec = importlib.util.spec_from_file_location('grid_ensemble', path)
        cls.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.m)

    def test_independent_endpoint_controls_do_not_include_reference_grid(self):
        z = np.arange(4.)[:, None, None, None] * np.ones((4, 3, 2, 1))
        c = self.m.endpoint_controls(z, np.ones((3, 2, 1)), [0, 2])
        self.assertAlmostEqual(c['first_vs_leave_one_out']['mse'], 4.)
        self.assertAlmostEqual(c['half_a_vs_half_b']['mse'], 4.)
        self.assertEqual(c['half_a_grid_ids'], [0, 1])
        self.assertEqual(c['half_b_grid_ids'], [2, 3])
        self.assertEqual(c['sequence_ids'], [0, 2])

    def test_endpoint_control_does_not_fit_gain_to_test_targets(self):
        z = np.ones((4, 3, 2, 1)) * 2
        answer = np.ones((3, 2, 1))
        c = self.m.endpoint_controls(z, answer, [1, 2])
        self.assertAlmostEqual(c['student_vs_prefix_mean']['4']['mse'], 1.)
        self.assertAlmostEqual(c['student_vs_prefix_mean']['4']['cosine'], 1.)
        self.assertAlmostEqual(c['student_vs_prefix_mean']['4']['prediction_rms'], 1.)
        self.assertAlmostEqual(c['student_vs_prefix_mean']['4']['target_rms'], 2.)

    def test_rank_summary_records_physical_time_spread(self):
        grids = [[0., .1, .2, 1.], [0., .3, .6, 1.]]
        rows = self.m.describe_ranks(grids, [0, 2])
        self.assertEqual(rows[1]['rank'], 2)
        np.testing.assert_allclose(rows[1]['actual_query_times'], [.2, .6])
        self.assertAlmostEqual(rows[1]['mean_t'], .4)
        self.assertAlmostEqual(rows[1]['std_t'], .2)
        with self.assertRaises(ValueError):
            self.m.describe_ranks(grids, [3])

    def test_ensemble_affine_head_requires_normalize_before_averaging(self):
        h = np.array([[1., 0.], [0., 3.]])
        norm = lambda x: x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
        weight = np.array([[2.], [-3.]])
        bias = .4
        expected = (norm(h) @ weight + bias).mean(0)
        np.testing.assert_allclose(norm(h).mean(0) @ weight + bias, expected)
        self.assertGreater(float(np.abs(norm(h.mean(0)) @ weight + bias - expected)[0]), .5)

    def test_conditional_controls_are_deranged_within_split_and_train_scaled(self):
        rng = np.random.default_rng(4)
        raw = {'student/answer': rng.normal(size=(12, 3, 2)),
               'student/layer_3': rng.normal(size=(12, 3, 4))}
        raw['student/layer_0'] = raw['student/layer_3'].copy()
        raw['noise'] = rng.normal(size=(12, 3, 2))
        splits = {'train': np.arange(8), 'val': np.arange(8, 10), 'test': np.arange(10, 12)}
        first, meta = self.m.conditional_sources(raw, splits, 19, [3])
        perturbed = {k: v.copy() for k, v in raw.items()}
        perturbed['student/layer_3'][8:] += 1000
        second, meta2 = self.m.conditional_sources(perturbed, splits, 19, [3])
        np.testing.assert_allclose(first['conditional/layer_3'][:8], second['conditional/layer_3'][:8])
        self.assertEqual(meta['training_rms'], meta2['training_rms'])
        # If hidden only repeats input information, its conditional source must
        # exactly equal the input baseline; shuffled capacity is insufficient.
        np.testing.assert_allclose(first['conditional/layer_3'], first['conditional/input'])
        self.assertEqual(first['conditional/noise'].shape[-1], 4)
        for split, ids in splits.items():
            mapped = meta['shuffle_sequence_ids'][split]
            self.assertEqual(sorted(mapped), ids.tolist())
            self.assertTrue(all(a != b for a, b in zip(ids, mapped)))
            np.testing.assert_allclose(first['conditional/shuffled_layer_3'][ids, :, :2],
                                       first['conditional/layer_3'][ids, :, :2])
            np.testing.assert_allclose(first['conditional/shuffled_layer_3'][ids, :, 2:],
                                       first['conditional/layer_3'][mapped, :, 2:])

    def test_conditional_fixture_recovers_added_signal_not_shuffled_capacity(self):
        rng = np.random.default_rng(90)
        raw = {'student/answer': rng.normal(size=(120, 3, 2)),
               'student/layer_3': rng.normal(size=(120, 3, 2))}
        raw['student/layer_0'] = rng.normal(size=(120, 3, 2))
        raw['noise'] = rng.normal(size=(120, 3, 2))
        splits = {'train': np.arange(80), 'val': np.arange(80, 100), 'test': np.arange(100, 120)}
        x, _ = self.m.conditional_sources(raw, splits, 9, [3])
        y = raw['student/answer'] * 2 + raw['student/layer_3'] * 3
        y, _ = self.m.C.center_positions(y, splits['train'])
        scores = {}
        for name, values in x.items():
            w = np.linalg.lstsq(values[:80].reshape(-1, 4), y[:80].reshape(-1, 2), rcond=None)[0]
            scores[name] = self.m.C.score_predictions(y[100:], values[100:] @ w)['r2']
        self.assertGreater(scores['conditional/layer_3'], .999)
        self.assertLess(scores['conditional/shuffled_layer_3'], .5)
        self.assertLess(scores['conditional/input'], .5)
        self.assertLess(scores['conditional/noise'], .5)

    def test_feature_cache_preserves_raw_arrays_and_refuses_overwrite(self):
        raw = np.arange(24, dtype=np.float32).reshape(4, 3, 2)
        endpoints = np.stack([raw, raw + 100])
        sources = {'student/layer_0': raw, 'noise': raw + 1, 'teacher_normalized/single/rank_0': raw + 3}
        targets = {'ensemble/rank_0': raw + 2}
        splits = {'train': np.array([0, 1]), 'test': np.array([2, 3])}
        metadata = {'positions': [0, 5, 10], 'grids': [[0., .2, 1.]], 'checkpoints': {}}
        scratch = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            out = Path(temp) / 'probe.json'
            cache = self.m.save_features(out, sources, targets, endpoints, splits, metadata)
            manifest = json.loads(Path(cache['manifest']).read_text())
            self.assertEqual(manifest['split_sequence_ids']['train'], [0, 1])
            self.assertEqual(manifest['positions'], [0, 5, 10])
            self.assertEqual(len(manifest['arrays']), 4)
            np.testing.assert_array_equal(np.load(Path(cache['directory']) / 'source__student__layer_0.npy',
                                                 mmap_mode='r'), raw)
            np.testing.assert_array_equal(np.load(Path(cache['directory']) / 'endpoint__per_grid.npy',
                                                 mmap_mode='r'), endpoints)
            with self.assertRaises(FileExistsError):
                self.m.save_features(out, sources, targets, endpoints, splits, metadata)


if __name__ == '__main__':
    unittest.main()
