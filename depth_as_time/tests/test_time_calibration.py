"""CPU regressions for the calibrated depth-to-time instrument."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

PATH = Path(__file__).resolve().parents[1] / 'probe_time_calibration.py'


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('time_calibration', PATH)
        cls.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.m)

    def test_position_means_use_training_sequences_only(self):
        x = np.array([[[1.], [100.]], [[3.], [104.]], [[999.], [-999.]]])
        centered, mean = self.m.center_positions(x, [0, 1])
        np.testing.assert_allclose(mean, [[2.], [102.]])
        np.testing.assert_allclose(centered[:2].mean(0), 0.)
        np.testing.assert_allclose(centered[2], [[997.], [-1101.]])

    def test_validation_selection_ignores_opposite_test_optimum(self):
        val = np.array([[.9, .2], [.7, .8]])  # lambda by time
        test = np.array([[-4., .99], [-2., .95]])
        chosen = self.m.select_validation(val, test, [0.01, 1.])
        self.assertEqual(chosen['time_index'], 0)
        self.assertEqual(chosen['lambda_indices'], [0, 1])
        self.assertEqual(chosen['selected_test_r2'], -4.)
        np.testing.assert_allclose(chosen['test_r2_by_time'], [-4., .95])

    def test_constant_target_has_finite_explicit_r2_policy(self):
        y = np.ones((3, 4, 2))
        self.assertEqual(self.m.score_predictions(y, y)['r2'], 1.)
        self.assertEqual(self.m.score_predictions(y, y + 1)['r2'], 0.)
        self.assertTrue(self.m.score_predictions(y, y + 1)['constant_target'])

    def test_per_sequence_errors_reconstruct_global_r2(self):
        rng = np.random.default_rng(5)
        y = rng.normal(size=(7, 3, 2))
        result = self.m.score_predictions(y, y + .2)
        self.assertAlmostEqual(result['r2'], 1 - sum(result['per_sequence_sse']) /
                               sum(result['per_sequence_sst']))

    def test_shuffled_fixture_scores_low_despite_position_means(self):
        rng = np.random.default_rng(9)
        n, p, d = 120, 4, 3
        x = rng.normal(size=(n, p, d)) + np.arange(p)[None, :, None] * 30
        y = 2 * x
        train = np.arange(80)
        xc, _ = self.m.center_positions(x, train)
        yc, _ = self.m.center_positions(y, train)
        # Tiny independent linear fixture: exact when paired, low after sequence shuffle.
        w = np.linalg.lstsq(xc[:80].reshape(-1, d), yc[:80].reshape(-1, d), rcond=None)[0]
        pred = xc[80:] @ w
        self.assertGreater(self.m.score_predictions(yc[80:], pred)['r2'], .99)
        shuffled = yc[80:][rng.permutation(40)]
        self.assertLess(self.m.score_predictions(shuffled, pred)['r2'], .1)

    def test_splits_cover_partial_batch_and_are_sequence_disjoint(self):
        splits = self.m.sequence_splits(13, 2)
        all_ids = np.concatenate(list(splits.values()))
        self.assertEqual(sorted(all_ids.tolist()), list(range(13)))
        self.assertEqual(len(np.unique(all_ids)), 13)
        self.assertTrue(all(len(ids) >= 2 for ids in splits.values()))

    def test_smallest_split_keeps_two_sequences_in_both_heldout_sets(self):
        splits = self.m.sequence_splits(8, 2)
        self.assertEqual({k: len(v) for k, v in splits.items()},
                         {'train': 4, 'val': 2, 'test': 2})

    def test_target_to_target_sources_are_exact_targets_at_every_sampled_time(self):
        rng = np.random.default_rng(42)
        first = rng.normal(size=(12, 3, 2))
        second = first @ np.array([[0., 2.], [-3., 0.]])
        raw_sources = {'student/layer_0': first + 10., 'teacher/step_0': first + 20.}
        targets = {'teacher/step_0': first, 'teacher/step_4': second, 'student_answer': first + 3.}
        sources = self.m.add_target_sources(raw_sources, targets, [0, 4])
        self.assertEqual(set(sources) - set(raw_sources),
                         {'teacher_target/step_0', 'teacher_target/step_4'})
        self.assertIs(sources['teacher_target/step_0'], first)
        self.assertIs(sources['teacher_target/step_4'], second)
        self.assertNotIn('teacher_target/step_0', raw_sources)
        # Learnable rotation/scaling is absent from direct target similarity:
        # these source rows must make that distinct cross-time ruler available.
        train = np.arange(8)
        x, _ = self.m.center_positions(sources['teacher_target/step_0'], train)
        y, _ = self.m.center_positions(targets['teacher/step_4'], train)
        w = np.linalg.lstsq(x[:8].reshape(-1, 2), y[:8].reshape(-1, 2), rcond=None)[0]
        self.assertGreater(self.m.score_predictions(y[8:], x[8:] @ w)['r2'], .999)
        self.assertLess(self.m.score_predictions(y[8:], x[8:])['r2'], .1)

    def test_time_grid_rejects_endpoint_without_teacher_query(self):
        self.assertEqual(self.m.time_indices(64, '0,8,63', None), [0, 8, 63])
        self.assertEqual(self.m.time_indices(8, None, '0,0.5,1'), [0, 4, 7])
        with self.assertRaises(ValueError):
            self.m.time_indices(64, '0,64', None)


if __name__ == '__main__':
    unittest.main()
