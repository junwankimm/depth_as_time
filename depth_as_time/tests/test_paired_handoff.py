"""CPU regression checks for paired-state recovery bookkeeping."""
import contextlib
import importlib.util
import io
from pathlib import Path
import unittest

import numpy as np

PATH = Path(__file__).resolve().parents[1] / 'elf' / 'probe_paired_handoff.py'


class PairedHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = None
        if PATH.exists():
            spec = importlib.util.spec_from_file_location('probe_paired_handoff', PATH)
            cls.mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.mod)

    def setUp(self):
        self.assertIsNotNone(self.mod, 'paired handoff implementation missing')

    def test_pair_uses_previous_prediction_including_boundary(self):
        trajectory = [(0., 'z0', 'x0'), (.2, 'z1', 'x1'), (.7, 'z2', 'x2')]
        self.assertEqual(self.mod.restart_pair(trajectory, 0, 'initial'), ('z0', 'initial'))
        self.assertEqual(self.mod.restart_pair(trajectory, 2, 'initial'), ('z2', 'x1'))
        with self.assertRaises(ValueError):
            self.mod.restart_pair(trajectory, 3, 'initial')

    def test_train_only_means_restore_unsampled_positions(self):
        # Training means are [2,20,200]. Held-out values must not change them.
        x = np.array([[[1.], [10.], [100.]], [[3.], [30.], [300.]],
                      [[900.], [9000.], [90000.]]], dtype=np.float32)
        centered, mean = self.mod.center_positions(x, [0, 1])
        np.testing.assert_array_equal(mean[:, 0], [2., 20., 200.])
        pred = self.mod.restore_pair(np.array([[[1., 2.], [3., 4.], [5., 6.]]]),
                                     np.concatenate([mean, mean * 2], -1), [2., 10.])
        np.testing.assert_array_equal(pred, [[[4., 24.], [26., 80.], [210., 460.]]])
        np.testing.assert_array_equal(centered[:2].mean(0), np.zeros((3, 1)))

    def test_sequence_splits_disjoint_and_reproducible(self):
        split = self.mod.sequence_splits(64, 17)
        self.assertEqual([len(split[k]) for k in ('train', 'val', 'test')], [40, 12, 12])
        self.assertEqual(len(set(np.concatenate(list(split.values())).tolist())), 64)
        for key in split:
            np.testing.assert_array_equal(split[key], self.mod.sequence_splits(64, 17)[key])

    def test_pair_scaling_uses_only_train_and_sampled_positions(self):
        pair = np.array([[[1., 10.], [100., 1000.]],
                         [[3., 30.], [300., 3000.]],
                         [[900., 9000.], [90000., 900000.]]], dtype=np.float32)
        mean, scales = self.mod.pair_normalization(pair, [0, 1], [0])
        np.testing.assert_array_equal(mean, [[2., 20.], [200., 2000.]])
        np.testing.assert_allclose(scales, [1., 10.])

    def test_validation_selects_joint_pair_loss_and_rejects_nonfinite(self):
        self.assertEqual(self.mod.select_lambda([.6, .2, .3]), 1)
        with self.assertRaises(ValueError):
            self.mod.select_lambda([.2, np.nan])

    def test_fixed_inference_batch_padding_preserves_actual_sequences(self):
        # A final B1 must infer as B2 without adding a sequence to fitted/scored data.
        values = np.array([10, 20, 30, 40, 50])
        reconstructed = []
        for offset in range(0, len(values), 2):
            actual = values[offset:offset + 2]
            padded = actual[self.mod.padded_batch_indices(len(actual), 2)]
            self.assertEqual(len(padded), 2)
            reconstructed.extend(padded[:len(actual)].tolist())
        self.assertEqual(reconstructed, [10, 20, 30, 40, 50])
        np.testing.assert_array_equal(self.mod.padded_batch_indices(1, 4), [0, 0, 0, 0])
        np.testing.assert_array_equal(self.mod.padded_batch_indices(3, 4), [0, 1, 2, 2])
        for actual, configured in ((0, 2), (3, 2), (1, 0)):
            with self.assertRaises(ValueError):
                self.mod.padded_batch_indices(actual, configured)

    def test_cli_times_are_query_indices_and_empty_controls_rejected(self):
        args = self.mod.parse_args(['--n', '12', '--steps', '8', '--times', '2,4',
                                    '--out', '/tmp/nonexistent_paired_handoff_unit.json'])
        self.assertEqual(args.indices, [2, 4])
        for invalid in ('', '8', '-1'):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.mod.parse_args(['--steps', '8', '--times', invalid,
                                     '--out', '/tmp/nonexistent_paired_handoff_unit.json'])


if __name__ == '__main__':
    unittest.main()
