"""Regression checks for scientifically important pipeline bookkeeping."""
import importlib.util
import contextlib
import io
from pathlib import Path
import unittest

import numpy as np

PATH = Path(__file__).resolve().parents[1] / 'elf' / 'probe_pipeline.py'


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if PATH.exists():
            spec = importlib.util.spec_from_file_location('probe_pipeline', PATH)
            cls.mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.mod)
        else:
            cls.mod = None

    def test_restart_uses_previous_prediction_not_current(self):
        self.assertIsNotNone(self.mod, 'paired-state audit implementation is missing')
        traj = [(0., 'z0', 'pred0'), (.2, 'z1', 'pred1'), (.5, 'z2', 'pred2')]
        self.assertEqual(self.mod.restart_pair(traj, 0, 'zero'), ('z0', 'zero'))
        self.assertEqual(self.mod.restart_pair(traj, 2, 'zero'), ('z2', 'pred1'))
        with self.assertRaises(ValueError):
            self.mod.restart_pair(traj, -1, 'zero')
        with self.assertRaises(ValueError):
            self.mod.restart_pair(traj, 3, 'zero')

    def test_empty_restart_cannot_claim_a_passed_control(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.mod.parse_args(['--restarts', ''])

    def test_denoiser_context_comparison_is_opt_in(self):
        args = self.mod.parse_args(['--out', '/tmp/unused-elf-pipeline-metadata-test'])
        self.assertEqual(getattr(args, 'compare_denoise_context', None), False)
        args = self.mod.parse_args(['--compare-denoise-context', '--out', '/tmp/unused-elf-pipeline-metadata-test'])
        self.assertTrue(args.compare_denoise_context)

    def test_commit_is_first_permanent_match_not_first_match(self):
        self.assertIsNotNone(self.mod, 'commit audit implementation is missing')
        tokens = np.array([[[1, 8, 3]], [[2, 9, 3]], [[1, 9, 4]], [[1, 9, 4]]])
        self.assertEqual(self.mod.commit_depth(tokens).tolist(), [[2, 1, 2]])

    def test_prefix_cannot_relay_new_cross_token_information(self):
        self.assertIsNotNone(self.mod, 'context mask implementation is missing')
        mask = self.mod.no_new_context_mask(2, 3)
        expected = np.array([[1,1,0,0,0], [1,1,0,0,0], [1,1,1,0,0],
                             [1,1,0,1,0], [1,1,0,0,1]], dtype=bool)
        np.testing.assert_array_equal(mask, expected)

    def test_summary_weights_sequences_not_batches(self):
        self.assertIsNotNone(self.mod, 'sequence summary implementation is missing')
        result = self.mod.sequence_summary([[1., 2.], [1., 2.], [7., 8.]], seed=2)
        self.assertEqual(result['n_sequences'], 3)
        np.testing.assert_allclose(result['mean'], [3., 4.])
        self.assertEqual(len(result['per_sequence']), 3)
        with self.assertRaises(ValueError):
            self.mod.sequence_summary([[float('nan')]])


if __name__ == '__main__':
    unittest.main()
