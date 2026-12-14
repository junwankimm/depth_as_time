import importlib.util
from pathlib import Path
import unittest
import numpy as np


class QualityMaskTests(unittest.TestCase):
    def load(self):
        path = Path(__file__).resolve().parents[1] / 'audit_generation_quality.py'
        self.assertTrue(path.exists(), 'quality audit implementation missing')
        spec = importlib.util.spec_from_file_location('quality_audit', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_real_eos_included_once_later_text_and_padding_excluded(self):
        m = self.load()
        ids = np.array([[5, 6, 2, 7, 2, 2], [5, 6, 7, 2, 2, 2]])
        attention = np.array([[1, 1, 1, 1, 1, 0], [1, 1, 1, 0, 0, 0]])
        np.testing.assert_array_equal(m.valid_targets(ids, attention, 2),
                                      [[True, True, False, False, False],
                                       [True, True, False, False, False]])

    def test_no_eos_scores_all_real_shifted_targets(self):
        m = self.load()
        np.testing.assert_array_equal(m.valid_targets(np.array([[1, 4, 7]]), np.ones((1, 3)), 2),
                                      [[True, True]])

    def test_explicit_source_bos_is_not_a_termination(self):
        m = self.load()
        ids = np.array([[2, 5, 6, 2, 7]])
        np.testing.assert_array_equal(m.valid_targets(ids, np.ones_like(ids), 2, initial_bos=[True]),
                                      [[True, True, True, False]])

    def test_perplexity_weights_tokens_not_mean_sequence_ppl(self):
        m = self.load()
        self.assertAlmostEqual(m.aggregate_ppl([0, 4], [1, 3])['ppl'], np.e)
        with self.assertRaises(ValueError):
            m.aggregate_ppl([0], [0])

    def test_paired_ppl_ratio_resamples_the_same_sequences(self):
        m = self.load()
        reference = {'per_sequence_nll': [1., 6.], 'per_sequence_count': [1, 3]}
        shifted = {'per_sequence_nll': [2., 9.], 'per_sequence_count': [1, 3]}
        result = m.paired_ppl_ratio(shifted, reference)
        self.assertAlmostEqual(result['ratio'], np.e)
        np.testing.assert_allclose(result['sequence_bootstrap_ci95'], [np.e, np.e])
        with self.assertRaises(ValueError):
            m.paired_ppl_ratio(shifted, {'per_sequence_nll': [1.], 'per_sequence_count': [1]})
