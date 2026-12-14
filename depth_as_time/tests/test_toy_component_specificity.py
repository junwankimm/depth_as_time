import unittest
import numpy as np

from depth_as_time.toy import probe_component_specificity as probe


class SpecificityTests(unittest.TestCase):
    def test_transition_is_zero_based_and_uses_unmodified_readout(self):
        self.assertEqual(probe.transition_slot([.1, .2, .7, .8]), 1)
        self.assertEqual(probe.transition_slot([.1, .5, .6]), 0)

    def test_same_donors_exclude_all_three_recipients(self):
        self.assertEqual(probe.contrast_donors(8, 4), [0, 1, 2, 6, 7])
        self.assertIsNone(probe.contrast_donors(8, 0))
        self.assertIsNone(probe.contrast_donors(8, 7))

    def test_contrast_averages_donors_then_subtracts_neighbors(self):
        rows = []
        for recipient in range(5):
            for donor in range(5):
                for component in ('attention', 'mlp'):
                    value = .9 if component == 'attention' else (.3 if recipient == 2 else .8)
                    # These donors must be excluded for every recipient.
                    if donor in (1, 2, 3):
                        value = 0
                    rows.append(dict(recipient=recipient, donor=donor, component=component,
                                     oracle_norm_matching=True, token_agreement=[value, value]))
        result = probe.transition_contrast(rows, 5, 2)
        np.testing.assert_allclose(result['per_sequence'], [.5, .5])
        self.assertEqual(result['donors'], [0, 4])

    def test_marginal_diagnostics_expose_duplicate_tokens(self):
        result = probe.marginal_summary([[0, 0], [0, 1], [1, 2], [1, 3]], 4)
        np.testing.assert_allclose(result['probabilities'][0], [.5, .5, 0, 0])
        np.testing.assert_allclose(result['entropy'], [np.log(2), np.log(4)])


if __name__ == '__main__':
    unittest.main()
