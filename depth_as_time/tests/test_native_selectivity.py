import importlib.util
from types import SimpleNamespace
import unittest
import numpy as np


def subject():
    from depth_as_time import probe_native_selectivity
    return probe_native_selectivity


class NativeSelectivityTests(unittest.TestCase):
    def test_signed_original_token_damage_keeps_improvements(self):
        p = subject()
        ref = np.log([[.8, .6]])
        candidate = np.log([[.4, .9]])
        np.testing.assert_allclose(p.signed_damage(ref, candidate), [[np.log(2), np.log(2/3)]])
        with self.assertRaises(ValueError):
            p.signed_damage(ref, candidate[:, :1])

    def test_primary_contrast_uses_both_components_and_recipients(self):
        p = subject()
        rows = p.intervention_rows(6, 7)
        self.assertEqual(len(rows), 16)
        damage = np.zeros((len(rows), 2, 3))
        for i, r in enumerate(rows):
            if r['identity_control']:
                damage[i] = 1000  # self controls must never enter the contrast
            else:
                damage[i] = {(6, 'mlp'): 8, (6, 'attention'): 2,
                             (7, 'mlp'): 3, (7, 'attention'): 1}[r['recipient'], r['component']]
                if r['oracle_norm_matching']:
                    damage[i] *= -2
        np.testing.assert_array_equal(p.primary_contrast(damage, rows, 6, 7, False), np.full((2, 3), 4))
        np.testing.assert_array_equal(p.primary_contrast(damage, rows, 6, 7, True), np.full((2, 3), -8))

    def test_group_summary_uses_fixed_groups_excludes_specials_and_matches_within_sequence(self):
        p = subject()
        delta = np.array([[10., 2., 1000., 6.], [9., 3., 1000., 6.]])
        commit = np.array([[7, 6, 7, 8], [7, 6, 7, 8]])
        valid = np.array([[1, 1, 0, 1], [1, 1, 0, 1]], dtype=bool)
        out = p.group_summary(delta, commit, np.full((2, 4), .8), np.ones((2, 4)), valid, 7)
        self.assertAlmostEqual(out['joint_matched']['contrast'], 5.25)
        self.assertEqual(out['joint_matched']['effective_tokens_per_group'], 2)
        self.assertEqual(out['joint_matched']['transition_coverage'], 1)
        self.assertEqual(out['joint_matched']['neighbor_coverage'], .5)

    def test_weight_swap_keeps_recipient_normalization_and_restores_after_exception(self):
        p = subject()
        def block():
            return SimpleNamespace(**{k: object() for k in ('norm1', 'norm2', 'mlp', 'attn_qkv', 'attn_out', 'adaLN_modulation')},
                                   n_heads=1, softcap=0, dropout=0., adaLN=True)
        model = SimpleNamespace(blocks=[block(), block()])
        original, donor = model.blocks
        for component in ('attention', 'mlp'):
            with self.assertRaisesRegex(RuntimeError, 'sentinel'):
                with p.weight_substitution(model, 0, 1, component) as replaced:
                    self.assertIs(replaced.norm1, original.norm1)
                    self.assertIs(replaced.norm2, original.norm2)
                    self.assertIs(replaced.adaLN_modulation, original.adaLN_modulation)
                    self.assertIs(replaced.mlp if component == 'mlp' else replaced.attn_qkv,
                                  donor.mlp if component == 'mlp' else donor.attn_qkv)
                    raise RuntimeError('sentinel')
            self.assertIs(model.blocks[0], original)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch unavailable on login node')
class NativeSelectivityTorchTests(unittest.TestCase):
    def test_full_downstream_matches_manual_weight_only_substitution_and_restores(self):
        import torch
        from depth_as_time.tests.test_transition import TorchInterventionTests
        model, x = TorchInterventionTests().make_model()
        p = subject()
        first, second = model.blocks
        original = model(x)
        gate = first.adaLN_modulation(x).sigmoid()
        a = x + gate * first.attn_out(first.attn_qkv(first.norm1(x)))
        expected = second(a + gate * second.mlp(first.norm2(a)))
        with p.weight_substitution(model, 0, 1, 'mlp'):
            torch.testing.assert_close(model(x), expected, atol=0, rtol=0)
        torch.testing.assert_close(model(x), original, atol=0, rtol=0)

    def test_oracle_uses_whole_block_update_and_self_bypasses_rescaling(self):
        import torch
        from depth_as_time.tests.test_transition import TorchInterventionTests
        from depth_as_time.probe_transition import oracle_norm_hook
        model, x = TorchInterventionTests().make_model()
        p = subject()
        block = model.blocks[0]
        baseline = block(x)
        norm = (baseline - x).norm(dim=-1, keepdim=True)
        with p.weight_substitution(model, 0, 1, 'mlp') as replacement:
            with oracle_norm_hook(replacement, norm):
                changed = replacement(x)
                torch.testing.assert_close((changed-x).norm(dim=-1, keepdim=True), norm, atol=1e-5, rtol=1e-5)
        with p.weight_substitution(model, 0, 0, 'mlp') as replacement:
            with oracle_norm_hook(replacement, norm, identity=True):
                torch.testing.assert_close(replacement(x), baseline, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
