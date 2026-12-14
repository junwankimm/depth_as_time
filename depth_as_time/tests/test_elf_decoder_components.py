"""ELF swaps preserve complete donor components and whole-block norm matching."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

PATH = Path(__file__).resolve().parents[1] / 'elf/probe_decoder_components.py'
spec = importlib.util.spec_from_file_location('elf_decoder_components', PATH)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def fake_block():
    return SimpleNamespace(norm1=object(), attn=object(), norm2=object(), mlp=object(),
                           hidden_size=4, num_heads=1, mlp_ratio=4., attn_drop=0., proj_drop=0.)


class SelectionTests(unittest.TestCase):
    def test_exact_component_mapping_and_exception_restoration(self):
        for component, expected in [('attention', {'norm1', 'attn'}), ('mlp', {'norm2', 'mlp'})]:
            original, donor = fake_block(), fake_block()
            model = SimpleNamespace(blocks=[original, donor])
            with self.assertRaisesRegex(RuntimeError, 'sentinel'):
                with probe.substitute_decoder_component(model, 0, 1, component) as replacement:
                    for name in ['norm1', 'attn', 'norm2', 'mlp']:
                        self.assertIs(getattr(replacement, name), getattr(donor if name in expected else original, name))
                    raise RuntimeError('sentinel')
            self.assertIs(model.blocks[0], original)
            self.assertIs(model.blocks[1], donor)

    def test_common_donors_exclude_all_three_recipients(self):
        rows = probe.intervention_rows(12)
        self.assertEqual(len(rows), 120)
        for recipient in [5, 6, 7]:
            donors = {row['donor'] for row in rows if row['recipient'] == recipient and not row['identity_control']}
            self.assertEqual(donors, {0, 1, 2, 3, 4, 8, 9, 10, 11})
        self.assertEqual(sum(row['identity_control'] for row in rows), 12)
        with self.assertRaises(ValueError):
            probe.intervention_rows(10)

    def test_invalid_substitution_leaves_model_untouched(self):
        original = fake_block()
        model = SimpleNamespace(blocks=[original])
        for recipient, donor, component in [(-1, 0, 'mlp'), (0, 1, 'mlp'), (0, 0, 'whole')]:
            with self.assertRaises(ValueError):
                with probe.substitute_decoder_component(model, recipient, donor, component):
                    pass
            self.assertIs(model.blocks[0], original)

    def test_paired_contrast_uses_same_donors_and_excludes_identities(self):
        rows = probe.intervention_rows(12)
        for row in rows:
            if row['identity_control']:
                value = 1.
            elif row['oracle_norm_matching']:
                value = .9 if row['component'] == 'attention' else (.5 if row['recipient'] == 6 else .8)
            else:
                value = .8 if row['component'] == 'attention' else (.2 if row['recipient'] == 6 else .6)
            if not row['identity_control']:
                value += row['donor'] / 1000
            row['token_agreement'] = [value, value - .01, value + .01]
        result = probe.paired_contrasts(rows, 3)
        for mode, expected in [('raw', .4), ('norm_matched', .3)]:
            np.testing.assert_allclose(result[mode]['attention_minus_mlp_neighbor_contrast']['per_sequence'],
                                       [expected] * 3, atol=1e-14)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch unavailable on login node')
class TorchTests(unittest.TestCase):
    def make_model(self):
        import torch

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.hidden_size, self.num_heads, self.mlp_ratio = 4, 1, 4.
                self.attn_drop, self.proj_drop = 0., 0.
                for name in ['norm1', 'attn', 'norm2', 'mlp']:
                    setattr(self, name, torch.nn.Linear(4, 4))

            def forward(self, x):
                x = x + self.attn(self.norm1(x))
                return x + self.mlp(self.norm2(x))

        torch.manual_seed(17)
        model = torch.nn.Module()
        model.blocks = torch.nn.ModuleList([Block(), Block()])
        return model.eval(), torch.randn(2, 5, 4)  # first two positions stand for prefix tokens

    def test_identity_and_registry_restoration_are_exact(self):
        import torch
        model, x = self.make_model()
        original = model.blocks[0]
        state = {k: v.clone() for k, v in model.state_dict().items()}
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            reference = original(x)
            for component in ['attention', 'mlp']:
                with probe.substitute_decoder_component(model, 0, 0, component) as replacement:
                    torch.testing.assert_close(replacement(x), reference, atol=0, rtol=0)
        self.assertIs(model.blocks[0], original)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, state[key], atol=0, rtol=0)

    def test_oracle_matches_total_block_update_including_prefix(self):
        import torch
        model, x = self.make_model()
        with torch.no_grad():
            ref = model.blocks[0](x)
            target = (ref - x).norm(dim=-1, keepdim=True)
            with probe.substitute_decoder_component(model, 0, 1, 'attention') as replacement:
                raw = replacement(x)
                with probe.T.oracle_norm_hook(replacement, target):
                    actual = replacement(x)
                expected = x + (raw - x) * target / (raw - x).norm(dim=-1, keepdim=True)
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close((actual - x).norm(dim=-1, keepdim=True), target, atol=1e-6, rtol=1e-6)
                self.assertFalse(torch.equal(raw, actual))


if __name__ == '__main__':
    unittest.main()
