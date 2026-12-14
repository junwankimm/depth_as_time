"""CPU checks; Torch-specific checks run only where Torch is installed."""

import importlib.util
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from depth_as_time import probe_transition as probe


def fake_block():
    return SimpleNamespace(
        norm1=object(), attn_qkv=object(), attn_out=object(),
        norm2=object(), mlp=object(), adaLN_modulation=object(),
        n_heads=2, softcap=50, dropout=0.0, adaLN=True,
    )


class SelectionTests(unittest.TestCase):
    def test_selects_exact_components_and_restores_on_error(self):
        expected = {
            'whole': {'norm1', 'attn_qkv', 'attn_out', 'norm2', 'mlp', 'adaLN_modulation'},
            'core': {'norm1', 'attn_qkv', 'attn_out', 'norm2', 'mlp'},
            'modulation': {'adaLN_modulation'},
            'attention': {'norm1', 'attn_qkv', 'attn_out'},
            'mlp': {'norm2', 'mlp'},
        }
        for component, donor_attributes in expected.items():
            with self.subTest(component=component):
                recipient, donor = fake_block(), fake_block()
                model = SimpleNamespace(blocks=[recipient, donor])
                with self.assertRaisesRegex(RuntimeError, 'sentinel'):
                    with probe.substitute_block(model, 0, 1, component) as replacement:
                        self.assertIs(model.blocks[0], replacement)
                        self.assertIsNot(replacement, donor)
                        for name in expected['whole']:
                            owner = donor if name in donor_attributes else recipient
                            self.assertIs(getattr(replacement, name), getattr(owner, name))
                        raise RuntimeError('sentinel')
                self.assertIs(model.blocks[0], recipient)
                self.assertIs(model.blocks[1], donor)

    def test_identity_keeps_all_original_components(self):
        block = fake_block()
        model = SimpleNamespace(blocks=[block])
        for component in probe.COMPONENTS:
            with probe.substitute_block(model, 0, 0, component) as replacement:
                for name in ('norm1', 'attn_qkv', 'attn_out', 'norm2', 'mlp', 'adaLN_modulation'):
                    self.assertIs(getattr(replacement, name), getattr(block, name))
            self.assertIs(model.blocks[0], block)

    def test_invalid_selection_does_not_mutate_model(self):
        block = fake_block()
        model = SimpleNamespace(blocks=[block])
        for recipient, donor, component in ((-1, 0, 'core'), (0, 1, 'core'), (0, 0, 'bogus')):
            with self.assertRaises(ValueError):
                with probe.substitute_block(model, recipient, donor, component):
                    self.fail('invalid substitution entered')
            self.assertIs(model.blocks[0], block)

    def test_rejects_incompatible_attention_configuration(self):
        model = SimpleNamespace(blocks=[fake_block(), fake_block()])
        model.blocks[1].n_heads = 4
        with self.assertRaisesRegex(ValueError, 'n_heads'):
            with probe.substitute_block(model, 0, 1, 'core'):
                pass

    def test_indices_are_explicit_unique_and_zero_based(self):
        self.assertEqual(probe.parse_indices('all', 4), [0, 1, 2, 3])
        self.assertEqual(probe.parse_indices('3,0', 4), [3, 0])
        for value in ('-1', '4', '1,1', '', '1,,2'):
            with self.assertRaises(ValueError):
                probe.parse_indices(value, 4)


class MeasurementTests(unittest.TestCase):
    def test_partial_batches_cover_exactly_n_samples(self):
        self.assertEqual(probe.batch_ranges(7, 3), [(0, 3), (3, 6), (6, 7)])
        self.assertEqual(probe.batch_ranges(2, 8), [(0, 2)])
        for n, batch in ((0, 1), (1, 0), (-2, 1)):
            with self.assertRaises(ValueError):
                probe.batch_ranges(n, batch)

    def test_sequence_metrics_preserve_sequence_weight_and_kl_direction(self):
        reference = np.log(np.array([[[0.8, 0.2]], [[0.2, 0.8]]]))
        candidate = np.log(np.array([[[0.8, 0.2]], [[0.6, 0.4]]]))
        kl, agreement = probe.sequence_metrics(reference, candidate)
        np.testing.assert_allclose(kl, [0.0, 0.2 * math.log(1 / 3) + 0.8 * math.log(2)])
        np.testing.assert_array_equal(agreement, [1.0, 0.0])

    def test_json_refuses_overwrite_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'result.json'
            probe.write_result(path, {'values': [1.0, None]}, overwrite=False)
            with self.assertRaises(FileExistsError):
                probe.write_result(path, {'values': [2.0]}, overwrite=False)
            self.assertEqual(json.loads(path.read_text())['values'], [1.0, None])
            with self.assertRaises(ValueError):
                probe.write_result(path, {'values': [float('nan')]}, overwrite=True)
            self.assertEqual(json.loads(path.read_text())['values'], [1.0, None])
            probe.write_result(path, {'values': [2.0]}, overwrite=True)
            self.assertEqual(json.loads(path.read_text())['values'], [2.0])

    def test_cli_defaults_and_explicit_donors(self):
        args = probe.parse_args(['--out', 'new.json', '--donors', '0,6'])
        self.assertEqual(args.recipients, '5,6,7')
        self.assertEqual(args.donors, '0,6')
        self.assertEqual(args.teacher, 'FMLM-B-LM1B')
        self.assertFalse(args.overwrite)

    def test_run_requires_slurm_before_importing_gpu_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = probe.parse_args(['--out', str(Path(tmp) / 'unused.json')])
            with mock.patch.dict(probe.os.environ, {}, clear=True):
                with self.assertRaisesRegex(RuntimeError, 'SLURM_JOB_ID'):
                    probe.run(args)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch unavailable on login node')
class TorchInterventionTests(unittest.TestCase):
    def make_model(self):
        import torch

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                for name in ('norm1', 'attn_qkv', 'attn_out', 'norm2', 'mlp', 'adaLN_modulation'):
                    setattr(self, name, torch.nn.Linear(4, 4))
                self.n_heads, self.softcap, self.dropout, self.adaLN = 1, 50, 0.0, True

            def forward(self, x):
                gate = self.adaLN_modulation(x).sigmoid()
                x = x + gate * self.attn_out(self.attn_qkv(self.norm1(x)))
                return x + gate * self.mlp(self.norm2(x))

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([Block(), Block()])

            def forward(self, x):
                for block in self.blocks:
                    x = block(x)
                return x

        torch.manual_seed(1)
        return Model().eval(), torch.randn(2, 3, 4)

    def test_identity_matches_under_bfloat16_and_registry_is_unchanged(self):
        import torch
        model, x = self.make_model()
        original = tuple(model.blocks)
        keys = tuple(model.state_dict())
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            reference = model(x)
            for component in probe.COMPONENTS:
                with probe.substitute_block(model, 0, 0, component):
                    torch.testing.assert_close(model(x), reference, atol=2e-2, rtol=2e-2)
        self.assertEqual(tuple(model.blocks), original)
        self.assertEqual(tuple(model.state_dict()), keys)

    def test_capture_and_oracle_hooks_restore_after_exception(self):
        import torch
        model, x = self.make_model()
        block = model.blocks[0]
        before = len(block._forward_hooks)
        with self.assertRaisesRegex(RuntimeError, 'sentinel'):
            with probe.capture_block(block) as captured:
                model(x)
                self.assertEqual(len(captured), 1)
                raise RuntimeError('sentinel')
        self.assertEqual(len(block._forward_hooks), before)
        target = torch.ones(2, 3, 1)
        with self.assertRaisesRegex(RuntimeError, 'oracle sentinel'):
            with probe.oracle_norm_hook(block, target):
                model(x)
                raise RuntimeError('oracle sentinel')
        self.assertEqual(len(block._forward_hooks), before)

    def test_nonidentity_changes_output_without_mutating_source_registries(self):
        import torch
        model, x = self.make_model()
        recipient, donor = model.blocks
        original_qkv = recipient.attn_qkv
        original_modulation = recipient.adaLN_modulation
        reference = model(x)
        with probe.substitute_block(model, 0, 1, 'core') as replacement:
            self.assertIs(replacement.attn_qkv, donor.attn_qkv)
            self.assertIs(recipient.attn_qkv, original_qkv)
            self.assertIs(replacement.adaLN_modulation, original_modulation)
            self.assertFalse(torch.equal(model(x), reference))
        self.assertIs(model.blocks[0], recipient)
        self.assertIs(recipient.attn_qkv, original_qkv)
        torch.testing.assert_close(model(x), reference, atol=0, rtol=0)

    def test_same_input_diagnostics_reject_a_changed_prefix(self):
        import torch
        model, x = self.make_model()
        original = {'input': x, 'output': model.blocks[0](x)}
        changed = {'input': x + 0.1, 'output': model.blocks[1](x + 0.1)}
        with self.assertRaisesRegex(RuntimeError, 'prefix changed'):
            probe._residual_statistics(original, changed, changed['output'])

    def test_oracle_identity_is_exact_and_nonidentity_matches_norm(self):
        import torch
        model, x = self.make_model()
        reference = model.blocks[0](x)
        target = (reference - x).float().norm(dim=-1, keepdim=True)
        with probe.oracle_norm_hook(model.blocks[0], target, identity=True):
            torch.testing.assert_close(model.blocks[0](x), reference, atol=0, rtol=0)
        with probe.oracle_norm_hook(model.blocks[1], target):
            matched = model.blocks[1](x)
        torch.testing.assert_close((matched - x).norm(dim=-1, keepdim=True), target, atol=1e-5, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
