"""Standalone export must rebuild from config, never pretrained weights."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch


class GaussianExportTests(unittest.TestCase):
    def test_config_only_reload_restores_tied_state_without_input_embedding(self):
        import sys
        folder = Path(__file__).resolve().parent
        if folder.name == 'tests':
            folder = folder.parent
        sys.path.insert(0, str(folder.parent))
        from depth_as_time import gaussian_input as g
        self.assertTrue(hasattr(g, 'export_generator'), 'Standalone export implementation missing')
        if g.torch is None:
            self.skipTest('Torch unavailable on login; run in Slurm')
        import torch
        from omegaconf import OmegaConf
        from models.dit import DIT
        from depth_as_time.component_share import ComponentShared
        config = OmegaConf.create({'algo': {'name': 'fmlm', 'causal_attention': False,
                                           'double_temb': True},
                                   'model': {'hidden_size': 8, 'cond_dim': 4, 'n_heads': 2,
                                             'n_blocks': 8, 'dropout': 0., 'scale_by_sigma': False}})
        source = ComponentShared(DIT(config, 31).eval(), 'anchor6', fold_batch_size=2)
        deployed = g.GaussianInputGenerator(source)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'standalone.pt'
            g.export_generator(deployed, path)
            with patch.object(DIT, 'from_pretrained', side_effect=AssertionError('No pretrained access allowed')):
                restored = g.load_generator(path, device='cpu')
            self.assertEqual(g.storage_counts(deployed), g.storage_counts(restored))
            self.assertFalse(any('vocab_embed.embedding' in key for key in restored.state_dict()))
            for key, value in deployed.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[key]), key)
            blocks = restored.model.backbone.blocks
            self.assertIs(blocks[0].mlp, blocks[1].mlp)
            self.assertIsNot(blocks[0].mlp, blocks[6].mlp)


if __name__ == '__main__':
    unittest.main()
