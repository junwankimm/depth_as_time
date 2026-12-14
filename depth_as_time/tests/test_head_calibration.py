import importlib
import hashlib
import json
import tempfile
from pathlib import Path
import unittest


class HeadCalibrationTests(unittest.TestCase):
    def test_finished_variant_can_resume_but_changed_source_or_tokens_cannot(self):
        m = importlib.import_module('depth_as_time.calibrate_component_head')
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            marker, tokens = directory/'completed.json', directory/'tokens.npz'
            tokens.write_bytes(b'fixed token artifact')
            metadata, evaluation = {'base_sha256': 'base'}, {'seed': 7, 'n': 16}
            record = {'head_calibration': metadata, 'evaluation_signature': evaluation,
                      'tokens_sha256': hashlib.sha256(tokens.read_bytes()).hexdigest(), 'agreement': .7}
            marker.write_text(json.dumps(record))
            self.assertEqual(m.load_finished_variant(marker, tokens, metadata, evaluation), record)
            with self.assertRaises(ValueError):
                m.load_finished_variant(marker, tokens, {'base_sha256': 'other'}, evaluation)
            with self.assertRaises(ValueError):
                m.load_finished_variant(marker, tokens, metadata, {'seed': 8, 'n': 16})
            tokens.write_bytes(b'changed token artifact')
            with self.assertRaises(ValueError):
                m.load_finished_variant(marker, tokens, metadata, evaluation)

    def setup_model(self):
        m = importlib.import_module('depth_as_time.calibrate_component_head')
        if m.torch is None:
            self.skipTest('Torch unavailable on login; run in Slurm')
        torch, nn = m.torch, m.torch.nn
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Module()
                self.backbone.features = nn.Linear(3, 4)
                self.backbone.output_layer = nn.Module()
                self.backbone.output_layer.linear = nn.Linear(4, 5)
            def forward(self, x):
                return self.backbone.output_layer.linear(self.backbone.features(x).tanh()).log_softmax(-1)
        torch.manual_seed(17)
        model = Model()
        m.configure_head_only(model)
        return m, model

    def test_only_existing_linear_head_changes_and_loss_decreases(self):
        m, model = self.setup_model()
        t = m.torch
        old = {n: p.detach().clone() for n, p in model.named_parameters()}
        params = [p for p in model.parameters() if p.requires_grad]
        self.assertEqual(len(params), 2)
        opt = t.optim.SGD(params, lr=.2)
        x = t.randn(16, 3)
        target = t.full((16,), 2, dtype=t.long)
        before = float(t.nn.functional.nll_loss(model(x), target))
        for _ in range(5):
            opt.zero_grad(); loss = t.nn.functional.nll_loss(model(x), target)
            loss.backward(); opt.step()
        self.assertLess(float(loss), before)
        for name, p in model.named_parameters():
            if 'output_layer.linear' not in name:
                self.assertTrue(t.equal(p, old[name]))
        self.assertFalse(t.equal(model.backbone.output_layer.linear.weight,
                                 old['backbone.output_layer.linear.weight']))

    def test_resume_restores_head_adam_and_next_noise(self):
        m, model = self.setup_model()
        t = m.torch
        opt = t.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.01)
        g = t.Generator().manual_seed(19)
        def step(model, opt, g):
            x = t.randn(8, 3, generator=g)
            opt.zero_grad(); loss = -model(x)[:, 2].mean(); loss.backward(); opt.step()
        step(model, opt, g)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'last.pt'
            meta = {'base_sha256': 'fixed', 'lr': .01}
            m.save_head_checkpoint(p, model, opt, g, 1, meta)
            _, resumed = self.setup_model()
            ropt = t.optim.Adam([p for p in resumed.parameters() if p.requires_grad], lr=.01)
            rg = t.Generator().manual_seed(999)
            self.assertEqual(m.load_head_checkpoint(p, resumed, ropt, rg, meta), 1)
            step(model, opt, g); step(resumed, ropt, rg)
            for a, b in zip(model.parameters(), resumed.parameters()):
                self.assertTrue(t.equal(a, b))
            with self.assertRaisesRegex(ValueError, 'base_sha256'):
                m.load_head_checkpoint(p, resumed, ropt, rg, dict(meta, base_sha256='changed'))
