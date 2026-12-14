import importlib
import importlib.util
from pathlib import Path
import unittest
from depth_as_time import component_share as cs
from depth_as_time.eval_component_share import checked_metadata


class ObjectiveTests(unittest.TestCase):
    def test_old_default_metadata_is_compatible_but_silent_objective_change_is_rejected(self):
        old = {'teacher': 'x', 'variant': 'anchor6'}
        self.assertEqual(checked_metadata(old, dict(old, hidden_weight=1.))['hidden_weight'], 1.)
        with self.assertRaisesRegex(ValueError, 'hidden_weight'):
            checked_metadata(old, dict(old, hidden_weight=0.))

    def test_explicit_fork_preserves_weights_optimizer_noise_step_and_original_metadata(self):
        path = Path.cwd() / 'depth_as_time/fork_component_objective.py'
        self.assertTrue(path.exists(), 'explicit objective fork implementation missing')
        m = importlib.import_module('depth_as_time.fork_component_objective')
        base = {'metadata': {'teacher': 'x', 'hidden_weight': 1.}, 'step': 30000,
                'trainable': {'weight': [1., 2.]}, 'optimizer': {'step': 30000, 'moment': [3.]},
                'generator': [17, 23], 'curve': [{'step': 30000, 'loss': 2.}]}
        forked = m.fork_payload(base, 0.)
        for key in ('trainable', 'optimizer', 'generator', 'curve', 'step'):
            self.assertEqual(base[key], forked[key])
        self.assertEqual(base['metadata']['hidden_weight'], 1.)
        self.assertEqual(forked['metadata']['hidden_weight'], 0.)
        for invalid in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                m.fork_payload(base, invalid)

    @unittest.skipIf(cs.torch is None, 'Torch unavailable on login')
    def test_zero_hint_weight_removes_hidden_gradient_but_keeps_endpoint_gradient(self):
        self.assertTrue(hasattr(cs, 'combine_losses'))
        t = cs.torch
        h, k = t.tensor(2., requires_grad=True), t.tensor(3., requires_grad=True)
        cs.combine_losses(h*h, k*k, 0., 2.).backward()
        self.assertIsNone(h.grad)
        self.assertEqual(float(k.grad), 12.)
        h, k = t.tensor(2., requires_grad=True), t.tensor(3., requires_grad=True)
        cs.combine_losses(h*h, k*k, 1., 2.).backward()
        self.assertEqual(float(h.grad), 4.)
        self.assertEqual(float(k.grad), 12.)


if __name__ == '__main__':
    unittest.main()
