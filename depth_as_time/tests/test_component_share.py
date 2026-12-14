"""CPU metadata tests; tensor tests also run in the Slurm PyTorch image."""
import copy
import unittest
from depth_as_time import component_share as cs


class MetadataTests(unittest.TestCase):
    def test_anchor_initialization_is_explicit(self):
        self.assertEqual(getattr(cs.parse_args(['--out', 'unused']), 'anchor_init', None), 'own')
        self.assertEqual(cs.parse_args(['--out', 'unused', '--anchor-init', 'shared']).anchor_init, 'shared')

    def test_transplant_source_is_separate_from_reserved_slot(self):
        args = cs.parse_args(['--out', 'unused', '--variants', 'anchor7', '--anchor-source', '6'])
        self.assertEqual(args.anchor_source, 6)

    def test_cli_default_and_explicit_donor(self):
        self.assertEqual(cs.parse_args(['--out', 'unused']).donor, 5)
        self.assertEqual(cs.parse_args(['--out', 'unused', '--donor', '0']).donor, 0)

    def test_partial_batch_keeps_every_sequence(self):
        self.assertEqual(cs.batch_sizes(19, 8), [8, 8, 3])
        self.assertEqual(cs.batch_sizes(3, 8), [3])
        with self.assertRaises(ValueError):
            cs.batch_sizes(0, 8)

    def test_resume_rejects_changed_scientific_metadata(self):
        saved = {'variant': 'anchor6', 'seed': 0, 'lr': 1e-4, 'depth': 12}
        cs.validate_resume(saved, dict(saved))
        for key, value in [('variant', 'all'), ('seed', 1), ('lr', 2e-4), ('depth', 8)]:
            changed = dict(saved, **{key: value})
            with self.assertRaisesRegex(ValueError, key):
                cs.validate_resume(saved, changed)

    def test_resume_initializes_only_absent_variants(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'anchor6'
            self.assertFalse(cs.resume_variant(path, True))
            path.mkdir()
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                cs.resume_variant(path, True)
            (path / 'last.pt').touch()
            self.assertTrue(cs.resume_variant(path, True))

    def test_variants_are_explicit_and_unique(self):
        self.assertEqual(cs.parse_variants('all,anchor5,anchor6,anchor7'),
                         ['all', 'anchor5', 'anchor6', 'anchor7'])
        self.assertEqual(cs.parse_variants('anchor3,anchor4,anchor10'), ['anchor3', 'anchor4', 'anchor10'])
        for spec in ['all,all', 'anchor12', 'anchor01', '']:
            with self.assertRaises(ValueError):
                cs.parse_variants(spec)


@unittest.skipIf(cs.torch is None, 'PyTorch unavailable on login; run in Slurm image')
class TensorTests(unittest.TestCase):
    def make_teacher(self):
        torch, nn = cs.torch, cs.nn
        class Time(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(1, 4)
            def forward(self, t):
                return self.proj(t[:, None])
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.adaLN_modulation = nn.Linear(4, 24)
                self.attn_qkv = nn.Linear(4, 4)
                self.attn_out = nn.Linear(4, 4)
                self.mlp = nn.Linear(4, 4)
                self.norm1 = nn.LayerNorm(4)
                self.norm2 = nn.LayerNorm(4)
            def forward(self, x, rotary=None, c=None, seqlens=None):
                a, b, g, d, e, f = self.adaLN_modulation(c)[:, None].chunk(6, -1)
                x = x + g * self.attn_out(self.attn_qkv(self.norm1(x) * (1 + b) + a))
                return x + f * self.mlp(self.norm2(x) * (1 + e) + d)
        class Teacher(nn.Module):
            def __init__(self):
                super().__init__()
                self.sigma_map, self.sigma_map_prime = Time(), Time()
                self.blocks = nn.ModuleList([Block() for _ in range(8)])
                self.vocab_embed = nn.Linear(4, 4)
                self.output_layer = nn.Linear(4, 4)
        torch.manual_seed(7)
        return Teacher().eval()

    def test_fold_reproduces_bfloat16_block_outputs(self):
        torch = cs.torch
        teacher = self.make_teacher()
        student = cs.ComponentShared(teacher, 'untied_folded')
        c = cs.task_condition(teacher, 3)
        x = torch.randn(3, 5, 4)
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            for original, folded in zip(teacher.blocks, student.backbone.blocks):
                self.assertTrue(torch.equal(original.adaLN_modulation(c), folded.adaLN_modulation(c)))
                self.assertTrue(torch.equal(original(x, c=c), folded(x, c=c)))

    def test_fold_uses_declared_batch_condition_not_singleton(self):
        torch, nn = cs.torch, cs.nn
        teacher = self.make_teacher()
        class BatchSensitiveTime(nn.Module):
            # Reproduce the singleton-vs-batched numerical convention observed
            # in the real teacher's CUDA time-embedding GEMM.
            def __init__(self, time):
                super().__init__()
                self.time = time
            def forward(self, t):
                return self.time(t) + float(t.shape[0] > 1)
        teacher.sigma_map = BatchSensitiveTime(teacher.sigma_map)
        student = cs.ComponentShared(teacher, 'untied_folded', fold_batch_size=3)
        c = cs.task_condition(teacher, 3)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            for source, block in zip(teacher.blocks, student.backbone.blocks):
                self.assertTrue(torch.equal(source.adaLN_modulation(c), block.adaLN_modulation(c)))
                self.assertEqual(block.adaLN_modulation.value.numel(), 24)

    def test_sharing_anchor_and_teacher_immutability(self):
        torch = cs.torch
        teacher = self.make_teacher()
        original = copy.deepcopy(teacher.state_dict())
        student = cs.ComponentShared(teacher, 'anchor6')
        blocks = student.backbone.blocks
        self.assertIs(blocks[0].attn_qkv, blocks[6].attn_qkv)
        self.assertIs(blocks[0].mlp, blocks[7].mlp)
        self.assertIsNot(blocks[0].mlp, blocks[6].mlp)
        self.assertIsNot(blocks[0].norm1, blocks[1].norm1)
        self.assertTrue(torch.equal(blocks[6].mlp.weight, teacher.blocks[6].mlp.weight))
        with torch.no_grad():
            blocks[0].attn_qkv.weight.add_(1)
        for key, value in teacher.state_dict().items():
            self.assertTrue(torch.equal(value, original[key]), key)
        expected = sum(p.numel() for p in {id(p): p for p in blocks.parameters()}.values())
        self.assertEqual(cs.parameter_counts(student)['blocks'], expected)
        self.assertLess(expected, sum(p.numel() for p in teacher.blocks.parameters()))
        self.assertTrue(all(not p.requires_grad for p in student.backbone.vocab_embed.parameters()))

    def test_anchor_at_donor_still_has_independent_mlp(self):
        student = cs.ComponentShared(self.make_teacher(), 'anchor5')
        blocks = student.backbone.blocks
        self.assertIsNot(blocks[5].mlp, blocks[0].mlp)
        self.assertIs(blocks[0].mlp, blocks[7].mlp)
        self.assertEqual(cs.parameter_counts(student)['blocks'],
                         cs.parameter_counts(cs.ComponentShared(self.make_teacher(), 'anchor6'))['blocks'])

    def test_two_digit_anchor_is_not_truncated(self):
        teacher = self.make_teacher()
        teacher.blocks.extend([copy.deepcopy(teacher.blocks[0]) for _ in range(4)])
        student = cs.ComponentShared(teacher, 'anchor10')
        blocks = student.backbone.blocks
        self.assertIsNot(blocks[10].mlp, blocks[0].mlp)
        self.assertIs(blocks[0].mlp, blocks[1].mlp)
        with self.assertRaises(ValueError):
            cs.ComponentShared(self.make_teacher(), 'anchor10')

    def test_shared_init_equal_function_but_independent_anchor(self):
        torch = cs.torch
        teacher = self.make_teacher()
        models = [cs.ComponentShared(teacher, v, anchor_init='shared', fold_batch_size=3)
                  for v in ('all', 'anchor5', 'anchor6', 'anchor7')]
        c = cs.task_condition(teacher, 3)
        x = torch.randn(3, 5, 4)
        outputs = []
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            for model in models:
                h = x.clone()
                for block in model.backbone.blocks:
                    h = block(h, c=c)
                outputs.append(h)
        self.assertTrue(all(torch.equal(outputs[0], out) for out in outputs[1:]))
        self.assertEqual(len({cs.parameter_counts(m)['blocks'] for m in models[1:]}), 1)
        for index, model in zip((5, 6, 7), models[1:]):
            blocks = model.backbone.blocks
            self.assertIsNot(blocks[index].mlp, blocks[0].mlp)
            with torch.no_grad():
                blocks[index].mlp.weight.add_(1)
            self.assertTrue(torch.equal(blocks[0].mlp.weight, teacher.blocks[5].mlp.weight))

    def test_transplant_moves_weights_without_changing_capacity_or_shared_donor(self):
        torch = cs.torch
        teacher = self.make_teacher()
        student = cs.ComponentShared(teacher, 'anchor7', anchor_source=6)
        blocks = student.backbone.blocks
        self.assertTrue(torch.equal(blocks[7].mlp.weight, teacher.blocks[6].mlp.weight))
        self.assertTrue(torch.equal(blocks[6].mlp.weight, teacher.blocks[5].mlp.weight))
        self.assertIsNot(blocks[7].mlp, teacher.blocks[6].mlp)
        self.assertEqual(cs.parameter_counts(student)['blocks'],
                         cs.parameter_counts(cs.ComponentShared(teacher, 'anchor7'))['blocks'])
        for kwargs in ({'anchor_source': 99}, {'anchor_source': -1},
                       {'anchor_source': 6, 'anchor_init': 'shared'}):
            with self.assertRaises(ValueError):
                cs.ComponentShared(teacher, 'anchor7', **kwargs)


    def test_checkpoint_replays_optimizer_and_noise(self):
        import tempfile
        from pathlib import Path
        torch = cs.torch
        teacher = self.make_teacher()
        a = cs.ComponentShared(teacher, 'all')
        opt = torch.optim.Adam([p for p in a.parameters() if p.requires_grad], lr=1e-4)
        gen = torch.Generator().manual_seed(19)
        def step(model, optimizer, generator):
            optimizer.zero_grad()
            value = sum((p * torch.randn(p.shape, generator=generator)).sum()
                        for p in model.parameters() if p.requires_grad)
            value.backward()
            optimizer.step()
        step(a, opt, gen)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'last.pt'
            cs.save_checkpoint(path, a, opt, gen, 1, [{'step': 1}], {'seed': 0})
            b = cs.ComponentShared(teacher, 'all')
            opt_b = torch.optim.Adam([p for p in b.parameters() if p.requires_grad], lr=1e-4)
            gen_b = torch.Generator()
            saved_step, curve = cs.load_checkpoint(path, b, opt_b, gen_b, {'seed': 0})
            self.assertEqual(saved_step, 1)
            self.assertEqual(curve, [{'step': 1}])
            step(a, opt, gen)
            step(b, opt_b, gen_b)
            for pa, pb in zip(a.parameters(), b.parameters()):
                self.assertTrue(torch.equal(pa, pb))


if __name__ == '__main__':
    unittest.main()
