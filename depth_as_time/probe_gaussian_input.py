"""Slurm-only numerical and distributional checks for Gaussian input elimination."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--anchor-checkpoint', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--n', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seed', type=int, default=20261119)
    p.add_argument('--nullspace-check', action='store_true')
    p.add_argument('--export-anchor', action='store_true')
    p.add_argument('--reload-artifact', type=Path)
    p.add_argument('--reload-reference', type=Path)
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('All tensor diagnostics must run in Slurm')
    if a.n < a.batch_size or a.n % a.batch_size:
        raise ValueError('Use positive full batches to retain conditioning numerics')
    if a.out.exists():
        raise FileExistsError(a.out)
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / 'depth_as_time'))
    import torch
    import transformers
    from depth_as_time import lens
    from depth_as_time.component_share import ComponentShared
    from depth_as_time.gaussian_input import (GaussianInputGenerator, gaussian_factor, storage_counts,
                                             export_generator, load_generator)
    from depth_as_time.probe_onestep import GenPPL
    torch.set_grad_enabled(False)
    # All gates and benchmark paths use the same precise FP32 matmul policy.
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.reload_artifact:
        from unittest.mock import patch
        from models.dit import DIT
        if a.reload_reference is None:
            raise ValueError('Standalone reload needs the saved test input/output hash')
        with patch.object(DIT, 'from_pretrained', side_effect=RuntimeError('Pretrained loading forbidden')), \
                patch.object(lens, 'load_backbone', side_effect=RuntimeError('Original model loading forbidden')):
            restored = load_generator(a.reload_artifact, device='cuda')
        with np.load(a.reload_reference) as data:
            noise = torch.tensor(data['noise'], device='cuda')
            expected_hash = str(data['logp_sha256'])
        actual = restored(noise)
        actual_hash = hashlib.sha256(actual.cpu().numpy().tobytes()).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError('Isolated export/reload output is not bitwise identical')
        a.out.mkdir(parents=True)
        (a.out / 'summary.json').write_text(json.dumps({
            'bitwise_output_exact': True, 'original_weight_loaders_disabled': True,
            'artifact': str(a.reload_artifact), 'serialized_bytes': a.reload_artifact.stat().st_size,
            'storage': storage_counts(restored), 'logp_sha256': actual_hash,
            'job_id': os.environ['SLURM_JOB_ID']}, indent=2))
        (a.out / 'SUCCESS').touch()
        print('Standalone reload bitwise gate passed', a.out, flush=True)
        return
    if a.anchor_checkpoint is None:
        raise ValueError('Training checkpoint is required only for initial export/diagnosis')
    teacher = lens.load_backbone('FMLM-B-LM1B', 'cuda').eval().requires_grad_(False)
    checkpoint = torch.load(a.anchor_checkpoint, map_location='cpu', weights_only=False)
    metadata = checkpoint['metadata']
    if metadata['teacher'] != 'FMLM-B-LM1B' or metadata['variant'] != 'anchor6' or checkpoint['step'] != 30000:
        raise ValueError('This diagnostic expects the declared LM1B anchor6 step30000 checkpoint')
    if metadata['fold_batch_size'] != a.batch_size:
        raise ValueError('Anchor fold and diagnostic batch sizes must agree')
    anchor = ComponentShared(teacher, 'anchor6', donor=metadata['donor'],
                             fold_batch_size=a.batch_size, anchor_init=metadata.get('anchor_init', 'own'),
                             anchor_source=metadata.get('anchor_source'))
    params = {n: q for n, q in anchor.named_parameters() if q.requires_grad}
    if set(params) != set(checkpoint['trainable']):
        raise ValueError('Anchor checkpoint architecture mismatch')
    for name, parameter in params.items():
        parameter.copy_(checkpoint['trainable'][name])
    del params, checkpoint
    factor, factor_info = gaussian_factor(teacher.vocab_embed.embedding.cpu().numpy())
    lower64 = torch.tensor(factor, device='cuda', dtype=torch.float64)
    d, vocab, length = factor.shape[0], teacher.vocab_size, teacher.config.model.length
    a.out.mkdir(parents=True)
    result = {'args': {**vars(a), 'anchor_checkpoint': str(a.anchor_checkpoint), 'out': str(a.out)},
              'job_id': os.environ['SLURM_JOB_ID'], 'torch': torch.__version__,
              'gpu': torch.cuda.get_device_name(), 'factor': factor_info,
              'anchor_metadata': metadata,
              'anchor_checkpoint_sha256': hashlib.sha256(a.anchor_checkpoint.read_bytes()).hexdigest(),
              'protocol': 'Fixed unconditional(0,1), eval mode, iid Gaussian input. Common-hidden '
                          'gate is bitwise; inverse coupling has finite-precision diagnostics. '
                          'Vocabulary-noise and hidden-noise quality samples are independently drawn, '
                          'not paired by random seed. Historical decoding/GPT2 truncation retained.',
              'models': {}}
    token_sets = {}

    def ordinary(model, z, name):
        return lens.model_logprobs(model, z, 0., 1.) if name == 'original' else model(z)

    def error_stats(ref, got):
        return {'max_abs_logp': float((ref - got).abs().max()),
                'mean_abs_logp': float((ref - got).abs().mean()),
                'argmax_agreement': float((ref.argmax(-1) == got.argmax(-1)).float().mean()),
                'mean_kl_ref_to_candidate': float((ref.exp() * (ref - got)).sum(-1).mean())}

    for name, source in [('original', teacher), ('anchor6_step30000', anchor)]:
        deployed = GaussianInputGenerator(source, factor=factor, factor_metadata=factor_info)
        backbone = source if name == 'original' else source.backbone
        g = torch.Generator(device='cuda').manual_seed(a.seed)
        z = torch.randn(a.batch_size, length, vocab, device='cuda', generator=g)
        h = backbone.vocab_embed(z)
        expected = ordinary(source, z, name)
        same_hidden = deployed.forward_hidden(h)
        if not torch.equal(expected, same_hidden):
            raise RuntimeError(f'Common-hidden downstream bitwise gate failed: {name}')
        u64 = torch.linalg.solve_triangular(lower64, h.double().reshape(-1, d).T, upper=False).T.reshape(h.shape)
        recovered = u64.float() @ deployed.factor.T
        coupled = deployed(u64.float())
        check = {'common_hidden_bitwise_exact': True,
                 'coupled_input_max_abs_error': float((recovered - h).abs().max()),
                 'coupled_input_relative_rms_error': float((recovered - h).norm() / h.norm()),
                 'coupled_output': error_stats(expected, coupled)}
        if not torch.isfinite(coupled).all():
            raise RuntimeError('Nonfinite coupled output')
        if a.nullspace_check:
            # Conditional resampling of the input nullspace preserves the
            # marginal N(0,I_V) distribution and projected hidden in exact math.
            e64 = backbone.vocab_embed.embedding.double()
            flat = z.double().reshape(-1, vocab)
            exact_h = flat @ e64
            parallel = torch.cholesky_solve(exact_h.T, lower64).T @ e64.T
            noise = torch.randn(z.shape, generator=g, device='cuda').double().reshape(-1, vocab)
            replacement = parallel + noise - torch.cholesky_solve((noise @ e64).T, lower64).T @ e64.T
            changed_z = replacement.reshape(z.shape).float()
            null_h = backbone.vocab_embed(changed_z)
            null_lp = ordinary(source, changed_z, name)
            check['nullspace'] = {
                'input_argmax_agreement': float((z.argmax(-1) == changed_z.argmax(-1)).float().mean()),
                'original_noise_argmax_matches_output': float((z.argmax(-1) == expected.argmax(-1)).float().mean()),
                'resampled_noise_argmax_matches_output': float((changed_z.argmax(-1) == expected.argmax(-1)).float().mean()),
                'hidden_relative_rms_error': float((null_h - h).norm() / h.norm()),
                'output': error_stats(expected, null_lp)}
            del e64, flat, exact_h, parallel, noise, replacement, changed_z, null_h, null_lp
        result['models'][name] = {'controls': check, 'native_storage': storage_counts(source),
                                  'gaussian_storage': storage_counts(deployed), 'generation': {}}
        del z, h, expected, same_hidden, u64, recovered, coupled
        for mode, width, offset in [('vocabulary_noise', vocab, 100), ('hidden_noise', d, 200)]:
            generator = torch.Generator(device='cuda').manual_seed(a.seed + offset)
            ids = []
            torch.cuda.synchronize()
            started = time.monotonic()
            for start in range(0, a.n, a.batch_size):
                noise = torch.randn(a.batch_size, length, width, device='cuda', generator=generator)
                lp = ordinary(source, noise, name) if mode == 'vocabulary_noise' else deployed(noise)
                ids.append(lp.argmax(-1).cpu())
                del lp, noise
            torch.cuda.synchronize()
            seconds = time.monotonic() - started
            all_ids = torch.cat(ids)
            token_sets[f'{name}/{mode}'] = all_ids
            np.savez_compressed(a.out / f'{name}_{mode}.npz', tokens=all_ids.numpy())
            result['models'][name]['generation'][mode] = {'n': a.n, 'seed': a.seed + offset,
                                                          'seconds': seconds, 'sequences_per_second': a.n / seconds}
            print(name, mode, 'seconds', seconds, flush=True)
        print(name, 'controls', json.dumps(check), flush=True)
        if a.export_anchor and name == 'anchor6_step30000':
            artifact = a.out / 'anchor6_gaussian_standalone.pt'
            stored = export_generator(deployed, artifact, provenance={
                'teacher': 'FMLM-B-LM1B', 'anchor_step': 30000,
                'anchor_checkpoint_sha256': result['anchor_checkpoint_sha256'],
                'anchor_metadata': metadata})
            generator = torch.Generator(device='cuda').manual_seed(a.seed + 300)
            test_noise = torch.randn(a.batch_size, length, d, generator=generator, device='cuda')
            test_output = deployed(test_noise)
            output_hash = hashlib.sha256(test_output.cpu().numpy().tobytes()).hexdigest()
            np.savez_compressed(a.out / 'reload_reference.npz', noise=test_noise.cpu().numpy(),
                                logp_sha256=np.asarray(output_hash))
            result['standalone_export'] = {'path': str(artifact), 'storage': stored,
                                           'serialized_bytes': artifact.stat().st_size,
                                           'sha256': hashlib.sha256(artifact.read_bytes()).hexdigest()}
            del test_noise, test_output
        del deployed
        torch.cuda.empty_cache()
    del teacher, anchor, lower64
    torch.cuda.empty_cache()
    tokenizer = transformers.AutoTokenizer.from_pretrained('google-bert/bert-base-uncased', local_files_only=True)
    scorer = GenPPL('openai-community/gpt2-large', 'cuda', batch_size=8)
    for key, ids in token_sets.items():
        name, mode = key.split('/')
        entropy = []
        for row in ids:
            _, counts = torch.unique(row, return_counts=True)
            entropy.append(float(torch.special.entr(counts.float() / counts.sum()).sum()))
        record = result['models'][name]['generation'][mode]
        record.update(gen_ppl=scorer(tokenizer.batch_decode(ids), length), entropy=float(np.mean(entropy)),
                      per_sequence_entropy=entropy)
        print(key, 'quality', record['gen_ppl'], record['entropy'], flush=True)
    (a.out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    (a.out / 'SUCCESS').touch()
    print(a.out, flush=True)


if __name__ == '__main__':
    main()
