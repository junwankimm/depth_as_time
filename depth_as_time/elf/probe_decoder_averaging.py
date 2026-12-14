"""Frozen ELF endpoint/readout decomposition with a probability-mixture reference.

Grid entropy variation, decoding a latent mean, and the latent/decoder factorial
are distinct measurements. They do not establish semantics, quality or a clock.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def accumulate_probability_mean(total, log_probs, count, exp=np.exp):
    contribution = exp(log_probs) / count
    return contribution if total is None else total + contribution


def entropy(probabilities, log=np.log):
    return -(probabilities * log(probabilities + 1e-30)).sum(axis=-1)


def probability_js(p, q, log=np.log):
    return entropy((p + q) / 2, log) - (entropy(p, log) + entropy(q, log)) / 2


def token_scores(mixture, log_probs, exp=np.exp, log=np.log):
    probabilities = exp(log_probs)
    return {'jsd': probability_js(mixture, probabilities, log),
            'kl': (mixture * (log(mixture + 1e-30) - log_probs)).sum(axis=-1),
            'agreement': 1.0 * (mixture.argmax(axis=-1) == log_probs.argmax(axis=-1)),
            'entropy': entropy(probabilities, log)}


def factorial_contrasts(cells):
    a, b, c, d = [cells[key] for key in ('mean_teacher', 'mean_student', 'student_teacher', 'student_student')]
    return {'decoder_at_mean': b-a, 'decoder_at_student': d-c,
            'latent_under_teacher': c-a, 'latent_under_student': d-b,
            'interaction': d-c-b+a}


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(20261203)
    index = rng.integers(len(values), size=(5000, len(values)))
    return {'mean': float(values.mean()), 'sequence_bootstrap_interval95': np.quantile(values[index].mean(1), [.025, .975]).tolist()}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def run(args):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('ELF GPU collection requires Slurm')
    if args.n < 2 or args.n % 2:
        raise ValueError('Use complete batches of two and at least two sequences')
    if args.out.exists():
        raise FileExistsError(args.out)
    import torch
    from depth_as_time.elf import elf_common as E
    start_time = time.monotonic()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    student, teacher = E.load_elf(E.STUDENT), E.load_elf(E.TEACHER)
    length, dim = student.cfg['max_length'], student.text_encoder_dim
    if (length, dim) != (teacher.cfg['max_length'], teacher.text_encoder_dim):
        raise ValueError('Teacher and student latent geometries differ')
    args.out.mkdir(parents=True)
    endpoints = np.lib.format.open_memmap(args.out/'teacher_endpoints.npy', mode='w+', dtype=np.float32, shape=(8, args.n, length, dim))
    answers = np.lib.format.open_memmap(args.out/'student_latents.npy', mode='w+', dtype=np.float32, shape=(args.n, length, dim))
    grid_generator = torch.Generator().manual_seed(args.seed + 100)
    grids = [E.pd_grid(teacher.cfg, 64, generator=grid_generator) for _ in range(8)]
    generator = torch.Generator(device='cuda').manual_seed(args.seed)
    cells = ('mean_teacher', 'mean_student', 'student_teacher', 'student_student')
    raw = {key: [] for key in ('grid_entropy_variation', 'mixture_entropy')}
    raw.update({f'{cell}/{metric}': [] for cell in cells for metric in ('jsd', 'kl', 'agreement', 'entropy')})
    grid_entropies, grid_agreements, mixture_tokens, grid_tokens, candidate_tokens = [], [], [], [], []
    exact = {key: 0. for key in ('student_denoise_wrapper_max_abs', 'native_pd_decode_wrapper_max_abs',
                                 'all_decoder_wrappers_max_abs', 'teacher_native_endpoint_max_abs',
                                 'same_distribution_jsd_max_abs', 'mixture_probability_sum_max_abs_error')}

    def gate(a, b, key):
        error = (a.float()-b.float()).abs().max().item()
        exact[key] = max(exact[key], error)
        if not torch.equal(a, b):
            raise RuntimeError(f'Exact native gate failed: {key} error={error}')

    def direct(model, latent, t, decode=False, previous=None):
        if previous is None:
            previous = torch.zeros_like(latent)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            return model(torch.cat([latent, previous], -1),
                         torch.full((len(latent),), float(t), device='cuda'),
                         self_cond_cfg_scale=torch.full((len(latent),), 2.5, device='cuda'),
                         decoder_step_active=decode)

    collection_start = time.monotonic()
    with torch.no_grad():
        for start in range(0, args.n, 2):
            z0 = E.noise(student, 2, generator)
            answer, _ = E.one_step(student, z0, 2.5)
            direct_answer, _ = direct(student, z0, 0.)
            gate(answer, direct_answer, 'student_denoise_wrapper_max_abs')
            answers[start:start+2] = answer.cpu().numpy()
            mixture = mean_latent = mean_grid_entropy = None
            batch_grid_tokens, batch_grid_entropy = [], []
            for r, grid in enumerate(grids):
                endpoint, _ = E.pd_ruler(teacher, z0, grid, 2.5, record=False)
                if start == 0 and r == 0:
                    native_z, previous = z0, torch.zeros_like(z0)
                    for k in range(64):
                        xhat, _ = direct(teacher, native_z, grid[k], previous=previous)
                        native_z = native_z + (grid[k+1]-grid[k]) * (xhat-native_z) / max(1.-grid[k], teacher.cfg['t_eps'])
                        previous = xhat
                    gate(endpoint, native_z, 'teacher_native_endpoint_max_abs')
                endpoints[r, start:start+2] = endpoint.cpu().numpy()
                mean_latent = endpoint / 8 if mean_latent is None else mean_latent + endpoint / 8
                logits = E.decode_latent(teacher, endpoint, 2.5)
                log_probs = logits.float().log_softmax(-1)
                mixture = accumulate_probability_mean(mixture, log_probs, 8, exp=torch.exp)
                grid_entropy = entropy(log_probs.exp(), log=torch.log)
                mean_grid_entropy = grid_entropy / 8 if mean_grid_entropy is None else mean_grid_entropy + grid_entropy / 8
                batch_grid_entropy.append(grid_entropy.mean(-1).cpu().numpy())
                batch_grid_tokens.append(log_probs.argmax(-1).cpu().numpy())
                del logits, log_probs, endpoint
            exact['mixture_probability_sum_max_abs_error'] = max(exact['mixture_probability_sum_max_abs_error'], (mixture.sum(-1)-1).abs().max().item())
            if exact['mixture_probability_sum_max_abs_error'] > 2e-6:
                raise RuntimeError('Probability mixture is not normalized')
            same_js = probability_js(mixture, mixture, log=torch.log)
            exact['same_distribution_jsd_max_abs'] = max(exact['same_distribution_jsd_max_abs'], same_js.abs().max().item())
            if exact['same_distribution_jsd_max_abs'] != 0:
                raise RuntimeError('Same-distribution JSD control failed')
            mixture_entropy = entropy(mixture, log=torch.log)
            variation = mixture_entropy - mean_grid_entropy
            if variation.min().item() < -1e-5 or variation.max().item() > np.log(8)+1e-5:
                raise RuntimeError('Grid entropy variation outside theoretical bounds')
            raw['grid_entropy_variation'].extend(variation.mean(-1).cpu().tolist())
            raw['mixture_entropy'].extend(mixture_entropy.mean(-1).cpu().tolist())
            ybar = mixture.argmax(-1).cpu().numpy()
            mixture_tokens.append(ybar)
            gt = np.stack(batch_grid_tokens)
            grid_tokens.append(gt)
            grid_entropies.append(np.stack(batch_grid_entropy))
            grid_agreements.append((gt == ybar[None]).mean(-1))
            batch_candidate_tokens = []
            for cell in cells:
                latent = mean_latent if cell.startswith('mean') else answer
                decoder = teacher if cell.endswith('teacher') else student
                logits = E.decode_latent(decoder, latent, 2.5)
                _, native_logits = direct(decoder, latent, 1., decode=True)
                gate(logits, native_logits, 'all_decoder_wrappers_max_abs')
                if cell == 'student_student':
                    _, full_native = direct(student, direct_answer, 1., decode=True)
                    gate(logits, full_native, 'native_pd_decode_wrapper_max_abs')
                log_probs = logits.float().log_softmax(-1)
                scores = token_scores(mixture, log_probs, exp=torch.exp, log=torch.log)
                if scores['jsd'].min().item() < -1e-5 or scores['jsd'].max().item() > np.log(2)+1e-5:
                    raise RuntimeError('JSD outside theoretical bounds')
                for metric, values in scores.items():
                    if not torch.isfinite(values).all():
                        raise RuntimeError(f'Nonfinite metric: {cell}/{metric}')
                    raw[f'{cell}/{metric}'].extend(values.mean(-1).cpu().tolist())
                batch_candidate_tokens.append(log_probs.argmax(-1).cpu().numpy())
                del logits, native_logits, log_probs, scores
            candidate_tokens.append(np.stack(batch_candidate_tokens))
            print(f'ELF decoder averaging: {start+2}/{args.n}, exact native gates passed', flush=True)
    collection_seconds = time.monotonic()-collection_start
    endpoints.flush(); answers.flush()
    del endpoints, answers
    arrays = {key: np.asarray(value) for key, value in raw.items()}
    contrasts = {}
    for metric in ('jsd', 'kl', 'agreement', 'entropy'):
        contrast = factorial_contrasts({cell: arrays[f'{cell}/{metric}'] for cell in cells})
        contrasts[metric] = {name: summarize(value) for name, value in contrast.items()}
        arrays.update({f'contrast/{metric}/{name}': value for name, value in contrast.items()})
    np.savez_compressed(args.out/'per_sequence.npz', **arrays,
        teacher_grid_entropy=np.concatenate(grid_entropies, axis=1),
        teacher_grid_agreement_to_mixture=np.concatenate(grid_agreements, axis=1),
        teacher_grid_tokens=np.concatenate(grid_tokens, axis=1),
        mixture_tokens=np.concatenate(mixture_tokens), candidate_tokens=np.concatenate(candidate_tokens, axis=1))
    sources = [Path(__file__), Path(E.__file__), Path(E.__file__).parent/'elf_src/modules/model.py',
               Path(E.__file__).parent/'elf_src/modules/layers.py']
    checkpoints = {}
    for label, path in [('teacher', Path(E.TEACHER)), ('student', Path(E.STUDENT))]:
        config = path/'config.yml'
        weights = sorted(path.glob('checkpoint_*'))[-1]
        checkpoints[label] = {'path': str(path), 'config_sha256': digest(config),
                              'weight_file': weights.name, 'weight_bytes': weights.stat().st_size,
                              'weight_mtime_ns': weights.stat().st_mtime_ns}
    result = {'protocol': __doc__, 'n': args.n, 'seed': args.seed, 'batch_size': 2, 'R': 8,
              'teacher_steps': 64, 'w': 2.5, 'length': length, 'dimensions': dim, 'grids': grids,
              'grid_sampling': 'Eight independent random PD grids shared across sequences, matching prior ensemble probe; '
                               'sequence uncertainty conditions on this finite grid set. Training draws grids per example.',
              'reference': 'Pbar = mean_r softmax(teacher_decoder(actual Euler endpoint_r)); probabilities, not logits',
              'endpoint': 'Actual integrated z1 (not last xhat); real-arithmetic 0-to-1 MSE target; no amplitude rescaling',
              'decoder_definition': 'entire frozen decode-mode model at t1, zero self-conditioning, w2.5',
              'units': 'JSD in nats bounded by log(2); grid entropy variation in nats bounded by log(8)',
              'uncertainty': '5000 paired whole-sequence bootstrap resamples conditional on eight sampled shared grids and checkpoints; no semantic/quality/clock claim',
              'exact_controls': exact, 'checkpoints': checkpoints,
              'summaries': {key: summarize(value) for key, value in raw.items()},
              'factorial_contrasts': contrasts,
              'source_sha256': {str(p): digest(p) for p in sources},
              'artifact_sha256': {name: digest(args.out/name) for name in ('teacher_endpoints.npy', 'student_latents.npy', 'per_sequence.npz')},
              'runtime': {'seconds': time.monotonic()-start_time, 'collection_seconds': collection_seconds,
                          'slurm_job_id': os.environ['SLURM_JOB_ID'], 'torch': str(torch.__version__), 'device': torch.cuda.get_device_name()}}
    (args.out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'summary': result['summaries'], 'contrasts': contrasts, 'exact': exact, 'runtime': result['runtime']}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, default=64)
    p.add_argument('--seed', type=int, default=20261203)
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())


if __name__ == '__main__':
    main()
