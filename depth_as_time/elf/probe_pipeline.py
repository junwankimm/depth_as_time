"""Audit ELF's two passes and the state needed to restart its teacher.

The denoise lens applies final_layer(h_i) followed by an ENTIRE decoder.
The decoder lens applies only the native unembedding to decoder h_i. These
are deliberately reported separately: neither is a calibrated semantic clock.

Context interventions prevent NEW token-to-token communication after a chosen
decoder depth. Prefix queries cannot read token keys, closing the indirect
token -> prefix -> token route. Previously accumulated context is preserved.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np


def restart_pair(trajectory, index, initial_self_condition):
    """Return the actual inputs (z_k, xhat_{k-1}), including the k=0 boundary."""
    if not 0 <= index < len(trajectory):
        raise ValueError('restart index must refer to a pre-step trajectory state')
    return trajectory[index][1], (initial_self_condition if index == 0
                                  else trajectory[index - 1][2])


def commit_depth(tokens):
    """tokens: (depth including input, sequence, position); output: (N,L)."""
    tokens = np.asarray(tokens)
    if tokens.ndim != 3 or tokens.shape[0] == 0:
        raise ValueError('tokens must have nonempty depth,sequence,position axes')
    bad = tokens != tokens[-1:]
    depths = np.arange(tokens.shape[0])[:, None, None]
    return np.where(bad, depths + 1, 0).max(axis=0)


def no_new_context_mask(prefix_length, sequence_length):
    if prefix_length < 0 or sequence_length < 1:
        raise ValueError('invalid prefix or sequence length')
    n = prefix_length + sequence_length
    mask = np.eye(n, dtype=bool)
    mask[:, :prefix_length] = True
    return mask


def sequence_summary(values, seed=0, n_boot=500):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim < 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError('summary requires nonempty finite per-sequence values')
    result = {'n_sequences': len(values), 'mean': values.mean(axis=0).tolist(),
              'per_sequence': values.tolist(), 'ci95_low': None, 'ci95_high': None}
    if len(values) > 1:
        rng = np.random.default_rng(seed)
        means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)
        result['ci95_low'], result['ci95_high'] = np.quantile(means, [.025, .975], axis=0).tolist()
    return result


def checkpoint_metadata(path):
    folder = Path(path)
    ckpt = sorted(folder.glob('checkpoint_*'))[-1]
    return {'path': str(ckpt), 'size_bytes': ckpt.stat().st_size,
            'mtime_ns': ckpt.stat().st_mtime_ns, 'weights': 'ema_params1 if present, else params'}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, default=32)
    p.add_argument('--bs', type=int, default=2)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--w', type=float, default=2.5)
    p.add_argument('--restarts', default='0,4,8,16,24,32,48')
    p.add_argument('--context-cuts', default='0,4,8,12',
                   help='number of decoder blocks completed before removing NEW cross-token communication')
    p.add_argument('--skip-denoise-lens', action='store_true')
    p.add_argument('--compare-denoise-context', action='store_true',
                   help='Apply identical context cuts in the denoiser, followed by the full decoder')
    p.add_argument('--out', default='results/mechanism_audit/elf_pipeline.json')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args(argv)
    if min(a.n, a.bs, a.steps) < 1 or a.steps < 2:
        p.error('n, bs must be positive; steps must be at least 2')
    if not np.isfinite(a.w):
        p.error('w must be finite')
    if Path(a.out).exists() and not a.overwrite:
        p.error(f'output exists: {a.out}; choose a new path or --overwrite')
    try:
        a.restart_indices = [int(s) for s in a.restarts.split(',') if s]
        a.cut_indices = [int(s) for s in a.context_cuts.split(',') if s]
    except ValueError:
        p.error('restarts and context-cuts must be comma-separated integers')
    if not a.restart_indices:
        p.error('at least one restart is required to validate the exact-pair control')
    if any(k < 0 or k >= a.steps for k in a.restart_indices):
        p.error('restart indices must be in [0,steps)')
    return a


def main():
    a = parse_args()
    # Heavy dependencies stay below CLI validation; CUDA work runs only in Slurm.
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU probes must run inside Slurm (SLURM_JOB_ID missing)')
    import torch
    import elf_common as E

    started = time.time()
    torch.set_grad_enabled(False)
    torch.manual_seed(a.seed)
    stu, tea = E.load_elf(E.STUDENT), E.load_elf(E.TEACHER)
    depth = len(stu.blocks)
    if any(k < 0 or k > depth for k in a.cut_indices):
        raise ValueError(f'context cuts must be in [0,{depth}]')
    grid = E.pd_grid(tea.cfg, a.steps, quantile=True)
    generator = torch.Generator(device='cuda').manual_seed(a.seed)
    records = {}
    gates = {'decoder_wrapper_max_abs_diff': 0., 'denoise_endpoint_max_abs_diff': 0.,
             'exact_restart_max_abs_diff': 0.}
    commit_rows = {'decoder': [], 'denoise_full_decoder_view': []}
    commit_hists = {k: [] for k in commit_rows}

    def save(key, values):
        records.setdefault(key, []).extend(values.detach().float().cpu().tolist())

    def score(logits, final_lp):
        lp = logits.float().log_softmax(-1)
        y = lp.argmax(-1)
        result = {'agreement': (y == final_lp.argmax(-1)).float().mean(-1),
                  'entropy': -(lp.exp() * lp).sum(-1).mean(-1),
                  'kl_final_to_readout': (final_lp.exp() * (final_lp - lp)).sum(-1).mean(-1)}
        return result, y.cpu().numpy()

    def run_pass(x, cut=None, keep_hidden=False, decode=True):
        b = len(x)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            h, off = E._prefix(stu, torch.cat([x, torch.zeros_like(x)], -1),
                               torch.full((b,), float(decode), device=x.device),
                               torch.full((b,), a.w, device=x.device), decode)
            hs = [h[:, off:].float()] if keep_hidden else None
            mask = None
            if cut is not None and cut < depth:
                mask = torch.as_tensor(no_new_context_mask(off, x.shape[1]),
                                       device=x.device)[None]
            for i, block in enumerate(stu.blocks):
                h = block(h, rope_fn=stu.feat_rope,
                          attention_mask=mask if cut is not None and i >= cut else None,
                          deterministic=True)
                if keep_hidden:
                    hs.append(h[:, off:].float())
            with torch.amp.autocast('cuda', enabled=False):
                logits = E.decode_head(stu, h[:, off:]) if decode else E.readout_x(stu, h[:, off:])
        return logits, hs

    for start in range(0, a.n, a.bs):
        b = min(a.bs, a.n - start)
        z = E.noise(stu, b, generator)
        xs, denoise_hs = E.one_step(stu, z, a.w, return_hidden=True)
        final_logits = E.decode_latent(stu, xs, a.w)
        final_lp = final_logits.float().log_softmax(-1)
        got_logits, decode_hs = run_pass(xs, keep_hidden=True)
        gates['decoder_wrapper_max_abs_diff'] = max(gates['decoder_wrapper_max_abs_diff'],
                                                    (got_logits - final_logits).abs().max().item())
        gates['denoise_endpoint_max_abs_diff'] = max(gates['denoise_endpoint_max_abs_diff'],
            (E.readout_x(stu, denoise_hs[-1]) - xs).abs().max().item())
        if a.compare_denoise_context:
            denoise_check, _ = run_pass(z, cut=depth, decode=False)
            gates['denoise_wrapper_max_abs_diff'] = max(gates.get('denoise_wrapper_max_abs_diff', 0.),
                                                        (denoise_check - xs).abs().max().item())
            del denoise_check
        del got_logits, final_logits
        for label, hs in [('decoder', decode_hs), ('denoise_full_decoder_view', denoise_hs)]:
            if label.startswith('denoise') and a.skip_denoise_lens:
                continue
            tokens, rows = [], {}
            for h in hs:
                logits = (E.decode_head(stu, h) if label == 'decoder'
                          else E.decode_latent(stu, E.readout_x(stu, h), a.w))
                metrics, ids = score(logits, final_lp)
                tokens.append(ids)
                for metric, val in metrics.items():
                    rows.setdefault(metric, []).append(val)
                del logits
            for metric, vals in rows.items():
                save(f'{label}/{metric}', torch.stack(vals, dim=1))
            cd = commit_depth(np.stack(tokens))
            commit_rows[label].extend(cd.mean(-1).tolist())
            commit_hists[label].extend([(np.bincount(row, minlength=depth + 1) / row.size).tolist()
                                       for row in cd])
        del decode_hs, denoise_hs
        for cut in a.cut_indices:
            logits, _ = run_pass(xs, cut=cut)
            metrics, _ = score(logits, final_lp)
            for metric, val in metrics.items():
                save(f'decoder_no_new_context_after_{cut}/{metric}', val)
            del logits
            if a.compare_denoise_context:
                masked_x, _ = run_pass(z, cut=cut, decode=False)
                logits = E.decode_latent(stu, masked_x, a.w)
                metrics, _ = score(logits, final_lp)
                for metric, val in metrics.items():
                    save(f'denoiser_no_new_context_after_{cut}/{metric}', val)
                relative_mse = ((masked_x.float() - xs.float()).square().sum((1, 2)) /
                                xs.float().square().sum((1, 2)).clamp_min(1e-12))
                save(f'denoiser_no_new_context_after_{cut}/relative_latent_mse', relative_mse)
                del masked_x, logits

        endpoint, traj = E.pd_ruler(tea, z, grid, a.w)
        teacher_tokens = E.decode_latent(tea, endpoint, a.w).argmax(-1)
        for k in a.restart_indices:
            state, previous = restart_pair(traj, k, torch.zeros_like(z))
            variants = {'exact_pair': (state, previous), 'zero_sc': (state, torch.zeros_like(z)),
                        'answer_with_exact_sc': ((1 - grid[k]) * z + grid[k] * xs.float(), previous),
                        'answer_with_zero_sc': ((1 - grid[k]) * z + grid[k] * xs.float(), torch.zeros_like(z))}
            # Exact SC in the answer control is an oracle teacher input, explicitly named.
            for name, (state_in, prev_in) in variants.items():
                finished, _ = E.pd_ruler(tea, state_in, grid[k:], a.w,
                                         x_prev0=prev_in, record=False)
                error = (finished - endpoint).float()
                if name == 'exact_pair':
                    gates['exact_restart_max_abs_diff'] = max(gates['exact_restart_max_abs_diff'],
                                                              error.abs().max().item())
                ids = E.decode_latent(tea, finished, a.w).argmax(-1)
                save(f'restart/k{k}/{name}/mse_teacher_endpoint', error.square().mean((1, 2)))
                save(f'restart/k{k}/{name}/agreement_teacher', (ids == teacher_tokens).float().mean(-1))
                save(f'restart/k{k}/{name}/agreement_student',
                     (ids == final_lp.argmax(-1)).float().mean(-1))
        del traj, endpoint, final_lp
        print(f'pipeline sequences {start + b}/{a.n}', flush=True)

    tolerance = 1e-5
    result = {'schema_version': 1, 'args': vars(a), 'grid': grid,
              'runtime': {'seconds': time.time() - started, 'torch': torch.__version__,
                          'numpy': np.__version__, 'cuda': torch.version.cuda,
                          'device': torch.cuda.get_device_name(),
                          'slurm_job_id': os.environ['SLURM_JOB_ID']},
              'checkpoints': {'student': checkpoint_metadata(E.STUDENT), 'teacher': checkpoint_metadata(E.TEACHER)},
              'controls': {'max_abs_errors': gates, 'tolerance': tolerance,
                           'passed': all(v <= tolerance for v in gates.values())},
              'metrics': {k: sequence_summary(v, a.seed) for k, v in records.items()},
              'commit': {k: {'mean_depth': sequence_summary(v, a.seed),
                             'histogram': sequence_summary(commit_hists[k], a.seed)}
                         for k, v in commit_rows.items() if v},
              'interpretation_limits': [
                  'All token metrics include all 1024 positions; no EOS masking.',
                  'Denoise views run a full decoder after each latent readout; decoder views use only unembedding.',
                  'Native intermediate readouts are not calibrated and commit is a diagnostic, not true semantic certainty.',
                  'Context masking stops new communication only; earlier context remains in residuals and prefix.',
                  'Denoiser cuts are followed by the unmodified full decoder; decoder cuts receive the unmodified denoiser output.',
                  'Comparing disruption across passes does not allocate a fraction of semantic computation or calibrate a time axis.',
                  'Answer-state plus exact SC is an oracle baseline.',
                  'This validates paired restart, not a learned hidden-to-pair handoff.']}
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w' if a.overwrite else 'x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result['controls']), flush=True)
    if not result['controls']['passed']:
        raise RuntimeError('Exact controls failed; saved diagnostic output must not be interpreted as a successful audit.')


if __name__ == '__main__':
    main()
