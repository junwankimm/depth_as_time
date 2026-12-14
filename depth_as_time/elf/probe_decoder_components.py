"""Frozen ELF decoder component compatibility, using fixed native clean latents.

Recipients 5/6/7 surround the largest NONFINAL native-decoder agreement jump in
the existing discovery pilot. Attention = norm1 + entire attn module; MLP = norm2
+ entire mlp module. Oracle matching rescales the TOTAL block residual at every
token, including prefix tokens, exactly as the FMLM transition instrument.
This is a decoder-fidelity intervention, not a teacher-time or semantic clock.
"""
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_transition as T
import probe_pipeline as P

RECIPIENTS = (5, 6, 7)
COMMON_DONORS = (0, 1, 2, 3, 4, 8, 9, 10, 11)
COMPONENTS = {'attention': ('norm1', 'attn'), 'mlp': ('norm2', 'mlp')}


@contextmanager
def substitute_decoder_component(model, recipient, donor, component):
    if component not in COMPONENTS or not (0 <= recipient < len(model.blocks) and 0 <= donor < len(model.blocks)):
        raise ValueError('invalid ELF component or block index')
    original, source = model.blocks[recipient], model.blocks[donor]
    for attr in ['hidden_size', 'num_heads', 'mlp_ratio', 'attn_drop', 'proj_drop']:
        if getattr(original, attr) != getattr(source, attr):
            raise ValueError(f'incompatible donor configuration: {attr}')
    replacement = T._independent_module_shell(original)
    for name in COMPONENTS[component]:
        setattr(replacement, name, getattr(source, name))
    try:
        model.blocks[recipient] = replacement
        yield replacement
    finally:
        model.blocks[recipient] = original


def intervention_rows(depth):
    if depth != 12:
        raise ValueError('this preregistered 5/6/7 and common-nine-donor design requires 12 blocks')
    return [{'recipient': recipient, 'donor': donor, 'component': component,
             'oracle_norm_matching': matched, 'identity_control': donor == recipient,
             'sequence_ids': [], 'token_agreement': [], 'kl_reference_to_intervention': [],
             'residual': {}, 'identity_max_abs_logprob_error': []}
            for recipient in RECIPIENTS for donor in (*COMMON_DONORS, recipient)
            for component in COMPONENTS for matched in [False, True]]


def paired_contrasts(rows, seed):
    result = {}
    for matched in [False, True]:
        component_means = {}
        for recipient in RECIPIENTS:
            component_means[recipient] = {}
            for component in COMPONENTS:
                selected = [r for r in rows if r['recipient'] == recipient and r['component'] == component
                            and r['oracle_norm_matching'] == matched and not r['identity_control']]
                if {r['donor'] for r in selected} != set(COMMON_DONORS):
                    raise RuntimeError('common donor set changed')
                component_means[recipient][component] = np.array([r['token_agreement'] for r in selected]).mean(0)
        gap = {r: component_means[r]['attention'] - component_means[r]['mlp'] for r in RECIPIENTS}
        contrast = gap[6] - (gap[5] + gap[7]) / 2
        result['norm_matched' if matched else 'raw'] = {
            'per_recipient': {str(r): {c: P.sequence_summary(v, seed, 5000) for c, v in m.items()}
                              for r, m in component_means.items()},
            'attention_minus_mlp_neighbor_contrast': P.sequence_summary(contrast, seed, 5000),
            'positive_means': 'MLP substitution damages fidelity more than attention specifically at recipient6',
            'uncertainty': 'paired sequence bootstrap after averaging the fixed common nine donors; descriptive'}
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, default=16)
    p.add_argument('--bs', type=int, default=2)
    p.add_argument('--seed', type=int, default=73)
    p.add_argument('--w', type=float, default=2.5)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if min(a.n, a.bs) < 1 or not np.isfinite(a.w):
        p.error('n and bs must be positive; w must be finite')
    return a


def run(a, torch):
    import elf_common as E
    torch.manual_seed(a.seed)
    model = E.load_elf(E.STUDENT)
    original_blocks = tuple(model.blocks)
    rows = intervention_rows(len(model.blocks))
    generator = torch.Generator(device='cuda').manual_seed(a.seed)
    gates = {'native_decoder_wrapper_max_abs_logit_error': 0., 'self_swap_max_abs_logprob_error': 0.,
             'fixed_clean_latent_max_abs_change': 0., 'recipient_input_max_abs_difference': 0.}
    prefix_length = None
    for start in range(0, a.n, a.bs):
        count = min(a.bs, a.n - start)
        # Pad every final batch to the same inference shape; trim only at storage.
        noise = E.noise(model, a.bs, generator)
        clean, _ = E.one_step(model, noise, a.w)
        frozen_clean = clean.clone()
        with ExitStack() as stack:
            captures = {r: stack.enter_context(T.capture_block(model.blocks[r])) for r in RECIPIENTS}
            logits = E.decode_latent(model, clean, a.w)
        reference_io = {r: T._one_capture(c) for r, c in captures.items()}
        prefix_length = reference_io[RECIPIENTS[0]]['input'].shape[1] - clean.shape[1]
        if start == 0:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                _, native = model(torch.cat([clean, torch.zeros_like(clean)], -1),
                                  torch.ones(a.bs, device='cuda'),
                                  self_cond_cfg_scale=torch.full((a.bs,), a.w, device='cuda'),
                                  decoder_step_active=True)
            gates['native_decoder_wrapper_max_abs_logit_error'] = float((native - logits).abs().max())
            if gates['native_decoder_wrapper_max_abs_logit_error'] != 0.:
                raise RuntimeError(f'native decoder control failed: {gates}')
            del native
        reference = logits.float().log_softmax(-1)
        del logits
        T._finite_tensor(reference, 'reference decoder log probabilities')
        for row in rows:
            recipient, donor = row['recipient'], row['donor']
            baseline = reference_io[recipient]
            target_norm = (baseline['output'].float() - baseline['input'].float()).norm(dim=-1, keepdim=True)
            with substitute_decoder_component(model, recipient, donor, row['component']) as replacement:
                with ExitStack() as stack:
                    observed = None
                    if row['oracle_norm_matching']:
                        observed = stack.enter_context(T.oracle_norm_hook(replacement, target_norm, identity=row['identity_control']))
                    captured = stack.enter_context(T.capture_block(replacement))
                    candidate = E.decode_latent(model, clean, a.w).float().log_softmax(-1)
            actual = T._one_capture(captured)
            raw = observed['raw_output'] if observed is not None else actual['output']
            # Reuses the FMLM same-input check and total-residual diagnostics.
            diagnostics = T._residual_statistics(baseline, actual, raw)
            effective_norm = (actual['output'].float() - actual['input'].float()).norm(dim=-1)
            desired_norm = target_norm.squeeze(-1)
            error = (effective_norm - desired_norm).abs()
            relative = torch.where(desired_norm > 0, error / desired_norm.clamp_min(1e-12), torch.zeros_like(error))
            diagnostics['max_relative_update_norm_error_nonzero_target'] = relative.amax(-1).cpu().tolist()
            diagnostics['max_absolute_update_norm_error'] = error.amax(-1).cpu().tolist()
            diagnostics['nonzero_effective_with_zero_target_tokens'] = ((desired_norm == 0) & (effective_norm > 0)).sum(-1).cpu().tolist()
            T._finite_tensor(candidate, 'candidate decoder log probabilities')
            kl, agreement = T.sequence_metrics(reference, candidate, exp=torch.exp)
            row['sequence_ids'].extend(range(start, start + count))
            row['token_agreement'].extend(agreement[:count].cpu().tolist())
            row['kl_reference_to_intervention'].extend(kl[:count].cpu().tolist())
            for name, values in diagnostics.items():
                row['residual'].setdefault(name, []).extend(values[:count])
            gates['recipient_input_max_abs_difference'] = max(gates['recipient_input_max_abs_difference'],
                                                               max(diagnostics['max_abs_recipient_input_difference']))
            if row['identity_control']:
                error = (reference - candidate).abs().flatten(1).amax(-1)
                row['identity_max_abs_logprob_error'].extend(error[:count].cpu().tolist())
                gates['self_swap_max_abs_logprob_error'] = max(gates['self_swap_max_abs_logprob_error'], float(error.max()))
                if not torch.equal(reference, candidate):
                    raise RuntimeError(f'nonexact self swap at {recipient}/{row["component"]}')
            del candidate, captured, actual, raw, observed
        gates['fixed_clean_latent_max_abs_change'] = max(gates['fixed_clean_latent_max_abs_change'],
                                                        float((clean - frozen_clean).abs().max()))
        if not torch.equal(clean, frozen_clean) or tuple(model.blocks) != original_blocks:
            raise RuntimeError('fixed clean latent or original blocks changed')
        print(f'completed {start + count}/{a.n} sequences; all120 interventions', flush=True)
    return {'schema_version': 1, 'args': vars(a), 'checkpoint': P.checkpoint_metadata(E.STUDENT),
            'controls': gates, 'prefix_tokens': prefix_length, 'rows': rows,
            'paired_contrasts': paired_contrasts(rows, a.seed),
            'protocol': {'phase': 'decoder only; native student clean latent computed once per batch and held fixed',
                         'component_mapping': COMPONENTS, 'recipients': RECIPIENTS, 'common_donors': COMMON_DONORS,
                         'discovery': 'prior pilot222249 largest NONFINAL native-decoder gain at zero-based block6; final block identity excluded',
                         'normalization': 'oracle per-token TOTAL block residual norm, including prefix; identical shared oracle_norm_hook to FMLM',
                         'zero_updates': 'left zero, unmatchable nonzero target counts recorded, as in FMLM',
                         'same_input': 'exact equality checked for every decoder token including prefix',
                         'batch_shape': 'pad to fixed bs, trim storage only', 'tokens': 'all positions, no EOS masking',
                         'limits': 'fixed-checkpoint decoder fidelity and donor compatibility, not semantic specialization or teacher-time replay'},
            'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                              [Path(__file__), Path(E.__file__), Path(T.__file__), Path(P.__file__)]}}


def main(argv=None):
    a = parse_args(argv)
    if Path(a.out).exists():
        raise FileExistsError(a.out)
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU computation requires SLURM_JOB_ID')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_float32_matmul_precision('highest')
    started = time.time()
    with torch.inference_mode():
        result = run(a, torch)
    result['runtime'] = {'seconds': time.time() - started, 'job_id': os.environ['SLURM_JOB_ID'],
                         'torch': torch.__version__, 'device': torch.cuda.get_device_name(),
                         'float32_matmul_precision': torch.get_float32_matmul_precision()}
    T.write_result(a.out, result)
    print(f'wrote {a.out}', flush=True)


if __name__ == '__main__':
    main()
