"""Original 6k FLM + 10k exact-PSD recipe on exactly matched token marginals.

Only joint versus independent mode indices differ. Both branches begin with
identical random FLM tensors and random streams. Prior-specific pretraining
legitimately changes the FMLM warmstarts; both use the original conversion rule.
The finite-support sampling helper is temporarily adapted to a prior.sample
interface; optimization and PSD equations execute unchanged from toy.py.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


@contextmanager
def sampling_adapter(module):
    original = module.sample_x1
    module.sample_x1 = lambda prior, batch_size: prior.sample(batch_size)
    try:
        yield
    finally:
        module.sample_x1 = original


def tensor_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def record_initializations(module, records):
    original = module.EMA
    def record(model, decay):
        records.append({'sha256': tensor_hash(model), 'parameter_count': sum(p.numel() for p in model.parameters())})
        return original(model, decay)
    module.EMA = record
    try:
        yield
    finally:
        module.EMA = original


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--data-seed', type=int, default=0)
    p.add_argument('--n-blocks', dest='n_blocks', type=int, default=8)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--flm-steps', dest='flm_steps', type=int, default=6000)
    p.add_argument('--fmlm-steps', dest='fmlm_steps', type=int, default=10000)
    p.add_argument('--batch-size', dest='batch_size', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--ema', type=float, default=.999)
    p.add_argument('--ode-steps', dest='ode_steps', type=int, default=200)
    p.add_argument('--n-probe', dest='n_probe', type=int, default=512)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', action='store_true', help='Verify completed cells; restart interrupted cells from their seeds')
    return p.parse_args()


def main():
    args = parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Matched toy training requires Slurm')
    if min(args.flm_steps, args.fmlm_steps, args.batch_size, args.n_probe) <= 0:
        raise ValueError('Steps and sample counts must be positive')
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent)]
    import torch
    import toy
    import toy_sweep
    from matched_prior import MatchedCategoricalPrior
    import probe_transition
    from experiment_resume import initialize_run, prepare_cell, complete_cell, load_completed_cell, write_final_summary
    if not torch.cuda.is_available():
        raise RuntimeError('Matched toy training requires CUDA')
    args.length = 8
    sources = [Path(__file__), here / 'matched_prior.py', here / 'toy.py', here / 'toy_sweep.py',
               here / 'experiment_resume.py', here.parent / 'lens.py', here.parent.parent / 'models/dit.py',
               here.parent.parent / 'utils.py']
    source_hashes = {str(source): hashlib.sha256(source.read_bytes()).hexdigest() for source in sources}
    codebook = toy_sweep.make_sequences(8, 16, 8, 4, args.data_seed)
    json_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'resume'}
    fresh = initialize_run(args.out, {'args': json_args, 'codebook': codebook, 'source_sha256': source_hashes}, args.resume)
    if fresh:
        archive = args.out / 'sources'
        archive.mkdir()
        for source in sources:
            (archive / source.name).write_bytes(source.read_bytes())
    priors = {c: MatchedCategoricalPrior(codebook, 16, c) for c in ('joint', 'product')}
    np.testing.assert_array_equal(priors['joint'].marginals(), priors['product'].marginals())
    lut = toy.GPUTimeLUT(16, 'cuda')
    summary = {'job_id': os.environ['SLURM_JOB_ID'], 'args': json_args,
               'torch_version': str(torch.__version__), 'device': torch.cuda.get_device_name(),
               'source_sha256': source_hashes, 'codebook': codebook,
               'marginals_exactly_equal': True, 'branches': {},
               'initialization_rule': 'Identical random FLM initialization; identical original FLM-to-FMLM '
                                      'conversion rule after prior-specific warmup; FMLM tensors may differ',
               'random_stream_rule': 'Identical seeded streams for each training stage; prior samplers draw '
                                     'the same-size M-index tensor, differing only in use of its columns'}
    started = time.monotonic()
    for coupling in ('joint', 'product'):
        tag = f'matched_{coupling}_s{args.seed}'
        cached = load_completed_cell(args.out, tag)
        if cached is not None:
            summary['branches'][coupling] = cached
            print(f'{tag}: verified completed cell, skipping training', flush=True)
            continue
        partial_artifacts = prepare_cell(args.out, tag)
        prior_np = priors[coupling]
        prior = prior_np.torch('cuda')
        sanity_x = np.random.default_rng(109).normal(size=(16, 8, 16))
        sanity_t = np.linspace(0, 1, 16)
        actual = prior.denoiser(torch.tensor(sanity_x, device='cuda'), torch.tensor(sanity_t, device='cuda'))
        np.testing.assert_allclose(actual.cpu().numpy(), prior_np.denoiser(sanity_x, sanity_t), atol=1e-7)
        initializations = []
        with sampling_adapter(toy), record_initializations(toy, initializations):
            torch.manual_seed(args.seed)
            tick = time.monotonic()
            flm = toy.train_flm(args, prior, lut, 16)
            torch.cuda.synchronize()
            flm_seconds = time.monotonic() - tick
            torch.save(flm.state_dict(), args.out / (tag + '_flm.pt'))
            # Same initial conversion RNG and PSD training streams for both priors.
            torch.manual_seed(args.seed + 20000)
            tick = time.monotonic()
            fmlm = toy.train_fmlm(args, prior, lut, 16, flm, teacher='exact')
            torch.cuda.synchronize()
            fmlm_seconds = time.monotonic() - tick
        if len(initializations) != 2:
            raise RuntimeError('Expected one initial state per training stage')
        torch.save(fmlm.state_dict(), args.out / (tag + '_fmlm.pt'))
        torch.manual_seed(args.seed + 100000)
        with torch.no_grad():
            z = torch.randn(args.n_probe, 8, 16, device='cuda')
            t_grid = lut.tau_to_t(torch.linspace(0, 1, args.ode_steps + 1, device='cuda'))
            # Exact posterior, numerically integrated flow: identical integrator to existing toys.
            xs, _ = toy.Exact.flow(prior, z, t_grid)
            reference = xs[-1].argmax(-1)
            probabilities = toy.layer_probs(fmlm, z, 0., 1.)
            final = probabilities[:, -1].argmax(-1)
            agree = [(probabilities[:, i].argmax(-1) == final).float().mean().item()
                     for i in range(args.n_blocks + 1)]
            if coupling == 'joint':
                valid = (final[:, None, :] == prior.codebook[None, :, :]).all(-1).any(-1)
            else:
                supported = torch.tensor(prior_np.marginals() > 0, device='cuda')
                valid = supported[torch.arange(8, device='cuda')[None, :], final].all(-1)
            result = {'tag': tag, 'config': 'dep_c8', 'coupling': coupling, 'codebook': codebook,
                      'job_id': os.environ['SLURM_JOB_ID'], 'archived_interrupted_artifacts': partial_artifacts,
                      'args': json_args, 'initializations': initializations,
                      'flm_seconds': flm_seconds, 'fmlm_seconds': fmlm_seconds,
                      'endpoint_agree_exact': (final == reference).all(-1).float().mean().item(),
                      'endpoint_token_agree_exact': (final == reference).float().mean().item(),
                      'final_valid': valid.float().mean().item(), 'agree_by_layer': agree,
                      'marginals': prior_np.marginals().tolist(), 'posterior_sanity_passed': True}
        probe_transition.write_result(args.out / (tag + '.json'), result)
        complete_cell(args.out, tag, result, [args.out / (tag + suffix) for suffix in ('_flm.pt', '_fmlm.pt', '.json')])
        summary['branches'][coupling] = result
        print(f'{tag}: FLM {flm_seconds:.1f}s PSD {fmlm_seconds:.1f}s '
              f'exact sequence agreement {result["endpoint_agree_exact"]:.4f} valid {result["final_valid"]:.4f}', flush=True)
        del flm, fmlm, probabilities, xs
    joint, product = summary['branches']['joint'], summary['branches']['product']
    summary['identical_random_flm_initialization'] = joint['initializations'][0]['sha256'] == product['initializations'][0]['sha256']
    summary['identical_fmlm_warmstart'] = joint['initializations'][1]['sha256'] == product['initializations'][1]['sha256']
    if not summary['identical_random_flm_initialization']:
        raise RuntimeError('Matched branches did not start from identical random FLM weights')
    summary['seconds'] = time.monotonic() - started
    summary['projected_6k_10k_pair_seconds'] = sum(
        b['flm_seconds'] * 6000 / args.flm_steps + b['fmlm_seconds'] * 10000 / args.fmlm_steps
        for b in summary['branches'].values())
    write_final_summary(args.out, summary)
    (args.out / 'SUCCESS').write_text('Matched priors, initializations, and exact posterior checks passed.\n')


if __name__ == '__main__':
    main()
