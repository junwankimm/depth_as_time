"""Matched support x dependence control with one raw-head MSE recipe in all cells.

Same 8x128 DiT, optimizer, FLM warmup, and PSD protocol.
The default categorical clock preserves the original recipe; physical time
uses identity sampling and conditioning for a separate four-cell control. Output is the native RAW head, with no cap/softmax.
Both FLM and PSD minimize squared Euclidean error (sum coordinates, mean tokens).
The categorical CE experiment remains separate. No architecture/LR/sigma search.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


class IdentityTime:
    """Sample, condition, and compose in physical time without a LUT."""
    def tau_to_t(self, value):return value
    def t_to_tau(self, value):return value


def scientific_arguments(args):
    return {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
            if k not in ('resume','max_new_cells')}


def evaluation_times(steps):
    if steps <= 0:
        raise ValueError('Evaluation integration steps must be positive')
    # Categorical entropy-time LUT has a large final physical-time interval,
    # which biases continuous residual variance even at many LUT steps.
    return np.linspace(0., 1., steps + 1)


def integrate_endpoint(prior, z, grid):
    """Euler with the categorical limit only for sigma=0; continuous cells integrate through t=1."""
    x = z
    for k in range(len(grid) - 1):
        if prior.sigma == 0 and k == len(grid) - 2:
            return prior.denoiser(x, grid[k])
        x = x + (grid[k + 1] - grid[k]) * prior.velocity(x, grid[k])
    return x


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--time-coordinate',choices=['categorical','physical'],default='categorical')
    p.add_argument('--max-new-cells',type=int,default=0,help='Execution-only completed-cell chunk limit; zero means all')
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


def train_stages(args, prior, lut, toy, tensor_hash, snapshot_flm=None):
    import torch
    def output(model, x, s, t=None):
        return model(x, s, t).float()
    def optimize(model, opt, sched, ema, loss):
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite raw-MSE training loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step(); sched.step(); ema.update(model)
    def optimizer(model):
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1., (step+1)/1000))
        return opt, sched, toy.EMA(model, args.ema)
    stage = {}
    torch.manual_seed(args.seed)
    smooth_rng = torch.Generator(device='cuda').manual_seed(args.seed + 30000)
    flm = toy.make_dit(args, 16, 'flm')
    stage['flm_initial_sha256'] = tensor_hash(flm)
    opt, sched, ema = optimizer(flm)
    tick = time.monotonic()
    for step in range(args.flm_steps):
        x1 = prior.sample(args.batch_size, noise_generator=smooth_rng)
        tau = torch.rand(args.batch_size, device='cuda')
        t = lut.tau_to_t(tau).view(-1, 1, 1)
        x = (1-t)*torch.randn_like(x1) + t*x1
        loss = (output(flm, x, tau)-x1).square().sum(-1).mean()
        optimize(flm, opt, sched, ema, loss)
        if step % 2000 == 0 or step == args.flm_steps-1:
            print(f'[raw FLM {prior.coupling} sigma={prior.sigma}] step{step} MSE={loss.item():.5f} '
                  f'elapsed={time.monotonic()-tick:.1f}s', flush=True)
    ema.copy_to(flm); flm.eval()
    torch.cuda.synchronize()
    stage['flm_seconds'] = time.monotonic()-tick
    if snapshot_flm is not None:
        snapshot_flm(flm)
    torch.manual_seed(args.seed + 20000)
    smooth_rng.manual_seed(args.seed + 50000)
    fmlm = toy.make_dit(args, 16, 'fmlm')
    state = fmlm.state_dict()
    for key, value in flm.state_dict().items():
        if key in state:
            state[key].copy_(value)
    for name, parameter in fmlm.sigma_map_prime.named_parameters():
        if 'mlp.2' in name:
            parameter.data.zero_()
    fmlm.load_state_dict(state)
    stage['fmlm_initial_sha256'] = tensor_hash(fmlm)
    opt, sched, ema = optimizer(fmlm)
    batch = args.batch_size
    n_diag, n_boundary = batch//2, max(1, int(batch*.5/32))
    tick = time.monotonic()
    for step in range(args.fmlm_steps):
        x1 = prior.sample(batch, noise_generator=smooth_rng)
        tau_diag = torch.rand(batch, device='cuda')
        tau_d = torch.rand(batch, device='cuda')
        tau_s = torch.rand(batch, device='cuda')*(1-tau_d)
        tau_t = tau_s+tau_d
        permutation = torch.randperm(batch, device='cuda')
        diag = permutation[:n_diag]
        boundary = permutation[n_diag:n_diag+n_boundary]
        off = torch.cat([permutation[n_diag+n_boundary:], boundary])
        tau_s[diag], tau_t[diag] = tau_diag[diag], tau_diag[diag]
        tau_s[boundary], tau_t[boundary] = 0., 1.
        tau_u = .5*(tau_s+tau_t)
        s, u, t = (lut.tau_to_t(v) for v in (tau_s, tau_u, tau_t))
        x = (1-s[:, None, None])*torch.randn_like(x1) + s[:, None, None]*x1
        prediction = output(fmlm, x, tau_s, tau_t)
        with torch.no_grad():
            diagonal_target = prior.denoiser(x[diag], s[diag])
            xo = x[off]
            so, uo, to = (v[off, None, None] for v in (s, u, t))
            d_su = output(fmlm, xo, tau_s[off], tau_u[off])
            flow_su = (1-uo)/(1-so+1e-8)*xo + (uo-so)/(1-so+1e-8)*d_su
            d_ut = output(fmlm, flow_su, tau_u[off], tau_t[off])
            weight = (1-to)*(uo-so)/((1-uo)*(to-so)+1e-8)
            off_target = weight*d_su + (1-weight)*d_ut
        loss = torch.cat([(prediction[diag]-diagonal_target).square().sum(-1),
                          (prediction[off]-off_target).square().sum(-1)]).mean()
        optimize(fmlm, opt, sched, ema, loss)
        if step % 2000 == 0 or step == args.fmlm_steps-1:
            print(f'[raw PSD {prior.coupling} sigma={prior.sigma}] step{step} MSE={loss.item():.5f} '
                  f'elapsed={time.monotonic()-tick:.1f}s', flush=True)
    ema.copy_to(fmlm); fmlm.eval()
    torch.cuda.synchronize()
    stage['fmlm_seconds'] = time.monotonic()-tick
    return flm, fmlm, stage


def evaluate(args, model, prior, lut, lens):
    import torch
    torch.manual_seed(args.seed+100000)
    with torch.no_grad():
        z = torch.randn(args.n_probe, 8, 16, device='cuda')
        grid = torch.as_tensor(evaluation_times(args.ode_steps), dtype=torch.float32, device='cuda')
        target = integrate_endpoint(prior, z, grid)
        fine_grid = torch.as_tensor(evaluation_times(2*args.ode_steps), dtype=torch.float32, device='cuda')
        fine_target = integrate_endpoint(prior, z, fine_grid)
        hidden, condition = lens.hidden_states(model, z, 0., 1.)
        predictions = [lens.readout_logits(model, h, condition) for h in hidden]
        direct = model(z, torch.zeros(len(z), device='cuda'), torch.ones(len(z), device='cuda')).float()
        if not torch.equal(direct, predictions[-1]):
            raise RuntimeError('Raw native final lens differs from ordinary model output')
        final = predictions[-1]
        target_scale = target.square().sum(-1).mean().clamp_min(1e-12)
        target_tokens, final_tokens = target.argmax(-1), final.argmax(-1)
        if prior.coupling == 'joint':
            valid = (final_tokens[:, None] == prior.codebook[None]).all(-1).any(-1)
            reference_valid = (target_tokens[:, None] == prior.codebook[None]).all(-1).any(-1)
        else:
            allowed = prior.centers.mean(0)>0
            positions = torch.arange(8, device='cuda')[None]
            valid = allowed[positions, final_tokens].all(-1)
            reference_valid = allowed[positions, target_tokens].all(-1)
        return {'endpoint_normalized_mse_exact': ((final-target).square().sum(-1).mean()/target_scale).item(),
                'endpoint_agree_exact': (target_tokens==final_tokens).all(-1).float().mean().item(),
                'endpoint_token_agree_exact': (target_tokens==final_tokens).float().mean().item(),
                'decoded_mode_validity': valid.float().mean().item(),
                'exact_flow_decoded_mode_validity': reference_valid.float().mean().item(),
                'validity_note': 'Argmax-rendered center support, not continuous density support',
                'ode_coarse_fine_normalized_mse': ((fine_target-target).square().sum(-1).mean()/target_scale).item(),
                'ode_grid': 'uniform physical time; training coordinate='+getattr(args,'time_coordinate','categorical'),
                'ode_coarse_fine_token_agreement': (fine_target.argmax(-1)==target_tokens).float().mean().item(),
                'raw_readout_mse_to_final': [(p-final).square().sum(-1).mean().item() for p in predictions],
                'raw_readout_agreement_to_final': [(p.argmax(-1)==final_tokens).float().mean().item() for p in predictions],
                'native_final_max_error': 0.0}


def main():
    args = parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Raw-MSE toy training requires Slurm')
    if min(args.flm_steps, args.fmlm_steps, args.batch_size, args.n_probe, args.ode_steps) <= 0:
        raise ValueError('Steps and sample counts must be positive')
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent)]
    import torch
    import toy
    import toy_sweep
    import lens
    import probe_transition
    from train_matched import tensor_hash
    from smoothed_prior import SmoothedCategoricalPrior, DEFAULT_SIGMA
    from experiment_resume import initialize_run, prepare_cell, complete_cell, load_completed_cell, write_final_summary
    if not torch.cuda.is_available():
        raise RuntimeError('Raw-MSE toy training requires CUDA')
    args.length = 8
    sources = [Path(__file__), here/'matched_prior.py', here/'smoothed_prior.py', here/'train_matched.py',
               here/'toy.py', here/'toy_sweep.py', here/'experiment_resume.py', here.parent/'lens.py',
               here.parent.parent/'models/dit.py', here.parent.parent/'utils.py']
    hashes = {str(source): hashlib.sha256(source.read_bytes()).hexdigest() for source in sources}
    codebook = toy_sweep.make_sequences(8, 16, 8, 4, args.data_seed)
    if args.max_new_cells<0:raise ValueError('max-new-cells must be nonnegative')
    json_args = scientific_arguments(args)
    fresh = initialize_run(args.out, {'args': json_args, 'codebook': codebook, 'source_sha256': hashes}, args.resume)
    if fresh:
        archive = args.out/'sources'; archive.mkdir()
        for source in sources:
            (archive/source.name).write_bytes(source.read_bytes())
    lut = IdentityTime() if args.time_coordinate=='physical' else toy.GPUTimeLUT(16, 'cuda')
    summary = {'job_id': os.environ['SLURM_JOB_ID'], 'args': json_args, 'source_sha256': hashes,
               'torch_version': str(torch.__version__), 'device': torch.cuda.get_device_name(),
               'codebook': codebook, 'sigmas': [0., DEFAULT_SIGMA], 'readout': 'raw',
               'objective': 'FLM squared error to clean sample; PSD squared error to exact diagonal/stop-gradient semigroup',
               'loss_reduction': 'sum V coordinates, mean batch and token positions',
               'smoothing_rng': 'separate generator; global index/noise/time streams match categorical CE sampler',
               'cells': {}}
    started = time.monotonic()
    new_cells=0
    for sigma in (0., DEFAULT_SIGMA):
        for coupling in ('joint', 'product'):
            tag = f'raw_{coupling}_sigma{sigma:g}_s{args.seed}'
            cached = load_completed_cell(args.out, tag)
            if cached is not None:
                summary['cells'][tag] = cached
                print(f'{tag}: verified completed cell, skipping training', flush=True)
                continue
            if args.max_new_cells and new_cells>=args.max_new_cells:
                continue
            partial_artifacts = prepare_cell(args.out, tag)
            prior_np = SmoothedCategoricalPrior(codebook, 16, coupling, sigma)
            prior = prior_np.torch('cuda')
            flm, fmlm, stage = train_stages(args, prior, lut, toy, tensor_hash,
                                          lambda model: torch.save(model.state_dict(), args.out/(tag+'_flm.pt')))
            metrics = evaluate(args, fmlm, prior, lut, lens)
            result = {'tag': tag, 'config': 'dep_c8', 'coupling': coupling, 'sigma': sigma,
                      'job_id': os.environ['SLURM_JOB_ID'], 'archived_interrupted_artifacts': partial_artifacts,
                      'readout': 'raw', 'codebook': codebook, 'args': json_args, **stage, **metrics}
            torch.save(fmlm.state_dict(), args.out/(tag+'_fmlm.pt'))
            probe_transition.write_result(args.out/(tag+'.json'), result)
            complete_cell(args.out, tag, result, [args.out/(tag+suffix) for suffix in ('_flm.pt', '_fmlm.pt', '.json')])
            summary['cells'][tag] = result
            new_cells+=1
            print(f'{tag}: {json.dumps(metrics)}', flush=True)
            del flm, fmlm
    starts = [cell['flm_initial_sha256'] for cell in summary['cells'].values()]
    if len(set(starts)) != 1:
        raise RuntimeError('Four cells did not share random FLM initialization')
    summary['identical_random_flm_initialization'] = True
    summary['seconds'] = time.monotonic()-started
    summary['projected_6k_10k_fourcell_seconds'] = sum(
        cell['flm_seconds']*6000/args.flm_steps + cell['fmlm_seconds']*10000/args.fmlm_steps
        for cell in summary['cells'].values())
    summary['complete']=len(summary['cells'])==4
    summary['new_cells_this_execution']=new_cells
    write_final_summary(args.out, summary)
    if summary['complete']:
        (args.out/'SUCCESS').write_text('Fourcell raw-MSE smoke/training and endpoint checks passed.\n')
    else:
        print('Execution cell limit reached; completed cells verified and preserved.',flush=True)


if __name__ == '__main__':
    main()
