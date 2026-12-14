"""Within-pass native readouts of the undistilled FLM at fixed solver queries (fresh review 1, item C).

For each input noise z, the released FMLM is read out at every depth of its one call (tau=0, tau'=1),
exactly as in Fig. 2. The FLM teacher then runs its 128-step Euler solver from the same z; at the
solver queries `--queries` (step indices, tau = k/128) the FLM's own native head reads every depth of
that single network call. Each call's commitment depth is measured against that call's own final-block
argmax, as for the FMLM.

Inputs are matched to Fig. 2(c): CPU generator seed 61453, one z per draw, in the same order, so the
first 96 (LM1B) / 48 (OWT) sequences are the Fig. 2(c) inputs; more draws continue the same stream.

Output: results/flm_within_pass/{LM1B,OWT}.npz with per-sequence, per-depth entropy and per-token
argmax IDs for both models, plus summary.json written by --summarize.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

import lens

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results/flm_within_pass')
CLEAN = {'LM1B': [0, 100, 101, 102, 103], 'OWT': [50256]}
SEED = 61453


def entropy_tok(logp):
    return -(logp.exp() * logp).sum(-1)  # (B, L)


@torch.no_grad()
def depth_stats(model, x, tau, tau_prime=None):
    """Per-depth token entropy (B, D+1, L) and argmax IDs (B, D+1, L) for one call."""
    hs, c = lens.hidden_states(model, x, tau, tau_prime)
    ent, ids = [], []
    for h in hs:
        lp = lens.readout(model, h, c)
        ent.append(entropy_tok(lp))
        ids.append(lp.argmax(-1))
        del lp
    return torch.stack(ent, 1), torch.stack(ids, 1)


def run(ds, n, batch, queries, steps, device):
    student = lens.load_backbone(f'FMLM-B-{ds}', device)
    teacher = lens.load_backbone(f'FLM-B-{ds}', device)
    V, Lseq = student.vocab_size, student.config.model.length
    lut = lens.TimeLUT(V)
    gen = torch.Generator().manual_seed(SEED)
    nq, D = len(queries), len(student.blocks) + 1
    s_ent = np.zeros((n, D, Lseq), np.float16)
    s_ids = np.zeros((n, D, Lseq), np.int32)
    q_ent = np.zeros((n, nq, D, Lseq), np.float16)
    q_ids = np.zeros((n, nq, D, Lseq), np.int32)
    t_end = np.zeros((n, Lseq), np.int32)
    q_tau = np.zeros(nq)
    t0 = time.time()
    for b0 in range(0, n, batch):
        B = min(batch, n - b0)
        z = torch.stack([torch.randn(Lseq, V, generator=gen) for _ in range(B)]).to(device)
        e, i = depth_stats(student, z, 0.0, 1.0)
        if b0 == 0:  # the depth-L readout must equal the model output
            ref = lens.model_logprobs(student, z, 0.0, 1.0).argmax(-1)
            print(f'[check] FMLM final readout argmax agreement {(ref == i[:, -1]).float().mean():.4f}',
                  flush=True)
        s_ent[b0:b0 + B], s_ids[b0:b0 + B] = e.cpu().numpy(), i.cpu().numpy()

        def callback(k, tau_k, t_k, x_k, logp_k):
            if k in queries:
                qi = queries.index(k)
                q_tau[qi] = tau_k
                e, i = depth_stats(teacher, x_k, tau_k)
                q_ent[b0:b0 + B, qi], q_ids[b0:b0 + B, qi] = e.cpu().numpy(), i.cpu().numpy()
                agree = (i[:, -1] == logp_k.argmax(-1)).float().mean().item()
                assert agree > 0.99, (k, agree)

        y = lens.flm_trajectory(teacher, lut, z, steps, callback)
        t_end[b0:b0 + B] = y.cpu().numpy()
        print(f'{ds} {b0 + B}/{n} {time.time() - t0:.0f}s', flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f'{ds}.npz'), s_ent=s_ent, s_ids=s_ids, q_ent=q_ent,
                        q_ids=q_ids, t_end=t_end, queries=np.array(queries), q_tau=q_tau, seed=SEED,
                        steps=steps)


def cohorts(ids, final, ordinary):
    """Commitment depth histogram (%) over ordinary tokens. ids: (N, D, L); final: (N, L)."""
    match = ids == final[:, None, :]
    stable = np.logical_and.accumulate(match[:, ::-1], axis=1)[:, ::-1]
    commit = stable.argmax(1)
    commit[~stable.any(1)] = ids.shape[1]  # never stable (cannot happen when final = ids[:, -1])
    c = commit[ordinary]
    return 100 * np.bincount(c, minlength=ids.shape[1])[:ids.shape[1]] / ordinary.sum()


def boot(stat, n, reps=2000, seed=24601):
    rng = np.random.default_rng(seed)
    return np.array([stat(rng.integers(n, size=n)) for _ in range(reps)])


def summarize():
    res = {}
    for ds in ('LM1B', 'OWT'):
        path = os.path.join(OUT, f'{ds}.npz')
        if not os.path.exists(path):
            continue
        f = np.load(path)
        s_ids, s_ent, q_ids, q_ent = f['s_ids'], f['s_ent'].astype(np.float32), f['q_ids'], \
            f['q_ent'].astype(np.float32)
        n, nq, D, _ = q_ids.shape
        out = {'n_sequences': int(n), 'queries': f['queries'].tolist(), 'tau': f['q_tau'].tolist()}

        def profile(ids, ent, idx=None):
            idx = np.arange(len(ids)) if idx is None else idx
            ids, ent = ids[idx], ent[idx]
            final = ids[:, -1]
            ordinary = ~np.isin(final, CLEAN[ds])
            coh = cohorts(ids, final, ordinary)
            ent_d = np.array([ent[:, d][ordinary].mean() for d in range(D)])
            churn = np.array([(ids[:, d] != ids[:, d - 1])[ordinary].mean() * 100 for d in range(1, D)])
            return coh, ent_d, churn

        def describe(ids, ent):
            coh, ent_d, churn = profile(ids, ent)
            bs = boot(lambda i: np.r_[profile(ids, ent, i)[:2]], len(ids), reps=300)
            lo, hi = np.quantile(bs, [.025, .975], axis=0)
            peak = int(coh[1:].argmax() + 1)  # largest cohort excluding depth 0 (committed at input)
            emin = int(ent_d.argmin())
            return {'cohort_pct': coh.round(3).tolist(), 'cohort_lo': lo[:D].round(3).tolist(),
                    'cohort_hi': hi[:D].round(3).tolist(), 'peak_depth_excl0': peak,
                    'entropy': ent_d.round(4).tolist(), 'entropy_lo': lo[D:].round(4).tolist(),
                    'entropy_hi': hi[D:].round(4).tolist(), 'entropy_argmin': emin,
                    'late_rise': float(ent_d[-1] - ent_d[emin]), 'churn_pct': churn.round(3).tolist(),
                    'peak_churn_step': int(churn.argmax() + 1)}
        out['FMLM'] = describe(s_ids, s_ent)
        for qi, k in enumerate(out['queries']):
            out[f'FLM_q{k}'] = describe(q_ids[:, qi], q_ent[:, qi])
            # Agreement of each FLM query's final block with the solver end point (context).
            fin = q_ids[:, qi, -1]
            ordinary = ~np.isin(fin, CLEAN[ds])
            out[f'FLM_q{k}']['final_vs_solver_end_pct'] = float((fin == f['t_end'])[ordinary].mean() * 100)
        res[ds] = out
    with open(os.path.join(OUT, 'summary.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    for ds, out in res.items():
        print(ds, 'n =', out['n_sequences'])
        for key in ['FMLM'] + [f'FLM_q{k}' for k in out['queries']]:
            o = out[key]
            print(f"  {key:10s} peak cohort d{o['peak_depth_excl0']} "
                  f"({o['cohort_pct'][o['peak_depth_excl0']]:.1f}%), d0 {o['cohort_pct'][0]:.1f}%, "
                  f"entropy argmin d{o['entropy_argmin']} late rise {o['late_rise']:+.3f}, "
                  f"peak churn {o['peak_churn_step']}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['LM1B', 'OWT'])
    p.add_argument('--n', type=int, default=256)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--queries', default='0,32,64,96,112,127')
    p.add_argument('--steps', type=int, default=128)
    p.add_argument('--summarize', action='store_true')
    a = p.parse_args()
    if a.summarize:
        summarize()
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        run(a.dataset, a.n, a.batch, [int(q) for q in a.queries.split(',')], a.steps, 'cuda')
