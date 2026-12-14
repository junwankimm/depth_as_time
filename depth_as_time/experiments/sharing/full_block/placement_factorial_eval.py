"""Per-sequence fidelity of the full-block placement factorial (ACL review round 2, 2026-12-03).

Two stored blocks, 12 calls (compress.py tied_struct). The private block sits at position p and starts
from teacher block i; the shared block always starts from block 0. Evaluation follows eval_compress.py
(EMA weights, CUDA generator seeds 1/2/3 with 1,024 inputs each, batch 64, agreement over all positions,
KL(teacher || student) averaged over positions), but keeps per-sequence values so that contrasts
between layouts can be bootstrapped over paired sequences.

  python placement_factorial_eval.py measure RUN_DIR [RUN_DIR ...]   # GPU; writes <run>/placement_eval.npz
  python placement_factorial_eval.py summarize                         # CPU; writes the JSON summary

Fresh review 1 (2026-12-04) additions, same protocol:
  PF_DATASET=OWT ... measure / summarize   OWT factorial (teacher FMLM-B-OWT, positions 4/5, batch 8;
                                           still CUDA seeds 1,2,3 x 1,024 inputs). Writes
                                           results/placement_factorial/owt_summary.json.
  ... summarize_donors                     LM1B same-donor control: alternating reuse initialized from
                                           teacher blocks {0, 6} vs the private layout {0, 6} and the
                                           Table 3 alternating run (blocks {1, 3}). Writes donors_summary.json.
"""
import argparse
import json
import os

import numpy as np
import torch

from depth_as_time.lib.paths import RESULTS  # noqa: E402

SEEDS = (1, 2, 3)
DATASET = os.environ.get('PF_DATASET', 'LM1B')
N_PER_SEED, BATCH = 1024, (64 if DATASET == 'LM1B' else 8)
OUT = os.path.join(RESULTS, 'placement_factorial')
# Cells: (position, init, training seed) -> run directory name under results/compress.
RUNS = {
    (6, 6, 0): 'lm1b_tied_struct_K12_g2b6',
    (6, 6, 1): 'lm1b_tied_struct_K12_g2b6_s1',
    (6, 6, 2): 'lm1b_tied_struct_K12_g2b6_s2',
    (7, 7, 0): 'lm1b_tied_struct_K12_pf_p7i7_s0',
    (7, 6, 0): 'lm1b_tied_struct_K12_pf_p7i6_s0',
    (6, 7, 0): 'lm1b_tied_struct_K12_pf_p6i7_s0',
    (3, 6, 0): 'lm1b_tied_struct_K12_pf_p3i6_s0',
    (9, 6, 0): 'lm1b_tied_struct_K12_pf_p9i6_s0',
    (7, 7, 1): 'lm1b_tied_struct_K12_pf_p7i7_s1',
    (7, 6, 1): 'lm1b_tied_struct_K12_pf_p7i6_s1',
    (6, 7, 1): 'lm1b_tied_struct_K12_pf_p6i7_s1',
}
# LM1B same-donor control (alternating reuse; key = ('alt', donors, training seed)).
DONOR_RUNS = {
    ('alt', '06', 0): 'lm1b_tied2_alt_K12_donors06_s0',
    ('alt', '06', 1): 'lm1b_tied2_alt_K12_donors06_s1',
    ('alt', '13', 0): 'lm1b_tied2_alt_K12',
}
OWT_RUNS = {(p, i, s): f'owt_tied_struct_K12_pf_p{p}i{i}_s{s}' for p in (4, 5) for i in (4, 5) for s in (0, 1)}


@torch.no_grad()
def measure(run_dirs):
    from depth_as_time.lib import lens
    from depth_as_time.experiments.sharing.full_block.compress import load_teacher
    from depth_as_time.experiments.sharing.full_block.eval_compress import load_student
    device = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = True
    teacher, info = load_teacher(f'FMLM-B-{DATASET}', device)
    V, L = info['vocab'], info['length']
    z0 = torch.zeros(BATCH, device=device)
    o0 = torch.ones(BATCH, device=device)
    for rd in run_dirs:
        student, name, step, n_tr = load_student(rd, teacher, device)
        e = json.load(open(os.path.join(rd, 'eval.json')))
        agree, kl, toks = [], [], []
        for sd in SEEDS:
            g = torch.Generator(device=device).manual_seed(sd)
            for _ in range(N_PER_SEED // BATCH):
                z = torch.randn((BATCH, L, V), device=device, generator=g)
                lt = lens.model_logprobs(teacher, z, 0.0, 1.0)
                ls = student(z, z0, o0)
                agree.append((ls.argmax(-1) == lt.argmax(-1)).float().mean(-1).cpu())
                toks.append(ls.argmax(-1).to(torch.int32).cpu())
                kl.append((lt.exp() * (lt - ls)).sum(-1).mean(-1).float().cpu())
        agree, kl = torch.cat(agree).numpy(), torch.cat(kl).numpy()
        np.savez(os.path.join(rd, 'placement_eval.npz'), agree=agree, kl=kl, step=step, n_trainable=n_tr,
                 init=np.array(e['init']), groups=e['args']['groups'], seed=e['args']['seed'])
        # Student argmax samples on the same inputs (added 2026-12-04 for the sample-quality scorer).
        np.savez_compressed(os.path.join(rd, 'placement_tokens.npz'), tokens=torch.cat(toks).numpy())
        print(name, step, f'agree {agree.mean():.4f} kl {kl.mean():.4f}', flush=True)
        del student
        torch.cuda.empty_cache()


def boot(x, n=4000, seed=61723):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def load_cells(runs):
    cells = {}
    for key, name in runs.items():
        f = os.path.join(RESULTS, 'compress', name, 'placement_eval.npz')
        if os.path.exists(f):
            with np.load(f) as d:
                cells[key] = {'agree': d['agree'] * 100, 'kl': d['kl'], 'step': int(d['step'])}
    return cells


def summarize_owt():
    cells = load_cells(OWT_RUNS)
    res = {'protocol': 'EMA weights; CUDA seeds 1,2,3 x 1024 OWT inputs (batch 8); agreement (%) over all '
                       'positions; KL(teacher||student) per position; 4000 paired sequence resamples (seed 61723).',
           'cells': {f'p{p}_i{i}_s{s}': {'agree': boot(c['agree']), 'kl': boot(c['kl']), 'step': c['step']}
                     for (p, i, s), c in sorted(cells.items())},
           'contrasts': {}}

    def contrast(label, diff):
        res['contrasts'][label] = {m: boot(d) for m, d in diff.items()}

    seeds = [s for s in (0, 1) if all((p, i, s) in cells for p in (4, 5) for i in (4, 5))]
    for s in seeds:
        c = {k[:2]: v for k, v in cells.items() if k[2] == s}
        d = lambda a, b: {m: c[a][m] - c[b][m] for m in ('agree', 'kl')}
        contrast(f'init4: p4 - p5 (s{s})', d((4, 4), (5, 4)))
        contrast(f'init5: p4 - p5 (s{s})', d((4, 5), (5, 5)))
        contrast(f'pos4: i4 - i5 (s{s})', d((4, 4), (4, 5)))
        contrast(f'pos5: i4 - i5 (s{s})', d((5, 4), (5, 5)))
        contrast(f'own: p4i4 - p5i5 (s{s})', d((4, 4), (5, 5)))
        for m in ('agree', 'kl'):
            pos = 0.5 * ((c[(4, 4)][m] - c[(5, 4)][m]) + (c[(4, 5)][m] - c[(5, 5)][m]))
            ini = 0.5 * ((c[(4, 4)][m] - c[(4, 5)][m]) + (c[(5, 4)][m] - c[(5, 5)][m]))
            inter = (c[(4, 4)][m] - c[(5, 4)][m]) - (c[(4, 5)][m] - c[(5, 5)][m])
            res['contrasts'].setdefault(f'main effect p4 - p5 (s{s})', {})[m] = boot(pos)
            res['contrasts'].setdefault(f'main effect i4 - i5 (s{s})', {})[m] = boot(ini)
            res['contrasts'].setdefault(f'interaction pos x init (s{s})', {})[m] = boot(inter)
    if seeds == [0, 1]:  # seed-averaged main effects (each sequence: mean of the two seeds' contrasts)
        for m in ('agree', 'kl'):
            pos = np.mean([0.5 * ((cells[(4, 4, s)][m] - cells[(5, 4, s)][m]) +
                                  (cells[(4, 5, s)][m] - cells[(5, 5, s)][m])) for s in seeds], 0)
            ini = np.mean([0.5 * ((cells[(4, 4, s)][m] - cells[(4, 5, s)][m]) +
                                  (cells[(5, 4, s)][m] - cells[(5, 5, s)][m])) for s in seeds], 0)
            res['contrasts'].setdefault('main effect p4 - p5 (seed mean)', {})[m] = boot(pos)
            res['contrasts'].setdefault('main effect i4 - i5 (seed mean)', {})[m] = boot(ini)
    write(res, 'owt_summary.json')


def summarize_donors():
    cells = load_cells({**DONOR_RUNS, **{k: v for k, v in RUNS.items() if k[:2] == (6, 6) and k[2] < 2}})
    name = lambda k: f'private_p6_i06_s{k[2]}' if k[0] == 6 else f'alt_i{k[1]}_s{k[2]}'
    res = {'protocol': 'Same inputs as the LM1B placement factorial (CUDA seeds 1,2,3 x 1024); '
                       '4000 paired sequence resamples (seed 61723).',
           'cells': {name(k): {'agree': boot(c['agree']), 'kl': boot(c['kl']), 'step': c['step']}
                     for k, c in cells.items()},
           'contrasts': {}}
    for s in (0, 1):
        a, b = (6, 6, s), ('alt', '06', s)
        if a in cells and b in cells:
            res['contrasts'][f'private06 - alt06 (s{s})'] = {m: boot(cells[a][m] - cells[b][m])
                                                             for m in ('agree', 'kl')}
    a, b = ('alt', '06', 0), ('alt', '13', 0)
    if a in cells and b in cells:
        res['contrasts']['alt06 - alt13 (s0)'] = {m: boot(cells[a][m] - cells[b][m]) for m in ('agree', 'kl')}
    a, b = ('alt', '06', 0), ('alt', '06', 1)
    if a in cells and b in cells:
        res['contrasts']['alt06: s0 - s1'] = {m: boot(cells[a][m] - cells[b][m]) for m in ('agree', 'kl')}
    write(res, 'donors_summary.json')


def write(res, fname):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, fname), 'w') as f:
        json.dump(res, f, indent=1)
    for k, v in res['cells'].items():
        print(f"{k:20s} agree {v['agree'][0]:.2f} {v['agree'][1]}  kl {v['kl'][0]:.3f}  step {v['step']}")
    for k, v in res['contrasts'].items():
        print(f"{k:36s} " + '  '.join(f"{m} {x[0]:+.3f} [{x[1][0]:+.3f}, {x[1][1]:+.3f}]" for m, x in v.items()))


def summarize():
    cells = {}
    for key, name in RUNS.items():
        f = os.path.join(RESULTS, 'compress', name, 'placement_eval.npz')
        if os.path.exists(f):
            with np.load(f) as d:
                cells[key] = {'agree': d['agree'] * 100, 'kl': d['kl'], 'step': int(d['step'])}
    res = {'protocol': 'EMA weights; CUDA seeds 1,2,3 x 1024 LM1B inputs; agreement (%) over all positions; '
                       'KL(teacher||student) per position; 4000 paired sequence resamples (seed 61723).',
           'cells': {f'p{p}_i{i}_s{s}': {'agree': boot(c['agree']), 'kl': boot(c['kl']), 'step': c['step']}
                     for (p, i, s), c in sorted(cells.items())},
           'contrasts': {}}

    def contrast(label, a, b):
        if a in cells and b in cells:
            res['contrasts'][label] = {m: boot(cells[a][m] - cells[b][m]) for m in ('agree', 'kl')}

    for s in (0, 1):
        # Position effect at fixed private initialization.
        contrast(f'init6: p6 - p7 (s{s})', (6, 6, s), (7, 6, s))
        contrast(f'init7: p6 - p7 (s{s})', (6, 7, s), (7, 7, s))
        # Initialization effect at fixed position.
        contrast(f'pos6: i6 - i7 (s{s})', (6, 6, s), (6, 7, s))
        contrast(f'pos7: i6 - i7 (s{s})', (7, 6, s), (7, 7, s))
        # Own initialization at each position (nominated vs successor layout).
        contrast(f'own: p6i6 - p7i7 (s{s})', (6, 6, s), (7, 7, s))
        keys = [(6, 6, s), (6, 7, s), (7, 6, s), (7, 7, s)]
        if all(k in cells for k in keys):
            inter = (cells[(6, 6, s)]['agree'] - cells[(7, 6, s)]['agree']) - \
                    (cells[(6, 7, s)]['agree'] - cells[(7, 7, s)]['agree'])
            res['contrasts'][f'interaction pos x init (s{s})'] = {'agree': boot(inter)}
            main_pos = 0.5 * ((cells[(6, 6, s)]['agree'] - cells[(7, 6, s)]['agree']) +
                              (cells[(6, 7, s)]['agree'] - cells[(7, 7, s)]['agree']))
            res['contrasts'][f'main effect p6 - p7 (s{s})'] = {'agree': boot(main_pos)}
    for p in (3, 9):
        contrast(f'init6: p6 - p{p} (s0)', (6, 6, 0), (p, 6, 0))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'summary.json'), 'w') as f:
        json.dump(res, f, indent=1)
    for k, v in res['cells'].items():
        print(f"{k:12s} agree {v['agree'][0]:.2f} {v['agree'][1]}  kl {v['kl'][0]:.3f}  step {v['step']}")
    for k, v in res['contrasts'].items():
        print(f"{k:32s} " + '  '.join(f"{m} {x[0]:+.2f} [{x[1][0]:+.2f}, {x[1][1]:+.2f}]" for m, x in v.items()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['measure', 'summarize', 'summarize_donors'])
    p.add_argument('runs', nargs='*', help="measure: compress.py run directories")
    a = p.parse_args()
    if a.command == 'measure':
        measure(a.runs)
    elif a.command == 'summarize_donors':
        summarize_donors()
    elif DATASET == 'OWT':
        summarize_owt()
    else:
        summarize()
