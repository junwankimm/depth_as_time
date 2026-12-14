# How many native samples identify the commitment peak?

Four LM1B chunks were the smallest tested budget at which the permanent-commitment rule recovered block 6 in at least 95% of resampled subsets from each held-out stream. Eight chunks recovered it in 300 of 300 nonoverlapping groups. On OWT, every one of 816 held-out individual chunks recovered block 4. LM1B chunks contain 128 positions and OWT chunks contain 1,024. These sample sizes describe the two released checkpoints.

A simpler rival selected the same blocks. **Adjacent argmax churn recovered the nominated block on every held-out individual sequence with a full trace** (352 LM1B and 304 OWT), even with special IDs included. On these checkpoints, permanent commitment is informative about which tokens settle at a depth, but the location of its maximum supplies no demonstrated nomination advantage over churn.

## Rule

Apply the original, unchanged final output head at the input embedding and after every native block during a single (0,1) denoiser query. For each position, find the earliest depth after which every readout equals that position’s final token ID. Count positions by commitment depth after excluding original final special IDs. If output depth *d* has a unique positive maximum and *d* > 0, nominate zero-indexed block *d* − 1. A tie, an empty population, or a unique maximum at the embedding gives no block. The selector exposes the full histogram, the reason for abstaining, and the all-token sensitivity. Its churn rival counts changes between consecutive readouts at the same positions.

The selector excludes IDs 0, 100, 101, 102 and 103 on LM1B, and IDs 50256 and 50257 on OWT. Across all five OWT streams, the final output contained ID 50256 at 2,487 of 966,656 positions and ID 50257 at zero positions. The earlier horizon study excluded 50256 only. Its full non-special histogram is reproduced exactly under the harmonized convention. [Per-stream counts](selector_OWT_special_sensitivity.json)

## Held-out sequence budgets

The full historical seed-0 trace supplied the reference nomination. Four other noise streams supplied 2,400 held-out LM1B sequences and 816 OWT sequences. For each budget above one, the table shows the range across streams of strict recovery in 5,000 random subsets without replacement *within each draw*. The last two columns show a separate check using one deterministic permutation per stream and disjoint consecutive groups of that size. Singletons are exhaustive. Ties and input winners count as failures.

| Chunks | LM1B recovery across streams | OWT recovery across streams | LM1B disjoint groups recovered | OWT disjoint groups recovered |
|---:|---:|---:|---:|---:|
| 1 | 78.52–83.59% | 100% | 1,984 / 2,400 | 816 / 816 |
| 2 | 90.22–93.08% | 100% | 1,101 / 1,200 | 408 / 408 |
| 3 | 93.94–96.50% | 100% | 767 / 799 | 271 / 271 |
| 4 | 96.88–98.50% | 100% | 589 / 600 | 204 / 204 |
| 8 | 99.64–99.90% | 100% | 300 / 300 | 102 / 102 |
| 16 | 99.98–100% | 100% | 150 / 150 | 51 / 51 |

Of the 416 LM1B singleton failures, 309 had an embedding peak, 98 tied, and 9 strictly nominated another block. Including specials preserved both full-data winners and moved the first LM1B budget to clear 95% across all four streams from four chunks to six. On the three complete-trace archives (including discovery), the non-special permanent peak exceeded its nearest rival by 5.2–5.6 percentage points of positions on LM1B and 14.6–14.9 on OWT. The respective margins for churn were 31.1–31.8 and 19.2–19.5 points.

The subset draws overlap across replicates, and the same sequences contribute to different budget rows. These rates describe finite observed noise streams and give no training-seed or checkpoint-population interval. Reproducing the native peak also does not determine whether the nominated block is optimal for a new compression intervention. [All budgets, histograms, ties and sources](selector_stability.json)

## Data and verification

| Independent source | Noise seed | LM1B sequences | OWT sequences | Readout used |
|---|---:|---:|---:|---|
| Historical one-step | 0 | 256 | 128 | Full original FMLM layer argmax IDs |
| CPU confirmation | 61453 | 96 | 48 | Full original FMLM layer argmax IDs |
| Full-query horizon control | 20261231 | 256 | 256 | Full original FMLM layer argmax IDs |
| Historical native commitment | 20261117 | 1,024 | 256 | Original final IDs and precomputed native commitment |
| Fresh native commitment | 20261219 | 1,024 | 256 | Original final IDs and precomputed native commitment |

No final sequence repeats across these five sources within either dataset, verified after canonicalizing the token storage dtype. The analysis only consumes the original FMLM trajectory or its saved original commitment labels. Some archive containers also hold original solver trajectories or compressed predictions. Their arrays never enter the nomination. The two label-only archives cannot evaluate adjacent churn.

The live CPU command reloaded each released FMLM and reproduced all 13 reads on the first two seed-61453 sequences, totaling 3,328 LM1B and 26,624 OWT argmax IDs. A second check reproduced all 13 histogram counts from the earlier horizon study. Tests cover an input winner, a tie, all-special inputs, an early match followed by a change, malformed IDs, and a four-depth trace. No training or GPU execution was required. [Verification script](selector_verify.py)

## Use

Run from the repository root. A saved NPZ or NPY needs only NumPy. The optional live collector requires the project CPU environment and the local released model directory. It loads only the nominated generator, uses a batch size of one, and draws fresh standard Gaussian noise with a recorded seed.

```bash
python -m depth_as_time.select_commitment_slot \
  --traces depth_as_time/results/continuation_20261103/horizon_transition_seed20261231/n256/lm1b.npz \
  --key full_denoiser --dataset LM1B

python -m depth_as_time.select_commitment_slot \
  --model-dir /ddn/scratch/nyu/awg4562/models/flm/FMLM-B-LM1B \
  --dataset LM1B --sequences 8 --seed 61453 --threads 2
```

The default array layout is depth × sequence × position. Pass `--depth-axis 1` for sequence-first archives, or pass `--special-ids` followed by the IDs for another tokenizer. The trace interface accepts any number of block outputs and any nonempty sequence length. The live collector uses the length in the model configuration. To rerun the stability and verification checks, set `PYTHONPATH=.` and run [selector_stability.py](selector_stability.py) followed by [selector_verify.py](selector_verify.py). All archived inputs and the selector source are hashed in the stability JSON.
