# Stage A: block-importance criteria against the 12-position width-allocation utility

Written 2026-12-01 in response to review weakness W3: is commitment-based selection better than generic block-importance measures? This stage uses no training. The utility is the existing width sweep behind paper Fig. 6. Each criterion is computed only from the uncompressed released FMLM. Analysis code: `stage_a_analysis.py`. Fresh per-block forward statistics: `stage_a_block_stats.py` (job 241420). Outputs: `results/stage_a/stage_a_summary.json` (all criteria) and `results/stage_a/stage_a_summary_cached.json` (archive-only criteria).

## Utility being predicted

Each distinct MLP is reduced to width 512 by channel selection with local refitting, and exactly one block at a time is given width 768 (+393,472 parameters). Utility is the held-out mean gain over the uniform-width model: native-token agreement in percentage points, and the reduction in endpoint KL. It is measured on the confirmation split of `results/commitment_policy/width_sweep/{LM1B,OWT}.npz`: 64 LM1B and 36 OWT sequences, after the validation prefix of 32 and 12.

| Block | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LM1B agreement gain (pp) | .11 | .01 | .00 | .10 | .23 | .37 | **2.60** | .94 | .83 | .18 | .12 | .20 |
| OWT agreement gain (pp) | .05 | .59 | 1.05 | .62 | **3.64** | −.01 | .04 | .05 | .09 | −.01 | −.02 | .02 |

One block dominates in each corpus. The best block exceeds the second best by 1.66 pp on LM1B and 2.59 pp on OWT. Most other blocks are within a few tenths of a point of zero. Rank correlation over all twelve blocks is therefore driven mainly by the ordering among near-zero blocks. The top-1 choice is the decision-relevant statistic.

## Criteria

Block b (zero-based) produces depth b+1. Higher values mean "predicted more important".

- **Commitment cohort**: fraction of non-special positions whose permanent commitment depth is b+1. Computed from two sources: the cached seed-0 trajectories (256 LM1B, 128 OWT) and a fresh run (seed 20261201; 64 LM1B, 16 OWT).
- **Adjacent argmax churn**: fraction of positions whose native argmax changes from depth b to b+1. Same two sources.
- **Residual update norm** ‖h_{b+1} − h_b‖, and the same divided by ‖h_b‖. Cached `results/blocks/*/summary.json`, 64 inputs, plus the fresh run. The fresh absolute norms reproduce the cache to within 2%.
- **MLP / attention branch output norm**: per-position ℓ2 norm of the AdaLN-gated branch output (fresh run).
- **Local reconstruction error**: the width sweep's own proxy, i.e. the reduction in squared gated MLP-output error from width 512 to 768, relative to the residual norm. Paper Fig. 6 already mentions it.
- **Single-block ablation**: (a) skip block b (identity), with endpoint KL(native ‖ ablated) and argmax damage (fresh run). (b) Mean swap KL when block b is replaced by each other block (cached). (c) Replacement of block b's MLP by the sharing donor's MLP (`DONOR_IMPORTANCE_BASELINE.md`; donor 5 LM1B / 3 OWT excluded, so 11 positions).
- **Depth-only heuristics**: later is better, earlier is better, closer to the middle is better.

## R1. Does any simple criterion pick the same block as commitment, and does it pick the best one?

**Hypothesis.** If commitment carries information beyond generic importance, it should hit the utility-best block where generic criteria miss.
**Protocol.** Each criterion's argmax is the nominated block. Report the utility of the nominated block minus the mean over all 12 blocks (the expected gain of a uniformly random single-block allocation). The interval resamples the 64/36 confirmation sequences (5,000 draws) with the criterion fixed.

| Criterion | LM1B pick (rank) | LM1B pick − random, pp | OWT pick (rank) | OWT pick − random, pp |
| --- | ---: | ---: | ---: | ---: |
| Commitment cohort (cached / fresh) | **6 (1) / 6 (1)** | **+2.13 [1.68, 2.58]** | **4 (1) / 4 (1)** | **+3.13 [2.87, 3.39]** |
| Adjacent argmax churn (cached / fresh) | **6 (1) / 6 (1)** | +2.13 | **4 (1) / 4 (1)** | +3.13 |
| Local reconstruction error | 1 (11) | −.46 | **4 (1)** | +3.13 |
| Donor-MLP substitution KL | 0 (9) | −.36 | 0 (6) | −.46 |
| Donor-MLP substitution argmax damage | 0 (9) | −.36 | **4 (1)** | +3.13 |
| Single-block skip KL | 1 (11) | −.46 | **4 (1)** | +3.13 |
| Single-block skip argmax damage | 1 (11) | −.46 | **4 (1)** | +3.13 |
| Mean swap KL | 0 (9) | −.36 | 0 (6) | −.46 |
| Residual update norm | 4 (5) | −.24 | 10 (12) | −.53 |
| Relative residual update | 0 (9) | −.36 | 5 (10) | −.52 |
| MLP branch output norm | 4 (5) | −.24 | 10 (12) | −.53 |
| Attention branch output norm | 11 (6) | −.28 | 10 (12) | −.53 |
| Depth: later / earlier / middle | 11 / 0 / 5 (6 / 9 / 4) | −.28 / −.36 / −.11 | 11 / 0 / 5 (9 / 6 / 10) | −.49 / −.46 / −.52 |
| Oracle (best block) | 6 | +2.13 | 4 | +3.13 |

Uniform-random allocation gains .47 pp (LM1B) and .51 pp (OWT) over the uniform-width model. The oracle gains 2.60 and 3.64. The KL utility gives the same top-1 hits for every criterion.

**Result.** Commitment and churn nominate the utility-best block in both corpora, from both the cached and the fresh trajectories. On OWT, four generic criteria nominate the same block: local reconstruction error, donor argmax damage, single-block skip KL and skip argmax damage. On LM1B every generic criterion misses. They nominate blocks 0, 1, 4, 5 or 11, which rank 4th–11th of 12 in utility, and none beats random allocation. Skip-ablation KL ranks block 6 second on LM1B (2.94 nats, behind block 1 at 5.79), so it is close but wrong at top-1.
**Interpretation.** On OWT the commitment block is also the most important block under several generic measures. Commitment adds no selection value there. On LM1B, the commitment transition (block 6) is not the most damaging block to remove, replace, or under-reconstruct, yet it is where extra width helps most. That is the one case in this data where a trajectory statistic beats generic importance.
**Supported claim.** Across the two released checkpoints, readout-transition statistics (commitment, or the simpler adjacent churn) are the only tested criteria that pick the best width allocation in both corpora. On OWT, simple ablation and reconstruction criteria do equally well.
**Limitation.** This is n = 2 decisions, one per checkpoint. The utility is a single compression recipe (channel selection + local refit, no training). Commitment cannot be separated from churn here: both nominate the same block in more than 99% of pooled resamples in which commitment does not abstain, even at n = 1 (see R3), so the result supports "the largest readout transition", not the permanent-commitment definition in particular.

## R2. Rank correlation over all twelve blocks

**Hypothesis.** A useful importance score should also order the non-selected blocks by utility.
**Protocol.** Spearman ρ between the criterion and the 12-block mean utility (11 for donor substitution). The 95% intervals resample confirmation sequences for the utility, with the criterion fixed.

| Criterion | LM1B ρ (agreement) | LM1B ρ (KL) | OWT ρ (agreement) | OWT ρ (KL) |
| --- | ---: | ---: | ---: | ---: |
| Commitment cohort (cached) | **+.70 [.32, .81]** | +.25 | **−.26 [−.38, −.03]** | −.14 |
| Commitment cohort (fresh) | +.68 | +.22 | −.24 | −.13 |
| Adjacent churn (cached) | +.46 [.27, .67] | +.22 | +.48 [.23, .69] | +.76 |
| Local reconstruction error | −.63 | −.28 | +.58 | +.80 |
| Donor-MLP substitution argmax damage | +.05 | −.05 | +.79 | +.81 |
| Single-block skip KL | +.36 | +.06 | +.57 | +.78 |
| Single-block skip argmax damage | +.27 | +.27 | +.64 | +.83 |
| Mean swap KL | −.46 | −.17 | +.69 | +.79 |
| Residual update norm | +.01 | −.47 | −.80 | −.76 |
| MLP branch output norm | +.38 | −.08 | −.81 | −.75 |
| Depth closer to middle | +.65 | **+.92** | +.10 | +.04 |
| Depth earlier | −.50 | −.15 | +.68 | +.78 |

**Result.** No criterion orders the blocks well in both corpora. Commitment cohort size correlates positively on LM1B but **negatively on OWT**. There, large cohorts also commit at the input (depth 0 → excluded), at depth 1 and at depths 11–12, while extra width at blocks 0, 10 and 11 is worthless. Only churn (+.46, +.48) and single-block skip ablation (KL +.36, +.57; argmax damage +.27, +.64) are positive in both, and skip ablation misses the top block on LM1B. On OWT, generic ablation and reconstruction criteria correlate better than commitment. Trivial depth heuristics reach ρ = +.65 to +.92 on LM1B, which shows how little the full ranking constrains on a utility this concentrated.
**Interpretation.** Commitment works as a peak detector, not as a calibrated importance score. Its use in the paper (pick the argmax) is the defensible one. A claim that cohort size measures block importance in general is not supported.
**Supported claim.** None beyond R1. This is a negative result for using commitment mass as a graded importance measure.
**Limitation.** With one dominant block and eleven near-zero utilities, ρ mainly reflects noise among the near-zero blocks. The intervals ignore criterion sampling noise.

## R3. How many calibration sequences does the selection need?

**Protocol.** Pool every archived independent full-query stream: five commitment sources with 2,656 LM1B and 944 OWT sequences, and three full-trace sources with 608 / 432 sequences for churn. Draw 20,000 subsets without replacement at each budget. Nomination rules as in `select_commitment_slot.py`. A tie or an embedding peak counts as abstention. Per-stream results with 5,000 draws are in `results/commitment_policy/selector_stability.json`, and they agree.

| Sequences | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LM1B commitment → block 6 | 83.1% | 92.1% | 98.0% | 99.86% | 99.995% | 100% |
| LM1B commitment abstains | 16.4% | 7.9% | 2.0% | 0.14% | 0.01% | 0% |
| LM1B churn → block 6 | 100% | 100% | 100% | 100% | 100% | 100% |
| OWT commitment → block 4 | 100% | 100% | 100% | 100% | 100% | 100% |
| OWT churn → block 4 | 100% | 100% | 100% | 100% | 100% | 100% |

When LM1B commitment does nominate a block at n = 1, it is block 6 in 99.5% of cases; the other nominations are blocks 8, 9 and 11. The expected utility of nominated blocks is 2.59–2.60 pp at every budget.
**Interpretation.** The selection is cheap and stable. With the eight sequences used in the paper, recovery already exceeds 99.8%. Churn is strictly more stable than permanent commitment on LM1B, because commitment often peaks at the embedding for a single sequence.
**Supported claim.** "Eight calibration sequences recover the peak location for each checkpoint" holds: 99.86% on LM1B and 100% on OWT across pooled resamples.
**Limitation.** Stability is conditional on the two released checkpoints and says nothing about training-seed variation of the generator.

## Overall implication for the commitment claim

- What holds: the block where readouts change most (commitment peak = churn peak) is the best single width allocation in both checkpoints, and it is identifiable from fewer than ten sequences.
- What does not: commitment is not uniquely informative on OWT. Skip ablation, donor argmax damage and local reconstruction error find the same block. Commitment mass is not a graded importance score (ρ < 0 on OWT). Nothing here separates permanent commitment from simple churn.
- Suggested paper wording: "the largest readout transition (located by commitment or by adjacent argmax changes) selects the best of twelve allocations in both checkpoints. On OWT, generic ablation criteria select the same block; on LM1B they do not."
- Stage B, the full-block retraining, would only matter if it could separate the transition location from inherited-weight compatibility. The OWT common-initialization null in Table 5 already shows how that comparison would be confounded.
