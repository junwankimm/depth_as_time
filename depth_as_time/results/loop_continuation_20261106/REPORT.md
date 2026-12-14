# Longer recurrence: two fixed evaluation samples

Same trained checkpoints, two independent fixed noise sets; not independent training seeds. MAUVE ranges are algorithm-seed variation25/26/27, not confidence intervals. MMD contrasts condition on the frozen real2048 reference. Legacy original keys in distribution artifacts denote the common FMLM2 target.

All models use one outer step except the FMLM2 target. The extra traversal repeats blocks2–5; native6/11 remain single. r0/r2 use the same weights trained at r1. All adapted arms continue the same2000-update parents to10000 with Adam and paired RNG preserved. Fast-gate changes only the scalar LR from1e-5 to1e-3 after the predeclared diagnostic qualified.

| Model | Calls | PPL primary / fresh | Real MAUVE seed25 primary / fresh | Real MMD primary / fresh | Speedup vs FMLM2 primary / fresh |
| --- | ---: | ---: | ---: | ---: | ---: |
| original_1step | 12 | 206.78 / 207.46 | 0.04620 / 0.04469 | 0.07518 / 0.07270 | 2.03x / 2.00x |
| trained_base | 12 | 206.27 / 206.59 | 0.04237 / 0.05906 | 0.07216 / 0.07148 | 2.06x / 2.06x |
| pre_r0 | 12 | 208.53 / 208.54 | 0.04253 / 0.06052 | 0.07272 / 0.07143 | 2.04x / 2.05x |
| pre_r1 | 16 | 206.34 / 206.73 | 0.04555 / 0.06438 | 0.07261 / 0.07125 | 1.61x / 1.63x |
| pre_r2 | 20 | 204.18 / 204.43 | 0.05328 / 0.05296 | 0.07276 / 0.07147 | 1.34x / 1.33x |
| pre_fast_r0 | 12 | 211.17 / 210.93 | 0.04430 / 0.06226 | 0.07306 / 0.07136 | 2.04x / 2.09x |
| pre_fast_r1 | 16 | 206.10 / 206.59 | 0.03796 / 0.05135 | 0.07281 / 0.07133 | 1.64x / 1.63x |
| pre_fast_r2 | 20 | 201.16 / 201.55 | 0.04883 / 0.05685 | 0.07238 / 0.07127 | 1.33x / 1.34x |
| original_2step | 24 | 187.53 / 186.91 | 0.11935 / 0.11159 | 0.05471 / 0.05429 | 1.00x / 1.00x |

## Fixed contrasts

| Sample | Contrast | PPL ratio [paired95% interval] | Repeated-bigram difference, percentage points | Real MMD difference [reference-conditional interval] |
| --- | --- | ---: | ---: | ---: |
| primary | pre_fast_r2_minus_pre_fast_r1 | 0.97602 [0.97203, 0.98010] | +0.0767 | -0.000431 [-0.001366, +0.000504] |
| primary | pre_fast_r2_minus_trained_base | 0.97521 [0.97106, 0.97922] | +0.0786 | +0.000220 [-0.000772, +0.001212] |
| primary | pre_fast_r2_minus_original_1step | 0.97278 [0.96727, 0.97821] | +0.1096 | -0.002799 [-0.004129, -0.001468] |
| confirmation | pre_fast_r2_minus_pre_fast_r1 | 0.97559 [0.97185, 0.97952] | +0.0714 | -0.000056 [-0.000806, +0.000693] |
| confirmation | pre_fast_r2_minus_trained_base | 0.97561 [0.97152, 0.97968] | +0.0736 | -0.000206 [-0.001115, +0.000703] |
| confirmation | pre_fast_r2_minus_original_1step | 0.97153 [0.96610, 0.97708] | +0.0503 | -0.001431 [-0.002549, -0.000313] |

[Full rows, all algorithm seeds, paired contrasts and source hashes](comparison.json).

Latency is eager B8,L128 generation from fresh Gaussian through argmax, synchronized and randomized within each allocation. Training exposure is matched in updates, not FLOPs. Feature distances and PPL do not prove reproduction of teacher time. No additional layer locations, repeat counts, gates, checkpoints or metric settings were selected after these confirmations.
