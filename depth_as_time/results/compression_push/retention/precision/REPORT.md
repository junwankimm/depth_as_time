# Does transition precision rescue the same commitment group?

Giving the transition MLP higher precision improves overall fidelity on both datasets. On LM1B all 13 original commitment-depth groups gain, including a larger point gain at depth 6 than at the transition output depth 7. OWT gains are smaller, with negative point estimates at depths 9 and 11. On both datasets the transition-versus-adjacent differential is unresolved by the unadjusted, historical frequency-adjusted, and exact-target analyses. Whole-sequence intervals admit effects in both directions. Precision placement transfers across these two checkpoints, while the selective token pattern seen in some learned-sharing comparisons has no clear replication here.

Both generators use native, unshared attention and MLP weights. Both precision variants use Q4 matrix weights throughout except for the Q8 up- and down-projection matrices of one native MLP. That single MLP is at the native transition (LM1B block 6, OWT block 4) or immediately after it. Each pair has identical packed size. The evaluation compares the variants on the same Gaussian inputs, using the original uncompressed CPU model as the target. All 16,384 LM1B and 24,576 OWT archived original tokens reproduced exactly from seeds 60401 and 60402. A separate forward through the repository’s native DIT blocks and output head reproduced every commitment label and confidence bitwise on the first sequence of each dataset.

A rescue counts when the transition-Q8 model recovers the original token and the neighbor-Q8 model misses it. A loss counts the reverse. The commitment depth is the first output depth at which the original model’s final token remains the argmax at every subsequent depth. Depth 0 reads the input embedding. The native transition output depths are 7 for LM1B and 5 for OWT.

| Non-special commitment population (except overall row) | LM1B rescues / losses | LM1B gain in pp [95% CI] | OWT rescues / losses | OWT gain in pp [95% CI] |
|---|---:|---:|---:|---:|
| All positions, including specials | 4,010 / 671 | +20.38 [+19.42, +21.28] | 995 / 819 | +0.72 [+0.37, +1.05] |
| Transition output depth | 1,143 / 149 | +26.56 [+24.72, +28.26] | 318 / 233 | +1.27 [+0.50, +2.01] |
| Pooled adjacent output depths | 401 / 49 | +24.81 [+21.90, +27.62] | 127 / 107 | +0.77 [-0.12, +1.70] |

The contrast below subtracts the adjacent-depth gain from the transition-depth gain. A positive contrast means the precision intervention benefits transition-committing tokens more. Matching gives both groups the smaller count in every supported cell. Confidence quintiles use the original final softmax probability. Frequency uses a separate original-generator sample and the historical 0, 1–2, 3–10, and >10 count bins. Coverage is the equalized mass divided by all transition-group and adjacent-group tokens, respectively.

| Matching | LM1B contrast in pp [95% CI] | LM1B coverage T / adjacent | OWT contrast in pp [95% CI] | OWT coverage T / adjacent |
|---|---:|---:|---:|---:|
| Unadjusted | +1.75 [-1.40, +4.88] | 100% / 100% | +0.49 [-0.67, +1.60] | 100% / 100% |
| Frequency × confidence within sequence | +3.37 [-0.26, +7.01] | 30.7% / 81.0% | +0.20 [-1.05, +1.45] | 37.5% / 97.4% |
| Exact original token ID × confidence, pooled | -1.35 [-5.87, +3.16] | 21.7% / 57.2% | +0.87 [-1.28, +3.03] | 22.7% / 59.1% |
| Exact original token ID × confidence within sequence | +1.79 [-14.56, +18.13] | 1.5% / 3.9% | +1.57 [-2.09, +5.22] | 7.4% / 19.1% |

### All native output depths

| Depth | LM1B positions | LM1B rescued / lost | LM1B gain in pp [95% CI] | OWT positions | OWT rescued / lost | OWT gain in pp [95% CI] |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2,923 | 361 / 61 | +10.26 [+9.09, +11.49] | 3,123 | 45 / 36 | +0.29 [-0.45, +0.97] |
| 1 | 297 | 50 / 7 | +14.48 [+10.03, +18.80] | 1,768 | 24 / 16 | +0.45 [-0.34, +1.32] |
| 2 | 172 | 27 / 5 | +12.79 [+7.06, +18.35] | 761 | 18 / 18 | +0.00 [-1.47, +1.49] |
| 3 | 211 | 56 / 4 | +24.64 [+18.69, +30.77] | 1,081 | 23 / 10 | +1.20 [+0.18, +2.29] |
| 4 | 207 | 48 / 4 | +21.26 [+15.50, +27.10] | 824 | 26 / 18 | +0.97 [-0.51, +2.57] |
| 5 | 279 | 76 / 3 | +26.16 [+20.88, +31.62] | 6,704 | 318 / 233 | +1.27 [+0.50, +2.01] |
| 6 | 276 | 95 / 5 | +32.61 [+26.72, +38.55] | 1,757 | 101 / 89 | +0.68 [-0.45, +1.84] |
| 7 | 3,743 | 1143 / 149 | +26.56 [+24.72, +28.26] | 956 | 53 / 36 | +1.78 [+0.11, +3.50] |
| 8 | 1,143 | 306 / 44 | +22.92 [+19.66, +26.27] | 893 | 59 / 47 | +1.34 [-0.65, +3.38] |
| 9 | 1,710 | 495 / 100 | +23.10 [+20.76, +25.44] | 1,168 | 57 / 60 | -0.26 [-1.48, +1.01] |
| 10 | 1,331 | 457 / 78 | +28.47 [+25.51, +31.34] | 1,300 | 76 / 60 | +1.23 [-0.56, +2.98] |
| 11 | 1,356 | 395 / 94 | +22.20 [+19.15, +25.23] | 1,939 | 98 / 103 | -0.26 [-2.05, +1.45] |
| 12 | 1,831 | 420 / 89 | +18.08 [+15.47, +20.63] | 2,239 | 96 / 93 | +0.13 [-1.35, +1.79] |

Unadjusted intervals resample whole sequences within each evaluation-noise seed (4,000 replicates). Matched intervals use whole-sequence delete-one jackknife standard errors, recomputing the overlapping weights and applying the normal approximation. All intervals condition on these fitted checkpoints and fixed confidence bins. The JSON also provides whole-sequence percentile bootstrap intervals for the quintile adjustments, refitting the overlap weights in every resample. The OWT experiment has only 24 sequences. Rare groups and strata with little common support have limited precision. The exact-ID analysis compares positions whose original targets match, which changes the overlap population. The results describe a precision intervention on two frozen checkpoints and an original-generator fidelity endpoint.

The per-dataset JSON includes all depth counts, directions by input seed, each Q8 variant’s rescues and losses against uniform Q4, confidence balance, raw uncertainty, and sensitivity to one or ten confidence bins. The NPZ files preserve each original target ID, native permanent commitment depth, and final confidence. The inputs, teacher and analysis source hashes accompany the results. [LM1B](LM1B_results.json) · [OWT](OWT_results.json)

Run from the repository root with the project CPU Torch environment. Set PYTHONPATH to the repository root. Run collect.py and summarize.py once each per dataset, then run render.py.
