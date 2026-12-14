# Native-attention control against fixed donor-KL importance

The preidentified transition exception6 outperforms the single prespecified largest-frozen-KL exception0 under native attention, at equal capacity and matched training. This rejects that particular ordinary-importance selection rule in the improved allocation regime; it does not establish superiority over every importance heuristic, intrinsic slot necessity, or a semantic/teacher-clock mechanism.

Slot0 was chosen by the earlier frozen donor5 MLP replacement experiment, which retained native attention and ranked mean endpointKL. No new ranking or slot search was performed. This control was released only after the native-attention6-versus7 result showed both a fidelity advantage and positive adjusted transition selectivity. Both controls use all12 native attention sets, one inherited native MLP at its own slot, donor5 at the remaining11 MLP applications,85,040,186 parameters and37,830,144 trainable parameters. Seed1, B8, Adam1e-4, raw hidden hints1 plus endpointKL1, frozen boundaries, and the default backward kernel are unchanged.

## Matched fidelity and selective retention

All differences are exception6 minus exception0 on n256, evaluation noise20261117, B8. The10k comparison is primary;3k is secondary. Intervals are paired whole-sequence bootstrap intervals conditional on these trained checkpoints.

| Updates | Fidelity6 / fidelity0 | Fidelity gain (pp) | KL6 / KL0 | KL difference | Adjusted transition contrast (pp) |
|---|---:|---:|---:|---:|---:|
| 3k | 67.929 /54.340% | 13.589 [13.086,14.105] | .9775 /1.9116 | −.9341 [−.9515,−.9170] | 20.183 [17.782,22.678] |
| **10k** | **71.872 /58.914%** | **12.958 [12.436,13.464]** | **.7864 /1.6219** | **−.8355 [−.8520,−.8192]** | **10.270 [7.970,12.540]** |

The fixed retention comparison is native permanent-commit output depth7 versus neighboring depths6/8. At10k the unadjusted gains are36.35pp versus17.23pp. Within-sequence confidence5×independent generated-frequency4 overlap adjustment gives27.18pp versus16.91pp. The3/10-confidence-bin sensitivity contrasts remain10.64/10.28pp. Adjustment retains31.58% of transition tokens and82.14% of neighbor tokens, with residual mean confidence difference.001588. These are coarse, restricted-overlap descriptive contrasts, not complete conditional control or mediation. All13 commitment groups remain in the raw retention artifacts.

## Quality: lower scorer perplexity does not reverse the distributional result

On the same n256 chunks, exception0 has lower source-clean GPT2-large PPL:177.58 versus241.01 for exception6. It also has lower mean sequence entropy3.8818 versus4.0460, more repeated bigrams.03623 versus.02537, and lower corpus distinct2 .35347 versus.48023. These diagnostics do not support calling lower PPL alone a quality improvement.

The separately authorized n1024 evaluation uses the same A noise20261117; its first256 original and compressed token arrays reproduce the earlier evaluation bitwise. GPT2-large float32 last-valid-token features retain the fixed source-clean128-token protocol. All candidates compare against the same independent original B, actual generation seed20261223, and the same independent C bandwidth calibration seed20261111. Bandwidth558.0770202947108 is unchanged.

| Native MLP exception,10k | Independent-original U-MMD² ↓ | Independent-original MAUVE25 ↑ | Real-reference U-MMD² ↓ | Real-reference MAUVE25 ↑ |
|---|---:|---:|---:|---:|
| **6, transition** | **.010736** | **.811716** | **.126036** | **.010306** |
| 7, neighbor | .026938 | .395717 | .154011 | .006651 |
| 0, fixed importance | .033343 | .316257 | .162403 | .007015 |
| Original A | −.000127 | .943130 | .072875 | .052295 |

Exception6 minus0 independent-original MMD difference is−.0226071, reference-conditional paired jackknife SE.0007469. Its real-reference difference is−.0363667, SE.0014696. These SEs hold the reference and calibration fixed, and do not include training-seed or reference-resampling uncertainty.

Independent-original MAUVE across fixed clustering seeds25/26/27 is .8117/.7982/.8485 for6 and .3163/.3263/.2825 for0. Real-reference MAUVE is .01031/.01122/.01205 for6 and .00702/.00744/.00674 for0. Seed25 remains primary; these ranges describe algorithm variation, not confidence intervals. The real-reference ordering of0 versus7 is not stable across clustering seeds. Exception6 is better on these fixed distributional metrics but still worse than the original generator; no quality-equivalence claim follows.

## Verification, cost, and artifacts

All four dedicated container tests passed. Actual-model8 versus3+5 training reproduced weights, Adam, generator state and losses exactly. Native attention/source assignments, distinct trainable objects, frozen boundaries, counts and folded wrapper gates passed. Saved training-generator states match primary6 at both3k and10k. Immutable checkpoint hashes are recorded. Evaluation checks exact original arrays, reconstructed fidelity, equal capacity and fixed commitment population. Feature cache hashes and the n256 generation prefix pass; independent-reference6/7 points and every MAUVE output reproduce the existing landmark artifacts exactly.

Jobs222589/222590/222591/222594 completed0 in1m21s/9m04s/1m40s/1m06s, respectively:13m11s total one-GPU walltime,0.2197GPU-hours. MAUVE ran on CPU. No core, primary, or neighbor implementation was modified.

- [Fixed protocol](results/continuation_20261103/native_attention_importance_protocol.json).
- [Fidelity/retention summary](results/continuation_20261103/native_attention_importance_analysis/summary.json), [figure](results/continuation_20261103/native_attention_importance_analysis/importance_control.pdf).
- [Distribution summary and gates](results/continuation_20261103/native_attention_importance_analysis/distribution_summary.json), [distribution figure](results/continuation_20261103/native_attention_importance_analysis/distribution_comparison.pdf).
- [Independent-original scores](results/continuation_20261103/native_attention_importance_independent_reference/summary.json), [real-reference MMD](results/continuation_20261103/native_attention_importance_real_reference/summary.json), [real-reference MAUVE](results/continuation_20261103/mauve_native_attention_importance/summary.json).
- Frozen executable code: `results/continuation_20261103/native_attention_importance_sources_v1`; feature extension: `native_attention_importance_feature_sources_v1`.
- Raw paired outputs: `native_attention_importance_matched_{3000,10000}.json`, matching token NPZs, clean-audit JSONs, and `native_attention_importance_retention_{3000,10000}.json` in the continuation result root.
