# Fixed OWT native-attention neighbor control

The prespecified transition exception4 beats adjacent exception5 under native attention at equal capacity. At the primary10k budget, original-token fidelity is67.264% versus58.854%, a paired gain of8.410pp [8.250,8.577]. This extends the exception-ranking result to OWT in the native-attention allocation. It is a single training-seed confirmation, not a training-seed population estimate. The separately authorized quality extension below exposes a PPL/diversity tradeoff while confirming closer preservation of the original generator.

The fixed plan is [OWT_NATIVE_ATTENTION_NEIGHBOR_PLAN.md](OWT_NATIVE_ATTENTION_NEIGHBOR_PLAN.md). The new arm uses inherited MLP5 at slot5 and donor3 at every other slot; primary4 retains inherited MLP4 at slot4. Both have all12 distinct native-initialized attention sets,115,374,418 whole-model parameters and37,830,144 trainable parameters. Both use training seed1,B2,Adam1e-4, raw hidden hints plus endpointKL with equal weights, clipping1, and frozen input/output boundaries. Primary4 was reused unchanged. Evaluation is the fixed n256,B2,noise20261117 set.

| Budget | Fidelity4 | Fidelity5 | Fidelity4−5, pp [95% interval] | KL4−5 [95% interval] | Adjusted transition selectivity, pp [95% interval] |
|---|---:|---:|---:|---:|---:|
| 3k, secondary | 63.486% | 54.424% | 9.062 [8.895,9.230] | −0.66016 [−0.66616,−0.65417] | 22.297 [21.712,22.878] |
| 10k, primary | 67.264% | 58.854% | 8.410 [8.250,8.577] | −0.58485 [−0.59017,−0.57957] | 17.861 [17.300,18.454] |

Intervals resample whole evaluation sequences and are conditional on these two fitted models. At10k the absolute KL values are0.90314 and1.48799. No favorable budget or metric was selected after evaluation.

## Token specificity and limits

At10k, ordinary-token fidelity improves8.428pp across261,461 tokens. Special-token fidelity improves1.464pp across683 tokens, so specials do not drive the result. The fixed native commitment-depth5 group has a raw25.034pp gain across71,462 ordinary tokens, versus4.573pp across26,767 tokens at adjacent depths4/6. All13 commitment-group results are retained in the machine-readable summary; depth5 accounts for about81% of the net ordinary-token gain. Other commitment groups have smaller positive gains at10k, so the effect is concentrated rather than exclusive.

Within each sequence, the primary confidence5×independent-generated-frequency4 overlap weighting yields transition and neighbor gains of22.471pp and4.610pp. It retains36.478% of transition tokens and97.389% of neighbor tokens, with a residual mean-confidence gap of−0.000562. Three and ten confidence bins give selectivity contrasts18.498pp [17.929,19.089] and17.857pp [17.272,18.463], respectively. These coarse controls and restricted overlap do not establish conditional independence, mediation, or semantic commitment.

The result supports transfer of the fixed native-commitment exception ranking across the two evaluated FMLM checkpoints and attention allocations. Location and inherited MLP source change together here; the earlier source×recipient factorial is not thereby replicated under native attention. This comparison does not establish a literal teacher clock, a new sharing architecture, universal slot optimality, or better text quality. No additional slot or horizon was searched.

## Fixed quality extension: lower PPL is paired with lower diversity

The authorized extension evaluates the same10k models without further training. Clean PPL/diversity use n256,noise20261117 with complete source-special-stripped chunks and strict EOS/padding masks. Entropy below uses the native token distribution. Original-generator preservation uses n1024 paired A20261229 samples, independent original B20261230, and the unchanged independent C20261228 bandwidth calibration. There is no held-out real OWT corpus in this comparison.

| Metric | Original | Native4 | Native5 |
|---|---:|---:|---:|
| Clean strict GPT2 PPL, n256 | 162.742 | 187.701 | 132.061 |
| Native-token unigram entropy | 5.1716 | 4.9122 | 4.6694 |
| Mean repeated-bigram fraction | 0.11926 | 0.13778 | 0.17199 |
| Corpus distinct2 | 0.33764 | 0.26581 | 0.18842 |
| Mean scorer-token length | 1016.05 | 1008.80 | 1006.07 |
| Independent-original U-MMD², n1024 | 0.00000557 | 0.02118161 | 0.04089134 |
| Independent-original MAUVE, seed25 | 0.957128 | 0.469106 | 0.121751 |
| MAUVE, seed26 | 0.962153 | 0.466642 | 0.162261 |
| MAUVE, seed27 | 0.946462 | 0.506848 | 0.192068 |

Native4 has worse PPL: its paired PPL ratio relative to5 is1.4213 [1.4098,1.4329]. Its entropy and distinct-bigram fraction are higher and repetition lower, however, and both distributional measures favor4 against the original generator. The native4-minus5 U-MMD² contrast is−0.01970973 with reference-conditional paired jackknifeSE0.00072723. The fixed primary MAUVE seed25 and both additional algorithm seeds agree in ranking; these seeds quantify algorithm variation, not confidence intervals. All default MAUVE,MAUVE_star,frontier_integral and frontier_integral_star values are retained in the JSON; settings were not tuned. Neither student is equivalent to the original generator, and original-generator preservation is not real-text distributional quality.

On this separate A sample, native4-minus5 fidelity is8.5354pp [8.4594,8.6147]. The original-vs-original baseline uses independent A/B; all A/B/C sequence-overlap counts are zero. The full1024 original-token array matches the fixed archive. The old fidelity-seed first8 native5/teacher outputs, first16 original features, and first16 cached native4 features reproduce bitwise. Native4's MMD and all MAUVE outputs are unchanged; native4 and original clean PPL/NLL/count/repetition statistics reproduce their previous audit exactly. These checks preserve the old landmark protocol instead of creating a new reference or relabeling a cache.

Job222727 completed0 in122s,0.03389GPU-hours, within its4-minute cap. The complete control plus quality extension cost720GPU-seconds,0.2000GPU-hours. Two additional CPU metric/provenance tests and the allocation tests pass; the latest full host suite ran269 tests successfully with61 Torch skips. The frozen extension is `owt_neighbor_quality_sources_v1`; raw outputs are `owt_neighbor_preservation_seed20261229`, `owt_neighbor_preservation_scores_seed20261229`, and `native_attention_owt_neighbor_10000_clean_audit.json`, all under the continuation directory. `native_attention_owt_neighbor_analysis/quality_summary.json` and `summarize_quality.py` audit and display these results.

![Quality and original-generator preservation](results/continuation_20261103/native_attention_owt_neighbor_analysis/quality_comparison.png)

## Verification and cost

The isolated implementation is `native_attention_owt_neighbor.py`; primary4 and core modules were not edited. Host tests ran260 tests successfully with58 Torch skips. The allocation then passed all three module tests, including Torch source/tie/frozen-boundary and toy checkpoint restoration tests. Real-model gates verified the declared sources/counts, zero-error B2 folded-wrapper log probabilities, and exact teacher-token coupling. The isolated deterministic-backward diagnostic gave exact8-versus3+5 weights,Adam,generator,loss and gradient-norm histories. Scientific training used the unchanged default FlashAttention backward in a fresh process. Because that backward is nondeterministic on this setup, exact serialized restoration does not imply bitwise-repeatable optimization.

The3k state was explicitly restored for the continuation to10k. Both immutable checkpoint hashes were audited, and both training-generator states equal primary4 at the corresponding budget. Evaluation arrays equal primary4 and the archived commitment-label teacher arrays exactly. Fidelity was reconstructed from saved tokens; step,capacity,source assignments,training seed and evaluation settings were checked. The same overlap population is used at both budgets.

Job222714 completed0 in527s for smoke plus training;222715 completed0 in71s for evaluation and retention. Total allocated cost was598GPU-seconds,0.1661GPU-hours, below the approved caps. The training directory uses about4.9GiB on Scratch. Ephemeral smoke checkpoints were removed by their temporary-directory context; immutable scientific checkpoints remain.

## Reproducible artifacts

All paths below are under `results/continuation_20261103/`:

- `native_attention_owt_neighbor_sources_v1/`: frozen executable sources, protocol and hashes, including actual model/config hashes.
- `native_attention_owt_neighbor_protocol.json`, `native_attention_owt_neighbor_smoke_gate.json`, `native_attention_owt_neighbor_training_gate.json`.
- `native_attention_owt_neighbor_seed1/mlp_anchor5/checkpoint_step{3000,10000}.pt`: immutable new scientific states.
- `native_attention_owt_neighbor_matched_{3000,10000}.json` and paired NPZ files: exact-input fidelity/KL comparisons.
- `native_attention_owt_neighbor_retention_{3000,10000}.json`: raw, adjusted, sensitivity and all13 commitment-group results.
- `native_attention_owt_neighbor_analysis/summarize.py`, `summary.json`, and `comparison.{pdf,png,svg}`: independent token/checkpoint audit and compact display.

![Fixed OWT neighbor comparison](results/continuation_20261103/native_attention_owt_neighbor_analysis/comparison.png)
