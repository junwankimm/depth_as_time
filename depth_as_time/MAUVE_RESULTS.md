# MAUVE from cached GPT2-large features

The official MAUVE estimator confirms a substantial held-out-real distribution gap under the current LM1B evaluation protocol. The original generator is itself far from the real-reference baseline; compressed-model fidelity to that generator must remain separate from real-text quality. Objective and head controls do not remove the gap in this sample.

## Fixed protocol

We call the unmodified `mauve-text==0.4.0` feature-input API. Official defaults include L2 feature normalization, pooled PCA retaining 90% variance, automatic buckets, five k-means restarts, 500 iterations, divergence-grid size 25 and scaling factor 5. With 1,024 samples per distribution, automatic quantization produces 102 buckets. Seed 25 was fixed as primary before scores; seeds 26/27 were also fixed beforehand to report algorithm variation, **not statistical confidence intervals**. MAUVE is higher-is-better. [Official implementation](https://raw.githubusercontent.com/krishnap25/mauve/main/src/mauve/compute_mauve.py), [MAUVE paper](https://arxiv.org/abs/2102.01454)

Cached features are float32, dimension 1,280, from GPT2-large’s final valid-token hidden state. This agrees with the official featurizer’s extraction convention. Text preprocessing is our separately fixed protocol: decode complete wrapped LM1B chunks with source specials removed, then GPT2-tokenize/truncate at 128. It is the standard estimator on these features, **not an exact reproduction of a published benchmark’s text/sample protocol**. [Official featurizer](https://raw.githubusercontent.com/krishnap25/mauve/main/src/mauve/utils.py)

Every generated comparison uses the first 1,024 rows of the frozen 2,048-chunk real reference. The disjoint second half is the real-reference baseline. The reference comes from held-out LM1B, with its preprocessing and source hashes preserved in the prior [reference manifest](results/continuation_20261103/lm1b_real_reference/preprocessing_manifest.json). Generated samples use the existing seed 20261117. Original-token arrays agree exactly across all generation manifests. Common original/30k feature arrays from the separate extraction jobs are bitwise equal.

## Real-reference results

Ranges below are min/max across the three fixed algorithm seeds, not confidence intervals. No metric settings were changed after scoring.

| Model | Primary MAUVE, seed25 | Algorithm-seed range |
| --- | ---: | ---: |
| Real second half | 0.965692 | [0.955205,0.965692] |
| Original FMLM | 0.052295 | [0.042476,0.052295] |
| Anchor6,10k | 0.006143 | [0.006143,0.006572] |
| Anchor7,10k | 0.004998 | [0.004562,0.005505] |
| Anchor6,30k | 0.008179 | [0.006940,0.008179] |
| Anchor7,30k | 0.006185 | [0.005960,0.006185] |
| Anchor6,60k | 0.006467 | [0.006467,0.008739] |
| Anchor7,60k | 0.006765 | [0.006347,0.006867] |
| Anchor6,100k | 0.009472 | [0.008315,0.010252] |
| Anchor7,100k | 0.008251 | [0.007111,0.008256] |
| Independent original, seed20261223 | 0.040233 | [0.040233,0.050892] |

The additional controls start from the same 30k base and keep their original experimental meanings:

| Additional 5k updates | Anchor6: seed25 [seed range] | Anchor7: seed25 [seed range] |
| --- | ---: | ---: |
| KL only | 0.006952 [0.006931,0.007388] | 0.006087 [0.005903,0.007202] |
| Original hinted objective | 0.007436 [0.006363,0.008791] | 0.005899 [0.005899,0.006983] |
| Head-only calibration | 0.008353 [0.007605,0.008353] | 0.005486 [0.005142,0.006287] |

The 5k continuation from 100k was also scored with unchanged settings:

| 105k checkpoint | Anchor6: real-reference seed25 [seed range] | Anchor7: real-reference seed25 [seed range] |
| --- | ---: | ---: |
| Raw | 0.007958 [0.007958,0.010586] | 0.007122 [0.007122,0.007781] |
| EMA | 0.009353 [0.008780,0.010235] | 0.007115 [0.006702,0.007115] |

EMA does not demonstrate recovery of real-reference distribution quality. Its primary anchor6 score improves over the contemporaneous raw checkpoint, but remains comparable to the 100k base with overlapping algorithm-seed ranges. These ranges are not sampling confidence intervals.

The separate **106.31M-parameter attention-sharing capacity reference** retains independent MLPs (the aggressive anchors have 59.09M parameters). Its real-reference MAUVE is .007662 [.007662,.008799] at3k, .007337 [.007337,.007920] at10k, and .011130 [.008753,.012524] at30k. This is a larger-capacity training reference, not a matched compression advantage. Even its30k result remains substantially below the original generator.

![Real-reference MAUVE](results/continuation_20261103/mauve_comparison/real_quality.png)

These controls remain far below the original generator, which is itself far below the real-half baseline. Small differences between the controls should not be presented as established quality improvements: scores are near the low end, algorithm variation sometimes changes their ordering, and this experiment does not estimate sampling uncertainty. At 60k, anchor7 scores higher at primary seed25, while the ordering varies across algorithm seeds; there is no consistent real-quality ranking across budgets. In particular, the head-only result does not demonstrate recovery of real-text distribution quality despite any PPL improvements.

FAISS emitted its standard warning that 102 centroids ideally require at least 3,978 pooled training points; this fixed comparison has 2,048. We preserved the requested default rather than choosing buckets after observing scores. The high real-half baseline is useful calibration, but does not eliminate finite-sample sensitivity. Whole chunks are the observations; no token-level uncertainty claims are made.

## Separate original-generator preservation

For this optional comparison, the reference is the original FMLM’s 1,024 cached features. Original/compressed samples use the same input noise, so the two marginal samples are paired rather than independent. An additional independent 1,024-sample original baseline uses already archived vocabulary-noise generations with actual generation seed 20261223 (the archive driver seed and directory label are 20261123). Its features reproduce the identical protocol; four full batches of the canonical original were re-extracted bitwise exactly before collecting the independent features. This comparison measures generator preservation, not real-text quality.

| Model | Anchor6: seed25 [seed range] | Anchor7: seed25 [seed range] |
| --- | ---: | ---: |
| 30k base | 0.770284 [0.683392,0.770284] | 0.337108 [0.263316,0.337108] |
| +5k KL only | 0.735197 [0.693116,0.735197] | 0.335977 [0.314087,0.335977] |
| +5k hinted | 0.744007 [0.712609,0.764730] | 0.309635 [0.309635,0.330975] |
| +5k head only | 0.705985 [0.580895,0.766889] | 0.286928 [0.274368,0.333571] |
| 60k base | 0.728062 [0.722697,0.736705] | 0.372429 [0.350009,0.372429] |
| 100k base | 0.917475 [0.905211,0.922375] | 0.561147 [0.561147,0.584079] |
| 105k raw | 0.877439 [0.875085,0.885928] | 0.672729 [0.541679,0.672729] |
| 105k EMA | 0.908287 [0.876070,0.908287] | 0.675192 [0.586436,0.675192] |

The larger attention-sharing reference scores **.706883 [.690590,.759865]**, **.844696 [.844696,.898699]**, and **.924217 [.924217,.953151]** against the original at3k/10k/30k. Its30k score approaches the independent-original reference and is comparable in scale to aggressive anchor6 at100k, with substantially more parameters. Preservation improves without closing the original-to-real distribution gap.

The independent original-versus-original reference is **0.964764 [0.964764,0.972240]**. Anchor6 at 100k approaches but remains below this single reference; this is not an equivalence test or a sampling confidence bound. The independent baseline and paired compressed comparisons have different cross-sample dependence. Anchor6 preserves the original feature distribution better throughout these comparisons. This corroborates the preservation direction of the existing RBF-MMD diagnostic while supplying a separate standard metric. It does not convert preservation into real-text quality. [Preservation figure](results/continuation_20261103/mauve_comparison/generator_preservation.pdf)

## Verification and reuse

The CPU-only implementation validates metadata, token hashes, feature dimensions/lengths/finiteness, real preprocessing hashes, generation-manifest hashes and equality of original tokens. All 154 CPU tests passed, with 24 Torch-dependent skips; the official MAUVE API identity/separation test ran successfully. The initial MAUVE scoring used no GPU. Scoring took approximately 19 seconds for the initial block and 57 seconds for the objective/head block, with one CPU thread.

The independent-original extension used job 222524: one GPU for 45 seconds total (0.0125 GPU-hours), including 9.69 seconds for model loading, reproduction and extraction. The 32-sequence reproduction gate had exactly zero feature error and identical token lengths. It generated no new text. Three new CPU tests exercise actual-seed provenance and rejection of tiny feature drift, changed lengths and nonfinite arrays.

Libraries are isolated in Scratch `tools/mauve_lib`, paired with NumPy/SciPy in `tools/analysislib`. Missing small dependencies `cloudpickle` and `narwhals` were installed only there. Main training environments were untouched. Each output records package versions, exact implementation/source hashes, frozen runner source, sample metadata and all seeds. Raw results also retain MAUVE*, both frontier integrals, histograms and divergence curves; the reported primary metric was not selected from those outputs after scoring.

- [Reusable evaluator](evaluate_cached_mauve.py), [tests](tests/test_cached_mauve.py)
- [Initial raw results](results/continuation_20261103/mauve_seed20261117/summary.json)
- [Objective/head raw results and preservation](results/continuation_20261103/mauve_objective_controls_seed20261117/summary.json)
- [60k raw results and preservation](results/continuation_20261103/mauve_native_60000/summary.json)
- [100k raw results and preservation](results/continuation_20261103/mauve_native_100000/summary.json)
- [Larger attention-sharing capacity reference](results/continuation_20261103/mauve_attention_capacity/summary.json)
- [105k raw/EMA scores](results/continuation_20261103/mauve_ema_105000/summary.json)
- [Independent-original MAUVE](results/continuation_20261103/mauve_original_independent_seed20261223/summary.json), [feature provenance and exact reproduction](results/continuation_20261103/original_independent_features_seed20261223/summary.json), [runner](probe_original_baseline.py)
- [Derived display summary](results/continuation_20261103/mauve_comparison/display_summary.json), [renderer](results/continuation_20261103/mauve_comparison/render.py)

Run from the repository root with a new output directory for each additional feature-cache summary:

```bash
PYTHONPATH=/ddn/scratch/nyu/awg4562/tools/mauve_lib:/ddn/scratch/nyu/awg4562/tools/analysislib:$PWD \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m depth_as_time.evaluate_cached_mauve \
  --preservation depth_as_time/results/continuation_20261103/objective_control_feature_distribution/summary.json \
  --reference-cache depth_as_time/results/continuation_20261103/real_reference_mmd/reference_features.npz \
  --reference-summary depth_as_time/results/continuation_20261103/real_reference_mmd/summary.json \
  --generator-preservation --out NEW_OUTPUT_DIRECTORY
```
