# Frozen-native token selectivity

This experiment asks whether the component-selective retention pattern exists before shared-model training and layerwise hints. It was specified before execution in the agent task and [novelty audit](NOVELTY_AUDIT.md). It uses the existing original FMLM checkpoints, not compressed checkpoints; no weights are trained.

At the already selected neighboring recipients, swap only MLP or attention projection weights: LM1B 6←7 and 7←6; OWT 4←5 and 5←4. Keep recipient normalization, modulation and the complete remaining native stack. Evaluate raw substitutions and an explicitly oracle variant that matches the original **whole-block residual-update norm per token**. This is not component-only norm matching. Self substitutions bypass rescaling and serve as exact controls.

The primary signed token damage is candidate NLL minus original NLL for the **original final argmax**, without clipping improvements. Let Δ be `(MLP damage − attention damage at transition recipient) − (MLP damage − attention damage at neighboring recipient)`. Report Δ for original transition-commit tokens minus Δ for adjacent commitment depths, using the existing within-sequence confidence-quintile × independent generated-frequency overlap weights. Original commitment/confidence, source-special exclusion and comparison groups remain fixed across every intervention. The secondary metric replaces NLL damage with original-token loss.

## Results

Fresh noise seed 20261127; batch 2; LM1B 64 sequences × 128 tokens, OWT 32 × 1,024. Intervals resample whole sequences 5,000 times, conditional on the checkpoint, calibration and fixed bins. They do not capture variation over model training runs.

| Dataset / intervention | Primary matched NLL contrast, nats | Secondary matched token-loss contrast, pp |
| --- | ---: | ---: |
| LM1B raw | **0.889** [0.569,1.209] | −4.35 [−10.16,1.45] |
| LM1B oracle norm matched | **2.328** [2.021,2.651] | **31.36** [25.11,37.33] |
| OWT raw | **2.367** [2.235,2.501] | **25.47** [23.39,27.62] |
| OWT oracle norm matched | **2.909** [2.803,3.013] | **36.85** [34.28,39.43] |

![Frozen-native contrasts](results/continuation_20261103/native_selectivity_seed20261127/contrasts.png)

The overlap-weight mass covers 30.9% of LM1B transition tokens and 83.7% of its neighboring-depth tokens; OWT covers 36.0%/96.7%. Residual signed mean-confidence differences are −.00160 and −.000343. Coarse matching and incomplete overlap remain limitations. The primary *unadjusted* contrasts are also positive: LM1B 0.947/2.699 nats and OWT 2.478/3.200 nats for raw/norm-matched interventions.

The NLL result supports pre-existing endpoint-functional selectivity: transition-commit tokens are unusually sensitive to the transition MLP relative to attention and the adjacent recipient. Compression hints cannot cause this frozen-native measurement. It does **not** rule out native weight co-adaptation, final-readout alignment, or other forms of component importance; nor does it show semantic mediation or teacher-time replay. Raw LM1B token retention does not reproduce the positive selectivity contrast, so a claim that every damage measure agrees would be false. The oracle norm intervention changes the operation and must remain separate from raw substitution.

## Verification and artifacts

Job 222498 completed with exit 0 in 97 seconds on one GB200: 0.0269 GPU-hours, under a five-minute cap. All 150 container tests passed, including new signed-damage, contrast-polarity, hand-derived overlap, recipient-normalization/restoration and Torch functional checks. Both datasets first passed two-sequence smoke checks. Every maximum absolute and per-token L2 error for final native readout, recipient input and self-substitution log probabilities/block output is exactly 0; post-intervention model restoration is exact. Prefix-token count is 0. No substituted zero update required an impossible nonzero norm match.

The renderer independently verifies saved signed-loss/retention formulas, self arrays, the four-cell contrast, finiteness and source hashes. Maximum relative oracle norm errors are 8.10e−7 for LM1B and 2.37e−7 for OWT; norm matching is finite-precision arithmetic, not claimed bitwise exact.

- [LM1B raw summary](results/continuation_20261103/native_selectivity_seed20261127/lm1b.json), [token arrays](results/continuation_20261103/native_selectivity_seed20261127/lm1b.npz)
- [OWT raw summary](results/continuation_20261103/native_selectivity_seed20261127/owt.json), [token arrays](results/continuation_20261103/native_selectivity_seed20261127/owt.npz)
- [Derived display and verification](results/continuation_20261103/native_selectivity_seed20261127/display_summary.json), [PDF figure](results/continuation_20261103/native_selectivity_seed20261127/contrasts.pdf), [CPU renderer](results/continuation_20261103/native_selectivity_seed20261127/render_summary.py)
- [Executed source hashes](results/continuation_20261103/native_selectivity_sources_v1/SOURCE_SHA256.json), [probe](probe_native_selectivity.py), [tests](tests/test_native_selectivity.py)

Frequency calibration uses the pre-existing independent LM1B `share_pilot_seed0/all/initial.npz` and OWT `owt_pilot_seed0/anchor3/initial.npz`; their exact hashes are in each raw summary. The probe records checkpoint path/config hash and weight-file size/mtime, rather than claiming that checkpoint weights were hashed.


A secondary CPU-only sensitivity analysis replaces generated-frequency calibration with the first256 independent real LM1B chunks (32768 source-token positions; see exposure correction below), leaving every intervention and group unchanged. Matched NLL contrasts remain+.941 [+.609,+1.277] nats raw and+2.517 [+2.193,+2.840] norm matched. Raw retention remains inconclusive (−5.30pp [−11.01,+.36]); norm-matched retention is+33.74pp [27.43,39.71]. This is a frequency-source sensitivity check, not a new primary analysis or semantic annotation. [Derived results](results/continuation_20261103/native_selectivity_seed20261127/lm1b_real_frequency_sensitivity.json).


Exposure correction: the original generated calibration is128×128, not256×128. The earlier256-real-chunk sensitivity above remains archived but was incorrectly labeled equal exposure. Repeating with exactly128 real chunks gives raw NLL+.872 [.548,1.205] and norm-matched NLL+2.038 [1.708,2.375]. Raw retention is−2.48pp [−7.82,+3.05], still inconclusive; norm-matched retention is+29.06pp [22.57,35.55]. Array shapes and hashes are recorded in the [corrected equal-exposure result](results/continuation_20261103/native_selectivity_seed20261127/lm1b_real_frequency_matched_exposure.json).
