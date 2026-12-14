# Same-model horizon calibration does not establish a full depth clock

**Completed normalization/regularization audit:** adding an exact duplicate of the answer improved the original jointly regularized ridge fit. The historical nested gains below therefore cannot by themselves establish predictivity outside the baseline span. A corrected probe now freezes the baseline prediction and fits a train-only, FP64-SVD-orthogonalized residual correction, with a validation option to add nothing. Actual duplicate-answer, duplicate-input and normalized final-hidden controls all give exactly zero gain. Raw-source early-query gains remain .067289 for LM1B and .085989 for OWT; normalized sensitivities remain .053970/.084163. These are held-out linear improvements beyond the numerically resolved same-position baseline span, not conditional mutual information or all-context sufficiency. [Corrected protocol and complete results](CONDITIONAL_RESIDUAL_RESULTS.md) supersede the historical nested fits for that interpretation.

Using the same FMLM checkpoint for both the one-step computation and the shorter-horizon ruler removes the separate-FLM-checkpoint/hidden-basis concern. The corrected test finds intermediate linear predictivity of early-horizon targets beyond an answer-plus-input baseline. It does **not** recover a clear traversal of the full query horizon in either LM1B or OWT. A separately qualified actual diagonal trajectory for LM1B likewise shows an initial-query gain but at most .002032 added test R² at any later sampled query; later baseline R² .159–.305 leaves ample headroom.

This is a **self-query-horizon** instrument. Its target is the final normalized hidden from `D(z;0,tau)`, an interval-denoiser query, rather than the flowed state or a state on the original FLM trajectory. Tau zero is a diagonal denoiser query. Tau one is exactly the one-step answer and was excluded from substantive horizon selection before outcomes. Tau and physical LUT time are both saved. [Frozen protocol](SELF_HORIZON_PROTOCOL.md)

## Prespecified test

Each dataset uses fresh seed 20261211, 128 complete sequences at its native length (LM1B 128; OWT 1,024), batch two, and 64 evenly spaced positions. Whole-sequence train/validation/test sizes are 80/24/24. The nine fixed queries are tau=0,.125,...,1, with both time arguments explicitly supplied.

The baseline B concatenates the final normalized answer and h0. Each layer adds its hidden to B; a matched control adds a whole hidden sequence deranged separately within each split. Blocks are centered by training-only position means and scaled by training RMS. All fits use the existing full-dimensional float64 ridge, six fixed regularizers, validation-only regularizer selection, and untouched test sequences. Each layer's selected horizon maximizes validation improvement over B among the eight nonterminal targets. All targets and layers remain visible; no monotonic curve is imposed.

The full h0 tensor is the model's input bottleneck, but these regressions use h0 at the same sampled token position. They do not condition on every input position; extra predictivity may reflect contextual processing. Comparisons to shuffled controls are supplementary: their added features can hurt generalization, so superiority to shuffle alone does not demonstrate information beyond B.

## Results

| Dataset | Validation-selected nonterminal horizons | Largest observed added test R² |
| --- | --- | --- |
| LM1B | tau0 at depths0–8; .125 at9–11; .25 at12 | depth4, tau0: **.05504**, pointwise sequence range [.05269,.05740] |
| OWT | tau0 at depths2–12; depths0/1 select late targets with negligible or negative increments | depth5, tau0: **.12943**, pointwise sequence range [.12122,.13529] |

These maxima summarize the fixed-grid results; they were not separately selected and confirmed on another test set. The ranges are sequence-bootstrap percentiles for their fixed rows, conditional on fitted probes, the split and test SST reference mean. They do not adjust for searching across layers. There are only 24 test sequences per dataset.

LM1B's input-duplicate depth0 control has Delta R² .000087 with range [-.000390,.000526], consistent with no increment. Its largest increments concern the diagonal noise-end query, not successively later horizons. Some later OWT rows are imprecise: depth8/tau0 is .04877 [-.03603,.08305]; depth12/tau0 is -.00840 [-.06678,.01337]. Negative values are retained.

![All conditional curves and calibrated ruler crossprediction](results/continuation_20261103/self_horizon_comparison/conditional_horizons.png)

The answer-plus-input baseline already predicts later horizons well: R² at tau .75/.875 is **.9628/.9693** for LM1B and **.9457/.9823** for OWT. Later targets therefore have much less remaining variance for hidden features to explain. Selecting the largest increment partly reflects this unequal headroom; the selected-time plot is not a calibrated clock by itself.

Known-query targets also predict neighboring targets extremely well through the same ridge procedure. Examples are LM1B tau .75↔.875 at approximately .9976 and OWT .625↔.75 at approximately .9934. Their diagonal self-recovery is an algebraic control, not independent clock validation. The full crossprediction and direct-similarity matrices expose this ambiguity.

![Baseline headroom and native target similarity](results/continuation_20261103/self_horizon_comparison/ruler_controls.png)

The historical fits support an early-target prediction pattern; the corrected residual analysis linked above is needed to establish predictivity beyond the specified baseline span. These results do not establish original-teacher replay, internal ODE integration, semantic progress, or causality conditional on all input. They also do not show that *no possible representation of time exists*: the conclusion concerns this calibrated, linear, final-hidden self-horizon instrument. A separate teacher-model basis mismatch is insufficient to explain away the absence of a clear full-horizon progression here.

## Verification and artifacts

Jobs 222530/222531 completed with exit zero in 78/79 seconds, totaling **0.0436 GPU-hours**. Each first ran an actual n2 collection smoke and an independent closed-form ridge fixture. The ridge R² agreed with the independent NumPy solve exactly. Full n128 collection took 7.89/8.68 seconds. All first-batch native-wrapper checks across nine horizons, repeated tau-one hidden checks across all sequences, and shared-input embedding checks had maximum absolute error zero. The native tau-one arrays are bitwise identical to the saved answer.

Feature arrays were saved and hashed before fitting, approximately 0.58 GB per dataset. Every source fit was saved atomically. The CPU renderer verified array hashes/shapes/finiteness, sequence splits, gates, all reported R² values from per-sequence errors, and the conditional summaries including bootstrap ranges. Three synthetic tests verify nested controls and split isolation, validation selection with endpoint exclusion, and genuine added linear signal versus shuffled capacity; all passed before submission. The archived worker also ran the existing calibration regressions.

- [Implementation](probe_self_horizon.py), [tests](tests/test_self_horizon.py), [frozen source manifest](results/continuation_20261103/self_horizon_sources_v1/source_manifest.json)
- [LM1B raw result](results/continuation_20261103/self_horizon_seed20261211/lm1b/n128/summary.json), [feature manifest](results/continuation_20261103/self_horizon_seed20261211/lm1b/n128/features/manifest.json)
- [OWT raw result](results/continuation_20261103/self_horizon_seed20261211/owt/n128/summary.json), [feature manifest](results/continuation_20261103/self_horizon_seed20261211/owt/n128/features/manifest.json)
- [Auditor/renderer](results/continuation_20261103/self_horizon_comparison/render.py), [derived display summary](results/continuation_20261103/self_horizon_comparison/display_summary.json)


## Unequal-headroom sensitivity on the same fitted probes

A secondary CPU analysis measures the fraction of baseline residual error removed: `1 − SSE_augmented / SSE_baseline = Delta R² / (1 − R²_baseline)`. This addresses the concern that late horizons have little unexplained variance and therefore cannot produce large absolute Delta R². Fits, regularizers, splits and features are unchanged; horizon selection again uses validation scores only and excludes the exact tau1 answer identity. No negative scores are clipped.

The pattern remains early: LM1B selects tau0 throughdepth8, .125 atdepth9, and.25 atdepths10–12. OWT selects tau0 atdepths1–12; depth0's late selection has a negligible negative gain. The largest fixed-row residual reductions are17.91% [16.41,19.09] for LM1B depth4/tau0 and24.12% [22.53,25.39] for OWT depth5/tau0. Intervals resample the24 test sequences and condition on the fitted probes and selected row. Normalizing the available headroom therefore does not reveal a full advancing self-horizon clock. This remains a linear nested prediction diagnostic, not causal information conditional on the entire input.

[Complete derived curves and source hashes](results/continuation_20261103/self_horizon_headroom_sensitivity.json), [implementation and algebra checks](summarize_self_horizon_headroom.py). The distinct same-model diagonal-flow reference, including discretization stability, is examined in [DIAGONAL_ROLLOUT_RESULTS.md](DIAGONAL_ROLLOUT_RESULTS.md).


## Source normalization and the duplicate-answer control

Job222549 reuses every cached sample and target, normalizing only added hidden layers1–12 with the actual checkpoint output LayerNorm. Rawh0 and the original normalized answer remain the baseline. Full endpoint-to-answer equality is **bitwise exact** in both datasets. No model rollout or fit-dependent transform is introduced.

Nevertheless the exact duplicate answer atdepth12 improves the original nested-ridge selected score by.00769 LM1B and.02110 OWT. Adding a duplicate changes the relative regularization of feature blocks; therefore such gains cannot by themselves be interpreted as new information. The earlier duplicate-input control was insufficient to detect this particular effect.

A secondary finite-control audit chooses the strongest of B, B+duplicateh0 and B+duplicateanswer **on validation data per target**, using the already saved fits. Early positive improvements persist: normalized LM1B depth4/tau0 gives.06452 and OWT depth5/tau0 gives.10874 above this selected baseline. Raw-source corresponding gains are.05495/.10834. Both instruments still select only early horizons with material gains; the normalized final-layer duplicate has zero selected increment. This addresses the observed duplicate-answer loophole but is not invariant to every linear rebasing within the baseline span. The subsequently completed train-only residualized feature control and its weak-direction numerical tests provide the stronger audit; use its corrected values at the top of this report for substantive interpretation.

[All raw/normalized curves with duplicate-aware baselines](results/continuation_20261103/self_horizon_duplicate_control.json), [normalization runner](probe_normalized_self_horizon.py), [independent duplicate-control calculation](summarize_duplicate_probe_control.py). The unchanged feature dimensions, independent source hashes, exact baseline hashes and endpoint gates are recorded in `self_horizon_normalized_sources_seed20261211/{lm1b,owt}/n128/features/manifest.json`.
