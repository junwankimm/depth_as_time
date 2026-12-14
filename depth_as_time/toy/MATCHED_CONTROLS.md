# Matched toy controls: primary results and quality audit

The matched categorical controls do not reproduce the positive transition-local MLP contrast measured in the language models. More decisively, a well-fitted **independent continuous** model has a **42.36 percentage-point final-block native argmax jump** while its independently selected interior MSE-progress transition has a **negative** MLP contrast. Abrupt native argmax commitment alone is therefore not evidence of discrete output support, contextual dependence, or language specificity.

These results concern this model family and these checkpoints. They do not establish language exclusivity, and attention-module sensitivity is not equivalent to cross-token mediation: swapping attention also changes tokenwise value/output transforms.

## Controlled experiment

All cells use the same four-row codebook, with duplicate rows/tokens counted at their true probability. Joint sampling shares a row index across positions; product sampling chooses row indices independently. Their per-position marginals are exactly equal. Gaussian smoothing uses sigma=0.25, fixed before outcomes; one-hot center separation is sqrt(2). The four raw-MSE cells share architecture (8 blocks, width128, V16, L8), initial FLM tensors, data/noise RNG advancement, optimizer, 6k FLM warmup and 10k PSD schedule. Prior-specific warmstarts are legitimate mediators. The separate CE pair preserves the original categorical recipe.

The original categorical time coordinate was invalid for the continuous comparison. At physical t=.95,.99,1, all four saved continuous FLM/FMLM checkpoints had bitwise-identical conditioning vectors, actual BF16 block modulations, and same-input outputs. Gaussian variance ratios were only .307 joint/.346 product. Training uses exact diagonal targets and algebraic self-distillation, **not Euler teacher targets**; an analytic scalar-Gaussian audit excludes a fixed teacher-discretization floor. The clock undersampled late physical time and lost conditioning resolution.

The corrected four-cell raw experiment samples **and conditions on physical time**. CE and all original-clock results remain preserved. It is not an objective-only CE-versus-MSE comparison.

## Primary 10k PSD results

All interventions use identical recipient inputs, exact native/self controls, all recipient/donor slots, and oracle total-update norm matching. These frozen module swaps copy donor norm2 plus MLP, or norm1 plus attention projections, while retaining recipient AdaLN/gates. They match the original real-model frozen audit; they are distinct from projection-only weight sharing, which retains recipient normalization. Transitions are selected on independent calibration noise before interventions. The neighbor contrast uses the same donor intersection excluding the transition and both neighbors. Positive contrast means greater transition-local MLP disruption relative to attention. Boundary selections remain unavailable; they are not moved inward.

| Model | Token agreement with exact flow | MSE-progress block (one-based) | Normalized MSE contrast at that block | Argmax-transition block |
|---|---:|---:|---:|---:|
| CE joint, original clock | 95.61% | 6 | -.26023 [-.28159,-.23916] | 6 |
| CE product, original clock | 99.41% | 6 | -.31627 [-.34243,-.29030] | 6 |
| Raw categorical joint, physical clock | 92.58% | 8 | boundary | 6 |
| Raw categorical product, physical clock | 97.22% | 7 | -.42255 [-.44889,-.39395] | 7 |
| Raw continuous joint, physical clock | 87.26% | 1 | boundary | 8 |
| Raw continuous product, physical clock | 97.75% | 6 | -.05207 [-.05772,-.04649] | 8 |

Intervals resample evaluation sequences for one checkpoint and fixed donors; they do not measure training-seed uncertainty. At the separately selected argmax transitions, categorical raw joint/product contrasts are -28.95/-15.28 percentage points. Both continuous argmax transitions are final-block boundaries.

The corrected continuous product model is closely fitted in both subspaces: exact-flow regression slopes .988 in the center span and 1.019 in its orthogonal complement, with cosines .9987/.9994. Its negative interior MSE contrast splits into -.02220 in the center span and -.02987 orthogonal to it. Both mean-shift and sample-varying contributions are negative. Orthogonal intervention error is an output deformation, not automatically pure Gaussian transport.

## Quality gates and remaining joint limitation

Both corrected continuous cells pass the predeclared Gaussian gates: orthogonal variance ratios 1.138 joint/1.022 product (allowed .85–1.15); maximum late-diagonal slope errors 7.6%/8.2% for FLM warmstarts and 3.9%/1.0% for FMLMs (allowed 10%); all late conditioning and modulation vectors distinct.

Passing those necessary gates does not imply equally good mode fitting. Joint continuous endpoint normalized MSE is .04121 versus .002309 for product. Joint center-span regression slope is .869 while its Gaussian-orthogonal slope is 1.075. Its rendered-mode validity is poor despite improved vector error. Thus the well-fit product negative is a main result; joint-specific support/dependence interpretations remain qualified.

## Separate quality fork

The paired continuous-only quality fork completed 10k additional PSD updates with fresh Adam/EMA and shared new seed20261207. It is **not part of the primary four-cell factorial** and **not exact parent resume**: the parents contain only EMA-copied model weights. The new fork saves full online/EMA/Adam/scheduler/RNG state every1k. An actual 20-step PSD split10+resume10 reproduced an uninterrupted20 run bitwise, including all optimizer and noise states. Both actual initial fork noise states and exact parent warmstarts were also checked.

| Continuous model | Primary normalized endpoint MSE | Fork MSE | Primary/fork token agreement | Fork Gaussian variance ratio |
|---|---:|---:|---:|---:|
| Joint | .04121 | .02397 | 87.26% / 93.02% | .970 |
| Product | .002309 | .001109 | 97.75% / 98.39% | 1.014 |

All predeclared Gaussian gates pass again. Joint center-span regression improves .869→.909 and Gaussian-orthogonal response improves1.075→.993; joint mode fitting remains weaker than product. Joint MSE-progress and argmax transitions remain boundary blocks1/8 despite the quality improvement.

The product MSE-progress selection moves from block6 to block3. The newly selected contrast is **positive** (+.005665, CI[.004462,.007020]), with positive center-span and orthogonal contributions. This does not erase the primary counterexample or justify a universal negative claim. The fixed-slot audit shows block3 was already positive before the fork (+.002989), while block6 remains negative and becomes more negative (-.05207→-.08324). The selected sign changes principally because the MSE-progress clock moves, not because that block's contrast reverses sign. Product argmax commitment remains at the final block and its jump grows42.36→48.63pp; joint final jump grows65.48→70.36pp.

These are supplementary optimization-sensitivity results at fixed continuous support. The forked continuous rows must not replace primary rows in a four-cell support factorial, because categorical cells did not receive the extra optimizer-reset phase. Fork training/probes222528/222529 completed19:43/1:07 with exit0. No checkpoint or peak was selected after inspecting outcomes.

## Artifacts

- [Corrected component results](../results/mechanism_audit/continuation_20261103/toy_physical_components_seed0/summary.json)
- [Gaussian quality gates](../results/mechanism_audit/continuation_20261103/toy_physical_quality_gate.json)
- [Frozen physical-time maps](../results/mechanism_audit/continuation_20261103/toy_physical_maps_seed0/summary.json)
- [Original-clock failure](../results/mechanism_audit/continuation_20261103/toy_gaussian_maps_seed0/summary.json)
- [Analytic semigroup audit](../results/mechanism_audit/continuation_20261103/toy_gaussian_semigroup_audit_v2.json)
- [Paired quality-fork probes](../results/mechanism_audit/continuation_20261103/toy_physical_psd_quality_components/summary.json)
- [Paired quality-fork gates](../results/mechanism_audit/continuation_20261103/toy_physical_psd_quality_gate.json)
- [Physical-time training checkpoints/manifests](../results/mechanism_audit/continuation_20261103/toy_physical_seed0/summary.json)

Training job222493 completed in46:56; probe222494 completed in1:32. Both exited successfully. All original checkpoints and failed-control results remain intact.
