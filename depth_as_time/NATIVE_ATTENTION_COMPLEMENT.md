# Native attention and the selected MLP exception

**At matched30k, retaining native attention improves the tested LM1B quality–parameter tradeoff, and the transition-selected native MLP6 substantially outperforms equal-capacity MLP7/0 exceptions at10k. The final fixed100k continuation further improves preservation quality, while a measurable original-quality gap remains.** Sharing FFNs while retaining distinct attention is established prior art (including MobiLlama; see [NOVELTY_AUDIT.md](NOVELTY_AUDIT.md)). The additional research question is whether native generative progress predicts a useful inherited exception and its selective token retention—not whether this sharing architecture is new.

All twelve attention projection sets initialize from their own teacher slots and train independently. Donor-5 MLP projections are shared except for one own-native exception. Per-slot norms/modulation and frozen embedding/time-conditioning/head follow the existing recipe. Both native-attention cells have **85,040,186 total / 37,830,144 trainable parameters**: 38.97% fewer total parameters than the raw139.342M teacher and about20% fewer than `attention_only`. The raw-teacher reduction includes the known fixed-task AdaLN folding used by every compressed cell. Against the equally folded untied original132,264,506, the85,040,186-parameter cell saves35.70% through MLP tying; the20.01% gain over identically folded `attention_only` is unaffected. The twelve-layer compute graph remains; no speedup is claimed. Training uses seed1, Adam1e-4, batch8, and the original hidden-hint-plus-endpoint-KL objective.

## Matched 10k results

Fidelity/KL use the same n1024 evaluation noise, seed20261117. Clean PPL below is separately scored on the common first256 sequences. “Shared A” means one shared attention set; “native A” means twelve distinct native-initialized sets. Every MLP exception is used once.

| Cell | Total parameters | Fidelity, n1024 | KL, n1024 | Clean PPL, n256 |
|---|---:|---:|---:|---:|
| Original | 139.34M | 100% | 0 | 209.78 |
| Shared A + shared MLP, own6 exception | 59.09M | 61.376% | 1.3408 | 279.96 |
| Shared A + twelve native MLPs (`attention_only`) | 106.31M | 68.414% | 0.9018 | 273.84 |
| Native A + shared MLP, own6 exception | 85.04M | **72.117%** | **0.7816** | 241.01 |
| Native A + shared MLP, own7 exception | 85.04M | 59.684% | 1.5073 | **188.01** |

Native6 gains 3.703 fidelity points over `attention_only` (paired sequence-bootstrap 95% CI [3.462,3.936]) and 12.433 points over equal-capacity native7 [12.194,12.676]. Lower PPL alone is misleading for native7: relative to native6, entropy falls from 4.046 to 3.909, repeated-bigram fraction rises from .02537 to .03327, and corpus distinct2 falls from .4802 to .3747 (original .5392). Its distribution metrics below are also worse.

## Distribution preservation: independent and same-noise references separated

All feature rows use n1024, the established fixed-revision GPT2-large protocol, full source-clean LM1B chunks truncated at native length128, final valid-token features, and unchanged caches. **Independent original B** uses actual generation seed20261223 (the generating driver's label is20261123); A uses20261117. Independent C, seed20261111, fixes σ²=558.0770202947108. Protocol/hash gates and exact32-sequence canonical feature re-extraction passed; whole-sequence A/B/C overlaps are zero. Independent U-MMD omits within-set diagonals and includes **all** cross terms.

| Cell | Independent-B MMD² ↓ | Independent-B MAUVE25 ↑ | Historical same-noise MAUVE25 ↑ | Real LM1B MMD² ↓ | Real LM1B MAUVE25 ↑ |
|---|---:|---:|---:|---:|---:|
| Original A | −.000127 | .94313 | — | .072875 | .052295 |
| Shared A, own6 MLP exception | .028471 | .36570 | .47534 | .158326 | .006143 |
| `attention_only` | .013173 | .78903 | .84470 | .133487 | .007337 |
| Native A, own6 MLP exception | **.010736** | **.81172** | **.92990** | **.126036** | **.010306** |
| Native A, own7 MLP exception | .026938 | .39572 | .46450 | .154011 | .006651 |

The independent-B MMD difference native6-minus-`attention_only` is −.002437 (reference-conditional paired jackknife SE .000455); native6-minus-native7 is −.016202 (SE .000646). Native6-minus-native7 real MMD is −.027974 (SE .001359). These indicate improvement in this fixed feature space, while the original teacher remains substantially closer to held-out real LM1B.

**The .92990 same-noise MAUVE is not the independent preservation claim**: the corresponding independent score is .81172. Independent scores for algorithm seeds26/27 are native6 .79821/.84851, `attention_only` .75697/.73350, native7 .37822/.41185. Seeds measure algorithm variation, not confidence intervals. No interval is assigned to the near-zero original-original MMD. Official defaults and the small-sample centroid warning are retained.

Every independent comparison fixes B as `p_features`. The older A-as-P/B-as-Q original baseline reproduces exactly at .964764; fixed B-as-P/A-as-Q gives .943130. Official stochastic clustering depends on concatenated row order even though the ideal divergence functional is symmetric. Both orientations were audited, and the common-B orientation was fixed before candidate scoring; no orientation was selected for favorable results.

## Fixed 30k continuation

The exact primary continuation completed at the predetermined30k endpoint. All metrics in this table use the same n1024 sequences; the earlier10k clean-PPL column above used n256 and should not be directly mixed with this column.

| Cell at30k | Fidelity | KL | Clean PPL | Independent-B MMD² | Independent-B MAUVE25 | Historical same-noise MAUVE25 | Real MMD² | Real MAUVE25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shared A, own6 MLP exception | 65.699% | 1.1108 | 259.86 | .019420 | .62323 | 0.77028 | .145163 | .008179 |
| `attention_only` | 73.126% | .67357 | 241.75 | .008693 | .84096 | .92422 | .122054 | .011130 |
| Native A, own6 MLP exception | **75.105%** | **.64063** | **227.65** | **.007409** | **.90650** | **.96588** | **.116921** | .010010 |

Original clean PPL on n1024 is207.30. The native6 fidelity advantage over `attention_only` is1.979pp [1.750,2.213]; independent-MMD difference is−.001284 (reference-conditional SE .000379). Independent MAUVE26/27 is .90274/.92123 versus `attention_only` .87696/.84253. Real-reference MAUVE is roughly flat from10k to30k and does not favor native6 over `attention_only` at seed25; the gain is not uniform across all quality metrics. The original model's real MMD .072875 and MAUVE .052295 remain substantially better.

On the exact same n256 prefix, native6 progresses from fidelity71.872%/KL.78641/PPL241.015 at10k to74.768%/.64536/227.871 at30k. Independent MMD falls from .010736 to .007409 and independent MAUVE rises from .81172 to .90650. Late training KL means at20–22k,24–26k,28–30k are .68077,.66267,.64470. These improvements justify one authorized fixed60k continuation for preservation quality, with no intermediate quality selection or architecture change. The matched30k comparison remains the budget-controlled result;60k is a within-architecture quality sensitivity point.

Observed logged training-loop time through30k is23.93min for native6 and27.69min for `attention_only` (stages0→3k/3→10k/10→30k:161.44/297.64/976.58s versus146.73/400.67/1114.05s). These include intermediate checkpoint pauses but exclude startup/final evaluation. Separate allocations and contention were not controlled: this is execution-cost evidence, not a throughput or inference-speed benchmark. Native6 has85,040,186 total /37,830,144 trainable parameters versus106,312,250 /59,102,208; reductions are20.01% total and35.99% trainable. Peak GPU memory and inference latency were not measured.

## Fixed 60k endpoint: preservation improves, perplexity plateaus

The exact 30k→60k continuation is complete. No architecture, objective, optimizer, or data-noise stream changed, and no intermediate checkpoint was selected using quality scores. All values below use n = 1,024; comparison with `attention_only` at 30k is explicitly a **different-budget** quality landmark. The matched-budget 30k comparison above remains the allocation comparison.

| Cell / updates | Fidelity | KL | Clean PPL | Independent-B MMD² | Independent-B MAUVE25 | Historical same-noise MAUVE25 | Real MMD² | Real MAUVE25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `attention_only` / 30k | 73.126% | .67357 | 241.75 | .008693 | .84096 | .92422 | .122054 | .011130 |
| Native A, own6 / 30k | 75.105% | .64063 | 227.65 | .007409 | .90650 | .96588 | .116921 | .010010 |
| Native A, own6 / 60k | **76.727%** | **.56335** | 227.00 | **.005813** | **.91797** | .97471 | **.110869** | .011235 |

Within native6, 60k-minus-30k fidelity is +1.622pp [1.469, 1.774], and KL decreases by .07728. Independent MMD decreases by .001596 (reference-conditional SE .000240), and real-reference MMD by .006052 (SE .000866). **PPL is effectively flat:** the paired 60k/30k ratio is .99718 [ .98991, 1.00454 ]. Independent MAUVE seeds 25/26/27 are .91797/.91092/.91110, versus .90650/.90274/.92123 at 30k; this is modest improvement with overlapping algorithm variation, not a uniform gain. Real MAUVE is .01123/.01083/.01255, still well below original .05230/.04248/.04338. Historical same-noise .97471 must not be substituted for the independent .91797.

The additional 30k updates took 1,397.26 seconds of logged training-loop time; job 222596 completed in 24m01s on one GPU. Fixed evaluation job 222700 completed in 1m45s; MAUVE ran on CPU. Loaded weights/Adam/RNG/metadata matched the 30k parent exactly before training, old checkpoints through 30k remain byte-identical, and only 40k/50k/60k were newly archived alongside atomic 1k resume state. This60k endpoint was reported before the subsequently authorized final100k quality check below. The marginal quality benefit supports finishing independent-input confirmation and replication before another optimization or architecture decision.

## Retention and scope

The equal-capacity native7 check was authorized after the complementary native6 result, so it is an outcome-motivated regime-generalization check. On the same n256 prefix, the existing within-sequence five-confidence-bin × four-independent-frequency-bin adjustment compares native6-minus-native7 retention at permanent-commit outputdepth7 versus adjacent depths6/8. The contrast is **23.94pp [21.38,26.58] at3k** and **13.78pp [11.51,16.15] at10k**. At10k, matched transition/neighbor gains are26.08/12.30pp; effective mass is2,364 tokens per group, covering31.6% of transition tokens and82.1% of neighbor tokens. Three/ten-confidence-bin sensitivity retains the sign. These are coarse observational adjustments with restricted overlap, not mediation estimates.

The [fixed importance-anchor0 control](NATIVE_ATTENTION_IMPORTANCE_RESULTS.md) is complete. At 10k on paired n = 256, native6 exceeds the preselected largest-donor-KL rival by 12.958 fidelity points [12.436, 13.464], with adjusted transition contrast 10.270pp [7.970, 12.540]. Its independent-original MMD/MAUVE are .010736/.811716 versus anchor0 .033343/.316257. This rejects that particular preselected frozen-KL rule in this recipe; it does not establish superiority over every importance heuristic. Anchor0 also has lower scorer PPL despite worse distributional preservation.

The [native6-versus-native7 comparison replicates with training-noise seed0](NATIVE_ATTENTION_SEED0_REPLICATION_RESULTS.md): at 10k, fidelity advantage is 12.177pp [11.682, 12.674] and adjusted retention contrast 14.009pp [11.620, 16.408], close to seed1's 12.231pp and 13.776pp. This replicates the **equal-capacity exception comparison**, not native-attention allocation versus `attention_only`, nor distributional quality. Those allocation and quality results remain seed1 evidence. Two training-noise streams do not supply a population-level training-seed confidence interval or independent teacher/pretraining replication.

The favorable tradeoff and selected-exception contrasts do not establish a new architecture, intrinsic layer necessity, a causal phase, a literal depth clock, attention cross-token mediation, or language exclusivity. The original hinted objective and coarse retention adjustment remain limits. Native7 and the fixed importance control were not automatically extended after their prescribed 10k endpoints; the fixed primary native6 continuation is complete through 60k.

## Reproducibility

Actual native sources, twelve independent trainable attention sets, exactly two MLP identities, one exception occurrence, slot norms/modulation, parameter counts and frozen boundaries passed gates. Original native6 100 vs40+60 updates and native7 8 vs3+5 updates reproduce bitwise weights/Adam/RNG/losses. Training noise states and evaluation teacher arrays match the comparison cells exactly. All pre10k checkpoints remain immutable. The separate30k continuation driver changes storage only (atomiclast every1k, archives every5k); eight updates from10k reproduce the original driver bitwise, with original scientific metadata unchanged and new execution-source provenance recorded.

Artifacts under `results/continuation_20261103/`: `native_attention_summary_{3000,10000}.json`; `native_attention_neighbor_feature_contrasts.json`; `native_attention_neighbor_retention_{3000,10000}.json`; `native_attention_neighbor_features/`; `native_attention_neighbor_real_reference/`; `native_attention_neighbor_independent_10000/`; `mauve_native_attention_neighbor/`; and `native_attention_independent_10000/orientation_gate.json`. Earlier paired outputs remain immutable. Own implementation files and source archives are separate from shared core code. Job222570's final scoring import failure was repaired by rerunning only scoring with the required import path; its completed training/checkpoints/arrays were preserved.

Final 60k artifacts: `native_attention_summary_60000.json`, `native_attention_independent_60000/`, `native_attention_60000_real_reference/`, `mauve_native_attention_60000/`, and `native_attention_preserved_30k_after_60k.json`, under the same continuation root. Timing through 30k is in `native_attention_training_timing_30000.json`, with the exact original curve hash preserved by `native_attention_curve_through30000.json`.

## Fixed extra-capacity quality check

The subsequent [3k native6+11 versus native6+0 pair](NATIVE_ATTENTION_REPAIR_RESULTS.md) is complete. Equal-capacity6+0 wins fidelity/KL by1.073pp/.02282;6+11 has lower scorerPPL, while independent/real distribution differences are small and mixed. Both improve over smaller native6@3k. This does not establish a terminal-specific repair advantage. Both arms then completed the fixed paired10k continuation. At10k,6+0 still leads fidelity by.555pp, while6+11 offers lower PPL236.85 versus240.73 and lower real MMD.121361 versus.123538; independent-original distribution differences are small or mixed. Both improve fidelity/MMD over smaller native6@10k. This is a practical quality–fidelity tradeoff, not terminal-specific superiority; no30k extension is launched. The original two-MLP60k findings above remain unchanged.

## Final fixed 100k endpoint: the 60k PPL plateau does not persist

The original two-MLP native6 cell completed its final planned exact60→100k continuation. Architecture, seed1/B8, Adam1e-4, hidden-hint-plus-KL objective, frozen boundaries and scientific metadata remained unchanged. No intermediate quality score selected the endpoint. These are **within-architecture quality trajectories at different training budgets**; they do not replace the matched30k allocation comparison.

HistoricalA uses the same1024 samples, seed20261117, at all three endpoints:

| Updates | Fidelity | KL | Clean PPL ↓ | Independent-B MMD² ↓ | Independent-B MAUVE25 ↑ | Real MMD² ↓ | Real MAUVE25 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
|30k|75.105%|.64063|227.65|.007409|.90650|.116921|.010010|
|60k|76.727%|.56335|227.00|.005813|.91797|.110869|.011235|
|100k|**77.818%**|**.51537**|**219.00**|**.004474**|**.92575**|**.107316**|**.013551**|
|Original|100%|0|207.30|−.000127|.94313|.072875|.052295|

The100k-minus60k fidelity gain is1.091pp[.935,1.244], and KL decreases by.04798[.04560,.05033]. The paired PPL ratio is **.96476[.95749,.97183]**: the apparent30→60k plateau did not persist through100k. Independent MMD decreases by.001339(reference-conditionalSE.000215) and real MMD by.003553(SE.000867). Late training-KL means at58–60k,78–80k and98–100k are.56585,.53609,.51611; these are training diagnostics, not substitute quality tests.

Historical100k independent MAUVE25/26/27 is.92575/.90850/.92509, versus60k.91797/.91092/.91110: one algorithm seed decreases. Real MAUVE is.01355/.01809/.01413, up from.01123/.01083/.01255 but still substantially below the original. Repeated-bigram fraction rises from.02529 to.02599, while distinct2 is essentially flat at.31558→.31552. Thus the improvement is not uniform across every quality diagnostic.

### Fixed fresh-input comparison

FreshAseed20270111 also uses1024 samples/B8 and compares the fixed100k native6 endpoint with **existing native6@30k**. This stream was already used for the preselected30k allocation comparison; it is independent of historicalA, not an untouched training-seed replication. There is no fresh60k checkpoint evaluation, so the fresh result confirms the30→100k trajectory rather than independently isolating the post60k gain.

| FreshA cell | Fidelity | KL | Clean PPL ↓ | Independent-B MMD² ↓ | Independent-B MAUVE25 ↑ | Real MMD² ↓ | Real MAUVE25 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
|Native6 /30k|74.902%|.64498|230.27|.007468|.86689|.117501|.013512|
|Native6 /100k|**77.688%**|**.51664**|**221.02**|**.004853**|**.92706**|**.108513**|.012844|
|Original|100%|0|208.65|−.000036|.93784|.074475|.035350|

Fresh100k-minus30k fidelity is2.785pp[2.603,2.960], KL decreases by.12834, and PPL ratio is **.95984[.95219,.96778]**. Independent MMD decreases by.002614(SE.000252), real MMD by.008988(SE.000958). Independent MAUVE25/26/27 is.92706/.92286/.92893, versus30k.86689/.86785/.89597. Real MAUVE is.01284/.01635/.01602, versus.01351/.01354/.00945: seed25 declines, so no uniform real-MAUVE gain is claimed. Repetition rises slightly (.02485→.02574); distinct2 increases from.31338 to.31740.

**Original quality is still not matched.** The100k/original PPL ratios are1.05647[1.04445,1.06852] on historicalA and1.05931[1.04827,1.07126] on freshA. Independent-original MMD remains above the original-original baseline, and real-text MMD/MAUVE still favor the original. Near-original MAUVE25 alone does not establish distributional equivalence. These results support an improved quality–parameter tradeoff for the85.040M cell, not lossless compression, a new sharing architecture, or a causal depth phase. The35.70% reduction versus an equally folded original and20.01% reduction versus identically folded `attention_only` remain the correct parameter comparisons; no inference-speed claim is added.

### Final gates, cost and artifacts

Both evaluation protocols were frozen before100k outputs. The validated fresh evaluator reproduced the100k historical first16 teacher/student token arrays and per-sequence metrics **bitwise** before fresh generation. Actual teacher arrays match their archived references. All six whole-sequence intersections among freshA, historicalA, B and C arezero; source/hash gates preserve the actualBseed20261223 and fixedCseed20261111. Both use the same fixed-revision FP32 GPT2-large last-valid-token features at native128, B-as-P MAUVE orientation, standard independent U-MMD with all cross terms, unchanged real references, and MAUVE25 primary with26/27 variation. No null-MMD interval is reported. Bootstrap intervals condition on the checkpoints; MMD SE additionally conditions on the fixed references.

Job222741 completed training in29m05s; job222742 completed both quality sets in2m47s: **.5311 allocated GPU-hours** total. The40k-update training loop took1701.84s. CPU MAUVE added no GPU allocation. The exact60k weights/Adam/RNG/metadata restore gate passed; all18 original checkpoints through60k retain their SHA256 hashes. Only80k/100k were newly archived alongside atomiclast1k. Their sizes are462,075,677 and464,115,741bytes, respectively; no older archive was deleted. Final training RNG matches the existing100k shared-attention comparison streams. No training beyond100k is launched.

Complete aggregate: `results/continuation_20261103/native_attention_summary_100000.json`. Historical outputs: `native_attention_independent_100000/`, `native_attention_100000_features/`, `native_attention_100000_real_reference/`, `mauve_native_attention_100000/`. Fresh outputs and parity/overlap gates: `native_attention_100k_fresh_seed20270111/`. Checkpoint preservation: `native_attention_preserved_before_100k.json` and `native_attention_preserved_after_100k.json`. Source archives: `native_attention_100k_source/`, `native_attention_100k_evaluation_source/`, `native_attention_100k_cpu_source/`. These fixed100k quality results remain separate from the matched30k allocation comparison and the paired3k/10k extra-MLP study.
