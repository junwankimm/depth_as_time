# Anchor depth, multistep comparison and compression for late-update guidance

Plan item 2 of the 2026-12-01 review (`/ddn/scratch/nyu/awg4562/tmp_recap/review_20261201.md`). All experiments use released or existing checkpoints and train nothing. Slurm job 241417 ran on one beta_test node (4× GB200, QoS burst) and finished all four workers with exit 0. Code: [guidance_depth.py](guidance_depth.py), [late_refinement_compose.py](late_refinement_compose.py), [slurm/guidance_depth.sbatch](slurm/guidance_depth.sbatch). Raw outputs: `results/guidance_depth/job_241417/`.

Common protocol, identical to [LATE_REFINEMENT_RESULTS.md](LATE_REFINEMENT_RESULTS.md):
- Guidance is $s=\ell_{12}+0.2(\ell_{12}-\ell_d)$ on the 32 highest native final scores. Both readouts use the native head and soft cap.
- Text has source specials removed and is retokenized with GPT-2 Large (FP32, truncation at native length) or Qwen3-0.6B (BF16).
- Ratios are paired sequence-bootstrap PPL ratios (3,000 draws, 95% intervals).
- LM1B MMD² uses the fixed 2,048-chunk held-out LM1B reference and its fixed bandwidth.
- Reproduction checks: the native and $d=9$ token arrays on the selection seeds equal the archived arrays exactly (LM1B seed 62301: `ablation_b200_241129`; OWT seed 62302: `logit_scale_b200_241327`). The repository-style 1-step sampler reproduces the native argmax with 0 mismatched tokens.

## (a) All-depth anchor sweep

**Hypothesis.** If the late update after the confidence peak is what carries useful information, then anchors at the peak should help, and anchors in the early blur/commitment stages should not. Depth 9 was pre-registered as the anchor in the paper draft.

**Protocol.**
- Every readable depth $d=0,\dots,11$ from one forward pass ($d=0$ is the embedding readout, included for completeness).
- Variant **raw** uses the natural update. Variant **rms** rescales each position's centered top-32 update to the per-position RMS of the raw depth-9 update, the equal-budget convention of the archived controls.
- Selection seeds: LM1B 62301 ($n=256$), OWT 62302 ($n=128$). The post-hoc best depth per variant is the lowest GPT-2 Large GenPPL. It is then re-tested together with depth 9 on fresh seeds (LM1B 62401, $n=384$; OWT 62402, $n=256$).

**Result: selection seeds, GenPPL ratio to native (GPT-2 Large).** Native PPL is 206.40 (LM1B) and 163.89 (OWT). Entropy is the mean full-query token entropy of the native readout at that depth (depth 12 = output: LM1B 1.357, OWT 2.035).

| Anchor depth $d$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | **9** | 10 | 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LM1B raw | 1.113 | 1.042 | 1.029 | 1.028 | 1.030 | 1.031 | 1.035 | .932 | .915 | **.905** | .919 | .956 |
| LM1B rms | 1.034 | 1.043 | 1.052 | 1.044 | 1.048 | 1.056 | 1.062 | .931 | .920 | **.905** | .917 | .945 |
| LM1B entropy, native head | 1.08 | 3.04 | 5.11 | 5.11 | 5.27 | 5.32 | 5.28 | 1.15 | .69 | **.37** | .46 | .89 |
| LM1B entropy, token-scale matched | 1.45 | 4.53 | 5.33 | 5.45 | 5.77 | 5.91 | 5.91 | 1.71 | 1.02 | **.52** | .62 | .99 |
| OWT raw | 1.202 | 1.465 | 1.843 | 1.806 | 1.737 | 1.647 | 1.241 | 1.107 | 1.029 | .956 | **.951** | .991 |
| OWT rms | 1.019 | 1.069 | 1.088 | 1.094 | 1.103 | 1.022 | 1.008 | .983 | .966 | .956 | **.954** | .990 |
| OWT entropy, native head | 3.18 | 2.58 | 3.45 | 3.62 | 3.56 | 2.39 | 1.81 | .98 | .63 | **.56** | .93 | 1.96 |
| OWT entropy, token-scale matched | 6.38 | 8.00 | 8.87 | 9.14 | 9.25 | 8.97 | 9.00 | 8.40 | 7.27 | 4.93 | 2.45 | **1.67** |

Bold entropy marks each curve's minimum. All 95% intervals are listed in `LM1B/paired.json` and `OWT/paired.json`. Notable ones:
- LM1B: $d=9$ .905 [.890, .920]; $d=8$ .915 [.900, .930]; $d=10$ .919 [.906, .932]; $d=7$ .932 [.918, .946].
- Every anchor at $d\le 6$ has its whole interval above 1, in both variants and with both scorers. On LM1B these anchors also have lower MMD² than native (.045–.059 vs .070). That is a diversity effect (distinct-2 .56–.60 vs .54), not a fluency gain.
- Qwen3 rescoring of the sweep ranks LM1B the same way ($d=9$ .912, $d=8$ .922, $d=10$ .925, $d\le6$ all > 1.02).
- On OWT, Qwen3 gives $d=9$ .982, $d=10$ raw .962, $d=11$ ≈ 1, and $d\le 7$ (raw) > 1.

**Post-hoc best.**
- LM1B: $d=9$ for both variants, identical to the pre-registered depth, so its confirmation is the depth-9 row below.
- OWT: $d=10$ for both variants (raw 155.92, rms 156.31, vs 156.69 at $d=9$).

**Fresh-seed confirmation.**

| | Native | $d=9$ (pre-registered) | Post-hoc best |
| --- | ---: | ---: | ---: |
| LM1B GPT-2, $n=384$ | 205.33 | 188.89, .920 [.907, .933] | same as $d=9$ |
| LM1B Qwen3 | 218.37 | 201.47, .923 [.907, .939] | same |
| LM1B MMD² | .0761 | .0547 (Δ −.0214, SE .0013) | same |
| OWT GPT-2, $n=256$ | 162.81 | 155.49, .955 [.949, .962] | $d=10$ raw 154.27, .948 [.943, .952]; rms 154.70, .950 |
| OWT Qwen3 | 245.10 | 241.25, .984 [.977, .992] | $d=10$ raw 235.75, .962 [.957, .967]; rms 240.70, .982 |

OWT $d=10$ vs $d=9$: raw .992 [.987, .998] (GPT-2) and .977 [.971, .983] (Qwen3); rms .995 [.991, .999] and .998 [.993, 1.003]. The raw $d=10$ arm changes fewer tokens (7.0% vs 13.2%) and raises distinct-2 less (.352 vs .370, native .337).

**Interpretation.**
- Usefulness of the anchor is sharply phase-dependent. Anchors in the blur and commitment stages ($d\le 6$) always hurt, even at equal update budget. Anchors at or just after the confidence peak help. The last-block update alone ($d=11$) helps little, and on OWT it is null even at the depth-9 budget.
- On LM1B the best anchor coincides with the native-head entropy minimum and with the scale-matched minimum (both depth 9), so pre-registration and post-hoc selection agree.
- On OWT, utility peaks at 9–10. This lies between the native-head entropy minimum (9) and the scale-matched minimum (11), and anchoring at the scale-matched minimum (11) gives almost no gain. The depth-10 advantage over 9 is small (≤2.3%), raw-variant and scorer-dependent. Under equal budget it is ≈0.5% with an interval touching 1.

**Supported claim.** Within one forward pass, the score change over the final quarter of depth (anchors at depths 8–10 out of 12) carries a usable generation-quality signal. Changes anchored in earlier stages are harmful. The pre-registered depth 9 is optimal on LM1B and within about 1–2% of the post-hoc best on OWT.

**Claims not supported.**
- "The (scale-controlled) confidence peak selects the optimal anchor": this fails on OWT, where the scale-matched peak is 11 and is nearly useless.
- "Depth 9 is optimal in general."

**Limitations.** Two FMLM checkpoints. Selection uses one seed and one scorer (GPT-2 Large). OWT confirmation has $n=256$. Strength is fixed at .2.

**Paper candidate.** Figure: utility vs anchor depth (raw and rms) overlaid on the native and scale-matched entropy curves, one panel per dataset. The fresh-seed table goes in the main text; full intervals and the Qwen3 sweep go in the appendix.

## (c) Guided one step vs native two- and four-step sampling, one protocol

**Hypothesis.** The earlier comparison (guided 1-step 187.1 vs FMLM 2-step 187.5) used different noise, sample sizes and scoring paths. Under one protocol, guided 1-step may match 2-step at roughly half the cost.

**Protocol.**
- Same fresh noise and $n$ as the confirmations above.
- Native FMLM sampling with $\gamma=0$, using `lens.fmlm_step_times`/`fmlm_update` (the repository `FMLM.generate_samples` schedule), with 2 and 4 network evaluations.
- Same special-token handling, scorers and bootstrap.
- Latency: batch 1 on one GB200, GPU-resident noise to token IDs, 20 warm-ups and 80 interleaved measurements per mode. Measured while the other three GPUs of the node were busy.

**Result.**

| | Network evals | LM1B GPT-2 | LM1B Qwen3 | LM1B MMD² | OWT GPT-2 | OWT Qwen3 | Latency LM1B / OWT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native 1-step | 1 | 205.33 | 218.37 | .0761 | 162.81 | 245.10 | 9.33 / 10.49 |
| Guided 1-step, $d=9$ | 1 (+1 head) | 188.89 | 201.47 | .0547 | 155.49 | 241.25 | 9.97 / 11.80 |
| Native 2-step | 2 | 188.41 | 200.16 | .0556 | 136.24 | 206.79 | 19.61 / 21.39 |
| Native 4-step | 4 | 179.92 | 191.08 | .0423 | 119.37 | 181.10 | 39.23 / 42.11 |

Guided relative to native 2-step:
- LM1B: GPT-2 1.003 [.987, 1.019]; Qwen3 1.007 [.987, 1.027].
- OWT: GPT-2 1.141 [1.132, 1.151]; Qwen3 1.167 [1.156, 1.178].

Guided relative to 4-step: LM1B 1.050 [1.031, 1.070]; OWT 1.303 [1.290, 1.315]. Repeat-2 and distinct-2 of guided and 2-step are close on both datasets: LM1B 2.16/2.16% and .510/.503; OWT 11.66/11.60% and .370/.361.

**Interpretation.**
- On LM1B, guided 1-step is statistically indistinguishable from native 2-step on GenPPL (two scorers) and MMD, at 1.07× instead of 2.10× native latency. The earlier Codex number is confirmed under one protocol.
- On OWT, 2-step gains 16% over native, three times the guidance gain, so guidance recovers only about a third of the 2-step improvement.

**Supported claim.** On LM1B, late-update guidance matches 2-step FMLM quality at one network evaluation.

**Claims not supported.** Guidance substituting for multistep sampling in general (it fails on OWT, and 4-step is better on both datasets).

**Limitations.** Latency is from a shared node and covers batch 1 only. GenPPL and MMD are the only quality metrics here. OWT distributional metrics are in (b).

**Paper candidate.** One table, main text or appendix: the quality–cost frontier with network-evaluation counts.

## (d) Late-update guidance on compressed models

**Hypothesis.** If guidance exploits a property of the native depth trajectory, it should transfer to a compressed model only when compression preserves that late update. S-B6-S keeps the commitment transition; alternating does not.

**Protocol.**
- LM1B seed 62301, $n=384$ (the archived α-ablation noise).
- Released FMLM, S-B6-S (`results/compress/lm1b_tied_struct_K12_g2b6`, 62.66M) and alternating (`lm1b_tied2_alt_K12`, 62.66M), with EMA weights as in `eval_compress.py`.
- Arms: native; +.2 raw at $d=9$; +.2 with the per-token scale-matched anchor at the equal budget.
- Per model: depthwise entropy, own-endpoint commitment histogram, and agreement with the original on non-special original tokens.
- Late-update similarity: on the original's top-32 candidates, cosine between each student's centered $\ell_{12}-\ell_9$ and the original's. Baseline: the student's update shifted by half a sequence.

**Result.**

| Model | Native GPT-2 | +.2 raw, ratio to own native | +.2 scale-matched | Qwen3 raw ratio | MMD² native → +.2 | Agreement with original | Late-update cosine (shifted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 204.85 | 187.09, .913 [.901, .926] | .912 [.900, .925] | .913 [.899, .928] | .0689 → .0473 | 100% | 1 |
| S-B6-S | 230.59 | 198.92, **.863 [.854, .872]** | .864 [.855, .873] | .856 [.846, .866] | .1158 → .1051 | 73.5% | .679 (.124) |
| Alternating | 201.24 | 201.31, 1.000 [.992, 1.009] | 1.000 [.992, 1.009] | .991 [.980, 1.002] | .1301 → .1191 | 66.4% | .119 (−.048) |

Native-head entropy by depth 0–12:
- Original: 1.08 3.04 5.12 5.12 5.28 5.33 5.29 1.16 .70 **.37** .47 .90 1.36
- S-B6-S: 1.08 2.79 4.60 4.93 5.21 5.58 5.87 **.49** .57 .68 .89 1.30 1.86
- Alternating: 1.08 2.78 4.65 4.60 4.32 4.71 3.79 3.88 2.78 2.72 **1.94** 2.15 2.13

The largest commitment bin is depth 7 for the original (23.9%) and for S-B6-S (35.7%). Alternating has no dominant bin (26% at depth 0, about 10% at each even depth). The S-B6-S late-update RMS is .70 of the original's; alternating's is .48.

The guided S-B6-S has lower GenPPL than the native original: .971 [.953, .990] (GPT-2) and .975 [.952, .999] (Qwen3). Its real-text MMD² (.105) is still worse than the native original's (.069), and its repeat-2 and distinct-2 are worse (2.71% vs 2.20%; .411 vs .485).

**Interpretation.**
- Guidance transfers exactly where the depth trajectory is preserved. S-B6-S keeps a single sharp commitment transition followed by sharpen-then-soften. Its peak moves from 9 to 7, right after its private block, and its rise thereafter is monotone. Its 9→12 score update is aligned with the original's (cosine .68 vs .12 shifted), and guidance gives an even larger relative gain than on the original.
- Alternating loses the stage structure (oscillating entropy, no commitment peak, unaligned late update), and guidance has no effect.
- The two interventions are therefore composable, and their composition is predicted by the analysis.
- The scale-matched anchor gives the same results as raw on all three models.

**Supported claims.**
- Commitment-placed compression preserves the late-update signal, and the two methods compose: a 55% smaller model with guidance reaches lower GenPPL than the native released model.
- Guidance needs the depthwise stage structure. It is a property of the trajectory, not of the output head.

**Claims not supported.** "Compressed + guided matches the original's quality". Real-text MMD and diversity remain worse than the native original.

**Limitations.** LM1B only (no trained OWT full-block models). One noise seed. Anchor depth 9 was kept for S-B6-S even though its entropy minimum is 7.

**Paper candidate.** Main text, as the bridge between the two methods. A small table (three models × native/guided, with late-update cosine) or a two-panel figure (entropy curves of the three models plus guidance ratio).

## (b) OWT distributional evaluation against held-out OpenWebText

**Hypothesis.** The OWT GenPPL gains of guidance (and of 2-step sampling) reflect a shift of the generated distribution toward real text. They are not only a fluency artifact of the scorer.

**Protocol.** Job 241421 (exit 0). Code: [owt_distribution.py](owt_distribution.py), [slurm/owt_distribution.sbatch](slurm/owt_distribution.sbatch).

- **Real reference.**
  - Source: FLM's `openwebtext-valid` = HF `openwebtext` `train[-100000:]`. Taken from Skylion007/openwebtext@79d93d7, shard `train-00079-of-00080` (100,172 rows; tail rows 172–100,172).
  - Checks: file sha256 against the hub LFS oid; first and last held-out documents against the HF viewer rows 7,913,769 and 8,013,768.
  - Download manifest: `/ddn/scratch/nyu/awg4562/data/owt_heldout/download_manifest.json`.
  - Wrapping: GPT-2 tokens, the literal repository `_group_texts`, 1,024-token chunks, per 1,000-document map group. Four groups (seed 20261201) give 4,501 chunks, of which 2,048 are sampled.
  - Real-text GPT-2 Large PPL is 15.04.
- **Features and MMD.**
  - Features: GPT-2 Large final-valid-token hidden states, the same as LM1B.
  - Estimator: the same U-MMD code. The paired generated contrast holds the 2,048 real features fixed (conditional SE).
  - Bandwidth: median heuristic on **512 independent native calibration generations** (seed 62499), never on evaluation outputs. σ² = 493.1.
- **MAUVE.** Official `mauve-text 0.4.0`, MAUVE_RESULTS.md settings: features as input, 90% PCA, automatic buckets (102), five k-means restarts, scaling 5.
  - Each arm (1,024) is compared with the first 1,024 real chunks; the real second half is the baseline.
  - Algorithm seeds 25 (primary), 26 and 27. The min–max over seeds is not a confidence interval.
  - Run on the login-node CPU from the saved features.
- **Generations.** Fresh seed 62403, n = 1,024. Arms: native, +.2 at depth 9 (pre-registered), depth 10 raw and rms (post-hoc best from the OWT sweep), native 2-step and 4-step.

**Result.**

| Arm | Evals | GPT-2 PPL, ratio [95% CI] | Qwen3 PPL, ratio [95% CI] | MMD² (Δ to native ± SE) | MAUVE s25 [s25–27 range] | Repeat-2 / distinct-2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real second half | – | 15.04 (real) | – | – | .967 [.962, .971] | – |
| Native | 1 | 163.19 | 247.38 | .1820 | .0087 [.0070, .0087] | 11.88% / .215 |
| Guided $d=9$ | 1 | 154.89, .949 [.946, .952] | 241.50, .976 [.973, .980] | .1416 (−.0405 ± .0013) | .0106 [.0106, .0168] | 11.63% / .244 |
| Guided $d=10$ raw | 1 | 154.25, .945 [.943, .947] | 236.48, .956 [.953, .959] | .1593 (−.0227 ± .0012) | .0116 [.0101, .0116] | 11.89% / .228 |
| Guided $d=10$ rms | 1 | 154.69, .948 [.945, .951] | 241.30, .975 [.972, .979] | .1437 (−.0383 ± .0015) | .0134 [.0121, .0144] | 11.81% / .244 |
| Native 2-step | 2 | 136.79, .838 [.835, .841] | 208.18, .842 [.838, .845] | .1389 (−.0431 ± .0016) | .0250 [.0167, .0250] | 11.54% / .234 |
| Native 4-step | 4 | 119.27, .731 [.728, .734] | 181.80, .735 [.731, .739] | .1137 (−.0683 ± .0018) | .0388 [.0388, .0423] | 11.71% / .242 |

**Interpretation.**
- At n = 1,024, guidance improves OWT on every metric: both PPL scorers, MMD to held-out real text (about 30σ of the fixed-reference SE), lower repetition and higher diversity.
- Depth-9 guidance closes 94% of the native-to-2-step MMD gap (−.0405 vs −.0431), but only a third of the PPL gap.
- The post-hoc depth-10 raw arm has the best PPL. Its MMD gain is only about half of depth 9's, because it changes fewer tokens (7.1% vs 13.1%). The pre-registered depth 9 is therefore not dominated on OWT.
- MAUVE is very low for all generators (native .009 vs real .967), so FMLM-B OWT samples are far from real text in this feature space. Guidance raises it slightly (.009 → .011–.013 at seed 25). The seed ranges of native and guided are close and partly overlap (d9 range .0106–.0168 vs native .0070–.0087), so the MAUVE ordering of guided vs native is weak. 2-step (.025) and 4-step (.039) are clearly higher.

**Supported claims.**
- On OWT, late-update guidance moves samples toward held-out real text (MMD) as well as improving PPL with two scorers, at n = 1,024.
- On OWT it is not a substitute for 2-step sampling. 2-step is better on PPL and MAUVE, and similar to guidance on MMD.

**Not supported.** A MAUVE-level quality improvement from guidance.

**Limitations.** One generation seed. MMD uses one feature space (GPT-2 Large) and one bandwidth rule. MAUVE uses the low-sample regime with 1,024 per side, where faiss warns about too few points per centroid; the same regime is used in MAUVE_RESULTS.md. All OWT generators are far from real text.

**Paper candidate.** Main-text row(s) for OWT, combined with the (c) table as an n = 1,024 OWT quality–cost table. MAUVE seed ranges go in the appendix.

## (e) Reference-depth sweep on compressed LM1B models (review 2)

**Hypothesis.** If guidance depends on the depthwise stage structure, a compressed model that keeps that structure (private block 6) should show the release's depth profile: early references hurt and late references help, possibly with the best reference shifted toward its own peak at depth 7. A model without the structure (alternating) should have no useful reference depth.

**Protocol.**
- Job 242018 (beta_test, 4× GB200, burst, exit 0). Code: `guidance_depth.py sweep --model {release,sbs,sbs_s1,sbs_s2,alt}`, [slurm/guidance_followups.sbatch](slurm/guidance_followups.sbatch).
- Inputs: the same 384 LM1B noises as the compress+guide run (seed 62301). Models: the release, private block 6 with training seeds 0/1/2 (`results/compress/lm1b_tied_struct_K12_g2b6{,_s1,_s2}`), and alternating (`lm1b_tied2_alt_K12`). EMA weights.
- Guidance $s=\ell_{12}+.2(\ell_{12}-\ell_d)$ on each model's own top-32 final candidates, $d=0..11$.
- **Raw** uses the natural update. **Equal budget (rms)** rescales each position's centered update to **that model's own** depth-9 raw update RMS at that position.
- Scorers: GPT-2 Large (FP32) and Qwen3-0.6B, with paired sequence bootstrap.
- MMD² to held-out LM1B uses **the Table 2 reference and bandwidth**: `results/continuation_20261103/native_attention_repair_real_reference`, 2,048 chunks, σ² = 558.077, fixed-reference paired jackknife SE. The earlier compose run (job 241417) used the same reference and σ², so its MMD numbers are directly comparable.
- The release sweep reproduces the earlier release numbers on these inputs (d9 ratio .913).

**Result: GenPPL ratio to the same model's native output (GPT-2 Large; Qwen3 in the text).** Native GenPPL: release 204.85, private s0/s1/s2 230.59/230.22/232.02, alternating 201.24.

| d | Release raw | Release rms | Private s0 raw | s1 raw | s2 raw | Private s0 rms | s1 rms | s2 rms | Alt raw | Alt rms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.122 | 1.036 | 1.214 | 1.216 | 1.222 | 1.050 | 1.053 | 1.048 | 1.207 | 1.014 |
| 1–6 (range) | 1.026–1.046 | 1.045–1.062 | 1.083–1.098 | 1.086–1.100 | 1.086–1.098 | 1.065–1.099 | 1.064–1.099 | 1.060–1.095 | 1.027–1.055 | 1.010–1.023 |
| 7 | .938 | .939 | **.785** | **.774** | **.773** | **.856** | .860 | .851 | 1.016 | 1.011 |
| 8 | .924 | .927 | .818 | .811 | .809 | .859 | .861 | **.850** | 1.019 | 1.014 |
| 9 | **.913** | **.913** | .863 | .862 | .855 | .863 | .862 | .855 | 1.000 | 1.000 |
| 10 | .927 | .927 | .918 | .917 | .911 | .869 | .862 | .857 | 1.008 | 1.011 |
| 11 | .959 | .948 | .964 | .966 | .964 | .876 | .865 | .861 | **.991** | **.985** |

Intervals (all in `results/guidance_followups/job_242018/sweep_*/paired.json`):
- Release d9: [.901, .926].
- Private s0: d7 raw [.773, .797], d9 [.853, .872], d7 rms [.847, .866].
- Alternating: d9 [.992, 1.009], d11 raw [.984, .998], d11 rms [.977, .993].
- Qwen3 gives the same ordering. Private raw d7 is .770/.755/.746 and d9 .856/.858/.844; alternating d11 is .985/.973 (raw/rms).
- Every d ≤ 6 interval lies above 1 for all five models in both variants.

On the private models the raw d7 update is 1.8× the depth-9 update RMS (d8 1.4×, d10 .63×, d11 .29×). At equal budget, d7–d11 are within 3% of each other for every seed.

**MMD² and diversity.**

Δ is the change from the same model's native output, with fixed-reference SE. Native MMD² is .0688 for the release, .1158/.1163/.1172 for private, and .1301 for alternating.

| d | Release raw Δ | Release rms Δ | Private s0 raw Δ | Private s0 rms Δ | Alt raw Δ | Alt rms Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | −.0218 | −.0171 | −.0251 | −.0135 | −.0277 | −.0099 |
| 1–6 | −.0095 to −.0150 | −.0137 to −.0165 | −.0116 to −.0174 | −.0115 to −.0132 | −.0126 to −.0173 | −.0101 to −.0116 |
| 7 | −.0195 | −.0221 | −.0202 | −.0108 | −.0128 | −.0114 |
| 9 | −.0215 | −.0215 | −.0107 | −.0107 | −.0110 | −.0110 |
| 11 | −.0069 | −.0201 | −.0028 | −.0092 | −.0051 | −.0087 |

SEs are .0005–.0021, so every Δ is clearly nonzero. Seeds 1 and 2 match seed 0 within about .002.

| Diversity | Native distinct-2 / repeat-2 | Late refs (d=7–11) | Early refs (d≤6) |
| --- | --- | --- | --- |
| Release | .485 / 2.20% | distinct-2 .494–.520 | .513–.550 |
| Private (3 seeds) | .422–.424 / 2.45–2.48% | distinct-2 **falls** to .402–.422, repeat-2 **rises** to 2.52–2.99% | distinct-2 rises to .458–.504 |
| Alternating | .375 / 2.84% | distinct-2 rises to .382–.399 | .402–.455 |

Entropy curves (native head, d=0..12):
- Release: min .37 at 9, then rises to 1.36.
- Private (all seeds): min .49 at 7, monotone rise to 1.85–1.86; token-scale-matched min .40–.41 at 7.
- Alternating: oscillating, min 1.94 at 10 (matched min 1.64 at 10).

**Interpretation.**
1. **Alternating has no useful reference depth.** Every reference within d=0–10 is ≥ 1.000 under GPT-2. The best is d11 (.991 raw, .985 rms), a gain of 1–1.5%, compared with 8.7% for the release and 14–23% for private. This is consistent with its missing stage structure.
2. **On private, the best raw depth does move to 7**, its own entropy minimum, in all three seeds (.785/.774/.773). This is largely a magnitude effect: the d7 update is 1.8× larger, and at equal budget d7–d11 are nearly flat (.850–.876). In both the release and private, the boundary between harmful and useful references lies between depths 6 and 7. In the private model this is right after its private block.
3. **The MMD gain is not depth-structured in compressed models.** At equal budget, early references (which raise GenPPL) lower MMD as much as late ones in private (−.012 to −.013 vs −.009 to −.011) and in alternating (−.010 to −.012 everywhere). Only the release shows a modest late advantage at equal budget (−.020 to −.023 vs −.014 to −.017). In compressed models, MMD falls under almost any candidate-reweighting perturbation, so the MMD gain is not evidence for the bridge.
4. **On private, every helpful late reference reduces diversity.** The more GenPPL improves, the more repetition rises (d7: repeat-2 2.98%, distinct-2 .405). On the release and alternating, guidance raises diversity.
5. **Training seeds agree** within about 1% at every depth.

**Supported claim for Sec 5.1.**
- The GenPPL effect of the fixed rule tracks preservation of the late stage structure. Private keeps the release's depth profile (early references hurt, late help, boundary at 6→7, best raw reference at its own peak). Alternating has no useful reference.
- The accompanying MMD reduction is similar across compressed layouts and reference depths, so it does not support the bridge.
- On private, the GenPPL gain comes with lower diversity.

**Limitations.** LM1B only, with one noise set (384). The raw comparison across depths is confounded with update magnitude. MMD uses one feature space.

**Paper candidate.**
- Appendix figure: GenPPL ratio vs reference depth for release / private (3 seeds) / alternating, raw and rms, with distinct-2 as a second row.
- One sentence in Sec 5.1.

## (f) MMD² contrast uncertainty for Table 2

**Protocol.**
- Paired fixed-reference jackknife SE, deleting the same generated noise from both arms with the real set held fixed. The normal 95% interval is Δ ± 1.96 SE. Code: [guidance_followups.py](guidance_followups.py) `mmd-se`.
- LM1B: the confirm tokens of job 241417 (seed 62401, n = 384) were re-featurized with the unchanged scorer (GenPPL and MMD reproduce Table 2 exactly), against the Table 2 reference with σ² = 558.077.
- OWT: saved features of job 241421 (n = 1,024), against the held-out OWT reference with σ² = 493.12.
- Output: `results/guidance_followups/job_242018/table2_mmd_se_{LM1B,OWT}.json`.

| Contrast | LM1B Δ MMD² [95%] | OWT Δ MMD² [95%] |
| --- | ---: | ---: |
| Guided − native | −.0214 [−.0239, −.0189] | −.0405 [−.0431, −.0378] |
| 2-step − native | −.0205 [−.0232, −.0178] | −.0431 [−.0463, −.0399] |
| 4-step − native | −.0338 [−.0368, −.0308] | −.0683 [−.0719, −.0647] |
| Guided − 2-step | −.0009 [−.0037, +.0020] | +.0026 [−.0003, +.0056] |
| Guided − 4-step | +.0124 [+.0096, +.0153] | +.0279 [+.0246, +.0311] |

Guided and 2-step are statistically indistinguishable on MMD in both corpora. 4-step is closer to held-out text than guided in both.

## (g) Qualitative paired samples

**Rule, fixed before looking at any text:**
- From the evaluation seed (LM1B confirm seed 62401; OWT seed 62403), take the first 8 inputs.
- Add the 2 inputs with the lowest and the 2 with the highest per-token GPT-2 Large NLL change (guided − native).
- Show the same source-token span for both arms: the first 48 positions on LM1B, the first 64 on OWT. Source special tokens are removed.
- Changed positions are bracketed in the JSON and `\textbf` in LaTeX. Curly quotes become ASCII, U+FFFD becomes `?`, and newlines become `$\vert$`.
- The snippets compile with tectonic.

Files:
- `results/qualitative/samples.json` (text, selection tag, NLL change, changed fraction)
- `results/qualitative/LM1B_samples.tex`, `results/qualitative/OWT_samples.tex` (12 pairs each)

Observations, with no cherry-picking beyond the rule:
- Guidance mostly replaces function-word or off-topic fillers with content words that fit the local context. Examples: LM1B "of [is]" → "of [course]"; "washington of [four state]ing" → "of [wrongdo]ing". OWT "[Iraq]", "[Bush]".
- It also sometimes produces fragments or odd subword joins. Examples: LM1B "sc[##rumical]"; OWT "[$orneys]", "home[opathic]".
- The highest-NLL-change examples are mostly such fragment substitutions.
- About 6–22% of the shown positions change.
