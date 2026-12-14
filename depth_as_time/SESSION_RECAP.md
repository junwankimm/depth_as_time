# Session recap (working doc, 2026-11-30)

Handoff snapshot for the Claude session that takes over from Codex (11-02 → 11-30). Repo docs are ground truth; this file only indexes them. Paths are relative to `depth_as_time/` unless noted.

## Project question

Does *Depth as Time* (arXiv 2610.03626: one-step image generators refine across layers, with denoise-then-renoise) appear in one-step **language** generators? If it does, how can the observation be used? Models: FMLM-B (LM1B, OWT; one-step flow map distilled from FLM, arXiv 2602.16813) and ELF-B-PD-owt-torch (EMA; T5 latent, denoiser pass + decoder pass through the same 12 blocks, arXiv 2605.10938).

User framing (do not drift): analysis first, methods are natural follow-ups. Compression is not the goal in itself. Judge it by parameters at matched quality, with 12 calls acceptable. Avoid over-engineering and gains of a few percent obtained by tuning. Every claim needs a "why it matters".

## Analysis findings

### FMLM (main model)
- **Endpoint refinement (image paper Fig. 1/2 criterion).** Normalized distance to the model's own final prediction falls with depth. It is back-loaded: about 0.77 (LM1B) and 0.67 (OWT) at half depth, against 0.24 for FLM. Native, fitted-affine and final-trained heads agree, and a random head does not reproduce the curve. `paper.tex:59-69`, README §2.1/2.6.
- **Stages, not a smooth noise level.** The readout goes seed → marginal blur (depths 2–6) → abrupt commit (LM1B depth 7, OWT depth 5) → over-sharpen → soften. README §2.2, §2.11.
- **Token commitment** (`c_i` = first depth from which the argmax stays final). Introduced 2026-10-22 as language-specific analysis "A", implicit unmasking ordered by confidence (README §2.12, `probe_commit.py`). The image paper has no counterpart (0 mentions in `papers/2610.03626.txt`). The largest cohort is at depth 7 (LM1B) and 5 (OWT). Commitment uses argmax only, so it is invariant to logit scale and also confirmed with fitted readouts.
- **Sharpen-then-soften (renoise analogue).** Under the native head, full-query entropy is lowest at depth 9 (LM1B .36→1.34, OWT .55→2.04). For a short query (τ=.1), clean-token NLL reaches a late minimum, then rises. `paper.tex:84`.
  - **Re-measured 2026-11-30 with per-token logit-norm matching** (`LATE_REFINEMENT_RESULTS.md:70-83`). LM1B keeps the depth-9 minimum and the short-query reversal (+.76 NLL). On OWT the minimum moves to depth 11 (a residual rise 1.666→2.035 at 11→12 remains), and the short-query reversal **flips sign** (−1.0 NLL, still improving). The fitted readout places the OWT minimum at depth 5. Conclusion: the "common depth-9 confidence peak" and the "short-query renoise" hold on LM1B only. On OWT they depend on the native head's score scale.
- **Teacher-time correspondence is weak.** Lexical timing on other inputs explains almost all of the depth↔solver-time alignment (paper §3.4, Table 1). Choosing a layer by requested solver time gains about 0 pp, against +28 pp for the FLM positive control. The Gaussian-noise term adds nothing to the simplex mixing fit (`LATE_REFINEMENT_RESULTS.md:97`).

### ELF+PD (second model; not in the paper draft yet)
- **Old verdict ("depth-as-time weak in ELF")** came from calibrated teacher-time matching, where every student layer maps to teacher query 8 (`MECHANISM_AUDIT.md:75`). That test is stricter than the image paper's Fig. 1/2.
- **Re-measured 2026-11-30 with the image-paper criterion on continuous latents, without the decoder** (`ELF_TRANSFER_RESULTS.md:13-19`). The denoiser refines toward its own endpoint, non-monotonically. Normalized distance is 1.00 (L1) → .68 (L4) → .84 (L8) → .58 (L11). Over L4→8 the direction keeps improving while the norm grows. An independent affine readout gives the same curve, and a random readout does not. Projecting the noise onto the 128-d input row space makes signal–noise mixing explain more (.93 → .855, block 1 .917 → .718). The noise coefficient decays from .81 to .16 with depth.
- **Neither "renoise" signal in ELF survives scale control.** Denoiser readout entropy rises at 11→12 (+.354), but norm-matching x11 turns this into −.036 (`ELF_TRANSFER_RESULTS.md:9`); x11 has 2.38× the endpoint norm. Decoder-internal entropy is lowest at depth 9. With per-sequence norm matching the minimum moves to depth 10. With per-token matching, entropy decreases monotonically over 9→12 (`ELF_TRANSFER_RESULTS.md:21`). Actual token revisions across decoder depth persist: the depth-9 early exit gives PPL 215.66 vs 128.21.
- **Context cuts.** Removing denoiser context after 8 blocks keeps 12.7% of tokens, against 64.4% for a decoder cut, so substantial contextual computation happens late in the denoiser (`MECHANISM_AUDIT.md:225-233`).

## Methods

### M1: block reuse placed by commitment (paper §5)
- LM1B: 2 stored blocks, 12 calls, depth clock (as in the image paper's App. C), 150k distillation updates. Shared ×11 with a private block at position 6 (S B6 S) reaches **75.0%** agreement with the released model, against **68.6%** alternating (the image-paper style) and 65.7% contiguous. Parameters are 62.66M vs 139.34M (−55%). This matches untied 4 blocks (77.92M) at 75.0%. Three training seeds give 75.1 ± 0.1. `paper.tex:211-232`, README §2.10. Original choice of block 6: block-substitution irreplaceability (README §2.9) plus the depth-7 jump. The commitment rule (mode of `c_i` → `b* = d*−1`) was formalized later (Nov) and recovers the same block.
- Caveats. Canonical clean GenPPL (GENPPL_PROTOCOL_AUDIT.md; legacy special-token protocol gave 123.6/106.7/116.8): private 231.0 vs alternating 199.0, release 208.7. Alternating is lower but has lower entropy (4.02 vs 4.08 vs 4.15). The full-block result is LM1B only. OWT evidence covers only the MLP-only and width variants: the private-MLP neighbor test (+8 pp) and the 12-position width sweep (nominated block ranks 1/12, +2.59 pp over block 2, the next best). Source×recipient factorial: the gain partly reflects compatibility between the inherited MLP and its position (`paper.tex:245-271`).
- ELF transfer: the placement rule **did not transfer** in frozen screens (`ELF_TRANSFER_RESULTS.md:85-102`). Commitment peaks at the terminal block (23% at depth 12), but the middle block is far more replacement-sensitive. A fixed donor replacing block 6 keeps 5.0%, against 48.0% for block 11. Frozen two-block layouts keep <0.2%. No trained ELF compression was run. ELF shares blocks across denoiser and decoder, so any compression must also retrain the decoder's use of them.

### M2: late-update amplification (paper §4)
- Rule: `ℓ12 + α(ℓ12 − ℓ9)` on the final top-32 candidates, α = .2, one 12-block pass plus one extra head application.
- LM1B GenPPL (GPT-2 L): 204.85 → **187.09** (−8.7%, n=384). OWT: 166.21 → **157.95** (−5.0%, n=48). α .1 and .2 both help; .3 trades PPL for diversity. Qwen3 rescoring agrees (219.74 → 198.71). MMD² improves, repetition is unchanged.
- Controls (LM1B n=192, `LATE_REFINEMENT_RESULTS.md:13-23`): depth-9 early exit 493.62; 11→12 update 194.74; 6→9 update 254.49; position-shuffled 215.97; reversed 248.90. Same-noise agreement with the 128-step FLM *drops* 47.26 → 46.62, so the gain is in distribution quality, not teacher fidelity.
- B200 batch-1 latency: +5.9% (LM1B), +10.9% (OWT). Batch 8 is excluded from the paper per the user.
- **Survives logit-scale control.** With a scale-matched depth-9 anchor and equal update budget: LM1B 206.40 → 186.35, OWT 163.89 → 155.03. Qwen3 also improves (`LATE_REFINEMENT_RESULTS.md:85-95`).
- Prior art: DoLa (layer-contrast decoding, AR), autoguidance. Novelty claim: the depth trajectory of a one-step parallel generator picks the window and direction.
- **ELF transfer** (`ELF_TRANSFER_RESULTS.md:23-83`):
  - Decoder `ℓ12 + α(ℓ12−ℓ9)`: about 1% at α=.1 (ratio .988/.989). α=.2 is not significant (.994 [.988, 1.001]) and α=.3 hurts. Qwen3 scores it *worse* (200.25 vs 198.25).
  - Latent tokenwise analogue `x12 + .2(x12 − x11)`: no PPL gain, repeat-2 +1.3–1.75 pp.
  - Sequence-mean latent guidance: scale-matched gives −6–7% (GPT-2) and −11% (Qwen3). Most of this is reproduced by adding the endpoint's own mean, `x12 + .2·mean_i(x12)` (−5% / −10%), so the gain is **not depth-specific**. The simplest depth-linked form, raw `x12 + .2·mean_i(x12 − x11)`, gives −1.6–1.9% (GPT-2), −4.3–4.8% (Qwen3), with lower repetition.

## What the paper draft claims now (`papers/depth_as_time_paper/paper.tex`, 8 pp)
- Title: "Depthwise Refinement in One-Step Language Generation". Content is FMLM only; **ELF is absent**.
- §3.1: progress toward the endpoint. §3.2: sharpen-then-soften, entropy minimum at depth 9 "in both models", short-query renoise analogue. §3.3: commitment cohorts (7/5). §3.4: little solver-time specificity.
- §4 (M2): motivated by §3.2. "Depth 9 is selected from the archived full-query entropy curves" (`paper.tex:140`).
- §5 (M1): motivated by §3.3. Two-block table, MLP factorial, width sweep.
- Discussion: the two methods use different parts of the trajectory.

## Open issues / claims that need revision
1. **§3.2 on OWT.** `paper.tex:17, 26, 80, 84, 286` assert a depth-9 confidence peak and late softening in both checkpoints. After per-token logit-scale matching this holds for LM1B only. On OWT the minimum is at 11, with a small 11→12 rise, and the short-query reversal disappears. Options: state the LM1B result with the scale control, report OWT honestly as head-scale-dependent, and motivate the OWT anchor as transferred from LM1B. M2's OWT gain is unaffected.
2. **M2 motivation wording.** "Confidence peak selects the reference" is fully supported only on LM1B, where the 11→12 control is worse than 9→12. On OWT, depth 9 is not the scale-robust peak. An anchor-depth sweep on OWT decides whether the principle survives (see proposals).
3. **ELF narrative for the paper, if included.** The geometry part of depth-as-time holds: endpoint refinement in latents, plus an early noise contribution once projected to the input subspace. There is no robust renoise/sharpen-soften in either pass. This explains why M2 has nothing to amplify. The commitment placement rule does not transfer frozen: terminal commitment ≠ sharing sensitivity. ELF mean-latent guidance is a generic trick, not a depth result.
4. **M1 + M2 composition**: untested.
5. Older repo docs (MECHANISM_AUDIT, CONTINUATION, PAPER_CLAIM_MAP) still carry the "ELF depth-as-time weak" framing. They should be read as teacher-time-matching results only.

## Pointers
- State/memory: `/mnt/home/awg4562/.claude/projects/-ddn-scratch-nyu-awg4562-flm/memory/`. Transcripts: `/ddn/scratch/nyu/awg4562/tmp_recap/` (HANDOFF.md, codex_tail_2026-11-30.txt).
- Analysis: `README.md` (historical §2), `MECHANISM_AUDIT.md`, `SOLVER_QUERY_RESULTS.md`.
- M2: `LATE_REFINEMENT_RESULTS.md`, `late_refinement.py`, `late_refinement_quality.py`, `probe_logit_scale.py`, `benchmark_late_readout.py`.
- M1: README §2.9–2.10, `compress.py`, `eval_compress.py`, checkpoints `results/compress/lm1b_tied_struct_K12_g2b6{,_s1,_s2}/last.pt`, `lm1b_tied2_alt_K12/last.pt`. MLP/width follow-ups: `NATIVE_ATTENTION_COMPLEMENT.md`, `COMMITMENT_POLICY_RESULTS.md`, `CONTINUATION_RESULTS.md`.
- ELF: `ELF_TRANSFER_RESULTS.md`, `elf/` (probe_transfer.py, probe_depth_geometry.py, elf_common.py), `slurm/elf_transfer.sbatch`.
- Paper: `papers/depth_as_time_paper/` (paper.tex, make_figures.py, BUILD.txt). Older 4-page draft: `papers/depth_as_time_short/`.
- Runner: `slurm/run.sbatch` (beta_test, 1 GPU, NGC pytorch sqsh + venv `/ddn/scratch/nyu/awg4562/envs/flm`).

## 2026-12-01 GPU results (plan item 2; details in GUIDANCE_DEPTH_RESULTS.md)
Job 241417 (4x GB200, burst, all workers exit 0). Native and depth-9 tokens on the archived seeds reproduce the earlier arrays exactly.
- **(a) Anchor sweep, d = 0..11, raw and equal-budget rms.** Utility is phase-dependent.
  - Every anchor at d <= 6 hurts (ratio > 1) on both datasets, with both scorers, raw and rms.
  - d = 7..10 helps. d = 11 helps little.
  - LM1B: post-hoc best is 9 = pre-registered (.905). Fresh seed: d9 .920 [.907, .933].
  - OWT: post-hoc best is 10 (raw and rms). Fresh seed: d10 vs d9 is .992 [.987, .998] (GPT-2) and .977 (Qwen3) raw, ≈.995 rms.
  - OWT scale-matched entropy minimum is 11, and d11 is nearly useless (.991). So "scale-controlled confidence peak picks the anchor" is refuted on OWT. Supported wording: the final-quarter update (anchors 8–10).
- **(c) Same protocol, fresh seeds.**
  - LM1B: guided 1-step 188.89 vs native 2-step 188.41, ratio 1.003 [.987, 1.019]; Qwen3 1.007; MMD .0547 vs .0556. Latency 9.97 vs 19.61 ms (native 9.33, GB200 batch 1). Guided matches 2-step on LM1B.
  - OWT: 2-step 136.2 vs guided 155.5 (1.141 [1.132, 1.151]). Guidance recovers only about a third of the 2-step gain.
  - 4-step beats guided on both datasets.
- **(d) Compress + guide (LM1B, n = 384).**
  - S-B6-S: 230.59 → 198.92, ratio .863 [.854, .872]. Its late-update cosine with the original is .68 (shifted baseline .12). Sharpen–soften is preserved with the peak at 7.
  - Alternating: 201.24 → 201.31, ratio 1.000. Its late-update cosine is .12, and its entropy oscillates with no stage structure.
  - The methods compose, as the analysis predicts. Guided S-B6-S GenPPL is below the native original (.971 [.953, .990]), but its MMD and diversity are worse.
- **(b) OWT distributional evaluation (job 241421, n = 1,024, held-out OWT train[-100000:]).**
  - Guided d9 vs native: GPT-2 .949 [.946, .952]; Qwen3 .976.
  - MMD² .182 → .142 (Δ −.0405 ± .0013), essentially the same as 2-step (.139).
  - MAUVE .009 → .011 (weak; seed ranges overlap). 2-step reaches .025 and 4-step .039.
  - Post-hoc d10 raw has the best PPL (.945) but only half of d9's MMD gain.
  - Guidance gives a real OWT distribution shift, but it does not replace 2-step.

Claims to revise from these results:
- Do not claim the (scale-controlled) peak picks the optimal anchor.
- Claim "the final-quarter late update is useful; earlier-stage anchors hurt; depth 9 is pre-registered and optimal on LM1B, near-optimal on OWT".
- Claim "matches 2-step on LM1B only".
- Add the composition result.

## Prepared code (A/B superseded by job 241417)
`late_refinement_compose.py` (compress + guide) ran inside job 241417 as experiment (d); `slurm/late_refinement_compose.sbatch` is superseded by `slurm/guidance_depth.sbatch`. The OWT anchor experiment (B) is subsumed by (a). Only QoS burst is available, and it requires 4 GPUs.

## 2026-12-01 review-2 follow-ups (job 242018; GUIDANCE_DEPTH_RESULTS.md sections e–g)
- **(e) Reference-depth sweep on compressed models.** Seed 62301, n = 384. MMD uses the Table 2 reference with σ² = 558. The equal budget is each model's own depth-9 RMS.
  - Alternating has no useful depth. Every d ≤ 10 gives ≥ 1.000; the best is d11 at .991 raw / .985 rms.
  - Private (seeds 0/1/2 agree within about 1%):
    - Raw best is d7: .785/.774/.773; Qwen3 .770/.755/.746.
    - At equal budget d7–11 are flat (.850–.876), so the shift to 7 is mostly the larger d7 update (1.8×).
    - d ≤ 6 hurts in all models.
  - The MMD gain is **not** depth-structured in compressed models. At equal budget, early references, which raise GenPPL, lower MMD as much as late ones. Alternating's MMD also falls at every depth.
  - On private, helpful late references reduce diversity: d7 repeat-2 2.98%, distinct-2 .405, against native 2.46% / .422.
  - Sec 5.1 should claim only that the GenPPL effect tracks late-structure preservation.
- **(f) Table 2 MMD SEs.**
  - Guided − native: LM1B −.0214 [−.0239, −.0189]; OWT −.0405 [−.0431, −.0378].
  - Guided − 2-step: LM1B −.0009 [−.0037, .0020]; OWT +.0026 [−.0003, .0056]. Indistinguishable.
  - Guided − 4-step: LM1B +.0124; OWT +.0279. 4-step is better.
- **(g) Qualitative samples.** `results/qualitative/` holds 12 + 12 pairs selected by a fixed rule: first 8, plus 2 lowest and 2 highest NLL change. Changed tokens are bolded. The LaTeX compiles.
