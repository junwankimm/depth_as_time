# Poster content — Depthwise Refinement in One-Step Language Generation

Source of truth: `papers/depth_as_time_acl/paper.tex` (+ `appendix_repro.tex`). Every number below
appears in the paper. The exact poster strings live in `tools/build_layout.py` → `LAYOUT.json`;
this file is the editorial plan behind them.

Story: **analysis first.** Depthwise refinement inside one FMLM pass is the contribution.
Guidance and block sharing are two short "the property is usable" panels.
Each panel = one-line headline (the claim) + one figure or table + at most 2–3 short lines.
Only headline numbers; calibration caveats are kept, visibly, next to the claim they qualify.

## Header
- Title: **Depthwise Refinement** / *in One-Step Language Generation* (paper title split over two lines, reference-poster style).
- Authors: Junwan Kim, Hyunkyng Bae; affiliation: New York University (NYU logo from the reference deck); no e-mail, no QR. No venue name or venue logo (this poster is not for a specific venue).
- QR placeholder (paper / code).

## Hero band
- **Hero figure (left):** one LM1B sample, the model's own head applied after every block (logit lens).
  Rows d = 0, 3, 5, 6, 7, 8, 9, 10, 12; columns = token positions 1–17. Pale-blue = already the final token
  and stays; solid blue = commits at this depth. Bracket: d ≤ 6 blur · d = 7 commit · d ≥ 8 refine.
  The row at d = 7 lights up (largest cohort), d = 9–12 keep fixing words ("those", "head", "half", "day", "woman").
- **TL;DR box (right, plum):**
  - Hook: "One network evaluation, twelve blocks." / "Does a one-step LM still **refine** across depth?"
  - TL;DR: "Yes. Inside one FMLM pass, predictions move toward the model's **own** output, tokens settle in
    cohorts at a checkpoint-specific depth, and scores keep changing late. Both properties are **usable**."
  - Setup line: FMLM-B (12 blocks) on LM1B & OpenWebText vs its FLM teacher (128 Euler steps), same Gaussian input.

## Section 1 — Inside one pass: depthwise refinement (main, full width)
1a **Progress comes late in depth.** Fig: remaining distance ρ to own endpoint vs normalized depth / solver index.
   Text: Halfway through FMLM, ρ = 0.77 (LM1B), 0.67 (OWT); halfway through the FLM solver, 0.24.
1b **Readouts sharpen, then soften.** Fig: native-head entropy vs depth, full query τ = 1 and short query τ = 0.1, both corpora.
   Text: Full-query entropy is lowest at depth 9; short queries soften more (readout analogue of denoise-then-renoise).
   **Caveat (kept):** survives per-token logit-scale matching on LM1B; on OWT the peak moves to depth 11 → scale-dependent.
1c **Tokens commit in cohorts.** Fig: newly committed % per depth, LM1B (peak d = 7, 23.7%) and OWT (peak d = 5, 27.5%).
   Text: The largest cohort is checkpoint-specific and precedes the confidence peak.
1d **Depth is not a solver clock.** Fig: gain from choosing a layer per solver query (coverage, pp):
   FMLM ≈ 0 (−0.02 / +0.00) vs FLM positive control +28.2 / +28.6.
   Text: The +0.17 / +0.19 pp depth↔time alignment over a shuffle shrinks to ≈ 0.01 pp under a lexical control.
1e **Takeaway (gold box):** Depth tracks progress toward FMLM's *own* endpoint, not the teacher's solver time.

## Section 2 — Use 1: late-reference guidance
Headline: **Amplify what the last blocks change.**
- Rule (one line): ŷᵢ = argmax over 32 candidates of ℓ₁₂ + α(ℓ₁₂ − ℓ_d); d = 9, α = 0.2 fixed in advance; one pass.
- Fig: GenPPL ratio to native vs reference depth d, LM1B and OWT (natural and equal-budget update).
  Message: early references (d ≤ 6) hurt, late (d = 8–10) help.
- Table (fresh inputs): Native / +guidance / 2-step / 4-step × {GPT-2 GenPPL, MMD², latency ms} × {LM1B, OWT}.
  GenPPL always paired with MMD² (author rule).
- Headline numbers: −8.0% GenPPL on LM1B, −5.1% on OWT, MMD² down on both; LM1B ≈ 2-step at ~½ latency.
- Caveats: OWT GenPPL stays above 2-step (ratio 1.13); the confidence peak motivated d = 9 but does not pick the best depth in general.

## Section 3 — Use 2: commitment-guided block sharing
Headline: **Keep the commitment block private.**
- Diagram: 12 applications; Alternating = A B A B …; Private block 6 = one shared block ×11 + the release's block 6 at the
  commitment transition. Equal storage: 62.7M vs 139.3M params (−55%).
- Table (LM1B, equal storage): Contiguous / Alternating / **Private block 6**, plus release row:
  Agree % ↑, KL ↓, MMD² ↓, Dist-2 ↑, GenPPL (no arrow). 68.6 → **75.0** agreement vs alternating.
- Fig: width allocation — widening the nominated MLP ranks first of 12 in both corpora (block 6 LM1B, block 4 OWT).
- Caveats: GenPPL favors collapsed layouts (read with MMD²/Dist-2). After sharing, guidance helps the private layout
  (GenPPL ratio .863 vs 1.000 alternating) — **this link rests on GenPPL alone**; MMD² falls at every reference depth.

## Footer
- Takeaways (3): (1) one-step ≠ no refinement: ordered progress, cohort commitment, late refinement;
  (2) late score changes are a free guidance signal; (3) the commitment transition says which block to keep.
- Limitations (1–2 lines): two checkpoints of one family (FMLM-B); automatic metrics only; OWT confidence peak scale-dependent.
- References (small): FLM/FMLM (Lee et al., 2026); Depth as Time (Asiimwe et al., 2026); logit lens (nostalgebraist, 2020).
