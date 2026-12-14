# Looped one-step quality pilot implementation plan

> **For agentic workers:** Use superpowers:executing-plans to implement this bounded pilot inline.

**Goal:** Test whether extra internal computation improves a one-step generator while remaining faster than two external FMLM steps.

**Architecture:** Start all three arms from the immutable native-attention/MLP6 100k checkpoint. Compare the original 12-block route, repeating blocks4–7 once (16 calls), and repeating blocks8–11 once (16 calls). Repeated calls reference the exact same parameter objects; preserve all norms, conditioning, head and embedding. Zero-based indices. One input embedding, fixed0→1 condition, one output head.

**Tech stack:** Existing PyTorch/BF16 DIT, ARM64 container and beta_test. New isolated module/tests/result directory only.

**Spec and authorization:** User proposes looped layers to improve quality, requires speed advantage over multi-step, and previously authorized autonomous small experimental iterations. This document fixes the pilot before outputs; no new approval gate or architecture grid.

## Design choices and comparisons

Whole-network repetition spends24 calls and repeats boundaries; selective four-block recurrence spends16. Middle and late routes compare equal extra compute without selecting a favorable region after results. This tests a practical location hypothesis, not uniquely identifies the transitionMLP mechanism. Training-free repetition alone cannot falsify trained recurrence.

All arms receive2000 Adam1e-4 updates, B8, clipped norm1, seed20261106 fresh Gaussian noise, identical initialization, reset optimizer and endpointKL only against the same frozen original FMLM two-step gamma0 output. The12-call arm controls additional training/objective change. Same updates are not same training FLOPs: record both elapsed time and calls. Frozen parent, each untrained route, all trained routes and original1/2/4step outputs use fixed fresh evaluationseed202611061 n256. No checkpoint selection on quality. This short adaptation is not a convergence comparison.

End-to-end GPU generation timing includes fresh vocabulary noise, projections, conditioning, all blocks and final argmax; excludes tokenizer/scorer/loading. B1 andB8, warmup, randomized interleaved40trials, synchronized walltime plus CUDA events, medians/p90 and raw timings. Report memory and runtime versions. Two-step is a strong speed baseline, not assumed quality-equivalent.

Quality: existing source-clean strict GPT2PPL, entropy, repetitions, distinct2, and teacher2 endpointKL/fidelity. Preserve per-sequence arrays and paired bootstrap intervals. No claim of distributional equivalence fromPPL alone. If promising, independent distribution validation follows; no MAUVE on tiny samples.

## Global constraints and review focus

- All CUDA via explicit-account Slurm;1GPU beta_test/test, max20min pilot. Expected.12–.20GPUh; no invented testSU rate. Reserve<2GB new checkpoints; no deletion of old data.
- Check source/parent hashes before and after. Never change shared scientific modules.
- Require route12 bitwise parent logits, actual hook call counts, unchanged parameter identities, nonzero finite repeated-block gradients and no-grad frozen boundaries.
- Sampler must match existing schedule and independent gamma0 formula;1step must equal direct original,2/4 must match reference token/logprob calculations.
- Fixed batch8 for folded parent quality; benchmarkB1 internally consistent, does not claim cross-batch bitwise equality.
- Fresh training streams equal across arms; checkpoint last every500 with optimizer/RNG; final immutable2000 only. Fail loudly on nonfinite quantities.

## Tasks

- [ ] Add CPU route/count and scalar two-step formula tests; observe expected failure before module exists.
- [ ] Implement isolated recurrence, sampler, runtime gates, matched adaptation and evaluation export compatible with existing quality auditor.
- [ ] Run CPU tests and one Slurm smoke before scientific updates. Archive source hashes.
- [ ] Run fixed2000-update three-arm pilot, score existing strict quality protocol, summarize paired evidence and timing.
- [ ] Record outcome and next decision without promoting frozen failure or small-PPL gain into a general conclusion.

## Closest prior

Looped Diffusion Language Models (arXiv2605.26106) already studies selective early-middle recurrence in masked diffusion. LiFT (2610.05538) already scales shared DiT cores with depth targets. Neither recurrence nor compute scaling alone is our novelty; the candidate is progress-informed compute placement under a measured quality–latency constraint in one-step FMLM.
