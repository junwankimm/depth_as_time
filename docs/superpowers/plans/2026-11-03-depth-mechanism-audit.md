# Depth mechanism audit implementation plan

> **For agentic workers:** Use superpowers:executing-plans or independent parallel tasks with ownership below. Verify scientific controls before interpreting outputs.

**Goal:** Develop and pilot diagnostics that distinguish measurement failure, missing ELF state, and FMLM component specialization.

**Architecture:** Add standalone probes without changing the existing probes or historical results. Each probe saves its arguments, checkpoint identifiers, per-sequence measurements, and explicit control results to a new output path. GPU workloads run only through the existing Empire AI container in Slurm.

**Tech Stack:** Python, NumPy for small CPU tests, PyTorch and existing model wrappers for GPU probes, Slurm/Pyxis.

**Spec:** The research proposal in this conversation, approved for development by the user's “그럼 일단 한번 develop 해봐”. This document records the concrete initial scope.

## Global constraints

- Always use Slurm account `ny_sainingxie_advancing`; smoke/pilot uses `beta_test`, `--qos=test`, one GPU, at most two hours.
- Use verified Scratch container and caches from `depth_as_time/slurm/env.sh`.
- Do not overwrite historical artifacts. New JSON outputs refuse existing destinations by default.
- Do not perform production training or claim publication-level conclusions from pilot samples.
- Keep work in the supplied checkout: the sandbox exposes `.git` read-only and existing launch paths target this checkout. Do not change branches or commit through escalation solely for workflow bookkeeping.

## Review focus

1. Sequence-level train/validation/test separation; train-only centering; time and regularization chosen without test scores.
2. Exact-pair teacher restart matches uninterrupted trajectory; reset state is a distinct control, not the reference.
3. Denoiser native-lens-plus-full-decoder views and decoder native-head views are explicitly different instruments.
4. FMLM interventions restore all modules/hooks, reproduce the original on identity substitutions, and label oracle norm matching.
5. Samples in partial batches receive correct weights; seeds, time grids, raw per-sequence metrics and errors are retained.

## Task 1: Time probe calibration (independent)

Files: `depth_as_time/probe_time_calibration.py`, optional dedicated numerical helper, `depth_as_time/tests/test_time_calibration.py`.

- [x] Write/run regression tests for held-out time selection and sequence centering on synthetic data.
- [x] Implement ELF and FMLM adapters with identical ridge protocol, student layers and known-time teacher final-hidden positive controls. Save validation-selected time and independent test R2, full cross-time confusion, input/answer baselines and target cross-prediction.
- [x] Provide explicit reduced smoke configuration and nontrivial held-out pilot configuration.

## Task 2: FMLM transition dissection (independent)

Files: `depth_as_time/probe_transition.py`, `depth_as_time/tests/test_transition.py`.

- [x] Write/run tests covering component selection/restoration, identity and invalid indices.
- [x] Implement whole-block, core-with-recipient-modulation, modulation-only, attention-only, MLP-only substitutions, with optional oracle residual-norm matching.
- [x] Evaluate transition and nontransition recipient slots, save per-sequence KL/agreement and residual diagnostics.

## Task 3: ELF complete pipeline and restart audit

Files: `depth_as_time/elf/probe_pipeline.py`, `depth_as_time/tests/test_pipeline.py`.

- [x] Write/run tests for correct paired-state indexing and per-sequence commit summaries.
- [x] Analyze both denoise and decode depth; expose decoder context-removal intervention with unmodified control.
- [x] Record teacher trajectory paired states during execution and compare exact-pair, zero-SC, answer-state baselines. Exact restart is a numerical gate.
- [x] This first slice validates the paired-state instrument; learned paired-state handoff follows only after time calibration and is explicitly not claimed complete here.

## Task 4: Integration, pilots, review

Files: `depth_as_time/slurm/mechanism_audit.sbatch`, `depth_as_time/MECHANISM_AUDIT.md`.

- [x] Provide bounded serial smoke/pilot launch modes with manifest and distinct outputs.
- [x] Run CPU tests and syntax checks, then one-GPU smoke and bounded pilot if successful.
- [x] Obtain independent scientific/code review and fix important issues.
- [x] Document observed controls/results and remaining hypotheses; no architecture-training claim.

## Progress

- Initial checkout clean. No established test suite found. Existing GPU environment inspected; login Python has no Torch, small CPU tests use existing Scratch analysislib NumPy.
- Slurm read-only query initially blocked by sandbox; escalated query succeeded. Existing user jobs are unrelated and remain untouched.

- Implementation and independent review completed. Review fixes added Slurm guards, nonempty restart validation, teacher-target ridge sources, and 4/2/2 minimum sequence splits.
- Smoke 222210: COMPLETED, 76 s, 25/25 container tests. Pilot 222249: COMPLETED, 285 s on one GB200, 29/29 container tests and all four probes; exact ELF maximum errors zero, FMLM identity controls all passed.
- Executed pilot sources verified against runtime SHA-256 and archived. After the pilot, launcher provenance was extended to archive sources/env/launcher automatically; this metadata-only change received syntax and isolated execution checks.
- CPU summaries and PDF/PNG figures saved under results/mechanism_audit/pilot-222249. See depth_as_time/MECHANISM_AUDIT.md for data, interpretations, and explicit remaining experiments.
- Initial development slice is complete. Learned paired-state handoff, conditional-information probes, and trained component-selective compression remain subsequent research work, not implemented or claimed here.
