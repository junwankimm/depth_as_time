# Mechanism-guided iteration plan

> Use executing-plans for root integration and independently owned agent tasks for the two probes.

**Goal:** Test whether depth-as-time yields a simple useful compression structure, while distinguishing ELF intermediate-state information from its final answer.

**Architecture:** Reuse the existing backbones, distillation loss and teacher trajectory. No new architecture family, learned time warps, extra nonlinear probes or large training sweep. Fix one-step AdaLN inputs into per-slot vectors, share attention/MLP modules, and preserve exactly one predeclared MLP slot. ELF uses ordinary ridge to recover the two teacher inputs and tests continuation against answer/input controls.

**Tech stack:** Existing PyTorch/NumPy, local checkpoints and Slurm container.

**Spec:** User explicitly requests continued autonomous iteration, meaningful results, no over-engineering, preserving depth-as-time motivation. Choices below are the agent's experimental decisions, not claims of results.

## Constraints and decisions

- Small 1-GPU beta_test jobs only, account ny_sainingxie_advancing, qos=test. Estimate runtime from smoke before follow-up; no expensive/multinode production without approval.
- Preserve existing files/results. New artifacts have separate directories. No unnecessary commits/worktrees.
- Fixed evaluation seeds and matched optimization/data budgets across controls. Do not tune on final test.
- Report whole-model and repeated-block parameters separately. Sharing reduces parameters, not necessarily FLOPs or latency.
- Positive evidence must survive matched controls and a second seed or longer run. Negative evidence narrows the claim rather than prompting elaborate repairs.

## Task A: Minimal component sharing

Files: depth_as_time/component_share.py and tests/test_component_share.py.

- [x] Test fixed AdaLN folding, shared parameter identity, immutable teacher, correct parameter counting, partial-batch metrics and deterministic resume.
- [x] Preserve teacher forward block code. Share attention across depth; share MLP across depth except optional fixed anchor. Keep small per-slot norms and fixed-condition AdaLN vectors; no clock MLP. Frozen embedding/head/task conditioning.
- [x] Exact untied-folded control before training. Train all-shared and anchor=5,6,7 with same seeds/budgets using existing normalized hidden loss + endpoint KL. Initial fixed donor=5 for shared modules, with no test-based initialization search.
- [x] Save initial/final held-out per-sequence KL/agreement, parameter counts, training curve, checkpoints with optimizer/generator state for explicit resume. Optional full-model anchored/attention-only sharing follow-up only if results justify it.

## Task B: ELF paired-state handoff

Files: depth_as_time/elf/probe_paired_handoff.py and tests/test_paired_handoff.py.

- [x] Train-only centering and validation ridge selection; sequence split40/12/12 for n64. Fixed steps8,16,32 of64, layer3 and12, plus input layer0 and final student-answer baselines.
- [x] Fit both z_k and previous xhat; evaluate actual held-out teacher continuation on full sequences. Include exact pair and exact z plus zero SC controls. Score each source/time separately, no best-test selection.
- [x] Compare hidden and answer relative linear recovery using equal protocol (not a conditional-information test); report recovery and endpoint metrics, not raw oracle success as evidence of recoverability.

## Integration and iteration

- [x] Run unit/syntax checks and small container smoke, verify actual controls.
- [x] Run bounded first pilot for both tasks. Inspect early curves before scheduling longer runs.
- [x] Use bounded confirmation before architecture changes: larger-data ELF, longer/two-seed FMLM, and one fixed initialization control motivated by existing results.
- [x] Independent scientific/code review; archive executed sources and summarize evidence with limits in MECHANISM_AUDIT.md.

## Review focus

Fixed-condition folding must reproduce bf16 operations; shared modules must be physically shared; teacher weights must remain frozen and unchanged. No hidden-state array should accidentally retain the full GPU trajectory. Paired-state regression must restore position means and use previous rather than current teacher prediction. All GPU work, including ridge, runs inside Slurm.

## Completed evidence

- OWT component replication222264 corroborates transition-local MLP sensitivity; identical-donor excess damage is30.21pp LM1B and21.92pp OWT.
- Exact smoke failures exposed batch-dependent bf16 effects; same-shape folding and pad/trim fixed them without tolerance relaxation. Final container suite46/46 passed.
- ELF paired recovery pilot64seq and confirmation128seq/fourfold fitting tokens found no hidden advantage over answer; stopped this linear handoff branch.
- FMLM500-step pilot followed by3000-step matched comparisons and secondseed. Reserved MLP6 beatsMLP7 by8.92/9.14pp on fresh256seq evaluation. Parameter count59.09M vs139.34M original, same12applications.
- Donor0 initialization follow-up retains direction (+3.86pp) but reduces performance/effect size. No architecture additions after the initial component-sharing model.
- Higher fidelity and entropy are supported, teacher-level quality is not; GPT2PPL tradeoff and inherited-weight/location confound explicitly retained.
- Independent reviewer judged this a meaningful preliminary mechanism-guided compression result, not evidence of calibrated depth=time or language-exclusive semantic computation.
- All launched work completed or was explicitly canceled/replaced by root; no user production jobs touched. Results, source snapshots, plots and current limitations recorded in depth_as_time/MECHANISM_AUDIT.md.
