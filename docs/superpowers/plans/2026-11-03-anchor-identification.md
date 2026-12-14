# Anchor identification and convergence implementation plan

> Execute inline with superpowers:executing-plans; user explicitly authorized autonomous continuation while asleep.

**Goal:** Separate transition-slot location from inherited MLP weights, then test whether the useful compression effect persists with more optimization.

**Architecture:** Retain ComponentShared and the same loss, optimizer, noise and parameter budget. Add only `anchor_init=own|shared`: shared initialization creates an independent clone of the common donor MLP at the reserved slot. Thus all anchors start with identical functions but can learn at different locations. No new adapter or clock network.

**Tech stack:** Existing PyTorch runner, local checkpoints, beta_test 1-GPU Slurm jobs.

**Spec:** Latest user asks for long autonomous iteration, meaningful results without overengineering, preserving depth-as-time motivation. MECHANISM_AUDIT.md identifies inherited-weight/location confounding and unresolved quality/convergence as the next important limitations.

## Constraints and review focus

- Only small 1-GPU jobs, always account ny_sainingxie_advancing and qos=test. No production/multinode jobs. Estimate runtime from measured ~0.05 seconds/step; three 3000-step models ~8 minutes, ~0.14 GPU-hours, excluding startup. Follow-ups bounded individually to <1 GPU-hour.
- Preserve old checkpoints and evaluations; explicit resume must preserve optimizer and noise generator. Legacy metadata means own initialization.
- Shared-init anchor must have equal initial tensors/function, equal counts, and independent storage; teacher remains unchanged. Gate exact real-model outputs before training.
- Evaluation reconstruction must use checkpoint initialization metadata. Resume must reject changed initialization.
- Same training seed/budget/data within each matched comparison. Primary location comparison is slots 6 versus 7; slot 5 is a second neighboring control. Fresh held-out evaluation only after the pilot.

## Tasks

- [x] Add failing CLI/metadata and tensor tests, implement anchor initialization in component_share.py and reconstruction in eval_component_share.py. Run CPU and Slurm tensor tests plus exact initial-function gate.
- [x] Train shared-init slots 5/6/7 for 3000 steps (seed0); inspect effect relative to old own-init runs. Confirm direction with seed1 if supported; a negative result narrows the location-only claim.
- [x] Continue matched own-init/shared-init candidates to 10000 steps, then at most 20000 if convergence/quality remains informative. Retain step3000 artifacts and use checkpointed resumes. No architecture sweep.
- [x] Evaluate original fidelity, GPT2-large PPL and token entropy together, paired sequence uncertainty, and report both positive and negative controls. Archive exact sources and job records; update MECHANISM_AUDIT.md.

Interpretation is conditional: shared-init advantage supports a useful location-specific allocation of capacity; own-init-only advantage supports inherited-specialization/optimization rather than a unique slot. Neither proves depth literally follows teacher time. Stop this branch once these alternatives are distinguished or additional training has diminishing returns.

## Execution ledger

- Initial CLI test failed before implementation; 48/48 container tests passed in job222326. Job222327 shared-init exact output gates all passed; anchor5 reproduces prior own-init/donor5 result exactly. At3000 steps anchor5=.4488525, anchor6=.4487915 (anchor7 still running when this decision was made).
- Job222328 resumes own-init seed1 from3000 to10000 with optimizer/noise preserved; prior3000 checkpoints copied to checkpoint_step3000.pt before resuming. Anchor6 reached .616821 at10000 in development evaluation; anchor7 pending.
- Ruling: near-null shared-init pilot motivates the minimal2x2 slot(6/7) by original MLP source(6/7) comparison. Add only optional anchor_source, and train the two cross-cells at3000 steps; diagonal cells already exist at same seed/budget. Use fresh common evaluation seed20261111, n256, with quality and entropy. Report interaction and source/slot contrasts, not just best cell. Independent reviewer agreed this distinguishes portable weights from source-slot co-adaptation. Add seed1 shared-init replication before interpreting primary6-vs7 difference.
- New source option failed CLI test before implementation; CPU50 tests passed with12 Torch-dependent skips. The next job runs the full container suite before training. Already-running jobs loaded archived anchor_sources_v1; subsequent transplants use v2.
- Independent review found no blocking source/init implementation problem. Its metadata robustness suggestion was implemented: evaluator normalizes legacy defaults, rejects manifest/checkpoint mismatch, and records donor/init/source. Cross job222336 used v3 and passed51/51 container tests. Both cross-transplants underperformed native placements; fresh256-sequence slot-by-source interaction was+12.67pp, sequence-bootstrap95%CI[12.08,13.27]. Shared-init6-vs7 advantages were only+0.43/+0.39pp at3000 steps across seeds0/1, not an exact statistical null.
- Bounded follow-ups222339 and222340 compare10000 steps with identical optimization; no20000-step extension currently planned. All3k evaluations remain archived; initial own-run checkpoints were explicitly copied before resume.
- Ruling: two small diagnostics connect the comparisons to motivation, without a new model/probe family. ELF uses the existing exact-gated context-mask wrapper in both passes (new compare_denoise_context flag;52 CPU tests,12Torch skips). Native FMLM extraction uses existing head and commit definition on exactly matching archived evaluation tokens; analyze confidence and independent frequency separately, exploratory only. An independent reviewer endorsed these bounded checks and advised no further branch.
- ELF job222354 (n32, seed41) passed all four gates at error0. Cutting communication after8 blocks preserved12.89% tokens in denoiser+full-decoder vs65.80% for full-denoiser+cut-decoder. This contradicts relocating all contextual work to the decoder. Confirm on n64/seed43 with cuts4/8/12. Different inputs/downstream computation prevent interpreting equal cut indices as equal generative times.

- Final: all10Slurmjobs completed/exit0;52/52 final container tests passed. Both own-init seeds preserve a large10k gain (+8.24/+8.56pp); equal-init seed1 at10k is−0.22pp withCI crossing0. ELF n64 replication confirms the context-cut asymmetry with all exact errors0. Nativecommit extraction matches all32768 archived teacher tokens; transition-token retention concentration repeats across bothownseeds. Independent code/scientific reviewer found no blocking issues and required explicit coarse-stratification/semantic-time caveats, retained in MECHANISM_AUDIT.md.
- Scope closed at10000steps: the key initialization confound was separated; no20kextension or newmodel/probe branch. Final plots, descriptive summaries, source snapshot and job record generated. Total4863GPU-seconds=1.350833GPU-hours; no test-QoS SU rate inferred. Small result/source archive copied outsideScratch toHome; no model checkpoints moved.
