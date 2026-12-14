# Depth mechanism audit

**Continuing work:** [CONTINUATION_RESULTS.md](CONTINUATION_RESULTS.md) records the longer matched-budget factorial,1,024-sequence quality checks, OWT trained replication, joint commitment controls, ELF random-grid ensemble, matched toy experiments and standalone input compression. The completed historical iterations below are preserved; their stopping points do not end the current work.

The initial audit asks whether the current instruments can identify a depth–time relation, and which FMLM block components cause the observed transition. The subsequent iteration below trains small shared models to test the compression prediction. These experiments establish a bounded preliminary result, not a publication-level claim.

The [latest follow-up](#follow-up-disentangling-reserved-location-and-inherited-weights) separates location from inherited weights: the useful compression effect depends strongly on the native MLP–recipient pairing. ELF context interventions also show substantial late denoiser processing despite its early teacher-time alignment. These refine the original motivation without establishing literal teacher-trajectory replay.

## Probes

| Entry point | Question | Required controls |
| --- | --- | --- |
| `probe_time_calibration.py` | Can the time ruler distinguish known teacher times before assigning times to student layers? | Sequence-disjoint train/validation/test; train-only position centering; validation-only ridge/time selection; teacher hidden sources; target-to-target ridge sources; direct target similarity; input and own-answer baselines. |
| `elf/probe_pipeline.py` | Is ELF's apparent failure tied to its second decoder pass or omitted self-conditioning state? | Exact decoder-wrapper agreement, denoiser endpoint agreement, exact paired teacher restart, reset-SC and answer-state baselines. |
| `probe_transition.py` | Does the FMLM transition depend on attention/MLP weights, AdaLN, or update magnitude? | Self-donor substitutions for every component, restoration after exceptions, identical recipient inputs, optional oracle update-norm matching. |

Time calibration uses ELF clean latent predictions (512 dimensions) and FMLM teacher final normalized hidden states (768 dimensions). The protocol is shared; the target instruments differ. **Absolute R² across families is not comparable.** FMLM's own-answer baseline is a normalized-hidden surrogate, not its token distribution. A native same-time target match is an algebraic identity. Known-time ridge confusion and learnable target cross-prediction are the informative ruler checks.

For ELF, each denoiser-layer view applies the native latent head and then a **complete decoder**. Each decoder-layer view applies only the native vocabulary head. These are separate measurement instruments. Neither intermediate head is calibrated. The context intervention blocks new token-to-token communication, including communication through prefix tokens; previously accumulated context remains. Token agreement includes all sequence positions without EOS masking.

Paired restart uses `(z_k, xhat_{k-1})`, with zero self-conditioning only at the initial boundary. The answer-state baseline is `(1-t_k) z_0 + t_k x_student`. Combining it with exact teacher self-conditioning is explicitly an oracle. This probe validates the restart instrument; it does **not** learn a student-hidden-to-teacher-pair map.

FMLM block indices are zero-based. `core` swaps both normalization layers and attention/MLP weights while keeping recipient AdaLN. `modulation` swaps all six AdaLN shifts, scales and gates. `attention` and `mlp` include their associated normalization layer. Oracle norm matching uses the unmodified recipient's per-token residual norm and is not a deployable compression method. A destructive swap alone does not establish semantic specialization: weights and gates can co-adapt.

## Run on Empire AI Beta

Run from the repository root. Existing verified Scratch image/venv paths are in `slurm/env.sh`. All GPU work must run in Slurm.

```bash
# One GPU, maximum 30 minutes; small projected features, 8 teacher steps.
sbatch --account=ny_sainingxie_advancing depth_as_time/slurm/mechanism_audit.sbatch smoke

# One GPU, maximum 30 minutes; full-dimensional initial pilot.
sbatch --account=ny_sainingxie_advancing --time=00:30:00 \
  depth_as_time/slurm/mechanism_audit.sbatch pilot
```

Both use `beta_test`, `--qos=test`, one B200/GB200 GPU, and serial workloads. A 30-minute limit caps allocation at 0.5 GPU-hours; SU cost additionally depends on the cluster's test-QoS rate, which is not specified in the supplied instructions. No production or multi-node training is launched.

Each job runs the unit suite inside the container, then ELF pipeline, LM1B transition, ELF time calibration and LM1B time calibration. Outputs go to a new `results/mechanism_audit/{mode}-{job_id}/` directory. The launcher archives Python sources and launch/environment scripts and records their SHA-256 hashes, git status/HEAD, container file identity and runtime versions. Scripts execute from the working checkout; do not edit them while an audit runs. `SUCCESS` is written only after all commands exit successfully. Probe outputs refuse overwrite by default.

Pilot sizes: pipeline 16 sequences with 64 teacher steps; transition 16 sequences at recipient blocks 2, 5, 6, 7, 10 and all 12 donors; each calibration 64 sequences, 32 fixed positions, full hidden dimension, nine time queries, default ELF 64 / FMLM 128 teacher steps. Calibration splits are 40/12/12 sequences. These sizes support diagnostics, not robust final quality or paper claims. OWT is supported by individual probes but is not included in the initial launcher.

Small CPU checks on the login node need only the already installed analysis NumPy:

```bash
PYTHONPATH=/ddn/scratch/nyu/awg4562/tools/analysislib OPENBLAS_NUM_THREADS=1 \
  python -m unittest discover -s depth_as_time/tests -v
```

Five Torch intervention checks skip there and run in the Slurm container. No CUDA is used by these unit tests themselves.

## Evidence and decision rules

Initial smoke job `222210` completed in 76 seconds. All 25 tests present at that revision passed in the container. All three ELF exact controls had maximum absolute error 0. Its feature projection, small samples and 8-step trajectories make it an implementation check only. Subsequent review added missing target-to-target ridge sources, minimum split-size and empty-restart checks, and explicit Slurm guards.

Pilot job `222249` completed in 4 minutes 45 seconds on one NVIDIA GB200, using the reviewed revision. All 29 unit tests passed inside the container; all four probes completed with their exact/identity controls passing. The executed Python sources were verified against runtime hashes and saved in `verified_source.tar.gz`, alongside the launcher/env files. The manifest enhancements above were added after this pilot.

ELF (`n=16`): all three maximum absolute control errors are 0. At query index 16 of 64 (`t=0.11409` on the quantile grid), exact-pair continuation reproduces 100% of teacher tokens; resetting only self-conditioning reproduces 32.50%. At index 48 (`t=0.27881`), the student answer-state with exact teacher SC reaches 83.38%, versus 19.21% with zero SC. The latter comparison uses oracle teacher information and cannot establish recoverable student state. These controls show why latent-only handoffs are an incomplete test.

Removing new decoder context after 0, 4, 8, or 12 completed blocks yields 5.40%, 41.91%, 64.25%, or 100% agreement with the unmodified student. Average permanent token-commit depth is 8.41 in the decoder native lens and 10.22 in the denoiser-plus-full-decoder view. These numbers use different readout instruments and must not be treated as directly comparable semantic clocks.

LM1B (`n=16`, fixed set of 11 nonidentity donors per recipient):

| Recipient | Attention swap | MLP swap | MLP swap + oracle norm matching | AdaLN swap + oracle norm matching |
| --- | ---: | ---: | ---: | ---: |
| 2 | 79.04% | 24.01% | 79.35% | 71.72% |
| 5 | 78.15% | 49.35% | 83.99% | 78.55% |
| 6 | 79.05% | 5.68% | 45.76% | 45.53% |
| 7 | 78.31% | 41.76% | 75.79% | 68.38% |
| 10 | 85.11% | 61.71% | 85.20% | 84.94% |

Values are agreement with the unmodified model, averaged over sequences and all 12 donor blocks except the recipient itself. Block 6 remains unusually sensitive to MLP/modulation replacement even after update-norm correction; attention replacement has comparable effects across neighboring recipients. This supports testing component-selective sharing. It does not yet identify lexical/semantic computation or show that a trained compressed model preserves quality.

Time calibration (`n=64` per family, 40/12/12 sequence split) recovered **9/9 known teacher query times in both models**, selected using validation scores. The corresponding held-out R² ranges were 0.918–0.995 for ELF and 0.823–0.953 for LM1B. These are within-family checks, not a cross-family quality comparison. The same-time target-to-target ridge diagonal is near 1 by construction; late neighboring targets remain correlated, especially in ELF.

In contrast, every ELF student layer selected query 8 (`t=0.07989`); its final layer scored R²=0.659 against that early target but 0.123 against the last teacher query. Its own answer likewise selected query 8. LM1B student layers 0–1 selected query 0, and layers 2–12 selected query 16 (`tau=0.125`); the final layer's selected test R² was 0.120. Thus this calibrated linear instrument does not show a full teacher-time traversal in either student. The earlier native-lens observation of progressive output commitment should not be equated with faithful hidden-state trajectory replay. This does not rule out nonlinear representations, a different student–teacher sample coupling, or paired-state dynamics.

Artifacts: [pilot directory](results/mechanism_audit/pilot-222249/), [time heatmaps](results/mechanism_audit/pilot-222249/time_calibration.pdf), [component interventions](results/mechanism_audit/pilot-222249/transition_components.pdf), and [descriptive summary](results/mechanism_audit/pilot-222249/descriptive_summary.json). Figures are generated by `summarize_mechanism_audit.py`; its intervals resample sequences after averaging fixed donors and are descriptive, without multiple-comparison correction.

```bash
PYTHONPATH=/ddn/scratch/nyu/awg4562/tools/analysislib \
MPLCONFIGDIR=/ddn/scratch/nyu/awg4562/.cache/matplotlib OPENBLAS_NUM_THREADS=1 \
  python depth_as_time/summarize_mechanism_audit.py depth_as_time/results/mechanism_audit/NEW_RUN
```

Interpret the pilot in this order:

1. Exact controls must pass before interpreting model interventions.
2. Check known teacher-time confusion and target cross-prediction. If times cannot be distinguished even for teacher features, a weak student time trend is not evidence against depth-as-time.
3. Compare student layers to input and answer baselines. Unconditional prediction alone cannot establish information beyond the answer. Conditional residual tests remain a follow-up.
4. Inspect decoder context dependence separately from native readout commitment. A late commitment pattern could reflect the head rather than late semantic computation.
5. Compare component swaps across transition and nontransition slots, before and after oracle norm matching. Evidence for exceptional block identity must survive update-magnitude and co-adaptation explanations.

The initial slice above motivated the paired-state and component-sharing experiments below.

## Iteration: preserve the depth-as-time motivation

The question remains whether repeated computation along depth implements generative progress, and whether that regularity gives a useful simpler model. Generic attention/MLP sharing is not new: [ALBERT](https://openreview.net/attachment?id=H1eA7AEtvS&name=original_pdf) already compares these sharing choices. Our more specific candidate is a generation transition that predicts where an otherwise shared computation needs a separate MLP. The experiments below test this candidate rather than assuming every student follows its teacher's trajectory.

### Transition replication on OWT

Job `222264` tested the previously identified OWT transition at block 4 and neighbors 3/5, using 8 sequences and all donor blocks. All identity controls passed. Oracle norm-matched MLP swaps give 72.34%, **34.94%**, and 71.66% agreement at blocks 3, 4, and 5. The transition's greater MLP sensitivity therefore appears at different depths in LM1B and OWT.

The stricter comparison uses exactly the same nine donors at all three neighboring recipient slots. For each sequence, compute the attention-minus-MLP agreement gap at the transition, then subtract the mean gap at its two neighbors. Both components receive oracle norm correction. This contrast is **30.21 percentage points** in LM1B (sequence-bootstrap 95% interval 28.57–31.88) and **21.92 points** in OWT (21.24–22.65). These are descriptive intervals for fixed checkpoints and donors, not population-level model uncertainty. See [cross-dataset plot](results/mechanism_audit/cross_dataset_components.pdf) and [raw summary](results/mechanism_audit/cross_dataset_components.json); script: `summarize_component_transition.py`.

### ELF: paired recovery does not improve over the answer baseline

`elf/probe_paired_handoff.py` fits a joint ridge map to `(z_k, xhat_{k-1})`, using train-only per-position means and one training RMS per target half. Lambda is selected by validation pair error, separately at each fixed query. Full-sequence means are restored before actual teacher continuation. Sources are noise, student input, hidden after 3/12 completed blocks, and the student's final clean prediction. All results include per-sequence errors and paired differences. This compares relative linear recoverability; unequal feature dimensions and the absence of a conditional residual test prevent a claim of information strictly beyond the answer.

Pilot `222272`: 64 sequences, 32 fitting positions, split 40/12/12, seed17. Confirmation `222274`: 128 sequences, 64 fitting positions, split80/24/24, seed29. The confirmation has four times as many fitting tokens. All exact-pair controls pass in both experiments.

| Teacher query | Final answer baseline | Hidden after 3 blocks | Final hidden |
| --- | ---: | ---: | ---: |
| 8 | 14.41% | 10.22% | 14.25% |
| 16 | 14.50% | 11.91% | 14.41% |
| 32 | 13.91% | 11.49% | 13.45% |

Table: teacher-token agreement after continuation in the confirmation. The original teacher/student endpoint agreement is 16.21%. Hidden recovery does not outperform the answer baseline. This closes the simple linear paired-handoff branch for now: missing self-conditioning was a genuine evaluation defect, but correcting it did not uncover recoverable teacher-time states in the chosen student features. This remains specific to this ridge family, fixed query grid and same-noise teacher/student coupling; nonlinear or differently coupled dynamics have not been ruled out.

Results: [pilot](results/mechanism_audit/elf_pair_pilot_seed17.json), [confirmation](results/mechanism_audit/elf_pair_confirm_seed29.json).

### Minimal component sharing

`component_share.py` keeps the frozen input/output components, shares all attention projections, and shares one MLP except for an optional reserved slot. Norms remain per-slot. Under the fixed `(0,1)` one-step task, each AdaLN network is replaced by its constant six-vector output, then those small per-slot vectors train. There is no new nonlinear probe, adapter or learned clock network. All models still apply 12 blocks; this is parameter compression, not a measured speedup.

The all-shared model has 54.37M total / 7.16M block parameters. Each reserved-slot model has **59.09M total / 11.88M block parameters**, versus the teacher's 139.34M / 92.13M: 2.36× whole-model and 7.76× block-parameter compression. Anchors5/6/7 have identical capacity. All use the same noise streams, fixed shared donor5, Adam1e-4, batch8, and normalized hidden loss plus endpoint KL. Anchor6/7 initialize the reserved MLP from their own original weights; anchor5 initially duplicates donor5. This is a mechanism-guided initialization and architecture comparison, not an isolation of location from weight initialization.

After 500 steps, seed 0, held-out 128-sequence development evaluation:

| Variant | Agreement | KL(teacher || student) |
| --- | ---: | ---: |
| All shared | 33.81% | 3.325 |
| Reserve MLP5 | 33.93% | 3.270 |
| Reserve MLP6 | **40.56%** | **2.488** |
| Reserve MLP7 | 35.83% | 3.128 |

The initial agreement of anchor6 was 4.63%, below anchor5's 4.88% and anchor7's 5.59%; its advantage appears during training. This alone does not exclude initialization effects. The follow-up extended all four to 3000 steps, repeated anchors6/7 with training seed1, and evaluated fresh seed20261103 with GPT2-large generative PPL and per-sample entropy. The development metrics above are not the final quality evaluation.

Fresh 256-sequence evaluation after 3000 steps:

| Variant | Training seed | Agreement | KL | GPT2-large Gen. PPL | Entropy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original FMLM | — | 100% | 0 | 112.75 | 4.143 |
| All shared | 0 | 43.96% | 2.591 | 77.93 | 3.590 |
| Reserve MLP5 | 0 | 44.92% | 2.523 | 75.86 | 3.623 |
| Reserve MLP6 | 0 | **55.19%** | **1.691** | 149.19 | **3.962** |
| Reserve MLP7 | 0 | 46.27% | 2.383 | 83.55 | 3.686 |
| Reserve MLP6 | 1 | **55.26%** | **1.682** | 157.86 | **3.966** |
| Reserve MLP7 | 1 | 46.12% | 2.388 | 90.07 | 3.678 |

Anchor6 improves over anchor7 by 8.92/9.14 percentage points, and on 252/256 and 255/256 individual sequences, respectively. Anchor5 was evaluated only for training seed0. Anchor6 is more faithful and retains more diversity, but its higher GPT2 PPL means this is **not established teacher-level generation quality**. The lower-PPL controls also lose substantial entropy, so PPL alone does not rank these generators adequately. All methods remain under the same short training budget; historical 150k-step models are not fair budget-matched competitors.

An exploratory language-facing analysis uses independent teacher-generated calibration sequences to define wordpiece frequency bins, excludes BERT special tokens, and measures held-out token retention. In training seed1, wordpieces occurring 3–10 times in that calibration sample have 29.84% agreement under anchor6 versus 3.39% under anchor7; tokens occurring more than 10 times have 63.27% versus 55.71%. These are generated wordpiece frequencies, not corpus rarity or semantic content labels. The bins were chosen after inspecting initial quality, and the analysis is descriptive. Script: `summarize_lexical_retention.py`; [both-seed results](results/mechanism_audit/lexical_retention_donor5.json).

This supports a bounded preliminary insight: a previously observed generation transition predicts an unusually non-interchangeable MLP, and preserving that MLP improves matched-capacity shared computation. It does not establish that depth equals teacher time, that the effect is exclusive to language, or that the transition is a specific semantic operation.

The initialization check changed only the common donor from 5 to 0, following the existing repository's historical warm-start choice, and retained the matched anchor6/7 comparison. With training seed0 and fresh evaluation seed20261107, agreement was **45.97% versus42.11%**, a 3.86-point gain. Corresponding KL was 2.135 versus2.671, entropy3.802 versus3.578, and Gen. PPL132.76 versus82.59. The direction survives, but effect size depends on initialization, and donor0 does not improve the resulting models. No new architecture was introduced to repair this result.

The original-weight identity of the reserved MLP and its location are still coupled. This work supports the practical rule of preserving the transition's own MLP, not the stronger claim that location alone determines the effect. The sparse exploratory frequency analysis also does not establish a semantic/content-word mechanism.

Final artifacts: [overview figure](results/mechanism_audit/iteration_overview.pdf), [machine-readable summary](results/mechanism_audit/iteration_summary.json), [seed0 quality](results/mechanism_audit/share_quality_seed0_3000.json), [seed1 quality](results/mechanism_audit/share_quality_seed1_3000.json), [donor0 control](results/mechanism_audit/share_donor0_quality_seed0_3000.json). All experiment jobs finished. Final container verification passed **46/46 tests** in job222281. The iteration, including diagnostic failures and container startup, used approximately **0.574 allocated GPU-hours** across one-GPU test jobs; SU rate was not inferred.

### Numerical controls and reproducibility

Two strict smoke controls found batch-dependent bf16 rounding. FMLM's singleton task embedding differed slightly from its batched embedding, making a singleton AdaLN fold nonidentical; folding at the actual batch size restores bitwise full-output equality. ELF exact restart failed only for the final single-sample batch, while both full-batch samples matched exactly. Collection/evaluation now pad the last batch to the fixed inference shape and trim before any storage, split or metric. Tolerances were not relaxed. The sources are saved in `results/mechanism_audit/iteration_sources_v2/`, and the diagnostic logs are `dat-fold-diagnose-222268.out` and `dat-pair-diagnose-222269.out`.

Run new probes through `slurm/iteration_run.sbatch`, which forwards arguments unchanged and starts at the repository root. All experiments use one-GPU `beta_test`, `--qos=test`, explicit account `ny_sainingxie_advancing`. Existing production jobs are untouched.

## Follow-up: disentangling reserved location and inherited weights

The initial compression result coupled two choices: the independent MLP's location and the original teacher weights used there. The follow-up changes only initialization, keeping the same architecture, parameter count, frozen embedding/head, per-slot norms/modulation, optimizer, training noise and loss. This is a finite-budget distillation comparison, not a proof of architectural necessity or asymptotic convergence.

`--anchor-init shared` initializes the independent MLP as an independent clone of common donor 5. All slots 5/6/7 then start with **bitwise-identical complete output distributions**; the real-model gates pass, their parameter counts are identical, and teacher parameters remain unchanged. `--anchor-source` instead transplants an explicitly named original teacher MLP into the reserved location. Evaluation checks checkpoint/manifest metadata agreement and records all initialization choices. Legacy runs explicitly normalize to own initialization and no transplant.

### Same initial function: location has a much smaller effect

All new quality comparisons use the same fresh 256 sequences, Gaussian noise seed 20261111 and batch 8. Actual saved original-FMLM tokens are checked for equality across runs, beyond simply checking seed metadata. The bootstrap resamples sequences and conditions on the fitted checkpoints; it is not uncertainty across pretrained models.

At 3000 steps, reserving slot 6 instead of slot 7 with identical initialization gains only **0.43 pp in seed 0 and 0.39 pp in seed 1**, compared with 8.54 pp for own-weight initialization in seed 0 on these same evaluation sequences. This is a small positive effect, **not an exact null or equivalence result**. Slot 5 reproduces its historical own-init/donor 5 run exactly, providing a real-run check of initialization and checkpoint conventions.

At 10000 steps, seed 1's equal-init models reach 51.09% and 51.31% agreement at slots 6/7: a **−0.22 pp** contrast, 95% CI [−0.51,+0.07]. Thus the small 3000-step location advantage does not persist in this longer comparison. The own-init models instead reach 61.12% and 52.55%, a **+8.56 pp** contrast, 95% CI [8.10,9.05]. These runs resume the exact Adam and noise-generator states; they are not new restarts. The result separates a persistent inherited-pairing advantage from a small transient location-only advantage within the tested budgets; it does not establish asymptotic equivalence.

The independent seed 0 continuation confirms the result: own-init slots 6/7 reach 61.00%/52.76%, a +8.24 pp contrast, 95% CI [7.81,8.66]. All-shared and native slot 5 reach 50.64% and 51.10%. The complete 10000-step fresh evaluation is:

| Initialization and location | Training seed | Agreement | KL to original | GPT2-large Gen. PPL | Token unigram entropy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original FMLM | — | 100% | 0 | 116.69 | 4.143 |
| All shared | 0 | 50.64% | 2.164 | 95.65 | 3.769 |
| Own MLP5 at slot 5 | 0 | 51.10% | 2.113 | 93.98 | 3.773 |
| Own MLP6 at slot 6 | 0 | 61.00% | 1.348 | 148.40 | 4.006 |
| Own MLP7 at slot 7 | 0 | 52.76% | 1.957 | 108.52 | 3.848 |
| Own MLP6 at slot 6 | 1 | 61.12% | 1.349 | 134.66 | 3.967 |
| Own MLP7 at slot 7 | 1 | 52.55% | 1.966 | 99.76 | 3.809 |
| Equal-init MLP at slot 6 | 1 | 51.09% | 2.097 | 95.10 | 3.767 |
| Equal-init MLP at slot 7 | 1 | 51.31% | 2.099 | 92.33 | 3.767 |

Greater fidelity and higher token unigram entropy are supported; original-model quality is still not matched. Lower PPL accompanied by lower entropy is not sufficient evidence of a better generator. Parameter compression remains 2.36x for the whole model and 7.76x for the repeated blocks, with the same 12 block applications and only the fixed 0→1 task supported by folded conditioning.

### Cross-transplants: compatibility matters

The two cross-cells complete a 2x2 factorial at seed 0, 3000 steps, same 59.09M whole-model parameters and 12 block applications:

| Independent MLP location | Initialize from original MLP6 | Initialize from original MLP7 |
| --- | ---: | ---: |
| Slot 6 | **54.70%** |43.84% |
| Slot 7 |44.35% |46.16% |

Values are agreement with original FMLM. The interaction
`A(slot 6,source6) - A(slot 7,source6) - A(slot 6,source7) + A(slot 7,source7)`
is **12.67 pp**, paired sequence bootstrap 95% CI [12.08,13.27]. Both transplants underperform their native placements. Thus the result supports **recipient–MLP compatibility under this training protocol**, particularly the native transition pairing. It does not support a universally better portable MLP6, nor the claim that arbitrary extra capacity at slot 6 explains the original advantage. Per-slot teacher-derived modulation and hidden-state matching remain part of this protocol, so the result is not a property of slot number independently of its training context.

### Connection to token decisions: exploratory, not semantic labels

`probe_fidelity_commit.py` extracts the original FMLM's permanent native-head argmax commitment depth and final confidence on exactly the same evaluation noise. Its final native head matches ordinary inference bitwise, and all 32768 reference tokens match the archived quality evaluations exactly. Block 6 is zero-based; its output is depth 7. This indexing distinction is maintained throughout.

At 10000 steps, seed 1's own-init anchor6-minus-anchor7 retention gain is **29.52 pp for tokens committing at depth 7** (7351 non-special wordpiece positions), versus 7.22 pp at depth 6 (568 positions) and 8.36 pp at depth 8 (2332 positions). For depth 7 the sequence-bootstrap 95% CI is [28.35,30.71]pp. Gains are much smaller for very early or very late commitments.

Within each of five original-model confidence quintiles, the transition group's mean gain exceeds that of neighboring commitment depths 6/8: 31.56/34.13/38.16/24.55/7.93 pp versus 11.63/11.78/9.38/7.39/3.85 pp. The larger transition mean also appears within the separately analyzed generated-wordpiece-frequency bins. The unseen-frequency bin is sparse (70 transition and 20 neighbor positions), and is not strong evidence on its own.

These are **separate coarse stratifications**, not joint adjustment, causal mediation, or proof of independence from confidence/frequency. Frequency uses an independent 128-sequence teacher-generated calibration sample, not corpus frequency or semantic categories. Special IDs 0/100/101/102/103 are excluded. Subgroup intervals bootstrap sequences; they do not directly test transition-minus-neighbor contrasts. The analysis was selected after observing compression results and is explicitly exploratory. Its useful contribution is describing where fidelity is retained, without claiming a semantic clock or faithful teacher-time replay.

The seed 0, 10000-step comparison independently shows the same descriptive concentration: 29.64 pp at native commitment depth 7, versus 5.28 pp at depth 6 and 7.98 pp at depth 8. At seed 0, 3000 steps, the respective gains are 34.16/9.68/6.35 pp. The transition concentration therefore persists in both training seeds and budgets, within this native-readout analysis.

### ELF: a weak time alignment does not mean little late computation

`elf/probe_pipeline.py --compare-denoise-context` applies the same mask to the denoiser or decoder after 0/4/8/12 completed blocks. Prefix queries cannot read new token keys, closing the indirect token-to-prefix-to-token route. Earlier context already present in residual/prefix states remains. Denoiser cuts are followed by the full unmodified decoder; decoder cuts receive the unmodified denoiser output. All agreement metrics include all 1024 positions.

In seed 41, n=32, four exact controls (denoiser wrapper, decoder wrapper, native denoiser endpoint, paired teacher restart) all have maximum absolute error 0. After 8 completed blocks, denoiser context removal retains only 12.89% of final tokens, whereas decoder context removal retains 65.80%. After 4 blocks the values are 2.05% and 43.90%. Thus an unmodified complete decoder cannot recover the original decisions after this denoiser perturbation. This argues against the simple story that all important contextual generation has moved into the decoder.

The result measures disruption by a specific communication intervention. Different pass inputs and downstream computation prevent treating cut index as equal generative time, or assigning a percentage of semantic work to each pass. It is consistent with substantial late contextual processing despite early teacher-time alignment. It does not repair the failed linear trajectory-recovery claim or prove an alternative hidden clock.

The independent seed 43 confirmation doubles the sample count to 64 and repeats cuts 4/8/12. All four exact errors are again 0. At cut 8, agreement is 12.71% for denoiser interruption and 64.41% for decoder interruption; their paired difference is 51.70 pp, 95% CI [50.90,52.49]. At cut 4 the corresponding values are 2.11% and 43.41%. Both full-depth controls reproduce 100% of tokens. This replicates the intervention asymmetry, not a claim about equal semantic times. Data and paired intervals: [ELF context summary](results/mechanism_audit/elf_context_summary.json).

### Research claim and remaining limits

The strongest current candidate is **reusable computation with a learned, position-compatible exception at a token-decision transition**. Identical-initial-function and cross-transplant controls make this narrower and more defensible than simply declaring a special layer. Cross-dataset component substitutions already support transition-local sensitivity, but the new training factorial is only LM1B; broader trained replication and budget-matched quality comparisons remain missing.

Generic sharing is not the novelty. [ALBERT](https://arxiv.org/abs/1909.11942) studies parameter reduction through sharing; [Subformer](https://arxiv.org/abs/2101.00234) uses sandwich sharing in generative Transformers; [Gated Recurrent Transformers](https://arxiv.org/abs/2608.15062) combines repeated computation with learned modulation. Our prospective contribution would have to connect an independently observed generative transition to a reproducible constraint on reuse, rather than rebrand recurrence or sharing. The current data do not establish a language-exclusive mechanism, semantic specialization, teacher-level generation quality, or an ICLR/NeurIPS-ready paper.

### Completed artifacts and execution record

- [Location/source identification figure](results/mechanism_audit/anchor_identification.pdf) and [machine-readable contrasts](results/mechanism_audit/anchor_identification_summary.json). The left panel uses fresh n=256 evaluation; the right panel uses the matched n=128 development samples at each training budget. Their numerical gaps differ because the samples differ.
- [Native commitment figure](results/mechanism_audit/fidelity_by_commit.pdf) and [subgroup counts and intervals](results/mechanism_audit/fidelity_by_commit.json).
- [ELF paired context comparison](results/mechanism_audit/elf_context_summary.json), with separate raw n=32 and n=64 outputs.
- [Final executed-source snapshot](results/mechanism_audit/anchor_sources_final/) and [Slurm record](results/mechanism_audit/anchor_jobs.psv). Earlier v1–v4 snapshots preserve the revisions loaded by earlier jobs. Model training/evaluation source changes during this follow-up were limited to initialization controls and metadata validation; the loss/optimizer/forward equations did not change.

All ten Slurm jobs completed with exit code 0, using one GPU each in beta_test, qos=test, account ny_sainingxie_advancing. Total allocation was 4863 GPU-seconds, **1.351 GPU-hours**, including startup, tests and diagnostics; no test-QoS SU rate was assumed. Final container verification passed **52/52 tests** (job222368). Exact original-model, shared-initial-function, native-head/reference-token and ELF paired-restart controls passed. Source snapshots and small result artifacts are also copied to a verified archive under `/mnt/home/awg4562/research_backups/`; model checkpoints stay on Scratch. This is an extra copy outside Scratch, not a claim that Empire storage is backed up.

This follow-up stops at the predeclared 10000-step confirmation: location-only and native-pairing explanations have been separated sufficiently for the bounded question. No further architecture sweep, larger linear probe, or 20000-step run was launched to seek a more favorable result.
