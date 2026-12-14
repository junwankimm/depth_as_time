# One fixed OWT native-attention neighbor control — plan only

This is a justified missing transfer check. Existing OWT allocation results evaluate native-attention exception4, but do not compare it with another exception at equal capacity. The shared-attention4/5 comparison already replicates across training seeds, and LM1B native-attention6/7 now replicates across training seeds. One fixed OWT neighbor5 comparison tests whether the native-commitment predictor transfers to OWT under native attention. It adds no architecture or slot search.

No job or implementation is launched by this plan. The primary OWT module and reports remain owned by the ELF agent and unchanged. That agent confirmed no pending changes to the frozen primary module and supplied the checkpoints and runtime below.

## Fixed intervention and comparison

Proposed isolated module `native_attention_owt_neighbor.py` would reuse the validated OWT driver with an explicit new architecture identity, native MLP5 only at slot5, and donor3 at all other11 MLP applications. All12 native attention projection sets remain distinct and trainable; recipient norms/AdaLN are inherited unchanged; input/output boundaries remain frozen. Assignment: `[3,3,3,3,3,5,3,3,3,3,3,3]`. Exact capacity must equal primary4:115,374,418 whole-model parameters and37,830,144 trainable parameters.

Training is fixed to FMLM-B-OWT, seed1, B2, Adam1e-4, raw hidden hints1 plus endpointKL1, gradient clipping1, dropout disabled. Train3k, retain the full checkpoint, restore exact weights/Adam/noise generator, then continue to10k. The primary arm is the already completed `native_attention_owt_seed1/mlp_anchor4/checkpoint_step{3000,10000}.pt`; do not retrain it. Preserve default FlashAttention backward. The OWT resume diagnostic may use deterministic backward solely to test8 versus3+5 exact restoration in a separate subprocess; scientific training must retain its original default kernel. Exact serialized restoration and common input noise do not imply bitwise-repeatable optimization.

Primary outcomes at10k: exception4 minus5 original-token fidelity, endpointKL, and the fixed joint-adjusted transition-retention contrast. At3k these are secondary. Evaluate only the new5 arm on n256, B2, fixed noise20261117; reference metadata must assert both seed and batch size. Actual teacher arrays must equal primary4 and `commit_owt_seed20261117.npz` exactly. Commitment output depth5 is the transition; neighbors are4/6. Exclude source-special50256. Reuse within-sequence confidence5×generated-frequency4 minimum-overlap weights, calibration `owt_pilot_seed0/anchor3/initial.npz`, and the existing3/10-confidence-bin sensitivities. Report all outcomes without selecting a favorable metric or group.

Original-token references can come from `owt_native_seed1_10000.json`, which already contains anchor5 original-token arrays at the correct evaluation seed and B2. The reference is only a teacher-token coupling check; the actual comparator is the native-attention primary4 evaluation, not the shared-attention anchor4/5 models.

## Verification and outputs

Before training: CPU metadata/mapping tests that reject primary4 metadata, Torch identity/source/count/frozen-boundary tests, real B2 folded-wrapper equality, and the separate bounded resume diagnostic. Freeze only the actual dependency sources and new wrapper. During training save atomic last.pt every1k and immutable3k/10k states. At both budgets compare saved training-generator states with primary4 exactly. After evaluation reconstruct per-sequence fidelity from raw tokens, verify same capacity/step/seed, and bootstrap whole sequences. Preserve all token arrays and report seed1 uncertainty conditional on the two fitted checkpoints.

Primary4 artifacts remain:

- `native_attention_owt_seed1/mlp_anchor4/checkpoint_step{3000,5000,10000}.pt`.
- `native_attention_owt_seed1_{3000,10000}.json` and matching `_mlp_anchor4.npz`.
- Existing allocation summaries: `owt_allocation_summary_{3000,10000}.json`.

New outputs would be isolated under `native_attention_owt_neighbor_seed1` and corresponding evaluation/retention prefixes. No independent-original or real-text feature extraction is needed to answer this selection question. Existing primary4 quality findings must not be relabeled as a replicated native4-versus5 quality result.

## Runtime, storage, and interpretation

The actual primary4 curve took144.2s for3k and330.8s for the subsequent7k,475s of measured updates in total. The owner's separate smoke measured.0445s per warm update. Allow roughly8–10minutes for the new10k arm plus loading/checkpointing, around1minute for the bounded smoke, and1–2minutes for n256 evaluation and CPU retention. Proposed caps: one GPU15minutes for smoke plus training, followed by one GPU5minutes for evaluation. Expected total≈.17–.22GPU-hours; maximum caps.333GPU-hours. Use beta_test,qos=test,account ny_sainingxie_advancing throughout. No multi-GPU job is needed.

Keeping the unchanged every1k archive behavior costs about5.2GB for one arm, including Adam state and last.pt; reserve5.5GB Scratch for all outputs and source snapshots. No dataset or model download is required.

If4 retains a matched fidelity/KL advantage and transition-selective retention, this supports transfer of the fixed exception-selection rule across the two checkpoints and attention allocations. If it does not, report that limitation directly: the new-regime selection result remains LM1B-specific while the earlier shared-attention OWT result stands. Neither outcome calls for another slot search, proves semantic commitment, or identifies attention-mediated propagation. Location and inherited source still change together in this one native-pair comparison; the older source×recipient factorial is not silently generalized to the new allocation.
