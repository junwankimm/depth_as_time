# OWT native-anchor training-seed replication

The prespecified anchor4 advantage replicates under independent training-noise seed1 and the original default FlashAttention backward. No slot, source, loss, or evaluation-noise selection was repeated. Both native anchors retain 89,422,162 parameters, with 11,877,888 trainable block parameters; donor3, B2, Adam1e-4, and raw hidden-hint1 plus endpoint-KL1 are unchanged.

All comparisons below use the same fresh n256 sequences, B2, evaluation noise20261117. Differences are anchor4 minus anchor5. Intervals are 95% paired whole-sequence bootstrap intervals conditional on each trained pair; two training seeds do not support a population-level training-seed interval.

| Training seed | Updates | Fidelity4 / fidelity5 | Fidelity difference (pp) | KL4 / KL5 | KL difference | Adjusted transition contrast (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 3k secondary | 52.326 / 46.210% | 6.116 [5.969, 6.264] | 1.8215 / 2.4465 | −0.6250 [−0.6306, −0.6195] | 21.888 [21.306, 22.475] |
| 1 | 3k secondary | 52.048 / 45.853% | 6.195 [6.054, 6.349] | 1.8291 / 2.4620 | −0.6328 [−0.6384, −0.6274] | 22.316 [21.707, 22.936] |
| 0 | 10k primary | 58.426 / 52.651% | 5.775 [5.631, 5.919] | 1.4346 / 1.9579 | −0.5233 [−0.5283, −0.5185] | 19.574 [19.006, 20.149] |
| 1 | 10k primary | 58.178 / 52.540% | 5.638 [5.498, 5.778] | 1.4511 / 1.9684 | −0.5174 [−0.5224, −0.5125] | 19.484 [18.874, 20.091] |

The primary adjusted contrast compares native permanent-commit output depth5 with neighboring depths4/6, excluding source-special50256. Within-sequence confidence5 × independent generated-frequency4 cells use equal minimum group mass. The same fixed overlap population applies to every cell: transition coverage36.48%, neighbor coverage97.39%, and residual mean confidence difference−0.0005621. This remains a coarse, restricted-overlap adjustment, not complete conditional control or semantic/causal mediation. All13 commitment groups and the prespecified3/10-bin sensitivities remain in the raw retention JSONs.

This result closes the single-training-seed limitation for the direction and approximate magnitude of this native anchor comparison. It does not replicate the complete source×slot factorial, establish population robustness, or turn generator fidelity into real-text quality. Default FlashAttention backward variability is deliberately retained; the replication changes training noise and ordinary execution variability together. Saved weights, Adam state, and dedicated noise-generator state restore exactly, but optimization trajectories are not claimed bitwise repeatable.

## Verification and cost

Training job222566 completed0 in20m34s; evaluation job222567 completed0 in1m15s. Total accounted one-GPU walltime21m49s =0.3636GPU-hours, with no additional continuation allocation. Both3k and10k checkpoints are immutable and their four file hashes were independently rechecked. Matching saved training-generator states pass across anchors at both budgets. Exact native/donor initial tensors, counts, first-noise pairing, different seed0/seed1 first-noise hashes, and B2 folded-wrapper equivalence all passed.

Every evaluated original-token array matches the native commitment labels and both seed0 arrays exactly. Reported fidelity is independently reconstructed from token arrays. Checkpoint step, seed, teacher, donor, own initialization, source, capacity, and batch metadata pass. Seed0 retention calculations recomputed with the same frozen analysis code reproduce all original raw, joint, and by-commit statistics exactly. Full CPU suite:248 tests passed,54 skipped; the GPU allocation separately passed19 relevant container tests before training.

## Artifacts

- [Protocol](OWT_SEED1_REPLICATION_PROTOCOL.md).
- [Derived summary and provenance](results/continuation_20261103/owt_training_seed_replication/summary.json), [figure PDF](results/continuation_20261103/owt_training_seed_replication/replication.pdf), [figure PNG](results/continuation_20261103/owt_training_seed_replication/replication.png).
- Fresh evaluation: `results/continuation_20261103/owt_native_seed1_{3000,10000}.json` and matching `_anchor4.npz` / `_anchor5.npz`.
- Full retention: `results/continuation_20261103/owt_seed1_retention_{3000,10000}.json`.
- Immutable training artifacts: `results/continuation_20261103/owt_native_seed1/{anchor4,anchor5}/checkpoint_step{3000,10000}.pt`.
- Frozen executed source: `results/continuation_20261103/owt_seed1_replication_sources_v1/SOURCE_MANIFEST.json`.
- Preflight and final provenance: `owt_seed1_preflight.json`, `owt_seed1_checkpoint_gate_{3000,10000}.json`, and `owt_seed1_final_checkpoint_hash_audit.json` under the continuation result root.
- Reusable CPU summary: [summarize_owt_training_seeds.py](summarize_owt_training_seeds.py); [three validation tests](tests/test_owt_seed_summary.py).
