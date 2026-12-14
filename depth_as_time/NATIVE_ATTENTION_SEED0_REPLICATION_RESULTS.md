# Native-attention exception6 versus7: independent training-seed replication

The native transition exception6 advantage replicates closely with training-noise seed0. No model, slot, source, loss, or evaluation-noise choice was reselected. Both arms retain all12 native attention sets and donor5 except for their native MLP6/7, with85,040,186 total and37,830,144 trainable parameters. B8, Adam1e-4, raw hidden hints1 plus endpointKL1, frozen boundaries, and the default backward kernel match seed1.

The10k comparison is primary;3k is secondary. All rows use exactly the same n256 evaluation sequences, noise20261117, B8, and original commitment labels. Differences are exception6 minus exception7. Intervals are paired whole-sequence bootstrap intervals conditional on each trained model pair. Two training seeds do not give a population-level training-seed confidence interval.

| Training seed | Updates | Fidelity gain (pp) | KL difference | Adjusted transition contrast (pp) |
|---|---:|---:|---:|---:|
| 0 | 3k | 12.524 [12.006,13.037] | −.82027 [−.83645,−.80407] | 24.128 [21.554,26.940] |
| 1 | 3k | 12.793 [12.265,13.303] | −.82902 [−.84597,−.81192] | 23.935 [21.383,26.577] |
| **0** | **10k** | **12.177 [11.682,12.674]** | **−.72679 [−.74235,−.71095]** | **14.009 [11.620,16.408]** |
| **1** | **10k** | **12.231 [11.719,12.726]** | **−.72936 [−.74431,−.71441]** | **13.776 [11.508,16.147]** |

Seed0@10k fidelity is71.942% versus59.766%; KL is.78347 versus1.51026. The adjusted contrast compares native permanent-commit output depth7 with neighbors6/8 using the unchanged within-sequence confidence5×independent generated-frequency4 overlap procedure. Both seeds and budgets use exactly the same adjustment population: transition coverage31.58%, neighbor coverage82.14%, residual mean confidence difference.001588. All13 groups and3/10-bin sensitivities remain available. This is coarse adjustment on restricted overlap, not mediation or full conditional control.

This confirms the direction and approximate magnitude of the native-exception comparison under another training-noise stream and ordinary execution variability. It does not repeat the source×recipient factorial in the native-attention regime, isolate the effect of kernel nondeterminism, or establish an intrinsic privileged slot. Seed1 distributional quality remains evidence for the seed1 models; no unmeasured seed0 quality replication is claimed.

Training job222597 completed0 in19m16s; evaluation job222598 completed0 in1m29s:20m45s total one-GPU walltime,0.3458GPU-hours. Both completed within their25/5-minute caps. The drivers preserve atomic last.pt and immutable checkpoints every1k, including3k and10k. No optimizer reset occurs at3k. All four immutable3k/10k hashes were independently rechecked. Saved seed0 noise-generator states match across exceptions and differ from seed1 at both budgets. Actual source/count/frozen-boundary gates pass; the evaluator explicitly asserts seed20261117/B8. Final analysis reconstructs fidelity from actual tokens and checks exact original arrays, assignments, capacity, metadata, and overlap population. No new training was launched after these completed jobs.

- [Approved execution plan](NATIVE_ATTENTION_SEED0_REPLICATION_PLAN.md).
- [Summary, validation gates, and source hashes](results/continuation_20261103/native_attention_training_seed_replication/summary.json), [figure](results/continuation_20261103/native_attention_training_seed_replication/replication.pdf).
- Frozen executable source: `results/continuation_20261103/native_attention_seed0_replication_sources_v1`.
- Primary/neighbor checkpoints: `native_attention_seed0/mlp_anchor6` and `native_attention_neighbor_seed0/mlp_anchor7` under the continuation root.
- Raw paired outputs: `native_attention_seed0_matched_{3000,10000}.json` and matching token NPZs; full retention: `native_attention_seed0_retention_{3000,10000}.json`; checkpoint/noise gates: `native_attention_seed0_training_gate.json`.
