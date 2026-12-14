# Fresh-input confirmation of the fixed30k allocation comparison

The matched30k native-attention/MLP6 cell preserves its fidelity, clean-PPL and kernel-distance advantages on a new evaluation sample selected before generation. The MAUVE ordering varies across clustering seeds and should not be promoted to uniform distribution dominance.

The two checkpoints were fixed after the earlier comparison: trainingseed1,30000updates, original139.34M parameters; native-attention/MLP6 85.04M versus attention-sharing/all-native-MLPs106.31M. Fresh evaluation uses seed20270111,n1024,B8. The independent original B20261223 and calibration C20261111 remain unchanged. There is no checkpoint reselection, new training or hyperparameter search on these results.

| Fresh-input result | Attention sharing/all native MLPs | Native attention/MLP6 exception |
| --- | ---: | ---: |
| Original-token agreement |73.087%|74.902%|
| Endpoint KL |.67960|.64498|
| Source-clean strict PPL |243.66|230.27|
| Entropy |4.0544|4.0643|
| Repeated-bigram fraction |.02469|.02485|
| Corpus distinct2 |.31720|.31338|
| Independent-B U-MMD² |.008662|.007468|
| Independent-B MAUVE25 |.84346|.86689|
| Independent-B MAUVE26 |.89896|.86785|
| Independent-B MAUVE27 |.85059|.89597|
| Real-reference U-MMD² |.121546|.117501|

Original cleanPPL on this fresh sample is208.65; original A/B MAUVE25 is.93784 and U-MMD²−.0000359. The primary fidelity advantage is**1.816pp [1.569,2.064]**, KL difference−.034626 [−.040789,−.028556], clean-PPL ratio**.94505 [.93554,.95483]**. Independent-B MMD difference is−.001194 with reference-conditional paired jackknife SE.000364. These sequence intervals condition on the fitted checkpoints; the MMD SE also conditions on B/C.

MAUVE25 favors the native-attention cell, but algorithmseed26 reverses its ordering. Seed25 was fixed before evaluation, and all three seeds are retained as algorithm variation rather than confidence intervals. The earlier30k score.90650 is not substituted for this fresh sample's.86689. Repetition/diversity also prevent a claim of uniform quality dominance. The matched-capacity exception-selection experiment is a separate result; these two allocation cells differ in capacity.

## Verification and provenance

An isolated native evaluator changes only the evaluation seed and reference-variant arguments. Before fresh generation,16historicalseed20261117examples reproduced teacher tokens, student tokens and every per-sequence fidelity/KL value bitwise. Fresh original arrays match exactly across both models, and all freshA/historicalA/B/C whole-sequence overlaps are zero. Checkpoint and source hashes are recorded; the feature model, calibration bandwidth, text cleanup and metric algorithms are unchanged.

The first allocation222703 stopped before any generation because a source manifest unnecessarily included an unrelated OWT module being edited by its owner. The original manifest is retained. Only that nonimported module was removed from the gate, every other hash remained fixed, and retry222707 completed successfully. No scientific output was overwritten.

[Pre-generation protocol](results/continuation_20261103/fresh_allocation_confirm_seed20270111/protocol.md), [complete summary and uncertainty](results/continuation_20261103/fresh_allocation_confirm_seed20270111/summary.json), [independent distribution scores](results/continuation_20261103/fresh_allocation_confirm_seed20270111/independent/summary.json), [real-reference MAUVE](results/continuation_20261103/fresh_allocation_confirm_seed20270111/mauve_real/summary.json), [source-gate correction](results/continuation_20261103/fresh_allocation_confirm_seed20270111/source_gate_scope_correction.json).
