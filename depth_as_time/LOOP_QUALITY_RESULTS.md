# Can internal recurrence improve one-step quality while beating multi-step latency?

**The extended study finds a reproducible PPL benefit from additional internal recurrence, at1.33–1.34x the speed of original FMLM2; broad distribution-quality superiority over the matched one-step control is not established.** The initial2000-update pilots below were negative at their tested recurrence counts. The user-requested10000-update continuation changes the PPL conclusion and is reported first; earlier results remain intact. All scoring uses source-clean strict GPT2-large and deterministic original FMLM2 gamma0 targets. Equal updates do not mean equal training FLOPs.

## Longer continuation and independent-input confirmation

Resume both low-LR native arms from2000 to10000 updates with identical continuing noise, weights, Adam moments and RNG. Exact historical256 generated sequences, archived-forward log probabilities/gradients and four-versus-two-plus-resume-plus-two updates all pass bitwise checks. The existing gate is+.005963, but its actual tokenwise hidden-update norm is only0.0778% of the incoming hidden norm at the median. On32 fresh batches the mean raw-gate derivative of targetKL is−.04472, batch-bootstrap95% interval[−.08280,−.00816]. This satisfies the predeclared condition for one fork changing only the gate LR to1e-3 while leaving all matrix rates1e-5 and preserving Adam moments. Final gates are+.020258 and+.048150. No layer-location or repeat-count search follows.

Each checkpoint is evaluated with zero/one/two extra traversals of blocks2–5:12/16/20 calls, with native6/11 once. Only one extra traversal was used in training; two is a genuine same-checkpoint inference extrapolation. The2000-update native pilots did not evaluate two extra traversals, so these results do not isolate longer training as the cause of the new benefit. Two independent1024-input sets use seeds202611071 and202611091. These are input replications, not independent training runs. [All rows, distribution metrics, paired contrasts and source hashes](results/loop_continuation_20261106/REPORT.md).

| Model | Calls | GenPPL primary / confirmation | Speedup over FMLM2 primary / confirmation |
| --- | ---: | ---: | ---: |
| Original one-step |12|206.78 /207.46|2.03x /2.00x|
| Matched10000-update control |12|206.27 /206.59|2.06x /2.06x|
| Standard gate, one extra traversal |16|206.34 /206.73|1.61x /1.63x|
| Standard gate, two extra traversals |20|204.18 /204.43|1.34x /1.33x|
| Faster gate, one extra traversal |16|206.10 /206.59|1.64x /1.63x|
| Faster gate, two extra traversals |20|201.16 /201.55|1.33x /1.34x|
| Original FMLM2 target |24|187.53 /186.91|1.00x /1.00x|

For the faster-gate checkpoint, one→two extra traversals improves PPL by2.40% and2.44%; paired95% ratio intervals are[.97203,.98010] and[.97185,.97952]. Against the separately trained12-call control, improvements are2.48% and2.44%, with intervals[.97106,.97922] and[.97152,.97968]. This is more than an improvement against disabling a coadapted loop: it also beats the matched control and unadapted original on PPL. Measured B8 latency is18.63/18.06ms, versus FMLM2's24.73/24.16ms.

The quality evidence is mixed beyond PPL. GPT2-token repeated-bigram fractions rise from2.315%→2.392% and2.295%→2.367% when adding the second fast-gate traversal; both paired intervals exclude zero. Entropy and distinct2 also fall relative to one traversal. Real-reference MAUVE improves for the second traversal on the primary sample, but its advantage over the matched12-call control does not replicate: seed25 scores are.04883 versus.04237 primary and.05685 versus.05906 confirmation, with further variation across fixed algorithm seeds25/26/27. Real-reference MMD differences against that control are+.000220 and−.000206, with reference-conditional paired intervals crossing zero in both samples. Original FMLM2 remains substantially better on PPL, MAUVE and real MMD. [Complete machine-readable comparison](results/loop_continuation_20261106/comparison.json).

Additional repetition also **worsens the trained FMLM2 matching objective**: fast-gate KL increases.23793→.24580 and.24222→.24922, despite lower external GenPPL. The evidence therefore distinguishes external fluency scoring from teacher endpoint fidelity. It does not identify a teacher-time progression, prove that all quality gains are repetition artifacts, or establish an equal-quality speedup over FMLM2. A claim that recurrence has no effect is too strong; a claim of general quality scaling is also too strong. This is a reproducible, modest PPL–latency tradeoff under the measured protocol.

![Fixed10000-update quality and latency](results/loop_continuation_20261106/evaluation_10000/quality_latency.png)

Jobs224549/224551/224552/224572/224573/224589/224590/224591 all completed with exit0, using one GPU each on beta_test/test. Total allocated time is2337GPU-seconds, **.6492GPU-hours**, including smoke, three continuations, two generation/scoring/timing evaluations and two real-feature evaluations. MAUVE uses cached features on one CPU thread with the unchanged official estimator. Training/checkpoint hashes and both archived evaluation sources were verified. Earlier evidence is preserved below.

## Initial2000-update studies

These three earlier pilots each use held-out256 paired-input generations, B8,2000 updates, reset Adam and endpointKL only. Their evaluation sample differs from the two1024-input continuation evaluations above; compare absolute PPL only within each matched sample.

1. **Compressed100k parent, ungated recurrence.** Keep85.040M parameters, compare12 calls with16 calls by repeating blocks4–7 or8–11. Repeated blocks use the same parameter objects. Both fixed routes recover most of their severe initial damage after training but neither exceeds the unadapted compressed parent's GenPPL223.93. The matched12-call adaptation scores229.94, middle repeat231.20, late repeat225.28. Late improves over the adapted control, but not over the untouched parent, and has more repetition than that control. The16-call routes take14.03/14.20ms per batch8, versus23.54ms for original2step in the same allocation. [Complete fixed pilot](results/loop_quality_20261106/pilot_v1/REPORT.md).

2. **Native capacity with identical initial functions.** Start from the original FMLM, fold fixed-task AdaLN with bitwise output verification, and compare132,264,506 parameters with132,264,507. The extra scalar gates one repeat of blocks2–5: `h <- h + tanh(a) * (F_2:5(h)-h)`, witha initialized0. Blocks6 and11 execute once. This removes initial function damage and compression capacity as explanations. AtAdam1e-4, neither arm improves original quality: original208.36, adapted12-call208.67, gated16-call209.71. The final effective gate is+.030825; targetKL is worse than the initial model for both arms. [Native pair](results/loop_quality_20261106/native_pair_v1/REPORT.md).

3. **One fixed learning-rate sensitivity.** Because both native arms have worse held-out targetKL at1e-4, repeat both from the same original initialization at1e-5, keeping all other settings and2000 updates fixed. This was selected after the preceding outcomes and is reported as a sensitivity, not a prespecified primary confirmation. Both arms now improve targetKL/fidelity, but recurrence still does not improve generated-text PPL. No broader learning-rate or layer search was performed. [Lower-LR pair](results/loop_quality_20261106/native_pair_low_lr_v1/REPORT.md).

| Same-input model, lower-LR study | Outer steps | Block calls | Agreement to2step | KL to2step | Clean GenPPL | Batch8 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original FMLM |1|12|86.823%|.27664|208.36|11.96ms|
| Adapted native control |1|12|87.326%|.25206|209.78|11.94ms|
| Gated pre-transition repeat |1|16|87.399%|.25179|210.29|15.24ms|
| Original FMLM2step target |2|24|100%|0|187.00|24.07ms|

The recurrent-minus-control fidelity gain is **+.0732pp [.0092,.1434]**; targetKL difference−.000273 has an interval crossingzero. The PPL ratio is **1.00240 [.99906,1.00583]**, so there is no PPL improvement. Repetition differences are also uncertain. Intervals bootstrap paired sequences conditional on the fitted checkpoints; they do not cover training-seed variability. The effective gate is+.005963, which is a residual coefficient, not a measured percentage of information or computation used.

## Speed and interpretation

All timings include fresh vocabulary-space Gaussian input, input projection, conditioning, every block call, final head and argmax. They exclude loading, tokenization and evaluation scoring. Same-allocation eager timing uses5 warmups and40 randomized interleaved trials, GPU synchronization, batches1/8 and raw timing archives. Depending on the study,16-call recurrence is **1.57–1.68x faster than original2step**, while taking roughly25–28% longer than the one-step baseline. This is a measured implementation result on the recorded GPU, not a guarantee for compiled deployment, other batch/sequence lengths or equal generation quality. The multi-step baseline has substantially better GenPPL, so no equal-quality speedup is established.

The dense-matmul accounting explains why the timing is plausible: withL128,V30522,d768,B8, the input/output vocabulary projections cost about96.0GFLOPs, and a transformer block about14.90GFLOPs. Twelve calls plus one boundary pair cost274.8GFLOPs;16 calls334.4; two full12-call evaluations549.6. These omit activations, normalization, modulation, softmax and memory traffic, and cannot predict actual latency by themselves. [Executable arithmetic result](results/loop_quality_20261106/analytic_compute.json).

There is also a functional difference. The actual FMLM sampler updates its vocabulary-space state with a predicted probability distribution and changes its time condition between outer steps. Because the input embedding is linear, the next embedded input is a weighted combination of the previous embedded state and the embedded predicted distribution. A same-condition hidden-layer repeat does not implement that update merely by making more calls. This is an inference from `algo.FMLM.generate_samples` and `models.dit.EmbeddingLayer`, not an experimentally identified cause of the negative quality result.

**Parameter reuse and productive repeated refinement are distinct properties.** The existing component-sharing evidence predicts compatibility at the original12 applications. It does not establish that a preserved component should be traversed again, or that additional hidden computation recreates teacher time. These initial pilots alone justified a compute budget for recurrence, but not a quality claim; the separate longer continuation above supplies the updated PPL evidence.

## Prior art and provenance

[Looped Diffusion Language Models](https://arxiv.org/abs/2605.26106) already studies selective recurrence in masked diffusion language models. [LiFT](https://arxiv.org/abs/2610.05538) already studies shared DiT cores and depth-indexed regression targets. Generic looping and test-time compute scaling are not novelty. A stronger contribution would need predictable, productive compute placement plus a demonstrated quality–latency advantage over strong short multi-step baselines.

All jobs used1-GPU beta_test/test with the specified account and ARM64 container. Jobs224363/224364 are the exact smoke and compressed pilot;224384/224389 are the two native pairs. Initial functions, historical parent tokens, independent sampler formulas, call identities, frozen boundaries, training-noise exposure and checkpoint/source hashes are checked and archived. The earlier native source is preserved in its run directory before adding the explicit learning-rate option. No existing checkpoint was overwritten or deleted. Results and full per-sequence statistics are linked above; weights remain on Scratch.

All four allocations completed with exit0:52+606+365+339seconds = **1362GPU-seconds (.3783 allocated GPU-hours)**, including smoke, generation, training, timing and scoring. This is not an SU estimate. Retained run artifacts occupy about5.1GiB, predominantly unique final training/optimizer states; final milestone names hard-link the corresponding last states rather than duplicating them. Frozen sources, parent weights, final checkpoints and all report links were independently rechecked after completion. The lower-LR quality–latency figure was visually inspected. No experiment remains queued or running from this extension.
