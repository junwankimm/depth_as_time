# OWT standard one-MLP baseline

The prespecified native4 exception improves original-token preservation over the standard one-shared-MLP/native-attention architecture on OWT. At the primary10k budget, fidelity is67.264% versus57.071%, a paired gain of10.194pp [10.041,10.353]. The smaller baseline has lower external GPT2 perplexity, but lower token entropy, more repeated bigrams, and fewer distinct bigrams. This completes the same baseline comparison on the second declared FMLM dataset; it is not a new architecture or donor search.

The [fixed plan](results/continuation_20261103/native_attention_owt_no_exception_plan.txt) uses teacher FMLM-B-OWT, training seed1,B2,Adam1e-4, the unchanged raw relative hidden-hint1 plus endpointKL1 objective, gradient clipping1 and dropout disabled. All12 native attention projection sets remain distinct and trainable. One donor3 MLP is shared at all12 applications, with distinct trainable recipient norms/folded AdaLN and frozen input/output boundaries. Native4 instead retains its original MLP at slot4. It adds4,722,432 parameters, so this contrast changes capacity. Existing equal-capacity native4/native5 comparisons separately address exception selection.

## Fixed n256 comparison

All rows use exactly the same evaluation noise20261117,B2 and original token arrays. Existing comparator checkpoints and outputs were reused without retraining. PPL is GPT2-large generative perplexity of complete source-cleaned chunks under strict EOS/padding masks; it is not the compressed model's likelihood on held-out OWT.

| Architecture | Whole / trainable parameters | 3k fidelity | 3k KL | 3k clean PPL | 10k fidelity | 10k KL | 10k clean PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native attention, one shared MLP3 |110.65M /33.11M|52.767%|1.92343|127.63|57.071%|1.62360|127.39|
| Native attention, native4 exception |115.37M /37.83M|63.486%|1.10781|212.23|67.264%|0.90314|187.70|
| Native attention, native5 exception |115.37M /37.83M|54.424%|1.76797|—|58.854%|1.48799|132.06|
| Shared attention, all native MLPs |136.65M /59.10M|65.028%|1.02352|243.20|68.719%|0.80703|210.49|

The primary native4-minus-one-MLP contrast is10.194pp [10.041,10.353] fidelity and−0.72047 [−0.72626,−0.71487] KL. The secondary3k contrast is10.719pp [10.550,10.887] and−0.81562 [−0.82198,−0.80947]. Intervals resample whole evaluation sequences conditional on the fitted models; one training-noise seed does not establish training-seed population uncertainty.

At10k the baseline's native-token entropy is4.59261 versus4.91219 for native4 and5.17160 for the original. Repeated-bigram fraction is0.18388 versus0.13778 and0.11926; corpus distinct2 is0.17151 versus0.26581 and0.33764. Native4's PPL is worse: its paired ratio to the baseline is1.4734 [1.4616,1.4851]. The original's PPL is162.74. All directions are retained rather than ranking models by the favorable scorer alone. Native5's3k clean quality was not previously collected and is left blank; its10k metrics use the existing exact matched audit.

![Matched OWT baseline comparison](results/continuation_20261103/owt_no_exception_analysis/comparison.png)

## Verification and accounting

The isolated implementation is `native_attention_owt_no_exception.py`; LM, primary OWT, neighbor and shared core modules remain unchanged. Counts are exactly110,651,986 whole parameters and33,107,712 trainable parameters, plus the existing32 persistent buffer scalars. Real gates verify one MLP identity,12 independent native attention sets, exact source tensors, recipient states, frozen boundaries and bitwise B2 folded-wrapper log probabilities. The new evaluator directly includes teacher metadata required by the quality audit.

The separate deterministic-backward8-versus3+5 smoke reproduces model/Adam/noise states and loss/gradient traces exactly. Scientific training runs in a fresh process with the original default FlashAttention backward. OWT's known backward nondeterminism is retained: serialized restoration and shared input noise are exact, not repeated optimization trajectories. The3k state was explicitly restored before continuing10k. At both endpoints, generator states match native4,native5 and attention_only exactly. Checkpoint/source hashes, teacher arrays, token-reconstructed fidelity and original clean NLL/count/PPL/repetition reproduction pass.

Training job222739 completed0 in620s; matched evaluation/audit222740 completed0 in117s. The initial comparison cost737 allocated GPU-seconds,0.20472GPU-hours. Immutable0/3k/10k states plus the hardlinked final last.pt occupy928,503,962 unique checkpoint bytes. Atomic1k resume writes replace last.pt; no1k archive grid is retained. The explicitly temporary smoke states were removed by their own temporary-directory context. The full host suite ran276 tests successfully with63 Torch skips; all five targeted tests passed inside the allocation.

Artifacts under `results/continuation_20261103/`: `owt_no_exception_sources_v1/`, `owt_no_exception_smoke_gate.json`, `native_attention_owt_no_exception_seed1/shared_mlp3/`, `owt_no_exception_seed1_{3000,10000}.json` with NPZ and clean-audit files, `owt_no_exception_matched_{3000,10000}.json`, and `owt_no_exception_analysis/{summarize.py,summary.json,comparison.pdf}`. The final audit independently reconstructs metrics and checks immutable checkpoint and comparator provenance.

## Fixed n1024 original-distribution preservation

The completed extension uses generated A seed 20261229, independent original B seed 20261230, and independent calibration C seed 20261228. All sets contain 1,024 complete native-length chunks. GPT2-large final-valid-token features, source-special removal, FP32 extraction, native length 1,024, calibration bandwidth and official MAUVE settings remain unchanged. This measures preservation of the original generator, not fit to real OWT text.

| Generator | Independent-B MMD² U (lower closer) | MAUVE seed 25 | Seed 26 | Seed 27 |
|---|---:|---:|---:|---:|
| Independent original A |0.00000557|0.95713|0.96215|0.94646|
| Native attention, one shared MLP3 |0.05011876|0.11165|0.10918|0.10041|
| Native attention, native4 exception |0.02118161|0.46911|0.46664|0.50685|
| Native attention, native5 exception |0.04089134|0.12175|0.16226|0.19207|
| Shared attention, all native MLPs |0.02363998|0.50187|0.52714|0.58552|

Native4-minus-one-MLP MMD² is −0.02893715, with paired delete-one-sequence jackknife SE 0.00081122 conditional on fixed B and C. The three MAUVE values expose algorithm-seed variation, not statistical confidence intervals. MAUVE-star and frontier integrals are also retained in the machine-readable results. Fresh A fidelity is 67.312% versus 57.083%, a paired gain of 10.229pp [10.155,10.303]. The one-MLP baseline therefore has lower external PPL but substantially worse original-distribution preservation under both feature metrics. Native4 and the all-native-MLP comparator do not have a uniform ordering across these metrics.

All 1,024 original A tokens reproduce exactly. The earlier eight-sequence original/student evaluation prefix reproduces exactly; original and all three comparator first-16 feature prefixes reproduce bitwise. All checkpoint, token and feature hashes pass; the independent audit reconstructs every candidate's fidelity and MMD, and confirms all cached comparator MMD/MAUVE values are unchanged. Actual A/B/C sequence overlaps are zero.

![OWT original-distribution preservation](results/continuation_20261103/owt_no_exception_analysis/preservation.png)

Extension job 222743 completed with exit 0 in 101 allocated GPU-seconds. Including training and matched n256 evaluation, the complete baseline cost 838 GPU-seconds (0.23278 GPU-hours). Retained checkpoints occupy 928,503,962 unique bytes. The audited owned checkpoints, source snapshots and results occupied 950,633,583 logical bytes (951,689,216 allocated bytes) before writing this small display summary and figures. No new training or real OWT data was used for the extension.

Full preservation provenance and all metrics are in `results/continuation_20261103/owt_one_mlp_preservation_seed20261229/summary.json` and `owt_one_mlp_preservation_scores_seed20261229/summary.json`. The independent audit and figure source are `owt_no_exception_analysis/summarize_preservation.py`, with verified results in `preservation_summary.json`. Execution sources are frozen separately in `owt_one_mlp_preservation_sources_v1/`.

