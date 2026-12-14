# Longer recurrence study

Fresh1024 inputs, matched10000 total updates; original2step means distilled FMLM2, not undistilled FLM. Same-checkpoint r0/r2 are ablation/extrapolation of training at r1. Bootstrap intervals condition on checkpoints; multiple contrasts exploratory, no correction or convergence claim.

| Model | Block calls | Agreement toFMLM2 | KL | GenPPL | Repeat2 | Latency ms | Speedup vsFMLM2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original_1step | 12 | 86.893% | 0.27634 | 207.46 | 0.02316 | 12.051 | 2.00x |
| trained_base | 12 | 87.720% | 0.24306 | 206.59 | 0.02293 | 11.753 | 2.06x |
| pre_r0 | 12 | 87.658% | 0.24423 | 208.54 | 0.02260 | 11.774 | 2.05x |
| pre_r1 | 16 | 87.728% | 0.24236 | 206.73 | 0.02296 | 14.783 | 1.63x |
| pre_r2 | 20 | 87.694% | 0.24335 | 204.43 | 0.02323 | 18.141 | 1.33x |
| pre_fast_r0 | 12 | 87.528% | 0.24883 | 210.93 | 0.02206 | 11.565 | 2.09x |
| pre_fast_r1 | 16 | 87.765% | 0.24222 | 206.59 | 0.02295 | 14.849 | 1.63x |
| pre_fast_r2 | 20 | 87.488% | 0.24922 | 201.55 | 0.02367 | 18.060 | 1.34x |
| original_2step | 24 | 100.000% | 0.00000 | 186.91 | 0.02247 | 24.157 | 1.00x |

Repeating a checkpoint changes its computation, not its weights. Comparison to its r0 alone is insufficient: also compare to the separately trained12-call control and the unadapted original. Lower PPL alone does not establish quality if repetition/diversity worsens.

[All paired contrasts and source hashes](summary.json).
