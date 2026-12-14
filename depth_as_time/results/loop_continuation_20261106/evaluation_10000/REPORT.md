# Longer recurrence study

Fresh1024 inputs, matched10000 total updates; original2step means distilled FMLM2, not undistilled FLM. Same-checkpoint r0/r2 are ablation/extrapolation of training at r1. Bootstrap intervals condition on checkpoints; multiple contrasts exploratory, no correction or convergence claim.

| Model | Block calls | Agreement toFMLM2 | KL | GenPPL | Repeat2 | Latency ms | Speedup vsFMLM2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original_1step | 12 | 86.958% | 0.27111 | 206.78 | 0.02282 | 12.171 | 2.03x |
| trained_base | 12 | 87.674% | 0.23898 | 206.27 | 0.02313 | 12.033 | 2.06x |
| pre_r0 | 12 | 87.690% | 0.23968 | 208.53 | 0.02289 | 12.126 | 2.04x |
| pre_r1 | 16 | 87.694% | 0.23826 | 206.34 | 0.02316 | 15.314 | 1.61x |
| pre_r2 | 20 | 87.651% | 0.23962 | 204.18 | 0.02350 | 18.421 | 1.34x |
| pre_fast_r0 | 12 | 87.531% | 0.24396 | 211.17 | 0.02228 | 12.101 | 2.04x |
| pre_fast_r1 | 16 | 87.699% | 0.23793 | 206.10 | 0.02315 | 15.087 | 1.64x |
| pre_fast_r2 | 20 | 87.410% | 0.24580 | 201.16 | 0.02392 | 18.630 | 1.33x |
| original_2step | 24 | 100.000% | 0.00000 | 187.53 | 0.02241 | 24.728 | 1.00x |

Repeating a checkpoint changes its computation, not its weights. Comparison to its r0 alone is insufficient: also compare to the separately trained12-call control and the unadapted original. Lower PPL alone does not establish quality if repetition/diversity worsens.

[All paired contrasts and source hashes](summary.json).
