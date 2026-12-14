# Fixed looped-quality pilot

Fixed short2000-update adaptation, one training seed, n256 paired sequences; intervals condition on checkpoints. Equal updates but unequal training FLOPs. No quality-equivalence or general recurrent-depth claim. Timing is eager implementation on one allocation, not a production benchmark.

| Model | Agreement to2step | KL to2step | Clean GenPPL | Repeated bigrams |
| --- | ---: | ---: | ---: | ---: |
| original_1step | 86.82% | 0.2766 | 208.36 | 0.0221 |
| original_4step | 88.96% | 0.4740 | 179.89 | 0.0203 |
| untrained_base | 74.23% | 0.8355 | 223.93 | 0.0238 |
| trained_base | 74.20% | 0.8302 | 229.94 | 0.0238 |
| untrained_middle | 41.10% | 8.3090 | 663.29 | 0.0091 |
| trained_middle | 73.31% | 0.8815 | 231.20 | 0.0243 |
| untrained_late | 43.90% | 5.1794 | 379.06 | 0.0198 |
| trained_late | 74.24% | 0.8377 | 225.28 | 0.0246 |
| original_2step | 100.00% | 0.0000 | 187.00 | 0.0220 |

## Same-allocation generation timing

| Batch | Route | Block calls | Median ms | p90 ms | Speedup vs2step |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | base | 12 | 10.226 | 10.621 | 2.09x |
| 1 | middle | 16 | 13.123 | 13.605 | 1.63x |
| 1 | late | 16 | 13.124 | 13.294 | 1.63x |
| 8 | base | 12 | 11.116 | 13.534 | 2.12x |
| 8 | middle | 16 | 14.030 | 17.369 | 1.68x |
| 8 | late | 16 | 14.203 | 18.739 | 1.66x |

Fresh Gaussian input through argmax, including projections and head; no tokenizer, scorer or model loading. Raw wall and CUDA timing arrays are retained. Lower latency alone does not establish an equal-quality comparison.

Paired fidelity/KL/PPL/repetition contrasts and source hashes: [summary.json](summary.json).
Historical parent token parity, independent sampler parity, actual repeated calls and gradients: [gates.json](gates.json).
