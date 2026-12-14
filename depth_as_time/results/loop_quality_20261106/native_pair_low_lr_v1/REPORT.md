# Native-capacity recurrence pair

Two fixed2000-update native-capacity arms, identical initial function, seed20261106, n256. One additional scalar parameter. Equal updates but unequal FLOPs. All intervals condition on fitted checkpoints; PPL is not distributional equivalence.

Learned effective repeat gate: **0.005963**. Positive residual revisit.

| Model | Agreement to2step | KL to2step | Clean GenPPL | Repeated bigrams |
| --- | ---: | ---: | ---: | ---: |
| initial | 86.823% | 0.27664 | 208.36 | 0.02209 |
| trained_base | 87.326% | 0.25206 | 209.78 | 0.02237 |
| trained_pre | 87.399% | 0.25179 | 210.29 | 0.02228 |
| original_2step | 100.000% | 0.00000 | 187.00 | 0.02201 |

| Batch | Native12 ms | Gated16 ms | Original2step ms | Speedup vs2step |
| --- | ---: | ---: | ---: | ---: |
| 1 | 11.174 | 14.312 | 22.534 | 1.57x |
| 8 | 11.936 | 15.238 | 24.071 | 1.58x |

Timing includes fresh Gaussian input through argmax; eager implementation, no loading/tokenizer/scorer. Both initial model outputs were bitwise identical to the original, all256 original and target tokens matched the prior pilot, frozen boundaries had no gradients, and training noise exposure matched.

The repeated route is0–5,2–5,6–11; slots6 and11 execute once. The scalar gate allows a signed residual correction; it is not proof of teacher-time progression or inference-depth extrapolation.

[Paired contrasts, counts, timings and provenance](summary.json).
