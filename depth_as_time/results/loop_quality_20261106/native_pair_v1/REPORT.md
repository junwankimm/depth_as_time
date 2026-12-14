# Native-capacity recurrence pair

Two fixed2000-update native-capacity arms, identical initial function, seed20261106, n256. One additional scalar parameter. Equal updates but unequal FLOPs. All intervals condition on fitted checkpoints; PPL is not distributional equivalence.

Learned effective repeat gate: **0.030825**. Positive residual revisit.

| Model | Agreement to2step | KL to2step | Clean GenPPL | Repeated bigrams |
| --- | ---: | ---: | ---: | ---: |
| initial | 86.823% | 0.27664 | 208.36 | 0.02209 |
| trained_base | 86.014% | 0.29394 | 208.67 | 0.02256 |
| trained_pre | 86.038% | 0.29240 | 209.71 | 0.02249 |
| original_2step | 100.000% | 0.00000 | 187.00 | 0.02201 |

| Batch | Native12 ms | Gated16 ms | Original2step ms | Speedup vs2step |
| --- | ---: | ---: | ---: | ---: |
| 1 | 11.042 | 13.967 | 21.940 | 1.57x |
| 8 | 11.230 | 14.247 | 22.841 | 1.60x |

Timing includes fresh Gaussian input through argmax; eager implementation, no loading/tokenizer/scorer. Both initial model outputs were bitwise identical to the original, all256 original and target tokens matched the prior pilot, frozen boundaries had no gradients, and training noise exposure matched.

The repeated route is0–5,2–5,6–11; slots6 and11 execute once. The scalar gate allows a signed residual correction; it is not proof of teacher-time progression or inference-depth extrapolation.

[Paired contrasts, counts, timings and provenance](summary.json).
