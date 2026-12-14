# ELF endpoint averaging and frozen decoder substitutions

This probe separates three endpoint questions that the existing latent-MSE ensemble and dynamical handoff experiments do not identify. It does not test a semantic clock or real-text quality.

For each initial noise sequence, collect eight actual 64-step teacher Euler endpoints `X_r` and the one-step PD student latent `S`. Let `M` be the arithmetic mean of teacher endpoints and `Pbar` the arithmetic mean of their **teacher-decoded probabilities**. Decoder maps include the entire frozen decode-mode network at time 1, zero self-conditioning and guidance 2.5; they are not just vocabulary heads.

The primary outcome is tokenwise Jensen–Shannon divergence in nats between `Pbar` and each of four decoded distributions:

| Latent | Teacher decoder | PD student decoder |
| --- | --- | --- |
| Mean teacher endpoint `M` | `D_T(M)` | `D_S(M)` |
| One-step student endpoint `S` | `D_T(S)` | `D_S(S)` |

The first cell measures finite-ensemble noncommutativity: decoding the latent mean need not equal the mean decoded distribution. Decoder contrasts hold the latent fixed; latent contrasts hold the decoder fixed. Their signed interaction is retained. These are deterministic substitutions at specified inputs, not independent causal effects of the training algorithm. JSD does not supply an additive attribution of all error.

Report teacher-grid variation separately as `H(Pbar) − mean_r H(D_T(X_r))`, bounded by `log(8)`. The four-cell JSD is bounded by `log(2)`. They have different bounds and are not stacked as components of one total. Secondary outcomes are agreement with the mixture’s argmax, `KL(Pbar || decoded_distribution)`, and decoded entropy. Teacher-grid argmax agreement with the mixture is saved as an additional reference for interpreting agreement with a single sampled teacher trajectory.

## Prespecified collection and controls

- Seed 20261203, batch 2, guidance 2.5, eight random 64-step teacher grids, complete 1,024-position sequences. No amplitude rescaling.
- Eight independently sampled grids are shared across sequences to match the prior ensemble instrument. This differs from the training implementation’s per-example grids; sequence-bootstrap intervals condition on this fixed finite grid set.
- Use actual integrated endpoints, not the last clean prediction: the denominator clamp makes them different. At the fixed 0→1 interval the integrated endpoint equals the MSE target in real arithmetic; no claim of bitwise equality to the training inversion formula is made.
- Exactly compare student denoising, all four decoder wrappers, complete native PD output and a native-forward teacher trajectory with the probe wrappers. Check probability normalization and same-distribution JSD.
- Store full float32 teacher endpoint latents and student latents, actual grids, per-sequence metrics, argmax tokens, code/config hashes and artifact hashes. Stream probability mixtures; do not save eight full vocabulary-probability tensors.
- Run the full container test suite, then a two-sequence smoke. The frozen launcher selects 64 sequences if smoke collection takes at most six seconds, otherwise a 16-sequence pilot, within one five-minute GPU allocation. This branch depends only on timing, not observed outcomes.

## Interpretation rules

Large grid variation alone explains why different teacher trajectories can disagree; it does not show that the student realizes their conditional mean. A large `JSD(Pbar,D_T(M))` shows a decoder/averaging gap even at the empirical mean latent. The student-versus-mean contrast under a fixed decoder tests the remaining endpoint mismatch. A decoder effect at fixed latent identifies a difference between the frozen decoder maps, potentially including co-adaptation; it does not by itself show beneficial transport or improved language quality.

The preceding endpoint-MSE decomposition already leaves substantial error to the estimated mean target, and global amplitude correction explains little of it. This probe therefore preserves a separate student-latent mismatch arm rather than assigning all disagreement to averaging. Eight grids only approximate a population mean, and all conclusions remain conditional on the chosen sample, checkpoints and decoder instrument.

Implementation: [probe](elf/probe_decoder_averaging.py), [analytic/backend tests](tests/test_decoder_averaging.py), [frozen source hashes](results/continuation_20261103/elf_decoder_sources_v1/SOURCE_SHA256.json).

## Pilot and independent confirmation

Job 222517 completed with exit 0 in 97 seconds. The container suite passed 169 tests and skipped only the optional MAUVE dependency test. All native wrapper/endpoint and same-distribution JSD gates were exactly zero; mixture-normalization error was at most 2.38e−7. The two-sequence smoke took 7.35 seconds of collection, so the fixed timing rule selected a 16-sequence pilot, which took 46.37 seconds of collection.

| Pilot, n16 / seed20261203 | JSD to mixture | Mixture-argmax agreement |
| --- | ---: | ---: |
| Teacher decoder, mean teacher latent | 0.1961 | 81.24% |
| PD decoder, mean teacher latent | 0.1987 | 81.72% |
| Teacher decoder, student latent | 0.5324 | 21.01% |
| PD decoder, student latent | 0.5236 | 22.03% |

The pilot’s grid entropy variation is 1.0280 nats. Mean individual-grid entropy is only 0.01236 nats, while the mixture entropy is 1.0404 nats: the individual teacher decoders are sharp and differ across grids. A single teacher grid’s argmax agrees with the mixture argmax on 57.41% of positions on average. These quantities are distinct from agreement with a real target token.

Changing latent input at fixed teacher/PD decoder increases JSD by 0.3363/0.3249, whereas changing decoder at fixed mean/student latent changes it by +0.0026/−0.0088. This pilot localizes most of the additional mismatch to the student endpoint rather than the choice of decoder. It still shows a nonzero mean-latent decoding gap and does not identify why the student endpoint differs. KL and entropy effects are not interchangeable with the argmax result: both are preserved in the raw output.

[Pilot raw summary](results/continuation_20261103/elf_decoder_averaging_seed20261203/n16/summary.json), [audited display summary](results/continuation_20261103/elf_decoder_averaging_comparison/display_summary.json), [three-part figure](results/continuation_20261103/elf_decoder_averaging_comparison/decomposition.pdf).

The independent 64-sequence confirmation uses fresh noise **and a fresh eight-grid set**, seed 20261205, identical frozen Python sources and all four cells. Job 222521 completed with exit 0 in 220 seconds, including 184.94 seconds of collection. Combined with the pilot allocation, this used 317 GPU-seconds (0.0881 GPU-hours). The confirmation was authorized before observing its results and did not change settings according to the pilot sign.

| Confirmation, n64 / seed20261205 | JSD to mixture [95% interval] | Mixture-argmax agreement | KL to decoded distribution | Decoded entropy |
| --- | ---: | ---: | ---: | ---: |
| Teacher decoder, mean teacher latent | **0.21295** [0.20190,0.22427] | 78.76% | 6.9860 | 0.1712 |
| PD decoder, mean teacher latent | **0.21576** [0.20479,0.22706] | 79.29% | 9.0258 | 0.1420 |
| Teacher decoder, student latent | **0.52753** [0.51998,0.53492] | 21.57% | 12.7698 | 0.9957 |
| PD decoder, student latent | **0.51941** [0.51284,0.52570] | 22.59% | 14.0967 | 0.7470 |

All divergence and entropy values are in nats. Grid entropy variation is **1.09614** [1.04657,1.14508], with mean individual-grid entropy 0.01423 and mixture entropy 1.11036. Single-grid argmax agreement with the mixture is 54.44%.

The paired latent contrasts increase JSD by **0.31458** [0.30409,0.32506] under the teacher decoder and **0.30365** [0.29238,0.31483] under the PD decoder. The corresponding decoder contrasts are **+0.00281** [0.00230,0.00328] at the mean latent and **−0.00812** [−0.01046,−0.00585] at the student latent; interaction **−0.01093** [−0.01315,−0.00877]. This reproduces the pilot’s ordering with independent noise and grids.

![Three-part endpoint/readout audit](results/continuation_20261103/elf_decoder_averaging_comparison/decomposition.png)

Thus the student endpoint accounts for most of the additional **bounded-JSD and argmax** mismatch in these frozen comparisons. Decoder choice is not irrelevant: PD decoding increases KL to the mixture at both latent inputs, despite a small improvement in argmax agreement. The empirical mean latent also does not reproduce the full mixture distribution. These observations locate discrepancies between the tested maps; they do not establish undertraining, a unique training failure, a semantic interpretation, or a teacher clock.

All confirmation native exact gates remain 0; maximum probability-mixture normalization error is 2.38e−7. The CPU renderer independently verified all source/config/artifact hashes, finite full latent arrays, the entropy relation, every saved argmax agreement and all signed factorial contrasts. Intervals remain conditional on each run’s eight grids; the two grid sets are reported separately rather than converted into a population-over-grids confidence interval.

Artifacts: [confirmation raw summary](results/continuation_20261103/elf_decoder_averaging_seed20261205_n64/summary.json), [per-sequence metrics and token arrays](results/continuation_20261103/elf_decoder_averaging_seed20261205_n64/per_sequence.npz), [full teacher endpoints](results/continuation_20261103/elf_decoder_averaging_seed20261205_n64/teacher_endpoints.npy), [student latents](results/continuation_20261103/elf_decoder_averaging_seed20261205_n64/student_latents.npy), [auditor/renderer](results/continuation_20261103/elf_decoder_averaging_comparison/render.py).
