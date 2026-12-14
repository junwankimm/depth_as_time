# Which part of a one-step language generator benefits from private capacity?

A token *commits* at the first readout after which its argmax stays equal to its final generated ID. On the released one-step FMLMs, the largest cohort commits immediately after zero-indexed block 6 on LM1B and block 4 on OpenWebText (OWT). The sites were selected in earlier work. Here we ask what changes when a private MLP is placed at that site, which function the MLP acquires during compression training, and whether a token's commitment predicts a causal effect on itself or other positions. All interventions start from the released full-horizon one-step query. Each corpus has its own original FLM solver and tokenizer. [Measurement protocol](results/commitment_exchange/PROTOCOL.md) · [Earlier teacher-time tests](REFEREE_DEVELOPMENT_RESULTS.md)

**Finding.** The native token-decision peak identifies where a compressed model benefits from keeping a private MLP. The selected model also matches the actual original-FLM endpoint more often. Changing the surrounding attention architecture changes how much the fitted model loses when its private MLP is restored to its original weights. After matching token identity, student commitment and confidence, the original solver's decision time adds little measurable information about the allocation gain.

![FLM agreement gained by protecting the peak, lost when restoring the original projection, and its dependence on solver time](results/commitment_exchange/solver_allocation.png)

## Allocation, restoration and exchange

We compare historical students trained for 10,000 updates on the same seed, loss and data stream within each dataset. Every student shares attention projections across the 12 blocks and uses one shared MLP plus a single private MLP. Only the choice of private slot and its inherited initialization differ across trained architectures. Slot 0 is the rival selected by the largest frozen donor KL, and the successor is the adjacent control. We regenerate the same initial noise used by a separate 128-query original-FLM solver evaluation and require every released FMLM endpoint to reproduce exactly. The 96 LM1B sequences contain 12,288 token positions and the 48 OWT sequences contain 49,152. Agreement is token identity under common initial noise. An original solver continuation has its own generative errors. This metric measures coupled solver fidelity.

| Private MLP location | LM1B native FMLM | LM1B original FLM | OWT native FMLM | OWT original FLM |
|---|---:|---:|---:|---:|
| Block 0 | 52.50% | 37.00% | 53.09% | 33.48% |
| Commitment peak | **60.92%** | **41.89%** | **58.05%** | **36.07%** |
| Successor | 52.70% | 37.24% | 52.09% | 33.43% |

Relative to block 0, placing the private MLP at the transition buys +4.89 pp [4.32, 5.49] original-solver agreement on LM1B and +2.59 pp [2.30, 2.89] on OWT. Relative to the successor it buys +4.65 pp [4.08, 5.21] and +2.64 pp [2.38, 2.89]. Whole-model parameter counts stay fixed within each comparison at 59.09M and 89.42M, respectively. The released FMLM and original FLM themselves agree on 49.20% and 42.98% of positions. About 88% and 87% of the gains over block 0 come from positions where both references already agree. On their disagreement set the change in original-FLM agreement is +1.17 pp [0.58, 1.75] and +0.57 pp [0.31, 0.84]. Fidelity to the released FMLM on those same disagreement positions increases by a larger +8.12 pp and +4.72 pp. This pattern favors improved reproduction of the distilled generator as the main source of the overall solver gain. [LM1B trained intervention](results/commitment_exchange/LM1B_trained.json) · [OWT trained intervention](results/commitment_exchange/OWT_trained.json)

We next change only the trained private projection inside each fitted model. *Reset* restores that slot's released FMLM weights. *Re-tie* replaces it with the same recipient network's trained shared MLP. Re-tying after training tests the dependence of the fitted network on this module. A separately trained all-shared network can adapt to sharing throughout optimization.

| Original-FLM agreement | LM1B full | LM1B reset | LM1B re-tied | OWT full | OWT reset | OWT re-tied |
|---|---:|---:|---:|---:|---:|---:|
| Block 0 | 37.00% | 35.86% | 1.11% | 33.48% | 31.74% | 2.63% |
| Peak | 41.89% | 19.30% | 6.10% | 36.07% | 33.60% | 0.55% |
| Successor | 37.24% | 26.04% | 19.24% | 33.43% | 25.99% | 20.76% |

The two trained peak projections depend on adaptation to different degrees. LM1B loses **22.59 pp** when its peak projection is reset. OWT loses **2.47 pp**. The reset retains 37% and 93% of the respective original-FLM advantage over post-training re-tying. These percentages condition on the separately fitted remaining weights and use a severely degraded re-tied reference. The absolute scores in the table show how much value the original MLP contributes by itself in each scaffold.

### Does the fitted MLP transfer?

For each of two training seeds we swapped in the private MLP from the other seed at the same slot. Both networks started from the same pretrained weights. We averaged the two directed comparisons before constructing paired sequence intervals. At the peak the original-FLM score was **42.00% with its own MLP and 41.87% with the other seed's** on LM1B. On OWT the scores were **35.99% and 35.95%**. The own-minus-swap differences were +0.13 pp [−0.05, 0.29] and +0.04 pp [−0.03, 0.11]. The donor from the other training seed recovers +23.28 pp [22.49, 24.07] over the released initialization on LM1B and +2.14 pp [1.88, 2.42] on OWT. The successor also transfers well across the same two seeds. Different MLPs still change 8.33% and 5.60% of the peak models' individual generated IDs. Portability here concerns aggregate fidelity within a fixed compression architecture. [LM1B reciprocal exchanges](results/commitment_exchange/LM1B_cross_seed.json) · [OWT reciprocal exchanges](results/commitment_exchange/OWT_cross_seed.json)

We then kept training seed 1 and exchanged the same-slot private MLP across two attention layouts, in both directions. One recipient has one shared attention set and the other has 12 independent attention sets. Both start from the same released model and use 10,000 updates. This comparison changes the fitted surrounding network, attention parameter count and attention initialization pattern together. The paired *within-recipient* changes below all use the same 48/24 reference sequences.

| Peak MLP, original-FLM agreement | Shared attention, own | Shared, other layout | Shared, reset | Independent attention, own | Independent, other layout | Independent, reset |
|---|---:|---:|---:|---:|---:|---:|
| LM1B | 42.14% | 20.15% | 17.81% | 45.28% | 43.12% | 44.48% |
| OWT | 36.17% | 34.84% | 34.27% | 39.80% | 38.96% | 39.30% |

The peak's reset penalty on LM1B moves from **24.33 pp** with shared attention to **0.80 pp** with independent attention. The paired difference is 23.54 pp [22.36, 24.77]. On OWT the corresponding costs are **1.90** and **0.50 pp**, a difference of 1.40 pp [1.02, 1.80]. With independent attention the *reset* peak model still beats the *reset* successor model by 6.09 pp on LM1B and 4.38 pp on OWT. The fitted networks preserve different amounts of the released transition computation. LM1B's large acquired correction appears when attention is extensively shared. This narrows the practical interpretation: the native peak identifies a valuable location, while the surrounding sharing scheme determines how much the fitted model depends on modifying that location. Every reset occurred after training the full architecture. Freezing the MLP throughout optimization is a distinct experiment. [LM1B layout exchange](results/commitment_exchange/LM1B_cross_layout.json) · [OWT layout exchange](results/commitment_exchange/OWT_cross_layout.json)

## A local commitment and its effect on other words

We replaced the released MLP at a single block with the MLP used as the historical sharing donor. In a mixed pass, half the positions receive the donor independently, and a complementary pass reverses the mask. Both passes use the full model suffix, with dense attention. This allows us to measure the effect of replacing peer MLPs while preserving a token's own MLP. The own-assignment contrast is randomized over peers. Individual complementary passes do change the peer set.

| Checkpoint and site | Token changed with its own MLP intact and half its peers replaced | Additional change from replacing its own MLP at half exposure | All positions replaced |
|---|---:|---:|---:|
| LM1B 0 | 61.2% | +36.6 pp | 97.7% |
| LM1B 6, peak | 34.4% | +49.4 pp | 89.5% |
| LM1B 7 | 18.9% | +12.0 pp | 37.1% |
| OWT 0 | 75.4% | +21.2 pp | 96.5% |
| OWT 4, peak | 38.4% | +60.3 pp | 98.9% |
| OWT 5 | 25.9% | +18.4 pp | 49.7% |

Each row uses the 32/12-sequence confirmation stream. The third step from mixed to all-donor changes the remaining peer MLPs while the own MLP stays replaced. Block 0 already destroys many endpoints through peers, leaving limited room for its own argmax effect. Dividing the net own change by the available intact fraction gives 94% at LM1B block 0 and 75% at its peak. On OWT the figures are 86% and 98%. Absolute frozen damage provides a different ranking depending on the intervention and metric.

The more informative comparison holds the final token ID and its original confidence quintile fixed. For positions committing at the peak versus one readout earlier or later, we compare how much more the own assignment changes the endpoint at the peak than at the successor. This difference in differences was **+19.1 pp [5.1, 33.2] on LM1B** and **+15.9 pp [8.6, 23.3] on OWT** on the confirmation stream. The earlier stream gave +19.7 pp [−3.8, 43.2] and +17.0 pp [3.7, 30.3]. The confirmation comparison had 147/671 effective observations per cohort after stratum weighting, covering 15.5%/20.0% of peak-committing positions. The location where the native readout settles predicts local vulnerability to sharing on this overlap. It is a retrospective label on the native trajectory. [LM1B randomized exposure](results/commitment_exchange/LM1B_exposure.json) · [OWT randomized exposure](results/commitment_exchange/OWT_exposure.json)

### Does a newly decided word influence other words more?

Within one sentence, pair positions that end on the exact same non-special token ID. At the peak replace only positions that settle there, or only their partners that settle later. The two conditions perturb the same number of sources, read the same untouched recipients, and can match the post-block residual perturbation norm within each pair. On the confirmation stream, peak-settling sources caused **+0.042 nats [0.009, 0.078]** more native-word NLL damage on LM1B and **+0.081 [0.029, 0.127]** on OWT. The earlier stream gave +0.023 [−0.044, 0.085] and +0.097 [0.044, 0.153]. The reviewer removed recipients with any source word ID and balanced nearest-source distances within each sentence. The confirmation differences persisted at +0.063 and +0.114 nats. [LM1B source results](results/commitment_exchange/LM1B_sources.json) · [OWT source results](results/commitment_exchange/OWT_sources.json) · [Independent sensitivity analyses](results/commitment_exchange/referee_source_geometry.json)

There is an important competing explanation. Even the closest available same-word pair had an average peak-minus-later final-confidence gap of 0.157 on LM1B and 0.176 on OWT. We repeated the actual forward passes using only pairs within 0.05 probability and equalized the injected norms across *both* sources and *both* tested sites. This left 46 and 307 pairs, reducing dose as well as confidence imbalance. Across all designated untouched recipients, the extra source contrast at the peak relative to the successor was +0.013 [−0.010, 0.040] and +0.001 [−0.016, 0.018] nats. The reviewer's lexical and distance-balanced subset retained an additive OWT contrast. A common multiplicative amplification at the earlier block explains that comparison within uncertainty. [LM1B site control](results/commitment_exchange/LM1B_specificity.json) · [OWT site control](results/commitment_exchange/OWT_specificity.json)

We then used a separate noise stream and paired sources committing at *exactly* the peak and its successor, requiring identical final IDs, a confidence difference at most 0.05, and matched perturbation norms across all four arms. A clock that identifies when a word exerts the greatest influence on its peers predicts a crossover. We found 56 matched pairs in 44 of 96 LM1B sequences and 775 in all 48 OWT sequences. The native endpoint NLL interaction was **−0.004 [−0.017, 0.010]** on LM1B and **+0.002 [−0.006, 0.009]** on OWT. The corresponding original-solver endpoint interactions were −0.012 [−0.034, 0.014] and −0.005 [−0.025, 0.018]. Neither checkpoint yielded the predicted positive-then-negative group ordering. The broad peer effect and the narrower test condition on different populations and doses. [LM1B adjacent sources](results/commitment_exchange/LM1B_adjacent.json) · [OWT adjacent sources](results/commitment_exchange/OWT_adjacent.json)

## Does teacher time predict the allocation gain?

Among positions where the original solver and released one-step generator agree, the later the solver settled, the more the compressed model seemed to benefit from the peak MLP. We compared peak and successor retention on the same non-special positions. We then held fixed the exact final ID, the released student's commitment depth and its confidence quintile. Solver time is the index of the first *saved* query after which the final word stays fixed. Queries were saved every two steps plus the final query. The median observed solver lock was query 2 on both datasets. The 90th percentiles were query 4 on LM1B and query 6 on OWT. The table expresses the single fitted slope per four queries, a direct unit conversion from the prespecified 32-query scale.

| Change in peak-minus-successor solver agreement per 4 later queries | LM1B | OWT |
|---|---:|---:|
| Marginal, on supported positions | +1.72 pp [0.81, 2.63] | +0.94 pp [0.57, 1.31] |
| Within exact shared answer, native depth and confidence quintile | +0.42 pp [−0.41, 1.24] | −0.17 pp [−0.50, 0.17] |

3,862 of 5,539 eligible LM1B positions and 17,698 of 21,011 OWT positions had a matching stratum in another sequence. Of these, 2,315 and 14,441 belonged to strata with observed teacher-time variation. This is a conditional association: native commitment may already carry teacher timing. The comparison asks whether knowing the solver's actual time adds predictive value once the native indicators are available. The raw timing trend is reproducible; its residual after matching is unresolved and has different signs. [LM1B solver timing](results/commitment_exchange/LM1B_teacher_timing.json) · [OWT solver timing](results/commitment_exchange/OWT_teacher_timing.json)

Intervals resample whole sequences, preserving interventions, checkpoints and paired inputs. Exact-ID/quintile standardization refits its overlap in each leave-one-sequence-out jackknife. The two adaptation seeds share pretraining. Intervals over generated sequences condition on the fitted weights. The stage used existing trained checkpoints and bounded CPU inference. [Protocol and stream sizes](results/commitment_exchange/PROTOCOL.md)

**Verification.** Every archived released endpoint reproduced under the CPU bfloat16 path. The checks compare shared-condition outputs across separate collectors, assert agreement of checkpoint parameter keys and dimensions, and verify source-pair identities and injected norms. The CPU-compatible DIT loader removes the two unused FlashAttention imports and uses the native PyTorch attention implementation. The repository test suite ran 279 tests on that path with one dependency skip. The plain CPU environment lacked FlashAttention for the separate Gaussian export test. The cluster rejected a one-GPU test-QoS allocation, so this stage's numerical experiments and regression checks used CPU. [Collector](commitment_exchange.py) · [Cross-architecture validation](summarize_commitment_exchange.py)
