# When can a one-step generator still change an agreeing word?

**Finding.** With the late subject intervention and the original verb state, the two subject conditions produced their respective verbs in 1/62 LM1B and 0/31 OpenWebText sequences. Setting the verb to a balanced mean for its two inflections at that same depth raised the counts to **49/62 and 21/31**. Both conditions have three blocks left. This local dependency remains controllable late when the word being updated can respond. The native token’s commitment time supplied little guidance about which depth to use.

We ask whether depth can guide an intervention on the **content** of a generated sentence. Take a frozen, released FMLM, change a pronoun at a single depth, and read the auxiliary elsewhere in the same sequence. Each sequence keeps its initial noise and supplies its own controls. The requested inflection must win against the entire vocabulary. All experiments ran on CPU with the original 12-block weights and no additional training.

## Editing a naturally generated pair

We sampled complete, locally agreeing English pairs such as `they were`, changing the pronoun at one position by a difference of mean activations. A same-number pronoun swap has the same perturbation norm at that depth. The odds column measures the change in log probability of the requested versus original verb, after subtracting the same-number control. These probabilities can both be small. The adjacent-minus-distant comparison uses sequences that contain the original verb elsewhere. Each row below uses held-out seed 62117.

| Model | Depth 3 pronoun | Depth 3 pronoun + verb | Depth 9 pronoun | Depth 9 pronoun + verb | Depth 3 excess log-odds [95% CI], nats | Same statistic, adjacent minus distant |
|---|---:|---:|---:|---:|---:|---:|
| LM1B | 37/67 | 4/67 | 58/67 | 1/67 | +7.4 [+6.3, +8.7] | +6.9 [+5.4, +8.5] |
| OpenWebText | 21/45 | 0/45 | 39/45 | 0/45 | +6.6 [+5.1, +8.0] | +6.3 [+4.9, +7.7] |

Choosing a different revision depth for each example from its original trace did little. We moved the subject immediately before the final uninterrupted run of the verb’s original argmax. The single shuffled timing baseline reassigns the same depths between sequences. An additional control averages over assignments on the measured fixed-depth grid. The best common depth was chosen on seed 61453 before evaluating the fresh stream. Depth 0 is the embedding state.

| Model | Own timing, joint | Shuffled, joint | Held-out common depth, joint | Own minus reassigned on grid, pp [95% CI] | Isolated pair edit with every other ID preserved at depth 3 |
|---|---:|---:|---:|---:|---:|
| LM1B | 2/67 | 2/67 | input, 4/67 | -1.0 [-3.3, +0.9] | 0/67 |
| OpenWebText | 0/45 | 0/45 | input, 1/45 | -0.5 [-1.5, +0.0] | 0/45 |

Merely marking the verb for revision also gave low recovery. On another noise stream we excluded just the old verb from the output vocabulary. LM1B selected the correct alternative in 5/125 early, 7/125 late and 0/125 from the unedited runner-up. OpenWebText selected it in 6/56 early, 5/56 late and 2/56 from the original runner-up. Only three LM1B examples and one OpenWebText example contained an intervening adverb. These results concern almost entirely adjacent words.

## Holding the verb’s local evidence fixed

At depth 3 we replaced the hidden state of the auxiliary by the midpoint of the mean states for its two inflections, e.g. `was` and `were`. Independent donor generations supply the two vectors, with equal weight for each inflection. Original and altered subjects face exactly the same verb state. We count an example only when **the original subject yields the original verb and the changed subject yields the correct counterpart**. A fixed choice such as always outputting `was` cannot score. The stricter joint measure also requires both subjects to be exactly right.

| Model and noise seed | Early, depth 3 | Late, depth 9 | Same number at depth 3, accidental flip | Early minus late, pp [paired 95% CI] | Both pronouns and both verbs, early / late |
|---|---:|---:|---:|---:|---:|
| LM1B, discovery | 23/63 | 5/63 | 1/63 | +28.6 [+17.5, +39.7] | 18/63 / 3/63 |
| LM1B, replication | 22/61 | 7/61 | 3/61 | +24.6 [+14.8, +36.1] | 15/61 / 3/61 |
| OpenWebText, discovery | 13/29 | 3/29 | 2/29 | +34.5 [+17.2, +51.7] | 9/29 / 1/29 |
| OpenWebText, replication | 13/29 | 6/29 | 0/29 | +24.1 [+6.9, +41.4] | 7/29 / 3/29 |

![Fixed-depth raw edits and ambiguous-verb results on independent noise](results/agreement_edit/edit_by_depth.png)

For LM1B replication sequence 3, the original local text contained *when , they were out of the*. Both verb conditions start with the same midpoint. Leaving the subject alone produced *they were*. Requesting *he* early gave *he was*, and requesting *he* late gave *he were*. The matched same-number perturbation yielded *who was*, an example of collateral effects. The rest of the sentence can change in all hidden-state edits.

The comparison on the same discovery examples checks the importance of the local state. Each entry below counts the original and requested verb in their respective worlds. For untouched verb states the first condition holds by construction.

| Model | Native verb and early pronoun edit | Midpoint verb and early pronoun edit | Paired difference, pp [95% CI] |
|---|---:|---:|---:|
| LM1B | 2/63 | 23/63 | +33.3 [+20.6, +46.0] |
| OpenWebText | 0/29 | 13/29 | +44.8 [+27.6, +62.1] |

## Resetting the verb again at depth 9

The depth-9 arm above has already spent six blocks with the original pronoun. We repeated the depth-3 midpoint operation, ran those same six blocks, then reset the verb again using the corresponding depth-9 midpoint from the same independent donors. Only the subject differs between the two depth-9 worlds. This asks if refreshing local verb evidence restores susceptibility to a late subject edit. The comparison was added after seeing LM1B and used the same replication sequences.

| Model | Original late treatment | Late with fresh midpoint | Early treatment | Late reset minus original late, pp [95% CI] | Early minus late reset, pp [95% CI] |
|---|---:|---:|---:|---:|---:|
| LM1B | 7/61 | 37/61 | 22/61 | +49.2 [+36.1, +62.3] | -24.6 [-39.3, -9.8] |
| OpenWebText | 6/29 | 22/29 | 13/29 | +55.2 [+34.5, +75.9] | -31.0 [-51.7, -10.3] |

## One late intervention on fresh natural generations

The reviewer control suggested a simpler test. We used independent noise seed 62131 and kept the native trajectory through depth 9. At this depth we changed the subject and gave the marked verb its midpoint, with just three ordinary blocks left. We also ran the original subject, the norm-matched same-number edit, and the opposite-number subject edit with the native verb state left intact. Both-world scoring is identical for all arms. The native unchanged world is correct by case selection.

| Model | Native verb + opposite subject | Midpoint + same-number swap, accidental flip | Midpoint + opposite subject | Difference from native, pp [95% CI] | Both subjects and both verbs | Both worlds also preserve every other token |
|---|---:|---:|---:|---:|---:|---:|
| LM1B | 1/62 | 0/62 | 49/62 | +77.4 [+66.1, +87.1] | 44/62 | 1/62 |
| OpenWebText | 0/31 | 0/31 | 21/31 | +67.7 [+51.6, +83.9] | 20/31 | 0/31 |

We replayed the original, unedited sequence to check which specific verbs were already settled. Among verbs with the same full-vocabulary top choice at every readout from depth 9 through 12, success across both subject conditions increased from native to midpoint as follows: LM1B **1/52 → 42/52**, OpenWebText **0/23 → 16/23**. This post hoc check restricts the comparison to positions whose original trajectory had already stabilized.

With the single late intervention, the median number of other positions changing in the opposite-subject world was two on LM1B and six on OpenWebText. The marked tokens could be copied into the original sentence when that is the desired edit. Scoring such a splice would enforce preservation by construction.

## Scope and interpretation

Adjacent pronoun–auxiliary agreement provides a causal readout of whether an intervention reaches a different position. These experiments supply the location and, in the midpoint condition, the two lexical forms. An independent research-stage reviewer identified the late reset as the decisive comparison, and judged local responsiveness a stronger claim than standalone editor performance. A grammar lookup would give the intended pair in every example of this constructed task. The midpoint may be outside the distribution of ordinary hidden states. Lexical co-occurrence and syntactic agreement are entangled here. The two fixed checkpoints share a model family. Each bootstrap resamples whole generated sequences, conditional on the fitted vectors. LM1B supplied a single eligible depth-calibration donor for *does*. Depth-specific pronoun directions differ, though each same-number control matches its cross-number counterpart’s norm within depth. A retrospective edit costs an initial pass and a suffix replay.

We also asked whether the order of commitment inside a phrase transfers from student depth to teacher diffusion time. With both models generating the identical pronoun and verb, student/teacher agreement on which word settles first exceeded pairing the same phrase across different sequences by +6.7 pp [−9.4, +24.1] for held-out LM1B and +0.2 pp [−9.8, +10.2] for OpenWebText. These intervals leave teacher-specific timing unresolved. In the separate natural student edits, a sequence-and-depth fixed-effects analysis found no clear discrete drop in responsiveness at the verb’s own commitment boundary. Replication estimates were −1.0 nats [−2.8, +0.8] for LM1B and −1.4 [−3.6, +0.8] for OpenWebText. The early/late intervention alone measures a property of the frozen student.

Prior work already uses interventions to test grammatical behavior and differences of mean activations to steer transformers. Here the research question is when one generated position can change another in a one-step flow model. [Finlayson et al., ACL 2021](https://aclanthology.org/2021.acl-long.144/) · [Rimsky et al., ACL 2024](https://aclanthology.org/2024.acl-long.828/)

The [protocol and sequence selection](results/agreement_edit/PROTOCOL.md), [per-sequence outputs, controls and plotting code](results/agreement_edit), [checkpoint and source archive hashes](results/agreement_edit/provenance.json), and [raw-ID verification](results/agreement_edit/verify_outputs.py) are included. The natural-edit replay reproduced every included verb commitment depth at full sequence and vocabulary shape. We excluded one LM1B replication pair with a continuing wordpiece.
