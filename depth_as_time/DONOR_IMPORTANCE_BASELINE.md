# Fixed-donor importance baseline

The selection rule was fixed before training: replace each recipient's MLP projection with the sharing donor's projection, retain the recipient's norm2/AdaLN and all attention parameters, rank by mean endpoint KL(original || substituted), and exclude the donor's exact-self identity. This is an importance baseline matched to the compression donor, not a claim that individual frozen substitutions predict tied training.

The frozen experiment uses fresh seed 20261217, B2, 64 LM1B and 32 OWT sequences. Native final-head, self, and restoration checks are bitwise exact. Slot indices are zero-based. Whole-sequence bootstrap intervals condition on the checkpoint and finite noise sample.

| Model | Donor | Highest KL slot | Highest KL | Transition slot | Transition KL | Difference, 95% CI |
|---|---:|---:|---:|---:|---:|---|
| LM1B | 5 | 0 | 9.8262 | 6 | 5.6892 | 4.1371 [4.0023, 4.2706] |
| OWT | 3 | 0 | 17.6326 | 4 | 9.1364 | 8.4961 [8.4104, 8.5838] |

Slot 0 wins every bootstrap replicate in both models. The transition is second by KL in both. OWT's secondary argmax-damage ranking instead selects the transition, so this baseline does not exhaust generic importance metrics. Previously trained matching own-native slots are LM1B 5/6/7/11 and OWT 3/4/5/11; slot 0 had not been trained.

[Ranking plot](results/mechanism_audit/continuation_20261103/donor_damage_projection_seed20261217/donor_damage_ranking.png), [full measurements](results/mechanism_audit/continuation_20261103/donor_damage_projection_seed20261217/summary.json).

The authorized next experiment trains only own-native slot 0, preserving the exact existing 3,000-step recipe separately for each dataset: donor5/B8 for LM1B, donor3/B2 for OWT, seed0, Adam1e-4, hidden-state hint weight1 plus endpoint KL weight1, native embedding/head frozen. All block trainables total 11,877,888, equal to existing one-anchor models. Full optimizer/RNG checkpoints are preserved every1,000 steps. Evaluation checks exact teacher-token arrays, equal parameters, global fidelity/KL, then the previously fixed commitment-retention and quality protocols. The subsequent10k extension was authorized only after review of the3k results.

## Matched-budget results

Job 222543 completed both baselines and fresh-noise evaluations in 6m06s on one B200 (0.102 allocated GPU-hours). Native fold checks were bitwise exact. Every old/new heldout teacher-token array agrees exactly, as do the fresh-noise arrays used for quality and commitment; all variants have identical parameter counts. Three full checkpoints per dataset remain available for exact future resume. A separately authorized exact continuation to10k is described below.

On the original seed1000003 evaluation (LM n128, OWT n64):

| Dataset | Slot | Teacher-token agreement | KL |
|---|---:|---:|---:|
| LM1B | **0, selected importance baseline** | 45.947% | 2.4577 |
| LM1B | 5 | 44.885% | 2.5291 |
| LM1B | **6, transition** | **54.889%** | **1.6865** |
| LM1B | 7 | 46.558% | 2.3759 |
| LM1B | 11 | 44.214% | 2.5417 |
| OWT | **0, selected importance baseline** | 48.404% | 2.2644 |
| OWT | 3 | 46.133% | 2.4875 |
| OWT | **4, transition** | **52.280%** | **1.8175** |
| OWT | 5 | 46.335% | 2.4330 |
| OWT | 11 | 46.251% | 2.4590 |

Transition minus slot0 fidelity is 8.942pp [8.282,9.601] for LM1B and 3.876pp [3.551,4.208] for OWT, with sequence-bootstrap intervals conditional on the trained checkpoints. The KL improvements are .7711 [.7495,.7919] and .4469 [.4358,.4585]. Slot0 improves over OWT neighbors/terminal but does not overtake the transition at this budget. This rejects the specific predeclared largest-frozen-KL selection rule at 3k; it does not establish an asymptotic ranking or rule out other importance metrics.

Fresh n256 noise reproduces the fidelity/KL result. Using the exact existing commitment covariates and independently calibrated frequency bins, transition-anchor minus slot0 retention gains are:

| Dataset | Native transition tokens | Adjacent commitment tokens | Joint confidence × frequency matched contrast |
|---|---:|---:|---:|
| LM1B | +35.560pp | +6.690pp | +24.199pp [21.875,26.536] |
| OWT | +21.094pp | −2.914pp | +22.005pp [21.331,22.693] |

The LM sensitivity using 256 independent real-text frequency-calibration chunks gives +24.953pp [22.751,27.213]. These are descriptive retention contrasts with restricted overlap and coarse adjustment, not mediation estimates.

Legacy repo GPT2 PPL / unigram entropy on matched fresh noise: LM slot0 78.70 / 3.645 versus transition148.48 / 3.953; OWT slot0 158.86 / 4.288 versus transition264.97 / 4.684. Lower PPL accompanies reduced diversity and lower fidelity, so it is not treated as a standalone quality win. These are the historical quality protocol, not the later EOS/padding audit.

[Full paired comparison](results/continuation_20261103/damage_anchor0_comparison_3000.json), [LM retention](results/continuation_20261103/commit_damage_anchor0_lm1b_3000.json), [OWT retention](results/continuation_20261103/commit_damage_anchor0_owt_3000.json). Sources are archived under `results/continuation_20261103/damage_anchor0_sources`; the continuation wrapper only preserves immutable checkpoint links and checks frozen hashes. CPU suite: 207 tests pass, 43 skipped; GPU fold/evaluation gates pass in the completed job.

## Exact continuation to 10k

After reviewing the3k result, job222547 was authorized to resume only anchor0 in both datasets from preserved full3k state to10k. Adam, training noise generator, loss, learning rate, and architecture remain unchanged; checkpoints persist every1k. One GPU,15-minute cap, expected12–13minutes including fresh matched evaluation. The comparator set is existing seed0 native10k slots5/6/7 for LM1B and3/4/5 for OWT. The3k terminal rows are not mixed into this equal-budget10k comparison. Job222547 completed successfully in14m32s (0.242 allocated GPU-hours), including both fresh evaluations. Every checkpoint at1k intervals remains available.


| Dataset | Slot | 10k teacher-token agreement | KL |
|---|---:|---:|---:|
| LM1B | **0, selected importance baseline** | 52.374% | 2.0186 |
| LM1B | 5 | 51.031% | 2.0976 |
| LM1B | **6, transition** | **61.084%** | **1.3334** |
| LM1B | 7 | 53.223% | 1.9422 |
| OWT | **0, selected importance baseline** | 53.909% | 1.7864 |
| OWT | 3 | 50.766% | 2.1063 |
| OWT | **4, transition** | **58.513%** | **1.4327** |
| OWT | 5 | 52.637% | 1.9498 |

Transition minus slot0 fidelity remains8.710pp [8.069,9.363] for LM1B and4.604pp [4.286,4.904] for OWT. Corresponding KL improvements are.6851 [.6643,.7053] and.3537 [.3440,.3633]. Exact original-heldout and matched fresh teacher-token arrays and equal parameter counts pass for every comparison. The largest-frozen-KL slot therefore loses at both3k and10k; the longer-budget result closes the specific short-adaptation explanation over this range, without proving an asymptotic ordering.

Fresh n256 agreement/KL: LM slot0 52.261% /2.0309 versus transition61.005% /1.3477; OWT slot0 53.710% /1.7950 versus transition58.426% /1.4346. Legacy PPL/entropy remains a tradeoff: LM99.34 /3.812 versus148.40 /4.006; OWT174.25 /4.543 versus238.32 /4.809. These historical PPL numbers are descriptive only.

At10k, transition-anchor minus slot0 retention gains on native transition tokens versus adjacent commitment tokens are33.138pp versus8.828pp for LM1B and18.615pp versus1.517pp for OWT. The same primary joint confidence × generated-frequency matched contrasts are18.399pp [16.395,20.374] and15.426pp [14.821,16.024]. LM real-frequency sensitivity is19.790pp [17.792,21.771]. The confidence-bin edges and calibration are unchanged from3k because the original teacher and evaluation noise are unchanged.

[10k paired comparison](results/continuation_20261103/damage_anchor0_comparison_10000.json), [LM10k retention](results/continuation_20261103/commit_damage_anchor0_lm1b_10000.json), [OWT10k retention](results/continuation_20261103/commit_damage_anchor0_owt_10000.json).

The supported conclusion is narrow: the preidentified transition is a better native exception than the highest mean frozen-KL projection-damage slot under this fixed sharing recipe, in both datasets and at both budgets. The result does not show that transition is superior to every generic importance heuristic: OWT's frozen argmax-damage maximum is the transition itself. It also does not establish language exclusivity, semantic commitment, or an effect independent of the hinted distillation objective.
