# Which original token decisions does the retained MLP recover?

At 10,000 updates, native6 on LM1B recovers 43.5% of the one-MLP baseline's mistakes and loses 6.4% of its correct tokens. Native4 on OWT recovers 32.1% and loses 6.2%. Even with access to the evaluation answers, a fixed vocabulary substitution applied to the baseline's output can reproduce at most 2.5% and 0.9% of these net accuracy gains.

## Paired token decisions

Both datasets use training seed 1 and 1,024 matched original-noise sequences per comparison. A rescue occurs when the exception produces the original model's token where the baseline disagrees. A loss is the reverse. The original token is the fixed generator's sampled-noise endpoint. All positions, including source specials, enter the overall fidelity counts.

| Dataset | Positions | Correct in both | Both wrong | Rescued | Lost | Net gain (pp) |
|---|---:|---:|---:|---:|---:|---:|
| LM1B | 131,072 | 70,023 | 31,773 | 24,502 | 4,774 | 15.05 |
| OWT | 1,048,576 | 561,480 | 305,681 | 144,335 | 37,080 | 10.23 |

The neighboring equal-capacity exception also rescues 5,789 of the 24,502 LM1B rescues and 29,208 of the 144,335 OWT rescues. The neighboring exception alone rescues another 2,046 and 15,698 baseline errors, respectively. The chosen exception improves many decisions specific to that placement. The one-MLP contrast also adds 4.72M parameters.

## An exact ceiling for output-token substitution

For each allowed lookup key, enumerate every associated original ID and choose the ID with the greatest count. Summing those maxima gives the exact best fidelity achievable by any lookup of that form on the observed evaluation set. A test-fitted ceiling deliberately uses evaluation labels. We also learned each table on independent input noise and applied it to evaluation inputs, retaining the baseline ID on unseen keys and preferring identity in ties.

| Information available to the lookup | LM1B ceiling, pp above one MLP | OWT ceiling, pp above one MLP |
|---|---:|---:|
| Baseline ID | 0.38 | 0.09 |
| Baseline ID and position octile | 1.63 | 0.51 |
| Baseline ID and previous baseline ID | 6.53 | 3.59 |
| Baseline ID and next baseline ID | 6.64 | 3.50 |
| Baseline ID and exact absolute position | 7.71 | 12.25 |
| Baseline ID and both immediate neighbors | 28.48 | 19.28 |
| Actual exception improvement | 15.05 | 10.23 |

The held-out vocabulary-only corrections change fidelity by −0.34 pp and −0.11 pp. The independently trained two-sided trigram corrections change it by −2.16 pp and −2.94 pp, with discovery coverage of only 23% and 49% of test keys. The two-sided oracle can memorize many sparse keys. These ceilings address decoders that receive the specified discrete IDs. They place no bound on corrections learned from hidden states, logits, or additional context. See [lookup results](lookup.json).

## Which target IDs contribute?

ASCII-letter pieces, allowing BERT continuation markers and GPT-2's leading-space marker, account for 94.7% of LM1B's net improvement and 96.0% of OWT's. The per-position gains within those pieces are 18.14 pp and 12.43 pp. The 50 most frequent IDs on independent discovery inputs cover 58.1% and 52.8% of the respective evaluation tokens, and account for only 12.4% and 0.6% of net gain.

Among 121 LM1B and 1,140 OWT non-special token types observed at least 20 times on both discovery and evaluation inputs, rank correlations of per-type gains across the two input draws are 0.833 and 0.940. The types cover 71.0% and 93.6% of non-special evaluation positions. On the 513 lowercase ASCII surface forms occurring at least 20 times in each dataset's evaluation, gain ranks correlate 0.412 across datasets. A descriptive linear rank adjustment for both corpora's counts and baseline agreements gives 0.374. The cutoff sensitivity from 10 to 100 observations is 0.403–0.582 unadjusted and 0.146–0.374 adjusted. This shared-vocabulary comparison counts BERT non-continuation IDs and GPT-2 IDs with a leading space. Either tokenizer can continue a word in the following piece. These results describe the fitted model pairs, and the rank adjustment does not identify a semantic cause. See [paired counts, additional thresholds and frequencies](retention.json).

## Does commitment predict an advantage for the same target token?

We compared the chosen-minus-neighbor fidelity difference at the original transition output depth against the same difference at the immediately adjacent depths. Positive values favor retaining the transition MLP more strongly in the transition group. We gave equal mass to both groups within each cell, using the smaller group count as its weight. The original adjustment used source-frequency bins and confidence quintiles within each sequence. The new adjustment matches the **exact target token ID** and original confidence quintile, either pooling sequences or requiring the same sequence. Exact matching changes the population with overlap. This is an exploratory sensitivity, conditioning on the original generator’s target identity as a descriptive covariate. The intervals below are whole-sequence delete-one jackknife normal approximations, conditional on the fitted models and fixed confidence bin edges.

| Dataset and model pair | Broad within-sequence frequency control | Exact ID + confidence, pooled | Exact ID + confidence, same sequence | Transition / adjacent coverage in same-sequence exact comparison |
|---|---:|---:|---:|---:|
| LM1B fresh, shared attention, 6@10k vs 7@60k | +11.56 | +6.77 [5.56, 7.98] | +2.67 [−2.98, 8.31] | 1.5% / 3.9% |
| OWT fresh, shared attention, 4@3k vs 5@10k | +19.88 | +5.55 [4.76, 6.33] | +3.95 [2.21, 5.69] | 7.1% / 18.7% |
| LM1B historical, native attention, 6@10k vs 7@10k | +13.28 | −0.30 [−1.44, 0.83] | −2.16 [−6.85, 2.52] | 1.3% / 3.4% |
| OWT historical, native attention, 4@10k vs 5@10k | +17.86 | +3.90 [3.20, 4.60] | +1.97 [0.80, 3.13] | 7.0% / 18.8% |

The fresh shared-attention comparisons reproduce the original broad-control estimates and effective sample sizes from raw arrays. When restricted to positions with a same-sequence exact match, the broad control itself yields +2.59 pp LM1B and +3.87 pp OWT. Thus support restriction accounts for much of the attenuation when sequence, target and confidence all have to match. The pooled fresh exact comparison covers 28.9% / 74.4% of LM1B transition / adjacent positions and 27.7% / 73.4% on OWT. For native attention the corresponding coverage is 29.2% / 74.8% and 27.3% / 73.0%. Requiring at least five observations per group within a pooled exact-match cell gives +4.57 / +4.03 pp for the fresh shared-attention pairs and −2.33 / +3.15 pp for the same-budget native-attention pairs. The OWT within-token result recurs across both allocations. LM1B depends on the allocation, comparison and overlap requirement. These subgroup findings do not reduce the measured overall fidelity gains. See [fresh pairs with coarse-support controls](fresh.json) and [same-budget native-attention comparisons](commit.json).

## Reproduction

From the repository root, run the following with a NumPy environment and the original Hugging Face cache in HF_HOME. The archived token arrays and exact tokenizer files are hashed in the outputs. The LM1B discovery/evaluation noise seeds are 1000004 (128 sequences) and 20261117 (1,024). The OWT seeds are 20261117 (256) and 20261229 (1,024). No original target sequence overlaps discovery and evaluation. The fixed shared-attention comparison uses its original confirmation inputs with seed 20261219.

```bash
python depth_as_time/results/compression_push/retention/analyze.py
python depth_as_time/results/compression_push/retention/lookup.py
python depth_as_time/results/compression_push/retention/commit.py
python depth_as_time/results/compression_push/retention/fresh.py
```
