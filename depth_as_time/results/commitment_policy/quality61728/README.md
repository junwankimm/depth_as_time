# Fresh LM1B generation quality, seed 61728

## Results

Under shared attention at 600 updates, training the private peak increased native agreement by 22.83 percentage points (95% paired interval 21.84 to 23.77), reduced repeated bigrams by 39.13 points (36.60 to 41.69), and increased mean within-sequence entropy by 1.620 nats (1.554 to 1.688). The frozen arm's low PPL coincided with severe repetition. Under independent attention, the agreement difference was 0.28 points (−0.17 to 0.74) and the repeat-2 difference was −0.03 points (−0.29 to 0.22). The train/freeze PPL ratio was 0.976 (0.953 to 0.998).

For independent attention at 600 updates, the frozen peak reached 57.84% fresh native agreement, the frozen successor 44.32%, and the no-private control 42.25%. The frozen peak's paired gains were 13.51 points (12.56 to 14.55) over the frozen successor and 15.59 points (14.53 to 16.69) over no private MLP. The three matched arms had 33,107,712 trainable parameters. The frozen private models each stored 4,722,432 additional parameters. Per-sequence results are in `controls600_fresh.json`.

For the 10k private peak, widening from 64 to 256 improved native agreement by 13.64 points (12.72 to 14.59) and reduced repeat-2 by 7.26 points (6.58 to 7.91), while PPL increased from 103.55 to 180.43. At width 256 the peak exceeded the successor in native agreement by 4.05 points (3.25 to 4.87), reduced repeat-2 by 0.61 points (0.08 to 1.13), and increased within-sequence distinct-1 by 2.29 points (1.57 to 3.00). Their PPL ratio was 0.980 (0.936 to 1.025). Corpus type counts were lower for the peak even though mean within-sequence distinct-1 was higher.

The width-256 peak improved native agreement over the separately trained all-shared baseline by 3.36 points (2.65 to 4.08). The PPL ratio was 0.953 (0.913 to 0.994), the repeat-2 difference was 0.06 points (−0.36 to 0.50), and the within-sequence entropy difference was 0.036 nats (0.017 to 0.055). The peak produced 269 corpus types compared with 364 for all-shared, 658 for the full peak and 1,192 for the original. These outcomes support a fidelity and within-sample diversity comparison for these particular trained models. Direct judgments of text quality require other evidence.

| Model | Native IDs (%) | Strict PPL | Repeat-2 (%) | Distinct-1 (%) | Entropy (nats) | Corpus types |
|---|---:|---:|---:|---:|---:|---:|
| Original one-step LM1B | 100.00 | 211.28 | 2.03 | 67.91 | 4.217 | 1192 |
| 96, independent attention, train peak | 8.97 | 38.35 | 44.39 | 20.19 | 2.163 | 61 |
| 96, independent attention, freeze peak | 7.91 | 30.45 | 51.87 | 17.05 | 2.050 | 57 |
| 96, independent attention, freeze successor | 9.63 | 36.46 | 43.16 | 20.70 | 2.140 | 48 |
| 96, independent attention, no private MLP | 9.69 | 35.43 | 43.00 | 21.00 | 2.138 | 54 |
| 600, independent attention, train peak | 58.12 | 285.91 | 2.37 | 59.42 | 3.988 | 580 |
| 600, independent attention, freeze peak | 57.84 | 293.09 | 2.40 | 59.83 | 3.991 | 587 |
| 600, shared attention, train peak | 37.99 | 283.00 | 3.28 | 52.95 | 3.779 | 402 |
| 600, shared attention, freeze peak | 15.16 | 31.81 | 42.41 | 23.46 | 2.159 | 95 |
| 10k, full private peak | 61.08 | 289.99 | 2.35 | 61.25 | 4.061 | 658 |
| 10k, compact peak, width 64 | 40.09 | 103.55 | 10.87 | 33.60 | 3.304 | 276 |
| 10k, compact successor, width 64 | 46.35 | 197.71 | 4.30 | 48.92 | 3.724 | 387 |
| 10k, compact peak, width 256 | 53.72 | 180.43 | 3.61 | 52.42 | 3.862 | 269 |
| 10k, compact successor, width 256 | 49.67 | 184.16 | 4.22 | 50.13 | 3.799 | 369 |
| 10k, separately trained all-shared | 50.37 | 189.24 | 3.55 | 51.58 | 3.826 | 364 |

## Sampling and scoring

All arms use the same 64 Gaussian inputs of shape 1 × 128 × 30,522 and one-step argmax on CPU, with PyTorch BF16 block arithmetic. The batch size is one. The original FMLM-B-LM1B checkpoint has SHA-256 `574e5001d8ee6523b1b363cbd7055a3e3fe6d6f8dd7f796c4582548b9c728942`. Independent runs reproduce all 8,192 original IDs exactly.

The short-run attention-layout comparisons use the seed-61700, batch-one CPU fits. The independent-attention 96-step pair also has matched controls with a frozen private MLP at the successor or no private MLP. At 600 updates, both attention layouts have matched trainable-peak and frozen-peak models. Loading verifies the exact set of trainable tensors, the saved parameter counts and the original weights in each frozen private MLP. The eight-sequence prefix of the original seed-61453 evaluation reproduces each saved per-sequence KL and agreement value bitwise, including the post-training reset in the paired fits.

The 10,000-step models use the earlier seed-0 shared-attention fits. The peak and successor occupy block indices 6 and 7. At width 64, local validation on seed 61882 selected a pruned GELU private MLP. The width-256 pruned-GELU follow-up was motivated by the earlier width screen. The separately trained all-shared model has 54,365,498 parameters, either compact width-64 model has 54,464,634, and either width-256 model has 54,759,738. The full peak model has 59,087,930. The seed-61728 inputs are separate from local fitting, family selection and the earlier endpoint screen. Full-peak token replay passed on the first eight seed-61453 sequences. Each compact sampler reads the self-contained exported weights.

Text metrics use source-clean BERT decoding with source specials removed, then GPT2-large tokenization truncated to 128. The FP32 GPT2-large causal score sums next-token negative log-likelihood over valid unpadded targets, including a real first EOS and excluding subsequent targets. Distinct-1 is the within-sequence fraction of unique GPT2 token IDs. Repeat-2 is the fraction of within-sequence bigrams occurring beyond their first instance. Unigram entropy is within-sequence empirical entropy in natural-log units. These three statistics are averaged across sequences and use the same GPT2 tokenization up to the first EOS. Corpus-level type counts and entropy are also recorded. Paired intervals use 3,000 bootstrap resamples of whole sequence pairs with seed 20261117, conditional on the trained weights. GPT2-large snapshot `32b71b12589c2f8d625668d2335a01cac3249519` and BERT uncased snapshot `86b5e0934494bd15c9632b12f734a8a67f723594` were loaded offline.

The sampler, scorer and paired analysis are in `depth_as_time/sample_commitment_policy.py`. The `*_sample.json` files identify exports by SHA-256. The adjacent token NPZs contain sequence-aligned IDs. Each `*_quality.json` includes per-sequence negative log-likelihood, target counts, repeated bigrams, distinct unigrams and unigram entropy. The combined `summary.json` contains the named matched comparisons and their intervals.

The independent 12-block width-allocation comparison for both LM1B and full-length OWT is documented in [WIDTH_ALLOCATION.md](WIDTH_ALLOCATION.md).
