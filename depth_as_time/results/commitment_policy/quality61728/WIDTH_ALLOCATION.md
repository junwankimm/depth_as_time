# Generation quality of the 12-block width allocation

OWT gives the clearest text effect. Allocating the additional width to its commitment peak improved native agreement by 3.83 percentage points over its equal-size successor, reduced repeat-2 by 3.42 points, and increased within-sequence distinct-1 by 2.31 points. Raising PPL from 104.84 to 119.35 accompanied this reduction in repetition. The two models produced nearly the same number of corpus types (1,115 and 1,117). Against uniform, the peak reduced repeat-2 by 3.54 points and increased distinct-1 by 2.53 points. Original OWT remained more diverse on these measures.

On LM1B the peak improved native agreement by 1.10 points over its equal-size successor. The paired intervals for PPL ratio, repeat-2, distinct-1 and entropy all included their null values. Against the narrower uniform model, the peak increased within-sequence distinct-1 by 0.95 points and entropy by 0.021 nats, with 3.7% higher PPL. The fidelity improvement over the equal-size neighbor transferred to both datasets. A measurable within-sequence diversity advantage over that neighbor appeared on OWT in this evaluation.

| Dataset | Model | Native IDs (%) | Strict PPL | Repeat-2 (%) | Distinct-1 (%) | Entropy (nats) | Corpus types |
|---|---|---:|---:|---:|---:|---:|---:|
| LM1B | native | 100.00 | 211.28 | 2.03 | 67.91 | 4.217 | 1192 |
| LM1B | peak | 61.38 | 165.83 | 3.87 | 57.46 | 3.983 | 757 |
| LM1B | successor | 60.28 | 162.59 | 3.81 | 57.18 | 3.978 | 756 |
| LM1B | uniform | 59.55 | 159.89 | 3.98 | 56.51 | 3.962 | 731 |
| OWT | native | 100.00 | 166.20 | 11.89 | 40.71 | 5.201 | 2018 |
| OWT | peak | 51.04 | 119.35 | 23.13 | 26.58 | 4.661 | 1115 |
| OWT | successor | 47.21 | 104.84 | 26.55 | 24.27 | 4.538 | 1117 |
| OWT | uniform | 47.10 | 107.46 | 26.67 | 24.05 | 4.531 | 1099 |

The next table gives point estimates and paired 95% intervals. PPL is a peak-to-comparator ratio. Other columns show peak minus comparator.

| Dataset | Peak minus comparator | Native IDs (pp) | PPL ratio | Repeat-2 (pp) | Distinct-1 (pp) | Entropy (nats) |
|---|---|---:|---:|---:|---:|---:|
| LM1B | successor | 1.10 [0.61, 1.57] | 1.020 [0.986, 1.054] | 0.06 [-0.21, 0.33] | 0.29 [-0.28, 0.85] | 0.006 [-0.007, 0.018] |
| LM1B | uniform | 1.83 [1.37, 2.28] | 1.037 [1.003, 1.073] | -0.11 [-0.38, 0.16] | 0.95 [0.34, 1.53] | 0.021 [0.007, 0.035] |
| OWT | successor | 3.83 [3.50, 4.16] | 1.138 [1.106, 1.175] | -3.42 [-3.99, -2.80] | 2.31 [1.81, 2.79] | 0.122 [0.105, 0.139] |
| OWT | uniform | 3.94 [3.63, 4.24] | 1.111 [1.071, 1.154] | -3.54 [-4.23, -2.85] | 2.53 [2.03, 3.00] | 0.129 [0.112, 0.147] |

## Sampling and scoring

The uniform models use 512 hidden GELU channels in each of the 12 MLPs. Two equal-size alternatives widen one MLP to 768 channels, at either the commitment peak or its successor. This adds 393,472 parameters over uniform. The comparison uses block 6 versus 7 for LM1B and 4 versus 5 for OWT (zero-based). Channel fitting used distinct noise on seed 60301. Generation quality was measured on paired one-step outputs for fresh seed 61728. The LM1B sample contains 64 sequences of length 128. The OWT sample contains 16 full sequences of length 1,024.

The source archives are `../width_sweep/LM1B_quality_tokens.npz` and `../width_sweep/OWT_quality_tokens.npz`, generated with `python -m depth_as_time.commitment_width_sweep DATASET --draw-quality`. The scorer uses the original BERT tokenizer for LM1B and GPT2 tokenizer for OWT, removing source specials from complete chunks before retokenization by GPT2-large. It scores each dataset at its own source length. PPL pools valid next-token losses. Repeat-2, distinct-1 and unigram entropy average within-sequence statistics in GPT2 token space. Corpus types count distinct GPT2 tokens across the whole fixed sample. Intervals are nominal 95% paired percentile bootstraps over entire sequences, with 3,000 draws. They condition on fixed models and these metrics constitute a secondary analysis.

Individual score files and source token hashes accompany `width_LM1B_summary.json` and `width_OWT_summary.json`. Run `python -m depth_as_time.sample_commitment_policy width-quality LM1B` or `OWT` to reproduce the scoring and comparisons using the local model caches.
