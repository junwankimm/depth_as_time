# Calibrating the four-bit grouping axis on native activations

Each of the 12 native MLPs uses either row grouping or column grouping for both matrices. Four independent native sequences (seed 60409) determine the layout per MLP by squared error in the gated MLP output. The held-out teacher-log-probability comparison uses seed 60408. All remaining matrices retain their default four-bit grouping. Each matrix retains the same four-bit-code and FP16-scale counts under either orientation.

## LM1B

Column grouping was selected for blocks 0, 1, 2, 3, 4, 5, 6, 7. The reloaded artifact uses 70,816,416 bytes, including 448 additional header bytes.

| Layout | Original agreement | Original KL | Calibrated minus layout, agreement pp [95% CI] | Calibrated minus layout, KL [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| default | 54.12% | 2.9524 | +17.68 [+16.10, +19.25] | -1.8936 [-2.0430, -1.7458] |
| peak | 71.55% | 1.0942 | +0.24 [-0.70, +1.16] | -0.0353 [-0.0736, +0.0032] |
| others | 54.44% | 2.8502 | +17.35 [+15.67, +18.98] | -1.7913 [-1.9308, -1.6554] |
| all | 71.58% | 1.0801 | +0.21 [-0.46, +0.88] | -0.0213 [-0.0361, -0.0064] |
| Calibrated | 71.79% | 1.0588 | — | — |

At native block 6, the following gated output errors use the same native inputs as calibration. The up-only diagnostic quantizes the first matrix and feeds its GELU activations into the original down projection. The down-only diagnostic feeds native GELU activations into the quantized down projection.

| Grouping | Up-only gated MSE | Down-only gated MSE | Both gated MSE |
| --- | ---: | ---: | ---: |
| row | 408.72 | 388.64 | 831.36 |
| column | 178.61 | 22.19 | 203.04 |

[Complete local errors, weight statistics and held-out sequences](LM1B/axis_local.json) · [Paired contrasts and numerical checks](LM1B/axis_local_comparisons.json) · [Complete Q4 export](LM1B/local_axis.safetensors)

## OWT

Column grouping was selected for blocks 0, 1, 2, 3, 5. The reloaded artifact uses 86,999,784 bytes, including 296 additional header bytes.

| Layout | Original agreement | Original KL | Calibrated minus layout, agreement pp [95% CI] | Calibrated minus layout, KL [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| default | 64.66% | 1.1774 | +7.91 [+7.40, +8.37] | -0.5154 [-0.5621, -0.4704] |
| peak | 64.60% | 1.1940 | +7.98 [+7.43, +8.58] | -0.5319 [-0.5710, -0.4920] |
| others | 73.01% | 0.6176 | -0.44 [-0.74, -0.12] | +0.0444 [+0.0386, +0.0497] |
| all | 72.79% | 0.6408 | -0.21 [-0.95, +0.55] | +0.0213 [+0.0054, +0.0367] |
| Calibrated | 72.57% | 0.6621 | — | — |

At native block 4, the following gated output errors use the same native inputs as calibration. The up-only diagnostic quantizes the first matrix and feeds its GELU activations into the original down projection. The down-only diagnostic feeds native GELU activations into the quantized down projection.

| Grouping | Up-only gated MSE | Down-only gated MSE | Both gated MSE |
| --- | ---: | ---: | ---: |
| row | 148.14 | 157.06 | 308.79 |
| column | 490.04 | 46.71 | 538.87 |

[Complete local errors, weight statistics and held-out sequences](OWT/axis_local.json) · [Paired contrasts and numerical checks](OWT/axis_local_comparisons.json) · [Complete Q4 export](OWT/local_axis.safetensors)

The 95% intervals use 5,000 paired resamples of held-out sequences and condition on the fitted checkpoint and the four calibration inputs. The two datasets use 48 sequences of length 128 and 12 of length 1,024 respectively. Both baseline agreements and KL values were reproduced exactly on the first holdout input. The evaluator checked every exported tensor against its independently constructed layout. Use the repository's two-thread CPU evaluator to reproduce both datasets.

```bash
python -m depth_as_time.calibrate_quantization_axis evaluate
python -m depth_as_time.calibrate_quantization_axis compare
```

## Independent OWT generation confirmation

The locked layout agreed with the original teacher on 71.77% of tokens across 24 additional sequences of length 1,024 (12 per seed, 60401 and 60402), compared with 63.68% for default Q4. The paired difference was +8.09 pp [+7.57, +8.62].

Source-clean strict GPT2-large GenPPL was 195.06, and the repeated-bigram fraction was 11.655%. The source tokenizer was GPT2, with a scoring limit of 1,024 and batch size 1. The table compares archived scores from the same 24 inputs. Intervals resample whole sequences within each seed.

| Reference | Reference GenPPL | Calibrated / reference GenPPL [95% CI] | Repeated-bigram difference, pp [95% CI] |
| --- | ---: | ---: | ---: |
| uniform | 259.26 | 0.7524 [0.7255, 0.7799] | +1.688 [+1.335, +2.057] |
| transition | 250.83 | 0.7777 [0.7553, 0.7994] | +1.502 [+1.143, +1.859] |
| neighbor | 260.46 | 0.7489 [0.7239, 0.7743] | +1.926 [+1.534, +2.318] |
| teacher | 165.71 | 1.1771 [1.1312, 1.2259] | -0.288 [-0.649, +0.053] |

[Candidate token IDs](OWT/local_axis_confirm_tokens.npz) · [Agreement by seed](OWT/local_axis_confirmation.json) · [Scorer outputs](OWT/local_axis_quality.json) · [Paired quality contrasts](OWT/local_axis_quality_comparisons.json)
