# How much private MLP does the commitment slot need?

On LM1B, increasing the private GELU from 64 to 256 units reversed which slot scored higher. The commitment-selected slot 6 scored -3.55 points relative to its successor at width 64 and +2.56 at width 256 against the 128-query solver. The full private peak scored 42.30% agreement and its 256-unit substitute scored 38.23%. The locally selected pruned GELU width-64 map gained 5.94 points over its input-independent calibration mean.

On OWT, increasing the private GELU from 64 to 256 units preserved the ordering of the two slots. The commitment-selected slot 4 scored -7.47 points relative to its successor at width 64 and -6.77 at width 256 against the 128-query solver. The full private peak scored 36.52% agreement and its 256-unit substitute scored 25.33%. The locally selected affine width-64 map gained 3.47 points over its input-independent calibration mean.

Each slot has its own seed-0 shared-attention scaffold, trained for 10,000 updates before compression. The width comparisons at a slot use the identical scaffold and calibration inputs. The discovery prefix suggested an LM1B width crossover. The table reports the disjoint solver confirmation suffix and a further independent native-only noise sample. Every difference is in percentage points with a paired whole-sequence 95% interval. Slot numbers are zero-indexed.

| Dataset, reference | Peak minus successor at width 64 | Peak minus successor at width 256 | Difference of differences | Peak minus block 0 at width 256 |
|---|---:|---:|---:|---:|
| LM1B, 128-query solver (n=64) | -3.55 [-4.20, -2.92] | +2.56 [+1.84, +3.30] | +6.12 [+5.25, +6.99] | +0.92 [+0.33, +1.49] |
| LM1B, native FMLM (n=64) | -6.02 [-6.84, -5.20] | +4.79 [+3.92, +5.68] | +10.80 [+9.75, +11.87] | +1.88 [+1.14, +2.64] |
| LM1B, fresh native FMLM (n=32) | -5.30 [-6.45, -4.15] | +5.54 [+4.35, +6.79] | +10.84 [+9.23, +12.50] | +2.20 [+1.10, +3.44] |
| OWT, 128-query solver (n=36) | -7.47 [-7.85, -7.06] | -6.77 [-7.18, -6.35] | +0.69 [+0.42, +0.95] | -6.93 [-7.36, -6.50] |
| OWT, native FMLM (n=36) | -11.61 [-12.03, -11.20] | -10.61 [-10.96, -10.27] | +1.00 [+0.69, +1.32] | -9.08 [-9.65, -8.54] |
| OWT, fresh native FMLM (n=12) | -12.30 [-13.29, -11.34] | -11.23 [-12.08, -10.33] | +1.07 [+0.51, +1.64] | -10.47 [-11.71, -9.19] |

### Absolute solver and native fidelity on confirmation inputs

Each cell gives native FMLM / original 128-query FLM agreement in percent. The two original references agree with one another on 50.35% of LM1B and 43.44% of OWT suffix tokens. Each full or re-tied comparison uses the corresponding separately trained 10k scaffold. The stored full private MLP has 4,722,432 parameters. The affine, shared-plus-affine-residual and pruned GELU modules have exactly 99,136 stored parameters at width 64 or 394,240 at width 256, including both biases. The shared MLP remains in every exported model, and is used at the private site too in the residual arm.

| Dataset | Private slot | Re-tied | Full private | Pruned GELU 64 | Pruned GELU 256 |
|---|---:|---:|---:|---:|---:|
| LM1B | 6 | 7.39 / 6.16 | 60.82 / 42.30 | 40.86 / 31.16 | 54.49 / 38.23 |
| LM1B | 7 | 23.45 / 19.14 | 52.64 / 37.62 | 46.88 / 34.72 | 49.71 / 35.67 |
| LM1B | 0 | 1.27 / 1.10 | 52.73 / 37.37 | 49.51 / 36.27 | 52.61 / 37.32 |
| OWT | 4 | 0.72 / 0.60 | 58.13 / 36.52 | 35.57 / 23.56 | 38.71 / 25.33 |
| OWT | 5 | 30.11 / 21.08 | 52.07 / 33.86 | 47.18 / 31.03 | 49.32 / 32.10 |
| OWT | 0 | 3.25 / 2.66 | 53.08 / 33.91 | 42.80 / 30.63 | 47.79 / 32.26 |

### Fraction of the full private advantage restored at the peak

The restoration fraction divides the compact-minus-retied gain by the full-minus-retied gain on the same sequences. The final two columns show the remaining absolute gap to the full private scaffold. Conditional fractions can be large even with sizeable absolute fidelity losses.

| Dataset | Family | Native restoration | Solver restoration | Native difference from full (pp) | Solver difference from full (pp) |
|---|---|---:|---:|---:|---:|
| LM1B | pruned_gelu_64 | 62.6% | 69.2% | -19.96 [-20.96, -18.99] | -11.13 [-12.05, -10.24] |
| LM1B | pruned_gelu_256 | 88.2% | 88.8% | -6.32 [-7.28, -5.40] | -4.06 [-4.83, -3.32] |
| OWT | affine_64 | 66.5% | 69.4% | -19.25 [-19.87, -18.62] | -10.98 [-11.55, -10.40] |
| OWT | pruned_gelu_256 | 66.2% | 68.9% | -19.42 [-20.03, -18.81] | -11.18 [-11.76, -10.58] |

### Does a constant private update suffice?

The fixed rank-64 deployment family was selected by local squared error before endpoint evaluation. The input-independent control emits the calibration mean private output at every position. It adds 768 values beyond the re-tied scaffold. The final columns compare the chosen 64-unit map against that constant on the independent solver suffix.

| Dataset / slot | Chosen width-64 family | Constant native / solver (%) | Width64 native / solver (%) | Width64 minus constant, native (pp) | Width64 minus constant, solver (pp) |
|---|---|---:|---:|---:|---:|
| LM1B / 6 | pruned_gelu_64 | 31.13 / 25.22 | 40.86 / 31.16 | +9.73 [+8.78, +10.72] | +5.94 [+5.20, +6.70] |
| LM1B / 7 | pruned_gelu_64 | 43.63 / 32.90 | 46.88 / 34.72 | +3.25 [+2.67, +3.81] | +1.82 [+1.29, +2.33] |
| OWT / 4 | affine_64 | 32.25 / 22.07 | 38.88 / 25.54 | +6.62 [+6.26, +7.00] | +3.47 [+3.16, +3.77] |
| OWT / 5 | affine_64 | 45.41 / 30.30 | 48.41 / 31.53 | +3.00 [+2.73, +3.27] | +1.23 [+1.05, +1.42] |

On the screening prefix, adding the calibrated mean residual to the existing shared MLP also costs 768 parameters. Each entry gives native / solver agreement in percent.

| Dataset / slot | Constant alone | Shared MLP plus mean residual |
|---|---:|---:|
| LM1B / 6 | 30.08 / 23.73 | 7.62 / 5.69 |
| LM1B / 7 | 44.04 / 33.25 | 37.72 / 28.78 |
| OWT / 4 | 31.38 / 20.69 | 1.56 / 1.23 |
| OWT / 5 | 45.03 / 28.79 | 38.22 / 24.71 |

### Local family screen

All variants were fitted on the same 8,192 native-length activation positions per dataset, using real Gaussian generator inputs to the trained models and a forward hook on the private MLP. A separate 2,048 positions per corpus selected the peak width-64 family. The table shows all arms on the initial endpoint prefix (32 LM1B, 12 OWT); each cell gives native / solver agreement (%). Only the locally chosen family and the separately specified pruned-GELU width comparison have solver-suffix confirmation. A pruned-GELU width-256 value for slot 0 appears in the held-out table above.

| Dataset / slot | Affine64 | Shared + residual64 | GELU64 | Affine256 | Shared + residual256 | GELU256 |
|---|---:|---:|---:|---:|---:|---:|
| LM1B / 6 | 41.80 / 31.93 | 29.69 / 24.07 | 40.14 / 30.10 | 43.58 / 32.74 | 30.71 / 24.71 | 54.79 / 37.21 |
| LM1B / 7 | 47.85 / 34.55 | 44.41 / 32.76 | 47.00 / 34.67 | 48.68 / 34.64 | 45.80 / 33.33 | 49.54 / 35.62 |
| LM1B / 0 | 48.02 / 34.77 | 4.37 / 3.59 | 48.93 / 35.03 | — | — | — |
| OWT / 4 | 38.34 / 23.93 | 14.32 / 10.44 | 34.99 / 22.03 | 40.45 / 24.98 | 19.38 / 13.77 | 38.06 / 23.51 |
| OWT / 5 | 48.27 / 29.79 | 45.41 / 28.44 | 47.22 / 29.35 | 49.45 / 30.58 | 46.83 / 29.46 | 48.86 / 29.92 |
| OWT / 0 | 44.78 / 29.96 | 5.18 / 3.53 | 42.77 / 29.20 | — | — | — |

Width counts the retained hidden units. For the direct affine model it also bounds the rank of the fitted linear component. The affine model fits a centered, input-covariance-whitened reduced-rank ridge regression to the private pre-gate output. The residual version fits the private-minus-shared output at the same input. The pruned GELU retains incoming weights and biases of private channels ranked by their observed squared activation times squared outgoing weight norm, then refits the outgoing weights with centered ridge. The chosen rank-64 models leave 23.8% (LM1B) and 62.7% (OWT) of private output energy as squared error on local validation; relative to re-tying the same errors are 5.0% and 0.87%. The re-tied reference substitutes the local scaffold’s trained shared bank after training. A separately optimized all-shared model can score substantially higher. Family selection targeted local output MSE and can disagree with endpoint fidelity rankings, as the LM1B screening prefix shows. The slot also retains its original gate and skip path even when the local output is constant.

### Standalone exports

Each safetensors file contains all unique learned and frozen weights, 32 rotary buffer scalars, and an embedded DIT configuration. The loader constructs the folded 12-block architecture directly and installs the single trained shared MLP plus the compact site module. No original model, optimizer or historical checkpoint is loaded by the deployment path. These are FP32 stored weights with the project’s CPU BF16 native inference path. Each exported model reproduced an archived sample with alternative weight loaders disabled. A separate seed-61915 check ran the released DIT forward method for the LM1B peak256 and OWT peak64 exports and reproduced all 128 and 1,024 sampler tokens respectively. The table reports actual parameter and file counts.

| Dataset | Family | Whole-model parameters | Peak file and actual size | Matched successor |
|---|---|---:|---|---|
| LM1B | pruned_gelu_64 | 54,464,634 | [Peak](LM1B/compact64.safetensors), 217,870,000 bytes | [Successor](LM1B/compact64_successor.safetensors) |
| LM1B | pruned_gelu_256 | 54,759,738 | [Peak](LM1B/compact256_pruned_gelu.safetensors), 219,050,424 bytes | [Successor](LM1B/compact256_pruned_gelu_successor.safetensors) |
| OWT | affine_64 | 84,798,866 | [Peak](OWT/compact64.safetensors), 339,207,056 bytes | [Successor](OWT/compact64_successor.safetensors) |
| OWT | pruned_gelu_256 | 85,093,970 | [Peak](OWT/compact256_pruned_gelu.safetensors), 340,387,480 bytes | [Successor](OWT/compact256_pruned_gelu_successor.safetensors) |

Relative to the trained full-private architecture (59,087,930 LM1B or 89,422,162 OWT parameters), width 64 removes 4,623,296 parameters and width 256 removes 4,328,192. These correspond to 7.82% / 7.33% whole-model savings on LM1B and 5.17% / 4.84% on OWT. The shared MLP, lexical embeddings and output projection are included in those denominators.

From the repository root, the sample command accepts a single exported file and writes one-step token IDs. It needs the CPU Torch environment, safetensors and the repository model code. Each numerical worker used two pinned CPU cores. The OWT width and constant controls ran concurrently on separate pairs.

```bash
OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 OPENBLAS_NUM_THREADS=1 python -m depth_as_time.compact_commitment_mlp sample \
  depth_as_time/results/commitment_policy/compact_mlp/LM1B/compact256_pruned_gelu.safetensors \
  --seed 61885 --n 1 --out /tmp/compact_lm1b_tokens.npz
```

The original FMLM and FLM128 endpoints in the solver archives share initial noise (seed 61453). Every scored native original and primary full/re-tied model check matched its existing token archive. The width test used the untouched solver suffix for the 256 comparison and seed 61885 for an independent native-only replication. Two finite checkpoints and sequence-conditional intervals limit generalization. Local shrinking changes a previously trained scaffold; the comparisons do not identify the best architecture after full retraining, measure real-text likelihood, or establish a latency advantage.

[Released DIT forward check](../public_forward.json) · [Initial protocol](PROTOCOL.md) · [Width follow-up protocol](WIDTH_PROTOCOL.md) · [Constant control protocol](CONSTANT_PROTOCOL.md) · [Artifact and fidelity audit](audit.json) · [LM1B guarded load checks](LM1B/deployment_check.json) · [OWT guarded load checks](OWT/deployment_check.json) · [LM1B width statistics](LM1B/width_results.json) · [OWT width statistics](OWT/width_results.json) · [LM1B complete family statistics](LM1B/results.json) · [OWT complete family statistics](OWT/results.json)
