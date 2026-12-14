# Frozen MLP sharing and local recalibration

Both checkpoints have twelve native attention layers and twelve MLPs. We keep all twelve depth steps and every attention and AdaLN slot. A shared MLP includes its own norm2. Evaluation compares one-step token distributions under identical native-length Gaussian noise, using the repository's PyTorch attention path on CPU with BF16 autocast. Agreement counts all positions. KL is teacher-to-compressed in natural units.

## Independent confirmation

On the frozen eight-MLP banks, one scalar gain and one scalar bias for each of four replaced slots improved native one-step token agreement on both checkpoints. The final test loaded the previously fitted tensors before generating fresh noise (seed 727041803). Every LM1B sequence has 128 positions and every OWT sequence has 1,024.

| Dataset | Sequences | Raw agreement / KL | Scalar agreement / KL | Diagonal agreement / KL | Scalar minus raw agreement, 95% paired interval |
|---|---:|---:|---:|---:|---:|
| LM1B | 64 | 17.63% / 6.734 | 53.15% / 1.964 | 68.48% / 0.993 | +35.52 pp [32.97, 37.99] |
| OWT | 16 | 66.27% / 1.607 | 73.80% / 0.724 | 16.70% / 7.387 | +7.54 pp [6.92, 8.22] |

Channel-specific coefficients added 15.33 pp [13.37, 17.32] over the scalar fit on LM1B, and lost 57.10 pp [56.21, 57.99] on OWT. The scalar fits can strongly attenuate, amplify or reverse the incoming donor output. For example, LM1B used gains 0.026, 0.022, 5.389 and 2.893 at the four replaced slots; OWT used 0.060, −1.210, −0.141 and −0.079 in increasing slot order.

![Scalar and channelwise correction on fresh sequences](confirmation.png)

[Paired LM1B measurements](confirm_lm1b.json) · [Paired OWT measurements](confirm_owt.json)

## Selecting a single donor

For a given recipient, let `q` be the ratio of donor to native mean per-token block-update norm and `c` their mean tokenwise cosine, measured on identical native-prefix inputs. Rank candidate donors by `(q – 1)² + 2q(1 – c)`, averaged over calibration sequences. This approximates relative squared update error with separately averaged norms and angles. It uses local activations without continuing a perturbed network or scoring its endpoint.

On 88 archived nonidentity pairs, this rule selected the held-out lowest-KL donor in 4/5 LM1B recipients and all 3 OWT recipients. Calibration and evaluation used separate sequence halves (8+8 LM1B, 4+4 OWT).

| Donor rule | LM1B held-out KL | OWT held-out KL |
|---|---:|---:|
| All donors equally weighted | 4.001 | 7.521 |
| Nearest depth, averaged ties | 2.223 | 6.804 |
| Smallest parameter distance | 5.136 | 4.659 |
| MLP output MSE on isotropic synthetic inputs | 3.492 | 3.825 |
| Update norm error only | 1.443 | 3.001 |
| Relative update error proxy | 1.443 | 2.993 |
| Empirical best held-out donor | 1.373 | 2.993 |

Norm error alone captures much of the ranking signal. In separate regressions fitted on the calibration-half KL, adding the local proxy to recipient indicators and depth distance reduced held-out-donor log(1+KL) RMSE from 0.482 to 0.373 on LM1B and 0.522 to 0.285 on OWT. Each fold holds one donor ID out at every recipient. Under all three-donor candidate pools, the local proxy picked the best 83.0% and 76.8% of the time. Depth distance reached 65.2% and 37.3%. Overlapping donor pools serve as a sensitivity check.

Three adjacent substitutions show why individual damage rankings cannot predict the joint effect. Removing the transition and its two neighbors from the available bank, the local assignment gave KL 7.54 on LM1B and 6.56 on OWT. Nearest retained donors with lower/upper tie policies gave 6.59/5.57 and 24.05/12.03, respectively. One fixed random assignment gave 6.21 and 8.50. These pilot comparisons use 8 LM1B and 4 OWT fresh sequences.

## Selecting an eight-MLP bank

Evaluate the local proxy on the complete 12×12 grid, using 64 positions from each of 8 LM1B or 4 OWT calibration sequences (seed 917440). Exact native local replay had zero relative error for both checkpoints. For each bank size, enumerate all subsets and minimize the sum of each recipient's smallest available score. A retained slot always uses itself.

| Dataset | K | Retained slots | Local assignment agreement / KL | Nearest donor in same bank | Equally spaced bank, nearest assignment |
|---|---:|---|---:|---:|---:|
| LM1B | 4 | 2, 6, 9, 11 | 9.28% / 7.027 | 7.32% / 5.477 | 0.49% / 17.319 |
| LM1B | 8 | 2, 3, 6, 7, 8, 9, 10, 11 | 19.63% / 6.037 | 4.39% / 5.262 | 14.79% / 7.820 |
| OWT | 4 | 0, 1, 4, 11 | 9.79% / 5.869 | 5.88% / 5.728 | 1.98% / 9.187 |
| OWT | 8 | 0, 1, 2, 3, 4, 6, 9, 11 | 65.65% / 1.687 | 61.01% / 2.292 | 3.76% / 6.804 |

The probe retained the known transition in all four banks without an explicit transition constraint. These first end-to-end tests used seed 15568493 (16 LM1B and 4 OWT sequences). The LM1B KL and agreement rankings disagree within the same bank.

## Fitting a correction on local outputs

After inspecting the joint results, we tested local output recalibration as an exploratory repair. Freeze the assignments. Let x be the substituted donor MLP's output and y the native MLP's output on the same native post-attention input; include the recipient's AdaLN input shift and scale, and apply the correction before its output gate. Estimate moments using 128 evenly spaced positions in each of 8 LM1B or 4 OWT separate calibration sequences (seed 219694). All fits use fixed teacher-prefix activations without endpoint targets or SGD.

The scalar model fits y ≈ ax + b by pooling all examples and channels per replaced slot. Write λ = 0.001 times the mean within-channel donor variance; then a = (Cov(x,y)+λ)/(Var(x)+λ), b = E[y] − aE[x]. The diagonal model fits one pair per channel with the same λ and slope prior of one. Additional controls include the native per-channel mean alone, native-minus-donor mean shift, and a scalar slope with a separate intercept for each channel. The four replaced slots require eight parameters for scalar correction and 6,144 for diagonal correction.

The first repair test (seed 536871; 16 LM1B, 4 OWT) found diagonal repair increased K8 LM1B agreement from 16.11% to 68.36% and decreased K8 OWT agreement from 65.80% to 17.04%. At K4 the corresponding changes were 8.84%→27.73% and 9.18%→1.27%.

A second held-out split (seed 923471; 24 LM1B, 6 OWT) compared five control conditions.

| K8 correction | LM1B agreement / KL | OWT agreement / KL |
|---|---:|---:|
| Raw shared MLP | 14.75% / 7.030 | 65.63% / 1.620 |
| Native per-channel mean, independent of input | 5.11% / 8.618 | 14.71% / 4.247 |
| One scalar gain and bias per substituted slot | 53.81% / 1.956 | 73.08% / 0.757 |
| Scalar gain plus channel-specific biases | 62.08% / 1.477 | 0.23% / 11.534 |
| Channel-specific gains and biases | 69.37% / 0.978 | 17.40% / 7.211 |

For scalar-with-channel-intercepts the slope uses channel-centered statistics, as required by the least-squares fit with channel-specific intercepts. These conditions do not identify which individual covariate or layer causes the reversal. The checkpoints differ in many ways, including their selected donor maps. Token agreement and endpoint KL measure fidelity to the frozen checkpoint. Timing comparisons are outside this experiment.

![Factorized local calibration controls](affine_controls.png)

The tables use independently generated full-length noise. Each line in the figure is one complete paired sequence. All intervals in the JSON reports resample sequences and condition on the selected bank, fitted corrections and checkpoint.


## Source-clean generation check on LM1B

We decoded the first 32 paired confirmation sequences with BERT special tokens removed, retokenized with GPT2-large, applied the repository’s strict first-EOS/padding mask and scored the full wrapped chunks up to length 128. The regenerated per-sequence native agreements exactly matched the confirmation run.

| Model | GPT2-large GenPPL | Repeated bigrams |
|---|---:|---:|
| Uncompressed teacher | 201.07 | 1.86% |
| Raw eight-MLP model | 229.23 | 14.63% |
| Eight scalar correction parameters | 184.95 | 5.44% |
| Channelwise correction | 258.93 | 1.85% |

The scalar model reduced GenPPL relative to raw sharing, with a paired ratio of 0.807 [0.691, 0.946]. Mean repeated-bigram fraction fell 9.18 pp [6.18, 12.37]. The channelwise model reached teacher-like repetition while its GenPPL ratio relative to raw was 1.130 [0.970, 1.326]. These small-sample external scores provide a separate view of generated text; human ratings, broader distributional quality and OWT text scoring remain unmeasured. [Full quality measurements](quality_lm1b.json)

## Serialized models

Each file includes every inference tensor, model config, donor assignments and any correction coefficients. Each uses FP32 serialized weights, shared norm2 and MLP modules, and fixed block AdaLN vectors at (0,1). The reference file uses the same fixed-conditioning format and twelve unique MLPs. We measured physical file sizes and required exact log probabilities on a fresh full-length, batch-one CPU input for both native-to-folded and compressed-to-loaded checks. Kernel behavior at other batch shapes or on GPU remains unverified.

| Dataset / correction | Folded teacher parameters | Compressed parameters | Folded teacher bytes | Compressed bytes | Byte reduction |
|---|---:|---:|---:|---:|---:|
| LM1B / scalar | 132,264,506 | 113,371,714 | 529,075,208 | 453,502,752 | 14.28% |
| LM1B / diagonal | 132,264,506 | 113,377,850 | 529,075,208 | 453,527,360 | 14.28% |
| OWT / scalar | 162,598,738 | 143,705,946 | 650,412,264 | 574,839,808 | 11.62% |

[LM1B scalar model](folded_k8_scalar_lm1b.safetensors) · [LM1B scalar size and reload checks](folded_k8_scalar_lm1b.json) · [LM1B diagonal model](folded_k8_lm1b.safetensors) · [LM1B size, SHA-256 and reload checks](folded_k8_lm1b.json) · [OWT model](folded_k8_scalar_owt.safetensors) · [OWT size, SHA-256 and reload checks](folded_k8_scalar_owt.json)

The source package includes a standalone model loader, raw per-sequence measurements, calibration tensors and CPU reproduction command. The eight-MLP scalar models still execute twelve MLP calls. One-step endpoint fidelity, model storage and sampler runtime are distinct observables.

From the repository root, reproduce the analyses and exports into a new Scratch directory:

```bash
bash depth_as_time/results/compression_push/compat/reproduce.sh /ddn/scratch/nyu/awg4562/flm/depth_as_time/results/compression_push/compat_reproduction
```

For direct inference from the LM1B export in the validated CPU Torch environment:

```python
import sys
import torch
sys.path.insert(0, "depth_as_time")
from export_mlp_codebook_cpu import read_bank
from eval_joint_mlp_donors_cpu import probabilities

model = read_bank("depth_as_time/results/compression_push/compat/folded_k8_lm1b.safetensors")
noise = torch.randn(1, 128, 30522)
with torch.inference_mode():
    logprobs = probabilities(model, noise)
```
