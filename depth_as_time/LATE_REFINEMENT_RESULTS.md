# Improving one-step FMLM with its late refinement

The archived full-noise-to-text readout on LM1B has mean token entropy 0.36 nats after nine blocks and 1.34 at the endpoint. This identifies a place where most of the text has formed and the model still revises its predictions. The experiment keeps the released FMLM-B backbone frozen and tests whether strengthening this late update can improve the distribution of generated text. [Depthwise analysis](README.md#24-denoise-then-renoise-transfers-to-language-as-sharpen-then-blur-fig8-fig9)

For the primary intervention, decode each position with $\ell_{12}+0.20(\ell_{12}-\ell_9)$ on the 32 candidates with highest native final scores. Both readouts use the native head and the usual soft cap. The final argmax is the native baseline. The opposite direction uses −0.20. Controls apply the 11→12 update, apply the 6→9 update, or move the 9→12 adjustment between positions in the same sample by half the sequence length. They match the centered per-position RMS of the primary perturbation on those 32 candidates. All variants take one model pass of 12 blocks. The primary contrast uses a second application of the output head. [Implementation](late_refinement.py)

A separate intervention multiplies the output of the attention branch by 1.2 or 0.8 in the last three blocks, using only the final output head. The equal-gain control uses the preceding three blocks. A selective version uses gain 1.4 in the same last three blocks only for positions whose top token changes between depths eight and nine. Its control applies the same gain to the same number of positions with the smallest top-two margins at depth nine. Each variant can run in one pass. Suffix replay in the experiment shares the already-computed prefix between variants. [Implementation](late_refinement.py)

Generated texts use the same Gaussian inputs in each comparison. GPT-2 Large scores source-clean text truncated at the native sequence length. PPL ratios and mean bigram-repeat differences bootstrap whole sequences with paired noise. The real-text MMD uses 2,048 held-out LM1B chunks and a bandwidth set on earlier independent calibration outputs. Its jackknife holds that real set fixed. [Scorer and metrics](late_refinement_quality.py)

## One-pass readout on LM1B

| Method, n=192, seed 62300 | GPT-2 Large PPL ↓ | PPL ratio to native [paired 95% CI] | Real-text MMD² ↓ | Within-sequence repeated bigrams ↓ | Corpus distinct-2 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 204.76 | 1.000 | .07805 | 2.297% | .5707 |
| Amplify the 9→12 update | **185.98** | **.908 [.890, .927]** | **.05398** | 2.302% | .5995 |
| Reverse the 9→12 update | 248.90 | 1.216 [1.194, 1.237] | .09761 | 2.129% | .5726 |
| Amplify the 11→12 update | 194.74 | .951 [.933, .969] | .06138 | 2.293% | .5997 |
| Position-shuffled 9→12 update | 215.97 | 1.055 [1.034, 1.075] | .07477 | 2.193% | .5896 |

The 9→12 contrast changed 11.45% of the native tokens. It beat the norm-matched 11→12 contrast on PPL by 4.5% (paired ratio .955 [.942, .969]). The mean repeat-rate change from native was +0.005 pp [−0.088, +0.094]. The MMD² change was −.02407 with a paired, fixed-reference jackknife SE of .00198. The two metrics share GPT-2 Large as a feature or scoring model. [Pilot metrics and per-sequence losses](results/late_refinement/pilot_62300_quality_cpu.json)

Applying the similarly normalized 6→9 change moved 8.76% of tokens. On the same sequences, it raised BF16-scored GPT-2 Large PPL from 204.67 to 254.49 (paired ratio 1.243 [1.222, 1.265]) and real-text MMD² from .07809 to .09081. Both changes span three blocks. This comparison distinguishes the phase of the update from its span and per-position score scale. [Middle-update control](results/late_refinement/middle_62300_quality_bf16.json)

An independent scorer, Qwen3-0.6B, rated the same primary intervention at 198.71 PPL versus 219.74 for native, ratio .904 [.884, .926]. The independent scorer uses its own tokenizer, so its absolute values form a separate comparison. [Qwen3 re-scoring](results/late_refinement/pilot_62300_qwen_quality.json)

The fixed method replicated on 384 fresh inputs (seed 62301). GPT-2 Large PPL fell from 203.59 to 188.01, ratio .923 [.911, .936]. Real-text MMD² fell from .06850 to .04637 (change −.02214, fixed-reference SE .00149). Corpus distinct-2 rose from .4849 to .5170 and repeat-2 was 2.221% versus 2.179% (difference −0.043 pp [−0.114, +0.026]). The reverse contrast raised PPL to 250.30 and real-text MMD² to .09023. This comparison uses a BF16 GPT-2 scorer. [Fresh-seed metrics](results/late_refinement/fresh_62301_quality_bf16.json)

## Transfer to OpenWebText

The fixed +0.20 gain and depth-nine reference reduced OpenWebText GPT-2 Large PPL from 166.15 to 158.35 on 48 independent 1,024-token generations (seed 62302, paired ratio .953 [.941, .966]). Corpus distinct-2 rose from .5316 to .5625. Mean repeat-2 changed by −0.107 pp [−0.271, +0.057]. This transfer comparison uses the native generator and the prespecified 9→12 arm. [OpenWebText metrics](results/late_refinement/owt_62302_quality_bf16.json)

## Depth-nine early exit and inference cost

With the 192 LM1B inputs from seed 62300 and the same FP32 GPT-2 Large scorer, directly decoding after nine blocks gave PPL **493.62** versus **204.76** at depth twelve and **185.98** with the late contrast. The paired contrast-to-early-exit PPL ratio was .377 [.364, .390]. Real-text MMD² was .11724, .07805, and .05398, respectively. [Depth-nine LM1B metrics](results/late_refinement/depth9_62300_quality_cpu.json)

With the 48 OpenWebText inputs from seed 62302 and the same BF16 GPT-2 Large scorer, the nine-block PPL was **290.16** versus **166.15** at depth twelve and **158.35** with the late contrast. The paired contrast-to-early-exit PPL ratio was .546 [.534, .557]. [Depth-nine OpenWebText metrics](results/late_refinement/depth9_owt_62302_quality_bf16.json)

The late contrast retains the depth-nine state and uses the full vocabulary projection at depths nine and twelve. Native decoding uses the projection at depth twelve. The contrast also selects the top 32 final candidates and adjusts their scores. Counting the input projection, block projections, dense attention products and output projection gives an estimated matrix-multiply overhead of 17.5% for LM1B and 21.3% for OpenWebText. The additional output projection has $768\times30{,}522$ or $768\times50{,}258$ coefficients, respectively.

| Dataset | Native median ms | Depth-nine early exit median ms | Late contrast median ms | Contrast overhead |
| --- | ---: | ---: | ---: | ---: |
| LM1B, 128 tokens | 203.35 | 153.37 | 210.52 | +3.5% |
| OpenWebText, 1,024 tokens | 1,388.51 | 1,170.22 | 1,621.25 | +16.8% |

These are batch-one BF16 backbone timings on four pinned Neoverse-V2 CPU cores. Fifteen warmed rounds rotate execution order. The timer includes embedding, transformer blocks and token selection and starts after the Gaussian input is drawn. The timing path reproduced the first native and guided token sequences from both quality archives. [Timing code](benchmark_late_readout.py) · [CPU timing samples](results/late_refinement/cpu_batch1_pinned_latency.json)

## Guidance strength and B200 latency

We compared three fixed strengths on paired inputs with a BF16 FMLM backbone and the CUDA FP32 GPT-2 Large scorer. LM1B uses the same 384 noises from seed 62301. OpenWebText uses the same 48 noises from seed 62302. All strengths read the same depths and use the same candidate set at each position.

| Strength | LM1B PPL ↓ | LM1B real-text MMD² ↓ | LM1B distinct-2 ↑ | OpenWebText PPL ↓ | OpenWebText distinct-2 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 (native) | 204.85 | .06885 | .4851 | 166.21 | .5321 |
| 0.1 | 190.04 | .05690 | .4982 | **157.45** | .5447 |
| 0.2 | **187.09** | .04734 | .5157 | 157.95 | .5619 |
| 0.3 | 198.81 | **.04249** | **.5370** | 177.54 | **.5833** |

The PPL ratio of 0.1 to 0.2 is 1.016 [1.004, 1.027] on LM1B and .997 [.985, 1.008] on OpenWebText. The 0.3-to-0.2 PPL ratio is 1.063 [1.050, 1.075] on LM1B and 1.124 [1.108, 1.141] on OpenWebText. The intervals bootstrap paired sequences. At 0.3, 17.1% of LM1B and 20.1% of OpenWebText native tokens change. The increase in lexical diversity across strengths accompanies a PPL penalty at 0.3 relative to 0.2. [LM1B GPU quality](results/late_refinement/ablation_b200_241129/LM1B_quality.json) · [OpenWebText GPU quality](results/late_refinement/ablation_b200_241129/OWT_quality.json)

| Dataset | Batch | Native median ms | Late contrast median ms | Contrast overhead |
| --- | ---: | ---: | ---: | ---: |
| LM1B, 128 tokens | 1 | 10.74 | 11.37 | +5.9% |
| LM1B, 128 tokens | 8 | 10.34 | 11.19 | +8.3% |
| OpenWebText, 1,024 tokens | 1 | 11.89 | 13.18 | +10.9% |
| OpenWebText, 1,024 tokens | 8 | 16.16 | 25.01 | +54.8% |

The timings use one B200 GPU per worker and 80 interleaved measurements per condition following 20 warm-up calls per condition. Synchronized wall time includes the model forward and token selection and starts with Gaussian input already on the device. CUDA-event medians for OpenWebText batch 8 were 16.13 and 24.98 ms. The benchmark uses the existing full-vocabulary depth-nine projection. The job ran on one node with four independent workers, two latency workers and two quality workers. [LM1B batch-one timings](results/late_refinement/ablation_b200_241129/LM1B_batch1_latency.json) · [LM1B batch-eight timings](results/late_refinement/ablation_b200_241129/LM1B_batch8_latency.json) · [OpenWebText batch-one timings](results/late_refinement/ablation_b200_241129/OWT_batch1_latency.json) · [OpenWebText batch-eight timings](results/late_refinement/ablation_b200_241129/OWT_batch8_latency.json)

## Readout-scale controls on LM1B and OpenWebText

The full and short ($\tau=.1$) queries use the same noise. Center logits over vocabulary and match their $\ell_2$ norm to the final layer using either one positive factor per sequence or one per token. The short-query control also uses the full-query final norm as a common reference. The native and original +.2 token arrays exactly reproduce the overlapping B200 archive (256 LM1B and 48 OWT examples). Analysis and scoring use 256 LM1B and 128 OWT examples. [Implementation](probe_logit_scale.py)

| Dataset and logit scale | Full-query entropy minimum depth | Full-query entropy, depth 9 → 12 | Short-query clean-token NLL, late depth → 12 |
| --- | ---: | ---: | ---: |
| LM1B native | 9 | .366 → 1.357 | 1.053 → 1.868 |
| LM1B matched per sequence | 9 | .494 → 1.357 | 1.092 → 1.868 |
| LM1B matched per token | 9 | .520 → 1.357 | 1.099 → 1.868 |
| OWT native | 9 | .559 → 2.035 | 1.388 → 2.377 |
| OWT matched per sequence | 11 | 4.632 → 2.035 | 3.361 → 2.377 |
| OWT matched per token | 11 | 4.927 → 2.035 | 3.396 → 2.377 |

The short-query reference token is the same-input full-query final argmax. The fixed late depths are LM1B 11 and OWT 10, the native short-query NLL minima. The paired 95% intervals on the token-matched last-layer NLL change are +.760 to +.778 for LM1B and −1.037 to −1.003 for OWT. Using the full-query norm reference gives changes of +1.180 and −.783, respectively. OWT full-query entropy still increases from 1.666 at depth 11 to 2.035 at depth 12 after token-level matching. The historical layer-specific fitted readouts independently put the full-query entropy minima at depth 9 for LM1B and depth 5 for OWT, while retaining the respective large jumps in final-token agreement at depths 7 and 5. Upper-layer confidence and token agreement are different observables. [LM1B curve](results/late_refinement/logit_scale_b200_241327/LM1B/summary.json) · [OWT curve](results/late_refinement/logit_scale_b200_241327/OWT/summary.json) · [LM1B fitted readout](results/controls/summary.json) · [OWT fitted readout](results/owt/controls/summary.json)

For generation, keep the final scores and their candidate set fixed. Match the depth-nine anchor's centered norm to the final norm before subtracting it, and keep strength .2. The equal-budget variant also restores each token's original centered top-32 perturbation RMS. Both scorers favor the scale-matched contrast over native generation in both datasets.

| Contrast | LM1B GPT-2 Large | LM1B Qwen3 | OWT GPT-2 Large | OWT Qwen3 |
| --- | ---: | ---: | ---: | ---: |
| Native | 206.40 | 216.16 | 163.89 | 251.40 |
| Original 9→12 contrast | 186.69 | 197.03 | 156.69 | 246.84 |
| Match anchor norm per sequence | 186.41 | 196.85 | 156.28 | 242.60 |
| Match anchor norm per token | 186.41 | 196.75 | 156.33 | 243.76 |
| Match anchor norm per token and update budget | 186.35 | 196.51 | 155.03 | 243.60 |

The equal-budget LM1B and OWT GPT-2 Large PPL ratios to native are .903 [.888, .918] and .946 [.939, .954]. Qwen3 gives ratios of .909 [.892, .928] and .969 [.960, .979]. Within-sequence repeat-2 changes range from a reduction of .37 pp to an increase of .01 pp over these four equal-budget comparisons. Thus strengthening the 9→12 update retains its quality effect after anchor scale matching. The common native-head nine-layer confidence peak and the short-query reversal on OWT require the original score calibration. [LM1B GPT-2](results/late_refinement/logit_scale_b200_241327/LM1B_quality.json) · [LM1B Qwen3](results/late_refinement/logit_scale_b200_241327/LM1B_qwen_quality.json) · [OWT GPT-2](results/late_refinement/logit_scale_b200_241327/OWT_quality.json) · [OWT Qwen3](results/late_refinement/logit_scale_b200_241327/OWT_qwen_quality.json)

The historical endpoint comparison already used per-sequence normalized distance to each model's own final probabilities. Re-solving the archived probability-space Gram statistics with only the final prediction and Gaussian input gives mean held-out error ratios of .582 (LM1B) and .677 (OWT) over blocks 1–11. The last four intermediate blocks all leave at least .91 of the endpoint-only error. Replacing Gaussian noise with the token marginal gives .571 and .667 overall. Adding Gaussian noise to that fit changes the overall ratios by under .001. This fit characterizes the simplex readout and supports the earlier distinction between depthwise endpoint refinement and a Gaussian mixing path. [LM1B mixing figure](results/figs/fig5_mixing.png) · [OWT mixing figure](results/owt/figs/fig5_mixing.png)

## Attention intervention on LM1B

| Method, n=192, seed 62300 | GPT-2 Large PPL ↓ | PPL ratio to native [paired 95% CI] | Real-text MMD² ↓ | Repeated bigrams ↓ | Corpus distinct-2 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 204.67 | 1.000 | .07809 | 2.297% | .5707 |
| 1.2× attention over depths 9→12 | 201.56 | .985 [.975, .995] | .07391 | 2.337% | .5751 |
| 0.8× attention over depths 9→12 | 213.70 | 1.044 [1.033, 1.055] | .08240 | 2.279% | .5701 |
| 1.2× attention over depths 6→9 | 189.03 | .924 [.911, .936] | .07380 | 2.384% | .5574 |

The 6→9 window contains the largest LM1B commitment transition. This gain moved 6.26% of tokens, compared with 3.67% for the late gain. It gave the greater PPL reduction and introduced a small repetition and diversity trade-off. Equal attention gain does not match the number of edits. This table uses a BF16 GPT-2 scorer. [Attention metrics](results/late_refinement/attention_62300_quality_bf16.json)

On the first 192 inputs from seed 62301, native PPL was 205.71, 6→9 attention gain gave 191.64 (ratio .932 [.918, .946]), and 9→12 gain gave 202.74 (ratio .986 [.975, .996]). The 6→9 gain again increased repeat-2 by 0.10 pp and lowered corpus distinct-2 from .5710 to .5589. Real-text MMD² was .07186 for native, .06966 for 6→9, and .06891 for 9→12. The point estimate of the 6→9 contrast to native was −.00220 with a fixed-reference SE of .00161. [Fresh attention comparison](results/late_refinement/attention_62301_quality_bf16.json)

Selective attention yielded PPL 202.84 when routed by depth-eight-to-nine changes and 203.74 when routed by the depth-nine margin. The paired ratio of the two methods was .996 [.986, 1.005]. Either targeting rule changed about 3.3% of output tokens. [Selective attention comparison](results/late_refinement/selective_62300_quality_bf16.json)

## Same-noise solver comparison

On a separate archived LM1B set, the native CPU forward reproduced the complete original argmax array for all 96 inputs. The late contrast changed the agreement with a same-noise 128-step FLM endpoint from 47.26% to 46.62% (paired change −0.64 pp, 95% CI [−0.90, −0.38]). It repaired 123 mismatches and introduced 198. The agreement target is the solver output for that particular input. The quality experiment instead evaluates the generated text distribution. [Paired FLM comparison](results/late_refinement/teacher_61453_agreement.json)

Layerwise logit contrast has precedent in autoregressive decoding. The research question is whether the confidence peak in a one-step flow map identifies a useful reference for generating an entire sequence in one pass. Self-conditioning has also been distilled into one-step flow maps. [DoLa](https://arxiv.org/abs/2309.03883) · [FMLM★](https://arxiv.org/abs/2607.00714)
