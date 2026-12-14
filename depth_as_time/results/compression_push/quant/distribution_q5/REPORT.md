# Does the Q5 peak-axis model preserve the output distribution?

## Independent replication on 256 new paired inputs

After the initial real-MMD interval straddled zero, we fixed seed 60411, the same two original/Q5 model files, a sample size of 256, the primary real-reference contrast and the historical bandwidth before scoring. These results stand separately from the original 128. All 256 original and Q5 sequences are disjoint from both earlier generated arrays and both fixed references.

| Generator | U-MMD² to real LM1B | U-MMD² to independent original B | Strict GenPPL | Repeated bigrams |
|---|---:|---:|---:|---:|
| Original FP32 | 0.07168508 | -0.00017220 | 206.78 | 2.23% |
| Native Q5, peak-axis grouping | 0.07383324 | 0.00002365 | 208.23 | 2.22% |

Primary real-reference Q5-minus-original U-MMD² was +0.00214816 [-0.00121688, +0.00551320].

Secondary independent-original Q5-minus-original U-MMD² was +0.00019586 [-0.00018285, +0.00057456].

The strict GenPPL ratio was 1.0071 [0.9903, 1.0251]. The repeated-bigram difference was -0.005 percentage points, [-0.110, +0.099]. The same FP32 forward supplied final-token features and the tied language-model head logits. Eight archived sequence checks reproduced feature lengths, strict scored token counts and repetition exactly.

[Replication estimates and gate errors](replication_60411.json) · [Frozen generation inputs and provenance](seed60411_tokens.json) · [Replication code](../../../../replicate_q5_distribution_cpu.py)

## Initial 128 paired inputs

Comparing 128 paired generations, the Q5 model had a higher estimated distance to held-out LM1B text than the original. The interval for the difference barely includes zero. Similar strict GenPPL on these generations leaves uncertainty about preservation in the GPT2-large feature comparison.

| LM1B generator | U-MMD² to real LM1B (2,048 chunks) | U-MMD² to independent original (1,024 samples) |
|---|---:|---:|
| Original FP32 | 0.07317536 | 0.00025616 |
| Native Q5, peak-axis grouping | 0.07892417 | 0.00064938 |
| Trained shared-MLP Q8 | 0.10676209 | 0.00445284 |

| Paired difference, lower favors first model | Real-reference difference [95% interval] | Independent-original difference [95% interval] |
|---|---:|---:|
| Native Q5, peak-axis grouping minus Original FP32 | +0.00574881 [-0.00001478, +0.01151241] | +0.00039322 [-0.00042199, +0.00120843] |
| Trained shared-MLP Q8 minus Original FP32 | +0.03358673 [+0.02760374, +0.03956973] | +0.00419668 [+0.00237475, +0.00601860] |
| Native Q5, peak-axis grouping minus Trained shared-MLP Q8 | -0.02783792 [-0.03401879, -0.02165705] | -0.00380346 [-0.00550691, -0.00210000] |

Both comparisons use the complete 128 × 128 source-ID arrays from generation seed 2026112001. The real reference is the historical 2,048 wrapped LM1B test chunks. The independent original reference uses vocabulary-space Gaussian noise seed 20261223. We checked zero full-sequence overlaps with each reference. The RBF kernel uses the historical σ² = 558.0770202947108, set by the median off-diagonal squared distance among 256 independent original generations (seed 20261111). The independent U-statistic excludes within-sample diagonals and includes every generated-reference pair.

For the paired contrast, delete each entire generated input in turn from both generators, leaving the reference fixed. The intervals use the resulting jackknife standard error times 1.96 and condition on the reference, bandwidth and checkpoints. Near-zero U-statistics can fluctuate in either direction. This single feature representation and sample size cannot establish equivalence.

The feature pipeline strips source BERT special tokens, right-pads GPT2-large tokens, truncates at 128 and takes the final-layer last attention-mask-valid 1,280-dimensional feature in FP32, without normalization. GPT2-large uses pinned revision `32b71b12589c2f8d625668d2335a01cac3249519` and the cached BERT tokenizer uses `86b5e0934494bd15c9632b12f734a8a67f723594`. Eight evenly spaced real chunks and eight independent original samples were re-extracted on CPU. All token lengths matched the historical GPU cache exactly. The largest relative feature-vector L2 discrepancies were 0.0820% (real) and 0.0553% (independent original). CPU and GPU feature values differ slightly. All new generators use the same CPU batch-eight path.

[Machine-readable estimates and hashes](summary.json) · [CPU feature extraction and estimator](../../../../confirm_q5_distribution_cpu.py)
