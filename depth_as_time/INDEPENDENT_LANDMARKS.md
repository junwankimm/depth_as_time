# Common independent LM1B preservation landmarks

These descriptive landmarks compare every generator against the **same independent original-model sample B**. Training budgets and capacities differ. Matched-budget allocation comparisons are in [NATIVE_ATTENTION_COMPLEMENT.md](NATIVE_ATTENTION_COMPLEMENT.md).

All candidate A samples use noise seed20261117 and n1024; original B uses actual generation seed20261223 and n1024; independent bandwidth calibration C uses seed20261111. GPT2-large last-valid128-token features and immutable bandwidth558.0770202947108 are identical across rows. Whole-sequence A/B/C overlaps are zero. The 32-example feature re-extraction gate is bitwise exact. Existing cache copies have identical byte hashes even where paths differ.

| Model | Parameters | Updates | Independent U-MMD² ↓ | MAUVE25 ↑ | MAUVE26 | MAUVE27 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original A | 139.34M | — | -0.000127 | 0.94313 | 0.96043 | 0.97477 |
| Shared attention + native MLP6 exception | 59.09M | 100k | 0.012002 | 0.76123 | 0.79993 | 0.79162 |
| Shared attention + native MLP7 exception | 59.09M | 100k | 0.023386 | 0.52877 | 0.52943 | 0.48741 |
| Shared attention + all native MLPs | 106.31M | 30k | 0.008693 | 0.84096 | 0.87696 | 0.84253 |
| All native attention + MLP6 exception | 85.04M | 10k | 0.010736 | 0.81172 | 0.79821 | 0.84851 |
| All native attention + MLP7 exception | 85.04M | 10k | 0.026938 | 0.39572 | 0.37822 | 0.41185 |

Native-attention6@10k is closer to independent original B by U-MMD than shared-attention6@100k (difference−.001266, reference-conditional paired jackknife SE.000409), but farther than attention-sharing@30k (+.002043, SE.000411). These cross-budget comparisons describe the observed models; they do not identify a causal allocation effect or establish training-compute efficiency. The matched10k comparison remains separately positive.

MAUVE uses **B as P and A as Q for every row**, fixed before candidate scoring. The historical A-as-P/B-as-Q original baseline .964764 is not substituted for the common B-as-P baseline .943130. Although the ideal divergence construction is symmetric, the official finite stochastic clustering can depend on concatenated row order. Algorithm seeds25/26/27 describe clustering variation, not confidence intervals; seed25 is primary throughout. The official warning about2048 clustering examples versus3978 recommended examples for102 centroids is preserved in the execution log.

U-MMD omits within-sample diagonal terms and includes every independent cross term. A slightly negative original A/B estimate is permitted for an unbiased statistic. Contrast SEs condition on the fixed reference B and bandwidth C, and do not include training-seed or reference-resampling uncertainty. No equivalence test is inferred from the original baseline point.

Reproduction: [merged immutable manifest](results/continuation_20261103/independent_landmarks/merged_feature_manifest.json), [merge script](results/continuation_20261103/independent_landmarks/merge_manifests.py), [isolated evaluator](results/continuation_20261103/independent_landmarks/evaluate.py), [full results and source hashes](results/continuation_20261103/independent_landmarks/scores/summary.json). No new GPU computation or feature extraction was used.
