# Fixed extra-MLP pair at 3k and 10k

**The terminal MLP11 exception does not beat the fixed MLP0 rival on fidelity/KL at either3k or10k.** At10k it offers a modest quality tradeoff: lower scorer PPL and real-reference MMD, while independent-original distribution differences are small or mixed. Both three-MLP cells improve fidelity and feature MMD over smaller native6 at matched budgets. This supports additional-capacity quality gains, not a terminal-specific mechanism or uniform superiority. No30k continuation is launched.

The outcome-motivated question followed native6's60k PPL plateau: would an inherited final MLP help quality more than the already selected largest-frozen-KL rival0? This is a fixed practical comparison, not a slot search or a test of a new architecture. Terminal exceptions are established sharing prior art; see [NOVELTY_AUDIT.md](NOVELTY_AUDIT.md). The exact protocol was recorded in [NATIVE_ATTENTION_REPAIR_PLAN.md](NATIVE_ATTENTION_REPAIR_PLAN.md) before training.

## Fixed protocol and capacity

Both cells retain all twelve independently trained native attention projection sets, native MLP6 once, donor5 MLP at ten slots, and one additional inherited MLP11 or0 at its own slot. Each has **89,762,618 total /42,552,576 trainable parameters**, exactly4,722,432 more than native6-only. This is32.13% fewer total parameters than the **equally AdaLN-folded** untied original132,264,506. Comparing against raw139,342,394 would additionally credit the known folding operation. No depth reduction, head/adapter change, or measured speedup is involved.

Both start from teacher-derived weights and use seed1, batch8, Adam1e-4, clipping1, and the unchanged hidden-hint-plus-endpoint-KL loss for exactly3,000 updates. Saved training-noise states match each other and existing native6@3k exactly. Evaluation uses the common n1024 Aseed20261117, with exact teacher-token-array gates. All displayed PPL values use these same1024 complete source-clean chunks, not the earlier256 prefixes.

## Original fixed 3k results

| Cell /3k | Total parameters | Fidelity | KL | Clean PPL ↓ | Independent-B MMD² ↓ | Independent-B MAUVE25 ↑ | Real MMD² ↓ | Real MAUVE25 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original |132.26M folded|100%|0|207.30|−.000127|.94313|.072875|.052295|
| Native6 only |85.04M|67.966%|.97671|263.00|.015951|.74290|.138106|.008204|
| Native6+11 |89.76M|68.539%|.91449|**254.16**|.014543|**.80872**|.134477|.007230|
| Native6+0 |89.76M|**69.612%**|**.89167**|259.41|**.013989**|.77259|**.134096**|**.010273**|

The prespecified6+11-minus6+0 fidelity contrast is **−1.073pp**, paired sequence-bootstrap95%CI[−1.237,−.905]; KL is+.02282[.01920,.02643]. Its PPL ratio is.97976[.97191,.98785]. Thus the lower scorer PPL accompanies worse original-token fidelity/KL; it should not override the primary comparison.

Distribution differences between the pair are small and mixed. Independent-original MMD difference11-minus0 is+.000554, conditional paired-jackknifeSE.000349. Real-reference difference is+.000381, SE.000927. Independent MAUVE25/26/27 is **.80872/.75259/.73111** for11 versus **.77259/.79462/.73321** for0: the seed25 ordering does not persist. Real MAUVE is.00723/.00713/.00854 versus.01027/.00684/.00909. These algorithm seeds are variation checks, not confidence intervals. Entropy is4.0225/4.0374 for11/0, repeated-bigram fraction.02471/.02401, and corpus distinct2.30196/.30588; original entropy4.1412 and distinct2.36881 remain higher.

Against smaller native6-only,6+11 gains.572pp fidelity[.442,.707], reduces KL by.06222, and lowers independent MMD by.001408(SE.000293) and real MMD by.003629(SE.000726). Both extra-capacity cells show short-budget improvement, but this comparison changes capacity. It does not establish that terminal preservation is the reason.

## Reference and interpretation limits

Features use the unchanged fixed-revision GPT2-large FP32 last-valid-token protocol, full source-clean wrapped chunks truncated at native128. A uses20261117; independent original B uses actual seed20261223; independent C uses20261111 and fixesσ²558.0770202947108. A/B/C whole-sequence overlaps are zero. Standard independent U-MMD includes all cross terms and removes only within-set self-diagonals. B is always MAUVE'sP argument. No near-null original-original confidence interval is reported. MMD contrast SE conditions on the fixed references; MAUVE defaults and its small-sample centroid warning are retained. Real-reference MMD uses the existing2048 held-out chunks; MAUVE uses the fixed first1024. No same-noise MAUVE is substituted for independent preservation.

Equal capacity does not equalize the inherited initial function. The first training batch's hidden losses are399.04 for6+11 and3.11 for6+0; existing native6-only starts399.46. This large early-state difference is documented, not adjusted away. Source identity/location, frozen-head compatibility and the hint objective remain entangled. Slot0 was the old marginal frozen-KL winner before adding6; it is not a validated conditional-importance oracle in this new architecture. One teacher and training-noise seed, a short3k budget, and an outcome-motivated repair hypothesis limit generalization.

The justified conclusion is **no terminal-specific win in this fixed3k test**. A later adaptation advantage is not ruled out, but the present mixed quality evidence does not justify extending only11 or claiming a causal late-repair phase. This did not authorize an automatic11-only extension or architecture sweep.

## Verification, cost and artifacts

Smoke222719 passed exact teacher attention/MLP sources, three MLP identities with10/1/1 uses, recipient norms/modulation, frozen boundaries, count/fold gates, and bitwise8-versus3+5 weights/Adam/RNG restoration for both arms. CPU metadata/tensor test gates passed in the container. Source archives preserve actual local dependencies. Completed checkpoint SHA256 hashes were rechecked; the pair's final checkpoints are511,020,413bytes each. Atomic last was saved every1k; only fixed3k endpoints were archived. Final last/archive paths hardlink the same inode, leaving~977MiB for the pair; retained smoke snapshots use~2.0GiB. Nothing was deleted.

Jobs222719/222720/222722 completed in44s/6m40s/2m21s: **.1625 allocated GPU-hours** total on oneGPU beta_test. Training-loop times were182.72s and155.51s; different execution conditions make these cost records, not comparative speed measurements. MAUVE ran on CPU.

All artifacts are under `results/continuation_20261103/`: `native_attention_repair_summary_3000.json`, `native_attention_repair_completion_audit.json`, `native_attention_repair_training_noise_gate.json`, `native_attention_repair_seed1/`, `native_attention_repair_smoke/`, `native_attention_repair_features/`, `native_attention_repair_real_reference/`, `native_attention_repair_independent/`, and `mauve_native_attention_repair/`. Standalone implementation is `native_attention_repair.py`; existing sharing, evaluation, and metric core files were not changed.

## Subsequent fixed paired 10k continuation

After reviewing the complete3k result, both arms were explicitly authorized to continue exactly3→10k, because each improved fidelity/KL, independent-original MMD, real MMD and PPL versus smaller native6 at3k. This was an adaptation-budget check for **both** cells, not an11-only continuation or validation of a late phase. The3k negative primary comparison above remains unchanged. No intermediate checkpoint was selected using quality. All10k metrics below use the same n1024 A samples and unchanged B/C/real references; these reused canonical inputs are not a fresh-input confirmation.

| Cell /10k | Fidelity | KL | Clean PPL ↓ | Independent-B MMD² ↓ | Independent-B MAUVE25 ↑ | Real MMD² ↓ | Real MAUVE25 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native6 only |72.117%|.78161|239.98|.010736|.81172|.126036|.010306|
| Native6+11 |72.742%|.72922|**236.85**|**.009284**|**.85928**|**.121361**|**.010964**|
| Native6+0 |**73.298%**|**.71900**|240.73|.009582|.83537|.123538|.009906|

The equal-capacity11-minus0 fidelity difference remains negative at **−.555pp[−.716,−.393]**, versus−1.073pp at3k. KL is+.01021[.00672,.01363]. The PPL ratio favors11 at.98388[.97645,.99221]. Its independent-original MMD difference is−.000299, conditionalSE.000306; real-reference MMD difference is−.002177, SE.001004. These support a modest quality–fidelity tradeoff, not a single winner on every metric.

Independent MAUVE25/26/27 is.85928/.82008/.88428 for11 versus.83537/.88390/.87428 for0; seed26 reverses the seed25 ordering. Real MAUVE is.01096/.00907/.01333 versus.00991/.00805/.01015. The original's real MAUVE.05230/.04248/.04338 remains much better. Entropy is4.0562/4.0619 for11/0, repeated-bigram fraction.02542/.02509, and distinct2.30978/.31102. Algorithm seeds remain variation checks, not confidence intervals.

Against smaller native6@10k,11 gains.626 fidelity points[.504,.749] and lowers KL by.05239. It lowers independent MMD by.001452(SE.000240), real MMD by.004675(SE.000766), and PPL by a ratio.98694[.98079,.99351]. Native6+0 also improves fidelity/KL and both MMDs, but **its PPL240.73 is slightly higher than smaller native6's239.98**. The table uses fulln1024 scoring; earlier native6@10k PPL241.01 referred to then256 prefix and is not the same comparison.

Capacity, inherited source/location and initialization, frozen-head coadaptation, and the hinted objective remain confounds. The original0 rival was selected marginally before preserving6; it is not a new conditional-importance ranking. No causal late-repair phase or new sharing architecture is established. The fixed10k evidence is retained as a practical tradeoff; it does not trigger an automatic30k continuation or another architecture sweep.

Job222731 completed both exact continuations in11m33s; job222734 completed fixed generation/quality/features in1m57s, for **.225 allocated GPU-hours**. Training-loop times were323.48s and312.29s. Both3k checkpoints retain their original SHA256 hashes, and all loaded weights/Adam/RNG/scientific metadata matched exactly before updates. Final noise states match each other and existing native6@10k. New immutable checkpoints are5k and10k only, with atomiclast every1k. Actual total pair training-state storage is about2.9GiB including the retained3k parents; no old state was deleted. All shared scientific source files remain unchanged; the separate continuation driver and execution manifests record the storage-only change.

Additional artifacts under the same continuation root: `native_attention_repair_summary_10000.json`, `native_attention_repair_completion_audit10000.json`, `native_attention_repair_training_noise_gate10000.json`, `native_attention_repair_10000_features/`, `native_attention_repair_10000_real_reference/`, `native_attention_repair_10000_independent/`, and `mauve_native_attention_repair_10000/`. Implementation is `continue_native_attention_repair.py`; source archives are `native_attention_repair_10k_source/` and `native_attention_repair_10k_evaluation_source/`.
