# Does knowing the solver query tell us which FMLM layer to read?

If the original flow trajectory is accessible in a single distilled pass, a user who asks for the solver’s answer at two different times should benefit from reading different layers. We tested this decision directly on two released one-step FMLMs. We also checked whether the same readouts improve a single final word choice or let a reader receive a stable prefix early. These are three different outcomes.

## Can the requested time change the answer?

To cover early and late solver queries, use indices 4, 8, 16, 32, 64 and 96. We use matched-noise trajectories from 96 LM1B and 48 OpenWebText sequences. At each position K is the number of distinct student argmax IDs across its 13 readouts. We restrict this comparison to K ≤ 8 and use exactly K slots in each competing list. One slot carries the word read from a chosen layer; the remaining slots are filled with the highest ranked native final-head IDs, excluding that word. Compare reading the same student layer for every request with selecting a separate layer for each requested query. Fit both choices on disjoint sequences. For the positive control keep this exact list construction and compare one fixed teacher anchor with the actual preceding saved solver read for that query. Its anchor times 2, 6, 14, 30, 62 and 94 are disjoint from the scored queries. The positive control uses privileged teacher information. Gains are relative to each model’s own fixed choice, with the same target and candidate count. The pooled six-query check followed the separate early and late windows.

| Target | Corpus | Fixed → requested FMLM layer, % | Gain, pp [paired 95% CI] | Fixed → preceding FLM query, % | Gain, pp [paired 95% CI] |
|---|---|---:|---:|---:|---:|
| Ordinary words | LM1B | 68.62 → 68.79 | +0.17 [+0.03, +0.30] | 86.20 → 95.40 | +9.20 [+8.77, +9.63] |
| Ordinary words | OWT | 63.44 → 63.54 | +0.10 [+0.06, +0.14] | 84.73 → 94.66 | +9.92 [+9.62, +10.24] |
| Different from both endpoints | LM1B | 38.68 → 38.66 | -0.02 [-0.25, +0.21] | 59.88 → 88.09 | +28.21 [+27.12, +29.21] |
| Different from both endpoints | OWT | 33.53 → 33.53 | +0.00 [-0.09, +0.09] | 57.73 → 86.28 | +28.55 [+28.09, +29.00] |

The changing-word subset excludes the teacher’s initial and final words at each position. It explicitly scores the solver’s intermediate content. All 96/48 sequences contributed. Intervals condition on the fitted fold-specific choices. The all-word result has a small positive layer-selection effect; a zero-effect conclusion would overstate the evidence. Holding the target word budget fixed made the distinction between access to plausible words and access to a specified time measurable.

![Time-specific gains over a common readout](results/usable_prefix/time_query_gain.png)

## Selecting one layer, with the solver time supplied

Each of 96 LM1B and 48 OpenWebText noise draws has a native 12-block student trace and its original 128-query FLM trajectory. We ask which word the FLM predicts at queries 32, 64 and 96. These represent solver-grid fractions .25, .50 and .75. Under the original schedule the physical times are approximately .77, .80 and .83. For each position all readouts receive the same candidate budget K, the number of distinct top-1 IDs in the student trace. We retain K ≤ 8, and exclude special target IDs. K uses the whole pass for both competitors. Candidate access does not itself save a forward pass or select the correct candidate.

Choose a head from all 13 readouts separately for each requested query on half the sequences. Compare with choosing one fixed head on the same half to serve all three queries. Freeze both selections, evaluate on the other half and swap. The timestamp-aware arm is free to use the same readout repeatedly. The positive control gets the original FLM’s previous saved word at query 30, 62 or 94 and fills its remaining slots from the native final head. We compare a time-matched anchor to the best single anchor on the other half. This privileged control measures assay sensitivity to actual solver time. The difference between the control and student is descriptive and involves different inputs.

| Evaluation subset | Model | One fixed student head, % | Query-specific student head, % | Gain over fixed, pp [95% CI] | Gain over always using depth 12, pp | Time-matched solver anchor gain over fixed solver anchor, pp |
|---|---|---:|---:|---:|---:|---:|
| All ordinary targets | LM1B | 64.59 | 64.66 | +0.07 [-0.19, +0.34] | +0.12 [-0.20, +0.44] | +5.70 [+5.40, +6.01] |
| All ordinary targets | OWT | 61.37 | 61.36 | -0.01 [-0.07, +0.05] | +1.27 [+0.93, +1.62] | +6.02 [+5.84, +6.21] |
| Different from both teacher endpoints | LM1B | 25.75 | 26.59 | +0.85 [+0.37, +1.36] | +0.22 [-0.54, +0.94] | +21.59 [+20.36, +22.79] |
| Different from both teacher endpoints | OWT | 25.50 | 25.69 | +0.18 [-0.06, +0.42] | +0.80 [+0.28, +1.31] | +22.16 [+21.62, +22.74] |

Intervals resample whole sequences and condition on the two fitted layer choices. The transient analysis requires a valid target at all three queries in a sequence. Even the narrower supports are documented in the raw files. In order of evaluation folds the common depth and the query-specific depths were as follows.

- LM1B: 10 versus [10, 10, 12] and 11 versus [11, 11, 12]. Freezing the choices from OWT gave a query-specific increment of +0.22 [-0.10, +0.56] pp on this model.
- OWT: 8 versus [8, 8, 12] and 10 versus [8, 10, 10]. Freezing the choices from LM1B gave a query-specific increment of +0.30 [+0.08, +0.53] pp on this model.

## Candidate lists and actual final-word selection

For each position, pool all distinct top-1 IDs from the embedding and all twelve blocks. The final head gets exactly as many guesses, using its highest-ranked words. Measure if the correct original FLM word is in each list. Ranking breaks logit ties by vocabulary ID, matching the native argmax. The tables use ordinary teacher targets and average within sequence before giving equal weight to sequences.

| Model | Mean guesses | All-depth list, % | Final-head list, % | All-depth minus final, pp | Correct only in depth list, % | Correct only in final list, % |
|---|---:|---:|---:|---:|---:|---:|
| LM1B | 2.70 | 57.52 | 60.87 | -3.35 [-3.91, -2.80] | 2.49 | 5.84 |
| OWT | 3.05 | 51.74 | 56.49 | -4.75 [-5.09, -4.40] | 2.37 | 7.12 |

The same comparison on intermediate words that differ from both the solver’s first and final words is below. Only positions with K ≤ 8 are included. Independent final-head rank computations agree.

| Model | At query 32, depth minus final, pp | At query 64 | At query 96 | Endpoint difference after removing special candidates on both sides |
|---|---:|---:|---:|---:|
| LM1B | -4.28 [-5.80, -2.84] | -4.34 [-5.87, -2.90] | -5.07 [-6.81, -3.41] | -3.13 [-3.69, -2.56] |
| OWT | -4.41 [-5.14, -3.70] | -4.82 [-5.50, -4.13] | -4.51 [-5.31, -3.76] | -4.53 [-4.87, -4.19] |

Candidate coverage is an upper bound for decoders restricted to that list. To test actual word selection, we let all candidates come from the same final top eight. In the baseline, a fitted scalar multiplies the Gaussian input at each candidate ID and adds it to the final logit. In the depth-aware version a second scalar weights mean top-1 votes from depths 9, 10 and 11. We refit each arm separately on the opposite sequence half. This gives each arm one output word, evaluated against the actual 128-query solver.

| Model | Native output, % | Noise + final logits, % | With three-layer votes, % | Increment from votes, pp |
|---|---:|---:|---:|---:|
| LM1B | 47.28 | 47.48 | 47.45 | -0.02 [-0.24, +0.18] |
| OWT | 42.88 | 43.35 | 43.31 | -0.05 [-0.12, +0.02] |

## An independent test of early prefix release

On independent unconditional generations (seeds 62240 for calibration and 62241 for testing), read the first eight non-special tokenizer IDs in the first 48 positions. A correct preview agrees exactly with the final sequence’s first eight visible IDs. Precision and coverage matter together: waiting for all twelve blocks yields the final text exactly. We tried (a) the minimum current token confidence and (b) the same score with a matching prefix at the previous layer. A release threshold had to achieve 95% empirical precision on at least ten calibration examples. Both rules abstained on both checkpoints at depths 9 and 11. This calibration requirement was set before these data and gives no statistical guarantee for a deployed system.

| Model and readout | Sequences with exact first 4 / 8 / 16 out of N | Correct among top 20% by confidence | Correct at same coverage using stability and confidence |
|---|---:|---:|---:|
| LM1B, depth 9 | 73 / 25 / 0 out of 224 | 9/45 | 12/45 |
| LM1B, depth 11 | 149 / 84 / 36 out of 224 | 34/45 | 27/45 |
| OWT, depth 9 | 63 / 18 / 1 out of 128 | 7/26 | 6/26 |
| OWT, depth 11 | 90 / 62 / 32 out of 128 | 19/26 | 20/26 |

A retrospective control matched each student’s progress on positions 48 onward to the nearest saved query of the original solver using each model’s own final IDs. On the held-out 96/48 paired sequences at depth 9, 5/96 and 6/48 student prefixes were exact, versus 10/96 and 7/48 for the progress-matched teacher. The average absolute suffix-progress mismatch was below one percentage point. On the original archive, counts were 24/256 and 17/128 for the student, 25/256 and 25/128 for the teacher. These intervals do not isolate a prefix limitation caused by distillation. The preview is scored in tokenizer units and wall-clock latency was not measured.

## Research interpretation

The application tested here would replace access to a costly time-indexed solver’s word predictions with a choice of readout from one student pass. Distinguish average motion toward a final answer, lexical alternatives present in a head, and extra information supplied by choosing that head for a particular time. The cross-validated comparison targets the third property. The positive control demonstrates that the teacher contains relevant temporal information under the same targets and word budget. Agreement at fixed noise does not measure global generation quality. The results concern the released native vocabulary head and tested readout rules on these two models. Nonlinear decoders and other checkpoints are outside the inference.

The image-domain study motivating the question explicitly relates denoising time to intermediate decoding. Layer stability and stable-prefix scheduling also have published precedents in masked diffusion language models. The contribution under examination is the conditional value of time information on ordinary one-step language flow maps. [Depth as Time in One-Step Generative Models](https://arxiv.org/abs/2610.03626) · [Reliable Parallel Decoding](https://arxiv.org/abs/2609.36452) · [Longest Stable Prefixes](https://arxiv.org/abs/2603.05454)

[Experimental decisions and scripts](results/usable_prefix/PROTOCOL.md) · [Raw summaries and small traces](results/usable_prefix) · [Earlier clock tests with input and lexical controls](REFEREE_DEVELOPMENT_RESULTS.md) · [Separate prospective block-allocation test](COMMITMENT_POLICY_RESULTS.md)
