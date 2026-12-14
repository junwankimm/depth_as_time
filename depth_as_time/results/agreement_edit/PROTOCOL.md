# When can a local pronoun edit still update the verb?

Two released FMLMs, native one-step (0,1) generation, no retraining. Use the verb as an untouched reporter of whether a source edit propagates to another position. English adjacent forms he/she/it is/was/has/does and they/we are/were/have/do define the population. Only complete lower-case word tokens, including a preceding space on GPT2; do not cross sequence boundaries. Keep one eligible pair per generated sequence, uniformly chosen with a fixed seed. We inspected counts on archived native samples to assess feasibility but did not inspect any interventions. The labels are local morphological counterparts, not reference translations or full-sentence judgments.

Estimate mean residual states for each pronoun at each depth on a distinct noise stream (seed 62115; 160 LM1B or 40 OWT sequences). Exclude all donor occurrences immediately followed by any tested auxiliary. At a single source position add the target-minus-source centroid difference at the chosen depth. Keep every other position unchanged and run the original suffix. For singular subjects request “they”; for plural subjects request “he”. A same-number edit changes he to she, she/it to he and they/we to we/they. Scale its vector to match the number-changing edit's norm at the same site. This first experiment intervenes only on the subject. Subsequent explicitly marked conditions manipulate the verb as specified below.

Test timing on original held-back trajectories, seed 61453, and on an independent fresh-noise replication, seed 62117. Fixed actions after 0, 3, 6, 9 and 12 blocks, plus the dataset commitment peak's output (depth 7 LM1B, 5 OWT). Token-specific rule: intervene immediately before the original verb commits permanently; the original sample is available for editing. This rule uses the verb location and the full native readout trace, so compare with both a common fixed depth and random reassignment of these same action depths between sequences. Select the fixed-depth competitor with highest exact joint edit success on the first stream, then lock it for replication. Compare both directions separately. Choose a nonzero cyclic permutation (seeded) of examples for the timing control, and report the actual schedule. Primary end point is full-vocabulary top-1 correctness of both requested pronoun and corresponding untouched verb. Report pronoun success, untouched verb success, verb log-odds shift toward the paired form (cross-number and same-number), and collateral argmax changes outside the two positions. Compute 95% paired bootstrap intervals over sequences, conditional on the fitted centroids. Endpoint-only hidden edits and direct token replacement leave the untouched verb fixed. A hand-coded two-token inflection replacement is exact on this restricted benchmark by construction. This is a test of the model's internal coordination and when it can be changed, not an editing quality leaderboard.

Before examining edited outputs, add a control for a global shift in number preference. Where the same original verb occurs elsewhere in the sample (distance of at least three from the edited subject), compare its average log-odds response with the adjacent verb within that sequence. An exact match requires both edited IDs, not simply an increase in their logits. Further compare token-specific timing to a permutation averaged over the fixed-depth grid by snapping the rule to its nearest measured fixed action.

For a literal edit, also count sequences where the requested pronoun and verb appear and every other original ID survives. This secondary metric penalizes collateral changes rather than rewarding an arbitrary regeneration.

## Follow-up on open-vocabulary word revision

The LM1B subject intervention moved verb odds but rarely flipped the full-vocabulary winner. Before any readout-ranking results on a third noise stream, fix seed 62119 (192 LM1B and 64 OWT sequences) and three conditions: original readout with no hidden edit, a subject-vector edit after block depth 3, and the same procedure after depth 9. At the marked verb position only, forbid its original ID and take the best remaining word over the entire vocabulary. The desired counterpart is never supplied as a candidate to the model. Include a norm-matched same-number pronoun edit. Score exact inflection, original top-1 free to remain, and the rank of the requested inflection (equal logits receive the best shared rank; argmax ties follow PyTorch). Overwrite only the two explicitly marked positions for the constrained-edit interpretation. Measure effects relative to the native runner-up and depth 9 in paired sequences. The mark and forced change grant extra information to all arms. Such a mark would be inappropriate when the original word ought to remain. Add a descriptive subset with one prelisted intervening adverb when available; choose separated pairs in preference to adjacent pairs, then sample one uniformly per sequence. Report the two counts separately. Morphological rules solve this restricted editing benchmark exactly; the experiment tests how much information reaches the unedited position through the remaining blocks.

As an archive-only check of the original depth-as-time question, use the existing two original-FLM trajectory streams per corpus. Among complete adjacent pronoun–auxiliary pairs with both endpoint IDs identical in the teacher and student, compare which word settles first (subject first, tied sampled readouts, or verb first). Compare the teacher on the same occurrence to the expected order at the same exact pronoun and auxiliary on a different sequence. Resample whole sequences and recompute the lexical baseline in each draw. Teacher time is measured on saved solver reads, so true sub-grid order is unresolved.

After seeing the LM1B timing-rule results, add one exploratory check on mechanism: at the shared fixed readouts 3, 6 and 9, does a verb's first permanent native decision mark a discrete drop in cross-minus-sham grammatical influence? Regress that paired log-odds response on whether the verb has committed by that intervention, with a separate intercept for each sequence and absolute depth. Refit both effects in each sequence bootstrap. A negative coefficient would support extra loss of susceptibility at the token's own decision boundary. A depth-dependent lexical/difficulty effect can still confound this observational contrast.

## Matched ambiguous verb, fixed early versus late intervention

The first LM1B open-vocabulary revision was also weak. Test a specific competing explanation: the verb's own lexical state may dominate an otherwise functional grammatical signal from its subject. At depth 3 replace the verb state by a number-neutral, lemma/tense-specific midpoint of mean states for the two inflections. Estimate both means on independent seed 62123 (128 LM1B or 40 OWT sequences), excluding donors immediately preceded by any of the five tested pronouns; both forms receive equal weight irrespective of frequency. Within each test sequence, keep this exact verb vector and all initial noise fixed. Compare unchanged subject, requested opposite-number subject edited at depth 3 or depth 9, and equal-dose same-number edit at depth 3. The only site edited at depth 9 is the subject. Depths are fixed, never tuned. All decisions use argmax over the entire vocabulary.

Primary evidence is bidirectional control on the same example: the unaltered subject produces its original verb under the neutral state AND changing the subject produces the counterpart under that identical state. Also require both subject argmaxes in a stricter joint metric. Compare early to late and to the matched sham, with paired sequence intervals. Reuse seed 62119 as exploration, then confirm on new seed 62127 (96 LM1B and 32 OWT generated sequences per stream for this check; select one per sequence with the same pair rule). The supplied lemma and location narrow the task. This manipulation tests linguistic coordination under controlled ambiguity; it grants extra information compared to natural unconstrained editing.

## Reviewer control, reopening the dependent late

After the LM1B midpoint results, an independent research-stage reviewer pointed out that the late intervention leaves the original subject six blocks in which to resolve the ambiguous verb. On the same 62127 test sequences, retain the original depth-3 midpoint and the subsequent six blocks. Just before the two depth-9 subject conditions, give the verb a fresh midpoint calibrated at depth 9 from the exact same donors and weighting. Compare the unchanged-subject and opposite-subject worlds with each other and with the archived late and early conditions. Score both worlds over the whole vocabulary. The contrast tests whether supplying fresh local ambiguity restores late responsiveness for this intervention. The late hidden-state distribution and contextual information at other positions can still differ from those at depth 3. This is a post-review control on the replication stream.

LM1B’s late reset recovered verb control. Test the simpler intervention on entirely new seed 62131 (96 and 32 generated sequences as before): leave the sequence untouched through depth 9, then reset only the marked verb using its two-form midpoint and optionally edit the subject. Include native depth-9 subject edit with intact verb, and an equal-norm same-number subject edit with the midpoint. Report success in both subject conditions, both subject and verb IDs, and untouched surrounding positions. This final check removes the early midpoint from the procedure and holds the three remaining blocks fixed. No new vectors or fitted choices.

To verify which of these 62131 verbs had already settled, replay the original sequence and read the entire vocabulary at native depths 9, 10, 11 and 12. Report the same late manipulation separately for verbs that had an unchanged native argmax across all four reads. This is a post hoc subgroup check.

## Reproduction

From the repository root, use the research environment with CPU PyTorch, NumPy, both model snapshots, tokenizers and stored FLM reference traces. Repeat for `LM1B` and `OWT`. Supply `PYTHONPATH=.` for scripts invoked by path. The prepare stage estimates subject centroids and locates both natural trace cohorts. The late-reset run estimates its depth-9 verb centroids. The fit stage of the ambiguous-verb script always uses calibration seed 62123. Its CLI seed controls evaluation only.

```bash
ds=LM1B
export PYTHONPATH=.
python -m depth_as_time.pronoun_edit "$ds" prepare
for seed in 61453 62117; do
  python -m depth_as_time.pronoun_edit "$ds" evaluate --seed "$seed"
done
python depth_as_time/results/agreement_edit/verify_cases.py "$ds"
python -m depth_as_time.summarize_pronoun_edit "$ds"
python depth_as_time/results/agreement_edit/commit_boundary.py "$ds"
python -m depth_as_time.revise_marked_word "$ds" --seed 62119
python -m depth_as_time.ambiguous_verb_edit "$ds" fit
for seed in 62119 62127; do
  python -m depth_as_time.ambiguous_verb_edit "$ds" evaluate --seed "$seed"
done
python -m depth_as_time.reopen_verb_edit "$ds" run
python -m depth_as_time.reopen_verb_edit "$ds" summarize
python -m depth_as_time.reopen_verb_edit "$ds" single
python depth_as_time/results/agreement_edit/verify_late_commit.py "$ds"
```

After both datasets, run `phrase_order.py`, `matched_states.py`, `verify_outputs.py`, and `plot.py` under `depth_as_time/results/agreement_edit/`. For the last step the environment also needs Matplotlib.
