# GenPPL protocol audit: why the released LM1B FMLM scores 204.85 in Sec. 4 and 116.8 in Table 4

Written 2026-12-01 for review weakness W4. Every statement below was checked against the code and archived results named in it. The rescoring numbers come from job 241420 (`slurm/genppl_stage_a.sbatch`, `genppl_protocol_rescore.py`), and their outputs are in `results/genppl_audit/job_241420/`.

## The two pipelines

| Step | Sec. 4 / Table 2: 204.85 | Sec. 5 / Table 4: 116.8 |
| --- | --- | --- |
| Generator script | `late_refinement.py` (BF16 backbone; readouts through `read()`) | `eval_compress.py` → `lens.model_logprobs` (release) or `TiedFMLM` (students); EMA weights |
| Scorer script | `late_refinement_quality.py` | `probe_onestep.GenPPL` (called from `eval_compress.py`) |
| Sample set | 384 inputs, CPU generator seed 62301, batch 16 | 3 × 1,024 inputs, CUDA generator seeds 1, 2, 3, batch 64 |
| Source decoding | BERT `batch_decode(..., skip_special_tokens=True)`: `[CLS]`, `[SEP]`, `[PAD]`, `[MASK]`, `[UNK]` removed | BERT `batch_decode(...)` with the default `skip_special_tokens=False`: literal strings such as `[CLS]` stay in the text |
| Retokenization | GPT-2 Large tokenizer (revision `32b71b1`), right padding with EOS as pad, `truncation=True, max_length=128` | identical call, but on text that still contains the special-token strings |
| Target mask | `valid_targets`: attended and no earlier scorer EOS. A real first EOS counts; padding and later targets do not | `(first EOS) OR (not EOS)`: every non-EOS target counts, even after an EOS, plus the first EOS or pad |
| Scorer precision | FP32 GPT-2 Large; TF32 not enabled by the script | FP32 weights with `torch.backends.cuda.matmul.allow_tf32 = True` set in `eval_compress.main` |
| Aggregation | one corpus-level exp(ΣNLL / Σcount) over 384 sequences | corpus-level PPL per seed, then the mean of the three seed PPLs |
| Released FMLM value | 204.85 | 116.82 (115.37, 118.40, 116.71) |

The two scorers are otherwise the same model and use the same truncation length. In both, BERT decoding of LM1B chunks also produces the literal CLS boundary token that the LM1B preprocessing uses as EOS (`tokenizer.encode(eos_token)[0]` evaluates to CLS = 101, `CONTINUATION_RESULTS.md:163`).

## What was already known before this audit

`audit_generation_quality.py` rescored archived compression-protocol tokens (seed 20261117, n = 1,024) under both text protocols (`results/continuation_20261103/*_audit.json`):

| Same tokens, released FMLM | Legacy text | Source-clean text |
| --- | ---: | ---: |
| Legacy mask | 115.33 | 213.63 |
| Strict mask | 115.33 | 207.30 |
| Mean GPT-2 length (to first EOS) | 128.0 | 122.3 |
| Source special-token fraction | 5.41% of BERT IDs | removed |

So on LM1B the mask choice changes nothing on legacy text, because that text has no EOS and always fills the 128-token window. Removing the special-token strings moves the same tokens from 115 to 207, and the strict mask then moves 213.6 to 207.3. The noise set is a second-order factor: the release scores 204.85 (seed 62301, n = 384) and 207.30 (seed 20261117, n = 1,024) under the same clean protocol.

## Rescoring (job 241420, 4 min on one beta_test node, burst QoS)

`genppl_protocol_rescore.py` regenerated the Table 4 samples with `eval_compress.py`'s exact noise (CUDA generator seeds 1, 2, 3; batch 64; TF32 on; EMA weights). The archived legacy value **reproduced exactly for all nine models** (max relative error 0.0 on every per-seed PPL). It then scored the same tokens under four protocols. Each comparison changes only one factor.

| Protocol (same tokens) | Text | Mask | Release (Table 4 inputs) | Release (Sec. 4 inputs, seed 62301) |
| --- | --- | --- | ---: | ---: |
| legacy | literal specials | legacy | **116.82** | 113.62 |
| legacy_strict | literal specials | strict | 116.82 | 113.62 |
| legacy_content | literal specials | strict, special-string targets dropped | 221.44 | 216.74 |
| clean_strict | specials removed | strict | 208.74 | **204.83** |

The Sec. 4 archive value is 204.85. The 0.02 difference comes from scorer batch size (32 here, 16 in the archive) under TF32.

### Where the factor of 1.8 comes from

1. **Literal special-token strings (essentially the whole gap).** BERT decoding without `skip_special_tokens` writes `[CLS]` and `[SEP]` into the text. GPT-2 splits each into several sub-tokens. In the release's legacy text, **15.8% of scored targets** lie inside these strings. Their mean NLL is **1.35 nats**, against **5.40** for ordinary targets, because they recur at every LM1B sentence boundary. Dropping only those targets (`legacy_content`) moves the release from 116.82 to 221.44.
2. **Truncation and context.** Legacy text always fills the 128-token GPT-2 window (100% of sequences), so the special strings also push real content out of the window and interrupt it. Clean text averages 122.4 GPT-2 tokens, and only 2.8% of sequences reach the window. Scoring clean text gives 208.74, slightly below `legacy_content` (221.44). A plausible reason, not tested separately, is that clean text keeps more uninterrupted content in context.
3. **EOS masking: no effect on LM1B.** Neither text contains a GPT-2 EOS, and legacy text has no padding, so the legacy and strict masks are identical (116.82 = 116.82). On OWT the mask matters a little: 168.24 → 167.21 on archived legacy text.
4. **Sample set: about 2%.** On the same protocol, the 384 Sec. 4 inputs give 204.83 and the 3,072 Table 4 inputs give 208.74. Under the legacy protocol they give 113.62 and 116.82.
5. **Scorer precision: no effect.** The NGC PyTorch container exports `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, and `torch.backends.cuda.matmul.allow_tf32` defaults to True inside it. So both archived scorers, including the nominally FP32 `late_refinement_quality.py`, ran TF32 cuBLAS matmuls. Turning `allow_tf32` off changes every PPL by ≤ 0.01. The override probably still forces TF32, so this is not a true FP32 check. A true FP32 score would require unsetting the override. It is not needed for any conclusion.
6. **Aggregation: no effect.** The mean of the three per-seed PPLs and the pooled corpus PPL agree to 0.01 for every model.

### Table 4 under the clean protocol

| Layout | Legacy (paper before) | Clean strict (canonical) | Clean ratio to release [paired 95% CI] |
| --- | ---: | ---: | ---: |
| Released FMLM | 116.8 | **208.7** | 1 |
| One block shared | 101.8 | 189.7 | .909 [.902, .915] |
| Two blocks, contiguous split | 104.0 | 191.8 | .919 [.912, .926] |
| Two blocks, alternating | 106.7 | 199.0 | .954 [.947, .960] |
| Two blocks, private block 6 | 123.6 | 231.0 | 1.107 [1.099, 1.114] |
| Three blocks | 124.7 | 232.1 | 1.112 [1.105, 1.119] |
| Four untied blocks | 129.3 | 237.3 | 1.137 [1.129, 1.145] |
| Private block 6, training seeds 1 / 2 | 123.1 / 123.3 | 230.2 / 230.7 | |

The ordering is identical under both protocols. Private-over-alternating is 1.158 [1.150, 1.167] (legacy) and 1.160 [1.153, 1.168] (clean). The compression conclusion therefore does not depend on the protocol: the private layout has better agreement and KL but higher GenPPL than alternating, with token entropy closer to the release. The late-update gain also survives the legacy protocol. Under legacy scoring, α = .2 gives 113.62 → 105.42 (ratio .928), against 204.83 → 187.07 (.913) under clean scoring.

## Decision

**Canonical protocol: source-clean strict** (`late_refinement_quality.py`): remove source special IDs, retokenize with GPT-2 Large, truncate to native length, and use a strict attention/first-EOS mask. Reasons:
- The legacy protocol rewards predicting literal `[CLS]`/`[SEP]` strings, which are artifacts of the BERT decode, not generated language. Close to one target in six is such a string.
- It is the protocol already used for every OWT number, all Sec. 4 results, MMD features, MAUVE and the later continuation reports.
- With the release at 208.7 versus 204.9, Table 2 and Table 4 now differ only by input set.

## What was rescored or still needs rescoring

| Item | Status |
| --- | --- |
| Paper Table 4 GenPPL column and the Sec. 5 sentence comparing private and alternating | **Rescored; paper updated.** Tokens and per-sequence NLL are in `results/genppl_audit/job_241420/rescore_*/`. |
| Paper Tables 2–3 and all Sec. 4 numbers | Already canonical. No change. |
| Paper Table 5 and Fig. 6 | Agreement and KL only. No GenPPL. |
| `DONOR_IMPORTANCE_BASELINE.md` legacy PPLs (78.70 / 148.48, etc.) | Legacy, and not in the paper. Rescore from saved tokens with `audit_generation_quality.py --text-protocol source_clean` if they are ever cited. |
| `CONTINUATION_RESULTS.md` "historical PPL" columns; README §2.10 compression rows; `results/compress_eval/owt.json` (168.9) | Legacy, not in the paper. Already flagged as historical in those docs. OWT compression has no clean score; it needs regeneration with `genppl_protocol_rescore.py` plus an OWT tokenizer switch (not implemented). |
| `SESSION_RECAP.md` M1 caveat ("private 123.6 vs alternating 106.7, release 116.8") | Owned by the other agent. Should read 231.0 / 199.0 / 208.7 (clean). |

## Table 3 distributional columns (job 241978, 2026-12-01)

The saved clean-protocol tokens (3,072 per layout) were rescored with the unchanged Table 2 scorer, `late_refinement_quality.py`. That scorer uses GPT-2 Large in FP32, the same 2,048 held-out LM1B chunks and the fixed bandwidth σ² = 558.077. Each worker's archive includes the release as `native`, so every contrast is paired with it. Outputs: `results/genppl_audit/table3_dist/group{0..3}_quality_241978.json`. GenPPL reproduces the values above to within 0.02.

| Layout | GenPPL | MMD² (Δ to release ± SE) | Token entropy | Distinct-2 | Repeat-2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released FMLM | 208.76 | .0745 | 4.146 | .259 | 2.25% |
| One block shared | 189.74 | .1396 (+.0651 ± .0008) | 3.988 | .146 | 3.05% |
| Two blocks, contiguous | 191.86 | .1367 (+.0622 ± .0008) | 3.987 | .148 | 3.00% |
| Two blocks, alternating | 199.06 | .1309 (+.0564 ± .0008) | 4.020 | .162 | 2.87% |
| Two blocks, private block 6 | 231.00 | .1173 (+.0428 ± .0007) | 4.076 | .205 | 2.55% |
| Private block 6, training seeds 1 / 2 | 230.21 / 230.68 | .1171 / .1179 | 4.075 / 4.074 | .204 / .204 | 2.57 / 2.58% |
| Three blocks | 232.11 | .1106 (+.0361 ± .0007) | 4.086 | .215 | 2.48% |
| Four untied blocks | 237.35 | .1148 (+.0403 ± .0007) | 4.087 | .211 | 2.49% |

Token entropy is computed on source token IDs (`unigram_entropy`, as in `eval_compress.py`). Distinct-2 is pooled over all 3,072 samples, so it is not comparable with the n = 384 distinct-2 values elsewhere. GenPPL runs opposite to MMD, entropy and diversity: the lowest-GenPPL layouts are the most collapsed and the farthest from held-out text. The private layout is closer to held-out text than alternating, contiguous and one-block, but slightly farther than three blocks or four untied blocks. All compressed layouts stay far from the release.
