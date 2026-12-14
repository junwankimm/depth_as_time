# Diagonal-field reference and numerical stability

The same FMLM checkpoint's integrated diagonal field is a distinct reference from both the original FLM checkpoint and direct FMLM self-horizon queries. Existing2/4/8-step FMLM probes compose finite intervals `D(x_s,s,t_next)`; they do not integrate `D(x_t,t,t)`. The original FLM trajectory helper omits the second conditioning argument, so it cannot be reused unchanged for this test. Diagonal training targets the original FLM's denoiser on forward-corrupted states; PSD off-diagonal training uses self-composition. This motivates checking endpoint coupling before fitting any further clock probe. [Protocol](DIAGONAL_ROLLOUT_PROTOCOL.md)

All runs use the same n16 complete sequences per dataset, seed20261211, batch2, with exact reproduction of the existing one-step answer/h0 and diagonal tau0 query. Both time arguments are supplied for FMLM. Intermediate targets are final-normalized query hidden states, not the integrated vocabulary state. The eight fixed ruler queries are tau0,.125,...,.875; the last query is saved separately with its actual time.

## Canonical uniform-tau sampler

At64 steps, the same-checkpoint diagonal endpoint couples better to the one-step FMLM than the original FLM endpoint:

| Dataset | Original FLM agreement / JSD | Same-FMLM diagonal agreement / JSD | Paired agreement gain |
| --- | ---: | ---: | ---: |
| LM1B |48.73% / .32893 |59.23% / .25921 |10.50pp [8.11,13.18] |
| OWT |41.85% / .36761 |54.49% / .29603 |12.64pp [10.81,14.53] |

JSD is in nats. Brackets are whole-sequence resampling percentiles conditional on these models and grids, not training-seed uncertainty. This is an endpoint-coupling result, not generation quality or proof of an internal clock.

The32/64 pilot exposed numerical sensitivity. The subsequent64/128/256 check preserved the original pilot and reproduced every saved64-step hidden and endpoint-token array exactly. At128→256:

| Dataset / field | Endpoint agreement | Endpoint JSD | Centered same-time hidden drift / neighboring-query separation | Correct nonzero query matches |
| --- | ---: | ---: | ---: | ---: |
| LM1B original FLM |83.06% |.09087 |3.52× |3/7 |
| LM1B same FMLM |87.16% |.07084 |3.75× |5/7 |
| OWT original FLM |59.80% |.23969 |11.19× |1/7 |
| OWT same FMLM |75.23% |.14967 |10.24× |1/7 |

The predeclared numerical planning gate requires agreement≥95%, JSD≤.025, mean centered drift/separation≤.25, and all7 nonzero query times correctly matched. No field/dataset passes. These thresholds govern numerical adequacy for a subsequent calibration; they are not a statistical clock test.

![Canonical grid-refinement curves](results/continuation_20261103/diagonal_rollout_comparison/convergence.png)

This sensitivity **does not invalidate earlier measurements against their declared finite-step samplers**. It prevents treating the tested grids as an established stable continuum trajectory. It also does not affect the appropriateness of ELF's random64-step finite-grid teacher as its actual training target.

## Physical-grid counterfactual

The canonical schedule is uniform in tau, not physical t. Its first LM1B physical jump is about.686 at32 steps,.654 at64, and.618 at128. The next authorized sensitivity check uses a uniform physical grid unioned with the seven exact canonical nonzero query nodes, giving135/263 actual solver NFEs for nominal128/256 intervals. It preserves exact common query times and the same learned checkpoints; it is not a strictly NFE-matched benchmark or a correction to original training.

The native LUT was separately audited on CPU. Its physical-to-tau inverse is monotone and agrees with direct repository GH100 computation within3e-8. Interior roundtrip physical-time error is below4.8e-7. Float32 conditioning nevertheless saturates tau=1 around physical t=.91; converting back through the LUT would collapse the late tail and create errors around.09 in physical time. Consequently the counterfactual retains the actual physical integration grid and explicitly records saturation. Known endpoint/canonical query labels are pinned to their declared values; maximum pinning changes are1.79e-7 for LM1B and2.98e-7 for OWT.

The physical-union135→263-NFE result is:

| Dataset / field | Endpoint agreement | Endpoint JSD | Centered drift / neighboring-query separation | Correct query matches |
| --- | ---: | ---: | ---: | ---: |
| LM1B original FLM |40.19% |.32737 |.964× |7/7 |
| LM1B same FMLM |95.90% |.02102 |.560× |7/7 |
| OWT original FLM |61.98% |.16816 |1.556× |5/7 |
| OWT same FMLM |72.06% |.12833 |1.329× |7/7 |

The LM1B same-checkpoint endpoint passes both endpoint criteria, but its hidden-ruler drift still exceeds the prespecified threshold. No field/dataset passes the full numerical gate. Exact-time query matching improves substantially, but matching all query labels alone does not establish negligible numerical drift. Full per-query ratios reveal larger sensitivity at later canonical queries and remain in the raw/derived summaries.

![Physical-grid sensitivity](results/continuation_20261103/diagonal_rollout_comparison/physical_sensitivity.png)

At263 actual NFEs, LM1B same-FMLM coupling to its one-step endpoint is54.98%, versus28.47% for original FLM. For OWT, same-FMLM coupling is28.36% and original FLM27.97%: the canonical-grid advantage largely disappears under this solver counterfactual. Thus the endpoint reference depends on both checkpoint and numerical schedule. This is evidence about reference sensitivity, not a claim that the historical finite-step sampler or its measurements are invalid.

The physical run uses first/last query physical times1/128 and127/128, or1/256 and255/256; late tau labels saturate at1 as recorded. Unlike the canonical schedule, it resolves the late physical interval explicitly. These solver changes do not alter model weights or create a new training target.

A further same-FMLM263→519-NFE check reproduced every263 query-hidden/token array exactly:

| Dataset | Endpoint agreement | JSD | Centered drift / neighboring-query separation | Query matches |
| --- | ---: | ---: | ---: | ---: |
| LM1B |97.71% |.01039 |.329× |7/7 |
| OWT |71.70% |.14283 |.735× |7/7 |

LM1B passes the endpoint criteria and approaches, but does not pass, the unchanged.25 ruler-drift criterion. Its coupling to the one-step endpoint remains54.74%. OWT's hidden drift improves, but its endpoint stability does not improve and one-step coupling falls to26.40%. Thus no full hidden ridge is launched at this stage.

The LM1B-only519→1031-NFE check passed all unchanged gates: endpoint agreement0.9892578, JSD0.0023084, centered drift/separation0.0204546, and all7 nonzero query times matched. The repeated519 hidden/token arrays were bitwise exact. One-step coupling at1031 remains0.5478516. This qualifies the LM reference for a full cached-source calibration; OWT is not extended. A stable numerical reference is not itself evidence of an internal clock.

## Verification

Pilot222533 completed in87 seconds; canonical refinement222537 completed in191 seconds; physical-union222540 completed in172 seconds. The same-FMLM519-NFE check222546 completed in171 seconds. The LM1031-NFE check222548 completed in185 seconds. These five jobs exited0, totaling806GPU-seconds (**.2239 GPU-hours**). All native-wrapper/source-cache gates passed exactly, and the complete64-step repeat was bitwise exact. Three initial analytic/routing/ruler tests, the numerical-gate regression, and two physical-grid construction tests pass. Frozen sources and per-sequence metrics, endpoint tokens, full selected query hiddens, and actual schedules are retained. The CPU renderer independently recomputed token agreements and cross-query distance matrices from saved arrays and verified their hashes.

- [Pilot raw results](results/continuation_20261103/diagonal_rollout_pilot_seed20261211/summary.json)
- [Canonical refinement raw results](results/continuation_20261103/diagonal_rollout_refine_seed20261211/summary.json)
- [Physical-union raw results](results/continuation_20261103/diagonal_rollout_physical_seed20261211/summary.json), [audited physical comparison](results/continuation_20261103/diagonal_rollout_comparison/physical_display_summary.json), [physical auditor/renderer](results/continuation_20261103/diagonal_rollout_comparison/render_physical.py)
- [Same-FMLM519-NFE raw results](results/continuation_20261103/diagonal_rollout_physical512_seed20261211/summary.json)
- [LUT audit](results/continuation_20261103/diagonal_pilot_staging/physical_grid_lut_audit.json)
- [Derived curves and matrices](results/continuation_20261103/diagonal_rollout_comparison/display_summary.json), [auditor/renderer](results/continuation_20261103/diagonal_rollout_comparison/render.py)


The subsequent full LM1B1031-evaluation target collection completed with all exact source/native/pilot gates zero (job222551,n128). A corrected fixed-baseline residual probe—needed because joint ridge can benefit from duplicate features—found strong initial-query information but only tiny later-query gains. See [the conditional correction and full calibration results](CONDITIONAL_RESIDUAL_RESULTS.md). This stable same-checkpoint result is distinct from the earlier original-FLM finite-step reference.
