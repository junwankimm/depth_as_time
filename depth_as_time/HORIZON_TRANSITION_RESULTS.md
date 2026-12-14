# Prespecified shorter-horizon transition prerequisite

**Neither dataset qualifies for the proposed task×retained-slot crossover.** On fresh common noise, changing the explicit query fromD(z,0,1) to the single prespecifiedD(z,0,.5) leaves the primary own-denoiser commitment peak unchanged. This is a null prerequisite, not a compression-training failure. No other horizons are searched and no crossover training is launched.

| Dataset | Full-query peak depth / slot | Half-query peak depth / slot | Strict bootstrap winner frequency, both queries | Shift eligible |
|---|---:|---:|---:|---|
| LM1B |7 /6|7 /6|1.000|No|
| OWT |5 /4|5 /4|1.000|No|

The count maximum reproduces both known full-query transitions. At LM1B depth7, counts are7419/30989 valid full-query tokens and6838/30789 valid half-query tokens. OWT depth5 counts are71957/261485 and67380/261439. All13 depth counts, fractions, and5000 whole-sequence bootstrap intervals are retained in the raw summaries. Special tokens are excluded separately using each query's own final argmax and the actual cached tokenizer's special IDs. Ties count against a strict bootstrap winner.

The query conditions do change predictions: final denoiser argmax agreement between the two queries is86.52%(LM1B) and86.87%(OWT). Thus unchanged peak location is not an exact no-op. These are interval-denoiser predictions; no partial-task PPL or full generated-text quality claim is made.

The **separate secondary actual-flow-state ruler** shifts fromdepth7→12(slot6→11) in LM1B anddepth5→11(slot4→10) in OWT, with strict winner frequency1.000. It uses the existing flow update `(1−t)z+tD`, whereτ=.5 corresponds to physicalt=.8044768 and.8087412, respectively. Its final state argmax agrees with the full-query final state only53.63%/59.36%. Full-query state and denoiser token arrays are identical at every depth because physicalt=1. The half-query state ruler includes explicit residual input noise; its different argmax threshold cannot be substituted for movement of the primary denoiser transition. No claim that internal computation causally moved follows from this secondary readout.

This test leaves the earlier learned native-compatibility claim intact but does not upgrade it to a task-conditioned moving boundary. It is uninformative about whether a retained-slot preference would move, because the prespecified primary transition did not move. There is no horizon search or reinterpretation of the secondary instrument as a qualifying result.

Protocol: [HORIZON_TRANSITION_PROTOCOL.md](HORIZON_TRANSITION_PROTOCOL.md). Same frozen released models, seed20261231, n256 each, B8LM/B2OWT. All ordinary-native-head, same-input-embedding, and explicit flow-formula maximum errors are exactly0. Full arrays reproduce the n8 smoke prefix bitwise. Four new analytic tests cover explicit two-argument routing, own-final permanent commitment/special exclusion, sequence bootstrap, and eligibility logic. The full CPU suite passed230 tests with45 Torch-dependent skips. The independent CPU renderer re-executes every commitment, histogram, bootstrap and eligibility calculation from saved depthwise token arrays and verifies file hashes.

Job222558 completed successfully in81seconds on one B200(.0225GPU-hours), including both smoke and full models. Source archive: `results/continuation_20261103/horizon_transition_sources_v1`. [Raw full summary](results/continuation_20261103/horizon_transition_seed20261231/n256/summary.json), [all-depth figure](results/continuation_20261103/horizon_transition_seed20261231/figures/horizon_transition.png), [derived audit](results/continuation_20261103/horizon_transition_seed20261231/figures/display_summary.json). Per-token depth arrays, final confidences, native commit labels, exact physical endpoint times, checkpoint metadata and code hashes are retained.
