# Depth in the original two-block LM1B experiments

This CPU follow-up reads all 13 states of two historical 150k-update students with EMA weights from `results/compress`. Both store two full Transformer blocks and make 12 calls. One gives block 6 a private copy and shares at the other 11 calls. The second alternates. Each sees the 96 matched-noise sequences from the existing 128-query FLM archive with seed 61453. The collector verifies the original FMLM endpoint at every position and final readout agreement between the tied model and the copied vocabulary head.

We measure how many tokens first stabilize on the tied model's own endpoint at each depth, and how many stabilize on the released FMLM's endpoint. The latter counts final mismatches in the denominator. Both profiles omit special target IDs. Depth 7 is the state after block 6.

The separate solver-time test counts exact top-1 matches to the original FLM at saved queries 4, 8, 16, 32, 64 and 96. Targets must differ from the teacher's first and final IDs at that position and exclude specials. We choose the best fixed layer and the best layer per query on half the sequences, evaluate on the other half and swap. Whole-sequence paired bootstrap intervals condition on the selected layers and trained checkpoints. This is a retrospective, single-candidate readout test on LM1B.

Run `python depth_as_time/results/tied_block_depth/measure.py` from the repo root with CPU PyTorch, NumPy and SciPy and the repository root on PYTHONPATH. Arrays and summaries are `tokens.npz` and `summary.json` in this directory.

## Results

| Model | Own stable at depth 6 | Own stable at depth 7 | Own newly stable at 7 | Original stable at depth 6 | Original stable at depth 7 | Final original agreement | FLM query-specific gain (pp, paired 95% interval) |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 28.00 | 51.70 | 23.70 | 28.00 | 51.70 | 100.00 | -0.42 [-0.77, -0.08] |
| anchor | 28.20 | 64.05 | 35.85 | 25.29 | 51.52 | 73.37 | -0.05 [-0.37, 0.25] |
| alternating | 57.31 | 59.02 | 1.71 | 45.86 | 46.88 | 67.15 | 0.09 [-0.32, 0.50] |

The paired excess in newly stable original IDs at depth 7 (anchored minus alternating) is 25.21 pp [24.46, 25.97]. For a sensitivity control, selecting the corresponding actual preceding solver read instead of one fixed solver read gains 36.99 points at the same single-candidate budget. These figures are separate from the earlier equal-budget candidate-list experiment.
