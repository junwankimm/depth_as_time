#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
baseline_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/original_baseline_sources_v1
cd "$baseline_sources"
export PYTHONPATH="$baseline_sources"
python -m unittest discover -s depth_as_time/tests -p test_original_baseline.py
baseline_results=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
python -m depth_as_time.probe_original_baseline extract \
  --source "$baseline_results/gaussian_input_confirm_seed20261123" \
  --baseline "$baseline_results/mauve_native_100000/summary.json" \
  --old-tokens "$baseline_results/quality_seed1_30000_anchor6.npz" \
  --out "$baseline_results/original_independent_features_seed20261223"
