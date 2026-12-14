#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
diagonal_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/diagonal_calibration_sources_v1
cd "$diagonal_sources"
export PYTHONPATH="$diagonal_sources"
python -m unittest depth_as_time.tests.test_diagonal_calibration depth_as_time.tests.test_diagonal_pilot depth_as_time.tests.test_physical_union_grid -q
diagonal_results=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
python -m depth_as_time.probe_diagonal_calibration --source "$diagonal_results/self_horizon_seed20261211/lm1b/n128/features/manifest.json" --pilot "$diagonal_results/diagonal_rollout_physical1024_seed20261211/lm1b" --out "$diagonal_results/diagonal_calibration_seed20261211/lm1b/n128"
