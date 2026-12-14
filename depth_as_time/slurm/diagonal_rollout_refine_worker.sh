#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
diagonal_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/diagonal_refine_sources_v2
cd "$diagonal_sources"
export PYTHONPATH="$diagonal_sources"
python -m unittest depth_as_time.tests.test_diagonal_pilot depth_as_time.tests.test_diagonal_convergence -q
diagonal_results=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
python -m depth_as_time.probe_diagonal_rollout \
 --steps 64,128,256 \
 --reference64 "$diagonal_results/diagonal_rollout_pilot_seed20261211" \
 --cache "$diagonal_results/self_horizon_seed20261211" \
 --out "$diagonal_results/diagonal_rollout_refine_seed20261211"
