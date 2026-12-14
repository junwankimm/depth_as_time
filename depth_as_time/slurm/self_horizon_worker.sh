#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
horizon_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/self_horizon_sources_v1
cd "$horizon_sources"
export PYTHONPATH="$horizon_sources"
python -m unittest depth_as_time.tests.test_self_horizon depth_as_time.tests.test_time_calibration -q
horizon_result=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/self_horizon_seed20261211/"${1:?model required}"
python -m depth_as_time.probe_self_horizon --model "$1" --n 2 --collect-only --out "$horizon_result/smoke"
python -m depth_as_time.probe_self_horizon --model "$1" --n 128 --out "$horizon_result/n128"
