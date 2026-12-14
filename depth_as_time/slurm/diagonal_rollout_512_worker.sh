#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
diagonal_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/diagonal_512_sources_v4
cd "$diagonal_sources"
export PYTHONPATH="$diagonal_sources"
python -m unittest depth_as_time.tests.test_diagonal_pilot depth_as_time.tests.test_diagonal_convergence depth_as_time.tests.test_physical_union_grid depth_as_time.tests.test_diagonal_repeat -q
diagonal_results=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
python -m depth_as_time.probe_diagonal_rollout \
 --steps 256,512 --grid physical_union --families self_diagonal \
 --reference-output "$diagonal_results/diagonal_rollout_physical_seed20261211" --reference-step 256 \
 --cache "$diagonal_results/self_horizon_seed20261211" \
 --out "$diagonal_results/diagonal_rollout_physical512_seed20261211"
