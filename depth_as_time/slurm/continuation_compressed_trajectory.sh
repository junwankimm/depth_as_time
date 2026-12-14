#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python -m unittest depth_as_time.tests.test_compressed_trajectory
python -m depth_as_time.probe_compressed_trajectory \
 --run depth_as_time/results/mechanism_audit/share_confirm_seed1 --evaluations-root "$root" \
 --covariates "$root/commit_lm1b_seed20261117.npz" --steps 10000 --n 8 --batch-size 8 --seed 20261117 \
 --out "$root/compressed_trajectory_smoke_n8"
python -m depth_as_time.probe_compressed_trajectory \
 --run depth_as_time/results/mechanism_audit/share_confirm_seed1 --evaluations-root "$root" \
 --covariates "$root/commit_lm1b_seed20261117.npz" --steps 10000,30000,60000,100000 --n 1024 --batch-size 8 --seed 20261117 \
 --out "$root/compressed_trajectory_seed1"
