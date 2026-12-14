#!/usr/bin/env bash
set -euo pipefail
python /ddn/scratch/nyu/awg4562/flm/depth_as_time/results/mechanism_audit/gaussian_input_sources_v1/depth_as_time/tests/test_gaussian_input.py
python /ddn/scratch/nyu/awg4562/flm/depth_as_time/results/mechanism_audit/gaussian_input_sources_v1/depth_as_time/probe_gaussian_input.py --anchor-checkpoint /ddn/scratch/nyu/awg4562/flm/depth_as_time/results/mechanism_audit/gaussian_input_sources_v1/anchor6_step30000.pt --out /ddn/scratch/nyu/awg4562/flm/depth_as_time/results/mechanism_audit/gaussian_input_pilot_seed20261119 --n 256 --batch-size 8 --seed 20261119 --nullspace-check
