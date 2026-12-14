#!/usr/bin/env bash
set -euo pipefail
out=depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_smoke
maps=depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_smoke_maps
python -m unittest discover -s depth_as_time/tests
python depth_as_time/toy/train_matched_mse.py --time-coordinate physical --flm-steps 100 --fmlm-steps 100 --n-probe 32 --max-new-cells 1 --out "$out"
python depth_as_time/toy/train_matched_mse.py --time-coordinate physical --flm-steps 100 --fmlm-steps 100 --n-probe 32 --resume --out "$out"
python depth_as_time/toy/probe_gaussian_maps.py --checkpoint-dir "$out" --out "$maps" --n-samples 16
python depth_as_time/toy/check_physical_smoke.py --run "$out" --maps "$maps" --original depth_as_time/results/mechanism_audit/continuation_20261103/toy_matched_mse_seed0
