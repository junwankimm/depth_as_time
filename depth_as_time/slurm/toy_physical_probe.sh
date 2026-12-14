#!/usr/bin/env bash
set -euo pipefail
python depth_as_time/toy/probe_matched_components.py --checkpoint-dirs depth_as_time/results/mechanism_audit/continuation_20261103/toy_matched_ce_seed0 depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_seed0 --n-calibration 512 --n-samples 256 --batch-size 128 --out depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_components_seed0
python depth_as_time/toy/probe_gaussian_maps.py --checkpoint-dir depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_seed0 --out depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_maps_seed0
