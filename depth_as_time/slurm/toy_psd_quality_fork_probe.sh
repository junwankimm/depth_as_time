#!/usr/bin/env bash
set -euo pipefail
python depth_as_time/toy/check_psd_fork_pair.py --run depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_psd_quality_seed20261207 --parent depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_seed0
python depth_as_time/toy/probe_matched_components.py --checkpoint-dirs depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_psd_quality_seed20261207 --expected-cells 2 --n-calibration 512 --n-samples 256 --batch-size 128 --out depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_psd_quality_components
python depth_as_time/toy/probe_gaussian_maps.py --checkpoint-dir depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_psd_quality_seed20261207 --out depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_psd_quality_maps
