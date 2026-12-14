#!/usr/bin/env bash
set -euo pipefail
python -m unittest depth_as_time.tests.test_psd_fork_resume
python depth_as_time/toy/train_psd_quality_fork.py --parent depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_seed0 --out depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_psd_quality_seed20261207 --seed 20261207 --steps 10000 --checkpoint-every 1000
