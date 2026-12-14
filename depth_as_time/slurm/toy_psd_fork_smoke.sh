#!/usr/bin/env bash
set -euo pipefail
parent=depth_as_time/results/mechanism_audit/continuation_20261103/toy_physical_seed0
split=depth_as_time/results/mechanism_audit/continuation_20261103/toy_psd_fork_smoke_split
full=depth_as_time/results/mechanism_audit/continuation_20261103/toy_psd_fork_smoke_full
python -m unittest depth_as_time.tests.test_psd_fork_resume
python depth_as_time/toy/train_psd_quality_fork.py --parent "$parent" --out "$split" --steps 20 --checkpoint-every 10 --couplings joint --stop-after-step 10
python depth_as_time/toy/train_psd_quality_fork.py --parent "$parent" --out "$split" --steps 20 --checkpoint-every 10 --couplings joint --resume
python depth_as_time/toy/train_psd_quality_fork.py --parent "$parent" --out "$full" --steps 20 --checkpoint-every 10 --couplings joint
python depth_as_time/toy/check_psd_fork_smoke.py --split "$split" --full "$full" --parent "$parent"
