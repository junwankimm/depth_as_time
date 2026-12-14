#!/usr/bin/env bash
set -euo pipefail
python -m unittest discover -s depth_as_time/tests -p test_component_share.py -v
python -m depth_as_time.component_share --variants all,anchor5,anchor6,anchor7 \
    --steps 3 --batch-size 2 --eval-n 5 --eval-batch-size 2 \
    --out depth_as_time/results/mechanism_audit/share_smoke_fixed_seed0 --log-every 1
