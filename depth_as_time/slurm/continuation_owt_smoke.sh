#!/usr/bin/env bash
set -euo pipefail
python -m unittest discover -s depth_as_time/tests -v
python -m depth_as_time.component_share --teacher FMLM-B-OWT --variants anchor3,anchor4,anchor5 \
    --donor 3 --steps 20 --batch-size 2 --eval-batch-size 2 --eval-n 16 \
    --log-every 5 --out depth_as_time/results/continuation_20261103/owt_smoke
