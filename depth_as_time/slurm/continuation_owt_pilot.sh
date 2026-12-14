#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
run="$root/owt_pilot_seed0"
python -m depth_as_time.component_share --teacher FMLM-B-OWT --variants anchor3,anchor4,anchor5 \
    --donor 3 --steps 3000 --batch-size 2 --eval-batch-size 2 --eval-n 64 \
    --seed 0 --checkpoint-every 500 --log-every 500 --out "$run"
python depth_as_time/eval_component_share.py --run "$run" --variants anchor3,anchor4,anchor5 \
    --n 256 --batch-size 2 --seed 20261117 --quality --out "$root/owt_quality_seed0_3000.json"
python depth_as_time/audit_generation_quality.py --evaluation "$root/owt_quality_seed0_3000.json" \
    --out "$root/owt_quality_seed0_3000_audit.json"
