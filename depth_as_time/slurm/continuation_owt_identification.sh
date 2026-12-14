#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python -m depth_as_time.component_share --teacher FMLM-B-OWT --variants anchor3,anchor4,anchor5 \
    --donor 3 --steps 10000 --batch-size 2 --eval-batch-size 2 --eval-n 64 \
    --seed 0 --checkpoint-every 1000 --log-every 1000 --resume --out "$root/owt_pilot_seed0"
python depth_as_time/eval_component_share.py --run "$root/owt_pilot_seed0" --variants anchor3,anchor4,anchor5 \
    --n 256 --batch-size 2 --seed 20261117 --quality --out "$root/owt_quality_seed0_10000.json"
python depth_as_time/audit_generation_quality.py --evaluation "$root/owt_quality_seed0_10000.json" \
    --out "$root/owt_quality_seed0_10000_audit.json"
python -m depth_as_time.component_share --teacher FMLM-B-OWT --variants anchor5 --anchor-source 4 \
    --donor 3 --steps 3000 --batch-size 2 --eval-batch-size 2 --eval-n 64 \
    --seed 0 --checkpoint-every 1000 --log-every 1000 --out "$root/owt_source4_slot5_seed0"
python -m depth_as_time.component_share --teacher FMLM-B-OWT --variants anchor4 --anchor-source 5 \
    --donor 3 --steps 3000 --batch-size 2 --eval-batch-size 2 --eval-n 64 \
    --seed 0 --checkpoint-every 1000 --log-every 1000 --out "$root/owt_source5_slot4_seed0"
python -m depth_as_time.component_share --teacher FMLM-B-OWT --variants anchor4,anchor5 --anchor-init shared \
    --donor 3 --steps 3000 --batch-size 2 --eval-batch-size 2 --eval-n 64 \
    --seed 0 --checkpoint-every 1000 --log-every 1000 --out "$root/owt_equal_seed0"
python depth_as_time/eval_component_share.py --run "$root/owt_source4_slot5_seed0" --variants anchor5 \
    --n 256 --batch-size 2 --seed 20261117 --out "$root/owt_source4_slot5_seed0_3000.json"
python depth_as_time/eval_component_share.py --run "$root/owt_source5_slot4_seed0" --variants anchor4 \
    --n 256 --batch-size 2 --seed 20261117 --out "$root/owt_source5_slot4_seed0_3000.json"
python depth_as_time/eval_component_share.py --run "$root/owt_equal_seed0" --variants anchor4,anchor5 \
    --n 256 --batch-size 2 --seed 20261117 --out "$root/owt_equal_seed0_3000.json"
