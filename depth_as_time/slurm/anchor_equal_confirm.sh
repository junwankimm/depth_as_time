#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/mechanism_audit
python depth_as_time/eval_component_share.py --run "$root/share_confirm_seed1" \
    --variants anchor6,anchor7 --n 256 --seed 20261111 --quality --out "$root/anchor_own_seed1_quality_10000.json"
python -m depth_as_time.component_share --variants anchor6,anchor7 --anchor-init shared \
    --steps 3000 --seed 1 --checkpoint-every 500 --log-every 1000 --out "$root/share_equal_seed1"
python depth_as_time/eval_component_share.py --run "$root/share_equal_seed1" \
    --variants anchor6,anchor7 --n 256 --seed 20261111 --quality --out "$root/anchor_equal_seed1_quality_3000.json"
python -m depth_as_time.component_share --variants anchor6,anchor7 --anchor-init shared \
    --steps 10000 --seed 1 --checkpoint-every 1000 --log-every 1000 --resume --out "$root/share_equal_seed1"
python depth_as_time/eval_component_share.py --run "$root/share_equal_seed1" \
    --variants anchor6,anchor7 --n 256 --seed 20261111 --quality --out "$root/anchor_equal_seed1_quality_10000.json"
