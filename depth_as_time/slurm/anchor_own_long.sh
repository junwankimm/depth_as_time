#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/mechanism_audit
python -m depth_as_time.component_share --variants all,anchor5,anchor6,anchor7 \
    --steps 10000 --seed 0 --checkpoint-every 1000 --log-every 1000 --resume --out "$root/share_pilot_seed0"
python depth_as_time/eval_component_share.py --run "$root/share_pilot_seed0" \
    --variants all,anchor5,anchor6,anchor7 --n 256 --seed 20261111 --quality --out "$root/anchor_own_seed0_quality_10000.json"
