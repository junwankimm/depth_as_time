#!/usr/bin/env bash
set -euo pipefail
python -m unittest discover -s depth_as_time/tests -v
root=depth_as_time/results/mechanism_audit
python -m depth_as_time.component_share --variants anchor7 --anchor-source 6 \
    --steps 3000 --seed 0 --checkpoint-every 500 --log-every 500 --out "$root/share_source6_slot7_seed0"
python -m depth_as_time.component_share --variants anchor6 --anchor-source 7 \
    --steps 3000 --seed 0 --checkpoint-every 500 --log-every 500 --out "$root/share_source7_slot6_seed0"
python depth_as_time/eval_component_share.py --run "$root/share_source6_slot7_seed0" \
    --variants anchor7 --n 256 --seed 20261111 --quality --out "$root/anchor_source6_slot7_quality_3000.json"
python depth_as_time/eval_component_share.py --run "$root/share_source7_slot6_seed0" \
    --variants anchor6 --n 256 --seed 20261111 --quality --out "$root/anchor_source7_slot6_quality_3000.json"
python depth_as_time/eval_component_share.py --run "$root/share_pilot_seed0" \
    --variants anchor6,anchor7 --n 256 --seed 20261111 --quality --out "$root/anchor_own_seed0_quality_3000.json"
python depth_as_time/eval_component_share.py --run "$root/share_equal_seed0" \
    --variants anchor5,anchor6,anchor7 --n 256 --seed 20261111 --quality --out "$root/anchor_equal_seed0_quality_3000.json"
