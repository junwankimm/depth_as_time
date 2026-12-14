#!/usr/bin/env bash
set -euo pipefail
base=depth_as_time/results/mechanism_audit
out=depth_as_time/results/continuation_20261103
python -m depth_as_time.component_share --variants anchor7 --anchor-source 6 \
    --steps 10000 --seed 0 --resume --checkpoint-every 1000 --log-every 1000 \
    --out "$base/share_source6_slot7_seed0"
python -m depth_as_time.component_share --variants anchor6 --anchor-source 7 \
    --steps 10000 --seed 0 --resume --checkpoint-every 1000 --log-every 1000 \
    --out "$base/share_source7_slot6_seed0"
python depth_as_time/eval_component_share.py --run "$base/share_source6_slot7_seed0" \
    --variants anchor7 --n 256 --seed 20261111 --out "$out/source6_slot7_seed0_10000.json"
python depth_as_time/eval_component_share.py --run "$base/share_source7_slot6_seed0" \
    --variants anchor6 --n 256 --seed 20261111 --out "$out/source7_slot6_seed0_10000.json"
