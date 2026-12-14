#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
case "$1" in
    lm1b)
        teacher=FMLM-B-LM1B; donor=5; batch=8; eval_n=128; evaluation_seed=20261111 ;;
    owt)
        teacher=FMLM-B-OWT; donor=3; batch=2; eval_n=64; evaluation_seed=20261117 ;;
    *) exit 2 ;;
esac
run="$root/${1}_terminal_seed0"
python -m depth_as_time.component_share --teacher "$teacher" --variants anchor11 --donor "$donor" \
    --steps 3000 --batch-size "$batch" --eval-batch-size "$batch" --eval-n "$eval_n" \
    --seed 0 --checkpoint-every 500 --log-every 500 --out "$run"
python depth_as_time/eval_component_share.py --run "$run" --variants anchor11 --n 256 \
    --batch-size "$batch" --seed "$evaluation_seed" --quality \
    --out "$root/${1}_terminal_seed0_3000.json"
