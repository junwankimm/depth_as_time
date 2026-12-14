#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
for dataset in lm1b owt; do
    if [ "$dataset" = lm1b ]; then
        teacher=FMLM-B-LM1B; donor=5; batch=8; eval_n=128; quality_seed=20261111
    else
        teacher=FMLM-B-OWT; donor=3; batch=2; eval_n=64; quality_seed=20261117
    fi
    run="$root/${dataset}_damage_anchor0_seed0"
    python depth_as_time/slurm/continuation_damage_anchor0.py --teacher "$teacher" --variants anchor0 \
        --donor "$donor" --anchor-init own --steps 10000 --batch-size "$batch" \
        --eval-n "$eval_n" --eval-batch-size "$batch" --seed 0 --lr 0.0001 \
        --lam 1 --hidden-weight 1 --checkpoint-every 1000 --log-every 1000 --out "$run" --resume
    python depth_as_time/eval_component_share.py --run "$run" --variants anchor0 --n 256 \
        --batch-size "$batch" --seed "$quality_seed" --quality \
        --out "$root/${dataset}_damage_anchor0_seed0_10000.json"
done
