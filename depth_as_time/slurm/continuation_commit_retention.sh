#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python depth_as_time/probe_fidelity_commit.py --teacher FMLM-B-LM1B --n 1024 --batch-size 8 \
    --seed 20261117 --reference "$root/quality_seed1_30000_anchor6.npz" \
    --out "$root/commit_lm1b_seed20261117.npz"
python depth_as_time/probe_fidelity_commit.py --teacher FMLM-B-OWT --n 256 --batch-size 2 \
    --seed 20261117 --reference "$root/owt_quality_seed0_3000_anchor4.npz" \
    --out "$root/commit_owt_seed20261117.npz"
for step in 10000 30000; do
    python -m depth_as_time.summarize_commit_retention \
        --covariates "$root/commit_lm1b_seed20261117.npz" \
        --first "$root/quality_seed1_${step}_anchor6.npz" --second "$root/quality_seed1_${step}_anchor7.npz" \
        --frequency-reference depth_as_time/results/mechanism_audit/share_pilot_seed0/all/initial.npz \
        --transition 7 --special-ids 0,100,101,102,103 --out "$root/commit_joint_lm1b_seed1_${step}_n1024.json"
done
python -m depth_as_time.summarize_commit_retention --covariates "$root/commit_owt_seed20261117.npz" \
    --first "$root/owt_quality_seed0_3000_anchor4.npz" --second "$root/owt_quality_seed0_3000_anchor5.npz" \
    --frequency-reference "$root/owt_pilot_seed0/anchor3/initial.npz" \
    --transition 5 --special-ids 50256 --out "$root/commit_joint_owt_seed0_3000.json"
