#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
run=depth_as_time/results/mechanism_audit/share_confirm_seed1
python depth_as_time/eval_component_share.py --run "$run" --variants anchor6,anchor7 \
    --checkpoint-name checkpoint_step30000.pt --n 1024 --seed 20261117 --quality \
    --out "$root/quality_seed1_30000.json"
python depth_as_time/eval_component_share.py --run "$run" --variants anchor6,anchor7 \
    --checkpoint-name checkpoint_step10000.pt --n 1024 --seed 20261117 --quality \
    --out "$root/quality_seed1_10000.json"
python depth_as_time/audit_generation_quality.py --evaluation "$root/quality_seed1_30000.json" \
    --out "$root/quality_seed1_30000_audit.json"
python depth_as_time/audit_generation_quality.py --evaluation "$root/quality_seed1_10000.json" \
    --out "$root/quality_seed1_10000_audit.json"
python depth_as_time/audit_generation_quality.py --evaluation "$root/quality_seed1_30000.json" \
    --text-protocol source_clean --out "$root/quality_seed1_30000_clean_audit.json"
python depth_as_time/audit_generation_quality.py --evaluation "$root/quality_seed1_10000.json" \
    --text-protocol source_clean --out "$root/quality_seed1_10000_clean_audit.json"
