#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python -m depth_as_time.phase_share evaluate --run "$root/phase_lm_seed0" --variant phase6 --checkpoint-name checkpoint_step10000.pt --n 256 --quality --reference depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_10000.json --out "$root/phase_lm_seed0_10000.json"
python -m depth_as_time.phase_share evaluate --run "$root/phase_owt_seed0" --variant phase4 --checkpoint-name checkpoint_step10000.pt --n 256 --quality --reference "$root/owt_quality_seed0_10000.json" --out "$root/phase_owt_seed0_10000.json"
python -m depth_as_time.bundle_phase_quality
for domain in lm owt; do
 python depth_as_time/audit_generation_quality.py --evaluation "$root/phase_${domain}_10000_matched_quality.json" --out "$root/phase_${domain}_10000_matched_quality_audit.json"
 python depth_as_time/audit_generation_quality.py --evaluation "$root/phase_${domain}_10000_matched_quality.json" --text-protocol source_clean --out "$root/phase_${domain}_10000_matched_quality_clean_audit.json"
done
