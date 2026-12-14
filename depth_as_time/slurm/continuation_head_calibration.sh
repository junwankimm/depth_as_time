#!/usr/bin/env bash
set -euo pipefail
python -m unittest depth_as_time.tests.test_head_calibration -v
root=depth_as_time/results/continuation_20261103
python -m depth_as_time.calibrate_component_head \
    --base-run depth_as_time/results/mechanism_audit/share_confirm_seed1 \
    --steps 5000 --out "$root/head_calibration_seed913"
python depth_as_time/audit_generation_quality.py \
    --evaluation "$root/head_calibration_seed913/quality_head_step5000.json" \
    --out "$root/head_calibration_seed913/quality_head_step5000_audit.json"
python depth_as_time/audit_generation_quality.py \
    --evaluation "$root/head_calibration_seed913/quality_head_step5000.json" --text-protocol source_clean \
    --out "$root/head_calibration_seed913/quality_head_step5000_clean_audit.json"
