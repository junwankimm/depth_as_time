#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/depth_as_time${PYTHONPATH:+:$PYTHONPATH}"
study_root=depth_as_time/results/loop_continuation_20261106
study_eval="$study_root/confirmation_seed202611091"
python -m depth_as_time.evaluate_loop_continuation --runs "$study_root" --out "$study_eval" --include-fast --seed 202611091
python -m depth_as_time.audit_generation_quality --evaluation "$study_eval/evaluation.json" --text-protocol source_clean --out "$study_eval/quality.json"
python -m depth_as_time.summarize_loop_continuation --run "$study_eval"
