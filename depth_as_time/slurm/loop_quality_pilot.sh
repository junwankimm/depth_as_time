#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/depth_as_time${PYTHONPATH:+:$PYTHONPATH}"
pilot_out=depth_as_time/results/loop_quality_20261106/pilot_v1
python -m depth_as_time.loop_quality --mode run --out "$pilot_out"
python -m depth_as_time.audit_generation_quality --evaluation "$pilot_out/evaluation.json" --text-protocol source_clean --out "$pilot_out/quality.json"
python -m depth_as_time.summarize_loop_quality --run "$pilot_out"
