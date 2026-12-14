#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/depth_as_time${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study_root=depth_as_time/results/loop_continuation_20261106
python "$study_root/feature_evaluator.py" --evaluations "$study_root/confirmation_seed202611091/evaluation.json" --calibration depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json --out "$study_root/features_fresh" --bootstrap 1000
python -m depth_as_time.probe_real_reference --reference depth_as_time/results/continuation_20261103/lm1b_real_reference/reference_tokens.npz --preservation "$study_root/features_fresh/summary.json" --out "$study_root/real_reference_fresh"
