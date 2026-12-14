#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:depth_as_time
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
fresh_dir=depth_as_time/results/continuation_20261103/fresh_allocation_confirm_seed20270111
python "$fresh_dir/run.py" parity
python -m depth_as_time.eval_component_share --run depth_as_time/results/continuation_20261103/attention_capacity_seed1 --variants attention_only --checkpoint-name checkpoint_step30000.pt --n 1024 --batch-size 8 --seed 20270111 --out "$fresh_dir/attention.json"
python "$fresh_dir/run.py" fresh_native
python "$fresh_dir/run.py" bundle
python -m depth_as_time.audit_generation_quality --evaluation "$fresh_dir/matched.json" --text-protocol source_clean --out "$fresh_dir/clean_audit.json"
python "$fresh_dir/run.py" caches
python "$fresh_dir/feature_evaluator.py" --evaluations "$fresh_dir/attention.json" "$fresh_dir/native.json" --calibration depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json --out "$fresh_dir/features" --bootstrap 1000
python -m depth_as_time.probe_real_reference --reference depth_as_time/results/continuation_20261103/lm1b_real_reference/reference_tokens.npz --preservation "$fresh_dir/features/summary.json" --out "$fresh_dir/real_reference"
python "$fresh_dir/run.py" finish
