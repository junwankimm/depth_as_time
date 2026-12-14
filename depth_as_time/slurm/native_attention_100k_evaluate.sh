#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:depth_as_time
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=depth_as_time/results/continuation_20261103
fresh_dir="$root/native_attention_100k_fresh_seed20270111"
old_fresh="$root/fresh_allocation_confirm_seed20270111"
python -m depth_as_time.native_attention_share evaluate --run "$root/native_attention_seed1" --variant mlp_anchor6 --checkpoint-name checkpoint_step100000.pt --n 1024 --reference "$root/quality_seed1_30000.json" --out "$root/native_attention_seed1_100000_n1024.json"
python -m depth_as_time.audit_generation_quality --evaluation "$root/native_attention_seed1_100000_n1024.json" --text-protocol source_clean --out "$root/native_attention_seed1_100000_n1024_clean_audit.json"
python -m depth_as_time.run_native_attention_100k_fresh parity
python -m depth_as_time.run_native_attention_100k_fresh generate
python -m depth_as_time.audit_generation_quality --evaluation "$fresh_dir/native100k.json" --text-protocol source_clean --out "$fresh_dir/clean_audit100k.json"
python -m depth_as_time.run_native_attention_100k_fresh caches
python -m depth_as_time.probe_generation_distribution --evaluations "$root/native_attention_seed1_30000_n1024.json" "$root/native_attention_seed1_60000_n1024.json" "$root/native_attention_seed1_100000_n1024.json" --calibration depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json --out "$root/native_attention_100000_features" --bootstrap 1000
python -m depth_as_time.probe_real_reference --reference "$root/lm1b_real_reference/reference_tokens.npz" --preservation "$root/native_attention_100000_features/summary.json" --out "$root/native_attention_100000_real_reference"
python "$old_fresh/feature_evaluator.py" --evaluations "$old_fresh/native.json" "$fresh_dir/native100k.json" --calibration depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json --out "$fresh_dir/features" --bootstrap 1000
python -m depth_as_time.probe_real_reference --reference "$root/lm1b_real_reference/reference_tokens.npz" --preservation "$fresh_dir/features/summary.json" --out "$fresh_dir/real_reference"
python -m depth_as_time.run_native_attention_100k_fresh finish
