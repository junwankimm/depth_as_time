#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
for step in 3000 10000; do
 python -m depth_as_time.native_attention_neighbor evaluate --run "$root/native_attention_neighbor_seed1" --variant mlp_anchor7 --checkpoint-name "checkpoint_step${step}.pt" --n 256 --reference "$root/quality_seed1_10000.json" --out "$root/native_attention_neighbor_seed1_${step}.json"
 python -m depth_as_time.bundle_native_attention_neighbor --step "$step"
 PYTHONPATH=.:depth_as_time python -m depth_as_time.audit_generation_quality --evaluation "$root/native_attention_neighbor_matched_${step}.json" --text-protocol source_clean --out "$root/native_attention_neighbor_matched_${step}_clean_audit.json"
done
