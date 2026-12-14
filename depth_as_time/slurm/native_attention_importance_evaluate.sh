#!/usr/bin/env bash
set -euo pipefail
root=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
for step in 3000 10000; do
 python -m depth_as_time.native_attention_importance evaluate --run "$root/native_attention_importance_seed1" --variant mlp_anchor0 --checkpoint-name "checkpoint_step${step}.pt" --n 256 --reference "$root/native_attention_reference_seed1_${step}.json" --out "$root/native_attention_importance_seed1_${step}.json"
 python -m depth_as_time.bundle_native_attention_importance --step "$step" --root "$root"
 PYTHONPATH=.:depth_as_time python -m depth_as_time.audit_generation_quality --evaluation "$root/native_attention_importance_matched_${step}.json" --text-protocol source_clean --out "$root/native_attention_importance_matched_${step}_clean_audit.json"
 python -m depth_as_time.summarize_commit_retention --covariates "$root/native_attention_importance_covariates_n256.npz" --first "$root/native_attention_importance_matched_${step}_mlp_anchor6.npz" --second "$root/native_attention_importance_matched_${step}_mlp_anchor0.npz" --frequency-reference /ddn/scratch/nyu/awg4562/flm/depth_as_time/results/mechanism_audit/share_pilot_seed0/all/initial.npz --transition 7 --special-ids 0,100,101,102,103 --out "$root/native_attention_importance_retention_${step}.json"
done
