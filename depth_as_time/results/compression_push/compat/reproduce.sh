#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
  echo "Usage: bash reproduce.sh NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi
out=$1
mkdir "$out"
src=$(cd "$(dirname "$0")/../../.." && pwd)
scratch=/ddn/scratch/nyu/awg4562
weights="$scratch/models/flm"
cpu_python="$scratch/envs/i1check/bin/python"
analysis="$scratch/tools/analysislib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 BLIS_NUM_THREADS=1
cpus=$(python -c 'import os;print(",".join(map(str,sorted(os.sched_getaffinity(0))[:2])))')
compute=(taskset -c "$cpus" "$cpu_python")
PYTHONPATH="$analysis" python "$src/analyze_mlp_donor_compatibility.py" --model-root "$weights" --out "$out/donor_rankings.json"
PYTHONPATH="$analysis" python "$src/validate_donor_rankings_cpu.py" --rankings "$out/donor_rankings.json" --out "$out/withheld_donor.json"
for dataset in LM1B OWT; do
  joint=8
  eval_n=16
  fit_n=8
  controls_n=24
  confirmation_n=64
  method=affine
  if [[ "$dataset" == OWT ]]; then
    joint=4
    eval_n=4
    fit_n=4
    controls_n=6
    confirmation_n=16
    method=raw
  fi
  common=(--model-root "$weights" --dataset "$dataset")
  tag=${dataset,,}
  "${compute[@]}" "$src/eval_joint_mlp_donors_cpu.py" "${common[@]}" --rankings "$out/donor_rankings.json" --n "$joint" --out "$out/joint_$tag.json"
  "${compute[@]}" "$src/calibrate_mlp_codebook_cpu.py" "${common[@]}" --n "$eval_n" --n-cal "$fit_n" --banks 4 8 --out "$out/codebook_$tag.json"
  repair=(--n-cal "$fit_n" --codebook "$out/codebook_$tag.json")
  "${compute[@]}" "$src/repair_mlp_donors_cpu.py" "${common[@]}" "${repair[@]}" --n "$eval_n" --out "$out/repair_$tag.json"
  "${compute[@]}" "$src/repair_mlp_donors_cpu.py" "${common[@]}" "${repair[@]}" --n "$controls_n" --additional-controls --out "$out/controls_$tag.json"
  "${compute[@]}" "$src/confirm_scalar_mlp_cpu.py" --model-root "$weights" --controls "$out/controls_$tag.json" --n "$confirmation_n" --out "$out/confirm_$tag.json"
  "${compute[@]}" "$src/export_mlp_codebook_cpu.py" "${common[@]}" --method "$method" --repair "$out/repair_$tag.json" --out "$out/folded_k8_$tag.json"
  if [[ "$dataset" == LM1B ]]; then
    "${compute[@]}" "$src/confirm_scalar_mlp_cpu.py" --model-root "$weights" --controls "$out/controls_$tag.json" --n 32 --out "$out/quality_subset_$tag.json" --save-tokens "$out/quality_lm1b_tokens.npz"
    "${compute[@]}" "$src/score_mlp_codebook_lm1b.py" --tokens "$out/quality_lm1b_tokens.npz" --confirmed "$out/confirm_$tag.json" --out "$out/quality_$tag.json"
  fi
  "${compute[@]}" "$src/export_mlp_codebook_cpu.py" "${common[@]}" --method scalar_affine --repair "$out/controls_$tag.json" --out "$out/folded_k8_scalar_$tag.json"
done
PYTHONPATH="$analysis" python "$src/summarize_mlp_compatibility.py" "$out"
