#!/usr/bin/env bash
# Native-attention MLP sharing on LM1B (Sec. 5 text: keeping the nominated block's own MLP
# instead of its successor's raises agreement from 59.68% to 72.12% at 10k updates).
#   GPU0 native_attention_share     (private MLP 6, seed 1; 3k updates, then resumed to 10k)
#   GPU1 native_attention_neighbor  (private MLP 7, seed 1; 10k updates)
# Both are evaluated with eval_component_share.py on 1,024 fresh inputs (seed 20261117).
#   sbatch depth_as_time/slurm/native_attention.sbatch
#SBATCH --job-name=native-attention
#SBATCH --partition=beta_test
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
source depth_as_time/slurm/env.sh
if [[ ${1:-} == "" ]]; then
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"
    srun --ntasks=1 --gres=gpu:2 "${FLM_CONTAINER_ARGS[@]}" \
        bash depth_as_time/slurm/native_attention.sbatch launch
    echo "end=$(date -Is)"; exit
fi
activate_flm
read_visible_gpus 2
ROOT="$FLM_OUT_DIR/mlp_sharing"
mkdir -p "$ROOT"
PKG=depth_as_time.experiments.sharing.mlp_only
evaluate() {  # run variant out
    python -m "$PKG.eval_component_share" --run "$1" --variants "$2" \
        --checkpoint-name checkpoint_step10000.pt --n 1024 --batch-size 8 --seed 20261117 --out "$3"
}
own() {
    local run="$ROOT/native_attention_seed1"
    [[ -f $ROOT/native_attention_seed1_10000_n1024.json ]] && return
    [[ -d $run ]] || python -m "$PKG.native_attention_share" train --teacher FMLM-B-LM1B --steps 3000 \
        --seed 1 --checkpoint-every 1000 --log-every 500 --out "$run"
    python -m "$PKG.native_attention_share" train --teacher FMLM-B-LM1B --steps 10000 --seed 1 \
        --resume --checkpoint-every 1000 --log-every 500 --out "$run"
    evaluate "$run" mlp_anchor6 "$ROOT/native_attention_seed1_10000_n1024.json"
}
neighbor() {
    local run="$ROOT/native_attention_neighbor_seed1"
    [[ -f $ROOT/native_attention_neighbor_seed1_10000_n1024.json ]] && return
    local resume=(); [[ -d $run ]] && resume=(--resume)
    python -m "$PKG.native_attention_neighbor" train --teacher FMLM-B-LM1B --steps 10000 --seed 1 \
        --checkpoint-every 1000 --log-every 1000 "${resume[@]}" --out "$run"
    evaluate "$run" mlp_anchor7 "$ROOT/native_attention_neighbor_seed1_10000_n1024.json"
}
pids=()
CUDA_VISIBLE_DEVICES=${FLM_GPUS[0]} own > "$FLM_LOG_DIR/native_attention_own.log" 2>&1 & pids+=("$!")
CUDA_VISIBLE_DEVICES=${FLM_GPUS[1]} neighbor > "$FLM_LOG_DIR/native_attention_neighbor.log" 2>&1 & pids+=("$!")
wait_for_workers "${pids[@]}"
