#!/usr/bin/env bash
# MLP-only sharing factorial: MLP source x position (component_share.py + eval_component_share.py).
# Usage: sbatch depth_as_time/slurm/mlp_factorial.sbatch lm1b|owt
# lm1b: own-anchor run (slots 6/7) and the two anchor transplants, 10k updates each, evaluated
#       with seed 20261111, then summarized into $FLM_OUT_DIR/mlp_factorial/lm1b/factorial_10000_summary.json.
# owt:  own-anchor run (slots 3/4/5, donor 3) evaluated at 3k and 10k, the two transplants and the
#       equal-init control at 3k, evaluated with seed 20261117, then summarized.
# Each chain reproduces the staged schedule of the original runs (train, evaluate, resume).
# Resumable: resubmit with the same dataset; stages whose output JSON exists are skipped and
# interrupted runs continue from last.pt (component_share restores the data generator state).
#SBATCH --job-name=mlp-factorial
#SBATCH --partition=beta
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --no-requeue
set -euo pipefail
source depth_as_time/slurm/env.sh
DATASET=${1:?dataset lm1b or owt}
if [[ ${2:-} == "" ]]; then
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} dataset=${DATASET} node=$(hostname) start=$(date -Is)"
    srun --ntasks=1 --gres=gpu:4 "${FLM_CONTAINER_ARGS[@]}" \
        bash depth_as_time/slurm/mlp_factorial.sbatch "${DATASET}" launch
    echo "end=$(date -Is)"; exit
fi
activate_flm
read_visible_gpus 4
ROOT="$FLM_OUT_DIR/mlp_factorial/$DATASET"
mkdir -p "$ROOT"
PKG=depth_as_time.experiments.sharing.mlp_only

train() {  # run_dir args...  (adds --resume when the run already exists)
    local run=$1; shift
    local resume=(); [[ -d $run ]] && resume=(--resume)
    python -m "$PKG.component_share" "$@" "${resume[@]}" --out "$run"
}
evaluate() { python -m "$PKG.eval_component_share" "$@"; }

if [[ $DATASET == lm1b ]]; then
    own() {
        train "$ROOT/share_pilot_seed0" --variants all,anchor5,anchor6,anchor7 \
            --steps 10000 --seed 0 --checkpoint-every 1000 --log-every 1000
        evaluate --run "$ROOT/share_pilot_seed0" --variants all,anchor5,anchor6,anchor7 \
            --n 256 --seed 20261111 --quality --out "$ROOT/anchor_own_seed0_quality_10000.json"
    }
    transplant() {  # source slot
        local run="$ROOT/share_source$1_slot$2_seed0"
        [[ -f $ROOT/source$1_slot$2_seed0_10000.json ]] && return
        [[ -d $run ]] || train "$run" --variants "anchor$2" --anchor-source "$1" --steps 3000 --seed 0 \
            --checkpoint-every 500 --log-every 500
        train "$run" --variants "anchor$2" --anchor-source "$1" --steps 10000 --seed 0 \
            --checkpoint-every 1000 --log-every 1000
        evaluate --run "$run" --variants "anchor$2" --n 256 --seed 20261111 \
            --out "$ROOT/source$1_slot$2_seed0_10000.json"
    }
    pids=()
    CUDA_VISIBLE_DEVICES=${FLM_GPUS[0]} own > "$FLM_LOG_DIR/mlp_lm1b_own.log" 2>&1 & pids+=("$!")
    CUDA_VISIBLE_DEVICES=${FLM_GPUS[1]} transplant 6 7 > "$FLM_LOG_DIR/mlp_lm1b_s6_slot7.log" 2>&1 & pids+=("$!")
    CUDA_VISIBLE_DEVICES=${FLM_GPUS[2]} transplant 7 6 > "$FLM_LOG_DIR/mlp_lm1b_s7_slot6.log" 2>&1 & pids+=("$!")
    wait_for_workers "${pids[@]}"
    python -m "$PKG.summarize_lm1b_factorial" --root "$ROOT" --out "$ROOT/factorial_10000_summary.json"
elif [[ $DATASET == owt ]]; then
    OWT=(--teacher FMLM-B-OWT --donor 3 --batch-size 2 --eval-batch-size 2 --eval-n 64 --seed 0)
    OWT_EVAL=(--n 256 --batch-size 2 --seed 20261117)
    own() {
        local run="$ROOT/owt_pilot_seed0"
        [[ -f $ROOT/owt_quality_seed0_10000.json ]] && return
        # component_share keeps only last.pt, so evaluate step 3000 before resuming.
        if [[ ! -f $ROOT/owt_quality_seed0_3000.json ]]; then
            train "$run" "${OWT[@]}" --variants anchor3,anchor4,anchor5 --steps 3000 \
                --checkpoint-every 500 --log-every 500
            evaluate --run "$run" --variants anchor3,anchor4,anchor5 "${OWT_EVAL[@]}" --quality \
                --out "$ROOT/owt_quality_seed0_3000.json"
        fi
        train "$run" "${OWT[@]}" --variants anchor3,anchor4,anchor5 --steps 10000 \
            --checkpoint-every 1000 --log-every 1000
        evaluate --run "$run" --variants anchor3,anchor4,anchor5 "${OWT_EVAL[@]}" --quality \
            --out "$ROOT/owt_quality_seed0_10000.json"
    }
    transplant() {  # source slot
        local run="$ROOT/owt_source$1_slot$2_seed0"
        train "$run" "${OWT[@]}" --variants "anchor$2" --anchor-source "$1" --steps 3000 \
            --checkpoint-every 1000 --log-every 1000
        evaluate --run "$run" --variants "anchor$2" "${OWT_EVAL[@]}" --out "$ROOT/owt_source$1_slot$2_seed0_3000.json"
    }
    equal() {
        local run="$ROOT/owt_equal_seed0"
        train "$run" "${OWT[@]}" --variants anchor4,anchor5 --anchor-init shared --steps 3000 \
            --checkpoint-every 1000 --log-every 1000
        evaluate --run "$run" --variants anchor4,anchor5 "${OWT_EVAL[@]}" --out "$ROOT/owt_equal_seed0_3000.json"
    }
    pids=()
    CUDA_VISIBLE_DEVICES=${FLM_GPUS[0]} own > "$FLM_LOG_DIR/mlp_owt_own.log" 2>&1 & pids+=("$!")
    CUDA_VISIBLE_DEVICES=${FLM_GPUS[1]} transplant 4 5 > "$FLM_LOG_DIR/mlp_owt_s4_slot5.log" 2>&1 & pids+=("$!")
    CUDA_VISIBLE_DEVICES=${FLM_GPUS[2]} transplant 5 4 > "$FLM_LOG_DIR/mlp_owt_s5_slot4.log" 2>&1 & pids+=("$!")
    CUDA_VISIBLE_DEVICES=${FLM_GPUS[3]} equal > "$FLM_LOG_DIR/mlp_owt_equal.log" 2>&1 & pids+=("$!")
    wait_for_workers "${pids[@]}"
    python -m "$PKG.summarize_owt_factorial" --root "$ROOT" --out "$ROOT/owt_identification_summary.json"
else
    echo "unknown dataset: $DATASET" >&2; exit 2
fi
