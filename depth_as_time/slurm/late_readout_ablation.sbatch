#!/usr/bin/env bash
# Guidance-strength ablation (alpha in {0.1, 0.2, 0.3}, seeds 62301/62302) or, with the argument
# "scale", the per-token logit-scale controls of the readout trajectories.
#   sbatch depth_as_time/slurm/late_readout_ablation.sbatch [scale]
#SBATCH --job-name=late-refinement
#SBATCH --partition=beta_test
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:08:00
#SBATCH --no-requeue
set -euo pipefail
source depth_as_time/slurm/env.sh

if [[ $# == 0 || ${1:-} == scale ]]; then
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    srun --ntasks=1 --gres=gpu:4 "${FLM_CONTAINER_ARGS[@]}" \
        bash depth_as_time/slurm/late_readout_ablation.sbatch launch "${1:-baseline}"
    exit
fi

activate_flm
out="${FLM_OUT_DIR}/late_refinement/ablation_b200_${SLURM_JOB_ID}"
if [[ ${2:-} == scale || ${3:-} == scale ]]; then
    out="${FLM_OUT_DIR}/late_refinement/logit_scale_b200_${SLURM_JOB_ID}"
fi
mkdir -p "$out"
if [[ $1 == launch ]]; then
    python -c 'import torch; n = torch.cuda.device_count(); print(f"Visible GPUs: {n}", flush=True); assert n == 4'
    IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    if [[ ${#devices[@]} != 4 ]]; then exit 1; fi
    pids=()
    for rank in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="${devices[$rank]}" bash "$0" worker "$rank" "${2:-baseline}" > "$out/worker_$rank.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do
        wait "$pid" || status=1
    done
    exit "$status"
fi

rank=$2
python -c 'import os, torch; n = torch.cuda.device_count(); print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"), "count", n, flush=True); assert n == 1; print(torch.cuda.get_device_name(), flush=True)'
if [[ ${3:-} == scale ]]; then
    dataset=LM1B seed=62301 n=256 generation_batch=16 scoring_batch=16 qwen_batch=8
    if (( rank % 2 == 1 )); then
        dataset=OWT seed=62302 n=128 generation_batch=4 scoring_batch=4 qwen_batch=2
    fi
    tokens="$out/$dataset/tokens.npz"
    if (( rank < 2 )); then
        python -m depth_as_time.experiments.analysis.probe_logit_scale --device cuda --dataset "$dataset" \
            --seed "$seed" --n "$n" --batch "$generation_batch" --out "$out/$dataset"
        python -m depth_as_time.experiments.guidance.score_samples --device cuda --dataset "$dataset" \
            --batch-size "$scoring_batch" --tokens "$tokens" --out "$out/${dataset}_quality.json"
    else
        while [[ ! -f "$out/$dataset/summary.json" ]]; do sleep 2; done
        python -m depth_as_time.experiments.guidance.score_samples --device cuda --dataset "$dataset" \
            --precision bfloat16 --batch-size "$qwen_batch" --tokens "$tokens" \
            --scorer-path "${FLM_QWEN_PATH:-Qwen/Qwen3-0.6B}" --out "$out/${dataset}_qwen_quality.json"
    fi
    exit
fi
case "$rank" in
    0|1)
        # The original job benchmarked latency here; the reported latency comes from
        # guidance_depth.sbatch (GPU 3), so these two GPUs are idle in baseline mode.
        ;;
    2|3)
        dataset=LM1B seed=62301 n=384 generation_batch=16 scoring_batch=16
        if [[ $rank == 3 ]]; then
            dataset=OWT seed=62302 n=48 generation_batch=4 scoring_batch=4
        fi
        python -m depth_as_time.experiments.guidance.late_refinement --device cuda --dataset "$dataset" \
            --seed "$seed" --n "$n" --batch-size "$generation_batch" --strengths 0.1 0.2 0.3 \
            --out "$out/${dataset}_tokens.npz"
        python -m depth_as_time.experiments.guidance.score_samples --device cuda --dataset "$dataset" \
            --batch-size "$scoring_batch" --tokens "$out/${dataset}_tokens.npz" \
            --out "$out/${dataset}_quality.json"
        ;;
esac
