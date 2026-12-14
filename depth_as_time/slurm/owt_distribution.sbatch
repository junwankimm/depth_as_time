#!/usr/bin/env bash
# (b) OWT distributional evaluation against held-out OpenWebText (owt_distribution.py).
# Runs after the guidance-depth job; uses its OWT post-hoc selection.
#   GPU0 real reference + calibration bandwidth   GPU1 evaluation generation + GPT-2 (PPL, MMD, features)
#   GPU2 Qwen3 PPL                                 GPU3 idle
# MAUVE runs afterwards on CPU (login node) from the saved features.
#SBATCH --job-name=owt-distribution
#SBATCH --partition=beta_test
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
source depth_as_time/slurm/env.sh
guidance_dir=${1:?Pass the guidance-depth job directory}
if [[ ${2:-} == "" ]]; then
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is) selection_from=$guidance_dir"
    srun --ntasks=1 --gres=gpu:4 "${FLM_CONTAINER_ARGS[@]}" \
        bash depth_as_time/slurm/owt_distribution.sbatch "$guidance_dir" launch
    echo "end=$(date -Is)"
    exit
fi
activate_flm
root="${FLM_OUT_DIR}/owt_distribution/job_${SLURM_JOB_ID}"
ref="$root/reference"
sel="$guidance_dir/OWT/selection.json"
qwen=${FLM_QWEN_PATH:-Qwen/Qwen3-0.6B}
Q="python -m depth_as_time.experiments.guidance.score_samples --device cuda --dataset OWT"
if [[ $2 == launch ]]; then
    mkdir -p "$root"
    cp "$sel" "$root/selection.json"
    IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    pids=()
    for rank in 0 1 2; do
        CUDA_VISIBLE_DEVICES="${devices[$rank]}" bash "$0" "$guidance_dir" worker "$rank" > "$root/worker_$rank.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    echo "launch status=$status"; exit "$status"
fi
rank=$3
python -c 'import torch; assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(), flush=True)'
case $rank in
    0)
        python -m depth_as_time.experiments.guidance.owt_distribution prepare --out "$ref"
        python -m depth_as_time.experiments.guidance.late_refinement --device cuda --dataset OWT --seed 62499 --n 512 \
            --batch-size 4 --strengths 0.2 --out "$root/calibration_tokens.npz"
        python -m depth_as_time.experiments.guidance.owt_distribution reference --out "$ref" --calibration "$root/calibration_tokens.npz"
        ;;
    1)
        python -m depth_as_time.experiments.guidance.guidance_depth confirm --dataset OWT --seed 62403 --n 1024 --batch 4 \
            --selection "$root/selection.json" --out "$root/eval"
        for _ in $(seq 1 2400); do
            [[ -f "$ref/summary.json" ]] && break
            grep -q Traceback "$root/worker_0.log" 2>/dev/null && exit 1
            sleep 2
        done
        $Q --batch-size 4 --reference "$ref" --save-features "$root/eval_features.npz" \
            --tokens "$root/eval/tokens.npz" --out "$root/eval_gpt2.json"
        ;;
    2)
        for _ in $(seq 1 2400); do
            [[ -f "$root/eval/summary.json" ]] && break
            grep -q Traceback "$root/worker_1.log" 2>/dev/null && exit 1
            sleep 2
        done
        $Q --precision bfloat16 --batch-size 2 --scorer-path "$qwen" \
            --tokens "$root/eval/tokens.npz" --out "$root/eval_qwen.json"
        ;;
esac
echo "worker $rank done $(date -Is)"
