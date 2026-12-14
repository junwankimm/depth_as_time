#!/usr/bin/env bash
# (b) OWT distributional evaluation against held-out OpenWebText (owt_distribution.py).
# Runs after the guidance-depth job; uses its OWT post-hoc selection.
#   sbatch --dependency=afterany:<guidance job> depth_as_time/slurm/owt_distribution.sbatch <guidance job id>
#   GPU0 real reference + calibration bandwidth   GPU1 evaluation generation + GPT-2 (PPL, MMD, features)
#   GPU2 Qwen3 PPL                                 GPU3 idle
# MAUVE runs afterwards on CPU (login node) from the saved features.
#SBATCH --job-name=owt-distribution
#SBATCH --partition=beta_test
#SBATCH --account=ny_sainingxie_advancing
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/ddn/scratch/nyu/awg4562/flm/depth_as_time/logs/%x-%j.out
set -euo pipefail
gjob=$1
if [[ ${2:-} == "" ]]; then
    source /ddn/scratch/nyu/awg4562/flm/depth_as_time/slurm/env.sh
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is) selection_from=$gjob"
    # shellcheck disable=SC2046
    srun --ntasks=1 --gres=gpu:4 $(container_args) \
        --container-env=HF_HOME,HF_HUB_OFFLINE,FLM_CKPT_DIR,OPENBLAS_NUM_THREADS,OMP_NUM_THREADS,MPLCONFIGDIR \
        bash depth_as_time/slurm/owt_distribution.sbatch "$gjob" launch
    echo "end=$(date -Is)"
    exit
fi
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
root="depth_as_time/results/owt_distribution/job_${SLURM_JOB_ID}"
ref="$root/reference"
sel="depth_as_time/results/guidance_depth/job_${gjob}/OWT/selection.json"
qwen=/ddn/scratch/nyu/awg4562/models/Qwen3-0.6B
Q="python -m depth_as_time.late_refinement_quality --device cuda --dataset OWT"
if [[ $2 == launch ]]; then
    mkdir -p "$root"
    if [[ ! -f $sel ]]; then
        echo "no post-hoc selection at $sel; evaluating depth 9 only"
        echo '{"raw": {"best_depth": 9}, "rms": {"best_depth": 9}}' > "$root/selection.json"
    else
        cp "$sel" "$root/selection.json"
    fi
    IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    pids=()
    for rank in 0 1 2; do
        CUDA_VISIBLE_DEVICES="${devices[$rank]}" bash "$0" "$gjob" worker "$rank" > "$root/worker_$rank.log" 2>&1 &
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
        python -m depth_as_time.owt_distribution prepare --out "$ref"
        python -m depth_as_time.late_refinement --device cuda --dataset OWT --seed 62499 --n 512 \
            --batch-size 4 --strengths 0.2 --out "$root/calibration_tokens.npz"
        python -m depth_as_time.owt_distribution reference --out "$ref" --calibration "$root/calibration_tokens.npz"
        ;;
    1)
        python -m depth_as_time.guidance_depth confirm --dataset OWT --seed 62403 --n 1024 --batch 4 \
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
        $Q --precision bfloat16 --batch-size 2 --scorer-path $qwen \
            --tokens "$root/eval/tokens.npz" --out "$root/eval_qwen.json"
        ;;
esac
echo "worker $rank done $(date -Is)"
