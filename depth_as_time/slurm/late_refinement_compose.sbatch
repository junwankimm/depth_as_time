#!/usr/bin/env bash
# Late-update follow-ups (late_refinement_compose.py) on one beta_test node.
# burst QoS requires 4 GPUs. One container step splits them into workers:
#   GPU0 compressed generation + GPT-2 Large   GPU2 compressed Qwen3 scoring
#   GPU1 anchor generation + GPT-2 Large       GPU3 anchor Qwen3 scoring
#   sbatch depth_as_time/slurm/late_refinement_compose.sbatch
#SBATCH --job-name=late-compose
#SBATCH --partition=beta_test
#SBATCH --account=ny_sainingxie_advancing
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/ddn/scratch/nyu/awg4562/flm/depth_as_time/logs/%x-%j.out
set -euo pipefail

if [[ ${1:-} == "" ]]; then
    source /ddn/scratch/nyu/awg4562/flm/depth_as_time/slurm/env.sh
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"
    # shellcheck disable=SC2046
    srun --ntasks=1 --gres=gpu:4 $(container_args) \
        --container-env=HF_HOME,HF_HUB_OFFLINE,FLM_CKPT_DIR,OPENBLAS_NUM_THREADS,OMP_NUM_THREADS,MPLCONFIGDIR \
        bash depth_as_time/slurm/late_refinement_compose.sbatch launch
    echo "end=$(date -Is)"
    exit
fi

source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
root="depth_as_time/results/late_refinement/compose_${SLURM_JOB_ID}"
qwen=/ddn/scratch/nyu/awg4562/models/Qwen3-0.6B

if [[ $1 == launch ]]; then
    mkdir -p "$root"
    IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    if [[ ${#devices[@]} != 4 ]]; then echo "expected 4 GPUs: ${CUDA_VISIBLE_DEVICES:-}"; exit 1; fi
    pids=()
    for rank in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="${devices[$rank]}" bash "$0" worker "$rank" > "$root/worker_$rank.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    for mode in compressed anchor; do
        python -m depth_as_time.late_refinement_compose summarize \
            --quality "$root/$mode/gpt2_quality.json" "$root/$mode/qwen_quality.json" \
            --out "$root/$mode/paired.json" || status=1
    done
    echo "launch status=$status"
    exit "$status"
fi

rank=$2
python -c 'import os, torch; assert torch.cuda.device_count() == 1; print(os.environ["CUDA_VISIBLE_DEVICES"], torch.cuda.get_device_name(), flush=True)'
if (( rank % 2 == 0 )); then
    mode=compressed dataset=LM1B seed=62301 n=384 gen=16 gpt=16 qb=8
else
    mode=anchor dataset=OWT seed=62302 n=128 gen=4 gpt=4 qb=2
fi
out="$root/$mode"
if (( rank < 2 )); then
    python -m depth_as_time.late_refinement_compose "$mode" --seed $seed --n $n --batch $gen --out "$out"
    python -m depth_as_time.late_refinement_quality --device cuda --dataset $dataset \
        --batch-size $gpt --tokens "$out/tokens.npz" --out "$out/gpt2_quality.json"
else
    # summary.json is written after tokens.npz is closed; stop waiting if the generator died.
    for _ in $(seq 1 1500); do
        [[ -f "$out/summary.json" ]] && break
        grep -q Traceback "$root/worker_$((rank - 2)).log" 2>/dev/null && exit 1
        sleep 2
    done
    python -m depth_as_time.late_refinement_quality --device cuda --dataset $dataset \
        --precision bfloat16 --batch-size $qb --scorer-path $qwen \
        --tokens "$out/tokens.npz" --out "$out/qwen_quality.json"
fi
echo "worker $rank done"
