#!/usr/bin/env bash
# Plan item 2 (2026-12-01): anchor-depth sweep + confirmation + multistep
# comparison (guidance_depth.py), compress+guide (late_refinement_compose.py)
# and batch-1 latency. burst QoS requires 4 GPUs; one container step splits them:
#   GPU0 LM1B sweep/confirm   GPU1 OWT sweep/confirm
#   GPU2 compressed students  GPU3 latency
# Each worker smoke-tests its code path on a few inputs before the full run.
#   sbatch depth_as_time/slurm/guidance_depth.sbatch
#SBATCH --job-name=guidance-depth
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

if [[ ${1:-} == "" ]]; then
    source /ddn/scratch/nyu/awg4562/flm/depth_as_time/slurm/env.sh
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"
    # shellcheck disable=SC2046
    srun --ntasks=1 --gres=gpu:4 $(container_args) \
        --container-env=HF_HOME,HF_HUB_OFFLINE,FLM_CKPT_DIR,OPENBLAS_NUM_THREADS,OMP_NUM_THREADS,MPLCONFIGDIR \
        bash depth_as_time/slurm/guidance_depth.sbatch launch
    echo "end=$(date -Is)"
    exit
fi

source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
root="depth_as_time/results/guidance_depth/job_${SLURM_JOB_ID}"
qwen=/ddn/scratch/nyu/awg4562/models/Qwen3-0.6B
G="python -m depth_as_time.guidance_depth"
Q="python -m depth_as_time.late_refinement_quality --device cuda"

if [[ $1 == launch ]]; then
    mkdir -p "$root/smoke"
    IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    if [[ ${#devices[@]} != 4 ]]; then echo "expected 4 GPUs: ${CUDA_VISIBLE_DEVICES:-}"; exit 1; fi
    pids=()
    for rank in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="${devices[$rank]}" bash "$0" worker "$rank" > "$root/worker_$rank.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    echo "launch status=$status"
    exit "$status"
fi

rank=$2
python -c 'import os, torch; assert torch.cuda.device_count() == 1; print(os.environ["CUDA_VISIBLE_DEVICES"], torch.cuda.get_device_name(), flush=True)'
echo "worker $rank start $(date -Is)"

guidance_pipeline() {  # dataset sweep_seed sweep_n confirm_seed confirm_n gen_batch gpt_batch qwen_batch
    local ds=$1 s1=$2 n1=$3 s2=$4 n2=$5 gb=$6 sb=$7 qb=$8
    local out="$root/$ds" sm="$root/smoke/$ds"
    # Smoke: every new code path on a few inputs.
    $G sweep --dataset $ds --seed 1 --n $gb --batch $gb --out "$sm/sweep"
    echo '{"raw": {"best_depth": 8}, "rms": {"best_depth": 7}}' > "$sm/selection.json"
    $G confirm --dataset $ds --seed 2 --n $gb --batch $gb --selection "$sm/selection.json" --out "$sm/confirm"
    $Q --dataset $ds --batch-size $sb --tokens "$sm/confirm/tokens.npz" --out "$sm/confirm_gpt2.json"
    echo "smoke $ds ok $(date -Is)"
    # Selection seed: all-depth sweep.
    $G sweep --dataset $ds --seed $s1 --n $n1 --batch $gb --out "$out/sweep"
    $Q --dataset $ds --batch-size $sb --tokens "$out/sweep/tokens.npz" --out "$out/sweep_gpt2.json"
    $G select --quality "$out/sweep_gpt2.json" --out "$out/selection.json"
    # Fresh seed: depth 9, post-hoc best depths, native 2/4-step.
    $G confirm --dataset $ds --seed $s2 --n $n2 --batch $gb --selection "$out/selection.json" --out "$out/confirm"
    $Q --dataset $ds --batch-size $sb --tokens "$out/confirm/tokens.npz" --out "$out/confirm_gpt2.json"
    for part in sweep confirm; do
        $Q --dataset $ds --precision bfloat16 --batch-size $qb --scorer-path $qwen \
            --tokens "$out/$part/tokens.npz" --out "$out/${part}_qwen.json"
    done
    $G summarize --quality "$out/sweep_gpt2.json" "$out/sweep_qwen.json" \
        "$out/confirm_gpt2.json" "$out/confirm_qwen.json" --out "$out/paired.json"
}

case $rank in
    0) guidance_pipeline LM1B 62301 256 62401 384 16 16 8 ;;
    1) guidance_pipeline OWT 62302 128 62402 256 4 4 2 ;;
    2)
        C="python -m depth_as_time.late_refinement_compose"
        $C compressed --seed 1 --n 16 --batch 16 --out "$root/smoke/compressed"
        echo "smoke compressed ok $(date -Is)"
        out="$root/compressed"
        $C compressed --seed 62301 --n 384 --batch 16 --out "$out"
        $Q --dataset LM1B --batch-size 16 --tokens "$out/tokens.npz" --out "$out/gpt2_quality.json"
        $Q --dataset LM1B --precision bfloat16 --batch-size 8 --scorer-path $qwen \
            --tokens "$out/tokens.npz" --out "$out/qwen_quality.json"
        $C summarize --quality "$out/gpt2_quality.json" "$out/qwen_quality.json" --out "$out/paired.json"
        ;;
    3)
        mkdir -p "$root/latency"
        $G latency --dataset LM1B --seed 62401 --rounds 2 --warmup 1 --out "$root/smoke/latency_LM1B.json"
        echo "smoke latency ok $(date -Is)"
        for ds in LM1B OWT; do
            $G latency --dataset $ds --seed 62401 --rounds 80 --warmup 20 --out "$root/latency/$ds.json"
        done
        ;;
esac
echo "worker $rank done $(date -Is)"
