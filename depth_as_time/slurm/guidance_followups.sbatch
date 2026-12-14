#!/usr/bin/env bash
# Follow-ups to the late-update guidance comparison: reference-depth sweeps on the release and on
# the compressed students (private block 6, training seeds 0-2; alternating), paired MMD^2
# contrast SEs for the guided vs multistep comparison, and qualitative paired samples.
#   sbatch depth_as_time/slurm/guidance_followups.sbatch <guidance_depth job dir> <owt_distribution job dir>
#   GPU0 release sweep          GPU1 private (seed 0) sweep
#   GPU2 private s1 sweep + MMD SE + qualitative   GPU3 alternating + private s2
#SBATCH --job-name=guidance-followups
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
owt_dir=${2:?Pass the OWT distribution job directory}
if [[ -z ${3:-} ]]; then
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"
    srun --ntasks=1 --gres=gpu:4 "${FLM_CONTAINER_ARGS[@]}" \
        bash depth_as_time/slurm/guidance_followups.sbatch "$guidance_dir" "$owt_dir" launch
    echo "end=$(date -Is)"; exit
fi
activate_flm
root="${FLM_OUT_DIR}/guidance_followups/job_${SLURM_JOB_ID}"
qwen=${FLM_QWEN_PATH:-Qwen/Qwen3-0.6B}
G="python -m depth_as_time.experiments.guidance.guidance_depth"
Q="python -m depth_as_time.experiments.guidance.score_samples --device cuda --dataset LM1B"
if [[ $3 == launch ]]; then
    mkdir -p "$root"
    IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    pids=()
    for rank in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="${devices[$rank]}" bash "$0" "$guidance_dir" "$owt_dir" worker "$rank" > "$root/worker_$rank.log" 2>&1 &
        pids+=("$!")
    done
    status=0; for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    echo "launch status=$status"; exit "$status"
fi
rank=$4
python -c 'import torch; assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(), flush=True)'
sweep() {  # model
    local m=$1 out="$root/sweep_$1"
    $G sweep --dataset LM1B --model $m --seed 62301 --n 384 --batch 16 --out "$out"
    $Q --batch-size 16 --tokens "$out/tokens.npz" --out "$out/gpt2.json"
    $Q --precision bfloat16 --batch-size 8 --scorer-path "$qwen" --tokens "$out/tokens.npz" --out "$out/qwen.json"
    $G summarize --quality "$out/gpt2.json" "$out/qwen.json" --out "$out/paired.json"
    echo "sweep $m done $(date -Is)"
}
case $rank in
    0) sweep release ;;
    1) $G sweep --dataset LM1B --model sbs --seed 1 --n 16 --batch 16 --out "$root/smoke_sbs"
       echo "smoke student ok $(date -Is)"
       sweep sbs ;;
    2) sweep sbs_s1
       J="$guidance_dir/LM1B"
       O="$owt_dir"
       $Q --batch-size 16 --tokens "$J/confirm/tokens.npz" --save-features "$root/lm1b_confirm_features.npz" \
          --out "$root/lm1b_confirm_rescore.json"
       F="python -m depth_as_time.experiments.guidance.guidance_followups"
       $F mmd-se --reference depth_as_time/results/lm1b_reference \
          --features "$root/lm1b_confirm_features.npz" --out "$root/guidance_mmd_se_LM1B.json"
       $F mmd-se --reference "$O/reference" --features "$O/eval_features.npz" --out "$root/guidance_mmd_se_OWT.json"
       $F qualitative --out "${FLM_OUT_DIR}/qualitative" \
          --lm1b-tokens "$J/confirm/tokens.npz" --lm1b-quality "$J/confirm_gpt2.json" \
          --owt-tokens "$O/eval/tokens.npz" --owt-quality "$O/eval_gpt2.json"
       echo "followups done $(date -Is)" ;;
    3) sweep alt; sweep sbs_s2 ;;
esac
echo "worker $rank done $(date -Is)"
