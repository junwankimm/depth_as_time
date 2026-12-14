#!/usr/bin/env bash
# Review-2 follow-ups (2026-12-01): reference-depth sweep on compressed LM1B
# models, Table 2 MMD contrast SEs, qualitative paired samples.
#   GPU0 release sweep          GPU1 private (seed 0) sweep
#   GPU2 private s1 sweep + MMD SE + qualitative   GPU3 alternating + private s2
#   sbatch depth_as_time/slurm/guidance_followups.sbatch
#SBATCH --job-name=guidance-followups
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
        bash depth_as_time/slurm/guidance_followups.sbatch launch
    echo "end=$(date -Is)"; exit
fi
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
root="depth_as_time/results/guidance_followups/job_${SLURM_JOB_ID}"
qwen=/ddn/scratch/nyu/awg4562/models/Qwen3-0.6B
G="python -m depth_as_time.guidance_depth"
Q="python -m depth_as_time.late_refinement_quality --device cuda --dataset LM1B"
if [[ $1 == launch ]]; then
    mkdir -p "$root"
    IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    pids=()
    for rank in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="${devices[$rank]}" bash "$0" worker "$rank" > "$root/worker_$rank.log" 2>&1 &
        pids+=("$!")
    done
    status=0; for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    echo "launch status=$status"; exit "$status"
fi
rank=$2
python -c 'import torch; assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(), flush=True)'
sweep() {  # model
    local m=$1 out="$root/sweep_$1"
    $G sweep --dataset LM1B --model $m --seed 62301 --n 384 --batch 16 --out "$out"
    $Q --batch-size 16 --tokens "$out/tokens.npz" --out "$out/gpt2.json"
    $Q --precision bfloat16 --batch-size 8 --scorer-path $qwen --tokens "$out/tokens.npz" --out "$out/qwen.json"
    $G summarize --quality "$out/gpt2.json" "$out/qwen.json" --out "$out/paired.json"
    echo "sweep $m done $(date -Is)"
}
case $rank in
    0) sweep release ;;
    1) $G sweep --dataset LM1B --model sbs --seed 1 --n 16 --batch 16 --out "$root/smoke_sbs"
       echo "smoke student ok $(date -Is)"
       sweep sbs ;;
    2) sweep sbs_s1
       J=depth_as_time/results/guidance_depth/job_241417/LM1B
       O=depth_as_time/results/owt_distribution/job_241421
       $Q --batch-size 16 --tokens "$J/confirm/tokens.npz" --save-features "$root/lm1b_confirm_features.npz" \
          --out "$root/lm1b_confirm_rescore.json"
       F="python -m depth_as_time.guidance_followups"
       $F mmd-se --reference depth_as_time/results/continuation_20261103/native_attention_repair_real_reference \
          --features "$root/lm1b_confirm_features.npz" --out "$root/table2_mmd_se_LM1B.json"
       $F mmd-se --reference "$O/reference" --features "$O/eval_features.npz" --out "$root/table2_mmd_se_OWT.json"
       $F qualitative --out depth_as_time/results/qualitative \
          --lm1b-tokens "$J/confirm/tokens.npz" --lm1b-quality "$J/confirm_gpt2.json" \
          --owt-tokens "$O/eval/tokens.npz" --owt-quality "$O/eval_gpt2.json"
       echo "followups done $(date -Is)" ;;
    3) sweep alt; sweep sbs_s2 ;;
esac
echo "worker $rank done $(date -Is)"
