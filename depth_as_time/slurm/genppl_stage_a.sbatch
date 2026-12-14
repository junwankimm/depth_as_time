#!/usr/bin/env bash
# GenPPL protocol audit (regenerate the weight-sharing student samples, decompose legacy vs
# canonical GenPPL) and Stage-A per-block statistics
#   GPU0-2  genppl_protocol_rescore.py on disjoint model subsets
#   GPU3    stage_a_block_stats.py (LM1B and OWT)
#SBATCH --job-name=genppl-stageA
#SBATCH --partition=beta_test
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --no-requeue
set -euo pipefail
source depth_as_time/slurm/env.sh

strength_tokens=${1:?Pass LM1B_tokens.npz from late_readout_ablation.sbatch}
if [[ -z ${2:-} ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"
    srun --ntasks=1 --gres=gpu:4 "${FLM_CONTAINER_ARGS[@]}" \
        bash depth_as_time/slurm/genppl_stage_a.sbatch "$strength_tokens" launch
    echo "end=$(date -Is)"
    exit
fi

activate_flm
root="${FLM_OUT_DIR}/genppl_audit/job_${SLURM_JOB_ID}"

if [[ $2 == launch ]]; then
    mkdir -p "$root"
    IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    if [[ ${#devices[@]} != 4 ]]; then echo "expected 4 GPUs: ${CUDA_VISIBLE_DEVICES:-}"; exit 1; fi
    pids=()
    for rank in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="${devices[$rank]}" bash "$0" "$strength_tokens" worker "$rank" > "$root/worker_$rank.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    echo "launch status=$status"
    exit "$status"
fi

rank=$3
python -c 'import os, torch; assert torch.cuda.device_count() == 1; print(os.environ["CUDA_VISIBLE_DEVICES"], torch.cuda.get_device_name(), torch.backends.cuda.matmul.allow_tf32, os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"), flush=True)'
case $rank in
    0) python -m depth_as_time.experiments.sharing.full_block.genppl_protocol_rescore --out "$root/rescore_0" \
           --runs teacher lm1b_tied1_K12 lm1b_tied2_split_K12 ;;
    1) python -m depth_as_time.experiments.sharing.full_block.genppl_protocol_rescore --out "$root/rescore_1" \
           --runs lm1b_tied2_alt_K12 lm1b_tied_struct_K12_g2b6 lm1b_tied_struct_K12_g3 ;;
    2) python -m depth_as_time.experiments.sharing.full_block.genppl_protocol_rescore --out "$root/rescore_2" \
           --runs lm1b_untied_K4 lm1b_tied_struct_K12_g2b6_s1 lm1b_tied_struct_K12_g2b6_s2 \
           --tokens "$strength_tokens" ;;
    3) python -m depth_as_time.experiments.sharing.width_allocation.stage_a_block_stats --out "$root/stage_a" ;;
esac
echo "worker $rank done"
