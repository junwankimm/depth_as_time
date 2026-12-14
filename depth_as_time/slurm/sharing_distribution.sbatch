#!/usr/bin/env bash
# Distributional metrics (MMD^2, entropy, distinct-2) of the full-block weight-sharing students:
# group the clean-protocol tokens saved by genppl_stage_a.sbatch (genppl_audit/job_<id>) and score
# them with the same scorer as the guidance evaluation (score_samples.py: GPT-2 Large FP32, 2,048 held-out LM1B chunks, fixed bandwidth).
# One group per GPU; every group contains the release as 'native' for paired contrasts.
#SBATCH --job-name=sharing-dist
#SBATCH --partition=beta_test
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:45:00
#SBATCH --no-requeue
set -euo pipefail
source depth_as_time/slurm/env.sh
audit_dir=${1:?Pass the GenPPL rescore job directory}
if [[ -z ${2:-} ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"
    srun --ntasks=1 --gres=gpu:4 "${FLM_CONTAINER_ARGS[@]}" \
        bash depth_as_time/slurm/sharing_distribution.sbatch "$audit_dir" launch
    echo "end=$(date -Is)"
    exit
fi
activate_flm
root="$FLM_OUT_DIR/genppl_audit/sharing_distribution/job_${SLURM_JOB_ID}"
if [[ $2 == launch ]]; then
    python -m depth_as_time.experiments.sharing.full_block.assemble_sharing_groups \
        --rescore-dir "$audit_dir" --out "$root"
    IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    pids=()
    for rank in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="${devices[$rank]}" bash "$0" "$audit_dir" worker "$rank" > "$root/worker_${rank}_${SLURM_JOB_ID}.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    echo "launch status=$status"; exit "$status"
fi
rank=$3
python -m depth_as_time.experiments.guidance.score_samples --device cuda --dataset LM1B --precision float32 \
    --batch-size 16 --tokens "$root/group${rank}_tokens.npz" --out "$root/group${rank}_quality_${SLURM_JOB_ID}.json"
echo "worker $rank done"
