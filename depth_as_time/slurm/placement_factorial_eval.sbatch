#!/usr/bin/env bash
# Per-sequence fidelity of the placement factorial (placement_factorial_eval.py), then the summary.
#SBATCH --job-name=placement-eval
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
if [[ ${1:-} == "" ]]; then
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"
    srun --ntasks=1 --gres=gpu:4 "${FLM_CONTAINER_ARGS[@]}" \
        bash depth_as_time/slurm/placement_factorial_eval.sbatch launch
    echo "end=$(date -Is)"; exit
fi
activate_flm
read_visible_gpus 4
worker_pids=()
R="${FLM_OUT_DIR}/compress/lm1b_tied_struct_K12"
CUDA_VISIBLE_DEVICES="${FLM_GPUS[0]}" python -m depth_as_time.experiments.sharing.full_block.placement_factorial_eval measure ${R}_g2b6 ${R}_g2b6_s1 ${R}_g2b6_s2 & worker_pids+=("$!");
CUDA_VISIBLE_DEVICES="${FLM_GPUS[1]}" python -m depth_as_time.experiments.sharing.full_block.placement_factorial_eval measure ${R}_pf_p7i7_s0 ${R}_pf_p7i6_s0 ${R}_pf_p6i7_s0 & worker_pids+=("$!");
CUDA_VISIBLE_DEVICES="${FLM_GPUS[2]}" python -m depth_as_time.experiments.sharing.full_block.placement_factorial_eval measure ${R}_pf_p3i6_s0 ${R}_pf_p9i6_s0 & worker_pids+=("$!");
CUDA_VISIBLE_DEVICES="${FLM_GPUS[3]}" python -m depth_as_time.experiments.sharing.full_block.placement_factorial_eval measure ${R}_pf_p7i7_s1 ${R}_pf_p7i6_s1 ${R}_pf_p6i7_s1 & worker_pids+=("$!");
wait_for_workers "${worker_pids[@]}"
python -m depth_as_time.experiments.sharing.full_block.placement_factorial_eval summarize | tee "${FLM_OUT_DIR}/placement_factorial/summary.txt"
