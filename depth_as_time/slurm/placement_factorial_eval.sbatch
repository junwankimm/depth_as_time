#!/usr/bin/env bash
# Per-sequence fidelity of the placement factorial (placement_factorial_eval.py), then the summary.
#   sbatch depth_as_time/slurm/placement_factorial_eval.sbatch
#SBATCH --job-name=placement-eval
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
        bash depth_as_time/slurm/placement_factorial_eval.sbatch launch
    echo "end=$(date -Is)"; exit
fi
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
cd /ddn/scratch/nyu/awg4562/flm/depth_as_time
R=results/compress/lm1b_tied_struct_K12
CUDA_VISIBLE_DEVICES=0 python placement_factorial_eval.py measure ${R}_g2b6 ${R}_g2b6_s1 ${R}_g2b6_s2 &
CUDA_VISIBLE_DEVICES=1 python placement_factorial_eval.py measure ${R}_pf_p7i7_s0 ${R}_pf_p7i6_s0 ${R}_pf_p6i7_s0 &
CUDA_VISIBLE_DEVICES=2 python placement_factorial_eval.py measure ${R}_pf_p3i6_s0 ${R}_pf_p9i6_s0 &
CUDA_VISIBLE_DEVICES=3 python placement_factorial_eval.py measure ${R}_pf_p7i7_s1 ${R}_pf_p7i6_s1 ${R}_pf_p6i7_s1 &
wait
python placement_factorial_eval.py summarize | tee results/placement_factorial/summary.txt
