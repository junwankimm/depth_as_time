#!/usr/bin/env bash
#SBATCH --job-name=flm-commit-policy
#SBATCH --partition=beta
#SBATCH --account=ny_sainingxie_advancing
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/commitment_policy/slurm-%j.log
set -euo pipefail
source /ddn/scratch/nyu/awg4562/flm/depth_as_time/slurm/env.sh
mapfile -t container_options < <(container_args)
srun --ntasks=4 --gpus-per-task=1 --gpu-bind=single:1 "${container_options[@]}" \
    --container-env=HF_HOME,TORCH_HOME,XDG_CACHE_HOME,TRITON_CACHE_DIR,MPLCONFIGDIR,FLM_CKPT_DIR \
    bash -c 'source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
             export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
             python -um depth_as_time.train_commitment_policy --slurm-grid --steps 1200 --tag gpu1200'
