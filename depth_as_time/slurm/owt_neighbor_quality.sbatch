#!/usr/bin/env bash
#SBATCH --job-name=dat-owt-native5-quality
#SBATCH --partition=beta_test
#SBATCH --account=ny_sainingxie_advancing
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:04:00
#SBATCH --output=/ddn/scratch/nyu/awg4562/flm/depth_as_time/logs/%x-%j.out
set -euo pipefail
owt_neighbor_quality_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/owt_neighbor_quality_sources_v1
source "$owt_neighbor_quality_sources/depth_as_time/slurm/env.sh"
srun $(container_args) --container-env=HF_HOME,TORCH_HOME,XDG_CACHE_HOME,TRITON_CACHE_DIR,MPLCONFIGDIR,FLM_CKPT_DIR bash "$owt_neighbor_quality_sources/depth_as_time/slurm/owt_neighbor_quality_worker.sh"
