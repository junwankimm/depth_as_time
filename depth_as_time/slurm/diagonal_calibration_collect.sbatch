#!/usr/bin/env bash
#SBATCH --job-name=dat-diagonal-n128
#SBATCH --partition=beta_test
#SBATCH --account=ny_sainingxie_advancing
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=/ddn/scratch/nyu/awg4562/flm/depth_as_time/logs/%x-%j.out
set -euo pipefail
diagonal_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/diagonal_calibration_sources_v1
source "$diagonal_sources/depth_as_time/slurm/env.sh"
srun $(container_args) --container-env=HF_HOME,TORCH_HOME,XDG_CACHE_HOME,TRITON_CACHE_DIR,MPLCONFIGDIR,FLM_CKPT_DIR bash "$diagonal_sources/depth_as_time/slurm/diagonal_calibration_collect_worker.sh"
