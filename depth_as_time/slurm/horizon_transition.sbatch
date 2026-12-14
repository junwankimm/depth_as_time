#!/usr/bin/env bash
#SBATCH --job-name=dat-horizon-transition
#SBATCH --partition=beta_test
#SBATCH --account=ny_sainingxie_advancing
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:05:00
#SBATCH --output=/ddn/scratch/nyu/awg4562/flm/depth_as_time/logs/%x-%j.out
set -euo pipefail
horizon_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/horizon_transition_sources_v1
source "$horizon_sources/depth_as_time/slurm/env.sh"
srun $(container_args) --container-env=HF_HOME,TORCH_HOME,XDG_CACHE_HOME,TRITON_CACHE_DIR,MPLCONFIGDIR,FLM_CKPT_DIR bash "$horizon_sources/depth_as_time/slurm/horizon_transition_worker.sh"
