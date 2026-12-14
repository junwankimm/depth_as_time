#!/usr/bin/env bash
# Run one command in a Slurm GPU allocation, preserving argument boundaries.
#SBATCH --job-name=depth-as-time
#SBATCH --partition=beta_test
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
set -euo pipefail
source depth_as_time/slurm/env.sh
if [[ ${1:-} == --worker ]]; then
    shift
    activate_flm
    exec "$@"
fi
if (( $# == 0 )); then
    echo "Usage: sbatch depth_as_time/slurm/run.sbatch COMMAND [ARG ...]" >&2
    exit 2
fi
srun "${FLM_CONTAINER_ARGS[@]}" bash depth_as_time/slurm/run.sbatch --worker "$@"
