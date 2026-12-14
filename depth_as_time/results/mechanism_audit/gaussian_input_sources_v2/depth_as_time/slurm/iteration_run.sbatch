#!/usr/bin/env bash
# Execute argv unchanged at repository root in the existing Slurm container.
#SBATCH --job-name=dat-iteration
#SBATCH --partition=beta_test
#SBATCH --account=ny_sainingxie_advancing
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --output=/ddn/scratch/nyu/awg4562/flm/depth_as_time/logs/%x-%j.out
set -euo pipefail
source /ddn/scratch/nyu/awg4562/flm/depth_as_time/slurm/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
echo "job=$SLURM_JOB_ID start=$(date -Is)"
srun --container-image="$CONTAINER_SQSH" --container-mounts="$CONTAINER_MOUNTS" \
    --container-workdir="$FLM_ROOT" --no-container-mount-home \
    --container-env=HF_HOME,TORCH_HOME,PIP_CACHE_DIR,XDG_CACHE_HOME,TRITON_CACHE_DIR,MPLCONFIGDIR,FLM_CKPT_DIR,OPENBLAS_NUM_THREADS,OMP_NUM_THREADS \
    bash -c 'set -euo pipefail; source "$1/bin/activate"; cd "$2"; shift 2; exec "$@"' \
    audit "$FLM_VENV" "$FLM_ROOT" "$@"
echo "end=$(date -Is)"
