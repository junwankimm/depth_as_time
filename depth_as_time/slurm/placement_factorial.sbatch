#!/usr/bin/env bash
# ACL review round 2 (2026-12-03): full-block placement factorial on LM1B.
# Two stored blocks, 12 calls, depth clock, 150k updates, as in Table 3 (compress.py tied_struct).
# The shared block always starts from teacher block 0 and the training stream is seed 0 unless noted,
# so runs differ only in the private block's position p and its initialization i.
# The existing run lm1b_tied_struct_K12_g2b6 (p6, init [0,6] from the auto search; seeds 0/1/2) is the
# nominated cell. Group 0: p7i7, p7i6, p6i7, p3i6 (seed 0). Group 1: p9i6 (seed 0), p7i7, p7i6, p6i7 (seed 1).
# Resumable: resubmit the same group until every run reports "done".
#   sbatch depth_as_time/slurm/placement_factorial.sbatch 0
#SBATCH --job-name=placement-factorial
#SBATCH --partition=beta_test
#SBATCH --account=ny_sainingxie_advancing
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/ddn/scratch/nyu/awg4562/flm/depth_as_time/logs/%x-%j.out
set -euo pipefail
GROUP=${1:?group 0 or 1}
if [[ ${2:-} == "" ]]; then
    source /ddn/scratch/nyu/awg4562/flm/depth_as_time/slurm/env.sh
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} group=${GROUP} node=$(hostname) start=$(date -Is)"
    # shellcheck disable=SC2046
    srun --ntasks=1 --gres=gpu:4 $(container_args) \
        --container-env=HF_HOME,HF_HUB_OFFLINE,FLM_CKPT_DIR,OPENBLAS_NUM_THREADS,OMP_NUM_THREADS,MPLCONFIGDIR \
        bash depth_as_time/slurm/placement_factorial.sbatch "${GROUP}" launch
    echo "end=$(date -Is)"; exit
fi
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
cd /ddn/scratch/nyu/awg4562/flm/depth_as_time
STEPS=${STEPS:-150000}
declare -A GROUPS_OF=([3]='0-2,4-11|3' [6]='0-5,7-11|6' [7]='0-6,8-11|7' [9]='0-8,10-11|9')
run() {  # gpu position init seed
    local gpu=$1 p=$2 i=$3 seed=$4
    local tag="_pf_p${p}i${i}_s${seed}"
    CUDA_VISIBLE_DEVICES=$gpu python compress.py --teacher FMLM-B-LM1B --variant tied_struct \
        --groups "${GROUPS_OF[$p]}" --init "0,${i}" --steps "$STEPS" --seed "$seed" \
        --batch_size 32 --eval_every 25000 --n_eval 256 --log_every 1000 --out results/compress \
        --tag "$tag" >> "logs/compress_lm1b_tied_struct${tag}.log" 2>&1
}
if [[ $GROUP == 0 ]]; then
    run 0 7 7 0 & run 1 7 6 0 & run 2 6 7 0 & run 3 3 6 0 &
else
    run 0 9 6 0 & run 1 7 7 1 & run 2 7 6 1 & run 3 6 7 1 &
fi
wait
echo "group ${GROUP} done"
