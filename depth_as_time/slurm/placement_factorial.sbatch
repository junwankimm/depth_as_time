#!/usr/bin/env bash
# Two stored blocks, 12 calls, depth clock, 150k updates, as in train_full_block.sbatch (compress.py tied_struct).
# The shared block always starts from teacher block 0 and the training stream is seed 0 unless noted,
# so runs differ only in the private block's position p and its initialization i.
# The existing run lm1b_tied_struct_K12_g2b6 (p6, init [0,6] from the auto search; seeds 0/1/2) is the
# nominated cell. Group 0: p7i7, p7i6, p6i7, p3i6 (seed 0). Group 1: p9i6 (seed 0), p7i7, p7i6, p6i7 (seed 1).
# Resumable: resubmit the same group until every run reports "done".
#SBATCH --job-name=placement-factorial
#SBATCH --partition=beta_test
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
source depth_as_time/slurm/env.sh
GROUP=${1:?group 0 or 1}
if [[ ${2:-} == "" ]]; then
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} group=${GROUP} node=$(hostname) start=$(date -Is)"
    srun --ntasks=1 --gres=gpu:4 "${FLM_CONTAINER_ARGS[@]}" \
        bash depth_as_time/slurm/placement_factorial.sbatch "${GROUP}" launch
    echo "end=$(date -Is)"; exit
fi
activate_flm
read_visible_gpus 4
worker_pids=()
STEPS=${STEPS:-150000}
declare -A GROUPS_OF=([3]='0-2,4-11|3' [6]='0-5,7-11|6' [7]='0-6,8-11|7' [9]='0-8,10-11|9')
run() {  # gpu position init seed
    local gpu=$1 p=$2 i=$3 seed=$4
    local tag="_pf_p${p}i${i}_s${seed}"
    CUDA_VISIBLE_DEVICES="${FLM_GPUS[gpu]}" python -m depth_as_time.experiments.sharing.full_block.compress --teacher FMLM-B-LM1B --variant tied_struct \
        --groups "${GROUPS_OF[$p]}" --init "0,${i}" --steps "$STEPS" --seed "$seed" \
        --batch_size 32 --eval_every 25000 --n_eval 256 --log_every 1000 --out "${FLM_OUT_DIR}/compress" \
        --tag "$tag" >> "$FLM_LOG_DIR/compress_lm1b_tied_struct${tag}.log" 2>&1
}
if [[ $GROUP == 0 ]]; then
    run 0 7 7 0 & worker_pids+=("$!"); run 1 7 6 0 & worker_pids+=("$!"); run 2 6 7 0 & worker_pids+=("$!"); run 3 3 6 0 & worker_pids+=("$!");
else
    run 0 9 6 0 & worker_pids+=("$!"); run 1 7 7 1 & worker_pids+=("$!"); run 2 7 6 1 & worker_pids+=("$!"); run 3 6 7 1 & worker_pids+=("$!");
fi
wait_for_workers "${worker_pids[@]}"
echo "group ${GROUP} done"
