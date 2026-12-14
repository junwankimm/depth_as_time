#!/usr/bin/env bash
# Train the full-block weight-sharing students (layouts at matched storage): 150k updates each,
# one run per GPU. Run names match results/compress_eval/*.json.
#   group 0: one block shared (tied1), alternating (tied2_alt), contiguous split (tied2_split),
#            private block 6 (tied_struct _g2b6, training seed 0)
#   group 1: three blocks early/late (_g3), four untied blocks (untied K4),
#            private block 6 with training seeds 1 and 2
# Resumable: resubmitting continues each run from its last.pt.
#   sbatch depth_as_time/slurm/train_full_block.sbatch 0
#   sbatch depth_as_time/slurm/train_full_block.sbatch 1
#SBATCH --job-name=full-block
#SBATCH --partition=beta
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=06:00:00
set -euo pipefail
source depth_as_time/slurm/env.sh
GROUP=${1:?group 0 or 1}
if [[ ${2:-} == "" ]]; then
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} group=${GROUP} node=$(hostname) start=$(date -Is)"
    srun --ntasks=1 --gres=gpu:4 "${FLM_CONTAINER_ARGS[@]}" \
        bash depth_as_time/slurm/train_full_block.sbatch "${GROUP}" launch
    echo "end=$(date -Is)"; exit
fi
activate_flm
read_visible_gpus 4
worker_pids=()
STEPS=${STEPS:-150000}
run() {  # gpu log_name compress.py args...
    local gpu=$1 name=$2; shift 2
    CUDA_VISIBLE_DEVICES="${FLM_GPUS[gpu]}" python -m depth_as_time.experiments.sharing.full_block.compress \
        --teacher FMLM-B-LM1B --steps "$STEPS" --batch_size 32 --eval_every 25000 --n_eval 256 \
        --log_every 1000 --out "${FLM_OUT_DIR}/compress" "$@" >> "$FLM_LOG_DIR/compress_${name}.log" 2>&1
}
B6='0-5,7-11|6'
if [[ $GROUP == 0 ]]; then
    run 0 tied1 --variant tied1 & worker_pids+=("$!")
    run 1 tied2_alt --variant tied2_alt & worker_pids+=("$!")
    run 2 tied2_split --variant tied2_split & worker_pids+=("$!")
    run 3 g2b6 --variant tied_struct --groups "$B6" --tag _g2b6 & worker_pids+=("$!")
else
    run 0 g3 --variant tied_struct --groups '0-5|6|7-11' --tag _g3 & worker_pids+=("$!")
    run 1 untied_K4 --variant untied --K 4 & worker_pids+=("$!")
    run 2 g2b6_s1 --variant tied_struct --groups "$B6" --seed 1 --tag _g2b6_s1 & worker_pids+=("$!")
    run 3 g2b6_s2 --variant tied_struct --groups "$B6" --seed 2 --tag _g2b6_s2 & worker_pids+=("$!")
fi
wait_for_workers "${worker_pids[@]}"
echo "group ${GROUP} done"
