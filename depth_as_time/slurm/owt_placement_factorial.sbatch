#!/usr/bin/env bash
# ACL fresh review 1 (2026-12-04).
# Groups 0/1: OWT full-block placement factorial, same design as the LM1B Table 4 factorial.
#   Two stored blocks, 12 calls, 150k updates, OWT recipe of results/compress/owt_tied_struct_K12
#   (batch 4, lr 1e-4, warmup 2000, EMA .999). Shared block starts from teacher block 0; the private
#   block sits at position p in {4 (nominated), 5 (successor)} and starts from teacher block i in {4, 5}.
#   Group 0 = training seed 0, group 1 = training seed 1.
# Group 2: LM1B same-donor control for Table 3 (alternating reuse, init teacher blocks {0, 6}, seeds 0/1,
#   Table 3 recipe) on GPUs 0-1, plus the FLM within-pass readouts (flm_within_pass.py) on GPUs 2-3.
# Resumable (compress.py resumes from last.pt); resubmit the same group until every run reports "done".
#   sbatch depth_as_time/slurm/owt_placement_factorial.sbatch 0
#SBATCH --job-name=owt-pf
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
GROUP=${1:?group 0, 1 or 2}
if [[ ${2:-} == "" ]]; then
    source /ddn/scratch/nyu/awg4562/flm/depth_as_time/slurm/env.sh
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} group=${GROUP} node=$(hostname) start=$(date -Is)"
    # shellcheck disable=SC2046
    srun --ntasks=1 --gres=gpu:4 $(container_args) \
        --container-env=HF_HOME,HF_HUB_OFFLINE,FLM_CKPT_DIR,OPENBLAS_NUM_THREADS,OMP_NUM_THREADS,MPLCONFIGDIR \
        bash depth_as_time/slurm/owt_placement_factorial.sbatch "${GROUP}" launch
    echo "end=$(date -Is)"; exit
fi
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
cd /ddn/scratch/nyu/awg4562/flm/depth_as_time
STEPS=${STEPS:-150000}
declare -A GROUPS_OF=([4]='0-3,5-11|4' [5]='0-4,6-11|5')
run_owt() {  # gpu position init seed
    local gpu=$1 p=$2 i=$3 seed=$4
    local tag="_pf_p${p}i${i}_s${seed}"
    CUDA_VISIBLE_DEVICES=$gpu python compress.py --teacher FMLM-B-OWT --variant tied_struct \
        --groups "${GROUPS_OF[$p]}" --init "0,${i}" --steps "$STEPS" --seed "$seed" \
        --batch_size 4 --lr 1e-4 --warmup 2000 --ema 0.999 --eval_every 25000 --n_eval 128 \
        --log_every 1000 --tokenizer openai-community/gpt2 --out results/compress \
        --tag "$tag" >> "logs/compress_owt_tied_struct${tag}.log" 2>&1
}
run_alt() {  # gpu seed
    local gpu=$1 seed=$2
    local tag="_donors06_s${seed}"
    CUDA_VISIBLE_DEVICES=$gpu python compress.py --teacher FMLM-B-LM1B --variant tied2_alt \
        --init 0,6 --steps "$STEPS" --seed "$seed" --batch_size 32 --eval_every 25000 --n_eval 256 \
        --log_every 1000 --out results/compress --tag "$tag" >> "logs/compress_lm1b_tied2_alt${tag}.log" 2>&1
}
run_flm() {  # gpu dataset n batch
    local gpu=$1 ds=$2 n=$3 b=$4
    [[ -s results/flm_within_pass/${ds}.npz ]] && return 0
    CUDA_VISIBLE_DEVICES=$gpu python flm_within_pass.py --dataset "$ds" --n "$n" --batch "$b" \
        >> "logs/flm_within_pass_${ds}.log" 2>&1
}
if [[ $GROUP == 0 ]]; then
    run_owt 0 4 4 0 & run_owt 1 4 5 0 & run_owt 2 5 4 0 & run_owt 3 5 5 0 &
elif [[ $GROUP == 1 ]]; then
    run_owt 0 4 4 1 & run_owt 1 4 5 1 & run_owt 2 5 4 1 & run_owt 3 5 5 1 &
else
    run_alt 0 0 & run_alt 1 1 & run_flm 2 LM1B 512 16 & run_flm 3 OWT 256 4 &
fi
wait
echo "group ${GROUP} done"
