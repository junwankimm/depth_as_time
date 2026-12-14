#!/usr/bin/env bash
# Table 3 distributional columns: score the saved clean-protocol compression tokens
# (results/genppl_audit/job_241420) with the unchanged Table 2 scorer
# (late_refinement_quality.py: GPT-2 Large FP32, 2,048 held-out LM1B chunks, fixed bandwidth).
# One group per GPU; every group contains the release as 'native' for paired contrasts.
#SBATCH --job-name=table3-dist
#SBATCH --partition=beta_test
#SBATCH --account=ny_sainingxie_advancing
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/ddn/scratch/nyu/awg4562/flm/depth_as_time/logs/%x-%j.out
set -euo pipefail
if [[ ${1:-} == "" ]]; then
    source /ddn/scratch/nyu/awg4562/flm/depth_as_time/slurm/env.sh
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"
    # shellcheck disable=SC2046
    srun --ntasks=1 --gres=gpu:4 $(container_args) \
        --container-env=HF_HOME,HF_HUB_OFFLINE,TRANSFORMERS_OFFLINE,FLM_CKPT_DIR,OPENBLAS_NUM_THREADS,OMP_NUM_THREADS,MPLCONFIGDIR \
        bash depth_as_time/slurm/table3_dist.sbatch launch
    echo "end=$(date -Is)"
    exit
fi
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
root=depth_as_time/results/genppl_audit/table3_dist
if [[ $1 == launch ]]; then
    IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    pids=()
    for rank in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="${devices[$rank]}" bash "$0" worker "$rank" > "$root/worker_${rank}_${SLURM_JOB_ID}.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    echo "launch status=$status"; exit "$status"
fi
rank=$2
python -m depth_as_time.late_refinement_quality --device cuda --dataset LM1B --precision float32 \
    --batch-size 16 --tokens "$root/group${rank}_tokens.npz" --out "$root/group${rank}_quality_${SLURM_JOB_ID}.json"
echo "worker $rank done"
