#!/usr/bin/env bash
# Fresh review 1 (2026-12-04): evaluate the OWT placement factorial and the LM1B same-donor control
# with placement_factorial_eval.py (EMA; CUDA seeds 1,2,3 x 1,024 inputs; paired resampling), then score
# the same-donor samples with the unchanged Table 2/3 scorer (late_refinement_quality.py, GPT-2 Large FP32,
# fixed-bandwidth MMD, token entropy, distinct-2), with the release tokens of Table 3 as 'native'.
#   sbatch depth_as_time/slurm/owt_pf_eval.sbatch
#SBATCH --job-name=owt-pf-eval
#SBATCH --partition=beta_test
#SBATCH --account=ny_sainingxie_advancing
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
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
        bash depth_as_time/slurm/owt_pf_eval.sbatch launch
    echo "end=$(date -Is)"; exit
fi
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
cd /ddn/scratch/nyu/awg4562/flm/depth_as_time
R=results/compress/owt_tied_struct_K12_pf
A=results/compress/lm1b_tied2_alt_K12
Q=results/placement_factorial/donors_quality
mkdir -p "$Q"
skip() { for d in "$@"; do [[ -s $d/placement_eval.npz && -s $d/placement_tokens.npz ]] || echo "$d"; done; }
m() { local gpu=$1 ds=$2; shift 2; local todo; todo=$(skip "$@"); [[ -z $todo ]] && return 0
      CUDA_VISIBLE_DEVICES=$gpu PF_DATASET=$ds python placement_factorial_eval.py measure $todo; }
m 0 OWT ${R}_p4i4_s0 ${R}_p4i5_s0 &
m 1 OWT ${R}_p5i4_s0 ${R}_p5i5_s0 &
m 2 OWT ${R}_p4i4_s1 ${R}_p4i5_s1 &
m 3 OWT ${R}_p5i4_s1 ${R}_p5i5_s1 &
wait
m 0 LM1B ${A}_donors06_s0 ${A}_donors06_s1 $A
PF_DATASET=OWT python placement_factorial_eval.py summarize | tee results/placement_factorial/owt_summary.txt
python placement_factorial_eval.py summarize_donors | tee results/placement_factorial/donors_summary.txt
python - <<'PY'
import numpy as np
q = 'results/placement_factorial/donors_quality'
with np.load('results/genppl_audit/table3_dist/group1_tokens.npz') as g:
    native, alt13 = g['native'], g['lm1b_tied2_alt_K12']
a = 'results/compress/lm1b_tied2_alt_K12'
mine = np.load(f'{a}/placement_tokens.npz')['tokens']
print('alt13 token match with Table 3 archive:', float((mine == alt13).mean()))
np.savez_compressed(f'{q}/tokens.npz', native=native,
                    alt_donors06_s0=np.load(f'{a}_donors06_s0/placement_tokens.npz')['tokens'],
                    alt_donors06_s1=np.load(f'{a}_donors06_s1/placement_tokens.npz')['tokens'])
PY
[[ -s $Q/quality.json ]] || (cd .. && python -m depth_as_time.late_refinement_quality --device cuda --dataset LM1B \
    --precision float32 --batch-size 16 --tokens depth_as_time/$Q/tokens.npz --out depth_as_time/$Q/quality.json)
echo "eval done"
