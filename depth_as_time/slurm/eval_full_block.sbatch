#!/usr/bin/env bash
# Fidelity and sample evaluation of the full-block weight-sharing students (eval_compress.py: EMA weights,
# CUDA seeds 1-3 x 1,024 inputs, batch 64). Writes compress_eval/lm1b_c.json (training seed 0)
# and compress_eval/lm1b_seeds.json (private block 6, seeds 1 and 2), which
# genppl_stage_a.sbatch reads to check that it regenerates the same samples.
#   sbatch depth_as_time/slurm/eval_full_block.sbatch
#SBATCH --job-name=full-block-eval
#SBATCH --partition=beta_test
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
set -euo pipefail
source depth_as_time/slurm/env.sh
if [[ ${1:-} == "" ]]; then
    export HF_HUB_OFFLINE=1
    srun "${FLM_CONTAINER_ARGS[@]}" bash depth_as_time/slurm/eval_full_block.sbatch worker
    exit
fi
activate_flm
C="${FLM_OUT_DIR}/compress"
E="python -m depth_as_time.experiments.sharing.full_block.eval_compress --teacher FMLM-B-LM1B"
$E --out "${FLM_OUT_DIR}/compress_eval/lm1b_c.json" --runs \
    "$C/lm1b_tied1_K12" "$C/lm1b_tied2_alt_K12" "$C/lm1b_tied2_split_K12" \
    "$C/lm1b_tied_struct_K12_g2b6" "$C/lm1b_tied_struct_K12_g3" "$C/lm1b_untied_K4"
$E --out "${FLM_OUT_DIR}/compress_eval/lm1b_seeds.json" --runs \
    "$C/lm1b_tied_struct_K12_g2b6_s1" "$C/lm1b_tied_struct_K12_g2b6_s2"
echo "eval done"
