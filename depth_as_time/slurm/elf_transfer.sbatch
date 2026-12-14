#!/usr/bin/env bash
#SBATCH --job-name=elf-depth-transfer
#SBATCH --partition=beta_test
#SBATCH --account=ny_sainingxie_advancing
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:08:00
#SBATCH --no-requeue
#SBATCH --output=/ddn/scratch/nyu/awg4562/flm/depth_as_time/logs/%x-%j.out
set -euo pipefail

if [[ $# == 0 || ${1:-} == confirm || ${1:-} == diagnose || ${1:-} == means || ${1:-} == simplify || ${1:-} == fixed || ${1:-} == geometry ]]; then
    source depth_as_time/slurm/env.sh
    export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
    srun --ntasks=1 --gres=gpu:4 $(container_args) \
        --container-env=HF_HOME,HF_HUB_OFFLINE,OPENBLAS_NUM_THREADS,OMP_NUM_THREADS \
        bash depth_as_time/slurm/elf_transfer.sbatch launch "${1:-pilot}"
    exit
fi

source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
root="depth_as_time/results/elf_transfer/gpu_${SLURM_JOB_ID}"
mkdir -p "$root"
if [[ $1 == launch ]]; then
    python -c 'import torch; assert torch.cuda.device_count() == 4'
    IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    if [[ ${#devices[@]} != 4 ]]; then exit 1; fi
    modes=(primary controls analysis sharing)
    sizes=(256 128 32 64)
    seed=63241
    if [[ $2 == confirm ]]; then
        modes=(latent primary analysis qwen)
        sizes=(256 256 48 256)
        seed=63242
    fi
    if [[ $2 == diagnose ]]; then
        modes=(controls latent qwen_decoder qwen_shifted)
        sizes=(256 256 256 256)
        seed=63242
    fi
    if [[ $2 == means ]]; then
        modes=(mean_first mean_second qwen_mean qwen_pilot_mean)
        sizes=(256 256 256 256)
        seed=63243
    fi
    if [[ $2 == simplify ]]; then
        modes=(simplify_first simplify_second qwen_simplify_first qwen_simplify_second)
        sizes=(256 256 256 256)
        seed=63243
    fi
    if [[ $2 == fixed ]]; then
        modes=(fixed_first fixed_second qwen_fixed_first qwen_fixed_second)
        sizes=(256 256 256 256)
        seed=63245
    fi
    if [[ $2 == geometry ]]; then
        modes=(geometry_student_first geometry_teacher_first geometry_student_second geometry_teacher_second)
        sizes=(256 32 256 32)
        seed=76101
    fi
    pids=()
    for rank in 0 1 2 3; do
        mode="${modes[$rank]}"
        CUDA_VISIBLE_DEVICES="${devices[$rank]}" bash "$0" "$mode" "${sizes[$rank]}" "$seed" "$2" > "$root/$mode.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do
        wait "$pid" || status=1
    done
    exit "$status"
fi

mode=$1 n=$2 seed=$3 protocol=$4
python -c 'import torch; assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(), flush=True)'
if [[ $mode == geometry_* ]]; then
    if [[ $mode == *_second ]]; then seed=$((seed + 2)); fi
    role=${mode#geometry_}
    python -m depth_as_time.elf.probe_depth_geometry "${role%_*}" --seed "$seed" --out "$root/$mode.json"
    exit
fi
if [[ $mode == qwen ]]; then
    while [[ ! -f "$root/latent/summary.json" ]]; do sleep 2; done
    python -m depth_as_time.late_refinement_quality --device cuda --dataset ELF --precision bfloat16 \
        --threads 3 --batch-size 2 --scorer-path /ddn/scratch/nyu/awg4562/models/Qwen3-0.6B \
        --names native latent_plus latent_0.1 --tokens "$root/latent/tokens.npz" --out "$root/qwen_quality.json"
    exit
fi
if [[ $mode == qwen_decoder || $mode == qwen_shifted ]]; then
    refs=depth_as_time/results/elf_transfer/gpu_241185
    set=(primary native gain_0.1)
    if [[ $mode == qwen_shifted ]]; then set=(latent native latent_plus latent_shifted); fi
    python -m depth_as_time.late_refinement_quality --device cuda --dataset ELF --precision bfloat16 \
        --threads 3 --batch-size 2 --scorer-path /ddn/scratch/nyu/awg4562/models/Qwen3-0.6B \
        --names "${set[@]:1}" --tokens "$refs/${set[0]}/tokens.npz" --out "$root/${mode}_quality.json"
    exit
fi
if [[ $mode == qwen_mean || $mode == qwen_pilot_mean ]]; then
    tokens="$root/mean_first/tokens.npz"
    names=(native latent_plus mean_0.1 mean_0.2 previous_mean)
    if [[ $mode == qwen_pilot_mean ]]; then
        tokens=depth_as_time/results/elf_transfer/gpu_241186/latent/tokens.npz
        names=(native latent_plus latent_gaussian latent_sequence_mean)
    fi
    while [[ ! -f "$(dirname "$tokens")/summary.json" ]]; do sleep 2; done
    python -m depth_as_time.late_refinement_quality --device cuda --dataset ELF --precision bfloat16 \
        --threads 3 --batch-size 2 --scorer-path /ddn/scratch/nyu/awg4562/models/Qwen3-0.6B \
        --names "${names[@]}" --tokens "$tokens" --out "$root/${mode}_quality.json"
    exit
fi
if [[ $mode == mean_first || $mode == mean_second ]]; then
    if [[ $mode == mean_second ]]; then seed=$((seed + 1)); fi
    python -m depth_as_time.elf.probe_transfer latent --seed "$seed" --n "$n" --batch 4 \
        --threads 3 --latent-mean --out "$root/$mode"
    python -m depth_as_time.late_refinement_quality --device cuda --dataset ELF \
        --threads 3 --batch-size 4 --tokens "$root/$mode/tokens.npz" --out "$root/$mode/quality.json"
    exit
fi
if [[ $mode == simplify_* || $mode == fixed_* ]]; then
    if [[ $mode == *_second ]]; then seed=$((seed + 1)); fi
    python -m depth_as_time.elf.probe_transfer "${mode%_*}" --seed "$seed" --n "$n" --batch 4 \
        --threads 3 --out "$root/$mode"
    python -m depth_as_time.late_refinement_quality --device cuda --dataset ELF \
        --threads 3 --batch-size 4 --tokens "$root/$mode/tokens.npz" --out "$root/$mode/quality.json"
    exit
fi
if [[ $mode == qwen_simplify_* || $mode == qwen_fixed_* ]]; then
    tokens="$root/${mode#qwen_}/tokens.npz"
    while [[ ! -f "$(dirname "$tokens")/summary.json" ]]; do sleep 2; done
    python -m depth_as_time.late_refinement_quality --device cuda --dataset ELF --precision bfloat16 \
        --threads 3 --batch-size 2 --scorer-path /ddn/scratch/nyu/awg4562/models/Qwen3-0.6B \
        --tokens "$tokens" --out "$root/${mode}_quality.json"
    exit
fi
extra=()
if [[ $mode == sharing ]]; then extra+=(--isolate); fi
if [[ $mode == latent && $protocol == confirm ]]; then extra+=(--latent-controls); fi
if [[ $mode == latent && $protocol == diagnose ]]; then extra+=(--latent-baselines); fi
if [[ $mode == controls && $protocol == diagnose ]]; then extra+=(--control-gain 0.1); fi
python -m depth_as_time.elf.probe_transfer "$mode" --seed "$seed" --n "$n" --batch 4 \
    --threads 3 "${extra[@]}" --out "$root/$mode"
if [[ $mode == primary || $mode == controls || $mode == latent ]]; then
    python -m depth_as_time.late_refinement_quality --device cuda --dataset ELF \
        --threads 3 --batch-size 4 --tokens "$root/$mode/tokens.npz" --out "$root/$mode/quality.json"
fi
if [[ $mode == sharing ]]; then
    python -m depth_as_time.elf.probe_transfer width --n "$n" --batch 4 \
        --threads 3 --out "$root/width"
    python -m depth_as_time.elf.probe_transfer local --n "$n" --batch 4 --isolate \
        --threads 3 --out "$root/local"
fi
if [[ $mode == analysis && $protocol == pilot ]]; then
    python -m depth_as_time.elf.probe_transfer latent --n 128 --batch 4 \
        --threads 3 --out "$root/latent"
    python -m depth_as_time.late_refinement_quality --device cuda --dataset ELF \
        --threads 3 --batch-size 4 --tokens "$root/latent/tokens.npz" --out "$root/latent/quality.json"
fi
