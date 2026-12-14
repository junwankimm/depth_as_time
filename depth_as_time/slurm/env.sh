# Source from the repository root for Slurm and worker settings.
export FLM_ROOT="$(pwd -P)"
export FLM_CKPT_DIR="${FLM_CKPT_DIR:-$FLM_ROOT/checkpoints}"
export FLM_DATA_DIR="${FLM_DATA_DIR:-$FLM_ROOT/data}"
export FLM_OUT_DIR="${FLM_OUT_DIR:-$FLM_ROOT/outputs/depth_as_time}"
export FLM_LOG_DIR="${FLM_LOG_DIR:-$FLM_OUT_DIR/logs}"
export HF_HOME="${HF_HOME:-$FLM_ROOT/.cache/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$FLM_ROOT/.cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
mkdir -p "$FLM_OUT_DIR" "$FLM_LOG_DIR"

FLM_CONTAINER_ARGS=()
if [[ -n ${FLM_CONTAINER_IMAGE:-} ]]; then
    FLM_CONTAINER_ARGS=(
        "--container-image=$FLM_CONTAINER_IMAGE"
        "--container-mounts=${FLM_CONTAINER_MOUNTS:-$FLM_ROOT:$FLM_ROOT}"
        "--container-workdir=$FLM_ROOT"
        --no-container-mount-home
        --container-env=FLM_ROOT,FLM_OUT_DIR,FLM_CKPT_DIR,FLM_DATA_DIR,FLM_LOG_DIR,FLM_VENV,FLM_QWEN_PATH,HF_HOME,HF_HUB_OFFLINE,TRANSFORMERS_OFFLINE,XDG_CACHE_HOME,MPLCONFIGDIR,OPENBLAS_NUM_THREADS,OMP_NUM_THREADS,TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
    )
fi

activate_flm() {
    if [[ -n ${FLM_VENV:-} ]]; then
        source "$FLM_VENV/bin/activate"
    fi
}

read_visible_gpus() {
    IFS=, read -r -a FLM_GPUS <<< "${CUDA_VISIBLE_DEVICES:?Slurm must assign visible GPUs}"
    if [[ ${#FLM_GPUS[@]} != "$1" ]]; then
        echo "Expected $1 visible GPUs, got $CUDA_VISIBLE_DEVICES" >&2
        return 1
    fi
}

wait_for_workers() {
    local pid status=0
    for pid in "$@"; do
        wait "$pid" || status=1
    done
    return "$status"
}
