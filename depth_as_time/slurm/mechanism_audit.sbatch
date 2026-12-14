#!/usr/bin/env bash
# Submit from repository root; pass smoke (default) or pilot.
# sbatch --account=ny_sainingxie_advancing depth_as_time/slurm/mechanism_audit.sbatch smoke
# sbatch --account=ny_sainingxie_advancing --time=00:30:00 depth_as_time/slurm/mechanism_audit.sbatch pilot
#SBATCH --job-name=dat-mechanism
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
mode=${1:-smoke}
case "$mode" in smoke|pilot) ;; *) echo 'Expected smoke or pilot' >&2; exit 2 ;; esac
out="${FLM_ROOT}/depth_as_time/results/mechanism_audit/${mode}-${SLURM_JOB_ID}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
git -C "$FLM_ROOT" rev-parse HEAD > "$out/git-head.txt"
git -C "$FLM_ROOT" status --short > "$out/git-status.txt"
srun --container-image="$CONTAINER_SQSH" \
    --container-mounts="$CONTAINER_MOUNTS" --container-workdir="$FLM_ROOT" \
    --no-container-mount-home \
    --container-env=HF_HOME,TORCH_HOME,PIP_CACHE_DIR,XDG_CACHE_HOME,TRITON_CACHE_DIR,MPLCONFIGDIR,FLM_CKPT_DIR \
    bash -s -- "$FLM_ROOT" "$FLM_VENV" "$out" "$mode" "$CONTAINER_SQSH" <<'INNER'
set -euo pipefail
root=$1
venv=$2
out=$3
mode=$4
container_image=$5
source "$venv/bin/activate"
cd "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
python - "$out" "$mode" "$venv" "$container_image" <<'PY'
import hashlib, json, os, pathlib, sys, tarfile, torch
root = pathlib.Path.cwd()
files = sorted(p for p in root.rglob('*.py') if '.git' not in p.parts and '__pycache__' not in p.parts)
files += [root / 'depth_as_time/slurm/mechanism_audit.sbatch', root / 'depth_as_time/slurm/env.sh']
image = pathlib.Path(sys.argv[4])
manifest = {'mode': sys.argv[2], 'slurm_job_id': os.environ['SLURM_JOB_ID'],
            'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(),
            'venv': sys.argv[3], 'container': {'path': str(image), 'bytes': image.stat().st_size,
                                             'mtime_ns': image.stat().st_mtime_ns},
            'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
(pathlib.Path(sys.argv[1]) / 'manifest.json').write_text(json.dumps(manifest, indent=2))
with tarfile.open(pathlib.Path(sys.argv[1]) / 'source.tar.gz', 'x:gz') as archive:
    for p in files:
        archive.add(p, arcname=str(p.relative_to(root)))
PY
python -m unittest discover -s depth_as_time/tests -v
if [[ "$mode" == smoke ]]; then
    python depth_as_time/elf/probe_pipeline.py --n 2 --bs 1 --steps 8 \
        --restarts 0,2,4,6 --context-cuts 0,6,12 --out "$out/elf_pipeline.json"
    python depth_as_time/probe_transition.py --n-samples 3 --batch-size 2 \
        --recipients 5,6,7 --donors 5,6,7 --oracle-norm-match --out "$out/lm1b_transition.json"
    for model in elf lm1b; do
        python depth_as_time/probe_time_calibration.py --model "$model" --n 12 --tokens 8 \
            --feature_dim 16 --teacher_steps 8 --fractions 0,0.5,1 --out "$out/${model}_time.json"
    done
else
    python depth_as_time/elf/probe_pipeline.py --n 16 --bs 2 --steps 64 \
        --restarts 0,8,16,32,48 --context-cuts 0,4,8,12 --out "$out/elf_pipeline.json"
    python depth_as_time/probe_transition.py --n-samples 16 --batch-size 2 \
        --recipients 2,5,6,7,10 --donors all --oracle-norm-match --out "$out/lm1b_transition.json"
    for model in elf lm1b; do
        python depth_as_time/probe_time_calibration.py --model "$model" --n 64 --tokens 32 \
            --out "$out/${model}_time.json"
    done
fi
date -Is > "$out/SUCCESS"
INNER
