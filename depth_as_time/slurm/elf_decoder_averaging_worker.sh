#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
cd /ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/elf_decoder_sources_v1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s depth_as_time/tests -q
result=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/elf_decoder_averaging_seed20261203
python -m depth_as_time.elf.probe_decoder_averaging --n 2 --out "$result/smoke"
native_n=$(python - "$result/smoke/summary.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print(64 if d['runtime']['collection_seconds'] <= 6 else 16)
PY
)
python -m depth_as_time.elf.probe_decoder_averaging --n "$native_n" --out "$result/n${native_n}"
touch "$result/SUCCESS"
