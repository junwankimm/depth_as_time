#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
cd /ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/elf_decoder_sources_v1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m depth_as_time.elf.probe_decoder_averaging --n 64 --seed 20261205 \
    --out /ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/elf_decoder_averaging_seed20261205_n64
