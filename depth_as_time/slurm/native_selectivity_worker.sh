#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
cd /ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/native_selectivity_sources_v1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s depth_as_time/tests -q
result=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/native_selectivity_seed20261127
lm_frequency=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/mechanism_audit/share_pilot_seed0/all/initial.npz
owt_frequency=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/owt_pilot_seed0/anchor3/initial.npz
python -m depth_as_time.probe_native_selectivity --teacher FMLM-B-LM1B --n 2 \
    --frequency-reference "$lm_frequency" --out "$result/lm1b_smoke.json"
python -m depth_as_time.probe_native_selectivity --teacher FMLM-B-OWT --n 2 \
    --frequency-reference "$owt_frequency" --out "$result/owt_smoke.json"
python -m depth_as_time.probe_native_selectivity --teacher FMLM-B-LM1B --n 64 \
    --frequency-reference "$lm_frequency" --out "$result/lm1b.json"
python -m depth_as_time.probe_native_selectivity --teacher FMLM-B-OWT --n 32 \
    --frequency-reference "$owt_frequency" --out "$result/owt.json"
touch "$result/SUCCESS"
