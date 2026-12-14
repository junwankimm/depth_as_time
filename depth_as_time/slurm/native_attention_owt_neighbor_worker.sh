#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
owt_neighbor_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/native_attention_owt_neighbor_sources_v1
cd "$owt_neighbor_sources"
export PYTHONPATH="$owt_neighbor_sources:$owt_neighbor_sources/depth_as_time"
python - <<'VERIFY'
import json,hashlib
from pathlib import Path
for p,h in json.load(open('source_sha256.json')).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
VERIFY
root=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
case "$1" in
 train)
 python -m unittest depth_as_time.tests.test_native_attention_owt_neighbor
 if [[ ! -f "$root/native_attention_owt_neighbor_smoke_gate.json" ]]; then python -m depth_as_time.probe_native_attention_owt_neighbor_smoke; fi
 python -m depth_as_time.run_native_attention_owt_neighbor
 ;;
 evaluate)
 for step in 3000 10000; do
 if [[ ! -f "$root/native_attention_owt_neighbor_seed1_${step}.json" ]]; then
 python -m depth_as_time.native_attention_owt_neighbor evaluate --run "$root/native_attention_owt_neighbor_seed1" --variant mlp_anchor5 --checkpoint-name "checkpoint_step${step}.pt" --n 256 --reference "$root/owt_native_seed1_10000.json" --out "$root/native_attention_owt_neighbor_seed1_${step}.json"
 fi
 if [[ ! -f "$root/native_attention_owt_neighbor_matched_${step}.json" ]]; then python -m depth_as_time.bundle_native_attention_owt_neighbor --step "$step" --root "$root"; fi
 python -m depth_as_time.summarize_commit_retention --covariates "$root/native_attention_owt_neighbor_covariates_n256.npz" --first "$root/native_attention_owt_neighbor_matched_${step}_mlp_anchor4.npz" --second "$root/native_attention_owt_neighbor_matched_${step}_mlp_anchor5.npz" --frequency-reference "$root/owt_pilot_seed0/anchor3/initial.npz" --transition 5 --special-ids 50256 --out "$root/native_attention_owt_neighbor_retention_${step}.json"
 done
 ;;
 *) exit 2 ;;
esac
