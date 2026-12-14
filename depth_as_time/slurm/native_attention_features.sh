#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python -m depth_as_time.native_attention_share evaluate --run "$root/native_attention_seed1" --variant mlp_anchor6 --checkpoint-name checkpoint_step10000.pt --n 1024 --reference "$root/quality_seed1_10000.json" --out "$root/native_attention_seed1_10000_n1024.json"
python - "$root" <<'PY'
import hashlib,json,os,sys
from pathlib import Path
r=Path(sys.argv[1]);f=r/'native_attention_features/features';real=r/'native_attention_real_reference';f.mkdir(parents=True,exist_ok=False);real.mkdir(exist_ok=False)
for name in ['feature_distribution_seed20261117','attention_capacity_features']:
 for row in json.loads((r/name/'summary.json').read_text())['feature_caches'].values():
  source=Path(row['path']);target=f/source.name
  if target.exists():assert hashlib.sha256(source.read_bytes()).digest()==hashlib.sha256(target.read_bytes()).digest()
  else:os.link(source,target)
os.link(r/'real_reference_mmd/reference_features.npz',real/'reference_features.npz')
PY
python -m depth_as_time.probe_generation_distribution --evaluations "$root/quality_seed1_10000.json" "$root/attention_capacity_seed1_10000.json" "$root/native_attention_seed1_10000_n1024.json" --calibration depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json --out "$root/native_attention_features" --bootstrap 1000
python -m depth_as_time.probe_real_reference --reference "$root/lm1b_real_reference/reference_tokens.npz" --preservation "$root/native_attention_features/summary.json" --out "$root/native_attention_real_reference"
