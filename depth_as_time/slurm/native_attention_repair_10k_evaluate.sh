#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
for extra in 11 0; do
 python -m depth_as_time.native_attention_repair evaluate --run "$root/native_attention_repair_seed1" --variant "mlp6_extra$extra" --checkpoint-name checkpoint_step10000.pt --n 1024 --reference "$root/quality_seed1_10000.json" --out "$root/native_attention_repair_extra${extra}_10000_n1024.json"
done
python -m depth_as_time.bundle_native_attention_repair_10k
PYTHONPATH=.:depth_as_time python -m depth_as_time.audit_generation_quality --evaluation "$root/native_attention_repair_10000_n1024.json" --text-protocol source_clean --out "$root/native_attention_repair_10000_n1024_clean_audit.json"
python - "$root" <<'PY'
import hashlib,json,os,sys
from pathlib import Path
r=Path(sys.argv[1]);f=r/'native_attention_repair_10000_features/features';real=r/'native_attention_repair_10000_real_reference';f.mkdir(parents=True,exist_ok=False);real.mkdir(exist_ok=False)
for summary in ['native_attention_repair_features/summary.json','native_attention_features/summary.json']:
 for row in json.loads((r/summary).read_text())['feature_caches'].values():
  source=Path(row['path']);dest=f/source.name
  if not dest.exists():os.link(source,dest)
  else:assert hashlib.sha256(source.read_bytes()).digest()==hashlib.sha256(dest.read_bytes()).digest()
os.link(r/'real_reference_mmd/reference_features.npz',real/'reference_features.npz')
PY
python -m depth_as_time.probe_generation_distribution --evaluations "$root/native_attention_repair_10000_n1024.json" --calibration depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json --out "$root/native_attention_repair_10000_features" --bootstrap 1000
python -m depth_as_time.probe_real_reference --reference "$root/lm1b_real_reference/reference_tokens.npz" --preservation "$root/native_attention_repair_10000_features/summary.json" --out "$root/native_attention_repair_10000_real_reference"
