#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python -m depth_as_time.native_attention_share evaluate --run "$root/native_attention_seed1" --variant mlp_anchor6 --checkpoint-name checkpoint_step30000.pt --n 1024 --reference "$root/quality_seed1_30000.json" --out "$root/native_attention_seed1_30000_n1024.json"
python -m depth_as_time.bundle_native_attention_long
PYTHONPATH=.:depth_as_time python -m depth_as_time.audit_generation_quality --evaluation "$root/native_attention_matched_30000_n1024.json" --text-protocol source_clean --out "$root/native_attention_matched_30000_n1024_clean_audit.json"
python - "$root" <<'PY'
import hashlib,json,os,sys,torch
from pathlib import Path
r=Path(sys.argv[1]);f=r/'native_attention_30000_features/features';real=r/'native_attention_30000_real_reference';f.mkdir(parents=True,exist_ok=False);real.mkdir(exist_ok=False)
for name in ['feature_distribution_seed20261117','attention_capacity_features','native_attention_features']:
 for row in json.loads((r/name/'summary.json').read_text())['feature_caches'].values():
  source=Path(row['path']);target=f/source.name
  if target.exists():assert hashlib.sha256(source.read_bytes()).digest()==hashlib.sha256(target.read_bytes()).digest()
  else:os.link(source,target)
os.link(r/'real_reference_mmd/reference_features.npz',real/'reference_features.npz')
a=torch.load(r/'native_attention_seed1/mlp_anchor6/checkpoint_step30000.pt',map_location='cpu',weights_only=False)
for p in [r/'attention_capacity_seed1/attention_only/checkpoint_step30000.pt',Path('depth_as_time/results/mechanism_audit/share_confirm_seed1/anchor6/checkpoint_step30000.pt'),Path('depth_as_time/results/mechanism_audit/share_confirm_seed1/anchor7/checkpoint_step30000.pt')]:
 b=torch.load(p,map_location='cpu',weights_only=False);assert torch.equal(a['generator'],b['generator'])
with (r/'native_attention_training_noise_gate30000.json').open('x') as f:json.dump({'exact_training_noise_state_all_four':True,'step':30000,'seed':1},f,indent=2)
PY
python -m depth_as_time.probe_generation_distribution --evaluations "$root/quality_seed1_30000.json" "$root/attention_capacity_seed1_30000.json" "$root/native_attention_seed1_30000_n1024.json" --calibration depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json --out "$root/native_attention_30000_features" --bootstrap 1000
python -m depth_as_time.probe_real_reference --reference "$root/lm1b_real_reference/reference_tokens.npz" --preservation "$root/native_attention_30000_features/summary.json" --out "$root/native_attention_30000_real_reference"
