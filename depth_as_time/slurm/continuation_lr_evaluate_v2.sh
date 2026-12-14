#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
out="$root/lr_1e_minus5_seed1_105000.json"
python -m depth_as_time.eval_component_share --run "$root/lr_1e_minus5_refine_seed1" --variants anchor6 --checkpoint-name checkpoint_step105000.pt --n 1024 --batch-size 8 --seed 20261117 --quality --out "$out"
python - "$root" <<'PY'
from pathlib import Path
import json,hashlib,numpy as np,sys
r=Path(sys.argv[1]);base=None
for stem in ('quality_seed1_100000','ema_raw_seed1_105000','lr_1e_minus5_seed1_105000'):
 with np.load(r/(stem+'_anchor6.npz')) as a:
  assert a['teacher_tokens'].shape==(1024,128)
  if base is None:base=a['teacher_tokens'].copy()
  np.testing.assert_array_equal(base,a['teacher_tokens'])
with (r/'lr_1e_minus5_seed1_105000_teacher_pair_gate.json').open('x') as f:json.dump({'exact':True,'n':1024,'teacher_array_sha256':hashlib.sha256(base.tobytes()).hexdigest()},f,indent=2)
PY
python depth_as_time/audit_generation_quality.py --evaluation "$out" --out "${out%.json}_audit.json"
python depth_as_time/audit_generation_quality.py --evaluation "$out" --text-protocol source_clean --out "${out%.json}_clean_audit.json"
python - "$root" <<'PY'
from pathlib import Path
import json,os,sys
r=Path(sys.argv[1]);f=r/'lr_feature_distribution/features';f.mkdir(parents=True,exist_ok=False)
for record in json.loads((r/'ema_feature_distribution/summary.json').read_text())['feature_caches'].values():
 p=Path(record['path']);target=f/p.name
 if not target.exists():os.link(p,target)
real=r/'lr_real_reference';real.mkdir(exist_ok=False)
os.link(r/'ema_real_reference/reference_features.npz',real/'reference_features.npz')
PY
python -m depth_as_time.probe_generation_distribution --evaluations "$root/quality_seed1_100000.json" "$root/ema_raw_seed1_105000.json" "$out" --calibration depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json --out "$root/lr_feature_distribution" --bootstrap 1000
python -m depth_as_time.probe_real_reference --reference "$root/lm1b_real_reference/reference_tokens.npz" --preservation "$root/lr_feature_distribution/summary.json" --out "$root/lr_real_reference"
python -m depth_as_time.probe_hidden_token_energy --out "$root/hidden_token_energy_n16"
