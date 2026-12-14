#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
for view in raw ema; do
 out="$root/ema_${view}_seed1_105000.json"
 python -m depth_as_time.eval_component_share --run "$root/ema_refine_seed1/$view" --variants anchor6,anchor7 \
  --checkpoint-name evaluation.pt --n 1024 --batch-size 8 --seed 20261117 --quality --out "$out"
 python - "$out" "$root/quality_seed1_100000.json" <<'PY'
import hashlib,json,sys,numpy as np
from pathlib import Path
out,baseline=map(Path,sys.argv[1:]);records=[]
for v in ('anchor6','anchor7'):
 with np.load(out.with_name(out.stem+'_'+v+'.npz')) as a,np.load(baseline.with_name(baseline.stem+'_'+v+'.npz')) as b:
  assert a['teacher_tokens'].shape==(1024,128)
  np.testing.assert_array_equal(a['teacher_tokens'],b['teacher_tokens'])
  records.append({'variant':v,'teacher_array_sha256':hashlib.sha256(a['teacher_tokens'].tobytes()).hexdigest()})
assert records[0]['teacher_array_sha256']==records[1]['teacher_array_sha256']
with out.with_name(out.stem+'_teacher_pair_gate.json').open('x') as f:json.dump({'exact':True,'baseline':str(baseline),'records':records},f,indent=2)
print('Exact paired teacher tokens against100k',flush=True)
PY
 python depth_as_time/audit_generation_quality.py --evaluation "$out" --out "${out%.json}_audit.json"
 python depth_as_time/audit_generation_quality.py --evaluation "$out" --text-protocol source_clean --out "${out%.json}_clean_audit.json"
done
python - "$root" <<'PY'
import json,os,sys
from pathlib import Path
root=Path(sys.argv[1]);features=root/'ema_feature_distribution/features';features.mkdir(parents=True,exist_ok=False)
real=root/'ema_real_reference';real.mkdir(exist_ok=False)
for summary in ('objective_control_feature_distribution/summary.json','native_100000_features/summary.json'):
 old=json.loads((root/summary).read_text())
 for record in old['feature_caches'].values():
  source=Path(record['path']);target=features/source.name
  if not target.exists():os.link(source,target)
os.link(root/'objective_control_real_reference/reference_features.npz',real/'reference_features.npz')
PY
python -m depth_as_time.probe_generation_distribution \
 --evaluations "$root/quality_seed1_100000.json" "$root/ema_raw_seed1_105000.json" "$root/ema_ema_seed1_105000.json" \
 --calibration depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json \
 --out "$root/ema_feature_distribution" --bootstrap 1000
python -m depth_as_time.probe_real_reference \
 --reference "$root/lm1b_real_reference/reference_tokens.npz" --preservation "$root/ema_feature_distribution/summary.json" \
 --out "$root/ema_real_reference"
