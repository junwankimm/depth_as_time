#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - <<'PY'
from pathlib import Path
import hashlib,json
r=Path('depth_as_time/results/continuation_20261103')
assert json.loads((r/'phase_smoke_real_resume_gate.json').read_text())['exact']
for p,h in json.loads((r/'phase_full_sources_v1/source_sha256.json').read_text()).items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
for pair in lm:FMLM-B-LM1B owt:FMLM-B-OWT; do
 domain=${pair%:*};teacher=${pair#*:}
 python -m depth_as_time.phase_share train --teacher "$teacher" --steps 3000 --seed 0 --checkpoint-every 500 --log-every 500 --out "$root/phase_${domain}_seed0"
done
python - "$root" <<'PY'
from pathlib import Path
import json,sys,torch
r=Path(sys.argv[1]);records={}
for domain,cut,base in [('lm',6,Path('depth_as_time/results/mechanism_audit/share_pilot_seed0')),('owt',4,r/'owt_pilot_seed0')]:
 a=torch.load(r/f'phase_{domain}_seed0/phase{cut}/checkpoint_step3000.pt',map_location='cpu',weights_only=False);b=torch.load(base/f'anchor{cut}/checkpoint_step3000.pt',map_location='cpu',weights_only=False)
 assert a['step']==b['step']==3000
 assert torch.equal(a['generator'],b['generator'])
 assert a['trainable'].keys()==b['trainable'].keys()
 assert sum(v.numel() for v in a['trainable'].values())==sum(v.numel() for v in b['trainable'].values())==11877888
 records[domain]={'same3000_training_noise_stream':True,'same_unique_trainable_parameter_count':True,'native_checkpoint':str(base/f'anchor{cut}/checkpoint_step3000.pt')}
with (r/'phase_seed0_training_pair_gate.json').open('x') as f:json.dump(records,f,indent=2)
PY
python -m depth_as_time.phase_share evaluate --run "$root/phase_lm_seed0" --variant phase6 --n 256 --quality --reference depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json --out "$root/phase_lm_seed0_3000.json"
python -m depth_as_time.phase_share evaluate --run "$root/phase_owt_seed0" --variant phase4 --n 256 --quality --reference "$root/owt_quality_seed0_3000.json" --out "$root/phase_owt_seed0_3000.json"
python - "$root" <<'PY'
from pathlib import Path
import hashlib,json,os,sys,numpy as np
r=Path(sys.argv[1])
for domain,cut,base in [('lm',6,Path('depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json')),('owt',4,r/'owt_quality_seed0_3000.json')]:
 phase=r/f'phase_{domain}_seed0_3000.json';p=json.loads(phase.read_text());b=json.loads(base.read_text());variant=f'phase{cut}';anchor=f'anchor{cut}';out=r/f'phase_{domain}_matched_quality.json'
 with np.load(phase.with_name(phase.stem+'_'+variant+'.npz')) as a,np.load(base.with_name(base.stem+'_'+anchor+'.npz')) as z:np.testing.assert_array_equal(a['teacher_tokens'],z['teacher_tokens'])
 p['models'][anchor]=b['models'][anchor]
 p['source_evaluations_sha256']={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in (phase,base)}
 p['protocol']='Read-only matched audit bundle: phase and native singleton, same exact teacher arrays and original sample order.'
 with out.open('x') as f:json.dump(p,f,indent=2)
 for v,source in [(variant,phase),(anchor,base)]:os.link(source.with_name(source.stem+'_'+v+'.npz'),out.with_name(out.stem+'_'+v+'.npz'))
PY
for domain in lm owt; do
 python depth_as_time/audit_generation_quality.py --evaluation "$root/phase_${domain}_matched_quality.json" --out "$root/phase_${domain}_matched_quality_audit.json"
 python depth_as_time/audit_generation_quality.py --evaluation "$root/phase_${domain}_matched_quality.json" --text-protocol source_clean --out "$root/phase_${domain}_matched_quality_clean_audit.json"
done
