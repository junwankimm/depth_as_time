#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - <<'PY'
from pathlib import Path
import hashlib,json,os
r=Path('depth_as_time/results/continuation_20261103')
for p,h in json.loads((r/'phase_10000_sources_v1/source_sha256.json').read_text()).items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
for arm in ('original','continuation'):
 out=r/f'phase_continue_parity_{arm}';out.mkdir();(out/'phase6').mkdir()
 os.link(r/'phase_lm_seed0/args.json',out/'args.json')
 os.link(r/'phase_lm_seed0/phase6/metadata.json',out/'phase6/metadata.json')
 source=r/'phase_lm_seed0/phase6/checkpoint_step3000.pt'
 for name in ('last.pt','checkpoint_step3000.pt'):os.link(source,out/'phase6'/name)
PY
python -m depth_as_time.phase_share train --teacher FMLM-B-LM1B --steps 3010 --seed 0 --checkpoint-every 10 --log-every 10 --resume --out "$root/phase_continue_parity_original"
python -m depth_as_time.continue_phase_share --run "$root/phase_continue_parity_continuation" --variant phase6 --steps 3010 --checkpoint-every 10 --log-every 10
python - "$root" <<'PY'
from pathlib import Path
import json,sys,torch
from depth_as_time.refine_component_ema import assert_exact
r=Path(sys.argv[1]);a=torch.load(r/'phase_continue_parity_original/phase6/last.pt',map_location='cpu',weights_only=False);b=torch.load(r/'phase_continue_parity_continuation/phase6/last.pt',map_location='cpu',weights_only=False)
for k in ('trainable','optimizer','generator','step','metadata'):assert_exact(a[k],b[k])
for x,y in zip(a['curve'][-10:],b['curve'][-10:]):
 for k in ('step','loss','hidden','kl','grad_norm'):assert_exact(x[k],y[k])
with (r/'phase_continuation_real_parity_gate.json').open('x') as f:json.dump({'exact':True,'from_step':3000,'to_step':3010,'matched':'Original phase driver versus archival continuation helper'},f,indent=2)
PY
python -m depth_as_time.continue_phase_share --run "$root/phase_lm_seed0" --variant phase6 --steps 10000
python -m depth_as_time.continue_phase_share --run "$root/phase_owt_seed0" --variant phase4 --steps 10000
python - "$root" <<'PY'
from pathlib import Path
import json,sys,torch
r=Path(sys.argv[1]);records={}
for domain,cut,base in [('lm',6,Path('depth_as_time/results/mechanism_audit/share_pilot_seed0')),('owt',4,r/'owt_pilot_seed0')]:
 a=torch.load(r/f'phase_{domain}_seed0/phase{cut}/checkpoint_step10000.pt',map_location='cpu',weights_only=False);b=torch.load(base/f'anchor{cut}/checkpoint_step10000.pt',map_location='cpu',weights_only=False)
 assert a['step']==b['step']==10000 and torch.equal(a['generator'],b['generator'])
 assert sum(v.numel() for v in a['trainable'].values())==sum(v.numel() for v in b['trainable'].values())==11877888
 assert all((r/f'phase_{domain}_seed0/phase{cut}/checkpoint_step{step}.pt').exists() for step in range(3000,10001,1000))
 records[domain]={'same10000_training_noise_stream':True,'same_unique_trainable_parameter_count':True,'immutable_every1000':True}
with (r/'phase_seed0_10000_training_pair_gate.json').open('x') as f:json.dump(records,f,indent=2)
PY
