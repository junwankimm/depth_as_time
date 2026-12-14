#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - <<'PY'
from pathlib import Path
import json,hashlib
r=Path('depth_as_time/results/continuation_20261103')
assert json.loads((r/'lr_smoke_exact_resume_gate.json').read_text())['exact']
for p,h in json.loads((r/'lr_training_sources_v1/source_sha256.json').read_text()).items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
if [[ ! -e "$root/lr_1e_minus5_refine_seed1" ]]; then
 python -m depth_as_time.fork_component_lr --source depth_as_time/results/mechanism_audit/share_confirm_seed1 --checkpoint-name checkpoint_step100000.pt --variant anchor6 --lr 1e-5 --out "$root/lr_1e_minus5_refine_seed1"
fi
python -m depth_as_time.component_share --variants anchor6 --steps 105000 --seed 1 --batch-size 8 --eval-batch-size 8 --eval-n 128 --hidden-weight 1 --lr 1e-5 --checkpoint-every 1000 --log-every 1000 --resume --out "$root/lr_1e_minus5_refine_seed1"
python - "$root" <<'PY'
from pathlib import Path
import hashlib,json,shutil,sys,torch
r=Path(sys.argv[1]);run=r/'lr_1e_minus5_refine_seed1';p=run/'anchor6/last.pt';ck=torch.load(p,map_location='cpu',weights_only=False)
assert ck['step']==105000 and ck['metadata']['lr']==1e-5
control=torch.load(r/'ema_refine_seed1/anchor6/last.pt',map_location='cpu',weights_only=False)
assert torch.equal(ck['generator'],control['generator'])
fork=json.loads((run/'lr_fork.json').read_text())
assert hashlib.sha256(Path(fork['source']).read_bytes()).hexdigest()==fork['source_sha256']
archive=p.with_name('checkpoint_step105000.pt')
with archive.open('xb') as f, p.open('rb') as source:shutil.copyfileobj(source,f)
with (run/'completion.json').open('x') as f:json.dump({'step':105000,'generator_exact_to_raw_high_lr_control':True,'source_unchanged':True,'checkpoint_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'job_id':__import__('os').environ['SLURM_JOB_ID']},f,indent=2)
PY
