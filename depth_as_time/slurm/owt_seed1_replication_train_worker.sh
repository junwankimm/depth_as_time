#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
replication_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/owt_seed1_replication_sources_v1
cd "$replication_sources"
export PYTHONPATH="$replication_sources"
replication_results=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
python -m unittest depth_as_time.tests.test_component_share depth_as_time.tests.test_eval_component_share depth_as_time.tests.test_commit_retention -q
python - "$replication_results" <<'PY'
from pathlib import Path
import hashlib,json,sys,torch
from depth_as_time import component_share as C,lens
from depth_as_time.refine_component_ema import assert_exact
r=Path(sys.argv[1]);teacher=lens.load_backbone('FMLM-B-OWT').eval().requires_grad_(False)
manifest=json.load(open('SOURCE_MANIFEST.json'))
for name,expected in manifest.items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected,name
checks={};noise={}
for slot in [4,5]:
 model=C.ComponentShared(teacher,f'anchor{slot}',donor=3,fold_batch_size=2,anchor_init='own')
 count=C.parameter_counts(model);assert count=={'whole_model':89422162,'blocks':11877888,'trainable':11877888}
 assert_exact(model.backbone.blocks[slot].mlp.state_dict(),teacher.blocks[slot].mlp.state_dict())
 assert_exact(model.backbone.blocks[0].mlp.state_dict(),teacher.blocks[3].mlp.state_dict())
 assert len({id(b.mlp) for b in model.backbone.blocks})==2
 old=json.load(open(r/f'owt_pilot_seed0/anchor{slot}/metadata.json'))
 expected={'teacher':'FMLM-B-OWT','variant':f'anchor{slot}','donor':3,'lr':1e-4,'lam':1.,'batch_size':2,'eval_batch_size':2,'fold_batch_size':2,'anchor_init':'own','anchor_source':None}
 for k,v in expected.items():assert old[k]==v,(k,old[k],v)
 assert old.get('hidden_weight',1.)==1.
 g=torch.Generator(device='cuda').manual_seed(1);z=torch.randn(2,1024,50258,device='cuda',generator=g)
 noise[str(slot)]=hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest();checks[str(slot)]={'parameters':count,'native_and_donor_mlp_tensors_exact':True,'matches_seed0_recipe':True}
 del z,model
assert noise['4']==noise['5']
g=torch.Generator(device='cuda').manual_seed(0);z=torch.randn(2,1024,50258,device='cuda',generator=g);oldnoise=hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest();assert oldnoise!=noise['4']
C.write_json(r/'owt_seed1_preflight.json',{'checks':checks,'seed1_first_noise_sha256':noise,'seed0_first_noise_sha256':oldnoise,'training_noise_paired_within_seed_and_different_across_seeds':True,'source_manifest_verified':True,'job_id':__import__('os').environ['SLURM_JOB_ID'],'default_flashattention_backward_retained':True})
PY
for replication_step in 3000 10000; do
 if [ ! -d "$replication_results/owt_native_seed1" ]; then
  python -m depth_as_time.component_share --teacher FMLM-B-OWT --variants anchor4,anchor5 --donor 3 --anchor-init own --steps 3000 --batch-size 2 --eval-batch-size 2 --eval-n 64 --seed 1 --lr 1e-4 --lam 1 --hidden-weight 1 --checkpoint-every 1000 --log-every 1000 --out "$replication_results/owt_native_seed1"
 else
  replication_variants=$(python - "$replication_results/owt_native_seed1" "$replication_step" <<'PY'
from pathlib import Path
import sys,torch
r=Path(sys.argv[1]);goal=int(sys.argv[2]);todo=[]
for name in ['anchor4','anchor5']:
 if (r/name/f'checkpoint_step{goal}.pt').exists():continue
 last=r/name/'last.pt'
 if not last.exists():todo.append(name);continue
 step=torch.load(last,map_location='cpu',weights_only=False)['step']
 if step>goal:raise RuntimeError('Required immutable checkpoint was not archived before advancement')
 if step<goal:todo.append(name)
print(','.join(todo))
PY
)
  if [ -n "$replication_variants" ]; then
   python -m depth_as_time.component_share --teacher FMLM-B-OWT --variants "$replication_variants" --donor 3 --anchor-init own --steps "$replication_step" --batch-size 2 --eval-batch-size 2 --eval-n 64 --seed 1 --lr 1e-4 --lam 1 --hidden-weight 1 --checkpoint-every 1000 --log-every 1000 --resume --out "$replication_results/owt_native_seed1"
  fi
 fi
 python - "$replication_results" "$replication_step" <<'PY'
from pathlib import Path
import hashlib,json,os,sys,torch
from depth_as_time.component_share import write_json
r=Path(sys.argv[1]);step=int(sys.argv[2]);states={};hashes={}
for name in ['anchor4','anchor5']:
 directory=r/'owt_native_seed1'/name;archive=directory/f'checkpoint_step{step}.pt'
 source=archive if archive.exists() else directory/'last.pt';state=torch.load(source,map_location='cpu',weights_only=False)
 assert state['step']==step and state['metadata']['seed']==1 and state['metadata']['variant']==name
 assert sum(x.numel() for x in state['trainable'].values())==11877888
 if not archive.exists():os.link(source,archive)
 states[name]=state['generator'];h=hashlib.sha256()
 with open(archive,'rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 hashes[name]=h.hexdigest()
assert torch.equal(states['anchor4'],states['anchor5'])
write_json(r/f'owt_seed1_checkpoint_gate_{step}.json',{'step':step,'seed':1,'same_training_generator_state_across_anchors':True,'trainable_count_each':11877888,'immutable_checkpoint_sha256':hashes,'job_id':os.environ['SLURM_JOB_ID'],'resume_scope':'Exact serialized weights/Adam/generator; default backward kernel is not bitwise deterministic.'})
PY
done
