"""Exact existing native-attention training continuation with bounded archival storage.

Scientific checkpoint metadata stays unchanged. This execution-only driver records
its own source/parent provenance, writes atomic last every1k, and archives only80k/100k.
"""
import argparse,hashlib,json,os,time
from pathlib import Path
from depth_as_time import native_attention_share as ns
from depth_as_time import component_share as cs
from depth_as_time import refine_component_ema as R


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--steps',type=int,required=True);a=p.parse_args()
 t=cs.torch
 if not os.environ.get('SLURM_JOB_ID') or t is None or not t.cuda.is_available():raise RuntimeError('Slurm CUDA required')
 directory=a.run/'mlp_anchor6';metadata=json.loads((directory/'metadata.json').read_text());ns.validate_phase_metadata(metadata)
 for k,v in {'seed':1,'lr':1e-4,'batch_size':8,'eval_batch_size':8,'fold_batch_size':8,'lam':1.,'hidden_weight':1.,'dropout':False,'eval_n':128}.items():
  if metadata[k]!=v:raise ValueError('Scientific recipe mismatch: '+k)
 if metadata['source_sha256']!=ns.source_hashes('FMLM-B-LM1B'):raise ValueError('Original scientific sources changed')
 from depth_as_time import lens
 t.manual_seed(1);teacher=lens.load_backbone('FMLM-B-LM1B','cuda').eval().requires_grad_(False);model=ns.NativeAttentionShared(teacher,6,5,8)
 if cs.parameter_counts(model)!={'whole_model':85040186,'blocks':37830144,'trainable':37830144}:raise ValueError('Parameter counts changed')
 if {n:list(p.shape) for n,p in model.named_parameters()}!=metadata['parameter_shapes']:raise ValueError('Parameter ordering/shapes changed')
 parameters=[p for p in model.parameters() if p.requires_grad];optimizer=t.optim.Adam(parameters,lr=1e-4);generator=t.Generator(device='cuda').manual_seed(1)
 parent_hash=R.file_hash(directory/'last.pt');start,curve=cs.load_checkpoint(directory/'last.pt',model,optimizer,generator,metadata)
 if not 60000<=start<a.steps==100000:raise ValueError('Only authorized60k→100k final continuation')
 if start==60000 and parent_hash!=R.file_hash(directory/'checkpoint_step60000.pt'):raise ValueError('Initialparent is notexact60k archive')
 saved=t.load(directory/'last.pt',map_location='cpu',weights_only=False)
 R.assert_exact(R.unique_trainable(model),saved['trainable']);R.assert_exact(optimizer.state_dict(),saved['optimizer']);R.assert_exact(generator.get_state(),saved['generator']);R.assert_exact(metadata,saved['metadata']);assert start==saved['step']
 del saved
 source=directory/f'continuation_{start}_to_{a.steps}_execution.json'
 if source.exists():raise FileExistsError(source)
 cs.write_json(source,{'execution_only_storage_change':True,'scientific_checkpoint_metadata_unchanged':True,'loaded_weights_adam_rng_metadata_exact':True,'parent_checkpoint_sha256':parent_hash,'start':start,'target':a.steps,'atomic_last_every':1000,'immutable_archive_steps':[80000,100000],'original_source_sha256':metadata['source_sha256'],'continuation_source_sha256':R.file_hash(__file__),'job_id':os.environ['SLURM_JOB_ID']})
 started=time.monotonic();info={'vocab':metadata['vocab'],'length':metadata['length']}
 for step in range(start+1,a.steps+1):
  began=time.monotonic();z=t.randn(8,info['length'],info['vocab'],device='cuda',generator=generator);optimizer.zero_grad(set_to_none=True)
  loss,hidden,kl=cs.distill_loss(model,teacher,z,1.,1.)
  if not t.isfinite(loss):raise FloatingPointError('Nonfinite objective')
  loss.backward();norm=t.nn.utils.clip_grad_norm_(parameters,1.)
  if not t.isfinite(norm):raise FloatingPointError('Nonfinite gradient')
  optimizer.step();record={'step':step,'loss':float(loss.detach()),'hidden':float(hidden.detach()),'kl':float(kl.detach()),'grad_norm':float(norm),'elapsed_seconds':time.monotonic()-started,'step_seconds':time.monotonic()-began};curve.append(record)
  if step==start+1 or step%1000==0:print('mlp_anchor6',json.dumps(record),flush=True)
  if step%1000==0 or step==a.steps:
   cs.save_checkpoint(directory/'last.pt',model,optimizer,generator,step,curve,metadata);cs.write_json(directory/'curve.json',curve)
   if step in (80000,100000):
    target=directory/f'checkpoint_step{step}.pt'
    if target.exists():raise FileExistsError(target)
    os.link(directory/'last.pt',target)
 final=cs.evaluate(model,teacher,info,128,8,1000004,directory/f'eval_step{a.steps}.npz');final['step']=a.steps;cs.write_json(directory/f'eval_step{a.steps}.json',final)
 cs.write_json(directory/f'completion_step{a.steps}.json',{'step':a.steps,'checkpoint_sha256':R.file_hash(directory/f'checkpoint_step{a.steps}.pt'),'job_id':os.environ['SLURM_JOB_ID'],'generator_sha256':hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest(),'execution_manifest':str(source)})
 preserved=json.loads((a.run.parent/'native_attention_preserved_before_100k.json').read_text())
 for path,h in preserved['checkpoints'].items():assert R.file_hash(path)==h,path
 cs.write_json(a.run.parent/'native_attention_preserved_after_100k.json',{'all_archives_through60000_unchanged':True,'original_checkpoints':preserved['checkpoints'],'new_archive_steps':[80000,100000],'atomic_last_every':1000})
 print('mlp_anchor6 final',json.dumps(final),flush=True)

if __name__=='__main__':main()
