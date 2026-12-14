"""Actual teacher-source/count/fold and8-versus3+5 exact restore gate."""
import gc,json,os,time
from pathlib import Path
from depth_as_time import native_attention_repair as m
from depth_as_time import lens
cs,R,t=m.cs,m.R,m.cs.torch

def main():
 if not os.environ.get('SLURM_JOB_ID') or not t.cuda.is_available():raise RuntimeError('Slurm GPU required')
 out=Path('depth_as_time/results/continuation_20261103/native_attention_repair_smoke');out.mkdir(exist_ok=False)
 teacher=lens.load_backbone('FMLM-B-LM1B','cuda').eval().requires_grad_(False)
 info={'length':teacher.config.model.length,'vocab':teacher.vocab_size}
 fold=cs.fold_gate(teacher,info,8,900002,8);rows=[]
 for extra in (11,0):
  model=m.NativeAttentionRepair(teacher,extra,8);gate=m.initialization_gate(model,teacher)
  assert gate['parameters']=={'whole_model':89762618,'blocks':42552576,'trainable':42552576}
  metadata={**m.architecture_metadata(extra),'seed':1,'batch_size':8,'source_sha256':m.source_hashes('FMLM-B-LM1B')}
  m.validate_phase_metadata(metadata)
  params=[p for p in model.parameters() if p.requires_grad];opt=t.optim.Adam(params,lr=1e-4);gen=t.Generator(device='cuda').manual_seed(1)
  losses=[];times=[]
  def step():
   began=time.monotonic();z=t.randn(8,info['length'],info['vocab'],device='cuda',generator=gen);opt.zero_grad(set_to_none=True)
   loss,h,kl=cs.distill_loss(model,teacher,z,1.,1.);assert t.isfinite(loss);loss.backward();norm=t.nn.utils.clip_grad_norm_(params,1.);assert t.isfinite(norm);opt.step()
   row=[float(v.detach()) for v in (loss,h,kl,norm)];times.append(time.monotonic()-began);return row
  path=out/f'extra{extra}_step3.pt';final=out/f'extra{extra}_step8.pt'
  for i in range(1,9):
   losses.append(step())
   if i==3:cs.save_checkpoint(path,model,opt,gen,3,losses.copy(),metadata)
  cs.save_checkpoint(final,model,opt,gen,8,losses.copy(),metadata)
  start,curve=cs.load_checkpoint(path,model,opt,gen,metadata);assert start==3
  for i in range(3,8):R.assert_exact(step(),losses[i])
  ck=t.load(final,map_location='cpu',weights_only=False)
  for n,p in R.unique_trainable(model).items():R.assert_exact(p.cpu(),ck['trainable'][n])
  def cpu(x):
   if t.is_tensor(x):return x.cpu()
   if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
   if isinstance(x,list):return [cpu(v) for v in x]
   return x
  R.assert_exact(cpu(opt.state_dict()),ck['optimizer']);R.assert_exact(gen.get_state(),ck['generator'])
  rows.append({'extra_slot':extra,'gate':gate,'exact8_vs3plus5':True,'serialized_bytes':final.stat().st_size,'warm_step_seconds':times[2:8],'first_loss':losses[0],'final_loss':losses[-1]})
  del ck,model,opt,params;gc.collect();t.cuda.empty_cache()
 cs.write_json(out/'summary.json',{'fold_gate':fold,'rows':rows,'source_sha256':m.source_hashes('FMLM-B-LM1B'),'job_id':os.environ['SLURM_JOB_ID']})
 print(json.dumps(rows),flush=True)
if __name__=='__main__':main()
