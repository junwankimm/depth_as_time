"""One fixed standard sharing baseline:12 native attentions, one shared MLP5.

LM1B seed1/B8, original distillation recipe.3k secondary and10k primary.
No width changes, adapters, exception slots, or shared-core modifications.
"""
import argparse,copy,hashlib,json,os,time
from pathlib import Path
import numpy as np
from depth_as_time import component_share as C,refine_component_ema as R

ROOT=Path('depth_as_time/results/continuation_20261103')
VARIANT='shared_mlp5'
COUNTS={'whole_model':80317754,'blocks':33107712,'trainable':33107712}

def architecture_metadata():
 return {'teacher':'FMLM-B-LM1B','architecture':'native_attention_one_mlp_v1','variant':VARIANT,'donor':5,'depth':12,
         'attention_assignment':list(range(12)),'mlp_assignment':[5]*12,'exception_slot':None}

def validate_metadata(metadata):
 if any(metadata.get(k)!=v for k,v in architecture_metadata().items()):raise ValueError('One-MLP native-attention architecture mismatch')

class NoExceptionShared(C.ComponentShared):
 def __init__(self,teacher,fold_batch_size=8):
  if len(teacher.blocks)!=12:raise ValueError('Fixed12-layer baseline')
  super().__init__(teacher,'all',donor=5,fold_batch_size=fold_batch_size)
  self.variant=VARIANT
  for original,block in zip(teacher.blocks,self.backbone.blocks):
   block.attn_qkv=copy.deepcopy(original.attn_qkv);block.attn_out=copy.deepcopy(original.attn_out)
  self.backbone.blocks.requires_grad_(True)

def initialization_gate(model,teacher):
 from depth_as_time.native_attention_share import NativeAttentionShared
 reference=NativeAttentionShared(teacher,6,5,model.fold_batch_size);blocks=model.backbone.blocks
 if len({id(b.mlp) for b in blocks})!=1:raise ValueError('MLP not shared everywhere')
 for component in ['attn_qkv','attn_out','norm1','norm2','adaLN_modulation']:
  if len({id(getattr(b,component)) for b in blocks})!=12:raise ValueError('Unexpected component tying: '+component)
 for j,block in enumerate(blocks):
  R.assert_exact(block.mlp.state_dict(),teacher.blocks[5].mlp.state_dict())
  for component in ['attn_qkv','attn_out','norm1','norm2','adaLN_modulation']:
   R.assert_exact(getattr(block,component).state_dict(),getattr(reference.backbone.blocks[j],component).state_dict())
  if not all(p.requires_grad for p in block.parameters()):raise ValueError('Existing block trainability changed')
 for name,p in model.backbone.named_parameters():
  if not name.startswith('blocks.'):
   if p.requires_grad:raise ValueError('Frozen boundary became trainable')
   R.assert_exact(p,dict(teacher.named_parameters())[name])
 counts=C.parameter_counts(model);ref=C.parameter_counts(reference);one_mlp=sum(p.numel() for p in teacher.blocks[5].mlp.parameters())
 if any(ref[k]-counts[k]!=one_mlp for k in counts):raise ValueError('Expected exactly one fewer MLP')
 return {'unique_attention_sets':12,'unique_mlps':1,'donor':5,'all_sources_exact':True,'recipient_states_unchanged':True,'frozen_boundaries_exact':True,
         'initial_assignment_difference_vs_native6':'Only slot6 uses donor5 instead ofnative6; initial functions differ.',
         'one_removed_mlp_parameters':one_mlp,'parameters':counts,'original_native6_parameters':ref}

def source_hashes():
 from depth_as_time import lens,native_attention_share
 model=Path(lens.CKPT_DIR)/'FMLM-B-LM1B'
 paths=[Path(__file__).resolve(),Path(C.__file__).resolve(),Path(R.__file__).resolve(),Path(lens.__file__).resolve(),Path(native_attention_share.__file__).resolve(),Path('models/dit.py').resolve(),model/'model.safetensors',model/'config.json']
 return {str(p):R.file_hash(p) for p in paths}

def storage_inventory(directory):
 rows=[];inodes={}
 for p in sorted(directory.glob('*.pt')):
  st=p.stat();key=(st.st_dev,st.st_ino);inodes[key]=st.st_size
  rows.append({'file':p.name,'bytes':st.st_size,'inode':st.st_ino,'links':st.st_nlink})
 return {'files':rows,'path_bytes':sum(x['bytes'] for x in rows),'unique_inode_bytes':sum(inodes.values()),'meaning':'Logical file size; last and archived checkpoint may be hardlinks. Atomic temporary replacement can increase peak.'}

def training_noise_gate(generator,step):
 records={}
 for run,variant in [('native_attention_seed1','mlp_anchor6'),('attention_capacity_seed1','attention_only')]:
  path=ROOT/run/variant/f'checkpoint_step{step}.pt';state=C.torch.load(path,map_location='cpu',weights_only=False)
  if state['step']!=step or state['metadata']['seed']!=1 or state['metadata']['batch_size']!=8:raise ValueError('Comparator training recipe differs')
  R.assert_exact(generator.get_state(),state['generator']);records[variant]={'checkpoint':str(path),'sha256':R.file_hash(path),'generator_exact':True}
 return records

def train(a):
 t=C.torch
 from depth_as_time import lens
 if a.steps not in [3,8,3000,10000] or a.eval_n not in [8,128]:raise ValueError('Only fixed smoke or3k/10k budgets')
 t.manual_seed(1);teacher=lens.load_backbone('FMLM-B-LM1B','cuda').eval().requires_grad_(False)
 info={'vocab':int(teacher.vocab_size),'length':int(teacher.config.model.length)};fold=C.fold_gate(teacher,info,8,900002,8)
 model=NoExceptionShared(teacher);gate=initialization_gate(model,teacher)
 if gate['parameters']!=COUNTS:raise ValueError('Real-model counts differ')
 metadata={**architecture_metadata(),'version':1,'seed':1,'batch_size':8,'fold_batch_size':8,'eval_batch_size':8,'eval_n':a.eval_n,'lr':1e-4,'lam':1.,'hidden_weight':1.,'dropout':False,
           **info,'source_sha256':source_hashes(),'parameter_shapes':{n:list(p.shape) for n,p in model.named_parameters()}}
 validate_metadata(metadata);directory=a.out/VARIANT;parameters=list(R.unique_trainable(model).values());optimizer=t.optim.Adam(parameters,lr=1e-4);generator=t.Generator(device='cuda').manual_seed(1)
 parent_hash=None
 if a.resume:
  state=t.load(directory/'last.pt',map_location='cpu',weights_only=False);parent_hash=R.file_hash(directory/'last.pt');R.restore_raw(state,model,optimizer,generator,metadata)
  R.assert_exact(R.trainable_state(model),state['trainable']);R.assert_exact(optimizer.state_dict(),state['optimizer']);R.assert_exact(generator.get_state(),state['generator'])
  start,curve=state['step'],state['curve']
  if (start,a.steps) not in [(3,8),(3000,10000)]:raise ValueError('Only exact authorized resume boundaries')
  C.write_json(directory/f'restore_{start}_to_{a.steps}.json',{'exact_raw_adam_generator_restore':True,'parent_sha256':parent_hash,'source_sha256':metadata['source_sha256']})
 else:
  a.out.mkdir(parents=True,exist_ok=False);directory.mkdir();start,curve=0,[]
  if optimizer.state:raise ValueError('Fresh Adam is not empty')
  C.write_json(directory/'metadata.json',metadata);C.write_json(directory/'initialization_gate.json',gate);C.write_json(a.out/'fold_gate.json',fold)
  initial=C.evaluate(model,teacher,info,a.eval_n,8,1000004,directory/'initial.npz');C.write_json(directory/'initial.json',initial)
  C.save_checkpoint(directory/'last.pt',model,optimizer,generator,0,curve,metadata);os.link(directory/'last.pt',directory/'checkpoint_step0.pt')
 started=time.monotonic()
 for step in range(start+1,a.steps+1):
  tick=time.monotonic();z=t.randn(8,128,30522,device='cuda',generator=generator);optimizer.zero_grad(set_to_none=True)
  loss,hidden,kl=C.distill_loss(model,teacher,z,1.,1.)
  if not t.isfinite(loss):raise FloatingPointError('Nonfinite loss')
  loss.backward();norm=t.nn.utils.clip_grad_norm_(parameters,1.)
  if not t.isfinite(norm):raise FloatingPointError('Nonfinite gradient')
  optimizer.step();row={'step':step,'loss':float(loss.detach()),'hidden':float(hidden.detach()),'kl':float(kl.detach()),'grad_norm':float(norm),'elapsed_seconds':time.monotonic()-started,'step_seconds':time.monotonic()-tick};curve.append(row)
  if step==start+1 or step%1000==0:print(VARIANT,json.dumps(row),flush=True)
  if step%1000==0 or step==a.steps:
   C.save_checkpoint(directory/'last.pt',model,optimizer,generator,step,curve,metadata);C.write_json(directory/'curve.json',curve)
   if step==a.steps:os.link(directory/'last.pt',directory/f'checkpoint_step{step}.pt')
 final=C.evaluate(model,teacher,info,a.eval_n,8,1000004,directory/f'eval_step{a.steps}.npz');final['step']=a.steps;C.write_json(directory/f'eval_step{a.steps}.json',final)
 if a.steps in [3000,10000]:C.write_json(directory/f'training_noise_gate{a.steps}.json',training_noise_gate(generator,a.steps))
 C.write_json(directory/f'completion_step{a.steps}.json',{'step':a.steps,'checkpoint_sha256':R.file_hash(directory/f'checkpoint_step{a.steps}.pt'),'parent_checkpoint_sha256':parent_hash,'job_id':os.environ['SLURM_JOB_ID'],'storage':storage_inventory(directory)})
 print('FINAL',json.dumps(final),flush=True)

def evaluate(a):
 t=C.torch
 from depth_as_time import lens
 from depth_as_time.eval_component_share import checked_metadata
 if a.out.exists():raise FileExistsError(a.out)
 directory=a.run/VARIANT;metadata=json.loads((directory/'metadata.json').read_text());validate_metadata(metadata)
 state=t.load(directory/f'checkpoint_step{a.step}.pt',map_location='cpu',weights_only=False);checked_metadata(metadata,state['metadata'])
 if state['step']!=a.step or metadata['source_sha256']!=source_hashes():raise ValueError('Source/step mismatch')
 teacher=lens.load_backbone('FMLM-B-LM1B','cuda').eval().requires_grad_(False);model=NoExceptionShared(teacher)
 parameters=R.unique_trainable(model)
 if parameters.keys()!=state['trainable'].keys():raise ValueError('Wrong checkpoint parameters')
 with t.no_grad():
  for key,p in parameters.items():p.copy_(state['trainable'][key])
 target=a.out.with_name(a.out.stem+'_'+VARIANT+'.npz')
 if target.exists():raise FileExistsError(target)
 result=C.evaluate(model,teacher,{'length':128,'vocab':30522},a.n,8,20261117,target)
 with np.load(target) as arr:yt=arr['teacher_tokens'];ys=arr['student_tokens'];agreement=arr['agreement'];kl=arr['kl']
 references={}
 for stem,variant in [('native_attention_seed1','mlp_anchor6'),('attention_capacity_seed1','attention_only')]:
  p=ROOT/f'{stem}_{a.step}_{variant}.npz'
  with np.load(p) as data:np.testing.assert_array_equal(yt,data['teacher_tokens'][:a.n])
  references[str(p)]=R.file_hash(p)
 entropies=[]
 for ids in ys:
  _,counts=np.unique(ids,return_counts=True);prob=counts/counts.sum();entropies.append(float(-(prob*np.log(prob)).sum()))
 row={'step':a.step,'training_seed':1,'parameters':C.parameter_counts(model),'agreement':float(agreement.mean()),'kl':float(kl.mean()),'entropy':float(np.mean(entropies)),
      'per_sequence_agreement':agreement.tolist(),'per_sequence_kl':kl.tolist(),'per_sequence_entropy':entropies,'checkpoint_sha256':R.file_hash(directory/f'checkpoint_step{a.step}.pt'),'source_model':VARIANT}
 C.write_json(a.out,{'args':{'n':a.n,'batch_size':8,'seed':20261117,'step':a.step},'models':{VARIANT:row},'tokenizer':'google-bert/bert-base-uncased','actual_teacher_tokens_exact':True,'reference_sha256':references,'source_sha256':source_hashes(),'protocol':'One fixed standard-sharing baseline; same seed1 recipe and actual common n256/B8 heldout noise. No distribution-equivalence or speedup claim.'})
 print('EVALUATION',json.dumps({k:v for k,v in row.items() if not k.startswith('per_')}),flush=True)

def smoke():
 t=C.torch
 for arm,steps,resume in [('uninterrupted',8,False),('resumed',3,False),('resumed',8,True)]:
  train(argparse.Namespace(out=ROOT/f'no_exception_smoke_{arm}',steps=steps,eval_n=8,resume=resume))
 a=t.load(ROOT/'no_exception_smoke_uninterrupted'/VARIANT/'last.pt',map_location='cpu',weights_only=False);b=t.load(ROOT/'no_exception_smoke_resumed'/VARIANT/'last.pt',map_location='cpu',weights_only=False)
 for key in ['trainable','optimizer','generator','step','metadata']:R.assert_exact(a[key],b[key])
 for x,y in zip(a['curve'],b['curve']):
  for key in ['step','loss','hidden','kl','grad_norm']:R.assert_exact(x[key],y[key])
 import inspect,flash_attn
 if inspect.signature(flash_attn.flash_attn_qkvpacked_func).parameters['deterministic'].default is not False:raise ValueError('Default backend changed')
 C.write_json(ROOT/'no_exception_smoke_gate.json',{'exact_default_backend_8_vs_3_plus_5':True,'all_weights_adam_rng_losses_exact':True,'default_attention_backward_unchanged':True,'median_warm_step_seconds':float(np.median([x['step_seconds'] for x in a['curve'][1:]])),'counts':COUNTS,'job_id':os.environ['SLURM_JOB_ID']})
 print('SMOKE EXACT',flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 q=sub.add_parser('train');q.add_argument('--out',type=Path,required=True);q.add_argument('--steps',type=int,required=True);q.add_argument('--eval-n',type=int,default=128);q.add_argument('--resume',action='store_true')
 q=sub.add_parser('evaluate');q.add_argument('--run',type=Path,required=True);q.add_argument('--step',type=int,choices=[3000,10000],required=True);q.add_argument('--n',type=int,default=256);q.add_argument('--out',type=Path,required=True)
 sub.add_parser('smoke');a=p.parse_args()
 if not os.environ.get('SLURM_JOB_ID') or C.torch is None or not C.torch.cuda.is_available():raise RuntimeError('Slurm CUDA required')
 if a.command=='smoke':smoke()
 elif a.command=='train':train(a)
 else:evaluate(a)

if __name__=='__main__':main()
