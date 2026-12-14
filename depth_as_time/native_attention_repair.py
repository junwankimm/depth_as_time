"""Fixed equal-capacity repair pair: native attention, donor5 MLP except native6 and native0/11.

LM1B only, seed1 original hinted recipe. Attention projections remain distinct
and trainable; embedding/head remain frozen. Parameter reduction, not speedup.
"""
import argparse,copy,hashlib,json,os,time
from pathlib import Path
from depth_as_time import component_share as cs
from depth_as_time import refine_component_ema as R

def phase_settings(teacher):
 if teacher!='FMLM-B-LM1B':raise ValueError('Only fixed LM1B complementary cell is authorized')
 return {'cut':6,'donor':5,'batch_size':8,'eval_n':128,'eval_seed':20261117}

def architecture_metadata(extra):
 if extra not in (0,11):raise ValueError('Only fixed extra slots0/11 authorized')
 return {'teacher':'FMLM-B-LM1B','architecture':'native_attention_repair_v1','variant':f'mlp6_extra{extra}','cut':6,'donor':5,'depth':12,'extra_slot':extra,
  'anchor_slots':[6,extra],'attention_assignment':list(range(12)),'mlp_assignment':[i if i in (6,extra) else 5 for i in range(12)]}

def validate_phase_metadata(metadata):
 expected=architecture_metadata(metadata.get('extra_slot'))
 if any(metadata.get(k)!=v for k,v in expected.items()):raise ValueError('Repair architecture metadata mismatch')

from depth_as_time import native_attention_share as ns
class NativeAttentionRepair(ns.NativeAttentionShared):
 def __init__(self,teacher,extra_slot,fold_batch_size=8):
  architecture_metadata(extra_slot)
  super().__init__(teacher,cut=6,donor=5,fold_batch_size=fold_batch_size)
  self.extra_slot=extra_slot;self.variant=f'mlp6_extra{extra_slot}'
  self.backbone.blocks[extra_slot].mlp=copy.deepcopy(teacher.blocks[extra_slot].mlp)
  self.backbone.blocks.requires_grad_(True)

def initialization_gate(model,teacher):
 blocks=model.backbone.blocks;extra=model.extra_slot
 base=ns.NativeAttentionShared(teacher,fold_batch_size=model.fold_batch_size)
 assert len({id(b.mlp) for b in blocks})==3
 assert len({id(b.attn_qkv) for b in blocks})==len({id(b.attn_out) for b in blocks})==12
 for i,b in enumerate(blocks):
  source=i if i in (6,extra) else 5
  assert b.mlp is blocks[source].mlp
  R.assert_exact(b.mlp.state_dict(),teacher.blocks[source].mlp.state_dict())
  assert all(p.requires_grad for p in b.mlp.parameters())
  for component in ('norm1','norm2','adaLN_modulation'):
   R.assert_exact(getattr(b,component).state_dict(),getattr(base.backbone.blocks[i],component).state_dict())
   if i:assert getattr(b,component) is not getattr(blocks[0],component)
  for component in ('attn_qkv','attn_out'):
   R.assert_exact(getattr(b,component).state_dict(),getattr(teacher.blocks[i],component).state_dict())
   assert all(p.requires_grad for p in getattr(b,component).parameters())
 for name,p in model.backbone.named_parameters():
  if not name.startswith('blocks.'):
   assert not p.requires_grad;R.assert_exact(p,dict(teacher.named_parameters())[name])
 counts=cs.parameter_counts(model);base_counts=cs.parameter_counts(base);added=sum(p.numel() for p in teacher.blocks[extra].mlp.parameters())
 assert counts['trainable']==base_counts['trainable']+added
 assert counts['whole_model']==base_counts['whole_model']+added
 return {'exact_native_attention_sources':True,'exact_mlp_sources':True,'recipient_norms_and_folded_adaln_unchanged':True,'frozen_boundaries_exact':True,
  'unique_attention_sets':12,'unique_mlps':3,'mlp_occurrences':{'shared':10,'native6':1,'extra':1},'parameters':counts,'additional_parameters_vs_native6':added}

def source_hashes(teacher_name):
 from depth_as_time import lens
 model=Path(lens.CKPT_DIR)/teacher_name
 paths=[Path(__file__).resolve(),Path(ns.__file__).resolve(),Path(cs.__file__).resolve(),Path(lens.__file__).resolve(),Path(R.__file__).resolve(),model/'model.safetensors',model/'config.json']
 return {str(p):R.file_hash(p) for p in paths}


def train(a):
 t=cs.torch
 from depth_as_time import lens
 settings=phase_settings(a.teacher);cut,donor,batch=settings['cut'],settings['donor'],settings['batch_size'];variant=f'mlp6_extra{a.extra_slot}'
 eval_n=a.eval_n or settings['eval_n']
 if a.steps>3000 or a.seed!=1:raise ValueError('Fixed seed1/maximum3000 update protocol')
 if min(a.steps,a.checkpoint_every,a.log_every,eval_n)<=0 or eval_n%batch:raise ValueError('Positive counts and complete evaluation batches required')
 t.manual_seed(a.seed);teacher=lens.load_backbone(a.teacher,'cuda').eval().requires_grad_(False)
 info={'vocab':teacher.vocab_size,'length':teacher.config.model.length}
 fold=cs.fold_gate(teacher,info,batch,a.seed+900001,batch)
 model=NativeAttentionRepair(teacher,a.extra_slot,batch);gate=initialization_gate(model,teacher)
 if gate['parameters']!={'whole_model':89762618,'blocks':42552576,'trainable':42552576}:raise RuntimeError('Real-model parameter counts differ from predeclared complementary cell')
 metadata={'version':1,**architecture_metadata(a.extra_slot),'anchor_init':'own','anchor_source':None,
  'fold_batch_size':batch,'batch_size':batch,'eval_batch_size':batch,'eval_n':eval_n,'seed':a.seed,'lr':1e-4,'lam':1.,'hidden_weight':1.,'dropout':False,**info,
  'source_sha256':source_hashes(a.teacher),'parameter_shapes':{n:list(p.shape) for n,p in model.named_parameters()}}
 validate_phase_metadata(metadata);directory=a.out/variant
 parameters=[p for p in model.parameters() if p.requires_grad];optimizer=t.optim.Adam(parameters,lr=1e-4);generator=t.Generator(device='cuda').manual_seed(a.seed)
 if a.resume:
  start,curve=cs.load_checkpoint(directory/'last.pt',model,optimizer,generator,metadata)
  if a.steps<=start:raise ValueError('Resume must advance the saved phase state')
 else:
  a.out.mkdir(parents=True,exist_ok=True);directory.mkdir();start,curve=0,[]
  cs.write_json(directory/'args.json',{**vars(a),'out':str(a.out),'variants':variant,'batch_size':batch,'donor':donor,'lr':1e-4,'lam':1.,'hidden_weight':1.,'eval_n':eval_n})
  cs.write_json(directory/'fold_gate.json',fold);cs.write_json(directory/'metadata.json',metadata);cs.write_json(directory/'initialization_gate.json',gate)
  initial=cs.evaluate(model,teacher,info,eval_n,batch,a.seed+1000003,directory/'initial.npz');cs.write_json(directory/'initial.json',initial)
  cs.save_checkpoint(directory/'last.pt',model,optimizer,generator,0,curve,metadata)
  print(variant,'initial',json.dumps(initial),'gate',json.dumps(gate),flush=True)
 started=time.monotonic()
 for step in range(start+1,a.steps+1):
  began=time.monotonic();z=t.randn(batch,info['length'],info['vocab'],device='cuda',generator=generator);optimizer.zero_grad(set_to_none=True)
  loss,hidden,kl=cs.distill_loss(model,teacher,z,1.,1.)
  if not t.isfinite(loss):raise FloatingPointError('Nonfinite phase objective')
  loss.backward();norm=t.nn.utils.clip_grad_norm_(parameters,1.)
  if not t.isfinite(norm):raise FloatingPointError('Nonfinite phase gradient')
  optimizer.step();record={'step':step,'loss':float(loss.detach()),'hidden':float(hidden.detach()),'kl':float(kl.detach()),'grad_norm':float(norm),
   'elapsed_seconds':time.monotonic()-started,'step_seconds':time.monotonic()-began};curve.append(record)
  if step==start+1 or step%a.log_every==0:print(variant,json.dumps(record),flush=True)
  if step%a.checkpoint_every==0:
   cs.save_checkpoint(directory/'last.pt',model,optimizer,generator,step,curve,metadata);cs.write_json(directory/'curve.json',curve)
 cs.save_checkpoint(directory/'last.pt',model,optimizer,generator,a.steps,curve,metadata);cs.write_json(directory/'curve.json',curve)
 if not (directory/f'checkpoint_step{a.steps}.pt').exists():os.link(directory/'last.pt',directory/f'checkpoint_step{a.steps}.pt')
 final=cs.evaluate(model,teacher,info,eval_n,batch,a.seed+1000003,directory/f'eval_step{a.steps}.npz');final['step']=a.steps
 cs.write_json(directory/f'eval_step{a.steps}.json',final)
 cs.write_json(directory/f'completion_step{a.steps}.json',{'step':a.steps,'checkpoint_sha256':R.file_hash(directory/f'checkpoint_step{a.steps}.pt'),'job_id':os.environ['SLURM_JOB_ID'],
  'generator_sha256':hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest()})
 print(variant,'final',json.dumps(final),flush=True)


def evaluate(a):
 import numpy as np
 from depth_as_time import lens
 from depth_as_time.eval_component_share import checked_metadata
 import sys
 sys.path.insert(0,str(Path(__file__).resolve().parent))
 from depth_as_time.probe_onestep import GenPPL,unigram_entropy
 t=cs.torch
 if a.out.exists():raise FileExistsError(a.out)
 manifest=json.loads((a.run/a.variant/'metadata.json').read_text());validate_phase_metadata(manifest)
 if manifest['variant']!=a.variant:raise ValueError('Wrong declared phase variant')
 settings=phase_settings(manifest['teacher']);batch=settings['batch_size'];seed=settings['eval_seed']
 if a.n<=0 or a.n%batch or manifest['fold_batch_size']!=batch:raise ValueError('Use complete original-shape batches')
 reference=json.loads(a.reference.read_text())
 if reference['args']['seed']!=seed or reference['args']['batch_size']!=batch or reference['args']['n']<a.n:raise ValueError('Reference sampling protocol mismatch')
 refvariant=f"anchor{settings['cut']}"
 with np.load(a.reference.with_name(a.reference.stem+'_'+refvariant+'.npz')) as arr:archived=arr['teacher_tokens'][:a.n].copy()
 ck=t.load(a.run/a.variant/a.checkpoint_name,map_location='cpu',weights_only=False);checked_metadata(manifest,ck['metadata']);validate_phase_metadata(ck['metadata'])
 teacher=lens.load_backbone(manifest['teacher'],'cuda').eval().requires_grad_(False);model=NativeAttentionRepair(teacher,manifest['extra_slot'],batch)
 params=R.unique_trainable(model)
 if params.keys()!=ck['trainable'].keys():raise ValueError('Phase checkpoint parameter names mismatch')
 with t.no_grad():
  for n,p in params.items():p.copy_(ck['trainable'][n])
 length,vocab=int(teacher.config.model.length),int(teacher.vocab_size)
 gen=t.Generator(device='cuda').manual_seed(seed);teacher_ids=[];student_ids=[];kl=[];agreement=[]
 with t.no_grad():
  for _ in range(a.n//batch):
   z=t.randn(batch,length,vocab,device='cuda',generator=gen);ref=lens.model_logprobs(teacher,z,0.,1.);got=model(z)
   teacher_ids.append(ref.argmax(-1).cpu());student_ids.append(got.argmax(-1).cpu())
   kl.extend((ref.exp()*(ref-got)).sum(-1).mean(-1).cpu().tolist());agreement.extend((ref.argmax(-1)==got.argmax(-1)).float().mean(-1).cpu().tolist())
 yt,ys=t.cat(teacher_ids),t.cat(student_ids);np.testing.assert_array_equal(yt.numpy(),archived)
 tokenizer_name=str(teacher.config.data.tokenizer_name_or_path)
 tokenizer_name={'bert-base-uncased':'google-bert/bert-base-uncased','gpt2':'openai-community/gpt2'}.get(tokenizer_name,tokenizer_name)
 original={'entropy':unigram_entropy(yt),'parameters':cs.parameter_counts(teacher)}
 row={'step':ck['step'],'training_seed':manifest['seed'],'teacher':manifest['teacher'],'architecture':manifest['architecture'],'cut':settings['cut'],'donor':settings['donor'],
  'attention_assignment':manifest['attention_assignment'],'mlp_assignment':manifest['mlp_assignment'],'fold_batch_size':batch,'agreement':float(np.mean(agreement)),'kl':float(np.mean(kl)),
  'per_sequence_agreement':agreement,'per_sequence_kl':kl,'parameters':cs.parameter_counts(model),'entropy':unigram_entropy(ys)}
 if a.quality:
  import transformers
  tokenizer=transformers.AutoTokenizer.from_pretrained(tokenizer_name,local_files_only=True);scorer=GenPPL('openai-community/gpt2-large','cuda',batch_size=8)
  original['gen_ppl']=scorer(tokenizer.batch_decode(yt),length);row['gen_ppl']=scorer(tokenizer.batch_decode(ys),length)
 result={'args':{'run':str(a.run),'variants':a.variant,'checkpoint_name':a.checkpoint_name,'n':a.n,'batch_size':batch,'seed':seed,'quality':a.quality,'out':str(a.out)},
  'protocol':'All12 native attention; donor5MLP shared except own6 plus fixed own0/11. Equal three-MLP pair; same teacher-derived initialization and hinted objective. Same evaluation noise and exact archived teacher tokens. No causal terminal-repair claim.',
  'teacher':original,'models':{a.variant:row},'tokenizer':tokenizer_name,'slurm_job_id':os.environ['SLURM_JOB_ID'],
  'source_sha256':source_hashes(manifest['teacher']),'checkpoint_sha256':R.file_hash(a.run/a.variant/a.checkpoint_name),
  'reference':str(a.reference),'reference_sha256':R.file_hash(a.reference),'actual_teacher_tokens_exact':True}
 a.out.parent.mkdir(parents=True,exist_ok=True);tokenpath=a.out.with_name(a.out.stem+'_'+a.variant+'.npz')
 if tokenpath.exists():raise FileExistsError(tokenpath)
 np.savez_compressed(tokenpath,student_tokens=ys.numpy(),teacher_tokens=yt.numpy());cs.write_json(a.out,result)
 print(a.variant,{k:v for k,v in row.items() if not k.startswith('per_sequence')},flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 tr=sub.add_parser('train');tr.add_argument('--teacher',choices=('FMLM-B-LM1B',),required=True);tr.add_argument('--steps',type=int,default=3000)
 tr.add_argument('--extra-slot',type=int,choices=(0,11),required=True);tr.add_argument('--seed',type=int,default=1);tr.add_argument('--eval-n',type=int);tr.add_argument('--checkpoint-every',type=int,default=1000);tr.add_argument('--log-every',type=int,default=500)
 tr.add_argument('--out',type=Path,required=True);tr.add_argument('--resume',action='store_true')
 ev=sub.add_parser('evaluate');ev.add_argument('--run',type=Path,required=True);ev.add_argument('--variant',choices=('mlp6_extra0','mlp6_extra11'),required=True)
 ev.add_argument('--checkpoint-name',default='checkpoint_step3000.pt');ev.add_argument('--n',type=int,default=256);ev.add_argument('--reference',type=Path,required=True);ev.add_argument('--quality',action='store_true');ev.add_argument('--out',type=Path,required=True)
 a=p.parse_args()
 if not os.environ.get('SLURM_JOB_ID') or cs.torch is None or not cs.torch.cuda.is_available():raise RuntimeError('Slurm CUDA container required')
 if a.command=='train':train(a)
 else:evaluate(a)

if __name__=='__main__':main()
