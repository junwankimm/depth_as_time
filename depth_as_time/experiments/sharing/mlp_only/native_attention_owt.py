"""Complementary sharing: 12 native-initialized attention sets, donor3 MLP except native4.

OWT only, seed1 original hinted recipe. Attention projections remain distinct
and trainable; embedding/head remain frozen. Parameter reduction, not speedup.
"""
import argparse,copy,hashlib,json,os,time
from pathlib import Path
from depth_as_time.experiments.sharing.mlp_only import component_share as cs
from depth_as_time.experiments.sharing.mlp_only import refine_component_ema as R

def phase_settings(teacher):
 if teacher!='FMLM-B-OWT':raise ValueError('Only fixed OWT complementary cell is authorized')
 return {'cut':4,'donor':3,'batch_size':2,'eval_n':64,'eval_seed':20261117}

def validate_phase_metadata(metadata):
 expected={'teacher':'FMLM-B-OWT','architecture':'native_attention_mlp_anchor_owt_v1','variant':'mlp_anchor4','cut':4,'donor':3,'depth':12,
  'attention_assignment':list(range(12)),'mlp_assignment':[3]*4+[4]+[3]*7}
 if any(metadata.get(k)!=v for k,v in expected.items()):raise ValueError('Complementary-sharing architecture metadata mismatch')

class NativeAttentionShared(cs.ComponentShared):
 def __init__(self,teacher,cut=4,donor=3,fold_batch_size=2):
  if (cut,donor,len(teacher.blocks))!=(4,3,12):raise ValueError('Only native attention with donor3/anchor4 at12 layers')
  super().__init__(teacher,'anchor4',donor=donor,fold_batch_size=fold_batch_size,anchor_init='own')
  self.cut=cut;self.variant='mlp_anchor4'
  for original,block in zip(teacher.blocks,self.backbone.blocks):
   block.attn_qkv=copy.deepcopy(original.attn_qkv);block.attn_out=copy.deepcopy(original.attn_out)
  self.backbone.blocks.requires_grad_(True)


def initialization_gate(model,teacher):
 cut,donor=model.cut,model.donor;blocks=model.backbone.blocks
 anchor=cs.ComponentShared(teacher,'anchor4',donor=3,fold_batch_size=model.fold_batch_size)
 assert len({id(b.mlp) for b in blocks})==2
 assert len({id(b.attn_qkv) for b in blocks})==len({id(b.attn_out) for b in blocks})==12
 for i,b in enumerate(blocks):
  assert b.mlp is blocks[cut if i==cut else donor].mlp
  R.assert_exact(b.mlp.state_dict(),teacher.blocks[cut if i==cut else donor].mlp.state_dict())
  for component in ('norm1','norm2','adaLN_modulation'):R.assert_exact(getattr(b,component).state_dict(),getattr(anchor.backbone.blocks[i],component).state_dict())
  if i:assert b.norm1 is not blocks[0].norm1 and b.norm2 is not blocks[0].norm2 and b.adaLN_modulation is not blocks[0].adaLN_modulation
  for component in ('attn_qkv','attn_out'):
   R.assert_exact(getattr(b,component).state_dict(),getattr(teacher.blocks[i],component).state_dict())
   assert all(p.requires_grad for p in getattr(b,component).parameters())
 for name,parameter in model.backbone.named_parameters():
  if not name.startswith('blocks.'):
   assert not parameter.requires_grad;R.assert_exact(parameter,dict(teacher.named_parameters())[name])
 counts=cs.parameter_counts(model);anchor_counts=cs.parameter_counts(anchor)
 added=11*sum(p.numel() for component in ('attn_qkv','attn_out') for p in getattr(teacher.blocks[0],component).parameters())
 assert counts['trainable']==anchor_counts['trainable']+added
 return {'exact_native_attention_sources':True,'independent_attention_objects':True,'exact_mlp_sources':True,'recipient_norms_and_folded_adaln_unchanged':True,
  'frozen_boundaries_exact':True,'unique_attention_sets':12,'unique_mlps':2,'anchor_mlp_occurrences':1,'parameters':counts,'additional_parameters_vs_anchor':added,
  'equal_capacity_to_anchor':False,'compute_speedup_claimed':False}

def source_hashes(teacher_name):
 from depth_as_time.lib import lens
 model=Path(lens.CKPT_DIR)/teacher_name
 paths=[Path(__file__).resolve(),Path(cs.__file__).resolve(),Path(lens.__file__).resolve(),Path(R.__file__).resolve(),model/'model.safetensors',model/'config.json']
 return {str(p):R.file_hash(p) for p in paths}


def attention_only_gate(model,teacher):
 """Validate the existing allocation comparator without changing its factory."""
 blocks=model.backbone.blocks
 assert model.variant=='attention_only' and model.donor==3 and len(blocks)==12
 assert len({id(b.mlp) for b in blocks})==12
 assert len({id(b.attn_qkv) for b in blocks})==len({id(b.attn_out) for b in blocks})==1
 anchor=cs.ComponentShared(teacher,'anchor4',donor=3,fold_batch_size=model.fold_batch_size)
 for i,b in enumerate(blocks):
  R.assert_exact(b.mlp.state_dict(),teacher.blocks[i].mlp.state_dict())
  for name in ('attn_qkv','attn_out'):R.assert_exact(getattr(b,name).state_dict(),getattr(teacher.blocks[3],name).state_dict())
  for name in ('norm1','norm2','adaLN_modulation'):R.assert_exact(getattr(b,name).state_dict(),getattr(anchor.backbone.blocks[i],name).state_dict())
 for name,p in model.backbone.named_parameters():
  if not name.startswith('blocks.'):
   assert not p.requires_grad;R.assert_exact(p,dict(teacher.named_parameters())[name])
 return {'unique_native_mlps':12,'unique_donor3_attention_sets':1,'sources_and_recipient_states_exact':True,'parameters':cs.parameter_counts(model)}


def train(a):
 t=cs.torch
 from depth_as_time.lib import lens
 settings=phase_settings(a.teacher);cut,donor,batch=settings['cut'],settings['donor'],settings['batch_size'];variant='mlp_anchor4'
 eval_n=a.eval_n or settings['eval_n']
 if min(a.steps,a.checkpoint_every,a.log_every,eval_n)<=0 or eval_n%batch:raise ValueError('Positive counts and complete evaluation batches required')
 t.manual_seed(a.seed);teacher=lens.load_backbone(a.teacher,'cuda').eval().requires_grad_(False)
 info={'vocab':teacher.vocab_size,'length':teacher.config.model.length}
 fold=cs.fold_gate(teacher,info,batch,a.seed+900001,batch)
 model=NativeAttentionShared(teacher,cut,donor,batch);gate=initialization_gate(model,teacher)
 if gate['parameters']!={'whole_model':115374418,'blocks':37830144,'trainable':37830144}:raise RuntimeError('Real-model parameter counts differ from predeclared complementary cell')
 metadata={'version':1,'architecture':'native_attention_mlp_anchor_owt_v1','variant':variant,'teacher':a.teacher,'cut':cut,'donor':donor,'depth':len(teacher.blocks),
  'attention_assignment':list(range(12)),'mlp_assignment':[donor]*cut+[cut]+[donor]*(11-cut),'anchor_init':'own','anchor_source':None,
  'fold_batch_size':batch,'batch_size':batch,'eval_batch_size':batch,'eval_n':eval_n,'seed':a.seed,'lr':1e-4,'lam':1.,'hidden_weight':1.,'dropout':False,**info,
  'source_sha256':source_hashes(a.teacher),'parameter_shapes':{n:list(p.shape) for n,p in model.named_parameters()}}
 validate_phase_metadata(metadata);directory=a.out/variant
 parameters=[p for p in model.parameters() if p.requires_grad];optimizer=t.optim.Adam(parameters,lr=1e-4);generator=t.Generator(device='cuda').manual_seed(a.seed)
 if a.resume:
  start,curve=cs.load_checkpoint(directory/'last.pt',model,optimizer,generator,metadata)
  if a.steps<=start:raise ValueError('Resume must advance the saved phase state')
 else:
  a.out.mkdir(parents=True,exist_ok=False);directory.mkdir();start,curve=0,[]
  cs.write_json(a.out/'args.json',{**vars(a),'out':str(a.out),'variants':variant,'batch_size':batch,'donor':donor,'lr':1e-4,'lam':1.,'hidden_weight':1.,'eval_n':eval_n})
  cs.write_json(a.out/'fold_gate.json',fold);cs.write_json(directory/'metadata.json',metadata);cs.write_json(directory/'initialization_gate.json',gate)
  initial=cs.evaluate(model,teacher,info,eval_n,batch,a.seed+1000003,directory/'initial.npz');cs.write_json(directory/'initial.json',initial)
  cs.save_checkpoint(directory/'last.pt',model,optimizer,generator,0,curve,metadata);os.link(directory/'last.pt',directory/'checkpoint_step0.pt')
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
   target=directory/f'checkpoint_step{step}.pt'
   if not target.exists():os.link(directory/'last.pt',target)
 cs.save_checkpoint(directory/'last.pt',model,optimizer,generator,a.steps,curve,metadata);cs.write_json(directory/'curve.json',curve)
 if not (directory/f'checkpoint_step{a.steps}.pt').exists():os.link(directory/'last.pt',directory/f'checkpoint_step{a.steps}.pt')
 final=cs.evaluate(model,teacher,info,eval_n,batch,a.seed+1000003,directory/f'eval_step{a.steps}.npz');final['step']=a.steps
 cs.write_json(directory/f'eval_step{a.steps}.json',final)
 cs.write_json(directory/f'completion_step{a.steps}.json',{'step':a.steps,'checkpoint_sha256':R.file_hash(directory/f'checkpoint_step{a.steps}.pt'),'job_id':os.environ['SLURM_JOB_ID'],
  'generator_sha256':hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest()})
 print(variant,'final',json.dumps(final),flush=True)


def evaluate(a):
 import numpy as np
 from depth_as_time.lib import lens
 from depth_as_time.experiments.sharing.mlp_only.eval_component_share import checked_metadata
 from depth_as_time.experiments.analysis.probe_onestep import GenPPL,unigram_entropy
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
 teacher=lens.load_backbone(manifest['teacher'],'cuda').eval().requires_grad_(False);model=NativeAttentionShared(teacher,settings['cut'],settings['donor'],batch)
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
  'protocol':'All12 attention projection sets initialized native and trained independently; donor3 MLP shared except own4. Larger than singleton anchored sharing, smaller than attention_only. Same original evaluation noise and exact archived teacher tokens. Parameter compression only; no context-mediation claim.',
  'teacher':original,'models':{a.variant:row},'tokenizer':tokenizer_name,'slurm_job_id':os.environ['SLURM_JOB_ID'],
  'source_sha256':source_hashes(manifest['teacher']),'checkpoint_sha256':R.file_hash(a.run/a.variant/a.checkpoint_name),
  'reference':str(a.reference),'reference_sha256':R.file_hash(a.reference),'actual_teacher_tokens_exact':True}
 a.out.parent.mkdir(parents=True,exist_ok=True);tokenpath=a.out.with_name(a.out.stem+'_'+a.variant+'.npz')
 if tokenpath.exists():raise FileExistsError(tokenpath)
 np.savez_compressed(tokenpath,student_tokens=ys.numpy(),teacher_tokens=yt.numpy());cs.write_json(a.out,result)
 print(a.variant,{k:v for k,v in row.items() if not k.startswith('per_sequence')},flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 tr=sub.add_parser('train');tr.add_argument('--teacher',choices=('FMLM-B-OWT',),required=True);tr.add_argument('--steps',type=int,default=3000)
 tr.add_argument('--seed',type=int,default=1);tr.add_argument('--eval-n',type=int);tr.add_argument('--checkpoint-every',type=int,default=500);tr.add_argument('--log-every',type=int,default=500)
 tr.add_argument('--out',type=Path,required=True);tr.add_argument('--resume',action='store_true')
 ev=sub.add_parser('evaluate');ev.add_argument('--run',type=Path,required=True);ev.add_argument('--variant',choices=('mlp_anchor4',),required=True)
 ev.add_argument('--checkpoint-name',default='checkpoint_step3000.pt');ev.add_argument('--n',type=int,default=256);ev.add_argument('--reference',type=Path,required=True);ev.add_argument('--quality',action='store_true');ev.add_argument('--out',type=Path,required=True)
 a=p.parse_args()
 if not os.environ.get('SLURM_JOB_ID') or cs.torch is None or not cs.torch.cuda.is_available():raise RuntimeError('Slurm CUDA container required')
 if a.command=='train':train(a)
 else:evaluate(a)

if __name__=='__main__':main()
