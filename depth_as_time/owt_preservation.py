"""Native-length OWT generator preservation, not held-out real-text quality.

Independent original B is the common reference; independent C calibrates MMD.
A supplies paired original/native/phase samples. No model/dataset downloads.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from depth_as_time.probe_generation_distribution import calibration_bandwidth,squared_distances
from depth_as_time.probe_real_reference import independent_mmd,conditional_contrast_se

CANDIDATES=('original_a','native_a','phase_a')
SETS=(*CANDIDATES,'original_b','calibration_c')
SEEDS={**dict.fromkeys(CANDIDATES,20261229),'original_b':20261230,'calibration_c':20261228}
FEATURE_MODEL='openai-community/gpt2-large'
FEATURE_REVISION='32b71b12589c2f8d625668d2335a01cac3249519'
SOURCE_MODEL='openai-community/gpt2'
SOURCE_REVISION='607a30d783dfa663caf39e06633721c8d4cfcd7e'
PROTOCOL={'version':'owt-native1024-v1','model':FEATURE_MODEL,'model_revision':FEATURE_REVISION,
 'source_model':SOURCE_MODEL,'source_revision':SOURCE_REVISION,'source_eos':50256,'source_pad':50257,
 'source_vocab_size':50258,'feature_vocab_size':50257,'max_length':1024,'feature_width':1280,
 'feature':'Final-layer last attention-mask-valid token, float32 weights/features; no external normalization',
 'text':'Complete wrapped OWT chunk, remove every source EOS/PAD; decode and re-tokenize, no first-EOS stopping',
 'padding':'right, fixed1024 positions, feature pad=eos with explicit attention mask',
 'precision':'FP32 model, highest float32 matmul precision, TF32 disabled'}


def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for c in iter(lambda:f.read(4*1024*1024),b''):h.update(c)
 return h.hexdigest()


def write_json(path,value):
 path=Path(path);tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


def clean_source_ids(ids):
 ids=np.asarray(ids)
 if ids.ndim!=2 or ids.shape[1]!=1024 or not np.issubdtype(ids.dtype,np.integer) or np.any(ids<0) or np.any(ids>=50258):raise ValueError('Expected integer OWT N×1024 source tokens within vocabulary50258')
 eos=(ids==50256);pad=(ids==50257);keep=~(eos|pad);lengths=keep.sum(1)
 if np.any(lengths==0):raise ValueError('Empty source-clean chunk: preserve pairs and fail, never drop')
 return [row[mask].tolist() for row,mask in zip(ids,keep)],{'eos_per_sequence':eos.sum(1).tolist(),'pad_per_sequence':pad.sum(1).tolist(),'clean_source_lengths':lengths.tolist()}


def last_valid_indices(mask):
 mask=np.asarray(mask)
 if mask.ndim!=2 or not np.isin(mask,[0,1]).all() or np.any(mask.sum(1)==0) or np.any(np.diff(mask,axis=1)>0):raise ValueError('Need nonempty contiguous right-padded attention masks')
 return mask.sum(1).astype(np.int64)-1


def validate_sets(manifest):
 if set(manifest['sets'])!=set(SETS):raise ValueError('All five declared feature sets required')
 for k in SETS:
  row=manifest['sets'][k];n=256 if k=='calibration_c' else 1024
  if row['seed']!=SEEDS[k] or row['n']!=n or row['shape']!=[n,1024]:raise ValueError(f'Wrong sampling protocol: {k}')


def mmd_scores(features):
 sigma2=calibration_bandwidth(features['calibration_c']);kernel=lambda x,y:np.exp(-squared_distances(x,y)/(2*sigma2))
 reference=features['original_b'];rr=kernel(reference,reference);rows={};within={};cross={}
 for k in CANDIDATES:
  within[k]=kernel(features[k],features[k]);cross[k]=kernel(features[k],reference)
  rows[k]={'n':len(features[k]),'mmd2_u':independent_mmd(within[k],rr,cross[k])}
 difference=rows['phase_a']['mmd2_u']-rows['native_a']['mmd2_u']
 se=conditional_contrast_se(within['phase_a'],within['native_a'],cross['phase_a'].mean(1),cross['native_a'].mean(1))
 return {'sigma2':sigma2,'scores':rows,'phase_minus_native':{'mmd2_difference':difference,'reference_conditional_paired_jackknife_se':se,
  'meaning':'Negative favors phase. Conditional on independently drawn B and bandwidth C; not total reference/training uncertainty.'},
  'protocol':'Independent U-MMD: omit within-set diagonals, include ALL cross terms. No confidence interval on original-vs-original null distance; negative estimates retained.'}


class Extractor:
 def __init__(self,batch_size=8):
  import torch
  import transformers
  if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise RuntimeError('Feature extraction requires Slurm CUDA')
  os.environ['HF_HUB_OFFLINE']=os.environ['TRANSFORMERS_OFFLINE']='1'
  torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
  self.torch=torch;self.batch_size=batch_size
  self.source=transformers.AutoTokenizer.from_pretrained(SOURCE_MODEL,revision=SOURCE_REVISION,local_files_only=True)
  self.source.add_special_tokens({'pad_token':'[PAD]'})
  if self.source.eos_token_id!=50256 or self.source.bos_token_id!=50256 or self.source.pad_token_id!=50257 or len(self.source)!=50258:raise RuntimeError('Source tokenizer differs from training GPT2+PAD convention')
  if set(self.source.all_special_ids)!={50256,50257}:raise RuntimeError('Unexpected source special IDs')
  self.tokenizer=transformers.AutoTokenizer.from_pretrained(FEATURE_MODEL,revision=FEATURE_REVISION,local_files_only=True)
  self.tokenizer.pad_token=self.tokenizer.eos_token;self.tokenizer.padding_side='right';self.tokenizer.truncation_side='right'
  self.model=transformers.AutoModelForCausalLM.from_pretrained(FEATURE_MODEL,revision=FEATURE_REVISION,local_files_only=True).eval().cuda()
  if any(p.dtype!=torch.float32 for p in self.model.parameters()) or self.model.config.n_positions!=1024 or self.model.config.vocab_size!=50257:raise RuntimeError('Unexpected GPT2 feature model shape/dtype')
  self.runtime={'torch':torch.__version__,'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(),
   'source_special_ids':self.source.all_special_ids,'source_vocab_size':len(self.source),'feature_vocab_size':self.model.config.vocab_size,'batch_size':batch_size}
 def encode(self,ids):
  kept,stats=clean_source_ids(ids);texts=self.source.batch_decode(kept,skip_special_tokens=False,clean_up_tokenization_spaces=False)
  # Explicit ID removal must agree with faithful extended source tokenizer.
  if texts!=self.source.batch_decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False):raise RuntimeError('Source special removal disagrees with tokenizer')
  raw=self.tokenizer(texts,add_special_tokens=False,return_attention_mask=False,return_token_type_ids=False)['input_ids']
  stats['retokenized_lengths_before_truncation']=[len(x) for x in raw];stats['truncated_tokens']=[max(len(x)-1024,0) for x in raw]
  encoded=self.tokenizer(texts,return_tensors='pt',return_token_type_ids=False,add_special_tokens=False,padding='max_length',truncation=True,max_length=1024)
  indices=last_valid_indices(encoded['attention_mask'].numpy());stats['feature_lengths']=(indices+1).tolist()
  if encoded['input_ids'].max()>=50257:raise RuntimeError('Source PAD leaked into feature-model vocabulary')
  return encoded,stats
 def extract_encoded(self,encoded):
  t=self.torch;values=[];begin=time.monotonic()
  with t.no_grad():
   for start in range(0,len(encoded['input_ids']),self.batch_size):
    x=encoded['input_ids'][start:start+self.batch_size].cuda();mask=encoded['attention_mask'][start:start+self.batch_size].cuda()
    h=self.model.transformer(input_ids=x,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
    index=t.as_tensor(last_valid_indices(mask.cpu().numpy()),device='cuda')
    values.append(h[t.arange(len(x),device='cuda'),index].float().cpu().numpy())
  result=np.concatenate(values)
  if result.shape!=(len(encoded['input_ids']),1280) or not np.isfinite(result).all():raise RuntimeError('Invalid extracted features')
  return result,time.monotonic()-begin
 def extract(self,ids):
  encoded,stats=self.encode(ids);values,seconds=self.extract_encoded(encoded);return values,stats,seconds
 def padding_gate(self,encoded):
  t=self.torch;n=min(32,int(encoded['attention_mask'][0].sum()));short=encoded['input_ids'][:1,:n].cuda()
  padded=t.full((1,1024),self.tokenizer.eos_token_id,device='cuda',dtype=short.dtype);padded[:,:n]=short
  mask=t.zeros_like(padded);mask[:,:n]=1
  with t.no_grad():
   a=self.model.transformer(input_ids=short,attention_mask=t.ones_like(short),use_cache=False,return_dict=True).last_hidden_state[:,-1]
   b=self.model.transformer(input_ids=padded,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state[:,n-1]
  t.testing.assert_close(a,b,rtol=2e-5,atol=2e-5)
  return {'short_length':n,'padded_length':1024,'last_valid_matches_unpadded':True,'max_abs_error':float((a-b).abs().max()),'rtol':2e-5,'atol':2e-5}


def pilot(a):
 if a.out.exists():raise FileExistsError(a.out)
 a.out.mkdir(parents=True);start=time.monotonic()
 with np.load(a.tokens) as d:ids=d['teacher_tokens'][:16].copy()
 if ids.shape!=(16,1024):raise ValueError('Pilot needs existing16 native-length OWT sequences')
 extractor=Extractor(a.batch_size);encoded,stats=extractor.encode(ids)
 first,t1=extractor.extract_encoded(encoded);second,t2=extractor.extract_encoded(encoded)
 if not np.array_equal(first,second):raise RuntimeError('Feature re-extraction not bitwise exact')
 gate=extractor.padding_gate(encoded)
 np.savez_compressed(a.out/'pilot_features.npz',features=first,tokens=ids,lengths=np.asarray(stats['feature_lengths']))
 result={'status':'complete','kind':'extraction pilot only, existing3k original samples','protocol':PROTOCOL,'runtime':extractor.runtime,
  'source_tokens':str(a.tokens),'source_sha256':digest(a.tokens),'source_code_sha256':digest(__file__),'statistics':stats,
  'gates':{'exact_reextraction':True,'source_special_decode_exact':True,'padding':gate},'feature_forward_seconds':[t1,t2],
  'seconds_per_sequence_warm':t2/16,'projected4352_feature_forward_seconds':t2/16*4352,'total_seconds':time.monotonic()-start,'slurm_job_id':os.environ['SLURM_JOB_ID']}
 write_json(a.out/'summary.json',result);print(json.dumps(result,indent=2),flush=True)


def generate(a):
 """Fixed 10k models, actual native B2 vocabulary-noise convention."""
 import torch
 if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise RuntimeError('Generation requires Slurm CUDA')
 if a.out.exists():raise FileExistsError(a.out)
 from depth_as_time import component_share as cs,lens
 from depth_as_time.phase_share import PhaseShared,validate_phase_metadata,phase_settings
 from depth_as_time.eval_component_share import checked_metadata
 start=time.monotonic();models={};records={};checkpoint_paths={}
 teacher=lens.load_backbone('FMLM-B-OWT','cuda').eval().requires_grad_(False)
 info={'length':int(teacher.config.model.length),'vocab':int(teacher.vocab_size)}
 if info!={'length':1024,'vocab':50258}:raise RuntimeError('Wrong original model dimensions')
 fold=cs.fold_gate(teacher,info,2,20261227,2)
 for label,run,variant in [('native_a',a.native,'anchor4'),('phase_a',a.phase,'phase4')]:
  path=run/variant/'checkpoint_step10000.pt';manifest=json.loads((run/variant/'metadata.json').read_text());ck=torch.load(path,map_location='cpu',weights_only=False)
  checked_metadata(manifest,ck['metadata'])
  if ck['step']!=10000 or manifest['teacher']!='FMLM-B-OWT' or manifest['fold_batch_size']!=2 or manifest['seed']!=0:raise RuntimeError('Expected paired seed0 OWT10k/B2 models')
  if label=='phase_a':
   validate_phase_metadata(manifest);settings=phase_settings(manifest['teacher']);model=PhaseShared(teacher,settings['cut'],settings['donor'],2)
  else:
   if manifest.get('anchor_init','own')!='own' or manifest.get('anchor_source') is not None or manifest['donor']!=3:raise RuntimeError('Expected native own-anchor4 donor3')
   model=cs.ComponentShared(teacher,'anchor4',donor=3,fold_batch_size=2,anchor_init='own')
  params={n:p for n,p in model.named_parameters() if p.requires_grad}
  if params.keys()!=ck['trainable'].keys():raise RuntimeError('Checkpoint parameter names differ')
  with torch.no_grad():
   for name,p in params.items():p.copy_(ck['trainable'][name])
  counts=cs.parameter_counts(model)
  if counts['trainable']!=11877888:raise RuntimeError('Unexpected compressed parameter count')
  models[label]=model.eval();records[label]={'checkpoint':str(path),'checkpoint_sha256':digest(path),'metadata':manifest,'parameters':counts};checkpoint_paths[label]=str(path)
 if records['native_a']['parameters']!=records['phase_a']['parameters']:raise RuntimeError('Models have unequal parameter counts')
 a.out.mkdir(parents=True);sets={};metrics={k:{'kl':[],'agreement':[]} for k in models}
 for group,keys,n,seed in [('a',CANDIDATES,1024,20261229),('b',('original_b',),1024,20261230),('c',('calibration_c',),256,20261228)]:
  generator=torch.Generator(device='cuda').manual_seed(seed);tokens={k:[] for k in keys};tick=time.monotonic()
  with torch.no_grad():
   for step in range(n//2):
    z=torch.randn(2,1024,50258,device='cuda',generator=generator);ref=lens.model_logprobs(teacher,z,0.,1.);yt=ref.argmax(-1)
    tokens[keys[0]].append(yt.cpu().numpy())
    if group=='a':
     for key,model in models.items():
      got=model(z);ys=got.argmax(-1);tokens[key].append(ys.cpu().numpy())
      metrics[key]['kl'].extend((ref.exp()*(ref-got)).sum(-1).mean(-1).cpu().tolist());metrics[key]['agreement'].extend((ys==yt).float().mean(-1).cpu().tolist())
    if (step+1)%128==0:print('generation',group,2*(step+1),'/',n,flush=True)
  for key in keys:
   ids=np.concatenate(tokens[key]);clean_source_ids(ids)
   path=a.out/f'{key}.npz';np.savez_compressed(path,tokens=ids)
   sets[key]={'path':str(path.resolve()),'sha256':digest(path),'tokens_sha256':hashlib.sha256(ids.tobytes()).hexdigest(),'shape':list(ids.shape),'n':n,'seed':seed,'generation_batch_size':2}
  print('generation group',group,'seconds',time.monotonic()-tick,flush=True)
 result={'status':'complete','kind':'Independent-original OWT preservation; no real corpus reference','sets':sets,'models':records,'metrics':metrics,
  'teacher_checkpoint':str(Path(lens.CKPT_DIR)/'FMLM-B-OWT'),'teacher_weight_sha256':digest(Path(lens.CKPT_DIR)/'FMLM-B-OWT/model.safetensors'),
  'fold_gate':fold,'paired_A_noise_exact':True,'equal_parameters':True,'protocol':PROTOCOL,'source_sha256':digest(__file__),
  'seeds':SEEDS,'seconds':time.monotonic()-start,'slurm_job_id':os.environ['SLURM_JOB_ID']}
 validate_sets(result);write_json(a.out/'manifest.json',result)


def extract_full(a):
 start=time.monotonic();generation=json.loads(a.generation.read_text());validate_sets(generation)
 if generation.get('status')!='complete':raise ValueError('Incomplete generation archive')
 if (a.out/'summary.json').exists():raise FileExistsError(a.out/'summary.json')
 a.out.mkdir(parents=True,exist_ok=True);extractor=Extractor(a.batch_size);records={}
 for key in SETS:
  row=generation['sets'][key];path=Path(row['path'])
  if digest(path)!=row['sha256']:raise ValueError('Generation archive changed')
  with np.load(path) as saved:ids=saved['tokens']
  if list(ids.shape)!=row['shape'] or hashlib.sha256(ids.tobytes()).hexdigest()!=row['tokens_sha256']:raise ValueError('Token shape/hash mismatch')
  metadata={'protocol':PROTOCOL,'tokens_sha256':row['tokens_sha256'],'shape':row['shape'],'set':key,'seed':row['seed'],'batch_size':a.batch_size}
  destination=a.out/f'{key}.npz'
  if destination.exists():
   with np.load(destination) as saved:
    if json.loads(str(saved['metadata']))!=metadata:raise ValueError('Partial feature cache provenance differs')
    values=saved['features'];stats=json.loads(str(saved['statistics']))
   seconds=None
  else:
   values,stats,seconds=extractor.extract(ids)
   tmp=destination.with_suffix('.tmp.npz');np.savez_compressed(tmp,features=values,lengths=np.asarray(stats['feature_lengths']),metadata=np.asarray(json.dumps(metadata,sort_keys=True)),statistics=np.asarray(json.dumps(stats,sort_keys=True)));tmp.replace(destination)
  if values.shape!=(row['n'],1280) or values.dtype!=np.float32 or not np.isfinite(values).all():raise ValueError('Invalid feature cache')
  records[key]={'path':str(destination.resolve()),'sha256':digest(destination),'metadata':metadata,'statistics':stats,'forward_seconds':seconds}
  print('features',key,values.shape,'seconds',seconds,flush=True)
 result={'status':'complete','generation':str(a.generation.resolve()),'generation_sha256':digest(a.generation),'protocol':PROTOCOL,'feature_sets':records,
  'runtime':extractor.runtime,'source_sha256':digest(__file__),'seconds':time.monotonic()-start,'slurm_job_id':os.environ['SLURM_JOB_ID']}
 write_json(a.out/'summary.json',result)


def score(a):
 """CPU metrics, exact cached sets; algorithm seeds are not uncertainty intervals."""
 import importlib,inspect
 import importlib.metadata
 import faiss,mauve
 from threadpoolctl import threadpool_limits
 if a.out.exists():raise FileExistsError(a.out)
 summary=json.loads(a.features.read_text());generation=Path(summary['generation'])
 if summary['status']!='complete' or summary['protocol']!=PROTOCOL or digest(generation)!=summary['generation_sha256']:raise ValueError('Feature/generation provenance mismatch')
 validate_sets(json.loads(generation.read_text()));features={}
 for key in SETS:
  record=summary['feature_sets'][key]
  if digest(record['path'])!=record['sha256']:raise ValueError('Feature archive changed')
  with np.load(record['path']) as saved:
   if json.loads(str(saved['metadata']))!=record['metadata']:raise ValueError('Feature metadata changed')
   values=saved['features'];lengths=saved['lengths']
  n=256 if key=='calibration_c' else 1024
  if values.shape!=(n,1280) or values.dtype!=np.float32 or not np.isfinite(values).all() or lengths.shape!=(n,) or np.any(lengths<1) or np.any(lengths>1024):raise ValueError('Invalid feature shape/dtype/lengths')
  features[key]=values
 settings=dict(num_buckets='auto',pca_max_data=-1,kmeans_explained_var=.9,kmeans_num_redo=5,kmeans_max_iter=500,divergence_curve_discretization_size=25,mauve_scaling_factor=5,use_float64=False)
 for key,value in settings.items():
  if inspect.signature(mauve.compute_mauve).parameters[key].default!=value:raise ValueError('Official MAUVE defaults changed')
 a.out.mkdir(parents=True);faiss.omp_set_num_threads(1);start=time.monotonic()
 result={'status':'running','protocol':PROTOCOL,'generation_sha256':digest(generation),'features_summary_sha256':digest(a.features),
  'primary_comparison':'phase_a versus native_a against the SAME INDEPENDENT original_b; original_a versus original_b is equal-n reference',
  'real_reference_available':False,'mmd':mmd_scores(features),'mauve':{},'mauve_settings':settings,'mauve_primary_seed':25,'mauve_algorithm_seeds':[25,26,27],
  'uncertainty':'MAUVE seeds describe algorithm variation only. MMD phase-minus-native jackknife conditions on original B/bandwidth C, not training-run or total reference uncertainty. No CI on original-original null distance.',
  'official_mauve_source_sha256':digest(importlib.import_module('mauve.compute_mauve').__file__),
  'versions':{name:importlib.metadata.version(name) for name in ['mauve-text','faiss-cpu','numpy','scipy','scikit-learn']},'source_sha256':digest(__file__)}
 with threadpool_limits(limits=1):
  for key in CANDIDATES:
   result['mauve'][key]={}
   for seed in [25,26,27]:
    tick=time.monotonic();value=mauve.compute_mauve(p_features=features['original_b'],q_features=features[key],seed=seed,**settings)
    result['mauve'][key][str(seed)]={name:float(getattr(value,name)) for name in ['mauve','mauve_star','frontier_integral','frontier_integral_star']}
    result['mauve'][key][str(seed)].update(num_buckets=int(value.num_buckets),seconds=time.monotonic()-tick,p_hist=value.p_hist.tolist(),q_hist=value.q_hist.tolist(),divergence_curve=value.divergence_curve.tolist())
    write_json(a.out/'summary.json',result);print(key,seed,'MAUVE',value.mauve,flush=True)
 result.update(status='complete',seconds=time.monotonic()-start);write_json(a.out/'summary.json',result)


def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 q=sub.add_parser('pilot');q.add_argument('--tokens',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--batch-size',type=int,default=8)
 q=sub.add_parser('generate');q.add_argument('--native',type=Path,required=True);q.add_argument('--phase',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
 q=sub.add_parser('features');q.add_argument('--generation',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--batch-size',type=int,default=8)
 q=sub.add_parser('score');q.add_argument('--features',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
 a=p.parse_args();{'pilot':pilot,'generate':generate,'features':extract_full,'score':score}[a.command](a)

if __name__=='__main__':main()
