"""Explicit new learning-rate run, preserving weights, Adam moments, RNG and history."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def fork_payload(payload,lr):
 if not math.isfinite(lr) or lr<=0:raise ValueError('Learning rate must be finite and positive')
 if payload.get('artifact_type')=='evaluation_only' or payload.get('metadata',{}).get('evaluation_only'):
  raise ValueError('Cannot fork an evaluation-only export')
 required={'metadata','trainable','optimizer','generator','step','curve'}
 if not required.issubset(payload):raise ValueError('Missing training checkpoint state')
 old=payload['metadata']['lr'];optimizer=payload['optimizer']
 if not optimizer['param_groups'] or any(g['lr']!=old for g in optimizer['param_groups']):
  raise ValueError('Source metadata and optimizer learning rate disagree')
 return {**payload,'metadata':{**payload['metadata'],'lr':lr},
         'optimizer':{**optimizer,'param_groups':[{**g,'lr':lr} for g in optimizer['param_groups']]}}


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--source',type=Path,required=True);p.add_argument('--checkpoint-name',required=True)
 p.add_argument('--variant',default='anchor6');p.add_argument('--lr',type=float,required=True)
 p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 import torch
 from depth_as_time.component_share import write_json,parse_variants
 from depth_as_time.eval_component_share import checked_metadata
 from depth_as_time.refine_component_ema import assert_exact,atomic_save
 if a.out.exists():raise FileExistsError(a.out)
 source_args=json.loads((a.source/'args.json').read_text())
 if a.variant not in parse_variants(source_args['variants']):raise ValueError('Variant absent from source')
 source=a.source/a.variant/a.checkpoint_name;source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
 payload=torch.load(source,map_location='cpu',weights_only=False)
 checked_metadata(json.loads((a.source/a.variant/'metadata.json').read_text()),payload['metadata'])
 forked=fork_payload(payload,a.lr)
 restored=fork_payload(forked,payload['metadata']['lr']);assert_exact(payload,restored)
 directory=a.out/a.variant;directory.mkdir(parents=True)
 atomic_save(forked,directory/'last.pt')
 loaded=torch.load(directory/'last.pt',map_location='cpu',weights_only=False);assert_exact(forked,loaded)
 assert hashlib.sha256(source.read_bytes()).hexdigest()==source_hash
 write_json(a.out/'args.json',{**source_args,'variants':a.variant,'lr':a.lr,'out':str(a.out),'resume':False})
 write_json(directory/'metadata.json',forked['metadata']);write_json(directory/'curve.json',forked['curve'])
 write_json(a.out/'lr_fork.json',{'protocol':'Only metadata.lr and Adam param-group lr change; exact weights, all other Adam fields, generator, step and full history preserved. Ordinary resume remains strict.',
  'source':str(source.resolve()),'source_sha256':source_hash,'source_step':payload['step'],'old_lr':payload['metadata']['lr'],'new_lr':a.lr,
  'exact_initialization_and_serialization_gate':True,'fork_sha256':hashlib.sha256((directory/'last.pt').read_bytes()).hexdigest(),
  'source_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
 print(f'Exact learning-rate fork: {source} -> {a.out}',flush=True)

if __name__=='__main__':main()
