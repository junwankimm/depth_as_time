"""OWT matched slot/source identification and fresh-sample convergence summary."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def check_tokens(reference, current):
    if not np.array_equal(reference, current):
        raise ValueError('Teacher tokens differ; sequence pairing is invalid')


def factorial_contrasts(a):
    return {'slot4_minus_slot5_averaged_over_sources': (a[4,4]+a[4,5]-a[5,4]-a[5,5])/2,
            'source4_minus_source5_averaged_over_slots': (a[4,4]+a[5,4]-a[4,5]-a[5,5])/2,
            'interaction': a[4,4]-a[5,4]-a[4,5]+a[5,5],
            'slot_effect_given_source4': a[4,4]-a[5,4],
            'slot_effect_given_source5': a[4,5]-a[5,5]}


def interval(x):
    x=np.asarray(x,dtype=float)
    index=np.random.default_rng(20261117).integers(len(x),size=(5000,len(x)))
    return {'mean':float(x.mean()), 'sequence_bootstrap_ci95':np.quantile(x[index].mean(1),[.025,.975]).tolist(),
            'n_sequences':len(x)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True,help='directory with the OWT eval_component_share.py outputs')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    names=['owt_quality_seed0_3000','owt_quality_seed0_10000',
           'owt_source4_slot5_seed0_3000','owt_source5_slot4_seed0_3000',
           'owt_equal_seed0_3000','owt_terminal_seed0_3000']
    # The terminal-slot baseline (names[5]) is not reported in the paper; it is optional.
    if not (a.root/(names[5]+'.json')).exists():names=names[:5]
    records={};reference=None;hashes={}
    for name in names:
        path=a.root/(name+'.json');record=json.loads(path.read_text());records[name]=record
        if (record['args']['seed'],record['args']['n'],record['args']['batch_size'])!=(20261117,256,2):
            raise ValueError('Fresh-noise protocol mismatch')
        hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        for variant,model in record['models'].items():
            if (model['teacher'],model['donor'],model['fold_batch_size'],model['training_seed'])!=('FMLM-B-OWT',3,2,0):
                raise ValueError('Model protocol mismatch')
            if model['parameters']['whole_model']!=89422162:
                raise ValueError('Model capacity mismatch')
            token_path=path.with_name(path.stem+'_'+variant+'.npz')
            with np.load(token_path) as data:
                if reference is None:reference=data['teacher_tokens'].copy()
                else:check_tokens(reference,data['teacher_tokens'])
                measured=(data['student_tokens']==reference).mean(1)
                if not np.allclose(measured,model['per_sequence_agreement'],rtol=0,atol=1e-12):
                    raise ValueError('Reported agreement does not reproduce tokens')
            hashes[str(token_path)]=hashlib.sha256(token_path.read_bytes()).hexdigest()
    cells={(4,4):records[names[0]]['models']['anchor4'],(5,5):records[names[0]]['models']['anchor5'],
           (5,4):records[names[2]]['models']['anchor5'],(4,5):records[names[3]]['models']['anchor4']}
    for (slot,source),model in cells.items():
        if model['step']!=3000 or model['anchor_init']!='own' or (model['anchor_source'] if model['anchor_source'] is not None else slot)!=source:
            raise ValueError('Factorial cell metadata mismatch')
    values={cell:np.asarray(model['per_sequence_agreement']) for cell,model in cells.items()}
    result={'protocol':'OWT donor3,seed0,B2. Slot4/5 x originalMLP4/5 factorial at3000updates. '
                'Identical fresh256 sequences seed20261117 and89,422,162parameters verified. '
                'Sequence bootstrap conditions on fitted checkpoints; no model-population or unique-slot claim.',
            'factorial':{key:interval(value) for key,value in factorial_contrasts(values).items()},
            'paired_native_slot4_minus_slot5':{},'equal_init_slot4_minus_slot5':None,
            'terminal_minus_slot4_3000':None,'quality':{},'source_sha256':hashes}
    for name in names:
        record=records[name]
        result['quality'][name]={'teacher':record['teacher'],'models':{
            variant:{key:value for key,value in model.items() if not key.startswith('per_sequence')}
            for variant,model in record['models'].items()}}
    for name,step in [(names[0],3000),(names[1],10000)]:
        models=records[name]['models']
        if any(model['step']!=step for model in models.values()):raise ValueError('Native checkpoint step mismatch')
        result['paired_native_slot4_minus_slot5'][str(step)]=interval(
            np.asarray(models['anchor4']['per_sequence_agreement'])-models['anchor5']['per_sequence_agreement'])
    equal=records[names[4]]['models']
    if any(m['step']!=3000 or m['anchor_init']!='shared' or m['anchor_source'] is not None for m in equal.values()):
        raise ValueError('Equal-init metadata mismatch')
    result['equal_init_slot4_minus_slot5']=interval(
        np.asarray(equal['anchor4']['per_sequence_agreement'])-equal['anchor5']['per_sequence_agreement'])
    if len(names)>5:
        terminal=records[names[5]]['models']['anchor11']
        if terminal['step']!=3000 or terminal['anchor_init']!='own' or terminal['anchor_source'] is not None:
            raise ValueError('Terminal baseline mismatch')
        result['terminal_minus_slot4_3000']=interval(np.asarray(terminal['per_sequence_agreement'])-values[4,4])
    # Optional, not reported in the paper: commitment retention and strict-mask quality audit.
    result['commit_retention']={}
    for step in (3000,10000):
        path=a.root/f'commit_joint_owt_seed0_{step}.json'
        if not path.exists():continue
        matched=json.loads(path.read_text())
        result['commit_retention'][str(step)]={key:matched[key] for key in ('raw','joint_matched')}
        result['source_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    path=a.root/'owt_quality_seed0_10000_audit.json'
    audit=json.loads(path.read_text()) if path.exists() else None
    if audit is not None:
      result['strict_quality_10000']={
        variant:{'ppl':model['strict']['ppl'],
                 'sequence_bootstrap_ci95':model['strict']['sequence_bootstrap_ci95'],
                 'mean_repeated_bigram_fraction':model['mean_repeated_bigram_fraction']}
        for variant,model in audit['models'].items()}
      result['strict_quality_ratio_to_original_10000']={
        variant:ratios['strict'] for variant,ratios in audit['paired_ppl_ratio_to_teacher'].items()}
      result['source_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    result['source_sha256'][str(Path(__file__))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k not in ('quality','source_sha256')},indent=2))


if __name__=='__main__':main()
