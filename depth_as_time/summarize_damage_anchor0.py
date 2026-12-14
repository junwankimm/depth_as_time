"""Equal-budget comparison for preselected own-native anchor0 baseline."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path('depth_as_time/results')
OUT=ROOT/'continuation_20261103'

def paired(a,b):
    d=np.asarray(a,float)-np.asarray(b,float)
    ix=np.random.default_rng(20261217).integers(0,len(d),(5000,len(d)))
    return {'mean':float(d.mean()),'paired_sequence_ci95':np.quantile(d[ix].mean(1),[.025,.975]).tolist()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step',type=int,choices=[3000,10000],default=3000)
    step=parser.parse_args().step
    summary={'step':step,'protocol':'Preselected highest fixed-donor frozen KL slot0 versus existing own-native slots at the declared identical training-step budget. Primary heldout seed1000003; separate matched fresh quality/retention noise. Positive agreement difference favors anchor0; positive KL difference disfavors it. Bootstrap conditions on checkpoint and finite noise sample.', 'models':{},'source_sha256':{}}
    for dataset,transition,slots,reference in [('lm1b',6,[5,6,7],ROOT/'mechanism_audit/share_pilot_seed0'),('owt',4,[3,4,5],OUT/'owt_pilot_seed0')]:
        run=OUT/f'{dataset}_damage_anchor0_seed0'
        rows={0:run/'anchor0',**{s:reference/f'anchor{s}' for s in slots}}
        if step==3000:rows[11]=OUT/f'{dataset}_terminal_seed0/anchor11'
        arrays={s:dict(np.load(p/f'eval_step{step}.npz')) for s,p in rows.items()}
        y=arrays[0]['teacher_tokens'];params=json.loads((rows[0]/'parameters.json').read_text())['student']
        for s,p in rows.items():
            if not np.array_equal(y,arrays[s]['teacher_tokens']):raise RuntimeError(f'Teacher arrays differ {dataset} {s}')
            if json.loads((p/'parameters.json').read_text())['student'] != params:raise RuntimeError('Unequal parameters')
            path=p/f'eval_step{step}.npz';summary['source_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        values={}
        for s,a in arrays.items():
            agreement=(a['student_tokens']==y).mean(1)
            values[str(s)]={'agreement':float(agreement.mean()),'kl':float(a['kl'].mean()),'anchor0_minus_slot_agreement':paired((arrays[0]['student_tokens']==y).mean(1),agreement),'anchor0_minus_slot_kl':paired(arrays[0]['kl'],a['kl'])}
        quality_files=[OUT/f'{dataset}_damage_anchor0_seed0_{step}.json',ROOT/f'mechanism_audit/anchor_own_seed0_quality_{step}.json' if dataset=='lm1b' else OUT/f'owt_quality_seed0_{step}.json']
        if step==3000:quality_files.append(OUT/f'{dataset}_terminal_seed0_3000.json')
        quality={};teacher=None
        for path in quality_files:
            record=json.loads(path.read_text())
            for name,v in record['models'].items():
                if name not in {f'anchor{s}' for s in rows}:continue
                data=dict(np.load(path.with_name(path.stem+'_'+name+'.npz')))
                if teacher is None:teacher=data['teacher_tokens']
                if not np.array_equal(teacher,data['teacher_tokens']):raise RuntimeError('Fresh evaluation teacher arrays differ')
                if v['parameters'] != params:raise RuntimeError('Fresh evaluation unequal parameters')
                quality[name]={k:v[k] for k in ('agreement','kl','gen_ppl','entropy')}
            summary['source_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        summary['models'][dataset]={'transition':transition,'exact_teacher_arrays':True,'equal_parameters':params,'heldout':values,'fresh_quality':quality}
    destination=OUT/f'damage_anchor0_comparison_{step}.json'
    with destination.open('x') as f:json.dump(summary,f,indent=2,allow_nan=False)
    print(json.dumps(summary['models'],indent=2))

if __name__=='__main__':main()
