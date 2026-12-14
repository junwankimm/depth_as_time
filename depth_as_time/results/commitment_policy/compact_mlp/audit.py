"""Reconstruct compact candidate fidelity and inspect the actual standalone model files."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify(ds):
    folder=OUT/ds
    fit=json.loads((folder/'fit.json').read_text())
    res=json.loads((folder/'results.json').read_text())
    const=json.loads((folder/'constant.json').read_text())
    guard=json.loads((folder/'deployment_check.json').read_text())
    assert sha(OUT/'CONSTANT_PROTOCOL.md')==const['protocol_sha256']
    assert sha(OUT/'constant_control.py')==const['source_sha256']
    assert sha(OUT/'PROTOCOL.md')==fit['protocol_sha256']
    assert sha(ROOT.parent/'compact_commitment_mlp.py')==fit['script_sha256']
    assert sha(folder/'tokens.npz')==res['tokens_sha256']==const['primary_tokens_sha256']
    assert sha(folder/'constant_tokens.npz')==const['constant_tokens_sha256']
    assert sha(folder/'constant_values.npz')==const['constant_values_sha256']
    docs={}
    for role,filename,key in [('peak','compact64.safetensors','artifact_sha256'),
                              ('successor','compact64_successor.safetensors','successor_sha256')]:
        path=folder/filename
        assert sha(path)==fit[key]
        with path.open('rb') as f:
            header=json.loads(f.read(int.from_bytes(f.read(8),'little')))
        architecture=json.loads(header.pop('__metadata__')['architecture'])
        # The only full-width bank is shared. Both compact factors and both
        # stored biases are present, and there are no hidden private 3072 matrices.
        shared=[k for k,v in header.items() if '.mlp.' in k and v['shape']==[3072,768]]
        compact=[v['shape'] for k,v in header.items() if '.mlp.local.' in k]
        assert len(shared)==1 and sorted(compact)==sorted([[64,768],[64],[768,64],[768]])
        assert sum(math.prod(v['shape']) for k,v in header.items() if k!='rotary_emb.inv_freq')==architecture['parameters']
        assert math.prod(header['rotary_emb.inv_freq']['shape'])==architecture['buffers']==32
        slot=str(architecture['slot'])
        assert architecture['source_checkpoint_sha256']==fit['checkpoint_sources'][slot]['sha256']
        docs[role]={'sha256':sha(path),'bytes':path.stat().st_size,'parameter_count':architecture['parameters'],
                    'shared_full_MLP_banks':len(shared),'compact_shapes':compact}
    archive=ROOT/'referee_development'/('LM1B_fresh128_cpu_61453.npz' if ds=='LM1B' else 'OWT_fresh128_cpu_assembled.npz')
    controls=ROOT/'commitment_exchange'/(ds+'_trained.npz')
    widthfit=json.loads((folder/'width_fit.json').read_text())
    width=json.loads((folder/'width_results.json').read_text())
    assert widthfit['source_sha256']==sha(OUT/'width_control.py')
    assert widthfit['protocol_sha256']==sha(OUT/'WIDTH_PROTOCOL.md')
    for role,item in widthfit['exports'].items():
        fpath=folder/item['path']
        assert sha(fpath)==item['sha256'] and fpath.stat().st_size==item['bytes']
        with fpath.open('rb') as f:
            header=json.loads(f.read(int.from_bytes(f.read(8),'little')))
        desc=json.loads(header.pop('__metadata__')['architecture'])
        local=[v['shape'] for k,v in header.items() if '.mlp.local.' in k]
        assert sorted(local)==sorted([[256,768],[256],[768,256],[768]]) and desc['family']=='pruned_gelu'
        assert sum(math.prod(v['shape']) for k,v in header.items() if k!='rotary_emb.inv_freq')==item['parameters']
        assert len([k for k,v in header.items() if '.mlp.' in k and v['shape']==[3072,768]])==1
        docs['width256_slot'+role]=item
    for tag,row in width.items():
        npz=folder/f'width_{tag}_tokens.npz'
        assert sha(npz)==row['arrays_sha256']
        p=fit['export']['slot']; n=row['end']-row['begin']
        boot=np.random.default_rng(61886).integers(n,size=(4000,n))
        with np.load(npz) as w:
            if tag=='confirmation':
                with np.load(archive) as native_ref:
                    np.testing.assert_array_equal(w['native'],native_ref['s_tokens'][row['begin']:row['end'],-1])
                    np.testing.assert_array_equal(w['solver'],native_ref['t_tokens'][row['begin']:row['end'],-1])
            for ref,metrics in row['results'].items():
                agreements={k:(w[k]==w[ref]).mean(1) for k in metrics['agreements']}
                for k,a in agreements.items():
                    np.testing.assert_allclose(a.mean(),metrics['agreements'][k]['mean'],atol=1e-15,rtol=0)
                for r in [p+1,0]:
                    derr=100*((agreements[f'{p}_256']-agreements[f'{p}_64'])-(agreements[f'{r}_256']-agreements[f'{r}_64']))
                    measured=metrics['paired'][f'peak_minus_{r}_width_interaction_pp']
                    np.testing.assert_allclose([derr.mean(),*np.quantile(derr[boot].mean(1),[.025,.975])],
                                               [measured['mean'],*measured['paired_sequence_ci95']],rtol=0,atol=1e-12)
    idx=res['confirmation']['indices']
    with np.load(folder/'tokens.npz') as a,np.load(archive) as old,np.load(controls) as historical,np.load(folder/'constant_tokens.npz') as con:
        np.testing.assert_array_equal(a['native'],old['s_tokens'][:,-1])
        np.testing.assert_array_equal(a['solver'],old['t_tokens'][:,-1])
        assert old['cross_steps'][-1]==127 and int(old['seed'])==61453
        for k in a.files:
            if k.endswith(('_full','_retied')):np.testing.assert_array_equal(a[k],historical[k])
        for pop in ('screen','confirmation','combined'):
            lo,hi=res[pop]['indices']
            for ref in ('native','solver'):
                for k,metrics in res[pop]['metrics'][ref]['arms'].items():
                    observed=(a[k][lo:hi]==a[ref][lo:hi]).mean()
                    np.testing.assert_allclose(metrics['agreement']['mean'],observed,rtol=0,atol=1e-15)
                for k,metrics in const[pop][ref].items():
                    yy=con[k] if k in con.files else a[k]
                    np.testing.assert_allclose(metrics['agreement']['mean'],(yy[lo:hi]==a[ref][lo:hi]).mean(),rtol=0,atol=1e-15)
        boot=np.random.default_rng(61883).integers(idx[1]-idx[0],size=(4000,idx[1]-idx[0]))
        for ref in ['native','solver']:
            k=str(fit['export']['slot'])+'_'+res['selected']
            ids=a[k][idx[0]:idx[1]]
            sc=(ids==a[ref][idx[0]:idx[1]]).mean(1)
            ckey=str(fit['export']['slot'])+'_constant'
            comp=(con[ckey][idx[0]:idx[1]]==a[ref][idx[0]:idx[1]]).mean(1)
            q=np.quantile((100*(sc-comp))[boot].mean(1),[.025,.975])
            np.testing.assert_allclose(q,const['confirmation'][ref][ckey]['width64_minus_this_pp']['paired_sequence_ci95'],rtol=0,atol=1e-12)
    peak=fit['export']['slot']
    for path,info in guard.items():
        assert info['weight_sources_opened']==[path]
        assert info['sha256']==sha(folder/path)
        assert info['tokens_exact']==(128 if ds=='LM1B' else 1024)
        expected=widthfit['exports'][str(peak)]['parameters'] if info['seed']==61885 else fit['export']['parameters']
        assert info['learned_parameters']==expected
    assert len(guard)==4
    return {'exports':docs,'standalone_forward_checks':guard,'reference_sha256':sha(archive),'trained_controls_sha256':sha(controls),
            'checkpoint_sha256':{k:v['sha256'] for k,v in fit['checkpoint_sources'].items()},
            'checks':['source and artifact digests','no second full-width MLP in any export','all headline agreement rows reconstructed',
                      'native FMLM and solver arrays exactly match original archive','full/retied controls match historical archive',
                      'confirmation paired rank64-minus-constant intervals independently reconstructed','all GELU width interactions independently reconstructed from per-token IDs']}


if __name__=='__main__':
    out={ds:verify(ds) for ds in ('LM1B','OWT')}
    out['audit_script_sha256']=sha(Path(__file__))
    (OUT/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
