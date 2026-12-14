"""Stable same-FMLM diagonal target collection; conditional fits are separate."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from depth_as_time import probe_time_calibration as C
from depth_as_time.probe_self_horizon import file_hash, atomic_json
from depth_as_time.probe_diagonal_rollout import physical_union_grid, euler_update, endpoint_metrics


def source_control_gate(raw, normalized):
    for name in ('answer','layer_0'):
        if not np.array_equal(raw[name],normalized[name]):raise ValueError('Baseline changed')
    error=float(np.max(np.abs(normalized['layer_12']-raw['answer'])))
    if error>2e-6:raise ValueError('Normalized final hidden is not the answer')
    return {'endpoint_error':error,'baseline_exact':True}


def conditional_curves(baseline, augmented, shuffled):
    names=[f'query_{j}' for j in range(9)]
    val=np.array([augmented[t]['validation_r2']-baseline[t]['validation_r2'] for t in names])
    raw=np.array([augmented[t]['r2']-baseline[t]['r2'] for t in names])
    relative=np.array([1-np.sum(augmented[t]['per_sequence_sse'])/np.sum(baseline[t]['per_sequence_sse']) for t in names])
    valrelative=np.array([val[j]/max(1-baseline[t]['validation_r2'],1e-12) for j,t in enumerate(names)])
    return {'raw_delta_r2_by_query':raw.tolist(),'relative_residual_gain_by_query':relative.tolist(),
        'raw_delta_selection':{'index':int(val.argmax())},'relative_gain_selection':{'index':int(valrelative.argmax())},
        'all_queries_eligible':True,'note':'Final diagonal query is a distinct trajectory target, not own-answer identity.'}


def collect(a,torch):
    from depth_as_time import lens
    source=json.loads(a.source.read_text())
    if (source['model'],source['seed'],source['n'],source['batch_size'])!=('lm1b',20261211,128,2):raise ValueError('Unexpected source protocol')
    for record in source['arrays'].values():
        if file_hash(record['path'])!=record['sha256']:raise ValueError('Source cache hash mismatch')
    cached={k:np.load(v['path'],mmap_mode='r') for k,v in source['arrays'].items()}
    reference=np.load(a.pilot/'self_diagonal_1024_query_hidden.npy',mmap_mode='r')
    pilot=json.loads((a.pilot/'summary.json').read_text())
    if not pilot['convergence']['self_diagonal']['512_vs_1024']['pass']:raise ValueError('Numerical qualification failed')
    model=lens.load_backbone(str(Path(lens.CKPT_DIR)/'FMLM-B-LM1B')).eval().requires_grad_(False)
    if model.is_di4c or model.causal:raise ValueError('Unsupported model')
    length=int(model.config.model.length);vocab=int(model.vocab_size);positions=source['positions']
    lut=lens.TimeLUT(vocab)
    canonical=lut.tau_to_t(np.arange(8,dtype=np.float32)/8).astype(np.float32);canonical[0]=0
    grid=physical_union_grid(1024,canonical,lut.t_to_tau)
    tau=torch.tensor(grid['tau'],device='cuda');physical=torch.tensor(grid['physical_t'],device='cuda')
    selected=grid['query_indices'].tolist()+[grid['actual_steps']-1]
    if grid['actual_steps']!=1031:raise ValueError('Unexpected grid')
    saved=pilot['schedule']['1024']
    if selected!=saved['selected_query_indices'] or not np.array_equal(grid['physical_t'],np.asarray(saved['physical_t'],np.float32)):raise ValueError('Pilot grid differs')
    directory=a.out/'features';directory.mkdir(parents=True,exist_ok=False)
    shape=(128,64,768)
    arrays={f'query_{j}':np.lib.format.open_memmap(directory/f'query_{j}.npy',mode='w+',dtype=np.float32,shape=shape) for j in range(9)}
    gates={'cached_source_max_abs':0.,'native_wrapper_max_abs':0.,'cached_tau0_max_abs':0.,'pilot_query_max_abs':0.}
    metrics={};tokens=[];generator=torch.Generator(device='cuda').manual_seed(20261211);start=time.monotonic()
    for begin in range(0,128,2):
        z=torch.randn(2,length,vocab,device='cuda',generator=generator)
        hs,c=lens.hidden_states(model,z,0.,1.)
        for j,h in enumerate(hs):
            value=h[:,positions].float().cpu().numpy()
            gates['cached_source_max_abs']=max(gates['cached_source_max_abs'],float(np.max(np.abs(value-cached[f'layer_{j}'][begin:begin+2]))))
        answer=model.output_layer.norm_final(hs[-1]).float()[:,positions].cpu().numpy()
        gates['cached_source_max_abs']=max(gates['cached_source_max_abs'],float(np.max(np.abs(answer-cached['answer'][begin:begin+2]))))
        one=lens.readout(model,hs[-1],c);del hs,c
        if begin==0:gates['native_wrapper_max_abs']=float((one-lens.model_logprobs(model,z,0.,1.)).abs().max())
        x=z.clone()
        for j in range(grid['actual_steps']):
            hs,c=lens.hidden_states(model,x,tau[j],tau[j]);logp=lens.readout(model,hs[-1],c)
            if j in selected:
                q=selected.index(j);value=model.output_layer.norm_final(hs[-1]).float()[:,positions].cpu().numpy()
                arrays[f'query_{q}'][begin:begin+2]=value
                if q==0:gates['cached_tau0_max_abs']=max(gates['cached_tau0_max_abs'],float(np.max(np.abs(value-cached['tau_0'][begin:begin+2]))))
                if begin<16:gates['pilot_query_max_abs']=max(gates['pilot_query_max_abs'],float(np.max(np.abs(value-reference[q,begin:begin+2]))))
            if begin==0 and j in (0,grid['actual_steps']//2,grid['actual_steps']-1):
                gates['native_wrapper_max_abs']=max(gates['native_wrapper_max_abs'],float((logp-lens.model_logprobs(model,x,tau[j],tau[j])).abs().max()))
            if j<grid['actual_steps']-1:x=euler_update(x,logp.exp(),physical[j],physical[j+1])
            del hs,c
        for k,v in endpoint_metrics(one,logp,torch).items():metrics.setdefault(k,[]).append(v)
        tokens.append(logp.argmax(-1).cpu().numpy())
        if any(gates.values()):raise RuntimeError(f'Exact collection gate failed: {gates}')
        del z,x,one,logp
        if begin%8==0:print('collected',begin+2,'/128 seconds',time.monotonic()-start,flush=True)
    for x in arrays.values():x.flush()
    np.savez(a.out/'per_sequence.npz',**{k:np.concatenate(v) for k,v in metrics.items()},endpoint_tokens=np.concatenate(tokens))
    metadata={'model':'lm1b','n':128,'seed':20261211,'positions':positions,'batch_size':2,
        'source_manifest':str(a.source.resolve()),'source_manifest_sha256':file_hash(a.source),'pilot':str(a.pilot.resolve()),
        'schedule':saved,'target_kind':'Same-FMLM integrated diagonal field; physical-union solver1031NFEs',
        'endpoint':'Final query at physical1023/1024 is eligible; not own-answer identity',
        'gates':gates,'seconds':time.monotonic()-start,'job_id':os.environ['SLURM_JOB_ID'],
        'arrays':{k:{'path':str((directory/(k+'.npy')).resolve()),'shape':list(shape),'sha256':file_hash(directory/(k+'.npy'))} for k in arrays},
        'source_hashes':{str(Path(p).resolve()):file_hash(p) for p in [__file__,lens.__file__]}}
    atomic_json(directory/'manifest.json',metadata);(a.out/'SUCCESS').touch()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--pilot',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm required')
    if a.out.exists():raise FileExistsError(a.out)
    import torch
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode():collect(a,torch)

if __name__=='__main__':main()
