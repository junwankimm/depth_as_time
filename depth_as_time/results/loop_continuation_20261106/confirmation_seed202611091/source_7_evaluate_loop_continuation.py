"""Fixed fresh1024 evaluation and same-checkpoint12/16/20-call intervention."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
from depth_as_time.loop_continuation import restore,target_function,route_counts,source_hashes
from depth_as_time.loop_quality import digest,write


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--include-fast',action='store_true')
    p.add_argument('--seed',type=int,choices=[202611071,202611091],default=202611071);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm required')
    import numpy as np
    import torch
    from depth_as_time import lens,component_share as cs
    a.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,a.out/Path(__file__).name)
    sources=source_hashes();sources[str(Path(__file__))]=digest(__file__)
    for i,path in enumerate(sources):shutil.copy2(path,a.out/f'source_{i}_{Path(path).name}')
    teacher=lens.load_backbone('FMLM-B-LM1B','cuda').eval().requires_grad_(False);target=target_function(teacher)
    arms=['base','pre']+(['pre_fast'] if a.include_fast else [])
    models={};checkpoints={};metadata={};generators=[]
    for arm in arms:
        directory=a.runs/arm;path=directory/'checkpoint_step10000.pt'
        done=json.loads((directory/'completion.json').read_text());sha=digest(path)
        assert sha==done['checkpoint_sha256'] and done['step']==10000 and done['source_and_parent_unchanged']
        model,opt,gen,ck=restore(teacher,path,arm=='pre_fast')
        assert ck['step']==10000
        assert ck['metadata']['source_sha256']==source_hashes(), 'Training/evaluation source mismatch'
        models[arm]=model;checkpoints[arm]=dict(path=str(path),sha256=sha);metadata[arm]=ck['metadata'];generators.append(done['generator_sha256'])
        del opt,gen,ck
    assert len(set(generators))==1
    def with_repeat(model,extra):
        def fn(z):
            model.extra=extra
            return model(z)
        return fn
    functions={'original_1step':lambda z:lens.model_logprobs(teacher,z,0.,1.),'trained_base':models['base']}
    descriptions={'original_1step':dict(outer_steps=1,block_calls=12,parameters=cs.parameter_counts(teacher)),
                  'trained_base':dict(outer_steps=1,block_calls=12,parameters=cs.parameter_counts(models['base']))}
    for arm in arms[1:]:
        for extra in [0,1,2]:
            name=f'{arm}_r{extra}';functions[name]=with_repeat(models[arm],extra)
            descriptions[name]=dict(arm=arm,extra=extra,outer_steps=1,block_calls=len(route_counts(extra)),
                  trained_extra=1,parameters=cs.parameter_counts(models[arm]),gate=float(models[arm].repeat_gate.tanh().detach()))
    result=dict(args=dict(n=1024,batch_size=8,seed=a.seed,step=10000),tokenizer='google-bert/bert-base-uncased',teacher={},models={},
           descriptions=descriptions,checkpoints=checkpoints,metadata=metadata,training_noise_states_equal=True,
           protocol='Fresh fixed1024. Same FMLM2 gamma0 target; all candidates single outer step. r0/r2 are ablation/extrapolation of a checkpoint trained at r1. Different arms compared at equal updates, not equal trainingFLOPs.',
           source_sha256=sources,job_id=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),torch=torch.__version__)
    common=None
    with torch.no_grad():
        for name,fn in functions.items():
            gen=torch.Generator(device='cuda').manual_seed(a.seed);ys=[];yt=[];kl=[];agree=[]
            for _ in range(128):
                z=torch.randn(8,128,30522,device='cuda',generator=gen);ref=target(z);got=fn(z)
                pred,truth=got.argmax(-1),ref.argmax(-1);ys.append(pred.cpu());yt.append(truth.cpu())
                kl.extend((ref.exp()*(ref-got)).sum(-1).mean(-1).cpu().tolist());agree.extend((pred==truth).float().mean(-1).cpu().tolist())
            ys,yt=torch.cat(ys),torch.cat(yt)
            if common is None:common=yt
            assert torch.equal(common,yt)
            entropy=[]
            for row in ys:
                _,counts=torch.unique(row,return_counts=True);entropy.append(float(torch.special.entr(counts.float()/counts.sum()).sum()))
            result['models'][name]=dict(agreement=float(np.mean(agree)),kl=float(np.mean(kl)),entropy=float(np.mean(entropy)),
                 per_sequence_agreement=agree,per_sequence_kl=kl)
            np.savez_compressed(a.out/f'evaluation_{name}.npz',student_tokens=ys.numpy(),teacher_tokens=yt.numpy())
            write(a.out/'evaluation.json',result);print('EVAL',name,result['models'][name]['agreement'],result['models'][name]['kl'],flush=True)
        functions['original_2step']=target;timing={}
        for fn in functions.values():
            for _ in range(5):fn(torch.randn(8,128,30522,device='cuda')).argmax(-1)
        torch.cuda.synchronize();rng=random.Random(a.seed);raw={name:[] for name in functions}
        for _ in range(40):
            names=list(functions);rng.shuffle(names)
            for name in names:
                torch.cuda.synchronize();beg=time.perf_counter()
                z=torch.randn(8,128,30522,device='cuda');pred=functions[name](z).argmax(-1)
                torch.cuda.synchronize();raw[name].append(1000*(time.perf_counter()-beg))
        for name,values in raw.items():timing[name]=dict(raw_ms=values,median_ms=float(np.median(values)),p90_ms=float(np.quantile(values,.9)))
    write(a.out/'timing.json',dict(batch_size=8,methods=timing,scope='Same-allocation eager Gaussian-through-argmax,5warmups/40 randomized trials, GPU synchronized; no loading/tokenizer/scorer.'))
    for record in checkpoints.values():assert digest(record['path'])==record['sha256']
    assert sources=={p:digest(p) for p in sources}, 'Evaluation sources changed'
    write(a.out/'complete.json',dict(status='complete',checkpoints_unchanged=True,common_teacher_exact=True,sources_unchanged=True))


if __name__=='__main__':main()
