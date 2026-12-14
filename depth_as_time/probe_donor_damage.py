"""Predeclared donor-specific frozen MLP-projection damage ranking.

Only block.mlp is substituted. Recipient norm2, attention, and AdaLN remain
native. Primary rank is mean KL(original || candidate), excluding donor/self.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

SPECS=[{'teacher':'FMLM-B-LM1B','donor':5,'transition':6,'n_samples':64},
       {'teacher':'FMLM-B-OWT','donor':3,'transition':4,'n_samples':32}]
SEED=20261217
BATCH_SIZE=2


@contextmanager
def substitute_mlp_projection(model,recipient,donor):
    block=model.blocks[recipient];original=block.mlp
    norm,modulation=block.norm2,block.adaLN_modulation
    try:
        block.mlp=model.blocks[donor].mlp
        if block.norm2 is not norm or block.adaLN_modulation is not modulation:raise RuntimeError('Recipient conditioning changed')
        yield
    finally:
        block.mlp=original
        if block.norm2 is not norm or block.adaLN_modulation is not modulation:raise RuntimeError('Recipient conditioning changed')


def summarize_ranking(kl,damage,jump,donor,transition):
    kl=np.asarray(kl,float);damage=np.asarray(damage,float);jump=np.asarray(jump,float)
    if kl.ndim!=2 or damage.shape!=kl.shape or jump.shape!=kl.shape or not np.isfinite(kl).all():raise ValueError('Invalid sequence arrays')
    if not np.array_equal(kl[:,donor],np.zeros(len(kl))) or not np.array_equal(damage[:,donor],np.zeros(len(kl))):raise ValueError('Self donor must be exact zero')
    eligible=[r for r in range(kl.shape[1]) if r!=donor]
    means=kl.mean(0);order=sorted(eligible,key=lambda r:(-means[r],r));top=order[0]
    resamples=np.random.default_rng(917).integers(0,len(kl),(2000,len(kl)))
    boot=kl[resamples].mean(1)
    winners=np.asarray(eligible)[np.argmax(boot[:,eligible],axis=1)]
    def margin(other):
        delta=kl[:,top]-kl[:,other];values=delta[resamples].mean(1)
        return {'recipient':other,'mean':float(delta.mean()),'paired_sequence_bootstrap_95ci':np.quantile(values,[.025,.975]).tolist()}
    return {'primary':'mean endpoint KL(original || candidate); largest damage, exact ties lowest index',
            'donor_excluded_from_rank':donor,'ranking':order,'top_recipient':top,'preidentified_transition':transition,
            'top_differs_from_transition':top!=transition,'top_vs_transition':margin(transition),
            'top_vs_second':margin(order[1]),
            'rows':[{'recipient':r,'mean_kl':float(means[r]),'mean_argmax_damage':float(damage[:,r].mean()),
                     'mean_native_commit_jump':float(jump[:,r].mean()),'bootstrap_top_frequency':float(np.mean(winners==r)),
                     'self_identity':r==donor} for r in range(kl.shape[1])],
            'uncertainty':'Conditional on checkpoint and sampled noise; paired intervals hold the empirically selected winner fixed and do not correct winner-selection bias. Rank frequencies show resampling stability, not training-seed uncertainty.'}


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Requires a Slurm GPU allocation')
    if args.out.exists():raise FileExistsError(args.out)
    here=Path(__file__).resolve().parent;sys.path.insert(0,str(here))
    import torch
    import lens
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    args.out.mkdir(parents=True);archive=args.out/'sources';archive.mkdir()
    sources=[Path(__file__),here/'lens.py',here.parent/'models/dit.py',here.parent/'utils.py']
    hashes={}
    for source in sources:
        contents=source.read_bytes();(archive/source.name).write_bytes(contents);hashes[str(source)]=hashlib.sha256(contents).hexdigest()
    manifest={'specs':SPECS,'seed':SEED,'batch_size':BATCH_SIZE,'source_sha256':hashes,
              'selection':'Highest mean KL among all nonself recipients; exact ties lowest recipient index. No training authorized by this ranking.',
              'intervention':'Only donor .mlp; recipient norm2/AdaLN/attention unchanged; no norm matching',
              'torch_version':str(torch.__version__),'device':torch.cuda.get_device_name(),'job_id':os.environ['SLURM_JOB_ID']}
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    summary={'manifest':manifest,'models':[]};started=time.monotonic()
    with torch.no_grad():
        for spec in SPECS:
            path=Path(lens.CKPT_DIR)/spec['teacher']
            checkpoint_hashes={f.name:file_hash(f) for f in [path/'config.json',path/'model.safetensors']}
            model=lens.load_backbone(str(path),'cuda').eval().requires_grad_(False)
            depth=len(model.blocks)
            if depth!=12:raise ValueError('Expected the predeclared twelve-block models')
            length,vocab=int(model.config.model.length),int(model.vocab_size)
            generator=torch.Generator(device='cuda').manual_seed(SEED)
            kl=np.zeros((spec['n_samples'],depth));damage=np.zeros_like(kl);jumps=np.zeros_like(kl)
            originals=[block.mlp for block in model.blocks]
            for start in range(0,spec['n_samples'],BATCH_SIZE):
                stop=min(start+BATCH_SIZE,spec['n_samples'])
                z=torch.randn(stop-start,length,vocab,device='cuda',generator=generator)
                reference=lens.model_logprobs(model,z,0.,1.);probability=reference.exp();tokens=reference.argmax(-1)
                hidden,condition=lens.hidden_states(model,z,0.,1.)
                agreements=[]
                for index,h in enumerate(hidden):
                    view=lens.readout(model,h,condition)
                    if index==depth and not torch.equal(view,reference):raise RuntimeError('Native final head mismatch')
                    agreements.append((view.argmax(-1)==tokens).float().mean(-1).cpu().numpy())
                jumps[start:stop]=np.diff(np.stack(agreements,axis=1),axis=1)
                del hidden,condition,view
                for recipient in range(depth):
                    if any(block.mlp is not original for block,original in zip(model.blocks,originals)):raise RuntimeError('Projection object not restored')
                    with substitute_mlp_projection(model,recipient,spec['donor']):
                        candidate=lens.model_logprobs(model,z,0.,1.)
                    if recipient==spec['donor'] and not torch.equal(candidate,reference):raise RuntimeError('Self substitution not exact')
                    kl[start:stop,recipient]=(probability*(reference-candidate)).sum(-1).mean(-1).cpu().numpy()
                    damage[start:stop,recipient]=(candidate.argmax(-1)!=tokens).float().mean(-1).cpu().numpy()
                    del candidate
                    restored=lens.model_logprobs(model,z,0.,1.)
                    if not torch.equal(restored,reference):raise RuntimeError('Restoration not exact')
                    del restored
                print(spec['teacher'],f'sequences {stop}/{spec["n_samples"]}',flush=True)
                del z,reference,probability,tokens
            ranking=summarize_ranking(kl,damage,jumps,spec['donor'],spec['transition'])
            result={**spec,'seed':SEED,'batch_size':BATCH_SIZE,'sequence_length':length,'vocab':vocab,
                    'checkpoint_sha256':checkpoint_hashes,'ranking':ranking,
                    'per_sequence_kl':kl.tolist(),'per_sequence_argmax_damage':damage.tolist(),'per_sequence_native_commit_jump':jumps.tolist(),
                    'native_self_restoration_gates_exact':True,'native_commit_peak_fresh_noise':int(jumps.mean(0).argmax())}
            (args.out/(spec['teacher']+'.json')).write_text(json.dumps(result,indent=2))
            summary['models'].append({k:v for k,v in result.items() if not k.startswith('per_sequence')})
            del model;torch.cuda.empty_cache()
    summary['seconds']=time.monotonic()-started
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    (args.out/'SUCCESS').write_text('All native, self, and every-intervention restoration checks exact.\n')


if __name__=='__main__':main()
