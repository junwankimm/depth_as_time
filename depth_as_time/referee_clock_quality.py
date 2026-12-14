"""Strict GenPPL and held-out-real MMD for the fixed compute-budget comparisons."""
import json
import numpy as np
import torch
import transformers
from depth_as_time.referee_paths import OUT,interval
from depth_as_time.audit_generation_quality import paired_ppl_ratio
from depth_as_time.confirm_q5_distribution_cpu import ARCHIVE,id_hash,digest,read
from depth_as_time.replicate_q5_distribution_cpu import summarize_text
from depth_as_time.probe_generation_distribution import squared_distances
from depth_as_time.probe_real_reference import conditional_contrast_se,independent_mmd


@torch.inference_mode()
def main():
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    keys=['reference_two','native_one','fin12_own_short','ctrl12_own_short','native_half','fin12','ctrl12','fin12_own_full','ctrl12_own_full']
    ids={k:[] for k in keys}
    extras={k:[] for k in ('native_9_9','native_12_6')}
    for seed in (61417,61418):
        with np.load(OUT/f'clock_{seed}_tokens.npz') as f,np.load(OUT/f'budget_{seed}.npz') as b:
            np.testing.assert_array_equal(f['reference_two'],b['reference_two'])
            for k in keys:ids[k].append(f[k])
            for k in extras:extras[k].append(b[k])
    ids.update(extras)
    proto=read(ARCHIVE/'real_reference_mmd/summary.json')['feature_protocol']
    src=transformers.AutoTokenizer.from_pretrained('google-bert/bert-base-uncased',local_files_only=True)
    tok=transformers.AutoTokenizer.from_pretrained(proto['model'],revision=proto['model_revision'],local_files_only=True)
    tok.pad_token=tok.eos_token
    model=transformers.AutoModelForCausalLM.from_pretrained(proto['model'],revision=proto['model_revision'],local_files_only=True).float().eval()
    with np.load(ARCHIVE/'real_reference_mmd/reference_features.npz') as f:real=f['features']
    def kernel(a,b):return np.exp(-squared_distances(a,b)/(2*558.0770202947108))
    rr=kernel(real,real);scores={};gram={};means={}
    for k,parts in ids.items():
        arr=np.concatenate(parts);key=id_hash(arr);path=OUT/f'quality_{k}.npz'
        if path.exists():
            with np.load(path) as f:
                assert str(f['token_hash'])==key
                feature=f['features'];ppl=json.loads(str(f['ppl']));rep=f['repeats']
        else:
            feature,_,ppl,rep=summarize_text(model,src,tok,arr)
            np.savez_compressed(path,features=feature,ppl=np.asarray(json.dumps(ppl)),repeats=rep,token_hash=key)
        gram[k]=kernel(feature,feature);cross=kernel(feature,real);means[k]=cross.mean(1)
        scores[k]={'strict':ppl,'repeat2':float(rep.mean()),'real_mmd2':independent_mmd(gram[k],rr,cross)}
        print(k,ppl['ppl'],rep.mean(),scores[k]['real_mmd2'],flush=True)
    pairs={}
    a='fin12_own_short'
    for b in ids:
        se=conditional_contrast_se(gram[a],gram[b],means[a],means[b])
        diff=scores[a]['real_mmd2']-scores[b]['real_mmd2']
        pairs[b]={'ppl_ratio':paired_ppl_ratio(scores[a]['strict'],scores[b]['strict']),
                  'mmd_difference':diff,'fixed_reference_ci':[diff-1.96*se,diff+1.96*se]}
    (OUT/'clock_quality.json').write_text(json.dumps({'models':scores,'fin12_own_short_vs':pairs,'real_n':len(real)},indent=2)+'\n')
if __name__=='__main__':main()
