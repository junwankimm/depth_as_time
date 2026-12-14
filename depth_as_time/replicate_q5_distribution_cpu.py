"""Single independent n256 replication on seed 60411 for the preselected peak-axis Q5."""
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.nn import functional as F

from depth_as_time.audit_generation_quality import aggregate_ppl,paired_ppl_ratio,valid_targets
from depth_as_time.confirm_q5_distribution_cpu import ARCHIVE,OUT,QUANT,digest,id_hash,read,score_reference


def summarize_text(model,source,tokenizer,ids):
    text=source.batch_decode(ids,skip_special_tokens=True)
    encoded=tokenizer(text,return_tensors="pt",return_token_type_ids=False,padding="max_length",truncation=True,max_length=128)
    tok,att=encoded["input_ids"],encoded["attention_mask"]
    lengths=att.sum(1)
    if not torch.all(lengths>0):
        raise ValueError("A source-clean sequence is empty")
    strict=valid_targets(tok.numpy(),att.numpy(),tokenizer.eos_token_id)
    features,nlls,repeat=[],[],[]
    for start in range(0,len(ids),8):
        t=tok[start:start+8]
        m=att[start:start+8]
        hidden=model.transformer(input_ids=t,attention_mask=m,use_cache=False,return_dict=True).last_hidden_state
        features.append(hidden[torch.arange(len(t)),m.sum(1)-1].float().numpy())
        # GPT2LMHeadModel's fp32 vocabulary projection on the same hidden states.
        logits=model.lm_head(hidden)
        nll=F.cross_entropy(logits[:,:-1].transpose(1,2),t[:,1:],reduction="none").float().numpy()
        nlls.extend((nll*strict[start:start+len(t)]).sum(1).tolist())
        if len(ids)>=64 and (start+len(t))%64==0:
            print("extracted",start+len(t),"/",len(ids),flush=True)
    for tokens,mask in zip(tok.numpy(),att.numpy()):
        seq=tokens[mask.astype(bool)].tolist()
        if tokenizer.eos_token_id in seq:
            seq=seq[:seq.index(tokenizer.eos_token_id)]
        pairs=list(zip(seq[:-1],seq[1:]))
        repeat.append(1-len(set(pairs))/len(pairs) if pairs else 0.)
    return np.concatenate(features),lengths.numpy(),aggregate_ppl(nlls,strict.sum(1)),np.asarray(repeat)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    path=OUT/"seed60411_tokens.npz"
    earlier=read(OUT/"paired_native.json")
    with np.load(path) as f:
        ids={k:f[k] for k in ("original","native_q5_peak_axis")}
    assert all(v.shape==(256,128) for v in ids.values())
    generator_meta=read(path.with_suffix(".json"))
    assert (generator_meta["seed"],generator_meta["n"],generator_meta["length"])==(60411,256,128)
    assert generator_meta["tokens_sha256"]==digest(path)
    assert generator_meta["teacher_sha256"]==read(QUANT/"native_control.json")["teacher_source_sha256"]
    assert generator_meta["candidate_sha256"]==digest(QUANT/"native_q5_peak_axis.safetensors")
    np.testing.assert_array_equal((ids["original"]==ids["native_q5_peak_axis"]).mean(1),generator_meta["per_sequence_agreement"])
    sig=lambda x:{row.tobytes() for row in x.astype(np.int32)}
    prior=np.load(QUANT/"teacher_n128.npy")
    assert not (sig(ids["original"])&sig(prior))
    assert not (sig(ids["native_q5_peak_axis"])&sig(prior))
    sigma=earlier["kernel_sigma2"]
    proto=earlier["feature_protocol"]
    rpath=ARCHIVE/"real_reference_mmd/reference_features.npz"
    bpath=ARCHIVE/"original_independent_features_seed20261223/features.npz"
    assert sigma==558.0770202947108 and digest(rpath)==earlier["sha256"]["real_features"] and digest(bpath)==earlier["sha256"]["original_B_features"]
    with np.load(rpath) as f:real=f["features"]
    with np.load(bpath) as f:original_b=f["features"]
    with np.load(ARCHIVE/"lm1b_real_reference/reference_tokens.npz") as f:real_ids=f["tokens"]
    with np.load(ARCHIVE/"gaussian_input_confirm_seed20261123/original_vocabulary_noise.npz") as f:b_ids=f["tokens"]
    with np.load(QUANT/"native_q5_axis_tokens.npz") as f:prior_q5=f["peak_axis"]
    for k,x in ids.items():
        s=sig(x)
        assert all(not s&sig(t) for t in [real_ids,b_ids,prior_q5,prior])
    source=transformers.AutoTokenizer.from_pretrained("google-bert/bert-base-uncased",local_files_only=True)
    tokenizer=transformers.AutoTokenizer.from_pretrained(proto["model"],revision=proto["model_revision"],local_files_only=True)
    tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side="right"
    model=transformers.AutoModelForCausalLM.from_pretrained(proto["model"],revision=proto["model_revision"],local_files_only=True).float().eval()
    gate_ix=np.linspace(0,127,8,dtype=int)
    gate_x,gate_lens,gate_ppl,gate_rep=summarize_text(model,source,tokenizer,prior_q5[gate_ix])
    with np.load(OUT/"native_q5_peak_axis_features.npz") as f:
        canon=f["features"][gate_ix]
        np.testing.assert_array_equal(gate_lens,f["lengths"][gate_ix])
    relative=np.linalg.norm(gate_x-canon,axis=1)/np.linalg.norm(canon,axis=1)
    assert relative.max()<1e-5
    previous=read(QUANT/"native_q5_axis_quality.json")["models"]["peak_axis"]
    np.testing.assert_array_equal(gate_ppl["per_sequence_count"],np.asarray(previous["strict"]["per_sequence_count"])[gate_ix])
    nll_error=float(np.abs(gate_ppl["per_sequence_nll"]-np.asarray(previous["strict"]["per_sequence_nll"])[gate_ix]).max())
    assert nll_error<.015
    np.testing.assert_array_equal(gate_rep,np.asarray(previous["per_sequence_repeat2"])[gate_ix])
    print("n128 feature, length, repeat and strict NLL control",float(relative.max()),nll_error,flush=True)
    feats={};quality={};regs={}
    for k in ["original","native_q5_peak_axis"]:
        feats[k],length,ppl,rep=summarize_text(model,source,tokenizer,ids[k])
        np.savez_compressed(OUT/f"seed60411_{k}_features.npz",features=feats[k],lengths=length,token_sha256=np.asarray(id_hash(ids[k])))
        quality[k]={"strict":ppl,"repeat2":float(rep.mean()),"per_sequence_repeat2":rep.tolist()}
        regs[k]=rep
        print("completed",k,"strict PPL",ppl["ppl"],"repeat2",np.mean(rep),flush=True)
    quality["paired_ppl_ratio_q5_over_original"]=paired_ppl_ratio(quality["native_q5_peak_axis"]["strict"],quality["original"]["strict"])
    delta=regs["native_q5_peak_axis"]-regs["original"]
    ix=np.random.default_rng(20261117).integers(0,256,size=(3000,256))
    quality["paired_repeat2_q5_minus_original"]={"mean":float(delta.mean()),"sequence_bootstrap_ci95":np.quantile(delta[ix].mean(1),[.025,.975]).tolist()}
    d={"seed":60411,"n":256,"input_shape":[256,128],"primary":"paired Q5 minus original independent-sample U-MMD squared to held-out real LM1B",
       "secondary":"paired difference to independent original B; source-clean GPT2-large GenPPL and repeated bigrams",
       "selection":"Executed after seeing the fixed n128 result; one separate n256 experiment on seed 60411, frozen variant and bandwidth. No pooling or intermediate metric selection.",
       "protocol":proto,"kernel_sigma2":sigma,"n_real":len(real),"n_independent_original":len(original_b),
       "interval":"Paired delete-one generated sequence jackknife normal 95% interval conditional on reference and fixed bandwidth. Both estimators exclude within-set diagonal and include all cross terms.",
       "n128_scorer_gate":{"indices":gate_ix.tolist(),"lengths_exact":True,"repeat_exact":True,"strict_counts_exact":True,
                            "max_abs_sequence_nll_error":nll_error,"max_feature_relative_l2":float(relative.max())},
       "generated_ids_disjoint_from_both_n128_sets_and_real_and_independent_B":True,
       "mmd_real":score_reference(feats,real,sigma),"mmd_original_B":score_reference(feats,original_b,sigma),"source_clean_quality":quality,
       "sha256":{k:digest(v) for k,v in {"tokens":path,"generation":path.with_suffix(".json"),"weights":QUANT/"native_q5_peak_axis.safetensors",
                   "original_features":OUT/"seed60411_original_features.npz","q5_features":OUT/"seed60411_native_q5_peak_axis_features.npz",
                   "historical_check":OUT/"paired_native.json","reference_real":rpath,"reference_original_B":bpath,"script":Path(__file__)}.items()}}
    (OUT/"replication_60411.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    print("seed60411",d["mmd_real"],d["mmd_original_B"],quality["paired_ppl_ratio_q5_over_original"],flush=True)


if __name__=="__main__":
    main()
