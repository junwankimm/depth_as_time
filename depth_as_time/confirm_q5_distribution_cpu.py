"""Evaluate paired native-Q5 and original LM1B generations with the frozen real-reference RBF protocol."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers

from depth_as_time.probe_generation_distribution import squared_distances
from depth_as_time.probe_real_reference import conditional_contrast_se,independent_mmd


ROOT=Path(__file__).resolve().parent/"results"
ARCHIVE=ROOT/"continuation_20261103"
QUANT=ROOT/"compression_push/quant"
OUT=QUANT/"distribution_q5"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def id_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def text_features(model,source,tokenizer,ids):
    texts=source.batch_decode(ids,skip_special_tokens=True)
    encoded=tokenizer(texts,return_tensors="pt",return_token_type_ids=False,padding=True,
                      truncation=True,max_length=128)
    lengths=encoded["attention_mask"].sum(1)
    assert torch.all(lengths>0)
    chunks=[]
    for start in range(0,len(ids),8):
        mask=encoded["attention_mask"][start:start+8]
        hidden=model.transformer(input_ids=encoded["input_ids"][start:start+8],
                                 attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
        chunks.append(hidden[torch.arange(len(mask)),mask.sum(1)-1].float().numpy())
    return np.concatenate(chunks),lengths.numpy()


def test_compatibility(fresh,canon,lens,canonical_lengths):
    np.testing.assert_array_equal(lens,canonical_lengths)
    delta=(fresh-canon).astype(np.float64)
    relative=np.linalg.norm(delta,axis=1)/np.linalg.norm(canon.astype(np.float64),axis=1)
    if np.max(relative)>0.001:
        raise ValueError(f"Compatibility gate failed: relative feature vector error {relative.max()}")
    return {"n":len(fresh),"lengths_exact":True,"features_bitwise_equal":np.array_equal(fresh,canon),
            "relative_l2_gate":.001,"max_relative_l2":float(relative.max()),
            "mean_relative_l2":float(relative.mean()),"max_abs_coordinate":float(np.abs(delta).max())}


def score_reference(x,ref,sigma):
    kernel=lambda a,b:np.exp(-squared_distances(a,b)/(2*sigma))
    rr=kernel(ref,ref)
    grams={};means={};points={}
    for k,features in x.items():
        grams[k]=kernel(features,features)
        cross=kernel(features,ref)
        means[k]=cross.mean(1)
        points[k]=independent_mmd(grams[k],rr,cross)
    deltas={}
    for a,b in (("native_q5_peak_axis","original"),("shared_q8","original"),("native_q5_peak_axis","shared_q8")):
        if a not in x or b not in x:
            continue
        d=points[a]-points[b]
        se=conditional_contrast_se(grams[a],grams[b],means[a],means[b])
        # Independent implementation check: delete each generated pair and recompute the statistic.
        loo=[]
        n=len(x[a])
        for i in range(n):
            keep=np.arange(n)!=i
            w=np.ix_(keep,keep)
            g=(grams[a]-grams[b])[w]
            loo.append((g.sum()-np.trace(g))/((n-1)*(n-2))-2*(means[a][keep]-means[b][keep]).mean())
        np.testing.assert_allclose(se,np.std(loo,ddof=0)*np.sqrt(n-1),rtol=1e-9,atol=1e-13)
        deltas[f"{a}_minus_{b}"]={"difference":d,"paired_noise_jackknife_se":se,
                                  "reference_conditional_normal_95ci":[d-1.96*se,d+1.96*se]}
    return {"points":points,"paired_contrasts":deltas}


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    real_meta=read(ARCHIVE/"real_reference_mmd/summary.json")
    proto=real_meta["feature_protocol"]
    bmeta=read(ARCHIVE/"original_independent_features_seed20261223/summary.json")
    assert bmeta["feature_protocol"]==proto and bmeta["provenance"]["generation_seed"]==20261223
    assert bmeta["status"]=="complete" and bmeta["reproduction_gate"]["bitwise_equal"]
    bpath=Path(bmeta["feature_cache"]["path"])
    assert digest(bpath)==bmeta["feature_cache"]["file_sha256"]
    sigma=real_meta["sigma2"]
    assert sigma==558.0770202947108 and proto["model_revision"]=="32b71b12589c2f8d625668d2335a01cac3249519"
    real_path=ARCHIVE/"real_reference_mmd/reference_features.npz"
    ids_path=ARCHIVE/"lm1b_real_reference/reference_tokens.npz"
    b_ids_path=ARCHIVE/"gaussian_input_confirm_seed20261123/original_vocabulary_noise.npz"
    with np.load(real_path) as f:
        real,rlens,rm=f["features"],f["lengths"],json.loads(str(f["metadata"]))
    with np.load(ids_path) as f:
        real_ids=f["tokens"]
    with np.load(bpath) as f:
        orig_b,blens,bm=f["features"],f["lengths"],json.loads(str(f["metadata"]))
    with np.load(b_ids_path) as f:
        b_ids=f["tokens"]
    assert rm["feature_protocol"]==proto and id_hash(real_ids)==rm["tokens_sha256"]
    assert digest(ARCHIVE/"lm1b_real_reference/preprocessing_manifest.json")==rm["preprocessing_manifest_sha256"]
    assert bm==bmeta["feature_cache"]["metadata"] and id_hash(b_ids)==bm["tokens_sha256"]
    assert real.shape==(2048,1280) and orig_b.shape==(1024,1280)
    token_files={"original":QUANT/"teacher_n128.npy","native_q5_peak_axis":QUANT/"native_q5_axis_tokens.npz",
                 "shared_q8":QUANT/"tokens_n128.npz"}
    tokens={"original":np.load(token_files["original"])}
    for k,field in (("native_q5_peak_axis","peak_axis"),("shared_q8","b8")):
        with np.load(token_files[k]) as f:tokens[k]=f[field]
    qm=read(QUANT/"native_q5_axis.json")
    assert qm["n"]==128 and qm["seed"]==read(QUANT/"metrics_n128.json")["seed"]==2026112001
    assert all(v.shape==(128,128) for v in tokens.values())
    np.testing.assert_array_equal((tokens["original"]==tokens["native_q5_peak_axis"]).mean(1),qm["per_sequence_agreement"])
    signatures=lambda a:{row.tobytes() for row in a.astype(np.int32)}
    real_rows,b_rows=signatures(real_ids),signatures(b_ids)
    overlaps={name:{"real":len(signatures(ids)&real_rows),"independent_original":len(signatures(ids)&b_rows)}
              for name,ids in tokens.items()}
    assert all(v==0 for counts in overlaps.values() for v in counts.values())
    source=transformers.AutoTokenizer.from_pretrained("google-bert/bert-base-uncased",local_files_only=True)
    tokenizer=transformers.AutoTokenizer.from_pretrained(proto["model"],revision=proto["model_revision"],local_files_only=True)
    tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side="right"
    model=transformers.AutoModelForCausalLM.from_pretrained(proto["model"],revision=proto["model_revision"],local_files_only=True).float().eval()
    ix=np.linspace(0,len(real)-1,8,dtype=int)
    bix=np.linspace(0,len(orig_b)-1,8,dtype=int)
    xx,ll=text_features(model,source,tokenizer,real_ids[ix])
    bxx,bll=text_features(model,source,tokenizer,b_ids[bix])
    gates={"real":test_compatibility(xx,real[ix],ll,rlens[ix]),"original_B":test_compatibility(bxx,orig_b[bix],bll,blens[bix])}
    print("feature re-extraction checks",gates,flush=True)
    feats={}
    result={"generation_seed":qm["seed"],"n_generated":len(tokens["original"]),"n_real":len(real),"n_independent_original":len(orig_b),
            "feature_protocol":proto,"real_split":"LM1B held-out test chunks, fixed 2,048; native 128",
            "kernel_sigma2":sigma,"bandwidth_source":"historical independent 256-original calibration seed 20261111",
            "independent_original_seed":20261223,"feature_checks":gates,"gate_rows_real":ix.tolist(),"gate_rows_original_B":bix.tolist(),
            "reference_whole_sequence_overlap":overlaps,"torch":str(torch.__version__),"transformers":transformers.__version__,
            "runtime":"CPU FP32 GPT2-large, 3 threads, batch 8. Reference caches extracted historically on GPU.",
            "metric":"Unbiased independent-sample RBF MMD squared. Exclude within-set diagonals; include every cross pair. "
                     "Paired delete-one-sequence contrasts with fixed reference and bandwidth. 95% intervals use jackknife SE "
                     "times 1.96; no equality or comprehensive distributional equivalence test.",
            "sha256":{k:digest(v) for k,v in {**token_files,"script":Path(__file__),"real_features":real_path,
                                               "real_ids":ids_path,"original_B_features":bpath,"original_B_ids":b_ids_path}.items()}}
    for k,ids in tokens.items():
        cache=OUT/(k+"_features.npz")
        features,lengths=text_features(model,source,tokenizer,ids)
        feats[k]=features
        np.savez_compressed(cache,features=features,lengths=lengths,token_sha256=np.asarray(id_hash(ids)))
        print(k,"encoded",features.shape,flush=True)
        if k!="original":
            result["feature_sha256"]={name:digest(OUT/(name+"_features.npz")) for name in feats}
            result["real_reference"]=score_reference(feats,real,sigma)
            result["independent_original_reference"]=score_reference(feats,orig_b,sigma)
            target=OUT/("summary.json" if k=="shared_q8" else "paired_native.json")
            target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
            print(k,result["real_reference"],flush=True)


if __name__=="__main__":
    main()
