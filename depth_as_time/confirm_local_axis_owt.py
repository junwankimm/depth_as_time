"""Fresh confirmation and strict generation scoring of the locked OWT local-axis Q4 model."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from depth_as_time import packed_fmlm as engine
from depth_as_time.confirm_transposed_q4 import ROOT, digest, paired_summary
from depth_as_time.loop_quality import write
from depth_as_time.results.compression_push.width_cpu.score_owt import score_tokens

directory=ROOT/"OWT"


def bootstrap():
    rng=np.random.default_rng(60410)
    return np.concatenate([start+rng.integers(0,12,(10000,12)) for start in (0,12)],axis=1)


@torch.inference_mode()
def confirm():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    locked=json.loads((directory/"axis_local.json").read_text())
    base=json.loads((directory/"results.json").read_text())
    artifact=directory/"local_axis.safetensors"
    assert locked["calibration_seed"]==60409 and locked["holdout_seed"]==60408
    assert locked["selected_column_slots"]==[0,1,2,3,5] and digest(artifact)==locked["artifact_sha256"]
    assert base["seeds"]==[60401,60402] and base["n_per_seed"]==12
    with np.load(directory/"tokens.npz") as archive:
        teacher=archive["teacher"]
        default=archive["uniform"]
    assert teacher.shape==default.shape==(24,1024)
    baseline=(teacher==default).mean(1)
    np.testing.assert_array_equal(baseline,np.asarray(base["per_sequence"]["uniform"])[:,0])
    model=engine.load_weights(artifact)
    vocab=model["vocab_embed.embedding"].shape[0]
    assert vocab==50258
    ids=[]
    for seed in base["seeds"]:
        rng=torch.Generator().manual_seed(seed)
        for _ in range(12):
            z=torch.randn(1,1024,vocab,generator=rng)
            ids.append(engine.forward(model,z).argmax(-1).numpy()[0].astype(np.int32))
        print("generation done",seed,flush=True)
    ys=np.stack(ids)
    agree=(teacher==ys).mean(1)
    file=directory/"local_axis_confirm_tokens.npz"
    np.savez_compressed(file,local_axis=ys)
    ix=bootstrap()
    record={"dataset":"OWT","seeds":base["seeds"],"n_per_seed":12,"length":1024,
            "selected_column_slots":locked["selected_column_slots"],"calibration_seed":60409,
            "artifact_bytes":artifact.stat().st_size,"artifact_sha256":digest(artifact),
            "baseline_teacher_ids_sha256":digest(directory/"tokens.npz"),"candidate_ids_sha256":digest(file),
            "per_sequence_agreement":agree.tolist(),"agreement":paired_summary(agree,12,ix),
            "uniform_agreement":paired_summary(baseline,12,ix),"local_minus_uniform":paired_summary(agree-baseline,12,ix)}
    write(directory/"local_axis_confirmation.json",record)
    print(record["agreement"],record["local_minus_uniform"],flush=True)
    del model
    scored=score_tokens({"local_axis":ys},"local_axis",threads=3,batch_size=1,source_tokenizer="openai-community/gpt2",max_length=1024)
    scored["source_tokenizer"]="openai-community/gpt2"
    scored["max_length"]=1024
    scored["input_sha256"]=digest(file)
    write(directory/"local_axis_quality.json",scored)


def contrast():
    reference=json.loads((directory/"quality.json").read_text())
    scored=json.loads((directory/"local_axis_quality.json").read_text())
    local=scored["models"]["local_axis"]
    metadata=json.loads((directory/"local_axis_confirmation.json").read_text())
    assert scored["input_sha256"]==metadata["candidate_ids_sha256"]==digest(directory/"local_axis_confirm_tokens.npz")
    assert reference["runtime"]==scored["runtime"] and reference["text_protocol"]==scored["text_protocol"]
    assert len(local["per_sequence_repeat2"])==24 and scored["source_tokenizer"]=="openai-community/gpt2"
    ix=bootstrap()
    def logmean(v,sample):
        ll=np.asarray(v["strict"]["per_sequence_nll"],dtype=float)
        count=np.asarray(v["strict"]["per_sequence_count"])
        assert ll.shape==count.shape==(24,)
        return ll[sample].sum(-1)/count[sample].sum(-1)
    results={}
    for name,ref in reference["models"].items():
        ratio=np.exp(logmean(local,ix)-logmean(ref,ix))
        delta=np.subtract(local["per_sequence_repeat2"],ref["per_sequence_repeat2"])
        strata=np.arange(24).reshape(2,12)
        per_seed=np.exp(logmean(local,strata)-logmean(ref,strata)).tolist()
        results[name]={"ratio_by_seed_60401_60402":per_seed,"reference_ppl":ref["strict"]["ppl"],"reference_repeat2":ref["repeat2"],
                       "ppl_ratio":local["strict"]["ppl"]/ref["strict"]["ppl"],
                       "ratio_stratified_bootstrap_ci95":np.quantile(ratio,[.025,.975]).tolist(),
                       "repeat2_delta":paired_summary(delta,12,ix)}
    result={"n":24,"length":1024,"seeds":[60401,60402],"strict_gen_ppl":local["strict"]["ppl"],"repeat2":local["repeat2"],
            "against":results,"source_tokenizer":scored["source_tokenizer"],"max_length":1024,"batch_size":1,
            "reference_json_sha256":digest(directory/"quality.json"),"local_quality_sha256":digest(directory/"local_axis_quality.json"),
            "protocol":"Candidate/reference PPL ratios resample matched sequences within both seed strata. Repeated bigrams use source-clean GPT2-token text."}
    write(directory/"local_axis_quality_comparisons.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("confirm","contrast"))
    args=p.parse_args()
    (confirm if args.mode=="confirm" else contrast)()
