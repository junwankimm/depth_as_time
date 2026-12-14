"""Pair the original-quantized and shared-quantized runs at similar file sizes."""
import json
import numpy as np
from depth_as_time.audit_generation_quality import aggregate_ppl, paired_ppl_ratio
from run import OUT, write


def score_pair(parts,name):
    rows=[json.loads((OUT/p).read_text())["models"][name] for p in parts]
    nll=sum((r["strict"]["per_sequence_nll"] for r in rows),[])
    count=sum((r["strict"]["per_sequence_count"] for r in rows),[])
    return aggregate_ppl(nll,count),np.concatenate([r["per_sequence_repeat2"] for r in rows])


def main():
    result=json.loads((OUT/"native_control.json").read_text())
    shared_parts=("quality_0_64.json","quality_64_128.json")
    native_parts=("native_quality_64.json","native_quality_128.json")
    scores={name:score_pair(native_parts,name) for name in ["teacher","native_q4","native_q5","native_q6"]}
    for b in (6,8,32):
        scores[f"shared_q{b}"]=score_pair(shared_parts,f"b{b}")
    ix=np.random.default_rng(20261117).integers(0,128,(3000,128))
    def interval(v):
        return {"mean":float(v.mean()),"sequence_bootstrap_ci95":np.quantile(v[ix].mean(1),[.025,.975]).tolist()}
    result["original_teacher"]={"gen_ppl":scores["teacher"][0]["ppl"],"repeat2":interval(scores["teacher"][1])}
    for name,v in result["models"].items():
        score,rep=scores[name]
        v.update(gen_ppl=score["ppl"],repeat2=interval(rep),ppl_ratio_vs_original=paired_ppl_ratio(score,scores["teacher"][0]))
    for native,shared in ((4,6),(5,8),(4,8),(6,8)):
        ns,nr=scores[f"native_q{native}"]
        ss,sr=scores[f"shared_q{shared}"]
        result[f"native_q{native}_minus_shared_q{shared}"].update(ppl_ratio=paired_ppl_ratio(ns,ss),repeat2_delta=interval(nr-sr))
    write(OUT/"native_control_quality.json",result)
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
