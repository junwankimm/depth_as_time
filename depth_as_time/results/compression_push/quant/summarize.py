"""Join the two paired evaluation halves and their external GPT2-large scores."""
import json
from pathlib import Path
import numpy as np
from depth_as_time.audit_generation_quality import aggregate_ppl, paired_ppl_ratio
from run import OUT, write


def summary():
    q = json.loads((OUT/"metrics_n128.json").read_text())
    teacher = np.load(OUT/"teacher_n128.npy")
    quality = [json.loads((OUT/path).read_text()) for path in
               ("quality_0_64.json","quality_64_128.json")]
    n = q["n"]
    rng = np.random.default_rng(20261117)
    ix = rng.integers(0,n,(3000,n))
    def describe(values):
        return {"mean":float(values.mean()),"sequence_bootstrap_ci95":
                np.quantile(values[ix].mean(1),[.025,.975]).tolist()}
    scores = {}
    with np.load(OUT/"tokens_n128.npz") as tokens:
        if teacher.shape != (128,128) or set(tokens.files) != set(quality[0]["models"]):
            raise ValueError("Unexpected evaluation arrays")
        for name in tokens.files:
            d = [part["models"][name] for part in quality]
            nll = np.concatenate([a["strict"]["per_sequence_nll"] for a in d])
            count = np.concatenate([a["strict"]["per_sequence_count"] for a in d])
            rep = np.concatenate([a["per_sequence_repeat2"] for a in d])
            if nll.shape != (n,) or count.shape != (n,) or rep.shape != (n,):
                raise ValueError("Unexpected score arrays")
            scores[name] = {"ppl":aggregate_ppl(nll,count), "repeat":rep,
                            "teacher_agreement":(tokens[name] == teacher).mean(1)}
    ref = scores["b32"]
    for name,row in scores.items():
        bits=name[1:]
        dest=q["models"][bits]
        dest["strict_gen_ppl"]=row["ppl"]["ppl"]
        dest["paired_strict_gen_ppl_ratio_to_fp32"]=paired_ppl_ratio(row["ppl"],ref["ppl"])
        dest["mean_repeated_bigrams"]=float(row["repeat"].mean())
        dest["paired_repeat2_delta_to_fp32"]=describe(row["repeat"]-ref["repeat"])
        dest["agreement_original_1step"]=describe(row["teacher_agreement"])
        dest["agreement_original_1step_delta_to_fp32"]=describe(row["teacher_agreement"]-ref["teacher_agreement"])
        dest["size_ratio_vs_parent_fp32"]=q["models"]["32"]["artifact_bytes"]/dest["artifact_bytes"]
        dest["size_ratio_vs_parent_fp16"]=q["models"]["16"]["artifact_bytes"]/dest["artifact_bytes"]
        dest["size_ratio_vs_original_distributed_fp32"]=q["teacher_safetensors_bytes"]/dest["artifact_bytes"]
    q["text_scoring"]="Source-clean BERT decoding; strict GPT2-large token-masked perplexity on CPU in FP32; max 128 GPT2 tokens. CIs resample 128 whole, paired sequences conditional on the checkpoints."
    q["caveat"]="CPU explicit attention, fresh CPU Gaussian seed, length 128. Parent forward log probabilities matched repo CPU custom_sdpa branch exactly on one full sequence. No GPU latency or resident-memory claim. Packed weights expand once to FP32. Q4/q6/q8 group scales in FP16; vectors in FP32."
    write(OUT/"summary.json",q)
    for b in ("32","16","8","6","4"):
        v=q["models"][b]
        print(b,v["artifact_bytes"],v["agreement_original_1step"]["mean"],v["strict_gen_ppl"],v["paired_strict_gen_ppl_ratio_to_fp32"],v["mean_repeated_bigrams"])

if __name__=="__main__":
    summary()
