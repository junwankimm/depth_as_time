"""Source-clean GPT2-large evaluation on CPU for paired arrays of BERT token IDs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from depth_as_time.audit_generation_quality import aggregate_ppl, paired_ppl_ratio, valid_targets


@torch.inference_mode()
def score_tokens(tokens, reference, threads=3, batch_size=4):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(threads)
    if not tokens or reference not in tokens or len({v.shape for v in tokens.values()}) != 1:
        raise ValueError("Expected equal-sized paired token arrays including the reference")
    bert = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased", local_files_only=True)
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2-large", local_files_only=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2-large", local_files_only=True).float().eval()
    result = {"runtime":"CPU FP32 GPT2-large", "threads":threads, "text_protocol":"source_clean",
              "reference":reference, "models":{}, "paired_ppl_ratio":{}, "paired_repeat2_diff":{}}
    for name, ids in tokens.items():
        texts = bert.batch_decode(ids, skip_special_tokens=True)
        encoded = tok(texts, return_tensors="pt", return_token_type_ids=False,
                      max_length=ids.shape[1], truncation=True, padding=True)
        x_all, attention = encoded["input_ids"], encoded["attention_mask"]
        mask = valid_targets(x_all.numpy(), attention.numpy(), tok.eos_token_id)
        nlls, repeats, allpairs, npairs = [], [], set(), 0
        for start in range(0,len(ids),batch_size):
            x, m = x_all[start:start+batch_size], attention[start:start+batch_size]
            logits = model(x, attention_mask=m, use_cache=False).logits
            nll = F.cross_entropy(logits[:, :-1].transpose(1,2), x[:,1:], reduction="none")
            nlls.extend((nll.numpy() * mask[start:start+len(x)]).sum(1).tolist())
        for row, m in zip(x_all.numpy(), attention.numpy()):
            seq = row[m.astype(bool)].tolist()
            if tok.eos_token_id in seq:
                seq = seq[:seq.index(tok.eos_token_id)]
            pairs = list(zip(seq[:-1], seq[1:]))
            repeats.append(1 - len(set(pairs))/len(pairs) if pairs else 0.)
            allpairs.update(pairs)
            npairs += len(pairs)
        strict = aggregate_ppl(nlls, mask.sum(1))
        result["models"][name] = {"strict":strict, "repeat2":float(np.mean(repeats)),
                                  "per_sequence_repeat2":repeats, "corpus_distinct2":len(allpairs)/max(1,npairs)}
        print(name, "n",len(ids),"strict PPL",strict["ppl"],"repeat2",np.mean(repeats),flush=True)
    ref = result["models"][reference]
    for name, row in result["models"].items():
        result["paired_ppl_ratio"][name] = paired_ppl_ratio(row["strict"],ref["strict"])
        delta = np.subtract(row["per_sequence_repeat2"], ref["per_sequence_repeat2"])
        ix = np.random.default_rng(20261117).integers(0,len(delta),(3000,len(delta)))
        result["paired_repeat2_diff"][name] = {"mean":float(delta.mean()),
            "sequence_bootstrap_ci95":np.quantile(delta[ix].mean(1), [.025,.975]).tolist()}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference",required=True)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--names",nargs="+")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with np.load(args.tokens) as data:
        ids = {name:data[name][args.start:args.stop] for name in (args.names or data.files)}
    out = score_tokens(ids,args.reference,args.threads,args.batch_size)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
