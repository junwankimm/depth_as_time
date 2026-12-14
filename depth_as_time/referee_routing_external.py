"""Evaluate external text quality of equal-work routing with the same GPT-2-large scorer."""
import json
import numpy as np
import torch
import transformers
from torch.nn import functional as F

from depth_as_time.audit_generation_quality import aggregate_ppl, paired_ppl_ratio, valid_targets
from depth_as_time.referee_paths import OUT,ROOT,interval


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    meta=json.loads((ROOT/'results/continuation_20261103/real_reference_mmd/summary.json').read_text())['feature_protocol']
    tok=transformers.AutoTokenizer.from_pretrained(meta['model'],revision=meta['model_revision'],local_files_only=True)
    tok.pad_token=tok.eos_token
    model=transformers.AutoModelForCausalLM.from_pretrained(meta['model'],revision=meta['model_revision'],local_files_only=True).float().eval()
    for ds,source,limit,batch in [('LM1B','google-bert/bert-base-uncased',128,4),('OWT','openai-community/gpt2',1024,1)]:
        decoder=transformers.AutoTokenizer.from_pretrained(source,local_files_only=True)
        with np.load(OUT/f'{ds}_routing_rows.npz') as f:
            ids={k:f['ids_'+k] for k in ['dense','fixed_blocks','commitment_fit','damage_fit','position_fit']}
        scores={}
        for name,arr in ids.items():
            texts=decoder.batch_decode(arr,skip_special_tokens=True)
            enc=tok(texts,return_tensors='pt',return_token_type_ids=False,padding=True,truncation=True,max_length=limit)
            t,att=enc.input_ids,enc.attention_mask
            mask=valid_targets(t.numpy(),att.numpy(),tok.eos_token_id)
            nll=[];repeat=[]
            for j in range(0,len(t),batch):
                token=t[j:j+batch]
                logit=model(input_ids=token,attention_mask=att[j:j+batch],use_cache=False).logits
                loss=F.cross_entropy(logit[:,:-1].transpose(1,2),token[:,1:],reduction='none').numpy()
                nll.extend((loss*mask[j:j+batch]).sum(1))
                for row,valid in zip(token.numpy(),att[j:j+batch].numpy()):
                    words=row[valid.astype(bool)].tolist()
                    if tok.eos_token_id in words:words=words[:words.index(tok.eos_token_id)]
                    pairs=list(zip(words,words[1:]))
                    repeat.append(1.-len(set(pairs))/len(pairs) if pairs else 0.)
            scores[name]={'strict':aggregate_ppl(nll,mask.sum(1)),'repeat2':interval(repeat),
                          'empty_sequences':sum(not text.strip() for text in texts)}
            print(ds,name,scores[name]['strict']['ppl'],flush=True)
        reference=scores['commitment_fit']['strict']
        (OUT/f'{ds}_routing_external.json').write_text(json.dumps({'n':len(t),'external_context':limit,'models':scores,
            'commitment_vs':{k:paired_ppl_ratio(reference,v['strict']) for k,v in scores.items()}},indent=2)+'\n')


if __name__=='__main__':main()
