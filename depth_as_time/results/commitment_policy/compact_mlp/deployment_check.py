"""Load only each elected safetensors file and reproduce its archived first generated chunk."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from depth_as_time import compact_commitment_mlp as engine


@torch.inference_mode()
def main(ds):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    directory=engine.OUT/ds
    peak=6 if ds=='LM1B' else 4
    import json
    winner=json.loads((directory/'fit.json').read_text())['chosen_before_endpoint']
    rows={}
    for width,seed,stream in [(64,61453,'tokens.npz'),(256,61885,'width_fresh_tokens.npz')]:
        with np.load(directory/stream) as saved:
            reference={s:saved[f'{s}_{winner}' if width==64 else f'{s}_256'][0] for s in [peak,peak+1]}
        for slot in [peak,peak+1]:
            stem='compact64' if width==64 else 'compact256_pruned_gelu'
            dest=directory/(stem+('' if slot==peak else '_successor')+'.safetensors')
            real_open=engine.safe_open
            def only_artifact(path,*args,**kwargs):
                assert Path(path).resolve()==dest.resolve(),path
                return real_open(path,*args,**kwargs)
            with patch.object(engine,'safe_open',only_artifact),patch('torch.load',side_effect=AssertionError('Historical checkpoint load')),\
                 patch.object(engine,'load_native',side_effect=AssertionError('Released model load')),\
                 patch.object(engine,'load_candidates',side_effect=AssertionError('Training checkpoint load')):
                model,desc=engine.load_export(dest)
                gen=torch.Generator().manual_seed(seed)
                z=torch.randn(1,model.config.model.length,model.vocab_size,generator=gen)
                h=model.vocab_embed(z);rot=model.rotary_emb(h);c=engine.task_condition(model)
                with torch.autocast('cpu',dtype=torch.bfloat16):
                    ids=engine.endpoint(model,h,rot,c)
            np.testing.assert_array_equal(ids,reference[slot])
            rows[dest.name]={'seed':seed,'tokens_exact':ids.size,'learned_parameters':desc['parameters'],
                             'sha256':engine.digest(dest),'weight_sources_opened':[dest.name]}
    engine.write(directory/'deployment_check.json',rows)
    print(ds, 'all four portable exports reproduced their first chunk',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['LM1B','OWT'])
    main(p.parse_args().dataset)
