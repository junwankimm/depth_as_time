"""Small Slurm-only arithmetic diagnostic; no model precision changes."""
import json
from pathlib import Path
import numpy as np
import torch
from probe_matched_components import center_span_projector
book=json.loads(Path('depth_as_time/results/mechanism_audit/continuation_20261103/toy_matched_ce_seed0/matched_joint_s0.json').read_text())['codebook']
p=center_span_projector(book,16)
g=torch.Generator(device='cuda').manual_seed(100)
x=torch.randn(128,8,16,device='cuda',generator=g)
print('precision',torch.get_float32_matmul_precision(),torch.backends.cuda.matmul.allow_tf32,flush=True)
for dtype in (torch.float32,torch.float64):
 d=x.to(dtype); projector=torch.as_tensor(p,device='cuda',dtype=dtype)
 parallel=torch.einsum('blv,lvw->blw',d,projector)
 total=d.square().sum(-1).mean(-1)
 parts=parallel.square().sum(-1).mean(-1)+(d-parallel).square().sum(-1).mean(-1)
 print(str(dtype),'max_absolute',(parts-total).abs().max().item(),'max_relative',((parts-total).abs()/total).max().item(),'gate',torch.allclose(parts,total,atol=1e-6,rtol=1e-4),flush=True)
 if dtype==torch.float64:assert torch.allclose(parts,total,atol=1e-12,rtol=1e-12)
