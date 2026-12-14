"""Load the released FLM/FMLM DiTs on CPU and run them block by block.

The CUDA model file imports flash-attn at module level; `load_model` parses
models/dit.py, drops that import and builds the same DIT class, so every block
can run on CPU with the model's explicit soft-capped attention
(`use_jvp_attn=True`). Weights are read from FLM_CKPT_DIR/<name>/model.safetensors.
"""
import ast
import importlib.util
import json
import sys
import types
from types import ModuleType
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from depth_as_time.lib.paths import CKPT_DIR, REPO_ROOT

MODELS = CKPT_DIR


def load_model(name):
    """CPU DIT with released weights, e.g. load_model('FMLM-B-LM1B')."""
    src = REPO_ROOT / 'models/dit.py'
    tree = ast.parse(src.read_text())
    tree.body = [node for node in tree.body if not (isinstance(node, ast.Import) and
                 any(x.name.startswith('flash_attn') for x in node.names))]
    mod = types.ModuleType('cpu_dit')
    exec(compile(tree, str(src), 'exec'), mod.__dict__)
    directory = MODELS / name
    m = mod.DIT(**json.loads((directory/'config.json').read_text())).eval()
    m.load_state_dict(load_file(str(directory/'model.safetensors')), strict=True)
    return m


def evaluate(m, x, tau, end=None, trace=False):
    """Soft-capped log-probabilities at query (tau, end); optionally the argmax after every block."""
    t = torch.full((len(x),), tau)
    c = m.sigma_map(t)
    if end is not None:
        c = c + m.sigma_map_prime(torch.full_like(t,end))
    c = F.silu(c)
    h = m.vocab_embed(x)
    rot = m.rotary_emb(h)
    rows = []
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for block in m.blocks:
            if trace:
                rows.append((30*torch.tanh(m.output_layer(h,c).float()/30)).argmax(-1))
            h = block(h,rot,c=c,use_jvp_attn=True)
        raw = m.output_layer(h,c).float()
    lp = (30*torch.tanh(raw/30)).log_softmax(-1)
    if trace:
        # The monotone cap can create a small number of extra ties under saturation.
        # Use capped FP32 logits for intermediate readouts as for the endpoint.
        rows.append(lp.argmax(-1))
    return lp, torch.stack(rows,1).numpy() if trace else None


def hidden_states(model, c, rng):
    """Residual states h_0..h_L on one Gaussian input drawn from `rng` (BF16 blocks)."""
    z = torch.randn(1, model.config.model.length, model.vocab_size, generator=rng)
    h = model.vocab_embed(z)
    rot = model.rotary_emb(h)
    hs = [h]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for block in model.blocks:
            hs.append(block(hs[-1], rot, c=c, use_jvp_attn=True))
    return hs, rot


def read(model, h, c):
    """Soft-capped logits of the native head applied to state `h`."""
    with torch.autocast("cpu", dtype=torch.bfloat16):
        raw = model.output_layer(h, c).float()
    return 30 * torch.tanh(raw / 30)


def make_native(config):
    """DIT skeleton on the meta device; flash-attn is stubbed when it is not installed."""
    if importlib.util.find_spec("flash_attn") is None:
        # The DIT module imports CUDA FlashAttention unconditionally. The
        # use_jvp_attn path calls only repository-native PyTorch ops. Empty
        # namespace placeholders guarantee any accidental CUDA op is an error.
        names = ["flash_attn","flash_attn.layers","flash_attn.layers.rotary"]
        with patch.dict(sys.modules,{name:ModuleType(name) for name in names}):
            from models.dit import DIT
    else:
        from models.dit import DIT
    with torch.device("meta"):
        model = DIT(**config)
    return model


def load_native(model_dir):
    """Released DIT from `model_dir` (config.json + model.safetensors), assigned onto the meta skeleton."""
    model = make_native(json.loads((model_dir/"config.json").read_text()))
    model.load_state_dict(load_file(str(model_dir/"model.safetensors")),assign=True,strict=True)
    return model.eval().requires_grad_(False)
