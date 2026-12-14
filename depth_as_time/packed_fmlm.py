"""Portable one-step LM1B inference and weight packing for shared and native MLPs.

load_weights(path) reconstructs the complete FP32 inference state from one
safetensors file. forward(state, noise) consumes standard Gaussian [B,L,30522]
noise and returns normalized log probabilities. All weights and native block
calls are retained. Packing reduces serialized storage; compute uses dense
matrix multiplication after a one-time unpack.
"""
import json
import math
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F


def parent_weights(checkpoint, teacher_safetensors):
    checkpoint = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=False)
    metadata = checkpoint["metadata"]
    if (checkpoint["step"], metadata["variant"], metadata["teacher"]) != (
        100000, "mlp_anchor6", "FMLM-B-LM1B"
    ):
        raise ValueError("Expected the 100k LM1B native-attention student")
    weights = {k.removeprefix("backbone."): v for k, v in checkpoint["trainable"].items()}
    with safe_open(teacher_safetensors, framework="pt") as handle:
        for name in handle.keys():
            if not name.startswith("blocks."):
                weights[name] = handle.get_tensor(name)
    if sum(v.numel() for k, v in weights.items() if k != "rotary_emb.inv_freq") != 85040186:
        raise ValueError("Unexpected parameter count")
    return weights


def pack_codes(codes, bits):
    if bits == 8:
        return codes
    if bits == 4:
        return codes[::2] | (codes[1::2] << 4)
    if bits == 5:
        a,b,c,d,e,f,g,h = codes.view(-1, 8).unbind(1)
        return torch.stack((a | (b << 5), (b >> 3) | (c << 2) | (d << 7),
                            (d >> 1) | (e << 4), (e >> 4) | (f << 1) | (g << 6),
                            (g >> 2) | (h << 3)), 1).flatten()
    if bits == 6:
        a, b, c, d = codes.view(-1, 4).unbind(1)
        return torch.stack((a | (b << 6), (b >> 2) | (c << 4), (c >> 4) | (d << 2)), 1).flatten()
    raise ValueError("Supported widths are 4, 5, 6 and 8")


def unpack_codes(packed, bits):
    if bits == 8:
        return packed
    if bits == 4:
        return torch.stack((packed & 15, packed >> 4), dim=1).flatten()
    if bits == 5:
        a,b,c,d,e = packed.view(-1,5).unbind(1)
        return torch.stack((a & 31, (a >> 5) | ((b & 3) << 3), (b >> 2) & 31,
                            (b >> 7) | ((c & 15) << 1), (c >> 4) | ((d & 1) << 4),
                            (d >> 1) & 31, (d >> 6) | ((e & 7) << 2), e >> 3), 1).flatten()
    if bits == 6:
        a, b, c = packed.view(-1, 3).unbind(1)
        return torch.stack((a & 63, (a >> 6) | ((b & 15) << 2),
                            (b >> 4) | ((c & 3) << 4), c >> 2), 1).flatten()
    raise ValueError("Unsupported bit width")


def save_weights(weights, path, bits, group=64, bit_overrides=None, transpose_group=()):
    """Store FP16 group scales. Listed matrices are grouped in transposed order."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if bits not in (4, 5, 6, 8, 16, 32) or group <= 0 or group % 8:
        raise ValueError("Unsupported bit width or group size")
    bit_overrides = {} if bit_overrides is None else dict(bit_overrides)
    if not bit_overrides.keys() <= weights.keys() or any(
        weights[k].ndim != 2 or v not in (4, 5, 6, 8) for k, v in bit_overrides.items()
    ):
        raise ValueError("Invalid per-matrix bit assignment")
    transpose_group = set(transpose_group)
    if not transpose_group <= weights.keys() or any(
        weights[k].ndim != 2 or bit_overrides.get(k, bits) not in (4, 5, 6, 8)
        for k in transpose_group
    ):
        raise ValueError("Only packed matrices can use transposed grouping")
    data, shapes = {}, {}
    for name, tensor in weights.items():
        width = bit_overrides.get(name, bits)
        if tensor.ndim != 2 or width in (16, 32):
            data[name] = tensor.half() if width == 16 else tensor.contiguous()
            continue
        if name in transpose_group:
            tensor = tensor.T.contiguous()
        flat = tensor.flatten()
        rows = F.pad(flat, (0, (-flat.numel()) % group)).view(-1, group)
        hi = (1 << (width - 1)) - 1
        scale = (rows.abs().amax(1) / hi).to(torch.float16)
        # A zero group is exactly representable with scale zero.
        divisor = torch.where(scale > 0, scale, 1.).float().unsqueeze(1)
        codes = (rows / divisor).round().clamp(-hi, hi).to(torch.int16) + hi
        data[name + ".codes"] = pack_codes(codes.flatten().byte(), width)
        data[name + ".scale"] = scale
        shapes[name] = list(tensor.shape)
    layout = "fmlm-native12-v1" if "blocks.1.mlp.0.weight" in weights else "fmlm-native6-v1"
    vocab_size = weights["vocab_embed.embedding"].shape[0]
    dataset = {30522:"LM1B",50258:"OWT"}.get(vocab_size, f"vocab{vocab_size}")
    metadata = {"format": layout, "bits": str(bits), "group": str(group),
                "shapes": json.dumps(shapes), "heads": "12", "task": f"{dataset} one step 0->1"}
    if bit_overrides:
        metadata["bit_overrides"] = json.dumps(bit_overrides)
    if transpose_group:
        # Earlier readers must reject this layout instead of loading reversed shapes.
        metadata["format"] = layout.replace("-v1", "-v2")
        metadata["transpose_group"] = json.dumps(sorted(transpose_group))
    # Atomically publish a complete artifact, including concurrent writers.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".partial", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        save_file(data, str(tmp_path), metadata=metadata)
        os.link(tmp_path, path)
    finally:
        tmp_path.unlink()


def load_weights(path):
    weights = {}
    with safe_open(path, framework="pt") as handle:
        meta = handle.metadata()
        if meta["format"] not in ("fmlm-native6-v1","fmlm-native12-v1",
                                  "fmlm-native6-v2","fmlm-native12-v2"):
            raise ValueError("Unsupported format")
        bits, group = int(meta["bits"]), int(meta["group"])
        overrides = json.loads(meta.get("bit_overrides", "{}"))
        shapes = json.loads(meta["shapes"])
        transpose_group = set(json.loads(meta.get("transpose_group", "[]")))
        if bool(transpose_group) != meta["format"].endswith("-v2") or any(
            k not in shapes or len(shapes[k]) != 2 for k in transpose_group
        ):
            raise ValueError("Invalid transposed matrix metadata")
        for name in handle.keys():
            if not name.endswith((".codes", ".scale")):
                weights[name] = handle.get_tensor(name).float()
        for name, shape in shapes.items():
            scale = handle.get_tensor(name + ".scale").float()
            width = overrides.get(name, bits)
            codes = unpack_codes(handle.get_tensor(name + ".codes"), width)
            signed = codes.view(-1, group).float() - ((1 << (width - 1)) - 1)
            weights[name] = (signed * scale[:, None]).flatten()[:math.prod(shape)].view(shape)
            if name in transpose_group:
                weights[name] = weights[name].T.contiguous()
    return weights


def _linear(w, prefix, x):
    return F.linear(x, w[prefix + ".weight"], w.get(prefix + ".bias"))


def _norm(x, weight):
    return F.layer_norm(x.float(), (x.shape[-1],)) * weight


def _condition(w, noise):
    t = torch.zeros(len(noise), device=noise.device)
    freqs = torch.exp(-math.log(10000) * torch.arange(128, device=noise.device).float() / 128)
    def embed(t, prefix):
        angle = t[:, None] * freqs[None]
        h = torch.cat([angle.cos(), angle.sin()], dim=-1)
        return _linear(w, prefix + ".2", F.silu(_linear(w, prefix + ".0", h)))
    return F.silu(embed(t, "sigma_map.mlp") + embed(t + 1, "sigma_map_prime.mlp"))


@torch.no_grad()
def forward(w, noise, heads=12, mlp_observer=None, mlp_slots=None):
    h = torch.einsum("blv,ve->ble", noise.float(), w["vocab_embed.embedding"])
    c = _condition(w, noise)
    phase = torch.outer(torch.arange(h.shape[1], device=h.device).float(), w["rotary_emb.inv_freq"])
    phase = torch.cat([phase, phase], -1)
    cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
    def rotary(x):
        a, b = x.chunk(2, dim=-1)
        return x * cos + torch.cat([-b, a], dim=-1) * sin
    if mlp_slots is None:
        mlp_slots = range(12) if "blocks.1.mlp.0.weight" in w else [0]*6 + [6] + [0]*5
    with torch.autocast(h.device.type, dtype=torch.bfloat16):
        for i in range(12):
            base = f"blocks.{i}."
            mlp_slot = mlp_slots[i]
            mlp = f"blocks.{mlp_slot}.mlp."
            shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = w[base + "adaLN_modulation.value"].bfloat16().chunk(6)
            x = _norm(h, w[base + "norm1.weight"]) * (1 + scale) + shift
            qkv = _linear(w, base + "attn_qkv", x).reshape(*x.shape[:2], 3, heads, -1)
            q, k, v = (a.transpose(1, 2) for a in qkv.unbind(dim=2))
            scores = (rotary(q) / math.sqrt(q.shape[-1])) @ rotary(k).transpose(-1, -2)
            prob = (50 * torch.tanh(scores / 50)).softmax(-1)
            attended = (prob @ v).transpose(1, 2).reshape(*x.shape[:2], -1)
            h = h + gate * _linear(w, base + "attn_out", attended)
            x = _norm(h, w[base + "norm2.weight"]) * (1 + mlp_scale) + mlp_shift
            mlp_input = x
            x = F.gelu(_linear(w, mlp + "0", x), approximate="tanh")
            if mlp_observer is not None:
                mlp_observer(i, mlp_input, x)
            h = h + mlp_gate * _linear(w, mlp + "2", x)
        x = _norm(h, w["output_layer.norm_final.weight"])
        shift, scale = _linear(w, "output_layer.adaLN_modulation", c).chunk(2, dim=-1)
        logits = _linear(w, "output_layer.linear", x * (1 + scale[:, None]) + shift[:, None])
    return (30 * torch.tanh(logits.float() / 30)).log_softmax(-1)
