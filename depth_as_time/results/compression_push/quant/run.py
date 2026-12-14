"""Generate self-contained packed artifacts and evaluate their CPU endpoint fidelity."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import time
import types

import numpy as np
import torch
from depth_as_time.packed_fmlm import forward, load_weights, pack_codes, parent_weights, save_weights, unpack_codes
from depth_as_time.loop_quality import PARENT, ROOT, digest, write

OUT = Path(__file__).resolve().parent
TEACHER = Path("/ddn/scratch/nyu/awg4562/models/flm/FMLM-B-LM1B/model.safetensors")
EXPECTED_HASH = "ab05b61059bff9835ef473de79d7357d104e673778ff68a26db3d7a92e35d508"


def reference(w, z):
    # Execute the repository's actual PyTorch attention branch. Omit only the
    # unused CUDA-only flash-attn imports in a private namespace.
    path = ROOT / "models/dit.py"
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if not (isinstance(node, ast.Import) and
                  any(alias.name.startswith("flash_attn") for alias in node.names))]
    mod = types.ModuleType("cpu_dit_reference")
    exec(compile(tree, str(path), "exec"), mod.__dict__)
    cfg = json.loads(TEACHER.with_name("config.json").read_text())
    model = mod.DIT(**cfg).eval()
    with torch.no_grad():
        for i, block in enumerate(model.blocks):
            class Fold(torch.nn.Module):
                def __init__(self, value):
                    super().__init__()
                    self.register_buffer("value", value)
                def forward(self, c):
                    return self.value.bfloat16().expand(c.shape[0], -1)
            block.adaLN_modulation = Fold(w[f"blocks.{i}.adaLN_modulation.value"])
            block.mlp = model.blocks[6 if i == 6 else 0].mlp
        state = {name: w[name if ".mlp." not in name or not name.startswith("blocks.") else
                         name.replace(name.split(".")[1], "6" if name.startswith("blocks.6.") else "0", 1)]
                 for name in model.state_dict()}
        model.load_state_dict(state, strict=True)
        h = model.vocab_embed(z)
        ts = torch.zeros(len(z))
        c = torch.nn.functional.silu(model.sigma_map(ts) + model.sigma_map_prime(ts + 1))
        rot = model.rotary_emb(h)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            for block in model.blocks:
                h = block(h, rot, c=c, use_jvp_attn=True)
            logits = model.output_layer(h, c).float()
        return (30 * torch.tanh(logits / 30)).log_softmax(-1)


def evaluate(size, seed, threads, resume_rows):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    for bits in (4, 6, 8):
        codes = torch.arange(1 << bits, dtype=torch.uint8)
        torch.testing.assert_close(codes, unpack_codes(pack_codes(codes, bits), bits))
    if digest(PARENT) != EXPECTED_HASH:
        raise ValueError("Parent SHA256 mismatch")
    w = parent_weights(PARENT, TEACHER)
    z = torch.randn(1, 128, 30522, generator=torch.Generator().manual_seed(202611190))
    with torch.no_grad():
        r, y = reference(w, z), forward(w, z)
    maxerr = float((r-y).abs().max())
    if maxerr != 0.0:
        raise AssertionError(f"Reference differs: max={maxerr}, argmax agreement={(r.argmax(-1)==y.argmax(-1)).float().mean().item()}")
    del r, y, z
    metrics, models = {}, {}
    for bits in (32, 16, 8, 6, 4):
        dest = OUT / f"native6_{bits}bit.safetensors"
        if not dest.exists():
            save_weights(w, dest, bits)
        model = load_weights(dest)
        if bits == 32:
            if model.keys() != w.keys() or any(not torch.equal(model[k], v) for k, v in w.items()):
                raise AssertionError("FP32 export changed state")
        else:
            models[bits] = model
        metrics[bits] = {"artifact_bytes":dest.stat().st_size, "sha256":digest(dest)}
        print(bits, metrics[bits], flush=True)
    ids, per_seq = {k:[] for k in metrics}, {k:[] for k in models}
    start = time.monotonic()
    gen = torch.Generator().manual_seed(seed)
    if resume_rows:
        prev = json.loads((OUT/f"metrics_n{resume_rows}.json").read_text())
        assert prev["seed"] == seed and prev["n"] == resume_rows and resume_rows < size
        for bits in models:
            assert metrics[bits]["sha256"] == prev["models"][str(bits)]["sha256"]
        with np.load(OUT/f"tokens_n{resume_rows}.npz") as saved:
            for bits in ids:
                ids[bits].append(saved[f"b{bits}"])
        with np.load(OUT/f"paired_metrics_n{resume_rows}.npz") as saved:
            for bits in models:
                per_seq[bits].extend(saved[f"b{bits}"].tolist())
        for _ in range(resume_rows):
            torch.randn(1,128,30522,generator=gen)
    for j in range(resume_rows,size):
        z = torch.randn(1, 128, 30522, generator=gen)
        ref = forward(w, z)
        pred = ref.argmax(-1)
        ids[32].append(pred.numpy().astype(np.int32))
        for bits, model in models.items():
            got = forward(model, z)
            tokens = got.argmax(-1)
            kl = (ref.exp() * (ref - got)).sum(-1).mean().item()
            agreement = (pred == tokens).float().mean().item()
            if not np.isfinite(kl):
                raise ValueError("Nonfinite KL")
            ids[bits].append(tokens.numpy().astype(np.int32))
            per_seq[bits].append([agreement, kl])
        if (j+1) % 8 == 0:
            print("completed", j+1, "/", size, "elapsed", round(time.monotonic()-start), flush=True)
    ix = np.random.default_rng(seed + 1).integers(0, size, (3000,size))
    for bits, rows in per_seq.items():
        rows = np.asarray(rows)
        for idx, metric in enumerate(["agreement_to_parent","kl_parent_to_packed"]):
            metrics[bits][metric] = {"mean":float(rows[:,idx].mean()),
                                      "sequence_bootstrap_ci95":np.quantile(rows[ix,idx].mean(1), [.025,.975]).tolist()}
    np.savez_compressed(OUT/f"tokens_n{size}.npz", **{f"b{k}":np.concatenate(v) for k,v in ids.items()})
    np.savez_compressed(OUT/f"paired_metrics_n{size}.npz", **{f"b{k}":np.asarray(v) for k,v in per_seq.items()})
    report = {"status":"complete","n":size,"length":128,"seed":seed,"runtime":"CPU PyTorch bf16 explicit soft-capped attention",
              "cpu_threads":threads,"torch":torch.__version__,"dense_reference_max_logprob_difference":maxerr,
              "metric_scope":"Fresh paired Gaussian inputs, archived per-sequence KL and top-1. CI conditional on checkpoint.",
              "group_size":64,"quantizer":"symmetric round-to-nearest, FP16 group scales, FP32 vectors; one-time dequantization before dense inference",
              "parent_checkpoint_sha256":EXPECTED_HASH,"teacher_safetensors_sha256":digest(TEACHER),
              "teacher_safetensors_bytes":TEACHER.stat().st_size,"packed_module_sha256":digest(ROOT/"depth_as_time/packed_fmlm.py"),
              "elapsed_evaluation_seconds":time.monotonic()-start,"models":metrics}
    write(OUT/f"metrics_n{size}.json", report)
    print(json.dumps(report, indent=2), flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--seed", type=int, default=2026112001)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--resume-rows",type=int,default=0)
    args = p.parse_args()
    evaluate(args.n, args.seed, args.threads,args.resume_rows)
