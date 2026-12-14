"""Check the released DIT forward entry point against the compact file sampler."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from depth_as_time.compact_commitment_mlp import OUT, load_export, sample


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    rows = {}
    with TemporaryDirectory() as temporary:
        for ds in ("LM1B", "OWT"):
            seed = 61915
            path = (
                OUT
                / ds
                / ("compact256_pruned_gelu.safetensors" if ds == "LM1B" else "compact64.safetensors")
            )
            dest = Path(temporary) / f"{ds}.npz"
            sample(SimpleNamespace(model=path, n=1, seed=seed, out=dest))
            model, desc = load_export(path)
            generator = torch.Generator().manual_seed(seed)
            noise = torch.randn(1, model.config.model.length, model.vocab_size, generator=generator)
            logits = model(noise, torch.zeros(1), torch.ones(1), use_jvp_attn=True)
            ids = (30 * torch.tanh(logits.float() / 30)).log_softmax(-1).argmax(-1).numpy()
            with np.load(dest) as generated:
                np.testing.assert_array_equal(ids, generated["tokens"])
            rows[ds] = {
                "seed": seed,
                "file": path.name,
                "parameters": desc["parameters"],
                "positions_reproduced": int(ids.size),
            }
    (OUT.parent / "public_forward.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
