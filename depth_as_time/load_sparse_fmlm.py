"""Load the native Q4 model and its small transition-MLP correction together."""
from pathlib import Path
from safetensors import safe_open
from depth_as_time.loop_quality import digest
from depth_as_time.packed_fmlm import load_weights
from depth_as_time.sparse_transition_precision import apply_patch

def load_model(patch_path):
    patch_path = Path(patch_path)
    with safe_open(patch_path, framework="pt") as handle:
        metadata = handle.metadata()
        ids = handle.get_tensor("hidden_ids")
        slot = int(metadata["slot"])
        if not 0 <= slot < 12 or len(ids.unique()) != len(ids) or not ((0 <= ids) & (ids < 3072)).all():
            raise ValueError("Invalid MLP or hidden neuron indices")
    base_path = patch_path.parent / Path(metadata["base"]).name
    if digest(base_path) != metadata["base_sha256"]:
        raise ValueError("Patch does not match the base model")
    return apply_patch(load_weights(base_path), patch_path, slot)
