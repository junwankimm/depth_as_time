"""Revalidate every published file, the portable runtime and joined comparisons."""
import json
import torch
import numpy as np
from depth_as_time.packed_fmlm import forward, load_weights, pack_codes, unpack_codes
from run import OUT, ROOT, digest, reference, write


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    q=json.loads((OUT/"summary.json").read_text())
    native=json.loads((OUT/"native_control_quality.json").read_text())
    mixed=json.loads((OUT/"mixed_summary.json").read_text())
    artifacts=[(OUT/f"native6_{b}bit.safetensors",v) for b,v in q["models"].items()]
    artifacts.extend((OUT/f"native_q{b}.safetensors",native["models"][f"native_q{b}"]) for b in (4,5,6))
    artifacts.append((OUT/f'native6_q8_{mixed["selected"]}.safetensors',mixed))
    for f,rec in artifacts:
        assert f.stat().st_size == rec["artifact_bytes"] and digest(f) == rec["sha256"]
    for bits in (4,5,6,8):
        sample=torch.randint(0,1<<bits,(32768,),dtype=torch.uint8,generator=torch.Generator().manual_seed(bits))
        packed=pack_codes(sample,bits)
        assert packed.numel()*8==sample.numel()*bits
        assert torch.equal(sample,unpack_codes(packed,bits))
    weights=load_weights(OUT/"native6_32bit.safetensors")
    seed=2026112002
    z=torch.randn(1,128,30522,generator=torch.Generator().manual_seed(seed))
    assert torch.equal(forward(weights,z),reference(weights,z))
    sources=[ROOT/"models/dit.py",ROOT/"depth_as_time/packed_fmlm.py",ROOT/"depth_as_time/score_cpu_tokens.py"]
    sources.extend(sorted(OUT.glob("*.py")))
    with np.load(OUT/"tokens_n128.npz") as shared:
        assert all(shared[k].shape == (128,128) for k in shared.files)
        for end in (64,128):
            with np.load(OUT/f"native_score_{end}.npz") as directly:
                np.testing.assert_array_equal(np.load(OUT/"teacher_n128.npy")[end-64:end],directly["teacher"])
    assert q["n"]==native["n"]==mixed["test_n"]==128
    assert all(v["gen_ppl"]>0 for v in native["models"].values())
    hf=ROOT.parent/".cache/huggingface/hub"
    snapshots = {name:(hf/f"models--{name}"/"refs/main").read_text().strip() for name in
                 ("google-bert--bert-base-uncased","openai-community--gpt2-large")}
    model_file=hf/"models--openai-community--gpt2-large"/"snapshots"/snapshots["openai-community--gpt2-large"]/"model.safetensors"
    model_hash=digest(model_file)
    assert model_hash==model_file.readlink().name
    write(OUT/"final_verification.json",{"artifact_count":len(artifacts),"all_sizes_and_sha256_verified":True,
           "packed_random_codes_exact":True,"CPU_reference_all_logits_bitwise_exact_seed":seed,
           "scoring_hf_snapshots":snapshots,"scoring_gpt2large_weight_sha256":model_hash,
           "source_sha256":{str(x):digest(x) for x in sources}})
    print("Validated nine full artifacts, packed widths, original CPU forward and paired study data.")


if __name__=="__main__":
    main()
