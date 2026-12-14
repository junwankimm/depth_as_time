"""Apply the repository's source-clean GPT2-large scorer to a paired LM1B token sample."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from depth_as_time.results.compression_push.width_cpu.score_owt import score_tokens


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens",type=Path,required=True)
    p.add_argument("--confirmed",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    with np.load(args.tokens) as saved:
        arrays={k:saved[k] for k in saved.files}
    confirmed=json.loads(args.confirmed.read_text())
    assert confirmed["dataset"]=="LM1B"
    n=len(arrays["teacher"])
    for name,ids in arrays.items():
        if name!="teacher":
            np.testing.assert_array_equal((arrays["teacher"]==ids).mean(1),confirmed["models"][name]["agreement"][:n])
    scores=score_tokens(arrays,reference="teacher",threads=2,batch_size=2)
    scores["confirmed_seed"]=confirmed["seed"]
    scores["sequence_ids"]=list(range(n))
    scores["native_length"]=128
    args.out.write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
