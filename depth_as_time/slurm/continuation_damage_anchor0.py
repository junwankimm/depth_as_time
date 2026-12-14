"""Execute the preselected slot-0 baseline with unchanged component_share recipe."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FREEZE = ROOT / 'depth_as_time/results/continuation_20261103/damage_anchor0_sources'

def main():
    for name, expected in json.loads((FREEZE / 'sha256.json').read_text()).items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Source changed after freeze: {name}')
    from depth_as_time import component_share as run
    original = run.save_checkpoint
    def archive(path, student, optimizer, generator, step, curve, metadata):
        original(path, student, optimizer, generator, step, curve, metadata)
        if step > 0 and step % 1000 == 0:
            target = path.parent / f'checkpoint_step{step}.pt'
            if not target.exists():
                # Hard-link immutable inode; subsequent saves atomically replace last.pt.
                os.link(path, target)
    run.save_checkpoint = archive
    run.main(sys.argv[1:])

if __name__ == '__main__':
    main()
