"""Resume only cryptographically verified completed toy cells; preserve partial work."""
import hashlib
import json
from pathlib import Path
import time


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def initialize_run(out, manifest, resume):
    out = Path(out)
    manifest = json.loads(json.dumps(manifest, allow_nan=False))
    if out.exists():
        if not resume:
            raise FileExistsError(f'Refusing to overwrite {out}; explicit --resume required')
        path = out/'run_manifest.json'
        if not path.is_file() or json.loads(path.read_text()) != manifest:
            raise ValueError('Resume manifest differs: arguments, source hashes, or codebook changed')
        return False
    out.mkdir(parents=True)
    with (out/'run_manifest.json').open('x') as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
    return True


def prepare_cell(out, tag):
    out = Path(out)
    if (out/(tag+'.complete.json')).exists():
        raise ValueError('Completed cell cannot be restarted without verification')
    files = [out/name for name in (tag+'_flm.pt', tag+'_fmlm.pt', tag+'.json') if (out/name).exists()]
    if not files:
        return []
    destination = out/'interrupted'/tag/str(time.time_ns())
    destination.mkdir(parents=True)
    moved = []
    for source in files:
        target = destination/source.name
        source.rename(target)
        moved.append(str(target))
    return moved


def complete_cell(out, tag, result, files):
    out = Path(out)
    expected = {tag+'_flm.pt', tag+'_fmlm.pt', tag+'.json'}
    if {Path(path).name for path in files} != expected:
        raise ValueError('Completion requires both model checkpoints and the result JSON')
    payload = {'result': result, 'files': {Path(path).name: file_hash(path) for path in files}}
    marker = out/(tag+'.complete.json')
    temporary = out/(tag+'.complete.tmp')
    with temporary.open('w') as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
    if marker.exists():
        raise FileExistsError(f'Completion marker already exists: {marker}')
    temporary.rename(marker)


def load_completed_cell(out, tag):
    out = Path(out)
    marker = out/(tag+'.complete.json')
    if not marker.exists():
        return None
    payload = json.loads(marker.read_text())
    if set(payload.get('files', {})) != {tag+'_flm.pt', tag+'_fmlm.pt', tag+'.json'}:
        raise ValueError('Completed cell requires both model checkpoints and the result JSON')
    for name, expected_hash in payload['files'].items():
        path = out/name
        if not path.is_file():
            raise ValueError(f'Completed cell artifact missing: {path}')
        if file_hash(path) != expected_hash:
            raise ValueError(f'Completed cell artifact hash differs: {path}')
    return payload['result']


def write_final_summary(out, result):
    out = Path(out)
    path = out/'summary.json'
    if path.exists():
        path.rename(out/f'summary_before_resume_{time.time_ns()}.json')
    with path.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
