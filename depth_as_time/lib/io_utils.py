"""Small file helpers: content hashes and atomic JSON writes."""

import hashlib
import json


def digest(path):
    """SHA-256 of a file, read in 8 MiB chunks."""
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    """Write JSON atomically (temporary file, then rename)."""
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)
