"""Capture small research artifacts and verify an outside-Scratch Home copy.

No models, datasets, large feature caches or existing snapshots are copied.
The outside-Scratch copy is not a guarantee of disaster recovery.
"""
import datetime, hashlib, io, json, os, re, shutil, subprocess, tarfile
from pathlib import Path

ROOT = Path('/ddn/scratch/nyu/awg4562/flm')
DEST = ROOT / 'depth_as_time/results/continuation_20261103'
HOME_COPY = Path('/mnt/home/awg4562/research_backups')
EXTENSIONS = {'.py','.md','.json','.yaml','.yml','.sh','.sbatch','.pdf','.png','.svg','.html','.txt','.npz'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def ledger(stamp):
    ids = sorted({int(m.group(1)) for p in (ROOT/'depth_as_time/logs').glob('*.out')
                  if (m := re.search(r'-(\d+)\.out$', p.name)) and int(m.group(1)) >= 222400})
    raw = subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(map(str,ids)),
        '--format=JobIDRaw,JobName%60,Partition,QOS,State,ElapsedRaw,AllocTRES%200,Start,End,ExitCode'], text=True)
    jobs = []
    for line in raw.splitlines():
        v = line.split('|')
        if len(v) < 10 or not v[0].isdigit() or int(v[0]) not in ids:
            continue
        n = re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)', v[6]); gpus = int(n.group(1)) if n else 0
        elapsed = int(v[5])
        jobs.append(dict(id=v[0],name=v[1],partition=v[2],qos=v[3],state=v[4],elapsed_seconds=elapsed,
                         gpus=gpus,gpu_hours=gpus*elapsed/3600,start=v[7],end=v[8],exit_code=v[9]))
    result = dict(utc=stamp,scope='Project-log-backed allocation IDs>=222400; excludes steps/unrelated jobs, includes failures and active elapsed. Unlogged pending cancellations may be absent. No test-QoS SU price assumed.',
                  allocation_count=len(jobs),allocated_gpu_hours=sum(j['gpu_hours'] for j in jobs),jobs=jobs)
    (DEST/f'allocation_ledger_{stamp}.json').write_text(json.dumps(result,indent=2))
    return result


def main():
    os.chdir(ROOT)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    accounting = ledger(stamp)
    archive = DEST/f'research_snapshot_{stamp}.tar.gz'
    manifest = dict(utc=stamp,scope='Small research code/docs/results/figures, including frozen source copies; excludes weights, datasets, large features, logs and existing archives. Home copy outside Scratch is not guaranteed disaster backup.',files=[],skipped=[])
    candidates = []
    for base in ['depth_as_time','docs/superpowers/plans','models','configs']:
        for root, dirs, files in os.walk(ROOT/base):
            dirs[:] = [d for d in dirs if d not in {'__pycache__','.git','logs','.pytest_cache'}]
            for name in files:
                p = Path(root)/name
                if p.suffix not in EXTENSIONS or name.startswith('research_snapshot_') or p.is_symlink():
                    continue
                cap = 2*1024**2 if p.suffix == '.npz' else 16*1024**2
                if p.stat().st_size <= cap:
                    candidates.append(p)
    for name in ['AGENTS.md','README.md','lens.py']:
        p=ROOT/name
        if p.is_file(): candidates.append(p)
    with tarfile.open(archive,'x:gz',compresslevel=5) as tar:
        for p in sorted(set(candidates)):
            rel = str(p.relative_to(ROOT)); before=p.stat(); data=p.read_bytes(); after=p.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                manifest['skipped'].append({'path':rel,'reason':'changed during read'});continue
            if p.suffix=='.json':
                try: json.loads(data)
                except (ValueError,UnicodeDecodeError):
                    manifest['skipped'].append({'path':rel,'reason':'incomplete JSON at capture'});continue
            info=tarfile.TarInfo(rel);info.size=len(data);info.mtime=before.st_mtime;info.mode=before.st_mode&0o777
            tar.addfile(info,io.BytesIO(data));manifest['files'].append(dict(path=rel,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
        data=json.dumps(manifest,indent=2).encode();info=tarfile.TarInfo('SNAPSHOT_MANIFEST.json');info.size=len(data);tar.addfile(info,io.BytesIO(data))
    # Verify every archived member, then the copied archive byte hash.
    with tarfile.open(archive) as tar:
        for row in manifest['files']:
            assert hashlib.sha256(tar.extractfile(row['path']).read()).hexdigest()==row['sha256'],row['path']
    HOME_COPY.mkdir(exist_ok=True)
    copy=HOME_COPY/archive.name;assert not copy.exists();shutil.copy2(archive,copy)
    sha=digest(archive);assert digest(copy)==sha
    result=dict(path=str(archive),home_copy=str(copy),files=len(manifest['files']),bytes=archive.stat().st_size,sha256=sha,
                skipped=manifest['skipped'],allocation_count=accounting['allocation_count'],allocated_gpu_hours=accounting['allocated_gpu_hours'])
    archive.with_suffix('').with_suffix('.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
