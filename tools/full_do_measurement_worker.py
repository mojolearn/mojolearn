#!/usr/bin/env python3
"""One frozen full measurement campaign on an already-owned DigitalOcean box."""
import glob
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time


#: each log in a recipe's results archive keeps its last LOG_TAIL_BYTES (AGENTS.md "What a run keeps", 2026-12-04)
LOG_TAIL_BYTES = 64 * 1024


def add_result(archive, path, arcname):
    """Add one results file; a log longer than LOG_TAIL_BYTES goes in as its tail, never whole."""
    import io
    size = path.stat().st_size
    if path.suffix != '.log' or size <= LOG_TAIL_BYTES:
        archive.add(path, arcname=arcname, recursive=False)
        return
    with path.open('rb') as f:
        f.seek(size - LOG_TAIL_BYTES)
        data = b'# %d-byte log: last %d bytes kept\n' % (size, LOG_TAIL_BYTES) + f.read()
    info = tarfile.TarInfo(arcname)
    info.size, info.mode, info.mtime = len(data), 0o644, int(path.stat().st_mtime)
    archive.addfile(info, io.BytesIO(data))


def bootstrap(B, vendor, version, runtime):
    """The campaign's measured environment: bench_board's own setup of the published wheels of VERSION, the neural
    opponents' pins, the GPU set and PyPI checks, a pip freeze. Returns (python, wheel manifest, cache). (It was the
    old release gate's Gate.setup under its performance-campaign-v1 profile; that gate runner, which ran the old
    package's installed checks, is deleted: lane verify-in-core round 3, sub-lane T3, 2026-12-08.)"""
    out, cache = runtime/'setup', str(runtime/'cache')
    (out/'logs').mkdir(parents=True, exist_ok=True)
    args = B.build_parser().parse_args(['--vendor', vendor, '--out', str(out), '--cache', cache,
                                        '--families', 'neural,algos,classical,classical2,trees',
                                        '--mojolearn-version', version])
    python, _ = B.setup_python(args, vendor, str(out), str(out/'logs/install.log'))
    manifest = getattr(args, 'wheel_manifest', None) or str(out/'wheel-manifest.json')
    with (out/'logs/neural-pins.log').open('w') as f:
        if subprocess.run([python, '-m', 'pip', 'install', '--disable-pip-version-check'] + list(B.NEURAL_PINS),
                          stdout=f, stderr=f).returncode:
            raise SystemExit('campaign: neural dependency installation failed; see setup/logs/neural-pins.log')
    if vendor == 'amd':
        os.environ['LD_LIBRARY_PATH'] = ':'.join(
            glob.glob(cache+'/venv/lib/python*/site-packages/*/lib64')
            + glob.glob(str(runtime/'venv/lib/python*/site-packages/*/lib64'))
            # Exactly ONE ROCm runtime: two HSA runtimes in one process fail with "Failed to initialize HSA runtime".
            + [next((d for d in ('/opt/rocm-7.2.3/lib', '/opt/rocm-6.4.0/lib') if os.path.isdir(d)), '/opt/rocm/lib')])
    refusal = B.gpu_set_refusal(python, vendor)
    if refusal:
        raise SystemExit(refusal)
    _, refusal = B.PYPI.verify(manifest, python)
    if refusal:
        raise SystemExit(refusal)
    with (out/'logs/pip-freeze.log').open('w') as f:
        subprocess.run([python, '-m', 'pip', 'freeze', '--all'], stdout=f, stderr=f)
    return python, manifest, cache


def merge_boards(B, vendor, version, campaign):
    """Every line's board.json (bench_board wrote it) merged into one board through bench_board:
    <campaign>/board/board.json + BOARD.md. Returns its path or None when no line wrote a board."""
    merged = None
    for path in sorted(glob.glob(str(campaign/'measured'/'*'/'board.json'))):
        try:
            one = B.load_result(path)
        except (OSError, ValueError):
            continue
        if not one:
            continue
        if merged is None:
            merged = dict(one, races={})
            merged['gate'] = {'vendor': vendor, 'version': version, 'lines': []}
        for rid, rr in (one.get('races') or {}).items():
            merged['races'][rid] = dict(rr, cells=B.add_ratios(list(rr.get('cells') or []), race=rr), gate_line=path)
        merged['gate']['lines'].append(path)
    if merged is None:
        return None
    bdir = campaign/'board'
    bdir.mkdir(parents=True, exist_ok=True)
    B.save_result(str(bdir/'board.json'), merged)
    B.write_board(str(bdir), merged)
    return str(bdir/'board.json')


def run(root):
    root = Path(root)
    cfg = json.loads((root/'config.json').read_text())
    source = root/'source'
    source.mkdir(exist_ok=True)
    with tarfile.open(root/'source.tar.gz') as archive:
        archive.extractall(source, filter='data')
    # Sparse source checkout at the real frozen main commit. Verify every
    # transferred file against Git's blob identity before hiding omitted data
    # and historical evidence paths with skip-worktree bits.
    with (root/'source-install.log').open('w') as log:
        for cmd in (['git', 'init', '-q'],
                    ['git', 'remote', 'add', 'origin', 'https://github.com/mojolearn/mojolearn.git'],
                    ['git', 'fetch', '--depth=1', '--filter=blob:none', 'origin', cfg['source_commit']],
                    ['git', 'update-ref', 'HEAD', 'FETCH_HEAD'], ['git', 'read-tree', 'HEAD']):
            subprocess.run(cmd, cwd=source, stdout=log, stderr=log, check=True)
        tree = subprocess.check_output(['git', 'ls-tree', '-rz', 'HEAD'], cwd=source).split(b'\0')
        omitted = []
        for entry in tree:
            if not entry:
                continue
            metadata, name = entry.split(b'\t', 1)
            mode, kind, blob = metadata.split()
            path = source/os.fsdecode(name)
            if not path.is_file():
                omitted.append(name)
                continue
            data = path.read_bytes()
            actual = hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest().encode()
            if actual != blob:
                raise RuntimeError('frozen source differs from main: '+os.fsdecode(name))
        subprocess.run(['git', 'update-index', '--skip-worktree', '-z', '--stdin'], cwd=source,
                       input=b'\0'.join(omitted)+b'\0', stdout=log, stderr=log, check=True)
    sys.path.insert(0, str(source/'tools'))
    import bench_board as B
    import bench_board_evidence as E
    os.environ['MOJOLEARN_NUMERIC_MODE'] = 'identical'
    os.environ['GBM_BENCH_DATA'] = '/root/datasets/gbm-bench'
    os.environ.pop('PYTHONPATH', None)
    os.environ.pop('PYTHONHOME', None)
    if cfg.get('bootstrap'):
        python, manifest, cache = bootstrap(B, cfg['vendor'], cfg['version'], root/'runtime')
    else:
        python, manifest, cache = cfg['python'], cfg['wheel_manifest'], cfg['cache']
    if cfg['vendor'] == 'amd':
        os.environ['LD_LIBRARY_PATH'] = ':'.join(glob.glob(cache+'/venv/lib/python*/site-packages/*/lib64'))
    if cfg.get('neural_smoke'):
        selected = json.loads((root/'manifest.json').read_text())[cfg['vendor']]
        neural = [rid for rid in selected if rid.startswith('neural/')]
        if len(neural) != 29:
            raise RuntimeError('neural smoke requires the complete 29-recipe plan')
        E.write(root/'neural-smoke-manifest.json', {cfg['vendor']: neural})
        smoke_cmd = [python, str(source/'tools/gpu_gap_campaign.py'), '--vendor', cfg['vendor'],
                     '--manifest', str(root/'neural-smoke-manifest.json'), '--out', str(root/'neural-smoke'),
                     '--cache', cache, '--python-env', python, '--wheel-manifest', manifest,
                     '--cpu-fallback', '--smoke', '--smoke-timeout', '60', '--smoke-load-timeout', '300',
                     '--smoke-stage-timeout', '1800']
        print('NEURAL_SMOKE_STARTED', flush=True)
        with (root/'neural-smoke.log').open('w') as log:
            smoke_rc = subprocess.run(smoke_cmd, cwd=source, stdout=log, stderr=log).returncode
        smoke = json.loads((root/'neural-smoke/smoke/smoke.json').read_text())
        rows = smoke.get('rows', {})
        if smoke_rc or len(rows) != 29 or any(r.get('status') != 'MATCHED' for r in rows.values()):
            raise RuntimeError('neural smoke incomplete; retain failure logs and repair affected recipes')
        print('NEURAL_SMOKE_PASSED 29/29', flush=True)
    campaign = root/'campaign'
    cmd = [python, str(source/'tools/gpu_gap_campaign.py'), '--vendor', cfg['vendor'],
           '--manifest', str(root/'manifest.json'), '--out', str(campaign), '--cache', cache,
           '--python-env', python, '--wheel-manifest', manifest, '--cpu-fallback',
           '--opponent-store', str(root/'opponent-store.jsonl'), '--keep-going',
           '--stop-at', str(time.time()+cfg['hours']*3600)]
    E.write(root/'invocation.json', {'argv': cmd, 'frozen_main': cfg['source_commit'],
                                   'version': cfg['version'], 'whole_plan': True})
    small = root/'recipe-logs'
    small.mkdir(exist_ok=True)
    with (root/'campaign-controller.log').open('w') as log:
        proc = subprocess.Popen(cmd, cwd=source, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if not line.startswith('CAMPAIGN_RECIPE_DONE '):
                continue
            event = json.loads(line.split(' ', 1)[1])
            directory = Path(event['directory'])
            path = small/(event['id'].replace('/', '.')+'.tar.gz')
            with tarfile.open(path, 'w:gz', compresslevel=1) as archive:
                for f in directory.rglob('*'):
                    if f.is_file() and f.suffix in ('.json', '.log', '.txt', '.csv') and f.stat().st_size <= 50*1024*1024:
                        add_result(archive, f, str(f.relative_to(directory)))
                recipe_log = campaign/(event['id'].replace('/', '.')+'.log')
                if recipe_log.exists():
                    add_result(archive, recipe_log, 'recipe-controller.log')
            event['local_archive'] = str(path)
            # A completion event reaches the Mac only after R2 retention.
            print('CAMPAIGN_RECIPE_DONE '+json.dumps(event), flush=True)
        rc = proc.wait()
    merged = merge_boards(B, cfg['vendor'], cfg['version'], campaign)
    E.write(root/'exit.json', {'returncode': rc, 'finished': time.time(), 'board': merged})
    return rc


if __name__ == '__main__':
    raise SystemExit(run(sys.argv[1]))
