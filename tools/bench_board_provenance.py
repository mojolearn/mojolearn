#!/usr/bin/env python3
"""Opt-in installed-artifact guard and actual benchmark worker receipts.

No kernel or measured call is wrapped. MemProbe registers an exit callback;
receipts are collected only after the worker has finished its timed work.
Legacy native runs stay readable; guarded runs cannot resume legacy evidence.
"""
import atexit
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

SCHEMA = 'mojolearn-board-artifacts/1'
ENV = 'MOJOLEARN_BOARD_ARTIFACT_MANIFEST'
RECEIPTS = 'MOJOLEARN_BOARD_RECEIPTS'
_registered = False


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def requested_path():
    """Explicit route constraint, or auto when the installed loader selects it.

    MOJOLEARN_GPU_ARCH=sm_80 selects the PTX set in mojolearn-nvidia.
    The controller may use a different interpreter from the timed worker;
    collect() verifies that worker's actual plugin and PTX selection receipt.
    """
    architecture = os.environ.get('MOJOLEARN_GPU_ARCH', '').strip().lower()
    return ('ptx' if architecture == 'sm_80' else 'native') if architecture else 'auto'


def identity(path):
    if not path:
        if requested_path() == 'ptx':
            raise ValueError('Forced PTX boards require --artifact-manifest; legacy smoke is not path evidence')
        return None
    d = json.loads(Path(path).read_text())
    if d.get('schema') != SCHEMA or d.get('code_path') not in ('native', 'ptx'):
        raise ValueError('Invalid board artifact manifest schema/code_path')
    if requested_path() != 'auto' and d['code_path'] != requested_path():
        raise ValueError('Artifact manifest code path differs from requested loader path')
    if len(d.get('source_commit', '')) != 40 or d.get('numeric_mode') != 'identical':
        raise ValueError('Guarded board requires full source SHA and IDENTICAL numeric mode')
    files = d.get('files')
    if not isinstance(files, dict) or not files:
        raise ValueError('Empty artifact inventory')
    for name, digest in files.items():
        p = Path(name)
        if p.is_absolute() or '..' in p.parts or not name.endswith('.so') or len(digest) != 64:
            raise ValueError('Invalid artifact inventory member')
    out = dict(schema=SCHEMA, source_commit=d['source_commit'], code_path=d['code_path'],
               numeric_mode=d['numeric_mode'], files=files)
    if 'vendor' in d:
        if d['vendor'] not in ('cuda', 'hip') or (d['vendor'] == 'hip' and d['code_path'] != 'native'):
            raise ValueError('Invalid guarded vendor/code path')
        out['vendor'] = d['vendor']
    if d.get('installation') == 'source':
        if d['code_path'] != 'native' or not Path(d.get('source_root', '')).is_absolute():
            raise ValueError('Source layout is explicit native-only with absolute source_root')
        out.update(installation='source', source_root=d['source_root'])
    elif d.get('installation') not in (None, 'wheel'):
        raise ValueError('Unknown installation layout')
    runtime = d.get('runtime_files')
    if runtime is not None:
        if not isinstance(runtime, dict) or not runtime:
            raise ValueError('Empty common runtime inventory')
        for name, digest in runtime.items():
            if not Path(name).is_absolute() or '..' in Path(name).parts or len(digest) != 64:
                raise ValueError('Runtime inventory requires absolute paths and hashes')
        out['runtime_files'] = runtime
    if d['code_path'] == 'ptx' and not runtime:
        raise ValueError('Paired PTX board requires pinned common runtime_files')
    # Incremental verification may reuse released GPU bytes alongside repaired
    # native host groups. source_commit remains the installed release witness
    # checked below and in the PTX receipt; do not relabel those GPU bytes with
    # the repair commit. Each replacement names its own retained source closure.
    # Binary/runtime hashes still pin every replacement actually loaded.
    components = d.get('component_sources')
    if components is not None:
        if not isinstance(components, dict) or not components:
            raise ValueError('Empty component source inventory')
        for name, source in components.items():
            if name not in files and name not in (runtime or {}):
                raise ValueError('Component source has no pinned artifact: ' + name)
            if not isinstance(source, dict):
                raise ValueError('Invalid component source record')
            for field, length in [('source_commit', 40), ('source_closure_sha256', 64)]:
                value = source.get(field)
                if not isinstance(value, str) or len(value) != length or any(c not in '0123456789abcdef' for c in value):
                    raise ValueError('Invalid component ' + field)
            if not isinstance(source.get('source_closure_ref'), str) or not source['source_closure_ref']:
                raise ValueError('Component source requires its retained closure reference')
        out['component_sources'] = components
    return out


def source_check(manifest, package):
    package = Path(package).resolve()
    if manifest.get('installation') == 'source':
        root = Path(manifest['source_root']).resolve()
        if package != root / 'python_capi' / 'mojolearn_capi':
            raise ValueError('Loaded adapter is outside the declared benchmark source checkout')
        head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
        if head != manifest['source_commit'] or subprocess.run(
                ['git', '-C', str(root), 'diff', '--quiet', 'HEAD'], capture_output=True).returncode:
            raise ValueError('Benchmark source must be the clean frozen numerical commit')
    else:
        # GAP (2026-12-08, lane old-python-tools): the old wheel carried identity_columns/COMMIT; an installed
        # adapter has to carry its source commit the same way for a wheel-guarded board. Refused when absent.
        marker = package / 'identity_columns/COMMIT'
        if not marker.is_file():
            raise ValueError('GAP: the installed adapter records no source commit (identity_columns/COMMIT)')
        if marker.read_text().strip() != manifest['source_commit']:
            raise ValueError('Installed numerical source differs from artifact manifest')


def installed_check(manifest, package):
    package = Path(package).resolve()
    source_check(manifest, package)
    for rel, digest in manifest['files'].items():
        path = (package / rel).resolve()
        if not path.is_relative_to(package) or sha(path) != digest:
            raise ValueError('Installed artifact bytes differ: ' + rel)
    for filename, digest in manifest.get('runtime_files', {}).items():
        if sha(filename) != digest:
            raise ValueError('Common runtime bytes differ: ' + filename)


CORE_LIBRARY_PREFIX = 'libmojolearn_core'


def _mapped_files(maps_path='/proc/self/maps'):
    """The absolute files this process has mapped (the loader's own record; LD_LIBRARY_PATH is no proof)."""
    out = set()
    for line in Path(maps_path).read_text().splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6 or not fields[5].startswith('/'):
            continue
        raw = fields[5]
        for escaped, actual in ((r'\040', ' '), (r'\011', '\t'), (r'\012', '\n'), (r'\134', '\\')):
            raw = raw.replace(escaped, actual)
        out.add(str(Path(raw).resolve()))
    return out


def loaded_bindings(maps_path='/proc/self/maps'):
    """Inventory the core library the worker actually mapped (2026-12-08, lane old-python-tools: the product is
    the adapter over the C library, one `libmojolearn_core*` per column; the old package's `_mojolearn_*.so` doors
    and their host twins are gone). Role: 'gpu' for a GPU column's library, 'host' for the CPU library."""
    rows = []
    for filename in sorted(_mapped_files(maps_path)):
        path = Path(filename)
        if not path.name.startswith(CORE_LIBRARY_PREFIX):
            continue
        stem = path.name.split('.')[0]
        rows.append(dict(module=stem, file=str(path), sha256=sha(path),
                         role='host' if stem == CORE_LIBRARY_PREFIX else 'gpu'))
    return rows


RUNTIME_PREFIXES = ('libAsync', 'libKGEN', 'libMSupport', 'libMojo', 'libstdc++', 'libgcc_s')


def loaded_runtime(manifest, maps_path='/proc/self/maps'):
    """Check actual worker mappings after timing; LD_LIBRARY_PATH is no proof."""
    expected = manifest.get('runtime_files')
    if not expected:
        return []                 # legacy native evidence remains readable
    pinned = {str(Path(p).resolve()): digest for p, digest in expected.items()}
    observed = {f for f in _mapped_files(maps_path) if f in pinned or Path(f).name.startswith(RUNTIME_PREFIXES)}
    if not observed:
        raise ValueError('No actual common runtime mappings witnessed')
    rows = []
    for filename in sorted(observed):
        digest = sha(filename)
        if pinned.get(filename) != digest:
            raise ValueError('Loaded runtime outside pinned common environment: ' + filename)
        rows.append(dict(file=filename, sha256=digest))
    return rows


def _pinned_uuid(variable):
    """The one GPU UUID a visibility variable pins this process to, else None
    (unset, an index, or more than one device)."""
    value = os.environ.get(variable, '').strip()
    if not value or ',' in value or not value.lower().startswith('gpu-'):
        return None
    return value.lower()


ROCM_VERSION_FILE = '/opt/rocm/.info/version'
#: ROCm 7 board setup (2026-10-30): the DigitalOcean "AMD AI/ML Ready" droplet image (ROCm 7.14.0 by `amd-smi version`)
#: has no /opt/rocm/.info/version, so reading only that file failed the worker evidence row of every AMD arm ("missing
#: worker GPU/driver/OS evidence") and the AMD package-index pick. These are the fallbacks, in order: the command and the
#: pattern of its version.
ROCM_VERSION_PROBES = ((['amd-smi', 'version'], r'ROCm version:\s*([0-9]+(?:\.[0-9]+)+)'),
                       (['hipconfig', '--version'], r'([0-9]+\.[0-9]+(?:\.[0-9]+)?)'))


def rocm_version(version_file=ROCM_VERSION_FILE):
    """(version, source) of this box's ROCm, or (None, None): `version_file` first; when it is the default file and it
    is missing or empty, the version `amd-smi version` reports ("ROCm version: 7.14.0"), then `hipconfig --version`.
    `source` names where the version came from (the file path or the command)."""
    try:
        text = Path(version_file).read_text().strip()
        if text:
            return text, version_file
    except OSError:
        pass
    if version_file != ROCM_VERSION_FILE:
        return None, None
    for cmd, pattern in ROCM_VERSION_PROBES:
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        m = re.search(pattern, out or '')
        if m:
            return m.group(1), ' '.join(cmd)
    return None, None


def hardware_receipt(vendor):
    if vendor == 'cuda':
        rows = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,name,compute_cap,driver_version', '--format=csv,noheader,nounits'], text=True, timeout=20).strip().splitlines()
        # A multi-GPU box qualifies only when this process is pinned to exactly one
        # GPU by UUID (CUDA_VISIBLE_DEVICES=GPU-...): that card is the one recorded.
        pin = _pinned_uuid('CUDA_VISIBLE_DEVICES')
        if len(rows) > 1 and pin:
            rows = [r for r in rows if r.split(',')[0].strip().lower() == pin]
        if len(rows) != 1:
            raise ValueError('Guarded board requires one unambiguous physical GPU')
        return rows[0]
    if vendor == 'hip':
        data = json.loads(subprocess.check_output(['/opt/rocm/bin/rocm-smi', '--showuniqueid', '--showproductname', '--showdriverversion', '--json'], text=True, timeout=20))
        cards = [name for name in data if name.startswith('card')]
        # A multi-GPU box qualifies only when this process is pinned to exactly one
        # GPU by UUID (ROCR_VISIBLE_DEVICES=GPU-<hex>, the rocm-smi Unique ID 0x<hex>).
        pin = _pinned_uuid('ROCR_VISIBLE_DEVICES')
        if len(cards) > 1 and pin and pin.startswith('gpu-'):
            cards = [c for c in cards if isinstance(data[c], dict)
                     and str(data[c].get('Unique ID', '')).lower() == '0x' + pin[4:]]
        if len(cards) != 1 or not isinstance(data[cards[0]], dict):
            raise ValueError('Guarded board requires one unambiguous ROCm GPU')
        values = data[cards[0]]
        valid_text = lambda value: str(value).strip().lower() not in ('', 'n/a', 'none', 'unknown', 'null')
        def valid_unique(value):
            if not valid_text(value):
                return False
            try:
                return int(str(value).strip(), 16) > 0
            except ValueError:
                return False
        if not any('unique' in k.lower() and valid_unique(v) for k,v in values.items()):
            raise ValueError('ROCm GPU unique identity is missing')
        if not any('series' in k.lower() and valid_text(v) for k,v in values.items()) or not valid_text(data.get('system', {}).get('Driver version')):
            raise ValueError('ROCm GPU product/driver evidence is missing')
        return json.dumps(data, sort_keys=True)
    raise ValueError('Unsupported guarded GPU vendor')


def collect(manifest):
    # This must be the worker's already imported package. Importing a fresh
    # package in the parent would say nothing about the timed child.
    # (2026-12-08, lane old-python-tools: the worker's product is the shipped adapter over the C library; the old
    # package's _backend plugin / PTX selection receipts are gone with its doors. The loaded column is ml.column()
    # and the loaded bytes are the mapped core library. A PTX route has no receipt in the C library: refused.)
    ml = sys.modules.get('mojolearn_capi')
    if ml is None:
        raise ValueError('Timed worker did not import mojolearn_capi')
    if manifest['code_path'] == 'ptx':
        raise ValueError('GAP: the C library records no PTX route selection; a PTX board cannot be guarded')
    package = Path(ml.__file__).resolve().parent
    # The parent verifies the whole inventory once before any race. Hash
    # only actually loaded libraries here, after timings, so a large full
    # wheel inventory is not repeatedly scanned at every worker shutdown.
    source_check(manifest, package)
    column = ml.column()
    if column.get('vendor') != manifest.get('vendor', 'cuda'):
        raise ValueError('Worker selected the wrong vendor library')
    if column.get('numeric_mode') != manifest['numeric_mode']:
        raise ValueError('Worker numeric mode differs')
    loaded = []
    for row in loaded_bindings():
        path = Path(row['file']).resolve()
        if not path.is_relative_to(package):
            raise ValueError('Loaded core library outside the pinned package: ' + str(path))
        rel = path.relative_to(package).as_posix()
        if manifest['files'].get(rel) != row['sha256']:
            raise ValueError('Loaded core library outside pinned inventory: ' + rel)
        loaded.append(dict(module=row['module'], file=rel, sha256=row['sha256'], role=row['role']))
    if not [r for r in loaded if r['role'] == 'gpu']:
        raise ValueError('No actual GPU core library load witnessed')
    hardware = hardware_receipt(manifest.get('vendor', 'cuda'))
    return dict(status='verified', artifact_identity=manifest, loaded_files=loaded,
                runtime_selection=None, loaded_runtime_files=loaded_runtime(manifest), hardware=hardware,
                numeric_mode=column['numeric_mode'], library=column.get('library'),
                source_commit=manifest['source_commit'])


def register_worker(library):
    global _registered
    if _registered or library != 'mojolearn' or not os.environ.get(ENV) or not os.environ.get(RECEIPTS):
        return
    _registered = True
    def finish():
        row = dict(pid=os.getpid(), argv=sys.argv, final=True)
        try:
            row.update(collect(identity(os.environ[ENV])))
        except Exception as exc:
            row.update(status='invalid', error=str(exc))
        directory = Path(os.environ[RECEIPTS])
        directory.mkdir(parents=True, exist_ok=True)
        temp = directory / (str(os.getpid()) + '.tmp')
        temp.write_text(json.dumps(row, sort_keys=True) + '\n')
        temp.replace(directory / (str(os.getpid()) + '.json'))
    atexit.register(finish)


def read_receipts(directory, manifest, arms):
    rows = [json.loads(p.read_text()) for p in sorted(Path(directory).glob('*.json'))]
    if not rows:
        raise ValueError('No same-process final worker receipt')
    for row in rows:
        if row.get('status') != 'verified' or not row.get('final') or row.get('artifact_identity') != manifest:
            raise ValueError('Invalid final worker provenance: ' + row.get('error', str(row.get('pid'))))
    # Separate classical/neural/algorithm workers identify --arm. Trees use
    # one shared process, witnessed with --arms and the full loaded inventory.
    witnessed = set()
    for row in rows:
        argv = row.get('argv', [])
        if any(str(a).endswith("forest_speed_arm.py") for a in argv):
            witnessed.add("ours")
        for flag in ('--arm', '--arms'):
            if flag in argv and argv.index(flag) + 1 < len(argv):
                witnessed.update(argv[argv.index(flag) + 1].split(','))
    if not set(arms) <= witnessed:
        raise ValueError('Missing worker receipt for arms: ' + ','.join(sorted(set(arms) - witnessed)))
    return rows




def compare_boards(native, ptx):
    """Compare paired native and PTX timing evidence on one box.

    Missing output digests are explicitly counted. Identity is the reference
    table's PTX column (docs/NVIDIA_PTX_IDENTITY.md), not this comparison.
    """
    configs = [d.get('config', {}) for d in (native, ptx)]
    identities = [c.get('artifact_identity') for c in configs]
    if not all(identities) or [i.get('code_path') for i in identities] != ['native', 'ptx']:
        raise ValueError('Require guarded native then guarded PTX board')
    if not identities[0].get('runtime_files') or identities[0].get('runtime_files') != identities[1].get('runtime_files'):
        raise ValueError('Paired boards require the same pinned common runtime environment')
    for field in ('source_commit', 'numeric_mode'):
        if identities[0].get(field) != identities[1].get(field):
            raise ValueError('Different numerical ' + field)
    for field in ('vendor', 'modes', 'families', 'lanes', 'datasets', 'rows', 'rounds', 'seed', 'infer', 'neural_shape', 'data_sha256', 'harness_sha256'):
        if configs[0].get(field) != configs[1].get(field):
            raise ValueError('Different board settings/data: ' + field)
    if configs[0].get('rounds') != 1 or not configs[0].get('data_sha256'):
        raise ValueError('Require one scored round and recorded dataset hashes')
    hardware = native.get('box', {}).get('artifact_hardware')
    if not hardware or hardware != ptx.get('box', {}).get('artifact_hardware'):
        raise ValueError('Different physical GPU/driver')
    for field in ('packages', 'python'):
        if native.get('box', {}).get(field) != ptx.get('box', {}).get(field):
            raise ValueError('Different installed environment: ' + field)
    if native.get('plan') != ptx.get('plan') or not native.get('plan'):
        raise ValueError('Different or empty race coverage')
    compared = []
    missing_hashes = []
    for rid in native['plan']:
        records = [board.get('races', {}).get(rid) for board in (native, ptx)]
        if any(not r or r.get('status') != 'done' or r.get('params_check') != 'MATCHED' for r in records):
            raise ValueError('Incomplete or failed race: ' + rid)
        for record, ident in zip(records, identities):
            receipts = record.get('worker_provenance') or []
            if not receipts or any(r.get('status') != 'verified' or r.get('artifact_identity') != ident or r.get('hardware') != hardware for r in receipts):
                raise ValueError('Missing/mismatched actual worker evidence: ' + rid)
            pinned = {str(Path(p).resolve()): h for p, h in ident['runtime_files'].items()}
            if any(not r.get('loaded_runtime_files') or any(pinned.get(x['file']) != x['sha256'] for x in r['loaded_runtime_files']) for r in receipts):
                raise ValueError('Missing/mismatched actual runtime mappings: ' + rid)
        for phase in ('cells', 'infer_cells'):
            cells = [{c['arm']: c for c in r.get(phase, []) if c.get('library') == 'mojolearn' or c.get('arm', '').startswith('ours')} for r in records]
            if cells[0].keys() != cells[1].keys():
                raise ValueError('Different measured arm coverage: ' + rid)
            for arm in cells[0]:
                a, b = cells[0][arm], cells[1][arm]
                for field in ('settings', 'params', 'shape', 'rows', 'mode'):
                    if a.get(field) != b.get(field):
                        raise ValueError('Different cell settings: ' + rid + '/' + arm + '/' + field)
                if a.get('status') != 'ok' or b.get('status') != 'ok':
                    raise ValueError('Failed cell: ' + rid + '/' + arm)
                if a.get('hash') and b.get('hash'):
                    if a['hash'] != b['hash']:
                        raise ValueError('Output digest mismatch: ' + rid + '/' + arm + '/' + phase)
                else:
                    missing_hashes.append(rid + '/' + arm + '/' + phase)
                ms = [c.get('median_ms') for c in (a, b)]
                if not all(isinstance(v, (int, float)) and v > 0 for v in ms):
                    raise ValueError('Missing timing: ' + rid + '/' + arm)
                compared.append(dict(race=rid, arm=arm, phase=phase, native_ms=ms[0], ptx_ms=ms[1], ptx_over_native=ms[1]/ms[0]))
    return dict(schema='mojolearn-paired-board-comparison/1', source_commit=identities[0]['source_commit'],
                hardware=hardware, races=len(native['plan']), comparisons=compared,
                missing_output_digests=missing_hashes)


if __name__ == '__main__':
    import argparse
    import importlib.util
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--verify')
    group.add_argument('--compare', nargs=2, metavar=('NATIVE_BOARD', 'PTX_BOARD'))
    parser.add_argument('--out')
    args = parser.parse_args()
    if args.verify:
        manifest = identity(args.verify)
        spec = importlib.util.find_spec('mojolearn_capi')
        if spec is None or spec.origin is None:
            raise SystemExit('Installed mojolearn_capi package not found')
        installed_check(manifest, Path(spec.origin).parent)
    else:
        if not args.out:
            parser.error('--compare requires --out')
        result = compare_boards(*(json.loads(Path(p).read_text()) for p in args.compare))
        Path(args.out).write_text(json.dumps(result, indent=2) + '\n')
