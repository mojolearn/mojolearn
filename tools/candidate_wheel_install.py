#!/usr/bin/env python3
"""Install unpublished release artifacts with explicit, non-PyPI provenance.

The orchestrator supplies every mojolearn distribution required by this vendor.
Only third-party dependencies may resolve from an index. Qualification receipts
identify the exact wheel hashes and source freeze, never merely a version.
"""
import argparse
import base64
import csv
from email.parser import BytesParser
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import zipfile

import pypi_wheel_install as published

SCHEMA = 'mojolearn-candidate-wheel-manifest/1'


def canonical(name):
    return re.sub(r'[-_.]+', '-', name).lower()


#: the C library's Linux wheels (tools/ops/capi_wheel.py): every core library in mojolearn/lib/ (its LIB_RE, Linux),
#: the columns file in the core wheel (its COLUMNS_FILE and columns_text schema)
CAPI_LIB_RE = re.compile(r'^mojolearn/lib/libmojolearn_core(?:_(sm_[0-9]+|gfx[0-9a-f]+)_(identical|fast))?\.so$')
#: a vendor's archive of PACKED SETS (tools/ops/packed_sets.py ARCHIVE_RE: every GPU set of the vendor travels in it),
#: and a front inside it (the archive's members are in sorted order: the fronts, libmojolearn_core_*, come first)
CAPI_PACK_RE = re.compile(r'^mojolearn/lib/libmojolearn_sets_(cuda|hip)\.tar\.xz$')
CAPI_FRONT_RE = re.compile(r'^libmojolearn_core_(sm_[0-9]+|gfx[0-9a-f]+)_(identical|fast)\.so$')
CAPI_COLUMNS = 'mojolearn/lib/columns.json'
CAPI_COLUMNS_SCHEMA = 'mojolearn.capi-columns.v1'


def capi_layout(wheel, names, name, version, label):
    """(modes, sha256 of the core wheel's columns.json or None) of a C-library wheel, or ValueError. The core wheel
    (mojolearn-core) ships the CPU column libmojolearn_core.so and columns.json (schema, this version, platform linux,
    the sha256 of every listed library it ships equal to its bytes); its modes are the numeric modes columns.json
    lists (the CPU column is identical). A vendor wheel ships its GPU libraries; its modes are theirs."""
    libs = [m for m in (CAPI_LIB_RE.match(n) for n in names) if m]
    if name == published.CORE:
        if CAPI_COLUMNS not in names:
            raise ValueError('C-library core wheel without %s: %s' % (CAPI_COLUMNS, label))
        raw = wheel.read(CAPI_COLUMNS)
        doc = json.loads(raw)
        if (doc.get('schema') != CAPI_COLUMNS_SCHEMA or doc.get('version') != version
                or doc.get('platform') != 'linux'):
            raise ValueError('C-library columns.json is not of %s for linux: %s' % (version, label))
        if not any(m.group(1) is None for m in libs):
            raise ValueError('C-library core wheel lacks the CPU column libmojolearn_core.so: '+label)
        shipped = {Path(n).name: n for n in names if n.startswith('mojolearn/lib/')}
        rows = doc.get('columns') or []
        for row in rows:
            if row.get('file') in shipped and \
                    hashlib.sha256(wheel.read(shipped[row['file']])).hexdigest() != row.get('sha256'):
                raise ValueError('C-library columns.json sha256 of %s is not its bytes: %s' % (row['file'], label))
        return sorted({row.get('numeric_mode') for row in rows}), hashlib.sha256(raw).hexdigest()
    modes = {m.group(2) for m in libs if m.group(1)}
    for n in names:
        if CAPI_PACK_RE.match(n):
            modes |= pack_modes(wheel, n, label)
    if not modes:
        raise ValueError('C-library vendor wheel ships no core library: '+label)
    return sorted(modes), None


def pack_modes(wheel, member, label):
    """The numeric modes of the fronts a vendor's archive of packed sets holds (tools/ops/packed_sets.py: one xz
    stream of a tar whose members are in sorted order, so the fronts libmojolearn_core_<target>_<mode>.so come before
    every unit). Read from the tar headers as the stream is decompressed, stopping at the first member that is no
    front: no library's bytes are kept and the units are never decompressed. Serial by nature: one stream."""
    import lzma
    import tarfile
    modes = set()
    try:
        with wheel.open(member) as raw, lzma.LZMAFile(raw, 'rb', format=lzma.FORMAT_XZ) as xz, \
                tarfile.open(fileobj=xz, mode='r|') as tar:
            for info in tar:
                front = CAPI_FRONT_RE.match(info.name)
                if not front:
                    break
                modes.add(front.group(2))
    except (lzma.LZMAError, EOFError, tarfile.TarError) as exc:
        raise ValueError('C-library archive %s does not read (%s): %s' % (member, exc, label))
    if not modes:
        raise ValueError('C-library archive %s holds no core library: %s' % (member, label))
    return modes


def wheel_record(path, version, source_commit):
    path = Path(path).resolve()
    if not path.is_file() or path.suffix != '.whl':
        raise ValueError('candidate wheel absent: '+str(path))
    if not re.fullmatch(r'[0-9a-f]{40}', source_commit):
        raise ValueError('candidate source commit must be a full Git SHA')
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        if len(names) != len(set(names)) or any(n.startswith('/') or '..' in Path(n).parts for n in names):
            raise ValueError('duplicate or unsafe wheel members: '+path.name)
        metadata = [n for n in names if n.endswith('.dist-info/METADATA')]
        if len(metadata) != 1:
            raise ValueError('candidate must contain exactly one distribution: '+path.name)
        prefix = metadata[0].rsplit('/', 1)[0]
        meta = BytesParser().parsebytes(wheel.read(metadata[0]))
        name = canonical(meta['Name'] or '')
        if meta['Version'] != version or not name:
            raise ValueError('candidate metadata version/name differs: '+path.name)
        filename_parts = path.name[:-4].split('-')
        if (len(filename_parts) not in (5, 6) or canonical(filename_parts[0]) != name
                or filename_parts[1] != version):
            raise ValueError('candidate filename differs from metadata: '+path.name)
        tags = BytesParser().parsebytes(wheel.read(prefix+'/WHEEL')).get_all('Tag', [])
        py, abi, platform = filename_parts[-3:]
        filename_tags = {f'{p}-{a}-{s}' for p in py.split('.') for a in abi.split('.') for s in platform.split('.')}
        if not tags or set(tags) != filename_tags:
            raise ValueError('wheel filename/ABI/platform tags differ: '+path.name)
        if prefix+'/LINUX_PAYLOAD.json' in names:
            # the old package's wheels (0.9.1 and older, and their measurement builds): the frozen payload names
            # its source commit
            payload = json.loads(wheel.read(prefix+'/LINUX_PAYLOAD.json'))
            if (payload.get('schema') != 'mojolearn.linux-payload.v1' or payload.get('version') != version
                    or payload.get('source_commit') != source_commit
                    or canonical((payload.get('split') or {}).get('distribution', '')) != name):
                raise ValueError('candidate payload/source provenance differs: '+path.name)
            modes = payload.get('release_modes', ['fast', 'identical'])
            if name == published.CORE:
                if wheel.read('mojolearn/identity_columns/COMMIT').decode().strip() != source_commit:
                    raise ValueError('core identity table belongs to another source freeze')
            candidate = payload.get('candidate')
            layout, layout_sha256 = 'old-package', hashlib.sha256(wheel.read(prefix+'/LINUX_PAYLOAD.json')).hexdigest()
        else:
            # THE C LIBRARY'S WHEELS (tools/ops/capi_wheel.py pack --platform linux; lane leftovers-tools audit,
            # 2026-12-09): no payload file; the core wheel's mojolearn/lib/columns.json names every core library of
            # the platform with its sha256. They carry no source commit: their provenance is the build's SHA256SUMS
            # and state file, checked where they are staged (tools/ops/measure_candidate.py capi_provenance).
            modes, layout_sha256 = capi_layout(wheel, names, name, version, path.name)
            candidate, layout = None, 'capi'
        if (not isinstance(modes, list) or len(modes) != len(set(modes))
                or not set(modes) <= {'fast', 'identical'} or 'identical' not in modes):
            raise ValueError('candidate release mode metadata is invalid or lacks identical')
        modes = [mode for mode in ('fast', 'identical') if mode in modes]
        record_name = prefix+'/RECORD'
        rows = list(csv.reader(io.StringIO(wheel.read(record_name).decode())))
        indexed = set()
        for row in rows:
            if len(row) != 3 or row[0] in indexed:
                raise ValueError('invalid or duplicate wheel RECORD row')
            member, digest, size = row
            indexed.add(member)
            if member == record_name:
                if digest or size:
                    raise ValueError('RECORD must not hash itself')
                continue
            data = wheel.read(member)
            actual = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
            if digest != 'sha256='+actual or size != str(len(data)):
                raise ValueError('candidate RECORD mismatch: '+member)
        if indexed != {n for n in names if not n.endswith('/')}:
            raise ValueError('unrecorded candidate wheel payload')
        return dict(distribution=name, version=version, file=path.name, path=str(path),
                    sha256=published.sha256_file(path), bytes=path.stat().st_size, tags=sorted(tags),
                    source_commit=source_commit, requires_dist=meta.get_all('Requires-Dist', []),
                    release_modes=modes, layout=layout,
                    # an old-package measurement build: local version, committed version, defines (the C library's
                    # wheels record none)
                    candidate=candidate,
                    payload_sha256=layout_sha256)


def build_manifest(version, vendor, wheels, source_commit):
    if vendor not in ('nvidia', 'amd'):
        raise ValueError('candidate qualification supports NVIDIA and AMD')
    files = [wheel_record(path, version, source_commit) for path in wheels]
    expected = set(published.distributions(vendor))
    if len(files) != len(expected) or {row['distribution'] for row in files} != expected:
        raise ValueError('supply exactly the core and all vendor artifacts: '+', '.join(sorted(expected)))
    if len({row['layout'] for row in files}) != 1:
        raise ValueError('candidate core/vendor wheels mix the old package and the C library')
    if len({tuple(row['release_modes']) for row in files}) != 1:
        raise ValueError('candidate core/vendor release modes differ; missing metadata means historical dual mode')
    for row in files:
        for requirement in row['requires_dist']:
            match = re.match(r'\s*([A-Za-z0-9_.-]+)\s*(.*)', requirement)
            if not match:
                raise ValueError('unreadable wheel dependency: '+requirement)
            dependency = canonical(match[1])
            if dependency.startswith('mojolearn'):
                # An absent same-version package must never be obtained from
                # PyPI while supposedly testing an unpublished candidate.
                spec = match[2].split(';', 1)[0].strip().strip('()').replace(' ', '')
                if dependency not in expected or spec != '=='+version:
                    raise ValueError('unprovided or unpinned mojolearn dependency: '+requirement)
    files.sort(key=lambda row: row['distribution'])
    return dict(schema=SCHEMA, source='candidate', version=version, vendor=vendor,
                source_commit=source_commit, files=files,
                release_modes=files[0]['release_modes'],
                defines=(files[0].get('candidate') or {}).get('defines', ''),
                requested=[name+'=='+version for name in sorted(expected)],
                layout=files[0]['layout'],
                validation=('wheel RECORD, metadata, tags and frozen payload provenance' if files[0]['layout'] ==
                            'old-package' else 'wheel RECORD, metadata, tags and columns.json; source commit from the '
                            'build\'s SHA256SUMS and state at staging'))


def identity(manifest):
    return dict(source='candidate', vendor=manifest['vendor'], version=manifest['version'],
                source_commit=manifest['source_commit'],
                release_modes=manifest['release_modes'],
                wheels={row['distribution']: row['sha256'] for row in manifest['files']})


def refusal(manifest, loaded):
    if manifest.get('schema') != SCHEMA or manifest.get('source') != 'candidate':
        return 'not a candidate artifact manifest'
    try:
        files = manifest['files']
        if (not re.fullmatch(r'[0-9a-f]{40}', manifest['source_commit'])
                or len(files) != len(published.distributions(manifest['vendor']))
                or {row['distribution'] for row in files} != set(published.distributions(manifest['vendor']))
                or any(row['source_commit'] != manifest['source_commit'] or row['version'] != manifest['version']
                       or row['release_modes'] != manifest['release_modes']
                       or not re.fullmatch(r'[0-9a-f]{64}', row['sha256']) for row in files)):
            return 'candidate identity/version/source records differ'
        why = published.installed_refusal(manifest, loaded)
        if why:
            return why
        for row in files:
            archive = (loaded[row['distribution']].get('direct_url') or {}).get('archive_info') or {}
            digest = archive.get('hashes', {}).get('sha256') or archive.get('hash', '').removeprefix('sha256=')
            if digest != row['sha256']:
                return 'candidate installation lacks its exact artifact hash: '+row['distribution']
    except (KeyError, TypeError, ValueError):
        return 'incomplete candidate artifact manifest'
    return None


def install(args):
    manifest = build_manifest(args.version, args.vendor, args.wheel, args.source_commit)
    supported = subprocess.run([args.python, '-c',
        'import json; from pip._vendor.packaging.tags import sys_tags; print(json.dumps([str(t) for t in sys_tags()]))'],
        capture_output=True, text=True, check=True)
    tags = set(json.loads(supported.stdout))
    if any(not tags.intersection(row['tags']) for row in manifest['files']):
        raise ValueError('candidate wheel ABI/platform is incompatible with the qualification interpreter')
    paths = [row['path'] for row in manifest['files']]
    pip = [args.python, '-m', 'pip', 'install', '--no-input', '--disable-pip-version-check']
    if published.run(pip+paths, args.log) or published.run(pip+['--force-reinstall', '--no-deps']+paths, args.log):
        raise RuntimeError('candidate wheel installation failed; see '+args.log)
    # Retain the actual bytes identity again after pip opened the files.
    if any(published.sha256_file(row['path']) != row['sha256'] for row in manifest['files']):
        raise RuntimeError('candidate artifact changed during installation')
    manifest['installed_into'] = args.python
    manifest['loaded'] = published.loaded_receipt(args.python, manifest)
    published._write(args.manifest, manifest)
    why = refusal(manifest, manifest['loaded'])
    if why:
        raise RuntimeError(why)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('version', 'vendor', 'python', 'source-commit', 'manifest', 'log'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--wheel', action='append', required=True)
    return install(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
