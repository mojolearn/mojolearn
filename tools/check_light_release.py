#!/usr/bin/env python3
"""Admit a bounded release smoke, without claiming full numerical certification."""
import argparse
from email.parser import Parser
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import zipfile

from qualify_verifier_wheel import ptx_smoke_device

JOBS = {'create-venv', 'install', 'dependencies', 'installed', 'expanded-api',
        'loaded-lm-cpu', 'loaded-lm-gpu', 'loaded-lm-cpu-gpu-compare',
        'coverage', 'models', 'extended', 'self-test'}  # 'batch' left with 5707f9b7e (extended covers it)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


#: THE SPLIT LINUX PACKAGES (bindings/mojolearn/gpu_plugins.py): wheel-name
#: prefix of each GPU plugin -> the runtime vendor its receipt must report.
_registry = Path(__file__).resolve().parents[1] / "bindings/mojolearn/gpu_plugins.py"
_spec = importlib.util.spec_from_file_location("light_gpu_packages", _registry)
_GPU_PACKAGES = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_GPU_PACKAGES)
PLUGIN_ROWS = {r['wheel_name']: r for r in _GPU_PACKAGES.distribution_rows()}
PLUGIN_VENDORS = {name: _GPU_PACKAGES.by_profile(row['profile'])
                  for name, row in PLUGIN_ROWS.items()}
#: The marker the split core carries in its .dist-info (gpu_plugins.CORE_MARKER).
CORE_MARKER = 'gpu_plugins.json'


def wheel_kind(path):
    """(platform, role, vendors a receipt may report) of one manifest wheel.

    macOS: the Metal wheel. Linux: the combined wheel (the NVIDIA smoke, as
    always); the split core `mojolearn-core` (either vendor's smoke installed it,
    with its plugin); a split plugin (only its own vendor's smoke, whose
    receipt names the plugin by name and sha256)."""
    name = path.name
    prefix = name.split('-', 1)[0]
    if prefix in PLUGIN_VENDORS:
        return 'linux', 'plugin', {PLUGIN_VENDORS[prefix]}
    if 'macosx' in name:
        return 'macos', 'wheel', {'metal'}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        markers = [n for n in names if n.endswith('.dist-info/' + _GPU_PACKAGES.PLUGIN_MARKER)]
        if markers and json.loads(archive.read(markers[0])).get('role') == 'aggregate':
            return 'linux', 'aggregate', {'cuda', 'hip'}
        split_core = any(n.endswith('.dist-info/' + CORE_MARKER) for n in names)
    return 'linux', 'wheel', ({'cuda', 'hip'} if split_core else {'cuda'})


def check_aggregate(path, report, source_commit):
    """A file-free meta wheel is admitted through its exact dependency closure.

    The smoke installed the core and plugins directly. It did not install this
    meta wheel: validate its complete metadata and state that narrower scope.
    """
    version = path.name.split('-')[1]
    dist = f'{_GPU_PACKAGES.META_WHEEL_NAME}-{version}.dist-info/'
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        allowed = {'METADATA', 'WHEEL', 'RECORD', 'LINUX_PAYLOAD.json',
                   _GPU_PACKAGES.PLUGIN_MARKER}
        require(path.name.startswith(_GPU_PACKAGES.META_WHEEL_NAME + '-') and
                len(names) == len(set(names)) and
                all(n.startswith(dist) and
                    (n[len(dist):] in allowed or n[len(dist):].startswith('licenses/'))
                    and '..' not in Path(n).parts for n in names),
                'aggregate wheel must contain metadata only')
        marker = json.loads(archive.read(dist + _GPU_PACKAGES.PLUGIN_MARKER))
        require(marker == _GPU_PACKAGES.meta_marker(version), 'aggregate marker mismatch')
        metadata = Parser().parsestr(archive.read(dist + 'METADATA').decode())
        require(metadata['Name'] == _GPU_PACKAGES.META_DISTRIBUTION and
                metadata['Version'] == version and
                sorted(metadata.get_all('Requires-Dist', [])) ==
                sorted(_GPU_PACKAGES.meta_requirements(version)),
                'aggregate dependency metadata mismatch')
        payload = json.loads(archive.read(dist + 'LINUX_PAYLOAD.json'))
        require(payload.get('source_commit') == source_commit, 'aggregate packaged source mismatch')
    core = Path(report.get('wheel', '')).name
    require(core.split('-')[:2] == [_GPU_PACKAGES.CORE_WHEEL_NAME, version] and
            re.fullmatch('[0-9a-f]{64}', report.get('wheel_sha256', '') or ''),
            'aggregate receipt needs the exact-version core')
    plugins = report.get('plugins') or []
    # Include transitive PTX: NVIDIA's dependency must also have been installed
    # by this smoke's recorded command, not merely be available from an index.
    for row in _GPU_PACKAGES.distribution_rows():
        matches = [p for p in plugins if isinstance(p, dict) and
                   Path(p.get('wheel', '')).name.split('-')[:2] ==
                   [row['wheel_name'], version]]
        require(len(matches) == 1 and
                re.fullmatch('[0-9a-f]{64}', matches[0].get('wheel_sha256', '') or ''),
                'aggregate receipt missing exact-version dependency ' + row['distribution'])


def check(directory, source_commit, platform="all"):
    platforms = {"all": {"macos", "linux"}, "macos": {"macos"}, "linux": {"linux"}}[platform]
    directory = Path(directory)
    require(re.fullmatch('[0-9a-f]{40}', source_commit), 'invalid source commit')
    manifest = json.loads((directory / 'alpha-manifest.json').read_text())
    contract = manifest.get('light_smoke', {})
    require(contract.get('source_commit') == source_commit, 'smoke source differs from frozen release source')
    receipts = contract.get('receipts', {})
    wheels = manifest.get('files', {})
    require(isinstance(wheels, dict) and len(wheels) == len(platforms), 'exactly one wheel per selected platform required')
    require(isinstance(receipts, dict) and len(receipts) == len(wheels), 'required platform smoke receipts missing')
    kinds = {}
    for wheel in wheels:
        require('/' not in wheel and (directory / wheel).is_file(), 'missing wheel ' + wheel)
        kinds[wheel] = wheel_kind(directory / wheel)
    require({k[0] for k in kinds.values()} == platforms, 'exactly one wheel per selected platform required')
    seen_vendors, seen_wheels, aggregates = set(), set(), []
    for name, expected in receipts.items():
        require(re.fullmatch(r'light-smoke-[a-z0-9-]+\.json', name), 'unsafe smoke filename')
        path = directory / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size < 2 * 1024**2,
                'missing or oversized smoke receipt')
        require(digest(path) == expected, 'smoke receipt digest mismatch')
        report = json.loads(path.read_text())
        require(report.get('status') == 'PASSED' and report.get('scope') == 'expanded',
                'installed smoke did not pass')
        require(report.get('source_commit') == source_commit, 'receipt source mismatch')
        require(report.get('release_qualified') is False, 'smoke cannot claim full release qualification')
        vendor = report.get('installed', {}).get('vendor')
        core = Path(report.get('wheel', '')).name
        plugins = {Path(p.get('wheel', '')).name: p.get('wheel_sha256')
                   for p in report.get('plugins') or [] if isinstance(p, dict)}
        # The receipt covers the one manifest wheel it installed: its core
        # wheel, or (for a split plugin) a plugin it installed beside the core.
        covered = [w for w in wheels if (kinds[w][1] == 'wheel' and w == core)
                   or (kinds[w][1] == 'plugin' and w in plugins)
                   or kinds[w][1] == 'aggregate']
        require(len(covered) == 1, 'unlisted or duplicate wheel')
        wheel = covered[0]
        require(wheel not in seen_wheels, 'unlisted or duplicate wheel')
        _, role, allowed = kinds[wheel]
        require(vendor in allowed and vendor not in seen_vendors, 'wrong or duplicate vendor')
        require(('macosx' in wheel) if vendor == 'metal' else ('manylinux' in wheel), 'vendor/platform mismatch')
        if role == 'aggregate':
            require(wheels[wheel] == digest(directory / wheel), 'wheel digest mismatch')
            check_aggregate(directory / wheel, report, source_commit)
            aggregates.append(wheel)
        elif role == 'plugin':
            require(plugins[wheel] == wheels[wheel] == digest(directory / wheel), 'wheel digest mismatch')
            # Bind every package to its exact source and installed bytes. A
            # payload also needs a smoke of the architecture it contains.
            with zipfile.ZipFile(directory / wheel) as archive:
                inventories = [n for n in archive.namelist() if n.endswith('.dist-info/LINUX_PAYLOAD.json')]
                require(len(inventories) == 1 and json.loads(archive.read(inventories[0])).get('source_commit') == source_commit,
                        'plugin packaged source mismatch')
                row = PLUGIN_ROWS[wheel.split('-', 1)[0]]
                installed = report['installed']
                arch = installed.get('gpu_arch')
                if _GPU_PACKAGES.is_ptx_arch(row, arch):
                    require(ptx_smoke_device(installed, source_commit),
                            'payload receipt loaded another GPU architecture or lacks PTX load evidence')
                    name = _GPU_PACKAGES.BUNDLED_PTX_ROOT + '/' + _GPU_PACKAGES.BASELINE_MANIFEST
                    require(name in archive.namelist(), 'PTX manifest absent from vendor wheel')
                    raw = archive.read(name)
                    require(hashlib.sha256(raw).hexdigest() == installed['ptx_selection']['manifest_sha256'],
                            'installed PTX manifest differs from vendor wheel')
                    baseline = json.loads(raw)
                    require(baseline.get('source_commit') == source_commit, 'PTX manifest source mismatch')
                    _GPU_PACKAGES.validate_baseline_manifest(baseline, installed['ptx_payload_files'])
                elif row['role'] in ('vendor', 'payload'):
                    require(arch in row['arches'] and installed.get('ptx_selection') is None,
                            'payload receipt loaded another GPU architecture')
            require(core.split('-')[:2] == [_GPU_PACKAGES.CORE_WHEEL_NAME, wheel.split('-')[1]],
                    'plugin receipt installed a core of another version')
        else:
            require(report.get('wheel_sha256') == wheels[wheel] == digest(directory / wheel), 'wheel digest mismatch')
            with zipfile.ZipFile(directory / wheel) as archive:
                require(archive.read('mojolearn/identity_columns/COMMIT').decode().strip() == source_commit,
                        'packaged source mismatch')
        jobs = report.get('jobs', [])
        require(len(jobs) == len({j['name'] for j in jobs}), 'duplicate smoke job')
        require(JOBS <= {j['name'] for j in jobs}, 'missing required smoke job')
        require(all(j.get('exit_code') in ((0, 5) if j['name'] == 'extended' else (0,)) for j in jobs),
                'failed smoke job')
        require(report.get('expanded', {}).get('scope') == 'expanded', 'missing expanded API/loaded-model proof')
        seen_vendors.add(vendor)
        seen_wheels.add(wheel)
    require(seen_wheels == set(wheels), 'incomplete artifact smoke')
    return {'status': 'PASSED_LIGHT_RELEASE', 'source_commit': source_commit,
            'wheels': wheels, 'runtime_vendors': sorted(seen_vendors),
            'aggregate_dependency_smokes': aggregates,
            'full_numerical_certification': False,
            'scope': 'Installed core/plugin smoke; file-free aggregates have validated metadata and a smoked dependency closure. Other architectures and experimental contracts are not newly certified'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--platform', choices=('all', 'macos', 'linux'), default='all')
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.source_commit, args.platform), indent=2))


if __name__ == '__main__':
    main()
