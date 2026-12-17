"""Inert candidate artifact checks (tools/candidate_wheel_install.py, tools/pypi_wheel_install.py).

(Lane leftovers-tools, 2026-12-09: the cases of the old release graph's Release class (candidate_gate_identity,
gate_ok, publish, the NEEDS/AFTER step graph) went with that graph; the publication order of the release that runs,
tools/release_capi.py, is tested in tools/test_release.py. The autograd artifact cases went with
tools/gate_autograd_artifacts.py, whose build list, tools/autograd_smoke.py, was deleted with the old package.)"""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

import candidate_wheel_install as C
import pypi_wheel_install as P

VERSION = '0.8.56'
COMMIT = 'a'*40
TAG = 'py3-none-manylinux_2_28_x86_64'


def wheel(tmp_path, name, *, commit=COMMIT, version=VERSION, requires=(), corrupt=False, modes=None):
    base = name.replace('-', '_')+'-'+version
    dist = base+'.dist-info'
    files = {
        dist+'/METADATA': ('Metadata-Version: 2.1\nName: '+name+'\nVersion: '+version+'\n'+
                           ''.join('Requires-Dist: '+value+'\n' for value in requires)).encode(),
        dist+'/WHEEL': ('Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: '+TAG+'\n').encode(),
        dist+'/LINUX_PAYLOAD.json': json.dumps(dict(schema='mojolearn.linux-payload.v1', version=version,
            source_commit=commit, split=dict(distribution=name), **({'release_modes': modes} if modes is not None else {}))).encode(),
        name+'/fixture.txt': b'inert package fixture, never executable',
    }
    if name == P.CORE:
        files['mojolearn/identity_columns/COMMIT'] = (commit+'\n').encode()
    output = io.StringIO()
    writer = csv.writer(output)
    for member, value in files.items():
        writer.writerow((member, 'sha256='+base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b'=').decode(), len(value)))
    writer.writerow((dist+'/RECORD', '', ''))
    files[dist+'/RECORD'] = output.getvalue().encode()
    if corrupt:
        files[name+'/fixture.txt'] += b'changed after RECORD'
    path = tmp_path/(base+'-'+TAG+'.whl')
    with zipfile.ZipFile(path, 'w') as archive:
        for member, value in files.items():
            archive.writestr(member, value)
    return path


def wheels(tmp_path, vendor='nvidia'):
    return [wheel(tmp_path, name, requires=(() if name == P.CORE else (P.CORE+'=='+VERSION,)))
            for name in P.distributions(vendor)]


def loaded(manifest):
    return {'import mojolearn': {'module_file': '/venv/lib/python3.12/site-packages/mojolearn/__init__.py'},
            **{row['distribution']: dict(version=VERSION, location='/venv/lib/python3.12/site-packages',
                direct_url=dict(url=Path(row['path']).as_uri(), archive_info=dict(hashes=dict(sha256=row['sha256']))))
               for row in manifest['files']}}


def test_candidate_requires_every_vendor_distribution_and_one_frozen_version(tmp_path):
    paths = wheels(tmp_path)
    manifest = C.build_manifest(VERSION, 'nvidia', paths, COMMIT)
    assert manifest['source'] == 'candidate' and 'all_digests_match' not in manifest
    assert C.identity(manifest)['wheels'].keys() == set(P.distributions('nvidia'))
    with pytest.raises(ValueError, match='exactly the core'):
        C.build_manifest(VERSION, 'nvidia', paths[:-1], COMMIT)
    with pytest.raises(ValueError, match='provenance'):
        C.build_manifest(VERSION, 'nvidia', paths, 'd'*40)
    with pytest.raises(ValueError, match='version'):
        C.build_manifest('0.8.57', 'nvidia', paths, COMMIT)


def test_candidate_refuses_record_tampering_and_hidden_pypi_mojolearn_dependency(tmp_path):
    corrupt = wheel(tmp_path, P.CORE, corrupt=True)
    with pytest.raises(ValueError, match='RECORD mismatch'):
        C.wheel_record(corrupt, VERSION, COMMIT)
    paths = wheels(tmp_path, 'amd')
    paths[0] = wheel(tmp_path, P.CORE, requires=('mojolearn=='+VERSION,))
    with pytest.raises(ValueError, match='unprovided'):
        C.build_manifest(VERSION, 'amd', paths, COMMIT)


def test_candidate_modes_match_and_missing_metadata_is_historical_dual(tmp_path):
    paths = wheels(tmp_path, 'amd')
    assert C.build_manifest(VERSION, 'amd', paths, COMMIT)['release_modes'] == ['fast', 'identical']
    paths[0] = wheel(tmp_path, P.CORE, modes=['identical'])
    with pytest.raises(ValueError, match='release modes differ'):
        C.build_manifest(VERSION, 'amd', paths, COMMIT)


def test_candidate_loaded_receipt_requires_exact_hash_without_claiming_pypi(tmp_path):
    manifest = C.build_manifest(VERSION, 'amd', wheels(tmp_path, 'amd'), COMMIT)
    receipt = loaded(manifest)
    assert P.refusal(manifest, receipt) is None
    receipt[P.CORE]['direct_url']['archive_info'] = {}
    assert 'exact artifact hash' in P.refusal(manifest, receipt)
    receipt = loaded(manifest)
    receipt[P.CORE]['direct_url']['archive_info']['hashes']['sha256'] = '0'*64
    assert 'hash' in P.refusal(manifest, receipt)


def test_candidate_install_passes_local_files_and_checks_interpreter_tags(tmp_path, monkeypatch):
    paths = wheels(tmp_path, 'amd')
    calls = []
    monkeypatch.setattr(C.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout=json.dumps([TAG])))
    monkeypatch.setattr(P, 'run', lambda argv, log: calls.append(argv) or 0)
    monkeypatch.setattr(P, 'loaded_receipt', lambda python, manifest: loaded(manifest))
    args = SimpleNamespace(version=VERSION, vendor='amd', wheel=paths, source_commit=COMMIT,
                           python='/fake/python', log=str(tmp_path/'install.log'), manifest=str(tmp_path/'manifest.json'))
    assert C.install(args) == 0
    assert len(calls) == 2 and all(str(path.resolve()) in command for command in calls for path in paths)
    assert not any(arg.startswith('mojolearn') and '==' in arg for command in calls for arg in command)
    assert '--no-deps' in calls[1] and '--force-reinstall' in calls[1]
    monkeypatch.setattr(C.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout=json.dumps(['cp313-cp313-win_amd64'])))
    with pytest.raises(ValueError, match='ABI/platform'):
        C.install(args)
    assert len(calls) == 2


# ---- the C library's wheels (tools/ops/capi_wheel.py pack --platform linux; lane leftovers-tools audit, 2026-12-09):
# no LINUX_PAYLOAD.json, the core wheel's mojolearn/lib/columns.json names every core library with its sha256

CAPI_TAG = 'py3-none-manylinux_2_35_x86_64'
CAPI_LIBS = {P.CORE: ('libmojolearn_core.so',),
             'mojolearn-nvidia': ('libmojolearn_core_sm_80_identical.so', 'libmojolearn_core_sm_89_identical.so',
                                  'libmojolearn_core_sm_80_fast.so'),   # no sm_89 fast (capi_wheel.py MODES_OF)
             'mojolearn-amd': ('libmojolearn_core_gfx942_identical.so', 'libmojolearn_core_gfx942_fast.so')}


def lib_bytes(name):
    return ('inert library fixture %s, never loaded' % name).encode()


def capi_wheel(tmp_path, name, *, version=VERSION, modes=('identical', 'fast'), columns_version=None,
               tamper_columns=False, drop_columns=False):
    base = name.replace('-', '_')+'-'+version
    dist = base+'.dist-info'
    requires = () if name == P.CORE else (P.CORE+'=='+version,)
    libs = [n for n in CAPI_LIBS[name] if n == 'libmojolearn_core.so' or any(n.endswith('_%s.so' % m) for m in modes)]
    files = {
        dist+'/METADATA': ('Metadata-Version: 2.1\nName: '+name+'\nVersion: '+version+'\n'+
                           ''.join('Requires-Dist: '+value+'\n' for value in requires)).encode(),
        dist+'/WHEEL': ('Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: '+CAPI_TAG+'\n').encode(),
    }
    for n in libs:
        files['mojolearn/lib/'+n] = lib_bytes(n)
    if name == P.CORE and not drop_columns:
        every = [n for names in CAPI_LIBS.values() for n in names
                 if n == 'libmojolearn_core.so' or any(n.endswith('_%s.so' % m) for m in modes)]
        rows = [dict(file=n, library=n[3:-3], numeric_mode=('fast' if n.endswith('_fast.so') else 'identical'),
                     sha256=('0'*64 if tamper_columns and n == 'libmojolearn_core.so'
                             else hashlib.sha256(lib_bytes(n)).hexdigest())) for n in every]
        files['mojolearn/lib/columns.json'] = json.dumps(dict(
            schema='mojolearn.capi-columns.v1', version=columns_version or version, platform='linux',
            columns=rows)).encode()
    output = io.StringIO()
    writer = csv.writer(output)
    for member, value in files.items():
        writer.writerow((member, 'sha256='+base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b'=').decode(), len(value)))
    writer.writerow((dist+'/RECORD', '', ''))
    files[dist+'/RECORD'] = output.getvalue().encode()
    path = tmp_path/(base+'-'+CAPI_TAG+'.whl')
    with zipfile.ZipFile(path, 'w') as archive:
        for member, value in files.items():
            archive.writestr(member, value)
    return path


def capi_wheels(tmp_path, vendor='nvidia', **kw):
    return [capi_wheel(tmp_path, name, **kw) for name in P.distributions(vendor)]


def test_capi_candidate_validates_columns_and_modes(tmp_path):
    for vendor in ('nvidia', 'amd'):
        d = tmp_path/vendor
        d.mkdir()
        manifest = C.build_manifest(VERSION, vendor, capi_wheels(d, vendor), COMMIT)
        assert manifest['layout'] == 'capi' and manifest['release_modes'] == ['fast', 'identical']
        assert manifest['source_commit'] == COMMIT and manifest['defines'] == ''
        assert {row['layout'] for row in manifest['files']} == {'capi'}
    d = tmp_path/'identical-only'
    d.mkdir()
    assert C.build_manifest(VERSION, 'amd', capi_wheels(d, 'amd', modes=('identical',)), COMMIT)['release_modes'] \
        == ['identical']


def test_capi_candidate_refuses_a_wrong_or_missing_columns_file_and_mixed_sets(tmp_path):
    with pytest.raises(ValueError, match='columns.json'):
        C.wheel_record(capi_wheel(tmp_path, P.CORE, tamper_columns=True), VERSION, COMMIT)
    (tmp_path/'v').mkdir()
    with pytest.raises(ValueError, match='columns.json'):
        C.wheel_record(capi_wheel(tmp_path/'v', P.CORE, columns_version='0.8.57'), VERSION, COMMIT)
    (tmp_path/'n').mkdir()
    with pytest.raises(ValueError, match='without mojolearn/lib/columns.json'):
        C.wheel_record(capi_wheel(tmp_path/'n', P.CORE, drop_columns=True), VERSION, COMMIT)
    # the core of one mode set beside a vendor wheel of another
    (tmp_path/'m').mkdir()
    paths = [capi_wheel(tmp_path/'m', P.CORE, modes=('identical',)), capi_wheel(tmp_path/'m', 'mojolearn-amd')]
    with pytest.raises(ValueError, match='release modes differ'):
        C.build_manifest(VERSION, 'amd', paths, COMMIT)
    # an old-package core beside a C-library vendor wheel
    (tmp_path/'x').mkdir()
    paths = [wheel(tmp_path/'x', P.CORE), capi_wheel(tmp_path/'x', 'mojolearn-amd')]
    with pytest.raises(ValueError, match='mix the old package and the C library'):
        C.build_manifest(VERSION, 'amd', paths, COMMIT)
