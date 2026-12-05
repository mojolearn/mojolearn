"""Synthetic file-proof tests; these do not qualify native execution or compilation."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

import release_host_composition as hc

ROOT = Path(__file__).resolve().parents[1]
COMPILER = 'a' * 64
COMMIT = 'b' * 40
#: the merged host files and the identical device files the real plan ships
HOST_FILES = hc.host_files()
sys.path.insert(0, str(ROOT / 'tools'))
import merged_bindings  # noqa: E402
DEVICE_FILES = sorted(stem + '.so' for stem, _c, _m in merged_bindings.plan('identical', 'linux', True))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')
    return path


_DEFAULT_FORMAT = object()


def build(root, vendor, arch, body, source, rootdir=None, linux_cpu='x86-64-v3', code_format=_DEFAULT_FORMAT,
          modes=('identical',)):
    leg = vendor + '/' + arch
    setdir = root / 'sets' / leg
    hosts = {f: setdir / 'host' / f for f in HOST_FILES}
    (setdir / 'host').mkdir(parents=True)
    for f, host in hosts.items():
        host.write_bytes(body + b'-' + f.encode())
    (setdir / 'identical').mkdir()
    gpus = [setdir / 'identical' / f for f in DEVICE_FILES]
    if 'fast' in modes:
        # an identical+fast build's fast device files sit at the set root (one host set for both modes)
        gpus += [setdir / f for f in DEVICE_FILES]
    for gpu in gpus:
        gpu.write_bytes(b'device-' + leg.encode() + b'-' + gpu.name.encode())
    library = setdir / '.libs/libRuntime.so'
    library.parent.mkdir()
    library.write_bytes(b'runtime')
    names = sorted(hc.expected_names())
    index = {'format': 1, 'files': hc.host_plan()}
    write(setdir / 'host' / hc.INDEX, index)
    (setdir / 'readback.txt').write_text(''.join(f'host {name} cpu\n' for name in names))
    inventory = [[name, hc.file_sha(source / name)] for name in ['sample.mojo', *hc.HOST_FORMAT_SOURCES]]
    write(root / 'source-inventory.json', inventory)
    flags = dict(compile_jobs='2', gpu_archs=None, linux_cpu='x86-64-v3', numeric_mode='identical', package_byte_lm='1', target_column='cpu')
    identities = {'linux-64/host/-/host/' + name: dict(schema='mojolearn.binding-identity.v2',
        name=name, target='linux-64', vendor='host', tier='host', arch='', flags=flags,
        toolchain={'packages': ['mojo-fixture']}, builders={'builder': 'c' * 64}, image={'cpu': 'fixture'},
        closure={'digest': 'd' * 64, 'scope': 'fixture'}) for name in names}
    capture = dict(schema=hc.CAPTURE_SCHEMA, phase='before-build', source_commit=COMMIT,
        vendor=vendor, arch=arch, compiler_sha256=COMPILER, binding_identities=identities,
        source_inventory_sha256=hc.file_sha(root / 'source-inventory.json'), source_inventory_digest=hc.digest(inventory),
        installed_packages=['mojo-fixture'], toolchain={'packages': ['mojo-fixture']})
    write(root / 'compile-inputs.json', capture)
    manifest = dict(binding_layout='merged', extensions=[dict(path='host/' + f,
        sha256=hc.file_sha(host), needed=['libRuntime.so'], runpath='$ORIGIN/../.libs') for f, host in hosts.items()],
        staged_libs=[dict(name=library.name, sha256=hc.file_sha(library))])
    write(setdir / 'manifest.json', manifest)
    cache_keys = {}
    for i, f in enumerate(HOST_FILES):
        key = dict(schema='mojolearn-bincache-v1', script='bindings/merged_build.sh',
            args=['host', '--group', f[:-3]] + (['--rootdir', rootdir] if rootdir else []),
            target_column='cpu', numeric_mode='identical', device_arch='none', gpu_archs='',
            build_env={'MOJOLEARN_TARGET_COLUMN': 'cpu', 'MOJOLEARN_COMPILE_JOBS': '2',
                       'MOJOLEARN_LINUX_CPU': linux_cpu})
        # code_format: the pre-closure-v2 per-leg value by default; None = the
        # key does not carry it (closure-v2); a callable picks per host file.
        fmt = (('ptx' if arch == 'sm_80' else 'native') if code_format is _DEFAULT_FORMAT
               else code_format(i, f) if callable(code_format) else code_format)
        if fmt is not None:
            key['build_env']['MOJOLEARN_CUDA_CODE_FORMAT'] = fmt
        cache_keys[f] = hc.digest(key)
        write(root / 'bincache/keys' / (cache_keys[f] + '.json'), key)
    prefix = 'mojolearn/' + leg + '/'
    proof = dict(schema=hc.BUILD_SCHEMA, action='build', complete=True, build_exit=0, source_commit=COMMIT,
        binding_layout='merged', release_modes=sorted(modes), compile_inputs_sha256=hc.file_sha(root / 'compile-inputs.json'),
        host_extension={prefix + 'host/' + f: hc.file_sha(host) for f, host in hosts.items()},
        extensions={prefix + str(gpu.relative_to(setdir)): hc.file_sha(gpu) for gpu in gpus},
        merged_indexes={prefix + 'host/' + hc.INDEX: dict(sha256=hc.file_sha(setdir / 'host' / hc.INDEX), files=index['files'])},
        source_inventory=inventory, source_sha256=hashlib.sha256(json.dumps(inventory, separators=(',', ':')).encode()).hexdigest(),
        set_manifests={prefix + 'manifest.json': hc.file_sha(setdir / 'manifest.json')},
        bincache={prefix + 'host/' + f: dict(key=cache_keys[f], compiled_from_commit=COMMIT,
            outcome='miss+built-uploaded', unstaged_sha256='e' * 64) for f in HOST_FILES})
    write(root / 'build-provenance.json', proof)
    return root


@pytest.fixture
def fixture(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'sample.mojo').write_text('fixture source\n')
    for name in hc.HOST_FORMAT_SOURCES:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# fixed host compiler fixture\n')
    builds = [build(tmp_path / str(i), v, a, b'host-' + a.encode(), source)
              for i, (v, a) in enumerate((('cuda', 'sm_89'), ('cuda', 'sm_80'), ('hip', 'gfx942')))]
    return source, builds


def replace_witness(doc, index, name, change):
    value = hc.decoded(doc['sources'][index][name])
    change(value)
    text = json.dumps(value, sort_keys=True, indent=2) + '\n'
    record = {'utf8': text, 'sha256': hashlib.sha256(text.encode()).hexdigest()}
    doc['sources'][index][name] = record
    return value, record


def test_selects_one_exact_retained_host_preserving_original_variants(fixture, tmp_path):
    source, builds = fixture
    original = {str(p): hc.file_sha(p) for root in builds for p in root.rglob('*') if p.is_file()}
    out = tmp_path / 'assembly'
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, out, source)
    sets = {s['leg']: out / 'sets' / s['leg'] for s in doc['sources']}
    report = hc.validate_assembly(doc, sets, [b / 'build-provenance.json' for b in builds], source)
    assert report['selected_leg'] == 'cuda/sm_89'
    assert len({json.dumps(v['host_sha256'], sort_keys=True) for v in report['variants']}) == 3
    assert all(set(v['host_sha256']) == set(HOST_FILES) for v in report['variants'])
    assert all(hc.file_sha(Path(p)) == h for p, h in original.items())
    for f in HOST_FILES:
        assert len({hc.file_sha(s / 'host' / f) for s in sets.values()}) == 1
    assert all((s / 'manifest.json').read_bytes() == (builds[i] / 'sets' / leg / 'manifest.json').read_bytes()
               for i, (leg, s) in enumerate(sets.items()))
    with pytest.raises(ValueError, match='destination already exists'):
        hc.prepare(builds, 'cuda/sm_89', COMPILER, out, source)


@pytest.mark.parametrize('name,change,reason', [
    ('proof', lambda d: d.update(build_exit=1), 'Incomplete'),
    ('proof', lambda d: d.update(build_exit=False), 'Incomplete'),
    ('capture', lambda d: d.update(compiler_sha256='f' * 64), 'Capture|compiler'),
    ('capture', lambda d: d['binding_identities'].pop(next(iter(d['binding_identities']))), 'Capture|identities'),
    ('index', lambda d: d['files'][HOST_FILES[0]].pop(), 'index'),
    ('index', lambda d: d['files'][HOST_FILES[1]].append(d['files'][HOST_FILES[0]].pop()), 'index'),
    ('host_cache_key', lambda d: d[HOST_FILES[-1]]['build_env'].update(MOJOLEARN_COMPILE_JOBS='8'), 'cache witness|flags'),
    ('host_cache_key', lambda d: d[HOST_FILES[0]].update(args=['host']), 'cache witness'),
    ('manifest', lambda d: d['staged_libs'][0].update(sha256='f' * 64), 'manifest'),
])
def test_mutated_raw_producer_inputs_cannot_be_admitted(fixture, name, change, reason):
    source, builds = fixture
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, source_root=source)
    replace_witness(doc, 1, name, change)
    with pytest.raises(ValueError, match=reason):
        hc.validate_document(doc)


def test_even_consistently_rehashed_changed_compiler_is_refused(fixture):
    source, builds = fixture
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, source_root=source)
    _, record = replace_witness(doc, 1, 'capture', lambda d: d.update(compiler_sha256='f' * 64))
    replace_witness(doc, 1, 'proof', lambda d: d.update(compile_inputs_sha256=record['sha256']))
    with pytest.raises(ValueError, match='declared compiler'):
        hc.validate_document(doc)


def test_even_consistently_rehashed_changed_host_flags_are_refused(fixture):
    source, builds = fixture
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, source_root=source)
    keys, _ = replace_witness(doc, 1, 'host_cache_key',
                              lambda d: d[HOST_FILES[0]]['build_env'].update(MOJOLEARN_MOJO_BUILD_FLAGS='--unsafe'))
    replace_witness(doc, 1, 'proof', lambda d: d['bincache']['mojolearn/cuda/sm_80/host/' + HOST_FILES[0]].update(
        key=hc.digest(keys[HOST_FILES[0]])))
    with pytest.raises(ValueError, match='contract differs'):
        hc.validate_document(doc)


@pytest.mark.parametrize('target', ['selected', 'library', 'manifest', 'device', 'index', 'source'])
def test_packing_rechecks_actual_bytes(fixture, tmp_path, target):
    source, builds = fixture
    out = tmp_path / 'assembly'
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, out, source)
    sets = {s['leg']: out / 'sets' / s['leg'] for s in doc['sources']}
    first = sets['cuda/sm_89']
    paths = dict(selected=first / 'host' / HOST_FILES[-1], library=first / '.libs/libRuntime.so',
        manifest=first / 'manifest.json', device=first / 'identical' / DEVICE_FILES[-1],
        index=first / 'host' / hc.INDEX, source=source / 'sample.mojo')
    paths[target].write_bytes(paths[target].read_bytes() + b'changed')
    with pytest.raises(ValueError):
        hc.validate_assembly(doc, sets, [b / 'build-provenance.json' for b in builds], source)


def test_missing_original_bytes_and_wrong_declared_compiler_stop_before_copy(fixture, tmp_path):
    source, builds = fixture
    with pytest.raises(ValueError, match='declared compiler'):
        hc.prepare(builds, 'cuda/sm_89', 'f' * 64, tmp_path / 'bad-compiler', source)
    (builds[1] / 'sets/cuda/sm_80/host' / HOST_FILES[-1]).write_bytes(b'wrong')
    with pytest.raises(ValueError, match='original host bytes'):
        hc.prepare(builds, 'cuda/sm_89', COMPILER, tmp_path / 'bad-host', source)
    assert not (tmp_path / 'bad-compiler').exists() and not (tmp_path / 'bad-host').exists()


def test_unknown_selection_missing_proof_and_witness_hash_tampering_fail(fixture, tmp_path):
    source, builds = fixture
    with pytest.raises(ValueError, match='absent'):
        hc.prepare(builds, 'cuda/sm_90', COMPILER, source_root=source)
    out = tmp_path / 'assembly'
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, out, source)
    sets = {s['leg']: out / 'sets' / s['leg'] for s in doc['sources']}
    with pytest.raises(ValueError, match='Pack proofs'):
        hc.validate_assembly(doc, sets, [builds[0] / 'build-provenance.json'], source)
    doc['sources'][0]['capture']['utf8'] += ' '
    with pytest.raises(ValueError, match='witness hash'):
        hc.validate_document(doc)


def load_packer():
    spec = importlib.util.spec_from_file_location('host_composition_packer', ROOT / 'bindings/linux/pack_wheel.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pack_requires_receipt_and_attributes_only_the_selected_host(fixture, tmp_path, monkeypatch):
    source, builds = fixture
    version_file = source / 'bindings/mojolearn/_version.py'
    version_file.parent.mkdir(parents=True)
    version_file.write_text('__version__ = "0.8.57"\n')
    monkeypatch.setenv('MOJOLEARN_RELEASE_MODES', 'identical')
    out = tmp_path / 'assembly'
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, out, source)
    pw = load_packer()
    sets = []
    for row in doc['sources']:
        vendor, arch = row['leg'].split('/')
        root = out / 'sets' / row['leg']
        sets.append(pw.SetDir(vendor, arch,
            {row['leg'] + '/identical/' + f: root / 'identical' / f for f in DEVICE_FILES},
            {'libRuntime.so': root / '.libs/libRuntime.so'}, hc.decoded(row['manifest']),
            {name: root / 'host' / f for f, names in hc.host_plan().items() for name in names},
            None, 'merged', {'host/' + hc.INDEX: root / 'host' / hc.INDEX}))
    proofs = [b / 'build-provenance.json' for b in builds]
    options = dict(source_root=source, required={tuple(s['leg'].split('/')) for s in doc['sources']},
                   profile=pw.RELEASE_SPLIT_PROFILE)
    with pytest.raises(SystemExit, match='explicit validated host composition'):
        pw.release_inventory(sets, proofs, '0.8.57', **options)
    inventory = pw.release_inventory(sets, proofs, '0.8.57',
        host_composition=out / 'host-composition.json', **options)
    assert inventory['host_composition']['selected_leg'] == 'cuda/sm_89'
    assert len(inventory['host_composition']['variants']) == 3
    for row in inventory['host_native'].values():
        assert row['built_by'] == ['cuda/sm_89']
        assert row['reused_in'] == ['cuda/sm_80', 'hip/gfx942']
        assert row['origin'] == 'retained-host-composition'
    doc['selected_sha256'] = 'f' * 64
    write(out / 'host-composition.json', doc)
    with pytest.raises(SystemExit, match='Invalid retained host composition'):
        pw.release_inventory(sets, proofs, '0.8.57', host_composition=out / 'host-composition.json', **options)


def test_new_pack_tool_reads_shipped_source_from_explicit_frozen_checkout(tmp_path, monkeypatch):
    # Existing packaging fixtures hold inert bytes; this executes no product
    # import, Mojo operation, publication or native qualification gate.
    spec = importlib.util.spec_from_file_location('host_composition_pack_fixtures', ROOT / 'bindings/linux/test_split_wheels.py')
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    pw = fixtures.pw
    set_dirs = fixtures.make_sets(tmp_path / 'inputs', sets=fixtures.NATIVE_SETS)
    monkeypatch.setattr(pw, 'REPO', tmp_path / 'not-the-package-source')
    monkeypatch.setattr(pw, 'PY_DIR', tmp_path / 'not-the-package-python')
    monkeypatch.setattr(pw, 'PKG', tmp_path / 'not-the-package')
    assert pw.main([arg for directory in set_dirs for arg in ('--set', directory)] +
        ['--source-root', str(ROOT), '--profile', 'generic', '--out', str(tmp_path / 'wheel')], _gates=False) == 0
    wheel = next((tmp_path / 'wheel').glob('*.whl'))
    import zipfile
    with zipfile.ZipFile(wheel) as archive:
        assert archive.read('mojolearn/_version.py') == (ROOT / 'bindings/mojolearn/_version.py').read_bytes()


def test_unknown_host_format_scope_cannot_exempt_a_flag_difference(fixture):
    source, builds = fixture
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, source_root=source)
    doc.pop('host_format_scope')
    with pytest.raises(ValueError, match='scope witness'):
        hc.validate_document(doc)


def _text_witness(text):
    return {'utf8':text,'sha256':hashlib.sha256(text.encode()).hexdigest()}


def test_restored_shard_requires_successful_matching_original_compilation(tmp_path):
    source_dir=tmp_path/'source'; source_dir.mkdir(); (source_dir/'sample.mojo').write_text('source\n')
    for rel in hc.HOST_FORMAT_SOURCES:
        path=source_dir/rel; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('source\n')
    directory=build(tmp_path/'build', 'hip','gfx942',b'host',source_dir)
    source,_=hc.inspect_build(directory)
    proof=hc.decoded(source['proof']); keys=hc.decoded(source['host_cache_key'])
    origins={}
    for filename,key in keys.items():
        cache=proof['bincache']['mojolearn/hip/gfx942/host/'+filename]
        cache['outcome']='hot-hit'
        outcome='miss+built-not-uploaded:no-slot'
        origins[filename]=dict(
            shard=_text_witness('host:merged_build.sh:'+filename[:-3]+'\tok\t'+outcome+'\t1.0\t'+cache['key']+'\n'),
            key=_text_witness(json.dumps(key)),
            provenance=_text_witness('date\tbindings/merged_build.sh\t'+outcome+'\t'+cache['key']+'\t1.0\tpython/mojolearn/host/'+filename+'='+cache['unstaged_sha256']+'\n'),
            archive=_text_witness(cache['key']+'\t'+'a'*64+'\n'),
            assembly_archive=_text_witness(cache['key']+'\t'+'a'*64+'\n'))
    source['proof']=_text_witness(json.dumps(proof)); source['host_shard_origins']=origins
    hc._record(source,COMPILER)
    filename=next(iter(origins))
    for field in ('shard','key','provenance','archive','assembly_archive'):
        bad=copy.deepcopy(source)
        bad['host_shard_origins'][filename][field]=_text_witness('{}' if field=='key' else 'not-the-compiled-group\n')
        with pytest.raises((ValueError, KeyError), match='shard|Shard|Assembly|compiler'):
            hc._record(bad,COMPILER)
    bad=copy.deepcopy(source);bad.pop('host_shard_origins')
    with pytest.raises(ValueError,match='receipt'):
        hc._record(bad,COMPILER)


# ---------------------------------------------------------------- the 0.8.63 fixed root
def _source(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'sample.mojo').write_text('fixture source\n')
    for name in hc.HOST_FORMAT_SOURCES:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# fixed host compiler fixture\n')
    return source


LEGS = (('cuda', 'sm_89'), ('hip', 'gfx942'), ('cuda', 'sm_80'))


def test_fixed_generated_root_directory_is_an_accepted_host_invocation(tmp_path):
    source = _source(tmp_path)
    builds = [build(tmp_path / str(i), v, a, b'host-' + a.encode(), source, rootdir='/tmp/mojolearn-merged-roots/host')
              for i, (v, a) in enumerate(LEGS)]
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, None, source)
    assert doc['selected_leg'] == 'cuda/sm_89'


def test_a_different_generated_root_directory_is_a_different_contract(tmp_path):
    source = _source(tmp_path)
    builds = [build(tmp_path / str(i), v, a, b'host-' + a.encode(), source,
                    rootdir='/tmp/roots-' + (a if a == 'sm_80' else 'x'))
              for i, (v, a) in enumerate(LEGS)]
    with pytest.raises(ValueError, match='contract differs'):
        hc.prepare(builds, 'cuda/sm_89', COMPILER, None, source)


def test_a_relative_or_extra_argument_is_not_a_host_invocation(tmp_path):
    source = _source(tmp_path)
    builds = [build(tmp_path / str(i), v, a, b'host-' + a.encode(), source, rootdir='relative/root')
              for i, (v, a) in enumerate(LEGS)]
    with pytest.raises(ValueError, match='Cache witness'):
        hc.prepare(builds, 'cuda/sm_89', COMPILER, None, source)


# ---------------------------------------------------------------- release.py's linux-wait composition
class _Leg:
    """The fields of release.Leg compose_host_mismatch reads."""
    def __init__(self, base, vendor, arch):
        self.name, self.vendor, self.arch = f'{vendor}-{arch}', vendor, arch
        self.release_build = base / self.name / 'release-build'


def _release_legs(tmp_path, legs=LEGS, **kw):
    source = _source(tmp_path)
    out = []
    for vendor, arch in legs:
        leg = _Leg(tmp_path / 'legs', vendor, arch)
        body = b'host-owner' if arch != 'sm_80' else b'host-other-cpu'
        build(leg.release_build / 'build', vendor, arch, body, source,
              rootdir='/tmp/mojolearn-merged-roots/host', **(kw if arch == 'sm_80' else {}))
        out.append(leg)
    return source, out


def _release():
    sys.path.insert(0, str(ROOT / 'tools'))
    import release
    return release


def test_linux_wait_composes_a_host_mismatch_from_the_owner_leg(tmp_path):
    release = _release()
    source, legs = _release_legs(tmp_path)
    mismatch = release.host_digest_mismatches(legs)
    assert set(mismatch) == set(HOST_FILES)
    rec = release.compose_host_mismatch(legs, mismatch, source, tmp_path / 'comp')
    assert rec['owner'] == 'cuda-sm_89' and rec['selected_leg'] == 'cuda/sm_89'
    owner = legs[0].release_build / 'build/sets/cuda/sm_89/host'
    for f, row in rec['taken'].items():
        assert row['from_leg'] == 'cuda-sm_89' and row['sha256'] == hc.file_sha(owner / f)
        for vendor, arch in LEGS:
            assert hc.file_sha(tmp_path / 'comp/sets' / vendor / arch / 'host' / f) == row['sha256']
    assert hc.file_sha(Path(rec['receipt'])) == rec['receipt_sha256']
    # a rerun keeps the retained composition when it is still the same one
    again = release.compose_host_mismatch(legs, mismatch, source, tmp_path / 'comp')
    assert again['receipt_sha256'] == rec['receipt_sha256']
    # a device binding changed after composing is refused, never re-composed
    device = tmp_path / 'comp/sets/hip/gfx942/identical' / DEVICE_FILES[0]
    device.write_bytes(b'tampered')
    with pytest.raises(release.StepFailed, match='Device artifact changed'):
        release.compose_host_mismatch(legs, mismatch, source, tmp_path / 'comp')


def test_linux_wait_refuses_without_the_owner_leg(tmp_path):
    release = _release()
    source, legs = _release_legs(tmp_path, legs=(('hip', 'gfx942'), ('cuda', 'sm_80')))
    with pytest.raises(release.StepFailed, match='host owner leg cuda-sm_89'):
        release.compose_host_mismatch(legs, release.host_digest_mismatches(legs), source, tmp_path / 'comp')
    assert not (tmp_path / 'comp').exists()


def test_linux_wait_refuses_a_mismatch_whose_recorded_flags_differ(tmp_path):
    release = _release()
    source, legs = _release_legs(tmp_path, linux_cpu='x86-64-v4')
    with pytest.raises(release.StepFailed, match='refused'):
        release.compose_host_mismatch(legs, release.host_digest_mismatches(legs), source, tmp_path / 'comp')
    assert not (tmp_path / 'comp').exists()


def test_linux_wait_refuses_a_non_host_or_missing_file(tmp_path):
    release = _release()
    source, legs = _release_legs(tmp_path)
    mismatch = release.host_digest_mismatches(legs)
    with pytest.raises(release.StepFailed, match='not planned merged host'):
        release.compose_host_mismatch(legs, dict(mismatch, **{'_stray.so': {'cuda-sm_89': 'a'}}), source, tmp_path / 'c1')
    first = HOST_FILES[0]
    short = dict(mismatch, **{first: {k: v for k, v in mismatch[first].items() if k != 'cuda-sm_80'}})
    with pytest.raises(release.StepFailed, match='missing on a leg'):
        release.compose_host_mismatch(legs, short, source, tmp_path / 'c2')


# ---------------------------------------------------------------- release.py's linux-assemble with a composition
def _assembly_release(tmp_path, monkeypatch, owner):
    release = _release()
    class Assembly(release.Release):
        rel = dry = None   # plain attributes in place of the release-state properties
    r = object.__new__(Assembly)
    r.dry, r.rel, r.said = True, tmp_path / 'rel', []
    r.say = r.said.append
    r.host_composition = lambda: dict(owner=owner, receipt=str(tmp_path / 'host-composition.json'),
                                      receipt_sha256='a' * 64, sets=str(tmp_path / 'comp/sets'))
    r.assembly_needed = lambda: True
    r.assembled_ok = lambda: False
    r.admitted_legs = lambda: {}
    r.plan = lambda: dict(previous=dict(version='0.8.64'), legs=[])
    monkeypatch.setattr(release, 'linux_legs', lambda ctx: [])
    monkeypatch.setattr(release.release_reuse, 'plan_rows', lambda plan, platform, action: ['b'] * 3)
    return release, r


def test_a_reuse_assembly_ships_the_retained_host_composition_owners_host_bindings(tmp_path, monkeypatch):
    # 0.8.65: linux-assemble refused a retained host composition in a reuse assembly; it now ships the
    # owner's host bindings in every assembled set and names the composition (dry run: nothing is copied).
    owner = _release().host_owner_leg()
    release, r = _assembly_release(tmp_path, monkeypatch, owner)
    result = r.step_linux_assemble()
    assert result.startswith('would take 3 binding(s)')
    assert f'with the host bindings of {owner} (retained host composition)' in result
    assert any(owner + ' ships its host bindings in every assembled set' in line for line in r.said)


def test_a_reuse_assembly_refuses_a_composition_from_another_leg(tmp_path, monkeypatch):
    release, r = _assembly_release(tmp_path, monkeypatch, 'hip-gfx90a')
    with pytest.raises(release.StepFailed, match='not the host owner leg'):
        r.step_linux_assemble()


# ---------------------------------------------------------------- 0.8.66: closure-v2 host keys
# tools/bincache.py NON_BUILD_ENV_V2 removed MOJOLEARN_CUDA_CODE_FORMAT from every
# host key; the host builder never reads it, so the contract must not need it.
def _format_builds(tmp_path, code_format):
    source = _source(tmp_path)
    builds = [build(tmp_path / str(i), v, a, b'host-' + a.encode(), source, code_format=code_format)
              for i, (v, a) in enumerate(LEGS)]
    return source, builds


def test_host_witnesses_all_carrying_native_compose(tmp_path):
    source, builds = _format_builds(tmp_path, 'native')
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, None, source)
    assert {v['inherited_cuda_code_format'] for v in doc['variants']} == {'native'}
    hc.validate_document(doc)


def test_host_witnesses_without_the_format_compose(tmp_path):
    source, builds = _format_builds(tmp_path, None)
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, None, source)
    assert {v['inherited_cuda_code_format'] for v in doc['variants']} == {None}
    assert doc['selected_leg'] == 'cuda/sm_89'


def test_mixed_native_and_absent_host_witnesses_compose(tmp_path):
    source, builds = _format_builds(tmp_path, lambda i, f: 'native' if i % 2 else None)
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, None, source)
    assert {v['inherited_cuda_code_format'] for v in doc['variants']} == {'native'}


@pytest.mark.parametrize('code_format', [lambda i, f: 'ptx' if i == 0 else 'native',
                                         lambda i, f: 'ptx' if i == 0 else (None if i == 1 else 'native'),
                                         'cubin', ''])
def test_mixed_or_unknown_carried_formats_still_refuse(tmp_path, code_format):
    source, builds = _format_builds(tmp_path, code_format)
    with pytest.raises(ValueError, match='Unknown or mixed inherited CUDA code format'):
        hc.prepare(builds, 'cuda/sm_89', COMPILER, None, source)


def test_absent_format_does_not_relax_other_host_flags(tmp_path):
    source = _source(tmp_path)
    builds = [build(tmp_path / str(i), v, a, b'host-' + a.encode(), source, code_format=None,
                    linux_cpu='x86-64-v4' if a == 'sm_80' else 'x86-64-v3')
              for i, (v, a) in enumerate(LEGS)]
    with pytest.raises(ValueError, match='flags differ'):
        hc.prepare(builds, 'cuda/sm_89', COMPILER, None, source)


def test_a_bincache_hit_from_an_earlier_commit_is_a_witnessed_host(tmp_path):
    """A 'hit' (the bincache reusing an unchanged closure compiled from an earlier commit) composes: the key
    equality proves the closure; the bytes are that commit's upload (2026-11-13, series_host on ba08dac006)."""
    source_dir=tmp_path/'source'; source_dir.mkdir(); (source_dir/'sample.mojo').write_text('source\n')
    for rel in hc.HOST_FORMAT_SOURCES:
        path=source_dir/rel; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('source\n')
    directory=build(tmp_path/'build', 'hip','gfx942',b'host',source_dir)
    source,_=hc.inspect_build(directory)
    proof=hc.decoded(source['proof']); keys=hc.decoded(source['host_cache_key'])
    filename=next(iter(keys))
    cache=proof['bincache']['mojolearn/hip/gfx942/host/'+filename]
    cache['outcome']='hit'; cache['compiled_from_commit']='f'*40
    source['proof']=_text_witness(json.dumps(proof))
    hc._record(source,COMPILER)
    bad=copy.deepcopy(source); p2=hc.decoded(bad['proof']); p2['bincache']['mojolearn/hip/gfx942/host/'+filename]['outcome']='miss+built-not-uploaded:no-slot'
    bad['proof']=_text_witness(json.dumps(p2))
    with pytest.raises(ValueError, match='Missing original successful host compiler/cache witness'):
        hc._record(bad,COMPILER)


# ---------------------------------------------------------------- 2026-11-28: a leg that borrows its host groups
# tools/release_github_build.py --host-groups-from: cuda-sm_80 compiles no host group of its own; its assemble job
# restores the owner leg's archive, so inspect_build(root, lenders) binds the hot hit to a lender leg's shard.
ARCHIVE_A, ARCHIVE_B = 'a' * 64, 'c' * 64
BORROWER = 2   # LEGS[2] is cuda/sm_80


def _lend_shard(gha, filename, key_text, cache_key, archive):
    """One lender shard that compiled the host group `filename`, with the receipts validate_shard_origin reads."""
    shard = gha / 'shards' / 'host-0'
    outcome = 'miss+built-uploaded'
    (shard / 'bincache/keys').mkdir(parents=True)
    (shard / 'shard.tsv').write_text(f'host:merged_build.sh:{filename[:-3]}\tok\t{outcome}\t1.0\t{cache_key}\n')
    (shard / 'bincache/keys' / (cache_key + '.json')).write_text(key_text)
    (shard / 'bincache/provenance.tsv').write_text(f'date\tbindings/merged_build.sh\t{outcome}\t{cache_key}\t1.0\t'
                                                    f'bindings/mojolearn/host/{filename}=' + 'e' * 64 + '\n')
    (shard / 'hot_sha256.tsv').write_text(f'{cache_key}\t{archive}\n')
    return shard


def _borrowing(tmp_path, lent, restored):
    """Three legs (LEGS) with GHA receipts beside each build; cuda/sm_80 hot-hits HOST_FILES[0] and compiled no
    host shard. `lent` = {leg index: archive hash} of the legs whose shard compiled that group; `restored` = the
    archive hash in sm_80's assemble/hot_sha256.tsv row for its key (None: no row)."""
    source = _source(tmp_path)
    builds = [build(tmp_path / str(i), v, a, b'host-' + a.encode(), source, code_format=None)
              for i, (v, a) in enumerate(LEGS)]
    filename = HOST_FILES[0]
    path = builds[BORROWER] / 'build-provenance.json'
    proof = json.loads(path.read_text())
    cache = proof['bincache']['mojolearn/cuda/sm_80/host/' + filename]
    cache['outcome'] = 'hot-hit'
    write(path, proof)
    key_text = (builds[BORROWER] / 'bincache/keys' / (cache['key'] + '.json')).read_text()
    shards = {}
    for i, root in enumerate(builds):
        gha = root / 'GHA'
        (gha / 'assemble').mkdir(parents=True)
        (gha / 'shards').mkdir()
        rows = f"{cache['key']}\t{restored}\n" if i == BORROWER and restored else ''
        (gha / 'assemble/hot_sha256.tsv').write_text(rows)
        if i in lent:
            shards[i] = _lend_shard(gha, filename, key_text, cache['key'], lent[i])
    # the borrower's own shards compiled only device groups
    other = builds[BORROWER] / 'GHA/shards/device-0'
    other.mkdir()
    (other / 'shard.tsv').write_text(f"identical:merged_build.sh:device\tok\tmiss+built-uploaded\t1.0\t{'f' * 64}\n")
    return source, builds, filename, shards


def _origin(doc, filename):
    sm80 = next(s for s in doc['sources'] if s['leg'] == 'cuda/sm_80')
    assert set(sm80['host_shard_origins']) == {filename}
    return sm80['host_shard_origins'][filename]


def test_a_borrowing_leg_takes_its_host_origin_from_the_one_lender_that_compiled_it(tmp_path):
    # Before 4f4aed78eb inspect_build searched only sm_80's own shards (device-0 here) and refused
    # 'Missing or ambiguous original host shard'.
    source, builds, filename, shards = _borrowing(tmp_path, {0: ARCHIVE_A}, ARCHIVE_A)
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, None, source)   # validate_document -> validate_shard_origin
    origin = _origin(doc, filename)
    assert origin['shard']['utf8'] == (shards[0] / 'shard.tsv').read_text()
    assert origin['archive']['utf8'] == (shards[0] / 'hot_sha256.tsv').read_text()
    assert origin['assembly_archive']['utf8'] == (builds[BORROWER] / 'GHA/assemble/hot_sha256.tsv').read_text()


@pytest.mark.parametrize('restored,lender', [(ARCHIVE_A, 0), (ARCHIVE_B, 1)])
def test_with_two_lenders_the_origin_is_the_one_whose_archive_the_assembly_restored(tmp_path, restored, lender):
    # Before f3f023a826 two lender shards for one group were 'Missing or ambiguous original host shard'.
    source, builds, filename, shards = _borrowing(tmp_path, {0: ARCHIVE_A, 1: ARCHIVE_B}, restored)
    doc = hc.prepare(builds, 'cuda/sm_89', COMPILER, None, source)
    origin = _origin(doc, filename)
    assert origin['shard']['utf8'] == (shards[lender] / 'shard.tsv').read_text()
    proof = json.loads((builds[BORROWER] / 'build-provenance.json').read_text())
    key = proof['bincache']['mojolearn/cuda/sm_80/host/' + filename]['key']
    assert origin['archive']['utf8'] == key + '\t' + restored + '\n'


def test_a_borrowing_leg_without_lenders_is_refused(tmp_path):
    _source_dir, builds, _f, _s = _borrowing(tmp_path, {0: ARCHIVE_A}, ARCHIVE_A)
    with pytest.raises(ValueError, match='Missing or ambiguous original host shard'):
        hc.inspect_build(builds[BORROWER])


@pytest.mark.parametrize('lent,restored', [
    ({0: ARCHIVE_A, 1: ARCHIVE_A}, ARCHIVE_A),     # both lenders hold the restored archive: ambiguous
    ({0: ARCHIVE_A, 1: ARCHIVE_B}, 'f' * 64),      # neither holds it
    ({0: ARCHIVE_A, 1: ARCHIVE_B}, None),          # the assembly recorded no archive for the key
])
def test_two_lenders_without_exactly_one_restored_archive_are_refused(tmp_path, lent, restored):
    source, builds, _f, _s = _borrowing(tmp_path, lent, restored)
    with pytest.raises(ValueError, match='Missing or ambiguous original host shard'):
        hc.prepare(builds, 'cuda/sm_89', COMPILER, None, source)


# ---------------------------------------------------------------- 2026-12-04: the owner leg's records lacked its shard
# e53f127be5: actions/download-artifact listed only the owner run's 100 newest artifacts, so the cuda-sm_89 assemble
# job compiled kernel_host again (its own bytes) while sm_80 and gfx942 restored shard 11's archive (other bytes), and
# the owner's records held no shard 11: linux-wait refused 'Missing or ambiguous original host shard'.
import release_github_build as rgb  # noqa: E402

OWNER_RUN, SHARD = 47273848153, '11'


def _owner_lost_its_shard(tmp_path, outcome_owner='miss+built-uploaded', outcome_borrower='hot-hit',
                          compiled_from=COMMIT):
    """Three release legs (LEGS, sm_89 owner): the owner's HOST_FILES[0] is OUTCOME_OWNER with its own bytes, the
    borrowers' is OUTCOME_BORROWER with the shard's bytes; returns (release, source, legs, key, key_text)."""
    release = _release()
    source = _source(tmp_path)
    legs, filename = [], HOST_FILES[0]
    for vendor, arch in LEGS:
        leg = _Leg(tmp_path / 'legs', vendor, arch)
        root = leg.release_build / 'build'
        build(root, vendor, arch, b'host-assemble' if arch == 'sm_89' else b'host-shard', source, code_format=None)
        path = root / 'build-provenance.json'
        proof = json.loads(path.read_text())
        cache = proof['bincache'][f'mojolearn/{vendor}/{arch}/host/{filename}']
        cache['outcome'] = outcome_owner if arch == 'sm_89' else outcome_borrower
        cache['compiled_from_commit'] = compiled_from
        write(path, proof)
        gha = tmp_path / 'legs' / leg.name / 'GHA'
        (gha / 'shards/device-0').mkdir(parents=True)
        (gha / 'shards/device-0/shard.tsv').write_text(
            f"identical:merged_build.sh:device\tok\tmiss+built-uploaded\t1.0\t{'f' * 64}\n")
        (gha / 'assemble').mkdir()
        (gha / 'assemble/hot_sha256.tsv').write_text('' if arch == 'sm_89' else f"{cache['key']}\t{ARCHIVE_A}\n")
        legs.append(leg)
    key = cache['key']
    key_text = (legs[-1].release_build / 'build/bincache/keys' / (key + '.json')).read_text()
    return release, source, legs, key, key_text


def _fake_download(filename, key, key_text):
    """rgb.gh_read for `run download <run> --name shard-sm_89-11 --dir D`: shard 11's artifact layout."""
    calls = []

    def gh_read(*args, **_kw):
        calls.append(args)
        assert args[:2] == ('run', 'download') and args[2] == str(OWNER_RUN)
        dest = Path(args[args.index('--dir') + 1])
        n = args[args.index('--name') + 1].rsplit('-', 1)[1]
        made = _lend_shard(dest / 'tmp', filename, key_text, key, ARCHIVE_A)
        report = dest / 'shard' / n / 'report'
        report.parent.mkdir(parents=True)
        made.rename(report)
        return ''
    return gh_read, calls


def _jobs(gha, rows):
    gha.mkdir(parents=True, exist_ok=True)
    (gha / 'jobs.tsv').write_text(''.join('\t'.join(r) + '\n' for r in rows))


def test_owner_records_completed_from_the_shard_artifact_compose_the_owners_bytes(tmp_path, monkeypatch):
    release, source, legs, key, key_text = _owner_lost_its_shard(tmp_path)
    filename = HOST_FILES[0]
    mismatch = release.host_digest_mismatches(legs)
    assert set(mismatch) == set(HOST_FILES)
    with pytest.raises(release.StepFailed, match='Missing or ambiguous original host shard for ' + filename):
        release.compose_host_mismatch(legs, mismatch, source, tmp_path / 'comp')
    assert not (tmp_path / 'comp').exists()
    # the collector (or `shard-records --out legs/cuda-sm_89` for a collected leg) takes shard 11's records
    owner_gha = tmp_path / 'legs/cuda-sm_89/GHA'
    _jobs(owner_gha, [('shard cuda-sm_89 11 host-merged_build-kernel_host', 'success'),
                      ('shard cuda-sm_89 12 identical-merged_build-x', 'failure'),
                      ('shard cuda-sm_80 13 identical-merged_build-x', 'success'),
                      ('assemble sm_89', 'success')])
    gh_read, calls = _fake_download(filename, key, key_text)
    monkeypatch.setattr(rgb, 'gh_read', gh_read)
    assert rgb.complete_shard_records(OWNER_RUN, 'sm_89', owner_gha) == [SHARD]
    assert len(calls) == 1 and 'shard-sm_89-11' in calls[0]
    assert (owner_gha / 'shards' / SHARD / 'shard.tsv').read_text().startswith('host:merged_build.sh:' + filename[:-3])
    receipt = json.loads((owner_gha / 'shard-records.json').read_text())
    assert receipt['run'] == str(OWNER_RUN) and receipt['shards'] == [SHARD]
    assert rgb.complete_shard_records(OWNER_RUN, 'sm_89', owner_gha) == [] and len(calls) == 1
    rec = release.compose_host_mismatch(legs, mismatch, source, tmp_path / 'comp')
    owner = legs[0].release_build / 'build/sets/cuda/sm_89/host'
    for f, row in rec['taken'].items():
        assert row['from_leg'] == 'cuda-sm_89' and row['sha256'] == hc.file_sha(owner / f)
        for vendor, arch in LEGS:
            assert hc.file_sha(tmp_path / 'comp/sets' / vendor / arch / 'host' / f) == row['sha256']
    row = rec['taken'][filename]
    assert row['cache_key'] == key and row['compiled_from_commit'] == COMMIT
    assert row['origins']['cuda-sm_89']['outcome'] == 'miss+built-uploaded'
    assert {row['origins'][leg]['outcome'] for leg in ('cuda-sm_80', 'hip-gfx942')} == {'hot-hit'}
    assert {o['key'] for o in row['origins'].values()} == {key}
    doc = json.loads(Path(rec['receipt']).read_text())
    lent = [s for s in doc['sources'] if s['leg'] != 'cuda/sm_89']
    assert all(s['host_shard_origins'][filename]['shard']['utf8'] ==
               (owner_gha / 'shards' / SHARD / 'shard.tsv').read_text() for s in lent)


def test_host_groups_from_the_binding_cache_compose_with_their_origin_named(tmp_path):
    # every leg placed the host group from an earlier commit's cache entry ('hit'): no shard receipt is needed,
    # the owner's bytes ship in every set and the receipt names the key and the commit that compiled them
    release, source, legs, key, _t = _owner_lost_its_shard(tmp_path, 'hit', 'hit', 'f' * 40)
    rec = release.compose_host_mismatch(legs, release.host_digest_mismatches(legs), source, tmp_path / 'comp')
    row = rec['taken'][HOST_FILES[0]]
    assert row['from_leg'] == 'cuda-sm_89' and row['cache_key'] == key and row['compiled_from_commit'] == 'f' * 40
    assert {o['outcome'] for o in row['origins'].values()} == {'hit'}
    for vendor, arch in LEGS:
        assert hc.file_sha(tmp_path / 'comp/sets' / vendor / arch / 'host' / HOST_FILES[0]) == row['sha256']


def test_a_shard_artifact_without_its_report_is_refused(tmp_path, monkeypatch):
    gha = tmp_path / 'GHA'
    _jobs(gha, [('shard cuda-sm_89 4 identical-merged_build-x', 'success')])
    monkeypatch.setattr(rgb, 'gh_read', lambda *a, **k: '')
    with pytest.raises(SystemExit, match='holds no shard/4/report/shard.tsv'):
        rgb.complete_shard_records(OWNER_RUN, 'sm_89', gha)
    assert not (gha / 'shards/4').exists() and not (gha / 'shard-records.json').exists()


def test_the_assemble_job_downloads_every_shard_artifact_and_holds_the_count():
    linux = (ROOT / '.github/workflows/release-linux-build.yml').read_text()
    ptx = (ROOT / '.github/workflows/release-ptx-assembly.yml').read_text()
    assemble = linux[linux.index('\n  assemble:'):linux.index('\n  host:')]
    # actions/download-artifact with run-id lists only a run's 100 newest artifacts
    assert 'pattern: shard-' not in assemble and 'pattern: shard-' not in ptx
    assert 'gh run download "$RUN" --repo "$GITHUB_REPOSITORY" --pattern "shard-$ARCH-*"' in assemble
    assert '[ "$got" -ge "$want" ] ||' in assemble
    assert "gh run download \"$SHARDS\" --repo \"$GITHUB_REPOSITORY\" --pattern 'shard-sm_80-*'" in ptx


# ---------------------------------------------------------------- 2026-12-04: identical+fast builds
# MOJOLEARN_RELEASE_MODES="identical fast": one mode-independent host set (compiled numeric_mode identical), the fast
# device files at the set root. e53f127be5's linux-wait refused it: 'Only complete merged identical builds'.
def _mode_legs(tmp_path, modes):
    source = _source(tmp_path)
    legs = []
    for vendor, arch in LEGS:
        leg = _Leg(tmp_path / 'legs', vendor, arch)
        build(leg.release_build / 'build', vendor, arch, b'host-owner' if arch == 'sm_89' else b'host-other',
              source, code_format=None, modes=modes)
        legs.append(leg)
    return source, legs


def test_an_identical_and_fast_build_composes_the_owners_host_and_keeps_every_fast_file(tmp_path):
    release = _release()
    source, legs = _mode_legs(tmp_path, ('identical', 'fast'))
    rec = release.compose_host_mismatch(legs, release.host_digest_mismatches(legs), source, tmp_path / 'comp')
    owner = legs[0].release_build / 'build/sets/cuda/sm_89/host'
    for vendor, arch in LEGS:
        out = tmp_path / 'comp/sets' / vendor / arch
        for f in HOST_FILES:
            assert hc.file_sha(out / 'host' / f) == hc.file_sha(owner / f)
        for f in DEVICE_FILES:   # the leg's own fast and identical device files, untouched
            orig = next(l for l in legs if l.arch == arch).release_build / 'build/sets' / vendor / arch
            assert (out / f).read_bytes() == (orig / f).read_bytes()
            assert (out / 'identical' / f).read_bytes() == (orig / 'identical' / f).read_bytes()
    assert rec['selected_leg'] == 'cuda/sm_89'
    # a fast device file changed after composing is refused like an identical one
    (tmp_path / 'comp/sets/hip/gfx942' / DEVICE_FILES[0]).write_bytes(b'tampered')
    with pytest.raises(release.StepFailed, match='Device artifact changed'):
        release.compose_host_mismatch(legs, release.host_digest_mismatches(legs), source, tmp_path / 'comp')


@pytest.mark.parametrize('modes', [('fast',), ('identical', 'fast', 'deterministic')])
def test_other_release_modes_are_still_refused(tmp_path, modes):
    release = _release()
    source, legs = _mode_legs(tmp_path, modes)
    with pytest.raises(release.StepFailed, match='Only complete merged identical or identical\\+fast'):
        release.compose_host_mismatch(legs, release.host_digest_mismatches(legs), source, tmp_path / 'comp')
