"""Authored stdlib file fixtures; checker mocks exercise wiring, not qualification.

Root alone executes. Fake native members must never be imported or executed.
Actual installed evidence validation belongs to check_linux_release_qualification.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_alpha_artifacts as gate
from verify_linux_surface_qualification import RELEASE_ARCHES  # the registry's release sets


class CombinedLinuxTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dist = self.root / 'dist'
        self.dist.mkdir()
        # DEVIATION 2290: the fixture root declares its own version and every
        # name below is derived through the shared reader; no number is pinned.
        version_file = self.root / 'bindings/mojolearn/_version.py'
        version_file.parent.mkdir(parents=True)
        version_file.write_text('__version__ = "9.9.9"\n')
        self.version = gate.release_version(self.root)
        self.name = 'mojolearn-' + self.version + '-py3-none-manylinux_2_28_x86_64.whl'
        self.wheel = self.dist / self.name
        self.qual = self.root / 'linux-qualification.tar.gz'
        self.prefix = 'mojolearn-' + self.version + '.dist-info/'
        self.members = {
            self.prefix + 'WHEEL': b'Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: py3-none-manylinux_2_28_x86_64\n',
            self.prefix + 'METADATA': ('Metadata-Version: 2.1\nName: mojolearn\nVersion: ' + self.version
                                       + '\nClassifier: Development Status :: 3 - Alpha\n\nFixture only\n').encode(),
            self.prefix + 'LINUX_PAYLOAD.json': self.payload(gate.RELEASE_PROFILE),
            'mojolearn/cuda/sm_89/identical/_mojolearn.so': b'FAKE BYTES, NEVER EXECUTE',
        }
        with tarfile.open(self.qual, 'w:gz') as archive:
            data = b'fixture: mocked checker admission, no numerical proof'
            info = tarfile.TarInfo('build-proofs/fixture.json')
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))

    def payload(self, assembly_profile):
        return json.dumps(dict(schema='mojolearn.linux-payload.v1', version=self.version,
                               release_profile='alpha-api', assembly_profile=assembly_profile)).encode()

    def stage(self, qualification=True):
        rows = [[name, gate.record_hash(hashlib.sha256(raw).digest()), str(len(raw))]
                for name, raw in self.members.items()]
        record = self.prefix + 'RECORD'
        rows.append([record, '', ''])
        stream = io.StringIO()
        csv.writer(stream).writerows(rows)
        with zipfile.ZipFile(self.wheel, 'w') as archive:
            for name, raw in self.members.items():
                archive.writestr(name, raw)
            archive.writestr(record, stream.getvalue())
        manifest = dict(schema='mojolearn.alpha-release.v1', version=self.version, release_profile='alpha-api',
                        files={self.name: gate.wheel_digest(self.wheel)})
        if qualification:
            manifest['linux_qualification'] = dict(file=self.qual.name, sha256=gate.wheel_digest(self.qual), wheel=self.name)
        raw = json.dumps(manifest).encode()
        (self.dist / 'alpha-manifest.json').write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def check_with_mock(self, digest, checker):
        module = types.SimpleNamespace(check_release061=checker)
        with patch.dict(sys.modules, {'check_linux_release_qualification': module}):
            return gate.verify(self.dist, digest, self.qual, self.root)

    def test_full_checker_required_and_exact_wheel_passed(self):
        digest = self.stage()
        checker = Mock(return_value=dict(status='PASSED', wheel_sha256=gate.wheel_digest(self.wheel),
                       runtime_coverage={key: 'fixture' for key in RELEASE_ARCHES}))
        result = self.check_with_mock(digest, checker)
        self.assertTrue(result['passed'])
        self.assertEqual(checker.call_count, 1)
        self.assertEqual(checker.call_args.args[0], self.wheel)
        self.assertEqual(checker.call_args.args[2], self.root)

    def test_missing_qualification_admits_fresh_wheel_as_unqualified(self):
        # Alpha policy, 2026-09-09: the archive is optional; file checks still run.
        digest = self.stage(qualification=False)
        gate.verify(self.dist, digest, None, self.root)

    def test_deprecated_profile_alias_in_payload_still_admits(self):
        # DEVIATION 2290: a payload written under `release-0.6.1` parses as release-linux3.
        for profile in sorted(gate.RELEASE_PROFILES):
            with self.subTest(profile=profile):
                self.members[self.prefix + 'LINUX_PAYLOAD.json'] = self.payload(profile)
                digest = self.stage()
                checker = Mock(return_value=dict(status='PASSED', wheel_sha256=gate.wheel_digest(self.wheel),
                               runtime_coverage={key: 'fixture' for key in RELEASE_ARCHES}))
                result = self.check_with_mock(digest, checker)
                self.assertTrue(result['passed'])
                self.assertEqual(result['version'], self.version)

    def test_payload_of_another_version_refused(self):
        # DEVIATION 2290: the wheel's version must be the one the source root declares.
        (self.root / 'bindings/mojolearn/_version.py').write_text('__version__ = "9.9.10"\n')
        digest = self.stage()
        with self.assertRaises(Exception):
            self.check_with_mock(digest, Mock())

    def test_checker_refusal_propagates(self):
        digest = self.stage()
        with self.assertRaisesRegex(ValueError, 'runtime missing'):
            self.check_with_mock(digest, Mock(side_effect=ValueError('runtime missing')))

    def test_wrong_final_wheel_digest_refused(self):
        digest = self.stage()
        checker = Mock(return_value=dict(status='PASSED', wheel_sha256='0' * 64,
                       runtime_coverage={key: 'fixture' for key in RELEASE_ARCHES}))
        with self.assertRaises(Exception):
            self.check_with_mock(digest, checker)

    def test_old_overlay_cannot_replace_new_linux_payload(self):
        del self.members[self.prefix + 'LINUX_PAYLOAD.json']
        digest = self.stage(qualification=False)
        with self.assertRaises(Exception):
            gate.verify(self.dist, digest, None, self.root)  # DEVIATION 2290: the root names the version

    def test_changed_archive_refused_before_checker(self):
        digest = self.stage()
        with self.qual.open('ab') as stream:
            stream.write(b'changed')
        checker = Mock()
        with self.assertRaises(Exception):
            self.check_with_mock(digest, checker)
        checker.assert_not_called()

    def test_archive_symlink_refused(self):
        with tarfile.open(self.qual, 'w:gz') as archive:
            info = tarfile.TarInfo('escape')
            info.type = tarfile.SYMTYPE
            info.linkname = '/tmp'
            archive.addfile(info)
        digest = self.stage()
        with self.assertRaises(Exception):
            self.check_with_mock(digest, Mock())



class SplitLinuxTests(unittest.TestCase):
    """Core, metadata-only vendor aggregates and native architecture payloads.
    Each project publishes one wheel with its own source-bound inventory."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dist = self.root / 'dist'
        self.dist.mkdir()
        version_file = self.root / 'bindings/mojolearn/_version.py'
        version_file.parent.mkdir(parents=True)
        version_file.write_text('__version__ = "9.9.9"\n')
        self.version = gate.release_version(self.root)
        self.plugins = gate.GPU_PLUGINS

    def members(self, kind):
        v, P = self.version, self.plugins
        tag = 'py3-none-manylinux_2_35_x86_64'
        # 2026-10-20: the core is mojolearn-core (mojolearn_core-<v>), the
        # Linux mojolearn is file-free and requires the core and both vendors
        if kind == 'core':
            wheel_name, distribution, vendor, role = P.CORE_WHEEL_NAME, P.CORE_DISTRIBUTION, None, P.CORE_PROFILE
        elif kind == 'meta':
            wheel_name, distribution, vendor, role = P.META_WHEEL_NAME, P.META_DISTRIBUTION, None, P.META_PROFILE
        else:
            vendor, role = P.by_profile(kind), kind
            package = P.package(kind)
            wheel_name, distribution = package['wheel_name'], package['distribution']
        prefix = wheel_name + '-' + v + '.dist-info/'
        meta = ['Metadata-Version: 2.4', 'Name: ' + distribution, 'Version: ' + v,
                'Classifier: Development Status :: 3 - Alpha']
        payload = dict(schema='mojolearn.linux-payload.v1', version=v, release_profile='alpha-api',
                       assembly_profile='release-split', source_commit='a' * 40,
                       split=dict(role=role, distribution=distribution))
        members = {prefix + 'WHEEL': ('Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: ' + tag + '\n').encode(),
                   prefix + 'LINUX_PAYLOAD.json': json.dumps(payload).encode()}
        if kind == 'core':
            # the core declares no extras and requires NO vendor package
            # (core_requirements is empty; each vendor requires the core)
            meta.append('Requires-Dist: numpy>=1.24')
            meta.extend('Requires-Dist: ' + r for r in P.core_requirements(v))
            members[prefix + P.CORE_MARKER] = json.dumps(P.core_marker(v)).encode()
            members['mojolearn/__init__.py'] = b'# fixture\n'
            members['mojolearn/identity_columns/COMMIT'] = b'a' * 40 + b'\n'
            members['mojolearn/.libs/libfixture.so'] = b'FAKE BYTES, NEVER EXECUTE'
        elif kind == 'meta':
            # metadata only: the core and both vendors at this version exactly
            meta.extend('Requires-Dist: ' + r for r in P.meta_requirements(v))
            members[prefix + P.PLUGIN_MARKER] = json.dumps(P.meta_marker(v)).encode()
        else:
            meta.extend('Requires-Dist: ' + r for r in P.package_requirements(kind, v))
            arches = [slot[-1] for slot in package['slots']]
            for arch in arches:
                members[f"mojolearn/{package['directory']}/{arch}/identical/_mojolearn_knn.so"] = b'FAKE BYTES, NEVER EXECUTE'
            bundle = None
            if package.get('ptx') or package['code_format'] == 'ptx':
                # THE PTX SLOT (Andrew 2026-10-10: PTX is a normal target; no flag),
                # in the NVIDIA wheel itself since 2026-11-05
                ptx_root = P.BUNDLED_PTX_ROOT + '/'
                ptx_bytes = b'FAKE PTX BYTES, NEVER EXECUTE'
                members[ptx_root + 'identical/_mojolearn_knn.so'] = ptx_bytes
                manifest = json.dumps(dict(
                    schema=P.PTX_MANIFEST_SCHEMA, code_format=P.PTX_CODE_FORMAT, vendor='cuda', target='sm_80',
                    min_compute_capability=[8, 0], source_commit='a' * 40, source_dirty=False,
                    mojo_version='fixture', errors=[],
                    files=[dict(file='identical/_mojolearn_knn.so', numeric_mode='identical',
                                sha256=hashlib.sha256(ptx_bytes).hexdigest(),
                                ptx_modules=[dict(target='sm_80', sha256='b' * 64)])])).encode()
                members[ptx_root + P.BASELINE_MANIFEST] = manifest
                bundle = dict(manifest_sha256=hashlib.sha256(manifest).hexdigest())
            members[prefix + P.PLUGIN_MARKER] = json.dumps(P.package_marker(kind, v, arches, bundled_ptx=bundle)).encode()
        payload['extensions'] = {name: hashlib.sha256(raw).hexdigest()
                                 for name, raw in members.items() if name.endswith('.so')}
        members[prefix + 'LINUX_PAYLOAD.json'] = json.dumps(payload).encode()
        members[prefix + 'METADATA'] = ('\n'.join(meta) + '\n\nFixture only\n').encode()
        return wheel_name + '-' + v + '-' + tag + '.whl', prefix, members

    def stage(self, kind, mutate=None):
        for f in self.dist.iterdir():
            f.unlink()
        name, prefix, members = self.members(kind)
        if mutate:
            mutate(prefix, members)
        rows = [[n, gate.record_hash(hashlib.sha256(raw).digest()), str(len(raw))] for n, raw in members.items()]
        rows.append([prefix + 'RECORD', '', ''])
        stream = io.StringIO()
        csv.writer(stream).writerows(rows)
        with zipfile.ZipFile(self.dist / name, 'w') as archive:
            for n, raw in members.items():
                archive.writestr(n, raw)
            archive.writestr(prefix + 'RECORD', stream.getvalue())
        manifest = dict(schema='mojolearn.alpha-release.v1', version=self.version, release_profile='alpha-api',
                        files={name: gate.wheel_digest(self.dist / name)})
        raw = json.dumps(manifest).encode()
        (self.dist / 'alpha-manifest.json').write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def test_each_split_wheel_admits_alone(self):
        for kind in ('core', 'nvidia', 'amd', 'meta'):
            with self.subTest(kind=kind):
                result = gate.verify(self.dist, self.stage(kind), None, self.root)
                self.assertTrue(result['passed'])

    def test_split_wheel_names_follow_the_new_graph(self):
        v = self.version
        self.assertEqual(self.members('core')[0], 'mojolearn_core-' + v + '-py3-none-manylinux_2_35_x86_64.whl')
        self.assertEqual(self.members('meta')[0], 'mojolearn-' + v + '-py3-none-manylinux_2_35_x86_64.whl')
        self.assertEqual(self.plugins.core_requirements(v), [])
        self.assertEqual(self.plugins.package_requirements('amd', v), ['mojolearn-core==' + v])
        self.assertEqual(self.plugins.package_requirements('nvidia', v), ['mojolearn-core==' + v])
        self.assertEqual(self.plugins.meta_requirements(v),
                         ['mojolearn-core==' + v, 'mojolearn-nvidia==' + v, 'mojolearn-amd==' + v])

    def test_meta_wheel_requirements_and_emptiness_are_checked(self):
        v = self.version.encode()

        def edit(old, new):
            def mutate(prefix, members):
                raw = members[prefix + 'METADATA']
                assert old in raw, old
                members[prefix + 'METADATA'] = raw.replace(old, new, 1)
            return mutate

        def carries_a_file(prefix, members):
            members['mojolearn/__init__.py'] = b'# the meta wheel owns no files\n'

        def wrong_role(prefix, members):
            doc = json.loads(members[prefix + 'LINUX_PAYLOAD.json'])
            doc['split']['role'] = self.plugins.CORE_PROFILE
            members[prefix + 'LINUX_PAYLOAD.json'] = json.dumps(doc).encode()
        for mutate, why in ((carries_a_file, 'carries files'),
                            (edit(b'Requires-Dist: mojolearn-amd==' + v + b'\n', b''), 'core and both vendors'),
                            (edit(b'Requires-Dist: mojolearn-core==' + v + b'\n', b''), 'core and both vendors'),
                            (edit(b'mojolearn-nvidia==' + v, b'mojolearn-nvidia>=' + v), 'core and both vendors'),
                            # the meta wheel may declare extras that forward to the core's
                            # (tools/wheel_api_audit.py:237, bindings/linux/test_split_wheels.py:836); one that
                            # does not forward is refused in those words
                            (edit(b'\n\nFixture only', b'\nProvides-Extra: nvidia\n\nFixture only'),
                             'meta extras must each forward exactly'),
                            (wrong_role, 'profile/role')):
            with self.subTest(why=why):
                with self.assertRaisesRegex(ValueError, why):
                    gate.verify(self.dist, self.stage('meta', mutate), None, self.root)

    def test_core_allows_optional_verification_dependencies(self):
        def add_verify(prefix, members):
            members[prefix + 'METADATA'] = members[prefix + 'METADATA'].replace(
                b'\n\nFixture only',
                b'\nProvides-Extra: verify\nRequires-Dist: numpy>=1.26.4; extra == "verify"\n\nFixture only')
        self.assertTrue(gate.verify(self.dist, self.stage('core', add_verify), None, self.root)['passed'])

    def test_core_allows_numpy_and_verify_extras_together(self):
        def add_extras(prefix, members):
            members[prefix + 'METADATA'] = members[prefix + 'METADATA'].replace(
                b'\n\nFixture only',
                b'\nProvides-Extra: numpy\nProvides-Extra: verify'
                b'\nRequires-Dist: numpy>=1.26.4; extra == "numpy"'
                b'\nRequires-Dist: numpy>=1.26.4; extra == "verify"\n\nFixture only')
        self.assertTrue(gate.verify(self.dist, self.stage('core', add_extras), None, self.root)['passed'])

    def test_plugin_pin_and_ownership_are_checked(self):
        def loose_pin(prefix, members):
            raw = members[prefix + 'METADATA']
            assert b'mojolearn-core==9.9.9' in raw
            members[prefix + 'METADATA'] = raw.replace(b'mojolearn-core==9.9.9', b'mojolearn-core>=9.9.9')

        def python_in_plugin(prefix, members):
            members['mojolearn/cuda_native/sm_89/helper.py'] = b'# no Python in a plugin\n'

        def other_vendor(prefix, members):
            members['mojolearn/hip_native/gfx942/_mojolearn_knn.so'] = b'FAKE'

        def wrong_marker(prefix, members):
            bound = json.loads(members[prefix + gate.GPU_PLUGINS.PLUGIN_MARKER])['bundled_ptx']
            members[prefix + gate.GPU_PLUGINS.PLUGIN_MARKER] = json.dumps(
                gate.GPU_PLUGINS.plugin_marker('cuda', self.version, ['sm_90a'], bundled_ptx=bound)).encode()

        def combined_profile(prefix, members):
            doc = json.loads(members[prefix + 'LINUX_PAYLOAD.json'])
            doc['assembly_profile'] = gate.RELEASE_PROFILE
            members[prefix + 'LINUX_PAYLOAD.json'] = json.dumps(doc).encode()
        for mutate, why in ((loose_pin, 'exact package dependencies'), (python_in_plugin, 'no Python'),
                            (other_vendor, 'outside its architecture payload'), (wrong_marker, 'gpu_plugin.json'),
                            (combined_profile, 'profile/role')):
            with self.subTest(mutate=mutate.__name__):
                digest = self.stage('nvidia', mutate)
                with self.assertRaisesRegex(ValueError, why):
                    gate.verify(self.dist, digest, None, self.root)

    def test_core_requirements_and_ownership_are_checked(self):
        def edit(old, new):
            def mutate(prefix, members):
                raw = members[prefix + 'METADATA']
                assert old in raw, old
                members[prefix + 'METADATA'] = raw.replace(old, new, 1)
            return mutate
        # 2026-10-20: the core pins NO vendor; any vendor pin is the old graph
        numpy = b'Requires-Dist: numpy>=1.24\n'
        gpu_extra = edit(b'\n\nFixture only', b'\nProvides-Extra: nvidia\n\nFixture only')
        pins_amd = edit(numpy, numpy + b'Requires-Dist: mojolearn-amd==9.9.9\n')
        pins_nvidia = edit(numpy, numpy + b'Requires-Dist: mojolearn-nvidia==9.9.9\n')
        pins_both = edit(numpy, numpy + b'Requires-Dist: mojolearn-nvidia==9.9.9\nRequires-Dist: mojolearn-amd==9.9.9\n')
        loose_pin = edit(numpy, numpy + b'Requires-Dist: mojolearn-amd>=9.9.9\n')
        extra_marker = edit(numpy, numpy + b'Requires-Dist: mojolearn-amd==9.9.9; extra == "amd"\n')

        def gpu_set_in_core(prefix, members):
            members['mojolearn/cuda/sm_89/_mojolearn_knn.so'] = b'FAKE'

        def no_marker(prefix, members):
            members.pop(prefix + self.plugins.CORE_MARKER)
        for mutate, why in ((gpu_extra, 'only numpy and verify'), (pins_amd, 'dependency pins'),
                            (pins_nvidia, 'dependency pins'), (pins_both, 'dependency pins'),
                            (loose_pin, 'dependency pins'), (extra_marker, 'dependency pins'),
                            (gpu_set_in_core, 'core carries GPU members'),
                            (no_marker, 'lacks its split marker')):
            with self.subTest(mutate=mutate.__name__):
                digest = self.stage('core', mutate)
                with self.assertRaisesRegex(ValueError, why):
                    gate.verify(self.dist, digest, None, self.root)

    def test_vendor_requires_core_and_cannot_own_unknown_architecture(self):
        def loose_pin(prefix, members):
            assert b'mojolearn-core==' in members[prefix + 'METADATA']
            members[prefix + 'METADATA'] = members[prefix + 'METADATA'].replace(b'mojolearn-core==', b'mojolearn-core>=')

        def old_core_name(prefix, members):
            members[prefix + 'METADATA'] = members[prefix + 'METADATA'].replace(b'mojolearn-core==', b'mojolearn==')
        def unknown_arch(prefix, members):
            members['mojolearn/cuda_native/sm_75/identical/_mojolearn_knn.so'] = b'FAKE'  # sm_100 is registered (Blackwell)
        for mutate, why in ((loose_pin, 'exact package dependencies'), (old_core_name, 'exact package dependencies'),
                            (unknown_arch, 'outside its architecture payload')):
            with self.subTest(mutate=mutate.__name__):
                with self.assertRaisesRegex(ValueError, why):
                    gate.verify(self.dist, self.stage('nvidia', mutate), None, self.root)

    def test_each_split_wheel_requires_full_source_commit(self):
        def absent_source(prefix, members):
            payload = json.loads(members[prefix + 'LINUX_PAYLOAD.json'])
            payload.pop('source_commit')
            members[prefix + 'LINUX_PAYLOAD.json'] = json.dumps(payload).encode()
        for kind in ('core', 'nvidia', 'amd', 'meta'):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, 'full source commit'):
                    gate.verify(self.dist, self.stage(kind, absent_source), None, self.root)

    def test_core_source_witness_must_match_inventory(self):
        def wrong_source(prefix, members):
            members['mojolearn/identity_columns/COMMIT'] = b'b' * 40 + b'\n'
        with self.assertRaisesRegex(ValueError, 'source witness differs'):
            gate.verify(self.dist, self.stage('core', wrong_source), None, self.root)

    def test_old_ptx_names_remain_retired(self):
        # 2026-11-05: the PTX set ships in mojolearn-nvidia; nvidia-ptx is no package any more
        self.assertNotIn('nvidia-ptx', self.plugins.PAYLOADS)
        with self.assertRaises((KeyError, StopIteration)):
            self.plugins.package('nvidia-ptx')
        self.assertNotIn('nvidia-ptx80', self.plugins.PAYLOADS)
        with self.assertRaises((KeyError, StopIteration)):
            self.plugins.package('nvidia-ptx80')

    def test_a_split_wheel_of_another_version_is_refused(self):
        digest = self.stage('amd')
        (self.root / 'bindings/mojolearn/_version.py').write_text('__version__ = "9.9.10"\n')
        with self.assertRaises(ValueError):
            gate.verify(self.dist, digest, None, self.root)

    def test_unknown_distribution_prefix_is_refused(self):
        digest = self.stage('nvidia')
        name = next(p for p in self.dist.iterdir() if p.suffix == '.whl')
        name.rename(name.with_name(name.name.replace('mojolearn_nvidia', 'mojolearn_vulkan')))
        manifest = json.loads((self.dist / 'alpha-manifest.json').read_text())
        manifest['files'] = {name.name.replace('mojolearn_nvidia', 'mojolearn_vulkan'): list(manifest['files'].values())[0]}
        raw = json.dumps(manifest).encode()
        (self.dist / 'alpha-manifest.json').write_bytes(raw)
        with self.assertRaisesRegex(ValueError, 'filename'):
            gate.verify(self.dist, hashlib.sha256(raw).hexdigest(), None, self.root)
        self.assertTrue(digest)

if __name__ == '__main__':
    unittest.main()


class MultiGpuMemberTests(unittest.TestCase):
    """The wheel ships CPU and single-GPU code only (2026-11-26): a multi-GPU verify module is refused."""

    def test_multi_gpu_verify_modules_are_named(self):
        files = {'mojolearn/_verify_distributed.py', 'mojolearn/_verify_parallel_cv.py',
                 'mojolearn/_parallel_cv_witness.py', 'mojolearn/_verify_distributed_program.py',
                 'mojolearn/_verify_graph.py', 'mojolearn/parallel_ivf.py'}
        self.assertEqual(gate.multi_gpu_members(files), ['mojolearn/_parallel_cv_witness.py',
                                                         'mojolearn/_verify_distributed.py',
                                                         'mojolearn/_verify_parallel_cv.py'])

    def test_the_source_package_holds_none(self):
        package = Path(gate.REPO) / 'bindings' / 'mojolearn'
        files = {'mojolearn/' + str(p.relative_to(package)) for p in package.rglob('*.py')}
        self.assertEqual(gate.multi_gpu_members(files), [])
