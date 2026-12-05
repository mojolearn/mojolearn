"""Authored file-only fixtures. Root executes; never imports native/package code."""
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
import zipfile

SPEC = importlib.util.spec_from_file_location('alpha_overlay', Path(__file__).with_name('alpha_overlay.py'))
overlay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(overlay)


class AlphaOverlayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.python = self.root / 'bindings'
        package = self.python / 'mojolearn'
        package.mkdir(parents=True)
        (package / '__init__.py').write_text('from ._version import __version__\n')
        (package / '_backend.py').write_text("_MODULES = ('_mojolearn', '_mojolearn_byte_lm')\n")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
        from test_verification_repository import seed_repo
        seed_repo(self.root)
        self.dist = 'mojolearn-0.6.0.dist-info/'
        self.wheel = self.root / 'mojolearn-0.6.0-py3-none-manylinux_2_28_x86_64.whl'
        self.files = {
            'mojolearn/__init__.py': b'# old API\n',
            'mojolearn/old_only.py': b'# stale module\n',
            'mojolearn/hip/identical/_mojolearn.so': b'FAKE NATIVE BYTES; NEVER EXECUTE',
            'mojolearn/hip/lib/libamdhip64.so.6': b'FAKE RUNTIME BYTES',
            self.dist + 'METADATA': b'Metadata-Version: 2.1\nName: mojolearn\nVersion: 0.6.0\nClassifier: Development Status :: 5 - Production/Stable\n\nOld description\n',
            self.dist + 'WHEEL': b'Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: py3-none-manylinux_2_28_x86_64\n',
        }

    def write(self, corrupt=False):
        rows = [(name, overlay.record_hash(hashlib.sha256(raw).digest()), str(len(raw)))
                for name, raw in self.files.items()]
        record = self.dist + 'RECORD'
        rows.append((record, '', ''))
        buffer = io.StringIO()
        csv.writer(buffer).writerows(rows)
        with zipfile.ZipFile(self.wheel, 'w') as archive:
            for name, raw in self.files.items():
                archive.writestr(name, raw + (b'corruption' if corrupt and name.endswith('.so') else b''))
            archive.writestr(record, buffer.getvalue())

    def test_native_bytes_tags_version_and_missing_module_provenance(self):
        self.write()
        result = overlay.assemble(self.wheel, self.python, '0.6.0a1', self.root / 'out')
        with zipfile.ZipFile(result) as archive:
            for name, raw in self.files.items():
                if '.so' in name:
                    self.assertEqual(archive.read(name), raw)
            new_dist = 'mojolearn-0.6.0a1.dist-info/'
            self.assertEqual(archive.read(new_dist + 'WHEEL'), self.files[self.dist + 'WHEEL'])
            self.assertNotIn('mojolearn/old_only.py', archive.namelist())
            self.assertIn(b'0.6.0a1', archive.read('mojolearn/_version.py'))
            self.assertIn(b'Development Status :: 3 - Alpha', archive.read(new_dist + 'METADATA'))
            provenance = json.loads(archive.read(new_dist + 'ALPHA_PROVENANCE.json'))
            self.assertEqual(provenance['missing_optional_native_modules_by_present_directory'],
                             {'mojolearn/hip/identical': ['_mojolearn_byte_lm']})
            for name, digest, size in csv.reader(io.StringIO(archive.read(new_dist + 'RECORD').decode())):
                if name.endswith('/RECORD'):
                    self.assertEqual((digest, size), ('', ''))
                else:
                    raw = archive.read(name)
                    self.assertEqual((digest, size), (overlay.record_hash(hashlib.sha256(raw).digest()), str(len(raw))))

    def test_merged_layout_members_are_not_missing(self):
        # bindings/merged_build.sh: one file serves both modules through the index
        del self.files['mojolearn/hip/identical/_mojolearn.so']
        self.files['mojolearn/hip/identical/_mojolearn_native.so'] = b'FAKE MERGED BYTES; NEVER EXECUTE'
        self.files['mojolearn/hip/identical/_mojolearn_merged.json'] = json.dumps(
            {'format': 1, 'files': {'_mojolearn_native.so': ['_mojolearn', '_mojolearn_byte_lm']}}).encode()
        self.write()
        result = overlay.assemble(self.wheel, self.python, '0.6.0a1', self.root / 'out')
        with zipfile.ZipFile(result) as archive:
            provenance = json.loads(archive.read('mojolearn-0.6.0a1.dist-info/ALPHA_PROVENANCE.json'))
            self.assertEqual(provenance['missing_optional_native_modules_by_present_directory'],
                             {'mojolearn/hip/identical': []})
            self.assertEqual(archive.read('mojolearn/hip/identical/_mojolearn_merged.json'),
                             self.files['mojolearn/hip/identical/_mojolearn_merged.json'])

    def test_long_summary_is_not_email_folded(self):
        from email.parser import BytesParser
        from email import policy
        summary = 'GPU machine learning with explicit reproducibility profiles and portable arithmetic across Apple NVIDIA and AMD devices'
        raw = self.files[self.dist + 'METADATA']
        self.files[self.dist + 'METADATA'] = raw.replace(b'Name: mojolearn\n', b'Name: mojolearn\nSummary: ' + summary.encode() + b'\n')
        self.write()
        result = overlay.assemble(self.wheel, self.python, '0.6.0a1', self.root / 'out')
        with zipfile.ZipFile(result) as archive:
            metadata = BytesParser(policy=policy.compat32).parsebytes(archive.read('mojolearn-0.6.0a1.dist-info/METADATA'))
        self.assertEqual(metadata['Summary'], summary)
        self.assertNotIn('\n', metadata['Summary'])

    def test_changed_native_record_refused_before_output(self):
        self.write(corrupt=True)
        with self.assertRaisesRegex(ValueError, 'RECORD hash'):
            overlay.assemble(self.wheel, self.python, '0.6.0a1', self.root / 'out')
        self.assertFalse((self.root / 'out').exists())

    def test_doc_diagnostics_overlay_and_test_cache_exclusion(self):
        package = self.python / 'mojolearn'
        (package / 'ALPHA_API.md').write_bytes(b'Current alpha feature limits\n')
        (self.python / 'mojolearn_diagnostics.py').write_bytes(b'# current diagnostics\n')
        (package / 'tests').mkdir()
        (package / 'tests' / 'test_hidden.py').write_bytes(b'# should not ship\n')
        (package / '__pycache__').mkdir()
        (package / '__pycache__' / 'hidden.py').write_bytes(b'# should not ship\n')
        self.files['mojolearn/ALPHA_API.md'] = b'Old alpha limits\n'
        self.files['mojolearn/retained.md'] = b'Preserved base documentation\n'
        self.files['mojolearn_diagnostics.py'] = b'# stale diagnostics\n'
        self.files['mojolearn/tests/old_test.py'] = b'# old test\n'
        self.files['mojolearn/__pycache__/old.pyc'] = b'old cache'
        self.write()
        result = overlay.assemble(self.wheel, self.python, '0.6.0a1', self.root / 'out')
        with zipfile.ZipFile(result) as archive:
            self.assertEqual(archive.read('mojolearn/ALPHA_API.md'), b'Current alpha feature limits\n')
            self.assertEqual(archive.read('mojolearn_diagnostics.py'), b'# current diagnostics\n')
            self.assertEqual(archive.read('mojolearn/retained.md'), self.files['mojolearn/retained.md'])
            self.assertFalse(any('/tests/' in name or '/__pycache__/' in name for name in archive.namelist()))
            provenance = json.loads(archive.read('mojolearn-0.6.0a1.dist-info/ALPHA_PROVENANCE.json'))
            self.assertNotIn('mojolearn/ALPHA_API.md', provenance['inherited_non_python_sha256'])
            self.assertIn('mojolearn/ALPHA_API.md', provenance['documentation_source_sha256'])
            self.assertIn('mojolearn_diagnostics.py', provenance['python_source_sha256'])

    def test_stable_version_refused(self):
        self.write()
        with self.assertRaisesRegex(ValueError, 'explicit alpha'):
            overlay.assemble(self.wheel, self.python, '0.6.0', self.root / 'out')

    def test_overlay_drops_stale_verification_assets_from_base(self):
        self.files['mojolearn/verify_reference/models/stale.npz'] = b'stale model'
        self.files['mojolearn/reference_cards/stale.card'] = b'stale reference'
        self.files['mojolearn/identity_columns/old/stale.json'] = b'{}'
        self.write()
        result = overlay.assemble(self.wheel, self.python, '0.6.1a1', self.root / 'out')
        with zipfile.ZipFile(result) as archive:
            self.assertNotIn('mojolearn/verify_reference/models/stale.npz', archive.namelist())
            self.assertNotIn('mojolearn/reference_cards/stale.card', archive.namelist())
            self.assertNotIn('mojolearn/identity_columns/old/stale.json', archive.namelist())
            self.assertEqual(archive.read('mojolearn/verify_reference/table.json'),
                             (self.python / 'mojolearn/verify_reference/table.json').read_bytes())

    def test_overlay_refuses_uncommitted_reference_table(self):
        self.write()
        (self.python / 'mojolearn/verify_reference/table.json').write_text('{"records": []}')
        with self.assertRaisesRegex(ValueError, 'source commit'):
            overlay.assemble(self.wheel, self.python, '0.6.1a1', self.root / 'out')

    def test_python_reference_patch_reuses_native_bytes_and_refuses_native_edits(self):
        def git(*args):
            return subprocess.check_output(['git', '-C', str(self.root), *args], stderr=subprocess.DEVNULL).decode().strip()
        git('init')
        git('config', 'user.email', 'fixture@example.invalid')
        git('config', 'user.name', 'Fixture')
        package = self.python / 'mojolearn'
        (package / '_version.py').write_text("__version__ = '0.6.0'\n")
        (package / 'verify_reference').mkdir(exist_ok=True)
        reference = package / 'verify_reference/table.json'
        reference.write_text('{"cells": {}, "records": []}\n')
        (self.root / 'tools').mkdir(exist_ok=True)
        for name in ('identity_break.py', 'identity_trace_diff.py'):
            (self.root / 'tools' / name).write_text('# packaged harness fixture\n')
        native = self.root / 'kernel.mojo'
        native.write_text('# original native input\n')
        citation = self.root / 'CITATION.cff'
        citation.write_text('version: "0.6.0"\n')
        git('add', 'python', 'tools', 'kernel.mojo', 'CITATION.cff'); git('commit', '-m', 'base')
        parent = git('rev-parse', 'HEAD')
        self.files['mojolearn/identity_columns/COMMIT'] = (parent + '\n').encode()
        self.files['mojolearn/verify_reference/table.json'] = reference.read_bytes()
        self.files['mojolearn/CITATION.cff'] = citation.read_bytes()
        payload = dict(schema='mojolearn.linux-payload.v1', source_commit=parent, version='0.6.0')
        self.files[self.dist + 'LINUX_PAYLOAD.json'] = json.dumps(payload).encode()
        self.write()
        reference.write_text('{"cells": {"new": "measured"}, "records": []}\n')
        (package / '_version.py').write_text("__version__ = '0.6.1'\n")
        citation.write_text('version: "0.6.1"\n')
        git('add', 'python', 'CITATION.cff'); git('commit', '-m', 'reference patch')
        source = git('rev-parse', 'HEAD')
        result = overlay.assemble(self.wheel, self.python, '0.6.1', self.root / 'out', True, source)
        with zipfile.ZipFile(result) as archive:
            dist = 'mojolearn-0.6.1.dist-info/'
            self.assertEqual(archive.read('mojolearn/verify_reference/table.json'), reference.read_bytes())
            self.assertEqual(archive.read('mojolearn/identity_columns/COMMIT').decode().strip(), source)
            self.assertEqual(archive.read('mojolearn/CITATION.cff'), citation.read_bytes())
            self.assertEqual(archive.read(dist + 'BASE_LINUX_PAYLOAD.json'), self.files[self.dist + 'LINUX_PAYLOAD.json'])
            self.assertNotIn(dist + 'LINUX_PAYLOAD.json', archive.namelist())
            self.assertEqual(archive.read('mojolearn/hip/identical/_mojolearn.so'), self.files['mojolearn/hip/identical/_mojolearn.so'])
            self.assertIn('mojolearn/_identity_break.py', archive.namelist())
            provenance = json.loads(archive.read(dist + 'ALPHA_PROVENANCE.json'))
            self.assertEqual(provenance['native_reuse']['native_source_commit'], parent)
        sys.path.insert(0, str(Path(__file__).parent))
        try:
            from verify_alpha_artifacts import verify_wheel
            verify_wheel(result, '0.6.1', 'alpha-api', source_root=self.root)
        finally:
            sys.path.pop(0)
        citation.write_text('version: "uncommitted"\n')
        with self.assertRaisesRegex(ValueError, 'uncommitted citation overlay'):
            overlay.assemble(self.wheel, self.python, '0.6.1', self.root / 'bad-citation', True, source)
        git('restore', 'CITATION.cff')
        native.write_text('# changed arithmetic\n')
        git('add', 'kernel.mojo'); git('commit', '-m', 'native edit')
        with self.assertRaisesRegex(ValueError, 'native compile inputs changed'):
            overlay.assemble(self.wheel, self.python, '0.6.1', self.root / 'refused', True, git('rev-parse', 'HEAD'))
        self.assertFalse((self.root / 'refused').exists())

    def test_explicit_final_number_keeps_alpha_api_profile(self):
        self.write()
        result = overlay.assemble(self.wheel, self.python, '0.6.0', self.root / 'out',
                                  allow_alpha_final_version=True)
        self.assertEqual(result.name, self.wheel.name)
        with zipfile.ZipFile(result) as archive:
            metadata = archive.read('mojolearn-0.6.0.dist-info/METADATA')
            self.assertIn(b'Version: 0.6.0\n', metadata)
            self.assertIn(b'Classifier: Development Status :: 3 - Alpha\n', metadata)
            provenance = json.loads(archive.read('mojolearn-0.6.0.dist-info/ALPHA_PROVENANCE.json'))
            self.assertEqual(provenance['release_profile'], 'alpha-api')
            self.assertEqual(provenance['current_numerical_qualification'],
                             'NOT INHERITED; requires separate root validation')

    def test_maintenance_number_keeps_alpha_api_profile(self):
        self.write()
        result = overlay.assemble(self.wheel, self.python, '0.6.0.1', self.root / 'out',
                                  allow_alpha_final_version=True)
        self.assertIn("0.6.0.1", result.name)
        with zipfile.ZipFile(result) as archive:
            metadata = archive.read('mojolearn-0.6.0.1.dist-info/METADATA')
            self.assertIn(b'Version: 0.6.0.1\n', metadata)
            self.assertIn(b'Classifier: Development Status :: 3 - Alpha\n', metadata)
            provenance = json.loads(archive.read('mojolearn-0.6.0.1.dist-info/ALPHA_PROVENANCE.json'))
            self.assertEqual(provenance['release_profile'], 'alpha-api')
            self.assertEqual(provenance['current_numerical_qualification'],
                             'NOT INHERITED; requires separate root validation')

    def test_final_number_verification_requires_manifest_alpha_api_profile(self):
        spec = importlib.util.spec_from_file_location(
            'verify_alpha_artifacts', Path(__file__).with_name('verify_alpha_artifacts.py'))
        verifier = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(Path(__file__).parent))
        try:
            spec.loader.exec_module(verifier)
        finally:
            sys.path.pop(0)
        self.write()
        result = overlay.assemble(self.wheel, self.python, '0.6.0', self.root / 'out',
                                  allow_alpha_final_version=True)
        manifest = dict(schema='mojolearn.alpha-release.v1', version='0.6.0',
                        files={result.name: hashlib.sha256(result.read_bytes()).hexdigest()})
        path = result.parent / 'alpha-manifest.json'
        raw = json.dumps(manifest).encode()
        path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, 'alpha-api release profile'):
            verifier.verify(result.parent, hashlib.sha256(raw).hexdigest())
        manifest['release_profile'] = 'alpha-api'
        raw = json.dumps(manifest).encode()
        path.write_bytes(raw)
        report = verifier.verify(result.parent, hashlib.sha256(raw).hexdigest())
        self.assertTrue(report['passed'])
        self.assertEqual(report['version'], '0.6.0')
        self.assertEqual(report['release_profile'], 'alpha-api')

    def test_utf8_metadata_description_preserved(self):
        description = 'GPU naïve Bayes — données, λ and 日本語.\n'.encode('utf-8')
        self.files[self.dist + 'METADATA'] = (
            b'Metadata-Version: 2.1\nName: mojolearn\nVersion: 0.6.0\n'
            b'Description-Content-Type: text/markdown; charset=UTF-8\n'
            b'Classifier: Development Status :: 5 - Production/Stable\n\n'
            + description)
        self.write()
        result = overlay.assemble(self.wheel, self.python, '0.6.0a1', self.root / 'out')
        with zipfile.ZipFile(result) as archive:
            metadata = archive.read('mojolearn-0.6.0a1.dist-info/METADATA')
            self.assertTrue(metadata.endswith(description))
            self.assertIn(b'Version: 0.6.0a1\n', metadata)
            self.assertIn(b'Classifier: Development Status :: 3 - Alpha\n', metadata)
            self.assertNotIn(b'Development Status :: 5 - Production/Stable', metadata)
            self.assertIn(overlay.NOTICE.encode('ascii'), metadata)

    def test_overlay_does_not_duplicate_the_parent_alpha_notice(self):
        header, _ = self.files[self.dist + 'METADATA'].split(b'\n\n', 1)
        self.files[self.dist + 'METADATA'] = header + b'\n\n' + (overlay.NOTICE + '\n\nOriginal description\n').encode()
        self.write()
        result = overlay.assemble(self.wheel, self.python, '0.6.0a1', self.root / 'out')
        with zipfile.ZipFile(result) as archive:
            metadata = archive.read('mojolearn-0.6.0a1.dist-info/METADATA')
            self.assertEqual(metadata.count(overlay.NOTICE.encode()), 1)
            self.assertTrue(metadata.endswith(b'Original description\n'))

    def test_traversal_refused(self):
        self.files['../escape'] = b'bad'
        self.write()
        with self.assertRaisesRegex(ValueError, 'unsafe wheel path'):
            overlay.assemble(self.wheel, self.python, '0.6.0a1', self.root / 'out')


if __name__ == '__main__':
    unittest.main()
