"""Small artifact controls; no native code or dependency installation."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
import zipfile

try:
    import yaml
except ImportError:  # the test env declares numpy and pytest only
    raise unittest.SkipTest("PyYAML is not installed; this file reads workflow YAML")

from qualify_umap_wheel import sha
from verify_umap_qualification import verify


class QualificationArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='qualification artifact ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.wheel = self.root / 'candidate.whl'
        self.results = self.root / 'results.json'
        sources = {}
        for relative in ('bindings/mojolearn/_umap_impl.py',
                         'bindings/mojolearn/tests/test_umap_surface.py',
                         'bindings/mojolearn/tests/test_umap_transform.py',
                         'tools/umap_transform_quality_check.py'):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('fixture ' + relative)
            sources[relative] = sha(path)
        jobs = [{'name': name, 'exit_code': 0, 'timed_out': False} for name in
                ('create-venv', 'install-wheel', 'check-dependencies',
                 'install-test-dependencies', 'installed-packages')]
        # DEVIATION 2490: UMAP (the umap binding) ships IDENTICAL only. The
        # fixture wheel carries the identical binding and, as the tree lanes
        # do, a lower-tier binding of some OTHER name; the lower-tier UMAP jobs
        # are refusal records, not runs.
        wrapper_sha = sources['bindings/mojolearn/_umap_impl.py']
        with zipfile.ZipFile(self.wheel, 'w') as archive:
            archive.write(self.root / 'bindings/mojolearn/_umap_impl.py', 'mojolearn/_umap_impl.py')
            archive.writestr('mojolearn/_mojolearn_gbdt.so', b'fixture binary fast trees')
            binary = b'fixture binary identical'
            archive.writestr('mojolearn/identical/_mojolearn_umap.so', binary)
            for mode, code in {'fast': 0, 'identical': 1}.items():
                for surface in ('fit', 'transform', 'quality'):
                    if mode == 'identical':
                        installed = {'version': '0.6.0', 'mode': mode, 'binding_mode_code': code,
                                     'wrapper_sha256': wrapper_sha,
                                     'binding_sha256': hashlib.sha256(binary).hexdigest()}
                    else:
                        installed = {'version': '0.6.0', 'mode': mode, 'refused': True,
                                     'wrapper_sha256': wrapper_sha,
                                     'refusal': "mojolearn: _mojolearn_umap has no '" + mode
                                                + "' tier. ... IDENTICAL only (DEVIATION 2490)."}
                    jobs.append({'name': f'{surface}-{mode}', 'exit_code': 0,
                                 'timed_out': False, 'installed': installed})
        self.record = {'status': 'PASSED', 'wheel_sha256': sha(self.wheel),
                       'expected_version': '0.6.0', 'source_files': sources, 'jobs': jobs}

    def check(self):
        self.results.write_text(json.dumps(self.record))
        return verify(self.wheel, self.results, self.root, '0.6.0')

    def test_exact_candidate_passes_without_installed_venv(self):
        self.assertEqual(self.check(), sha(self.wheel))

    def test_replaced_wheel_fails_even_with_same_filename(self):
        with self.wheel.open('ab') as handle:
            handle.write(b'changed since qualification')
        with self.assertRaisesRegex(ValueError, 'differs from the qualified wheel'):
            self.check()

    def test_nonpassing_statuses_are_refused(self):
        for status in ('FAILED', 'INCOMPLETE', None):
            with self.subTest(status=status):
                self.record['status'] = status
                with self.assertRaisesRegex(ValueError, 'did not pass'):
                    self.check()

    def test_missing_and_duplicate_jobs_are_refused(self):
        self.record['jobs'].pop()
        with self.assertRaisesRegex(ValueError, 'jobs are missing'):
            self.check()
        self.record['jobs'].append(self.record['jobs'][-1])
        with self.assertRaisesRegex(ValueError, 'jobs are missing'):
            self.check()

    def test_failed_or_timed_out_job_cannot_hide_under_passed_status(self):
        for field, value in (('exit_code', 1), ('timed_out', True)):
            job = self.record['jobs'][0]
            original = job[field]
            with self.subTest(field=field):
                job[field] = value
                with self.assertRaisesRegex(ValueError, 'job did not succeed'):
                    self.check()
            job[field] = original

    def test_changed_qualification_source_is_refused(self):
        (self.root / 'bindings/mojolearn/tests/test_umap_surface.py').write_text('different test')
        with self.assertRaisesRegex(ValueError, 'source changed'):
            self.check()

    def test_stale_installed_binding_wrapper_version_and_mode_are_refused(self):
        installed = self.record['jobs'][-1]['installed']
        for field in ('binding_sha256', 'wrapper_sha256', 'version', 'mode', 'binding_mode_code'):
            original = installed[field]
            with self.subTest(field=field):
                installed[field] = 'wrong'
                with self.assertRaisesRegex(ValueError, 'artifact evidence differs'):
                    self.check()
            installed[field] = original

    def test_lower_tier_umap_binding_or_unrefused_run_is_refused(self):
        # DEVIATION 2490: a metrics binding outside identical/ is a packing defect.
        with zipfile.ZipFile(self.wheel, 'a') as archive:
            archive.writestr('mojolearn/_mojolearn_umap.so', b'stray fast umap')
        self.record['wheel_sha256'] = sha(self.wheel)
        with self.assertRaisesRegex(ValueError, 'identical-only binding in a lower tier'):
            self.check()
        self.setUp()
        fast_fit = next(job for job in self.record['jobs'] if job['name'] == 'fit-fast')['installed']
        for field, value in (('refused', False), ('refusal', 'some other error'),
                             ('wrapper_sha256', 'wrong'), ('version', '0.5.0')):
            original = fast_fit[field]
            with self.subTest(field=field):
                fast_fit[field] = value
                with self.assertRaisesRegex(ValueError, 'not refused by the installed wheel'):
                    self.check()
            fast_fit[field] = original

    def test_wrong_release_version_is_refused(self):
        self.record['expected_version'] = '0.5.0'
        with self.assertRaisesRegex(ValueError, 'release version'):
            self.check()

    # test_workflow_digest_refuses_replacement_before_recording_upload_hash ran the OLD release-provenance.yml's build
    # job steps (the old wheel's UMAP qualification); that job is gone with the old package's publication (lane
    # old-python-release, 2026-12-08). The case is at 78147d0095.


if __name__ == '__main__':
    unittest.main()
