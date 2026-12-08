# SPDX-License-Identifier: Apache-2.0
"""Release project classification and publishing graph regressions."""
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML not installed: these tests read the GitHub workflow YAML")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('gpu_release_projects_tested', ROOT / 'tools/gpu_release_projects.py')
projects = importlib.util.module_from_spec(spec)
spec.loader.exec_module(projects)


class ProjectClassification(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def wheel(self, profile='core-linux', *, version='1.2.3', name=None, tag='py3-none-manylinux_2_35_x86_64',
              split_marker=True, gpu_member=None, meta_marker=True):
        gp = projects.gpu_plugins
        if profile == 'core-linux':
            row = dict(wheel_name=gp.CORE_WHEEL_NAME, distribution=gp.CORE_DISTRIBUTION)
        elif profile in ('meta-linux', 'macos'):
            row = dict(wheel_name=gp.META_WHEEL_NAME, distribution=gp.META_DISTRIBUTION)
            if profile == 'macos' and tag == 'py3-none-manylinux_2_35_x86_64':
                tag = 'py3-none-macosx_13_0_arm64'
        else:
            row = gp.package(profile)
        path = self.root / f"{row['wheel_name']}-{version}-{tag}.whl"
        info = f"{row['wheel_name']}-{version}.dist-info"
        with zipfile.ZipFile(path, 'w') as z:
            z.writestr(f"{info}/METADATA",
                       f"Metadata-Version: 2.4\nName: {name or row['distribution']}\nVersion: {version}\n")
            if profile == 'core-linux' and split_marker:
                z.writestr(f"{info}/{gp.CORE_MARKER}", json.dumps(gp.core_marker(version)))
            if profile == 'meta-linux' and meta_marker:
                z.writestr(f"{info}/{gp.PLUGIN_MARKER}", json.dumps(gp.meta_marker(version)))
            if gpu_member:
                z.writestr(gpu_member, b'kernel')
        return path

    def test_core_and_meta_wheel_names(self):
        self.assertEqual(projects.wheel_prefix('core'), 'mojolearn_core')
        self.assertEqual(projects.wheel_prefix('core-linux'), 'mojolearn_core')
        self.assertEqual(projects.wheel_prefix('meta-linux'), 'mojolearn')
        self.assertTrue(self.wheel().name.startswith('mojolearn_core-1.2.3-'))
        self.assertTrue(self.wheel('meta-linux').name.startswith('mojolearn-1.2.3-'))

    def test_prepared_linux_core_cannot_bypass_permanent_split(self):
        with self.assertRaisesRegex(ValueError, 'split-package marker'):
            projects.classify([self.wheel(split_marker=False)])
        for path in ('mojolearn/cuda/sm_89/x.so', 'mojolearn/cuda_native/sm_89/x.so',
                     'mojolearn/hip_native/gfx942/x.so', 'mojolearn/cuda_ptx/sm_80/x.so',
                     'mojolearn/_mojolearn_rf.so'):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'GPU payload member'):
                projects.classify([self.wheel(gpu_member=path)])
        result = projects.classify([self.wheel(gpu_member='mojolearn/host/forest.so')])
        self.assertTrue(result['core'])
        self.assertFalse(result['mojolearn'])
        with self.assertRaisesRegex(ValueError, 'Linux wheels only'):
            projects.classify([self.wheel(tag='py3-none-macosx_13_0_arm64', split_marker=False)])

    def test_linux_meta_wheel_is_file_free_and_marked(self):
        result = projects.classify([self.wheel('meta-linux')])
        self.assertTrue(result['mojolearn'])
        self.assertFalse(result['core'])
        self.assertEqual(projects.gpu_plugins.meta_marker('1.2.3')['requires'],
                         ['mojolearn-core==1.2.3', 'mojolearn-nvidia==1.2.3', 'mojolearn-amd==1.2.3'])
        with self.assertRaisesRegex(ValueError, 'aggregate marker'):
            projects.classify([self.wheel('meta-linux', meta_marker=False)])
        with self.assertRaisesRegex(ValueError, 'carries files'):
            projects.classify([self.wheel('meta-linux', gpu_member='mojolearn/__init__.py')])
        # the old combined core (a Linux mojolearn wheel with files and the core marker) is no meta wheel
        old = self.root / 'mojolearn-1.2.3-py3-none-manylinux_2_35_x86_64.whl'
        with zipfile.ZipFile(old, 'w') as z:
            z.writestr('mojolearn-1.2.3.dist-info/METADATA', 'Metadata-Version: 2.4\nName: mojolearn\nVersion: 1.2.3\n')
            z.writestr(f'mojolearn-1.2.3.dist-info/{projects.gpu_plugins.CORE_MARKER}',
                       json.dumps(projects.gpu_plugins.core_marker('1.2.3')))
        with self.assertRaisesRegex(ValueError, 'aggregate marker'):
            projects.classify([old])

    def test_complete_default_and_exact_github_outputs(self):
        wheels = ([self.wheel(), self.wheel('meta-linux')]
                  + [self.wheel(r['profile']) for r in projects.gpu_plugins.distribution_rows()])
        result = projects.classify(wheels, version='1.2.3', require_complete=True)
        self.assertTrue(result['core'])
        self.assertTrue(result['mojolearn'])
        self.assertEqual(result['plugins'], ['amd', 'nvidia'])
        # the NVIDIA wheel carries its PTX set (2026-11-05): no payload project
        self.assertEqual(result['payloads'], [])
        parsed = {key: json.loads(value) for key, value in
                  (line.split('=', 1) for line in projects.github_outputs(result).splitlines())}
        self.assertEqual(list(parsed), ['core', 'mojolearn', 'plugins', 'payloads'])
        self.assertEqual(parsed['payloads'], result['payloads'])
        self.assertIs(parsed['mojolearn'], True)
        output = self.root / 'output'
        with patch.dict(os.environ, GITHUB_OUTPUT=str(output)):
            self.assertEqual(projects.main([str(self.root), '--require-complete', '--github-output']), 0)
        self.assertEqual(output.read_text(), projects.github_outputs(result))

    def test_complete_needs_the_core_and_the_linux_meta_wheel(self):
        packages = [self.wheel(r['profile']) for r in projects.gpu_plugins.distribution_rows()]
        core, meta = self.wheel(), self.wheel('meta-linux')
        for subset in ([core] + packages, [meta] + packages, [core, self.wheel('macos')] + packages):
            with self.subTest(subset=[p.name for p in subset]), \
                    self.assertRaisesRegex(ValueError, 'complete Linux release'):
                projects.classify(subset, require_complete=True)

    def test_partial_payload_and_aggregate_dispatches(self):
        for profile, role in (('amd', 'plugins'), ('nvidia', 'plugins')):
            wheel = self.wheel(profile)
            result = projects.classify([wheel])
            self.assertFalse(result['core'])
            self.assertFalse(result['mojolearn'])
            self.assertEqual(result[role], [profile])
            with self.assertRaisesRegex(ValueError, 'complete Linux release'):
                projects.classify([wheel], require_complete=True)

    def test_macos_only_and_multiple_core_platforms(self):
        result = projects.classify([self.wheel('macos', gpu_member='mojolearn/_mojolearn_rf.so')])
        self.assertTrue(result['mojolearn'])
        self.assertFalse(result['core'])
        result = projects.classify([self.wheel('macos'), self.wheel(), self.wheel('meta-linux')])
        self.assertTrue(result['core'])
        self.assertTrue(result['mojolearn'])
        self.assertEqual(result['plugins'], [])
        self.assertEqual(result['payloads'], [])

    def test_retired_unknown_empty_duplicate_and_mixed_versions_fail(self):
        # The old experimental PTX80 name and, since 2026-11-05, the PTX dependency
        # mojolearn-nvidia-ptx are retired: the NVIDIA wheel carries its PTX set.
        for stem in ('mojolearn_nvidia_ptx80', 'mojolearn_nvidia_ptx'):
            retired = self.root / f'{stem}-1.2.3-py3-none-manylinux_2_35_x86_64.whl'
            retired.write_bytes(b'')
            with self.subTest(stem=stem), self.assertRaisesRegex(ValueError, 'unknown GPU release project'):
                projects.classify([retired])
        with self.assertRaisesRegex(ValueError, 'unknown GPU release profile'):
            projects.wheel_prefix('nvidia-ptx80')
        with self.assertRaisesRegex(ValueError, 'unknown'):
            projects.classify([self.root / 'other-1.2.3-py3-none-any.whl'])
        with self.assertRaisesRegex(ValueError, 'no wheels'):
            projects.classify([])
        one = self.wheel('nvidia')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            projects.classify([one, one])
        with self.assertRaisesRegex(ValueError, 'versions disagree'):
            projects.classify([one, self.wheel(version='9.0.0')])
        with self.assertRaisesRegex(ValueError, 'expected version'):
            projects.classify([one], version='9.0.0')

    def test_vendor_budgets_and_architecture_projects_not_released(self):
        # gpu_plugins.wheel_size_limit was deleted as dead (ebdd7cd133); its asserts went with it
        for profile in ('nvidia-sm89', 'nvidia-sm90', 'amd-gfx942'):
            with self.assertRaisesRegex(ValueError, 'unknown'):
                projects.wheel_prefix(profile)

    def test_names_are_registry_normalized_and_metadata_bound(self):
        self.assertEqual(projects.wheel_prefix('nvidia'), 'mojolearn_nvidia')
        self.assertEqual(projects.wheel_prefix('amd'), 'mojolearn_amd')
        with self.assertRaisesRegex(ValueError, 'unknown'):
            projects.wheel_prefix('../nvidia')
        with self.assertRaisesRegex(ValueError, 'metadata disagree'):
            projects.classify([self.wheel('nvidia', name='mojolearn-amd')])


class PublishingGraph(unittest.TestCase):
    """release-provenance.yml publishes the C library's release (lane old-python-release, 2026-12-08): the candidate's
    exact bytes, the core first, then the two vendors, then mojolearn, each from its own Trusted Publisher environment.
    (The old graph's cases, its alpha route, payloads, plugins and ledger admission, are at 78147d0095.)"""

    @classmethod
    def setUpClass(cls):
        cls.workflow = yaml.safe_load((ROOT / '.github/workflows/release-provenance.yml').read_text())
        cls.jobs = cls.workflow['jobs']

    def run_of(self, job):
        return '\n'.join(step.get('run', '') for step in self.jobs[job]['steps'])

    def test_core_then_vendors_then_mojolearn(self):
        self.assertIn('publish_core', self.jobs['publish_vendors']['needs'])
        self.assertIn('publish_vendors', self.jobs['publish']['needs'])
        self.assertNotIn('publish_vendors', self.jobs['publish_core']['needs'])
        self.assertNotIn('publish', self.jobs['publish_core']['needs'])
        for job in ('publish_core', 'publish_vendors', 'publish'):
            self.assertIn('candidate', self.jobs[job]['needs'])
        self.assertIn('imports', self.jobs['publish_core']['needs'])
        self.assertEqual(self.jobs['publish_core']['environment']['name'], '${{ inputs.publish }}-core')
        self.assertEqual(self.jobs['publish_vendors']['environment']['name'], '${{ inputs.publish }}-${{ matrix.plugin }}')
        self.assertEqual(self.jobs['publish_vendors']['strategy']['matrix']['plugin'], ['nvidia', 'amd'])
        self.assertEqual(self.jobs['publish']['environment']['name'], '${{ inputs.publish }}')

    def test_only_publication_jobs_hold_the_token_and_each_uploads_gated_bytes(self):
        for name, job in self.jobs.items():
            holds = (job.get('permissions') or {}).get('id-token') == 'write'
            self.assertEqual(holds, name in ('publish_core', 'publish_vendors', 'publish'), name)
            if holds:
                self.assertIn('sha256sum -c', self.run_of(name))
                upload = next(i for i, s in enumerate(job['steps']) if 'gh-action-pypi-publish' in s.get('uses', ''))
                self.assertEqual(upload, len(job['steps']) - 1)
        check = self.run_of('candidate')
        self.assertIn('MANIFEST_SHA256', check)
        self.assertIn('tools/ops/capi_wheel.py audit', check)

    def test_nothing_of_the_old_package_is_built_or_read(self):
        text = (ROOT / '.github/workflows/release-provenance.yml').read_text().split('\nname:', 1)[1]
        for word in ('bindings/', 'merged_build', 'pack_wheel', 'mojo build', 'pixi', 'identity_lanes',
                     'gpu_release_projects', 'portable_math'):
            self.assertNotIn(word, text)

    def test_every_workflow_shell_block_parses(self):
        for name, job in self.jobs.items():
            for step in job.get('steps', []):
                script = step.get('run')
                if not script or step.get('shell', 'bash').startswith('python'):
                    continue
                script = re.sub(r'\$\{\{.*?\}\}', 'fixture', script, flags=re.S)
                result = subprocess.run(['bash', '-n'], input=script, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, f"{name}/{step.get('name')}: {result.stderr}")


if __name__ == '__main__':
    unittest.main()
