"""Exercise the publisher's receipt staging and dispatch without external writes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import check_light_release as gate

ROOT = Path(__file__).resolve().parents[1]


class PublishCommandTests(unittest.TestCase):
    def invoke(self, platform, receipt=True, failed=False, artifact_source=None, full=False, split=None, preverified=False,
               meta=False, ledger=True, admission_failed=False):
        with tempfile.TemporaryDirectory(prefix='release publish ') as directory:
            root = Path(directory)
            for name in ('bin', 'bindings/mojolearn', 'tools', 'packaging'):
                (root / name).mkdir(parents=True)
            (root / 'bindings/mojolearn/_version.py').write_text('__version__ = "0.8.9"\n')
            for script in ('check_light_release.py', 'qualify_verifier_wheel.py'):
                shutil.copy(ROOT / 'tools' / script, root / 'tools')
            # Route/staging tests mock only the admission subprocess. The real
            # canonical ledger, off-machine resolver and archive validation are
            # exercised independently in test_release_publish_admission.py.
            (root / 'tools/release_publish_admission.py').write_text(
                'import json,sys\nfrom pathlib import Path\n'
                + ('raise SystemExit("canonical release ledger blocks publication")\n' if admission_failed else '')
                + 'if sys.argv[1] == "bundle":\n'
                  '    Path(sys.argv[sys.argv.index("--output")+1]).write_bytes(b"test private bundle")\n'
                  '    print(json.dumps({"version":"0.8.9"}))\n')
            (root / 'requirements.json').write_text('{}')
            shutil.copy(ROOT / 'bindings/mojolearn/gpu_plugins.py', root / 'bindings/mojolearn')
            # This is a staging/dispatch test, not native artifact admission.
            (root / 'bindings/verify_alpha_artifacts.py').write_text('print("{}")\n')
            source = 'a' * 40
            # Linux: the core is mojolearn_core-* (2026-10-20); macOS: the one complete mojolearn-*
            wheel = root / ('mojolearn_core-0.8.9-py3-none-manylinux_2_35_x86_64.whl' if platform == 'linux'
                            else 'mojolearn-0.8.9-py3-none-macosx_11_0_arm64.whl')
            with zipfile.ZipFile(wheel, 'w') as archive:
                archive.writestr('mojolearn/identity_columns/COMMIT', source)
            if meta:
                # the file-free Linux mojolearn: only its .dist-info
                wheel = root / 'mojolearn-0.8.9-py3-none-manylinux_2_35_x86_64.whl'
                with zipfile.ZipFile(wheel, 'w') as archive:
                    archive.writestr('mojolearn-0.8.9.dist-info/METADATA', 'Name: mojolearn\n')
            plugins, vendor = [], 'cuda' if platform == 'linux' else 'metal'
            if split:
                # a split plugin publishes alone; the receipt installed it beside the core
                core, vendor = wheel, {'nvidia': 'cuda', 'amd': 'hip'}[split]
                wheel = root / f'mojolearn_{split}-0.8.9-py3-none-manylinux_2_35_x86_64.whl'
                with zipfile.ZipFile(wheel, 'w') as archive:
                    archive.writestr(f'mojolearn/{vendor}/x/_mojolearn_knn.so', 'inert')
                    archive.writestr(f'mojolearn_{split}-0.8.9.dist-info/LINUX_PAYLOAD.json', json.dumps({'source_commit': source}))
                plugins = [dict(wheel='/box/' + wheel.name, wheel_sha256=gate.digest(wheel))]
            report = root / 'results.json'
            report.write_text(json.dumps(dict(status='FAILED' if failed else 'PASSED',
                scope='expanded', release_qualified=False, source_commit=source,
                wheel=str(core if split else wheel), wheel_sha256=gate.digest(core if split else wheel),
                plugins=plugins, installed={'vendor': vendor, 'gpu_arch': 'gfx942' if vendor == 'hip' else 'sm_89'},
                expanded={'scope': 'expanded'},
                jobs=[dict(name=name, exit_code=0) for name in sorted(gate.JOBS)])))
            scripts = {
                'git': '#!/bin/sh\nif [ "$1" = rev-parse ]; then echo ' + ('b' * 40 if artifact_source else source) + '; fi\n',
                'gh': '#!/bin/sh\nprintf "%s\\n" "$*" >> "$COMMAND_RECORD"\n'
                      'if [ "$1 $2" = "release view" ]; then exit 1; fi\n'
                      'if [ "$1 $2" = "run list" ]; then case "$*" in *"--branch alpha-api-0.8.9-test"*) echo 42 ;; *) echo 99 ;; esac; fi\n',
                'sleep': '#!/bin/sh\nexit 0\n',
            }
            for name, content in scripts.items():
                path = root / 'bin' / name
                path.write_text(content)
                path.chmod(0o755)
            (root / 'bin/python3').symlink_to(sys.executable)
            env = {k: v for k, v in os.environ.items() if not k.startswith('MOJOLEARN_')}
            env.update(PATH=str(root / 'bin') + os.pathsep + env['PATH'],
                       MOJOLEARN_REPO=str(root), COMMAND_RECORD=str(root / 'commands'))
            if ledger:
                env['MOJOLEARN_REQUIREMENTS_LEDGER'] = str(root / 'requirements.json')
            if artifact_source is not None:
                env['MOJOLEARN_ARTIFACT_SOURCE_COMMIT'] = artifact_source
            command = ['bash', str(ROOT / 'bindings/pypi/release_linux_publish.sh'), str(wheel),
                       'alpha-api-0.8.9-test', 'none', str(root / 'work')]
            if receipt:
                command.extend(['--light-smoke', str(report)])
            if full:
                command.append('--full')
            if preverified:
                command.append('--preverified')
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=15)
            record = root / 'commands'
            calls = record.read_text() if record.exists() else ''
            manifest_path = root / 'work/artifact/alpha-manifest.json'
            manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            return result, calls, manifest

    def test_missing_or_failed_canonical_ledger_never_reaches_github(self):
        for options in ({"ledger": False}, {"admission_failed": True}):
            with self.subTest(options=options):
                result, calls, _ = self.invoke('linux', **options)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(calls, '')

    def test_both_platforms_stage_receipt_and_select_their_light_batch(self):
        for platform in ('linux', 'macos'):
            with self.subTest(platform=platform):
                result, calls, manifest = self.invoke(platform)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('validation_profile=light', calls)
                self.assertIn('run watch 42 --exit-status', calls)
                self.assertIn('--event workflow_dispatch --created >=', calls)
                self.assertIn('light_platform=' + platform, calls)
                self.assertIn('light-smoke-' + platform + '.json', calls)
                self.assertEqual(manifest['light_smoke']['source_commit'], 'a' * 40)

    def test_a_split_plugin_publishes_alone_on_its_own_vendors_receipt(self):
        for split in ('nvidia', 'amd'):
            with self.subTest(split=split):
                result, calls, manifest = self.invoke('linux', split=split)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(list(manifest['files']), [f'mojolearn_{split}-0.8.9-py3-none-manylinux_2_35_x86_64.whl'])
                self.assertIn('light_platform=linux', calls)
                self.assertIn(f'--title mojolearn-{split} 0.8.9 linux', calls)
                self.assertIn(f'pip install mojolearn-{split} installs it with mojolearn-core', calls)
                self.assertNotIn('the Linux core 0.8.9 requires it', calls)
                self.assertNotIn('mojolearn[', calls)

    def test_the_core_publishes_as_mojolearn_core(self):
        result, calls, manifest = self.invoke('linux')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(list(manifest['files']), ['mojolearn_core-0.8.9-py3-none-manylinux_2_35_x86_64.whl'])
        self.assertIn('--title mojolearn-core 0.8.9 linux', calls)
        self.assertIn('with no vendor dependency', calls)

    def test_the_file_free_linux_mojolearn_publishes_preverified(self):
        result, calls, manifest = self.invoke('linux', receipt=False, preverified=True, meta=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(list(manifest['files']), ['mojolearn-0.8.9-py3-none-manylinux_2_35_x86_64.whl'])
        self.assertIn('--title mojolearn 0.8.9 linux', calls)
        self.assertIn('a file-free wheel requiring mojolearn-core, mojolearn-nvidia and mojolearn-amd', calls)
        self.assertNotIn('light_smoke', manifest)

    def test_failed_smoke_never_reaches_github(self):
        result, calls, _ = self.invoke('linux', failed=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('installed smoke did not pass', result.stderr)
        self.assertEqual(calls, '')

    def test_updated_tools_keep_the_original_artifact_source(self):
        result, calls, manifest = self.invoke('macos', artifact_source='a' * 40)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(manifest['light_smoke']['source_commit'], 'a' * 40)
        self.assertIn('artifact_source_commit=' + 'a' * 40, calls)
        self.assertIn('--target ' + 'b' * 40, calls)

    def test_invalid_artifact_source_stops_before_external_calls(self):
        result, calls, manifest = self.invoke('linux', artifact_source='not-a-sha')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('full lowercase commit SHA', result.stderr)
        self.assertEqual(calls, '')
        self.assertEqual(manifest, {})

    def test_no_route_flag_refuses_before_external_calls(self):
        # Until 0.8.12 an omitted flag silently chose the full route.
        result, calls, manifest = self.invoke('linux', receipt=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('the light route is the default', result.stderr)
        self.assertEqual(calls, '')
        self.assertEqual(manifest, {})

    def test_full_route_is_opt_in(self):
        result, calls, manifest = self.invoke('linux', receipt=False, full=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('validation_profile=full', calls)
        self.assertNotIn('light_smoke', manifest)

    def test_preverified_route_records_merged_checks_and_attaches_no_receipt(self):
        # tools/release.py's default since 2026-10-13: no installed smoke, qualification_reuse instead
        for platform in ('linux', 'macos'):
            with self.subTest(platform=platform):
                result, calls, manifest = self.invoke(platform, receipt=False, preverified=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('validation_profile=preverified', calls)
                self.assertIn('light_platform=' + platform, calls)
                self.assertIn('artifact_source_commit=' + 'a' * 40, calls)
                self.assertNotIn('light-smoke-', calls)
                self.assertNotIn('light_smoke', manifest)
                self.assertEqual(manifest['qualification_reuse'], {
                    'source_commit': 'a' * 40, 'basis': 'completed checks on merged main',
                    'new_runtime_verification': False})

if __name__ == '__main__':
    unittest.main()
