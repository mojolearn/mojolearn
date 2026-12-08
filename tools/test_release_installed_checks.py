"""Release command orchestration only: fake native work, real shell failures."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class InstalledSupplementTests(unittest.TestCase):
    def run_gate(self, failure=''):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / 'tools'
            tools.mkdir()
            shutil.copyfile(Path(__file__).with_name('release_installed_checks.sh'),
                            tools / 'release_installed_checks.sh')
            (tools / 'release_linux_surface_qualification.sh').write_text('exit 0\n')
            (root / 'commit.txt').write_text('a' * 40 + '\n')
            out = root / 'output'
            venv = out / 'venv/bin'
            venv.mkdir(parents=True)
            python = venv / 'python'
            python.write_text('#!' + sys.executable + '\n' + '''
import json, os, sys
args = sys.argv[1:]
stage = 'verifier'
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps(dict(stage=stage, args=args, cwd=os.getcwd(),
                           pythonpath=os.environ.get('PYTHONPATH'),
                           gate_commit=os.environ.get('MOJOLEARN_GATE_COMMIT'))) + '\\n')
sys.exit(17 if stage == os.environ.get('FAIL_STAGE') else 0)
''')
            python.chmod(0o755)
            commands = root / 'commands'
            commands.mkdir()
            # Replace platform-specific affinity/timeout/path commands. The
            # release script still executes env and its own fail-fast shell.
            for name, body in {
                'python3': 'printf "0,1\\n"',
                'taskset': 'exit 0',
                'realpath': '[ "$1" != -m ] || shift\nprintf "%s\\n" "$1"',
                'timeout': 'shift 3\nexec "$@"',
            }.items():
                path = commands / name
                path.write_text('#!/bin/sh\n' + body + '\n')
                path.chmod(0o755)
            log = root / 'calls.jsonl'
            env = dict(os.environ, PATH=str(commands) + os.pathsep + os.environ['PATH'],
                       CALL_LOG=str(log), FAIL_STAGE=failure, PYTHONPATH='/must-be-removed')
            result = subprocess.run(['bash', str(tools / 'release_installed_checks.sh'),
                'qualify-release-linux3', str(root / 'wheel.whl'), 'digest', 'cuda',
                str(out), str(root / 'proofs'), 'sm_90a'], env=env,
                capture_output=True, text=True)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            return result, (out / 'exit_code').read_text().strip(), calls

    # The old-package lane columns and UMAP replay stages are deleted with the old Python verify (at 838ad63a2e);
    # the script keeps the surface gate and the verifier-CLI check.
    def test_runs_the_verifier_check_after_the_surface_gate(self):
        result, marker, calls = self.run_gate()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(marker, '0')
        self.assertEqual([c['stage'] for c in calls], ['verifier'])
        call = calls[0]
        self.assertTrue(call['args'][0].endswith('/tools/qualify_verifier_wheel.py'))
        self.assertTrue(call['cwd'].endswith('/output'))
        self.assertEqual(call['gate_commit'], 'a' * 40)
        self.assertEqual(call['args'][call['args'].index('--expected-source-commit') + 1], 'a' * 40)

    def test_a_verifier_failure_invalidates_surface_success(self):
        result, marker, calls = self.run_gate('verifier')
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertEqual(marker, '1')
        self.assertEqual(calls[-1]['stage'], 'verifier')


if __name__ == '__main__':
    unittest.main()
