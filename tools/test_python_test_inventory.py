import subprocess
import sys
from pathlib import Path
from python_test_inventory import inventory


def test_inventory_never_imports_gate_and_covers_each_file(tmp_path):
    files = {
        'test_function.py': 'def test_something(): pass\n',
        'test_class.py': 'import unittest\nclass Something(unittest.TestCase): pass\n',
        'test_gate.py': 'import pytest\nraise SystemExit(0)\n',
        'test_direct.py': 'from unittest import TestCase\nclass Something(TestCase): pass\n',
    }
    for name, source in files.items():
        (tmp_path / name).write_text(source)
    result = inventory(tmp_path)
    assert [p.name for p in result['gates']] == ['test_gate.py']
    assert len(result['pytest']) == 3
    assert {p.name for paths in result.values() for p in paths} == set(files)


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'tools' / 'run_tool_tests.sh'


def _runner(tmp_path, *args, **env):
    """tools/run_tool_tests.sh over files of tmp_path, this interpreter, its logs under tmp_path/out."""
    full = dict(__import__('os').environ, MOJOLEARN_TEST_PY=sys.executable, MOJOLEARN_TEST_WORKERS='2',
                MOJOLEARN_TOOL_TESTS_OUT=str(tmp_path / 'out'), **env)
    return subprocess.run(['bash', str(RUNNER), *args], capture_output=True, text=True, env=full, cwd=ROOT)


def test_the_one_runner_preserves_a_pytest_failure_and_runs_a_gate(tmp_path):
    # lane w520-c1 (C9): tools/run_python_tests.py is folded into tools/run_tool_tests.sh; its module gates, which it
    # said ran through a check_python_gates.py that did not exist, now run as scripts
    (tmp_path / 'test_failure.py').write_text('def test_failure(): assert False\n')
    (tmp_path / 'test_gate.py').write_text('raise SystemExit(3)\n')
    run = _runner(tmp_path, str(tmp_path / 'test_failure.py'), str(tmp_path / 'test_gate.py'))
    assert run.returncode == 1, run.stdout + run.stderr
    assert 'TOOL-TESTS passed=0 failed=2' in run.stdout and 'INTERNALERROR' not in run.stdout
    assert 'script rc 3' in run.stdout


def test_the_python_suite_keeps_the_library_settings_and_names_its_line(tmp_path):
    (tmp_path / 'test_env.py').write_text(
        'import os\ndef test_env():\n    assert os.environ["MOJOLEARN_LIB_DIR"] == "/the/lib"\n'
        '    assert os.environ["MOJOLEARN_RUNTIME_LIB_DIR"]\n')
    run = _runner(tmp_path, '--suite', 'python', str(tmp_path / 'test_env.py'), MOJOLEARN_LIB_DIR='/the/lib')
    assert run.returncode == 0, run.stdout + run.stderr
    assert 'PYTHON-TESTS passed=1 failed=0' in run.stdout
    bad = _runner(tmp_path, '--suite', 'nope')
    assert bad.returncode == 2 and '--suite tools|python' in bad.stderr


def test_the_tools_suite_scrubs_the_job_settings(tmp_path):
    (tmp_path / 'test_scrub.py').write_text(
        'import os\ndef test_scrub():\n    assert "MOJOLEARN_LIB_DIR" not in os.environ\n')
    run = _runner(tmp_path, str(tmp_path / 'test_scrub.py'), MOJOLEARN_LIB_DIR='/the/lib')
    assert run.returncode == 0, run.stdout + run.stderr


def test_serial_files_and_the_installed_bootstrap(tmp_path):
    from python_test_inventory import INSTALLED_BOOTSTRAP, serial_files
    (tmp_path / 'test_a.py').write_text('def test_a(): pass\n')
    (tmp_path / 'test_b.py').write_text('import pytest\n@pytest.mark.serial\ndef test_b(): pass\n')
    assert [p.name for p in serial_files(sorted(tmp_path.glob('test_*.py')))] == ['test_b.py']
    assert 'refusing source runtime' in INSTALLED_BOOTSTRAP and 'pytest.main' in INSTALLED_BOOTSTRAP
    assert not (ROOT / 'tools' / 'run_python_tests.py').exists()
