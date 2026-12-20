"""Classify tests without importing (and accidentally executing) module gates."""
import ast
from pathlib import Path


def inventory(root):
    suites = {'pytest': [], 'gates': []}
    for path in sorted(Path(root).glob('test_*.py')):
        tree = ast.parse(path.read_text(), filename=str(path))
        has_tests = any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith('test_')
            or isinstance(node, ast.ClassDef) and (
                node.name.startswith('Test') or any(
                    isinstance(base, ast.Attribute) and base.attr == 'TestCase'
                    or isinstance(base, ast.Name) and base.id == 'TestCase'
                    for base in node.bases))
            for node in tree.body)
        suites['pytest' if has_tests else 'gates'].append(path)
    return suites


SERIAL_MARK = 'pytest.mark.serial'


def serial_files(paths):
    """Files that mark tests `serial`, found by text like the inventory (never imported)."""
    return [p for p in paths if SERIAL_MARK in Path(p).read_text(errors='replace')]


#: THE INSTALLED-RUNTIME BOOTSTRAP: `python -I -c INSTALLED_BOOTSTRAP <tests root> <pytest args>`. It preloads
#: the installed runtime (the shipped wheel's package, `mojolearn`) under isolated Python and refuses a runtime from
#: the source tree, then runs pytest. The shipped adapter's tests (python_capi/tests) are not a package, so no test
#: namespace is attached. Used by tools/ops/wheel_verify_smoke.py (one process per test file); it lived in
#: tools/run_python_tests.py until that runner was folded into tools/run_tool_tests.sh --suite python (lane w520-c1).
INSTALLED_BOOTSTRAP = '''import pathlib, sys
import mojolearn, pytest
root = pathlib.Path(sys.argv.pop(1)).resolve()
runtime = pathlib.Path(mojolearn.__file__).resolve()
if root.parent in runtime.parents:
    raise SystemExit('refusing source runtime in installed qualification')
print('Installed runtime:', runtime, flush=True)
raise SystemExit(pytest.main(sys.argv[1:]))
'''
