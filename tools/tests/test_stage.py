# SPDX-License-Identifier: Apache-2.0
"""tools/ops/stage.py, the core's source closure reader (moved from packaging/native/ with packaging/native's deletion):
a closure that imports Python or names a module it cannot resolve is refused, and the C library's own closure stays
inside the import roots.

    python3 -m pytest -q tools/tests/test_stage.py
"""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("stage", ROOT / "tools" / "ops" / "stage.py")
stage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage)


class ClosureTests(unittest.TestCase):
    def test_python_dependency_refuses_the_closure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'api.mojo').write_text('from python import Python\n')
            with self.assertRaisesRegex(ValueError, 'Python runtime'):
                stage.sources(root, ['api.mojo'])

    def test_missing_dependency_refuses_the_closure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'api.mojo').write_text('from missing.module import a\n')
            with self.assertRaisesRegex(ValueError, 'unresolved import'):
                stage.sources(root, ['api.mojo'])
            (root / 'missing').mkdir()
            (root / 'missing/__init__.mojo').write_text('')
            with self.assertRaisesRegex(ValueError, 'unresolved import'):
                stage.sources(root, ['api.mojo'])

    def test_an_adapter_tree_refuses_the_closure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'capi').mkdir()
            (root / 'capi/x.mojo').write_text('')
            (root / 'api.mojo').write_text('from capi.x import a\n')
            with self.assertRaisesRegex(ValueError, 'adapter dependency'):
                stage.sources(root, ['api.mojo'])

    def test_the_c_library_closure_stays_in_the_import_roots(self):
        paths = stage.sources(stage.SRC, ['capi/mojolearn_core_capi.mojo'],
                              adapter_tops=set(stage.ADAPTER_TOPS) - {'capi'}, also=(stage.ROOT,))
        self.assertIn(stage.SRC / 'capi/mojolearn_core_capi.mojo', paths)
        for p in paths:
            stage.rel_of(p, (stage.SRC, stage.ROOT))  # raises when a file is outside both


if __name__ == '__main__':
    unittest.main()
