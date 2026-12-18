# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""pytest setup of the mojolearn_capi tests: the package is importable from the checkout (python_capi/) when it is not
installed. The library is found through MOJOLEARN_LIB_DIR (see python_capi/README.md).

THE PACKAGE UNDER TEST (audit parity-tests, 2026-12-09). With MOJOLEARN_LIB_DIR set, the files' `mojolearn_capi` is
the checkout's source package over that library, as before. With it unset and the wheel installed (the verify smoke's
tests step, tools/ops/wheel_verify_smoke.sh, runs these files with `python -I` from an empty directory against the
installed package, MOJOLEARN_LIB_DIR unset), `mojolearn_capi` and every `mojolearn_capi.<name>` ARE the installed
`mojolearn` and `mojolearn.<name>` (the same module objects; the source tree's copy is never loaded beside them), so
the installed wheel and its own library are what the tests qualify. A checkout with neither keeps the source package
(its load error names MOJOLEARN_LIB_DIR).

PARALLEL PLAN: every test is independent (each makes its own estimators; no module state is shared between tests, no
file is written), so `pytest -n <cores>` (pytest-xdist) splits the cases over every core: the conformance replay is
one test per estimator case. One process per library column (CPU, a GPU column, fast) is the outer unit."""
import importlib
import importlib.abc
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

_SOURCE = "mojolearn_capi"


class _InstalledAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """`mojolearn_capi[.<name>]` answered by the installed `mojolearn[.<name>]` module itself."""

    def find_spec(self, name, path=None, target=None):
        if name == _SOURCE or name.startswith(_SOURCE + "."):
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        return importlib.import_module("mojolearn" + spec.name[len(_SOURCE):])

    def exec_module(self, module):
        pass  # the installed module is already executed


def _installed():
    """The installed `mojolearn` when the tests should take it: MOJOLEARN_LIB_DIR unset and a package importable that
    is not this checkout's source tree; else None."""
    if os.environ.get("MOJOLEARN_LIB_DIR") or _SOURCE in sys.modules:
        return None
    try:
        import mojolearn
    except ImportError:
        return None
    where = os.path.dirname(os.path.realpath(mojolearn.__file__))
    if where == os.path.realpath(os.path.join(_ROOT, _SOURCE)):
        return None  # an editable install of this checkout: the source package is the package under test
    return mojolearn


_PACKAGE = _installed()
if _PACKAGE is not None:
    sys.modules[_SOURCE] = _PACKAGE
    sys.meta_path.insert(0, _InstalledAlias())


# (2026-12-14: the `CONFORMANCE replayed R failed F` terminal summary went with test_conformance.py, the cases it
# counted; the C program's replay prints it now)
