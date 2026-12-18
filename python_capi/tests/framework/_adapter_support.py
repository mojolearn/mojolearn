# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What the framework adapter tests share (lane parity-tests, 2026-12-09): the package under test, its adapter
modules, the byte comparisons and the child process of a test that needs a fresh interpreter.

Not a test file (no `test_` prefix): the tests import it by name (this directory's conftest.py puts it on sys.path;
python_capi/tests/conftest.py, which pytest loads first, chooses the package under test).

THE PACKAGE UNDER TEST. The installed wheel's `mojolearn` when it is installed (the wheel verify smoke's adapters step
runs these files with `python -I` against the installed package, tools/ops/wheel_verify_smoke.py ADAPTER_EXTRAS); in a
checkout without an install, the source package `mojolearn_capi` with its library from MOJOLEARN_LIB_DIR
(python_capi/README.md). The adapters are reached as `<package>.adapters.<name>` either way.

A CHILD PROCESS runs the installed package only (no PYTHONPATH, an empty working directory): the old tests'
PACKAGE_PARENT children put the old source tree on the path; these import what a user imports. In a checkout without
an install those tests skip with that reason."""
import importlib
import os
import subprocess
import sys

import pytest

try:
    import mojolearn as ml
    INSTALLED = True
except ImportError:  # a checkout without an install: the source package, its library from MOJOLEARN_LIB_DIR
    import mojolearn_capi as ml
    INSTALLED = False

#: the reason a child-process test skips in a checkout without an install
NEEDS_INSTALL = "needs the installed package (pip install the wheel)"


def adapter(name):
    """`mojolearn.adapters.<name>` of the package under test (imported on first use; the framework must be there)."""
    return importlib.import_module(ml.__name__ + ".adapters." + name)


def same(a, b):
    """The same bytes, shape and dtype (NumPy arrays or array-likes)."""
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def csr_parts(graph):
    """(indptr, indices, data) of a CSR graph: a SciPy matrix, a returned CSR record (attributes) or a returned
    (indptr, indices, data) tuple."""
    if hasattr(graph, "indptr"):
        return graph.indptr, graph.indices, graph.data
    if isinstance(graph, dict):
        return graph["indptr"], graph["indices"], graph["data"]
    indptr, indices, data = graph[0], graph[1], graph[2]
    return indptr, indices, data


def same_csr(a, b):
    """The same CSR graph: the same shape (when both carry one, as the old tests' _same_csr compared it), equal indptr
    and indices (as int64) and the same data bytes."""
    import numpy as np
    if hasattr(a, "shape") and hasattr(b, "shape") and tuple(a.shape) != tuple(b.shape):
        return False
    pa, pb = csr_parts(a), csr_parts(b)
    return (same(np.asarray(pa[0]).astype(np.int64), np.asarray(pb[0]).astype(np.int64))
            and same(np.asarray(pa[1]).astype(np.int64), np.asarray(pb[1]).astype(np.int64))
            and same(pa[2], pb[2]))


def child(code, tmp_path, env=None):
    """Run `code` in a fresh interpreter that imports the INSTALLED package: no PYTHONPATH, the working directory an
    empty temporary one (so no source tree is importable); `env`: extra environment variables. Skips in a checkout
    without an install."""
    if not INSTALLED:
        pytest.skip(NEEDS_INSTALL)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **(env or {}))
    env.pop("PYTHONPATH", None)
    return subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=env, capture_output=True, text=True,
                          timeout=600)
