# SPDX-License-Identifier: Apache-2.0
"""pytest setup of the mojolearn_capi tests: the package is importable from the checkout (python_capi/) when it is not
installed. The library is found through MOJOLEARN_LIB_DIR (see python_capi/README.md).

PARALLEL PLAN: every test is independent (each makes its own estimators; no module state is shared between tests, no
file is written), so `pytest -n <cores>` (pytest-xdist) splits the cases over every core: the conformance replay is
one test per estimator case. One process per library column (CPU, a GPU column, fast) is the outer unit."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
