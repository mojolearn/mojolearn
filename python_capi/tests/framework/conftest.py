# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""pytest setup of the framework adapter tests: this directory on sys.path, so the tests import their helpers
(_adapter_support, _anndata_data) by name under --import-mode=importlib. The package under test is chosen by
python_capi/tests/conftest.py, which pytest loads before this one (python_capi/pyproject.toml holds the pytest
settings, so python_capi/ is the rootdir)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
