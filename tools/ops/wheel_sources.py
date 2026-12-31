# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PYTHON PACKAGE'S OWN SOURCE FILES: which files of python_capi/mojolearn_capi a wheel carries besides its data
files and libraries (tools/ops/capi_wheel.py `adapter_files`).

A file of its own because capi_wheel.py is an input of every library's build key and of every verify key
(tools/ops/capi_split.py KEY_BUILD: its `relocate` rewrites the shipped libraries), while what is listed here changes no
library's byte: a kind of source file added to the package is a row here, and rebuilds and re-verifies nothing.

Serial: one directory walk."""

#: the names and patterns, below the package's directory: the modules, and what type checkers read (the stubs of the
#: public modules and the marker that says the package has them)
SOURCES = ("*.py", "*.pyi", "py.typed")


def adapter_files(adapter):
    """Every source file of the package at `adapter` (a Path), sorted, its subpackages included."""
    found = {p for pattern in SOURCES for p in adapter.rglob(pattern)}
    return sorted(p for p in found if p.is_file() and "__pycache__" not in p.parts)
