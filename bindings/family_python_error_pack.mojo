# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The error-to-Python-exception mapping that the causal, mixed-models and seqmc family doors each carried as an
identical copy (lane purge-classical, 2026-12-03: one body). UNPACK/PACK boundary code only."""
from std.python._cpython import PyObjectPtr
from bindings.py_error_raise import (
    native_error_raise, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
)


def family_python_error(var error: Error) -> PyObjectPtr:
    """The Python exception of a family door's error: the class its text names, once without the prefix (ValueError for a
    text that names none)."""
    # B3 (typed-core-L4 wave 2): the same rungs as the hand ladder this replaced (pending, TypeError,
    # NotImplementedError, AttributeError, ImportError, RuntimeError, then ValueError without its prefix).
    return native_error_raise(error, ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME)
