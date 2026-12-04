# SPDX-License-Identifier: Apache-2.0
"""PolynomialCountSketch provider, seed and output-storage boundary."""
from std.python import Python, PythonObject
from bindings.py_balanced import py_type
from core.pcs_native_api import pcs_seed_word

# PCSConnection, pcs_run_draw and pcs_run_query (the door's draw and query) deleted in wave 4i, lane
# typed-core-L4: PolynomialCountSketch runs on the XNEIGHBORS member (core/xneighbors_member.mojo `_pc_fit`,
# `_pc_transform`); recoverable at the parent of the commit that removed them.


def pcs_seed_unpack(seed: PythonObject) raises -> Int:
    if py_type(seed) is not py_type(PythonObject(0)):
        raise Error("TypeError: PolynomialCountSketch random_state must resolve to a native int")
    ref cpy = Python().cpython()
    # Exact CPython ints may exceed Int/UInt64 and may be negative. Preserve
    # the native C mask before extracting the original low 32-bit word.
    var raw = cpy.lib.get_function[UInt64]("PyLong_AsUnsignedLongLongMask")(seed._obj_ptr)
    _ = seed
    return pcs_seed_word(raw)
