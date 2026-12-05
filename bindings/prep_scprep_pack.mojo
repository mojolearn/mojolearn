# SPDX-License-Identifier: Apache-2.0
"""The count-data transformers' CSR result PACK (lane pyout-w5-L6, wave 5b): `_i32_out`, `_copy_i32`, `_csr_matrix`
moved unchanged from the count-data door (bindings/prep_scprep_native_door.mojo, which imports them back) so that a
public adapter over the Prep member (providers/python/prep_sc_pointwise_public_door.mojo) builds a CSR result as the
door did, without a module cycle. A leaf: it imports no preprocessing door.

SERIAL BY NATURE: one result's PACK (two structure copies, as the door's).
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_call
from bindings.classical_arrays_door import classical_address
from bindings.family_common_pack import family_array

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def _i32_out(count: Int, context: PythonObject) raises -> PythonObject:
    return family_array(Python.tuple(count), "<i4", context["output_context"])


def _copy_i32(source: PythonObject, count: Int, context: PythonObject) raises -> PythonObject:
    """A fresh int32 Array holding `count` words of the int32 vector `source` (a CSR result's structure is its
    own, never the caller's arrays)."""
    var result = _i32_out(count, context)
    if count > 0:
        var dest = _I32P(unsafe_from_address=Int(py=classical_address(result)))
        unsafe_memcpy(dest=dest, src=_I32P(unsafe_from_address=Int(py=classical_address(source))), count=count)
    _ = source
    return result


def _csr_matrix(cls: PythonObject, data: PythonObject, indices: PythonObject, indptr: PythonObject, n: Int,
                d: Int) raises -> PythonObject:
    """PACK of a CSR result: the caller's own sparse class built from the three finished buffers,
    `cls((data, indices, indptr), shape=(n, d))`; nothing is imported and nothing is computed outside Mojo."""
    return py_call(cls, Python.tuple(data, indices, indptr), shape=Python.tuple(n, d))
