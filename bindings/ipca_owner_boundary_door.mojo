# SPDX-License-Identifier: Apache-2.0
"""The IncrementalPCA fitted-array freeze (`ipca_freeze` of providers/python/member_xdecomp_boundary_door.mojo).

TOMBSTONE-NOTE (lane typed-core-L5, wave 5, the dead-door sweep): the typed resident-buffer owners of the old
IncrementalPCA door (`IPCAResidentOwner`, `ipca_owner_drop`, `ipca_owner_cached`, `ipca_owner_adopt`,
`ipca_owner_operand`, `ipca_owner_handle` and their helpers; the prepared-slot names of
x_decomp/ipca_owner_boundary_run.mojo) lost their last caller when IncrementalPCA moved onto the member (b895f976f9:
the member keeps its device copies in its state's handles). Recoverable at the parent of the sweep commit.
"""
from std.python import PythonObject
from bindings.py_balanced import py_call, py_setattr
from bindings.p3nc_fitted_freeze_unpack import fitted_is_freezable_any, fitted_freeze_any


def _freeze(source: PythonObject) raises -> Bool:
    # Identical to the former decomp resident rule: freeze only an exact
    # owned Array, including its memoryview, never a view or borrowed ndarray.
    if not fitted_is_freezable_any(source) or source._base is not None:
        return False
    _ = fitted_freeze_any(source)
    var view = source._mv
    if not Bool(py=view.readonly):
        py_setattr(source, "_mv", py_call(view.toreadonly))
    if not Bool(py=source._readonly):
        py_setattr(source, "_readonly", PythonObject(True))
    return True
