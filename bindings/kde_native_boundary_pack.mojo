# SPDX-License-Identifier: Apache-2.0
"""KDE admission/packing and lifetime pins around a Python-free native driver."""
# The PACK half of the former `bindings/kde_native_boundary.mojo` (fence-flip-2 split, 2026-11-12);
# the UNPACK half is `bindings/kde_native_boundary_unpack.mojo`.
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.classical_arrays_door import classical_wrap_layout
from bindings.native_array_storage_door import native_array_zeros
from core.native_array_layout import NativeArrayLayout, native_array_code
from core.kde_native_api import KDE_NATIVE_ABI, KDE_NATIVE_COUNT, KDE_CAPABILITIES, KDENativeDriver, KDEPrepareRequest, KDEQueryRequest, KDEResidentQuery
from core.kde_native_state import KDEFitKey, KDEResidentState


from bindings.kde_native_boundary_unpack import (
    KDEConnection,
    KDEResidentOwner,
)


# TOMBSTONE: `kde_owner_prepare` (the public door's resident fit owner `_resident`, minted at a query) deleted by
# lane typed-core-L4 wave 5: KernelDensity's resident fit is its held member state's (dbscan/density_member.mojo
# `_kde_scores_rows`, the same prepare request). Whole-repo rg: no caller left. Recoverable at the parent of the
# commit that removed it.


def kde_array(shape: List[Int], context: PythonObject) raises -> PythonObject:
    var layout = NativeArrayLayout(shape.copy(), 4)
    var storage = native_array_zeros(native_array_code("<f4"), layout.count)
    return classical_wrap_layout(storage, layout, "<f4", context)
