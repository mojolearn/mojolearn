# SPDX-License-Identifier: Apache-2.0
# DBSCAN boundary, PACK side: public output arrays, fitted-field
# publication (with the admission of a replaced owner) (the resident core rows' mint and predict's labels moved
# to the density member, lane typed-core-L4 wave 4c).
# UNPACK is bindings/dbscan_native_boundary_unpack.mojo. (The two were
# bindings/dbscan_native_boundary_door.mojo.)
from std.python import PythonObject
from bindings.py_balanced import py_get, py_setitem
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from bindings.native_owner_lifetime_door import native_release_admit
from bindings.classical_arrays_door import classical_wrap_layout
from bindings.native_array_storage_door import native_array_zeros
from core.native_array_layout import NativeArrayLayout, native_array_code


# TOMBSTONE: `dbscan_fresh_holder` deleted by lane typed-core-L4 wave 4d (the `_resident_holder` is gone).
# Restore: code recoverable at 5315fd0a8f.


def dbscan_publish(fields: PythonObject, name: String, value: PythonObject, context: PythonObject) raises:
    # RUN can release the GIL. Admit a newly rebound old owner before its
    # last reference is dropped by a public field publication.
    lifecycle_admit_fields(fields)
    var old = py_get(fields, name)
    if old is not value:
        native_release_admit(old, context)
    py_setitem(fields, name, value)


def dbscan_array(shape: List[Int], typestr: String, context: PythonObject) raises -> PythonObject:
    var width = 1 if typestr == "|u1" else 4
    var layout = NativeArrayLayout(shape.copy(), width)
    var storage = native_array_zeros(native_array_code(typestr), layout.count)
    return classical_wrap_layout(storage, layout, typestr, context)


# TOMBSTONE: `dbscan_mint` and `dbscan_reference_labels` (the per-model
# resident reference owner's mint and query) deleted by lane typed-core-L4
# wave 4c: DBSCAN predict is RUN by the density member state
# (providers/python/member_density_boundary_door.mojo `dbscan_public_predict`).
# Restore: code recoverable at 1d40b36423 (git show 1d40b36423:bindings/dbscan_native_boundary_pack.mojo).
