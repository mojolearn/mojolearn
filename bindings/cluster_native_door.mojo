# SPDX-License-Identifier: Apache-2.0
# What is left of the x_cluster query door after its split (UNPACK
# bindings/cluster_public_native_unpack.mojo, RUN cluster/cluster_door_run.mojo,
# PACK and the operator bindings/cluster_public_native_pack.mojo): the two
# reference-row helpers other doors import. `_reference_queries` is the
# query admission of the stored-rows predicts (DBSCAN, SpectralClustering,
# AgglomerativeClustering). (`_agglo_predict` moved to the hierarchy member
# boundary, lane typed-core-L4 wave 4d.)
from std.python import PythonObject
from bindings.admitted_family_door import admit_family
from bindings.py_balanced import py_call, py_type, py_fields
from bindings.classical_arrays_door import classical_address
from core.host_finite_scan import host_all_finite_f32
from bindings.classical_pandas_door import classical_admit_value
from bindings.host_inference_scalars_door import host_inference_scalar
from core.agglo_native_state import agglo_metric_code
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.perf2_shared_fitted_field_pack import native_fitted_get
from bindings.family_common_unpack import FAMILY_F32P


def _reference_queries(source: PythonObject, n_features: Int, where: String, context: PythonObject) raises -> PythonObject:
    """`density._check_queries`: float32 C order, the fitted feature count,
    at least one row, every value finite."""
    var q = admit_family(source, 2, "X", context).array
    var d = Int(py=q.shape[1])
    if d != n_features:
        raise Error("mojolearn " + where + ": X has " + String(d) + " features, the fit saw " + String(n_features))
    if Int(py=q.shape[0]) < 1:
        raise Error("mojolearn " + where + ": X has no rows; refused by name")
    if not host_all_finite_f32(FAMILY_F32P(unsafe_from_address=Int(py=classical_address(q))), Int(py=q.size)):
        raise Error("mojolearn " + where + ": X contains a NaN or an infinity; a non-finite "
                    + "query has no distance order to take a nearest row from, so it is "
                    + "refused by name")
    _ = q  # keep the Python object alive through the native calls above
    return q


# TOMBSTONE: `_agglo_predict` (the x_cluster leaf `family_xc_agglo_predict`) moved by lane typed-core-L4
# wave 4d to providers/python/member_hierarchy_boundary_door.mojo `agglo_xc_predict` (its refusals unchanged,
# then the held member state's non-resident query). Recoverable at 5f585a7657.
