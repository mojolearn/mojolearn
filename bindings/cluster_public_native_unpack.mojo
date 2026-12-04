# SPDX-License-Identifier: Apache-2.0
# UNPACK helpers of the x_cluster query door (python/mojolearn/_expansion_cluster.py):
# `_XCluster._check_fitted` and `_input_like_fit`, the fitted check and the X
# admission every centers estimator's query makes first, in the order the
# Python methods refused them. The queries themselves run through the held
# x_cluster member state (providers/python/member_xcluster_public_door.mojo,
# lane typed-core-L4 waves 4e and 4f). PACK and the operator are
# bindings/cluster_public_native_pack.mojo.
from std.python import Python, PythonObject
from bindings.admitted_family_door import admit_family
from bindings.py_balanced import py_type, py_get, py_item
from bindings.classical_arrays_door import (
    classical_address, classical_is_f32, classical_c_order,
)
from core.host_finite_scan import host_all_finite_f32
from bindings.native_loaded_module_door import NativeModules
from bindings.perf2_shared_fitted_field_pack import native_fitted_get
from bindings.family_common_unpack import FAMILY_F32P, family_nonfinite
from bindings.cluster_keys_unpack import cluster_keys
from cluster.cluster_door_run import cluster_features_text


# ------------------------------------------------------------------ helpers
def _xc_fitted(mut mods: NativeModules, model: PythonObject, attr: String) raises -> PythonObject:
    """`_XCluster._check_fitted`: the attribute, or the refusal."""
    # Package-internal read: the instance field without the public
    # attribute hook (bindings/perf2_shared_fitted_field.mojo).
    var value = native_fitted_get(mods, model, attr, PythonObject(None))
    if value is None:
        raise Error("RuntimeError: this " + String(py_type(model).__name__) + " is not fitted yet")
    return value


def _xc_f32_ready(source: PythonObject, context: PythonObject) raises -> Bool:
    """`source` is an exact Array or ndarray, 2-D, non-empty, float32 in C
    order: `as_f32_c(source, ndim=2)` would admit it and return its own
    storage (the test of bindings/mixture_public_native_unpack.mojo `_f32_ready`)."""
    var cls = py_type(source)
    var nk = cluster_keys()
    if cls is not py_item(context, nk[].k_array_class) and cls is not py_get(context, nk[].k_ndarray):
        return False
    if Int(py=source.ndim) != 2 or Int(py=source.size) <= 0:
        return False
    return classical_is_f32(source, context) and classical_c_order(source, context)


def _xc_input(mut mods: NativeModules, model: PythonObject, source: PythonObject, context: PythonObject,
              admitted: Bool = False) raises -> PythonObject:
    """`_XCluster._input_like_fit`: `_f32(X)` (as_f32_c, nonempty, finite)
    and the fitted feature count. `admitted`: the public door's
    classical_check_x already refused a non-finite X with scikit-learn's
    wording and returned this float32 C-order block (lane fb2-neighbors:
    the second full scan was HEAD-only work, one read of all n x d words
    per predict/transform/score)."""
    var x = PythonObject(None)
    if admitted and _xc_f32_ready(source, context):
        x = source
    elif _xc_f32_ready(source, context):
        # Perf (lane pass2-cluster-nbr): the public door hands over its
        # admitted X (an exact float32 C-order Array or ndarray), which
        # `as_f32_c` would return as is. Only the finite refusal is repeated,
        # as one native scan of the same words, in the same wording.
        if not host_all_finite_f32(FAMILY_F32P(unsafe_from_address=Int(py=classical_address(source))),
                                     Int(py=source.size)):
            raise Error("mojolearn: X contains NaN or infinity")
        _ = source  # keep the Python object alive through the native scan above
        x = source
    else:
        try:
            x = admit_family(source, 2, "X", context, finite=True).array
        except error:
            if family_nonfinite(error, "X"):
                raise Error("mojolearn: X contains NaN or infinity")
            raise Error(String(error))
    var d = Int(py=x.shape[1])
    var fitted = native_fitted_get(mods, model, "n_features_in_")
    if d != Int(py=fitted):
        raise Error(cluster_features_text(d, String(py_type(model).__name__), Int(py=fitted)))
    return x


# ------------------------------------------------------------ centers query
# TOMBSTONE: CentersQuery, centers_query_stage, centers_resident, centers_resident_call, centers_query_call (the
# `_CentersMixin` door's per-call centers reads, connection, resident-table lookup and typed query) deleted by lane
# typed-core-L4 wave 4f: providers/python/member_xcluster_public_door.mojo `bisect_public_query` (the held
# x_cluster member state, its resident centers minted once per state); recoverable at its parent commit.


# ------------------------------------------------------- bisection descent
# TOMBSTONE: BisectQuery, bisect_query_stage, bisect_query_call (BisectingKMeans predict's per-call tree reads and
# typed call) deleted by lane typed-core-L4 wave 4e: providers.python.member_xcluster_public_door.mojo
# `bisect_public_query` (the held x_cluster member state); recoverable at its parent commit.
