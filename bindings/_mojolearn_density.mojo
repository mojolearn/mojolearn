# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for the DBSCAN and KernelDensity kernels and the
labeled-reference queries of DBSCAN and AgglomerativeClustering (release family
cluster).

These entries left `bindings/_mojolearn_estimators.mojo` for this binding (lane
binding-split-2, 2026-11-28): that binding held them beside the linear
estimators, so a change to either release family rebuilt and re-recorded both.
Every entry below is the estimators binding's, character for character, under
the same Python-visible name; the read-back probes are this binding's own
(`density_vendor`, `density_numeric_mode`), and DBSCAN's and
AgglomerativeClustering's member entries (dbscan/density_member.mojo,
hierarchy/hierarchy_member.mojo) are published here at init over this image's
DBSCAN table, as the estimators binding published them.

`estimators_store_v1` is exported here AND by the estimators binding: the store
(glm/estimators_store.mojo) is one named SharedSlot per process, so both
capsules name the same store; the KernelDensity member boundary reads it from
this binding, the one-program ridge (bindings/trees_public_meta_door.mojo) from
the estimators binding.

Compiled with the estimators binding's flags (a `darwin_metal1` member, as that
binding is). The process DeviceContext these entries launch on is the one they
launched on in the estimators binding (dbscan/mojolearn_density_run.mojo).

Arrays cross as borrowed NumPy addresses; all device buffers live for one call
and no pointer is retained, except the resident sets a handle owns
(dbscan/labeled_reference_resident.mojo, kde/).
"""
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK
# THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): the device runs below are called by these
# exports directly (no core entry yet): each holds the device's lock inside its GIL release (door-level)
from core.device_work_lock import DeviceWorkHold, device_work_entry
# The refusals of removed PCA/TruncatedSVD/DBSCAN/KernelDensity defines stay in the linear guards
# (core/experiment_guards_linear.mojo, the record): a removed define is read by no code, so this binding
# asserts its own family's guards only (one family module per binding, tools/experiment_guards.py).
from dbscan.mojolearn_density_run import _DEVCTX_SLOT
# `_f32_ptr` / `_i32_ptr` of the estimators binding (glm/mojolearn_estimators_run.mojo)
# were one-line calls of these; the moved entries call them directly.
from core.hostptr import f32_ptr as _f32_ptr, i32_ptr as _i32_ptr
from bindings.neural_descriptor_pyapi_door import neural_descriptor_capsule
from dbscan.dbscan_native_device import DBSCAN_DEVICE_API, DBSCANDeviceKernels
from core.dbscan_native_api import DBSCANFitRequest
from kde.kde_native_device import KDE_DEVICE_API, KDEDeviceKernels
from glm.estimators_store import ESTIMATORS_STORE_API
from core.kde_native_api import KDEPrepareRequest, KDEQueryRequest, KDEResidentQuery, KDE_CAP_IMMUTABLE
from bindings.device_plan_binding_pack import device_plan_log_binding, device_plan_native_api_v1_binding
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from bindings.dbscan_core_device_pack import dbscan_core_arrays_device

from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR
from core.device_route import device_vendor_code
from dbscan.density_member import density_member_publish
from hierarchy.hierarchy_member import hierarchy_member_publish

from max.gpu.host import DeviceContext
from core.neural_context import process_ctx

from dbscan.labeled_reference_predict import labeled_reference_predict
from core.hostptr import f32_ptr, i32_ptr
from dbscan.labeled_reference_resident import (
    labeled_reference_prepare,
    labeled_reference_release,
    labeled_reference_predict_resident,
)


# ---- from bindings/labeled_reference_resident_binding_pack.mojo (inlined: its one importer is this file) ----
# SPDX-License-Identifier: Apache-2.0
# The estimators binding's resident entries of `labeled_reference_predict`
# (dbscan/labeled_reference_resident.mojo): DBSCAN and AgglomerativeClustering
# keep their fitted reference rows on the device under a handle minted at
# fit, and predict uploads only the queries. Same kernel, same launches,
# same bits as `labeled_reference_predict`.


def labeled_reference_prepare_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """Upload a reference set once; returns its handle. `addrs`: refs
    (float32 n_refs x n_features), keys (int32 n_refs), ref_labels (int32
    n_refs). `params`: n_refs, n_features, metric (0 L2, 1 L1, 2 cosine).
    Release with `labeled_reference_release`."""
    if len(addrs) != 3:
        raise Error("labeled_reference_prepare: addrs must contain 3 addresses, got " + String(len(addrs)))
    if len(params) != 3:
        raise Error("labeled_reference_prepare: params must contain 3 values, got " + String(len(params)))
    var rp = f32_ptr(Int(py=addrs[0]))
    var kp = i32_ptr(Int(py=addrs[1]))
    var lp = i32_ptr(Int(py=addrs[2]))
    var n_refs = Int(py=params[0])
    var n_features = Int(py=params[1])
    var metric = Int(py=params[2])
    var handle: Int
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        handle = labeled_reference_prepare(rp, n_refs, kp, lp, n_features, metric)
        hold.give()
    return PythonObject(handle)


def labeled_reference_release_binding(handle: PythonObject) raises -> PythonObject:
    """Drop a resident reference set."""
    labeled_reference_release(Int(py=handle))
    return PythonObject(None)


def labeled_reference_predict_resident_binding(
    handle: PythonObject, addrs: PythonObject, params: PythonObject
) raises -> PythonObject:
    """`labeled_reference_predict` over a resident reference set. `addrs`:
    queries (float32 n_queries x n_features), out_labels (int32 n_queries).
    `params`: n_queries, n_features, metric, eps (float, read only when
    has_thresh), has_thresh (0/1). Returns 0."""
    if len(addrs) != 2:
        raise Error("labeled_reference_predict_resident: addrs must contain 2 addresses, got " + String(len(addrs)))
    if len(params) != 5:
        raise Error("labeled_reference_predict_resident: params must contain 5 values, got " + String(len(params)))
    var h = Int(py=handle)
    var qp = f32_ptr(Int(py=addrs[0]))
    var olp = i32_ptr(Int(py=addrs[1]))
    var n_queries = Int(py=params[0])
    var n_features = Int(py=params[1])
    var metric = Int(py=params[2])
    var eps = Float64(py=params[3])
    var has_thresh = Int(py=params[4]) != 0
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        labeled_reference_predict_resident(h, qp, n_queries, n_features, metric, eps, has_thresh, olp)
        hold.give()
    return PythonObject(0)


def dbscan_fit_binding(
    x_addr: PythonObject,
    labels_addr: PythonObject,
    weight_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Fit DBSCAN. Returns the propagation pass count.

    `params` is, in this exact order (mirrored in
    `python/mojolearn/density.py`):

        0  n_rows
        1  n_features
        2  eps            (float)
        3  min_samples
        4  budget_mb      (max_mbytes_per_batch; 0 = cuML's own estimate)
        5  max_iter       (max_iterations of the label propagation; 0 =
                           run to the fixed point, DEVIATION 519)
        6  eps_nn_method  (0 = EPS_NN_BRUTE_FORCE, 1 = EPS_NN_RBC)
        7  metric         (0 = DBSCAN_METRIC_L2, 1 = DBSCAN_METRIC_L1)

    Slot 6 was added 2026-08-23 (DEVIATION 516): the wrapper used to have
    no way to choose the eps-neighbourhood arm, so the ball cover -- the
    shipped DEFAULT, DEVIATION 35 -- was the only arm a Python caller
    could reach and the brute-force arm E1U certified was unreachable
    from Python. `dbscan/estimator.mojo` refuses any other value by name.

    Slot 7 and `weight_addr` were added 2026-09-01 with the L1 arm
    (DEVIATION 27) and `sample_weight`. `weight_addr` is a SEPARATE
    ARGUMENT and not a params slot because it is an ARRAY ADDRESS and the
    params list is scalars; `0` is their `sample_weight == nullptr` and is
    what an unweighted fit passes. The array must be `n_rows` contiguous
    float32, which `density.py` guarantees with `as_f32_c`.
    """
    return _dbscan_fit_run(x_addr, labels_addr, weight_addr, 0, params)


def dbscan_fit_core_binding(
    x_addr: PythonObject,
    labels_addr: PythonObject,
    weight_addr: PythonObject,
    core_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`dbscan_fit` with the fit's core mask read back, for
    `DBSCAN(prediction_data=True)` (lane/inference-transductive-predict,
    2026-09-15). The params list is `dbscan_fit`'s; `core_addr` receives
    `n_rows` uint8, 1 where the fit's core test held. The mask is a COPY of
    the device buffer the fit computed (`dbscan_fit_impl_weighted`'s
    `out_core_addr`); the labels and the pass count are the same call's."""
    var ca = Int(py=core_addr)
    if ca == 0:
        raise Error("dbscan_fit_core: core_addr must be an array address, got 0")
    return _dbscan_fit_run(x_addr, labels_addr, weight_addr, ca, params)


def labeled_reference_predict_binding(
    addrs: PythonObject, params: PythonObject
) raises -> PythonObject:
    """Out-of-sample labels for DBSCAN and AgglomerativeClustering
    (`core/labeled_reference_predict.mojo`; the rule is stated in
    `core/labeled_reference_host_predict.mojo`). DEVIATION 2740: new
    capability, neither cuML nor scikit-learn has it.

    `addrs`, in this exact order (mirrored in `python/mojolearn/density.py`
    and `python/mojolearn/_hierarchy_impl.py`): refs (float32 n_refs x
    n_features), keys (int32 n_refs), ref_labels (int32 n_refs), queries
    (float32 n_queries x n_features), out_labels (int32 n_queries), out_refs
    (int32 n_queries). `params`: n_refs, n_queries, n_features, metric (0 L2,
    1 L1), eps (float, read only when has_thresh), has_thresh (0/1).
    Returns 0."""
    if len(addrs) != 6:
        raise Error(
            "labeled_reference_predict: addrs must contain 6 addresses, got "
            + String(len(addrs))
        )
    if len(params) != 6:
        raise Error(
            "labeled_reference_predict: params must contain 6 values, got "
            + String(len(params))
        )
    var rp = _f32_ptr(Int(py=addrs[0]))
    var kp = _i32_ptr(Int(py=addrs[1]))
    var lp = _i32_ptr(Int(py=addrs[2]))
    var qp = _f32_ptr(Int(py=addrs[3]))
    var olp = _i32_ptr(Int(py=addrs[4]))
    var orp = _i32_ptr(Int(py=addrs[5]))
    var n_refs = Int(py=params[0])
    var n_queries = Int(py=params[1])
    var n_features = Int(py=params[2])
    var metric = Int(py=params[3])
    var eps = Float64(py=params[4])
    var has_thresh = Int(py=params[5]) != 0
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        var ctx = process_ctx[_DEVCTX_SLOT]()
        labeled_reference_predict(
            ctx, rp, n_refs, kp, lp, qp, n_queries, n_features, metric, eps,
            has_thresh, olp, orp,
        )
        ctx.synchronize()
        hold.give()
    return PythonObject(0)


def _dbscan_fit_run(
    x_addr: PythonObject,
    labels_addr: PythonObject,
    weight_addr: PythonObject,
    core_address: Int,
    params: PythonObject,
) raises -> PythonObject:
    if len(params) != 8:
        raise Error(
            "dbscan_fit: params must contain 8 values, got "
            + String(len(params))
        )
    var xp = _f32_ptr(Int(py=x_addr))
    var lp = _i32_ptr(Int(py=labels_addr))
    var wa = Int(py=weight_addr)
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var eps = Float64(py=params[2])
    var min_samples = Int(py=params[3])
    var budget = Int(py=params[4])
    var max_iter = Int(py=params[5])
    var eps_nn_method = Int(py=params[6])
    var metric = Int(py=params[7])
    var request = DBSCANFitRequest(Int(xp), Int(lp), wa, core_address, nr, nf, min_samples,
                                   budget, max_iter, eps_nn_method, metric, eps)
    var passes = 0
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        passes = DBSCANDeviceKernels.fit(request)
        hold.give()
    return PythonObject(passes)


def dbscan_native_api_v1_binding() raises -> PythonObject:
    var api = DBSCAN_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def kde_native_api_v1_binding() raises -> PythonObject:
    var api = KDE_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def estimators_store_v1_binding() raises -> PythonObject:
    """The image's resident store as a scope transport entry (core/estimators_store.mojo, lane
    vdf-scope-cluster2b): the KernelDensity member boundary connects it once and hands it to the member in
    `route.second`."""
    var api = ESTIMATORS_STORE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def kde_score_samples_binding(
    train_addr: PythonObject,
    query_addr: PythonObject,
    weights_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
    kernel: PythonObject,
    metric: PythonObject,
) raises -> PythonObject:
    """KernelDensity.score_samples (kde/, DEVIATIONS 600-604): log density
    of each query row under the fitted training set. Writes `n_query`
    float32 to `out_addr`. `params`, in this order (mirrored in
    `python/mojolearn/density.py`):

        0  n_train
        1  n_query
        2  n_features
        3  bandwidth   (float)
        4  has_weights (0/1; weights_addr is read only when 1)

    `kernel` and `metric` are the sklearn/cuML names; the host entry
    refuses every unimplemented one BY NAME (kde/estimator.mojo). Returns
    n_query. Added 2026-08-23 by the identity lane on the kde lane's
    hand-off (kde/README.md).
    """
    if len(params) != 5 and len(params) != 6:
        raise Error(
            "kde_score_samples: params must contain 5 or 6 values, got "
            + String(len(params))
        )
    if len(params) == 6 and Int(py=params[5]) != 0:
        # the sum folds on the device in `kde_score_samples_resident` (the
        # route KernelDensity takes wherever `kde_fit_prepare` exists)
        raise Error("kde_score_samples: want_total is served by kde_score_samples_resident on this binding")
    var tp = _f32_ptr(Int(py=train_addr))
    var qp = _f32_ptr(Int(py=query_addr))
    var op = _f32_ptr(Int(py=out_addr))
    var n_train = Int(py=params[0])
    var n_query = Int(py=params[1])
    var n_features = Int(py=params[2])
    var bandwidth = Float32(Float64(py=params[3]))
    var has_weights = Int(py=params[4]) != 0
    var kname = String(py=kernel)
    var mname = String(py=metric)
    var weights_address = 0
    if has_weights:
        weights_address = Int(_f32_ptr(Int(py=weights_addr)))
    var request = KDEQueryRequest(Int(tp), Int(qp), weights_address, Int(op), n_train, n_query,
                                  n_features, Float64(bandwidth), has_weights, False, kname^, mname^)
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        _ = KDEDeviceKernels.query(request)
        hold.give()
    return PythonObject(n_query)


def kde_fast_immutable_fit_binding() raises -> PythonObject:
    return PythonObject(Int((KDEDeviceKernels.capabilities() & KDE_CAP_IMMUTABLE) != 0))


def kde_fit_prepare_binding(
    train_addr: PythonObject,
    weights_addr: PythonObject,
    params: PythonObject,
    kernel: PythonObject,
    metric: PythonObject,
) raises -> PythonObject:
    """Validate and upload a KDE fit set once (DEVIATION 3003); returns the
    handle `kde_score_samples_resident` scores through. `params`, in this
    order (mirrored in `python/mojolearn/density.py`):

        0  n_train
        1  n_features
        2  bandwidth   (float)
        3  has_weights (0/1; weights_addr is read only when 1)
        4  finite_tested (optional, 0/1; lane a7b-device-x-neighbors: the
           door's fit tested the rows, so the serial host pass runs only
           for the sqeuclidean bound and the cosine zero-row rule)

    Refuses, by name, everything `kde_score_samples` refuses about the fit
    set. Release with `kde_fit_release`."""
    if len(params) != 4 and len(params) != 5:
        raise Error(
            "kde_fit_prepare: params must contain 4 or 5 values, got "
            + String(len(params))
        )
    var tp = _f32_ptr(Int(py=train_addr))
    var n_train = Int(py=params[0])
    var n_features = Int(py=params[1])
    var bandwidth = Float32(Float64(py=params[2]))
    var has_weights = Int(py=params[3]) != 0
    var finite_tested = len(params) == 5 and Int(py=params[4]) != 0
    var kname = String(py=kernel)
    var mname = String(py=metric)
    var weights_address = 0
    if has_weights:
        weights_address = Int(_f32_ptr(Int(py=weights_addr)))
    var request = KDEPrepareRequest(Int(tp), weights_address, n_train, n_features, Float64(bandwidth),
                                    has_weights, finite_tested, kname^, mname^)
    var handle: Int
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        handle = KDEDeviceKernels.prepare(request)
        hold.give()
    return PythonObject(handle)


def kde_fit_release_binding(handle: PythonObject) raises -> PythonObject:
    """Drop a resident KDE fit set (DEVIATION 3003)."""
    var held = Int(py=handle)
    # lane concurrency: the release frees device buffers, under the device-work lock as its prepare sibling above
    # (taken after the GIL's release and given back before it is taken again: core/device_work_lock.mojo THE GIL)
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        KDEDeviceKernels.release(held)
        hold.give()
    return PythonObject(None)


def kde_score_samples_resident_binding(
    handle: PythonObject,
    query_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
    kernel: PythonObject,
    metric: PythonObject,
) raises -> PythonObject:
    """`kde_score_samples` over a resident fit set (DEVIATION 3003).
    `params`: [n_query, n_features, bandwidth(, want_total(, status
    address))]; the status address (lane a7b-device-x-neighbors) is a host
    int32 word that receives the queries' finite status (0 = finite). Writes
    `n_query` float32 to `out_addr`; returns n_query, or with want_total the
    scores' fixed-order float32 sum (on the device, `device_sum_f32_fixed`;
    lane pyglue-numeric: KernelDensity.score summed them on the host)."""
    if len(params) < 3 or len(params) > 5:
        raise Error(
            "kde_score_samples_resident: params must contain 3 to 5 values, got "
            + String(len(params))
        )
    var want_total = len(params) >= 4 and Int(py=params[3]) != 0
    var status = 0 if len(params) < 5 else Int(py=params[4])
    if status < 0 or status % 4 != 0:
        raise Error("kde_score_samples_resident: the status address must be a positive int32-aligned address")
    var h = Int(py=handle)
    var qp = _f32_ptr(Int(py=query_addr))
    var op = _f32_ptr(Int(py=out_addr))
    var n_query = Int(py=params[0])
    var n_features = Int(py=params[1])
    var bandwidth = Float32(Float64(py=params[2]))
    var kname = String(py=kernel)
    var mname = String(py=metric)
    var request = KDEResidentQuery(h, Int(qp), Int(op), status, n_query, n_features,
                                   Float64(bandwidth), want_total, kname^, mname^)
    var total = Float64(0)
    with GILReleased(Python()):
        var hold = DeviceWorkHold(device_work_entry())
        total = KDEDeviceKernels.resident(request)
        hold.give()
    if want_total:
        return PythonObject(Float64(total))
    return PythonObject(n_query)


def dbscan_core_arrays_binding(
    x_addr: PythonObject, labels_addr: PythonObject, core_addr: PythonObject, params: PythonObject
) raises -> PythonObject:
    """DBSCAN's core arrays on the device (lane cpu4-python,
    bindings/dbscan_core_device.mojo); the host walk is the host column's."""
    var ctx = process_ctx[_DEVCTX_SLOT]()
    return dbscan_core_arrays_device(ctx, x_addr, labels_addr, core_addr, params)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_density.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_density() -> PythonObject:
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_density")
        m.def_function[device_plan_native_api_v1_binding]("device_plan_native_api_v1")
        m.def_function[device_plan_log_binding]("device_plan_log")
        m.def_function[entry_vendor]("density_vendor")
        m.def_function[entry_numeric_mode]("density_numeric_mode")
        # The estimators binding's registrations of these entries, in its order
        # (lane binding-split-2 moved them with their bodies).
        m.def_function[dbscan_fit_binding]("dbscan_fit")
        m.def_function[dbscan_fit_core_binding]("dbscan_fit_core")
        m.def_function[dbscan_core_arrays_binding]("dbscan_core_arrays")
        m.def_function[labeled_reference_predict_binding]("labeled_reference_predict")
        m.def_function[labeled_reference_prepare_binding]("labeled_reference_prepare")
        m.def_function[labeled_reference_release_binding]("labeled_reference_release")
        m.def_function[labeled_reference_predict_resident_binding]("labeled_reference_predict_resident")
        m.def_function[kde_score_samples_binding]("kde_score_samples")
        m.def_function[kde_fit_prepare_binding]("kde_fit_prepare")
        m.def_function[kde_fast_immutable_fit_binding]("kde_fast_immutable_fit")
        m.def_function[kde_fit_release_binding]("kde_fit_release")
        m.def_function[kde_score_samples_resident_binding]("kde_score_samples_resident")
        m.def_function[kde_native_api_v1_binding]("kde_native_api_v1")
        m.def_function[estimators_store_v1_binding]("estimators_store_v1")
        m.def_function[dbscan_native_api_v1_binding]("dbscan_native_api_v1")
        var published_module = m.finalize()
        # DBSCAN's member entry (dbscan/density_member.mojo) beside its kernel table.
        density_member_publish(Int(GLOBAL_NUMERIC_MODE), device_vendor_code(String(COMPILED_VENDOR)), Int(DBSCAN_DEVICE_API.get_or_create_ptr()[].entries.unsafe_ptr()))
        # AgglomerativeClustering's member entry (hierarchy/hierarchy_member.mojo): its predict runs on
        # this image's labeled-reference queries.
        hierarchy_member_publish(Int(GLOBAL_NUMERIC_MODE), device_vendor_code(String(COMPILED_VENDOR)), Int(DBSCAN_DEVICE_API.get_or_create_ptr()[].entries.unsafe_ptr()))
        return image_identity_register(published_module, image_identity_gpu("density"))
    except e:
        abort(String("failed to create _mojolearn_density: ", e))


from bindings.image_identity_pack import image_identity_register
from core.image_identity import image_identity_gpu
