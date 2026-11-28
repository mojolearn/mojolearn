# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_density` family: KernelDensity, DBSCAN and
the labeled-reference queries of DBSCAN and AgglomerativeClustering on the host
column (release family cluster).

HOST ONLY. No DeviceContext, no kernel launch, no GPU. Moved out of
`bindings/_mojolearn_estimators_host.mojo` (lane binding-split-2, 2026-11-28),
where these entries sat beside the linear models and PCA, so a change to any of
those families rebuilt and re-recorded all of them. Every entry below is that
file's, character for character (its module docstring describes them:
`kde/host/kde_oracle.mojo::oracle_score_samples`, `dbscan/host/dbscan_oracle.mojo`,
`dbscan/labeled_reference_host_predict.mojo`), now over
`dbscan/density_host_impl.mojo`.

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES (`bindings/_mojolearn_density.mojo`;
`density_vendor` answering "cpu", `density_numeric_mode`), so the KernelDensity,
DBSCAN and AgglomerativeClustering owners run unchanged on a CPU-only install
through `_backend._HOST_MODULES` (`"_mojolearn_density": "_mojolearn_density_host"`).
The read-back probes `density_host_*` are the host loader's
(`_backend.load_host_module`). The sabotage probe answers for the arithmetic this
binary carries (-D MOJOLEARN_HOST_SABOTAGE=1: the KDE logsumexp rows, the DBSCAN
final label, the labeled-reference dot products).
"""
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK
# The DBSCAN and KernelDensity refusals of removed defines live in the linear
# guards (core/experiment_guards_linear.mojo); this binding asserts them too, as
# the estimators host binding did for this code.
from core.experiment_guards_linear import LINEAR_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
# `_index`: the estimators host binding's, now the leaf both import (lane binding-split-2).
from bindings.host_estimators_index_unpack import _index
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from dbscan.dbscan_native_host import DBSCAN_HOST_API, DBSCANHostKernels
from dbscan.density_member import density_member_publish
from hierarchy.hierarchy_member import hierarchy_member_publish
from core.dbscan_native_api import DBSCANFitRequest
from kde.kde_native_host import KDE_HOST_API, KDEHostKernels
from core.kde_native_api import KDEQueryRequest
from bindings.py2mojo_cluster_est_pack import dbscan_core_arrays_host_binding

from core.hostptr import f32_ptr, f64_ptr, i32_ptr, read_f32
from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.classical_host_predict import CLASSICAL_HOST_SABOTAGE
from dbscan.labeled_reference_host_predict import LABELED_PREDICT_HOST_SABOTAGE
from dbscan.host.dbscan_oracle import DBSCAN_ORACLE_HOST_SABOTAGE
from kde.host.kde_oracle import KDE_ORACLE_HOST_SABOTAGE
from dbscan.density_host_impl import labeled_reference_predict_host_run


def density_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def density_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def density_host_column_binding() raises -> PythonObject:
    """`column_name(TARGET_COLUMN)`, the comptime assert's witness: "cpu".
    THE COLUMN IS THE CPU COLUMN, OR THIS DOES NOT BUILD; the assert lives
    in a function body PyInit registers, so it is compiled in every build.
    `bindings/build_density_host.sh` passes -D MOJOLEARN_COLUMN_CPU."""
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "density host: this binding compiles the CPU column only; pass"
        " -D MOJOLEARN_COLUMN_CPU (bindings/build_density_host.sh does)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def density_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary sums every logsumexp row, increments the first final
    DBSCAN label and walks every dot product descending on purpose
    (-D MOJOLEARN_HOST_SABOTAGE=1, the gate's negative control; the estimators
    host binding's answer for the density arithmetic it carried)."""
    return PythonObject(
        KDE_ORACLE_HOST_SABOTAGE
        or CLASSICAL_HOST_SABOTAGE
        or DBSCAN_ORACLE_HOST_SABOTAGE
        or LABELED_PREDICT_HOST_SABOTAGE
    )


# The GPU binding's names, same contract.


def density_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: always 1 here, a host
    binding is IDENTICAL only (the build script refuses any other)."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


def density_vendor_binding() raises -> PythonObject:
    """"cpu". On a CPU-only install `_backend.vendor()` is "cpu" and the
    read-back cross-check expects that string from every host binding."""
    return PythonObject(String("cpu"))


def kde_score_samples_binding(
    train_addr: PythonObject,
    query_addr: PythonObject,
    weights_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
    kernel: PythonObject,
    metric: PythonObject,
) raises -> PythonObject:
    """KernelDensity.score_samples on the host: log density of each query
    row under the fitted training set, by `oracle_score_samples`. Writes
    `n_query` float32 to `out_addr`. `params`, in this order (mirrored in
    `python/mojolearn/density.py` and in the GPU binding):

        0  n_train
        1  n_query
        2  n_features
        3  bandwidth   (float)
        4  has_weights (0/1; weights_addr is read only when 1)

    `kernel` and `metric` are the sklearn/cuML names; every unimplemented
    one is refused BY NAME by `kernel_from_name` and `metric_from_name`, as
    on the device. Returns n_query."""
    if len(params) != 5 and len(params) != 6:
        raise Error(
            "kde_score_samples: params must contain 5 or 6 values, got "
            + String(len(params))
        )
    # params[5] want_total: return the scores' `host_sum_f32_fixed` (the
    # GPU binding's device fold order; lane pyglue-numeric)
    var want_total = len(params) == 6 and _index(params[5]) != 0
    var tp = f32_ptr(_index(train_addr))
    var qp = f32_ptr(_index(query_addr))
    var op = f32_ptr(_index(out_addr))
    var n_train = _index(params[0])
    var n_query = _index(params[1])
    var n_features = _index(params[2])
    var bandwidth = Float32(Float64(py=params[3]))
    var has_weights = _index(params[4]) != 0
    var kname = String(py=kernel)
    var mname = String(py=metric)
    var weights_address = 0
    if has_weights:
        weights_address = _index(weights_addr)
    var request = KDEQueryRequest(Int(tp), Int(qp), weights_address, Int(op), n_train, n_query,
                                  n_features, Float64(bandwidth), has_weights, want_total, kname^, mname^)
    var total = Float64(0.0)
    with GILReleased(Python()):
        total = KDEHostKernels.query(request)
    if want_total:
        return PythonObject(total)
    return PythonObject(n_query)


def dbscan_fit_binding(
    x_addr: PythonObject,
    labels_addr: PythonObject,
    weight_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`DBSCAN.fit` on the host by `host_dbscan_fit`: the GPU binding's
    contract (params `n_rows, n_features, eps, min_samples, budget_mb,
    max_iter, eps_nn_method, metric`; `weight_addr` 0 for no weights),
    `n_rows` int32 labels written, the propagation pass count returned
    (the one-thread schedule's; no column hashes it). `weight_addr != 0`
    reads `n_rows` float32 weights and takes the weighted core test
    (`host_weighted_degree`, lane/cpu-training-batch3). `budget_mb != 0` is
    refused BY NAME: the device-sized batch has no host restatement."""
    return _dbscan_fit_run(x_addr, labels_addr, weight_addr, 0, params)


def dbscan_fit_core_binding(
    x_addr: PythonObject,
    labels_addr: PythonObject,
    weight_addr: PythonObject,
    core_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`dbscan_fit` with the fit's core mask written to `core_addr`
    (`n_rows` uint8, `DBSCANHostFit.core`), the GPU binding's contract
    (lane/inference-transductive-predict, 2026-09-15)."""
    var ca = _index(core_addr)
    if ca == 0:
        raise Error("dbscan_fit_core: core_addr must be an array address, got 0")
    return _dbscan_fit_run(x_addr, labels_addr, weight_addr, ca, params)


def labeled_reference_predict_binding(
    addrs: PythonObject, params: PythonObject
) raises -> PythonObject:
    """Out-of-sample labels for DBSCAN and AgglomerativeClustering on the
    host by `host_labeled_reference_predict`, the GPU binding's contract
    (addrs refs, keys, ref_labels, queries, out_labels, out_refs; params
    n_refs, n_queries, n_features, metric, eps, has_thresh). Returns 0."""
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
    var refs_address = _index(addrs[0])
    var keys_address = _index(addrs[1])
    var labels_address = _index(addrs[2])
    var queries_address = _index(addrs[3])
    var olp = i32_ptr(_index(addrs[4]))
    var orp = i32_ptr(_index(addrs[5]))
    var n_refs = _index(params[0])
    var n_queries = _index(params[1])
    var n_features = _index(params[2])
    var metric = _index(params[3])
    var eps = Float64(py=params[4])
    var has_thresh = _index(params[5]) != 0
    with GILReleased(Python()):
        labeled_reference_predict_host_run(
            refs_address, keys_address, labels_address, queries_address,
            olp, orp, n_refs, n_queries, n_features, metric, eps, has_thresh,
        )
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
    var x_address = _index(x_addr)
    var lp = i32_ptr(_index(labels_addr))
    var wa = _index(weight_addr)
    var nr = _index(params[0])
    var nf = _index(params[1])
    var eps = Float64(py=params[2])
    var min_samples = _index(params[3])
    var budget = _index(params[4])
    var max_iter = _index(params[5])
    var eps_nn_method = _index(params[6])
    var metric = _index(params[7])
    var request = DBSCANFitRequest(x_address, Int(lp), wa, core_address, nr, nf, min_samples,
                                   budget, max_iter, eps_nn_method, metric, eps)
    var passes = 0
    with GILReleased(Python()):
        passes = DBSCANHostKernels.fit(request)
    return PythonObject(passes)


def dbscan_native_api_v1_binding() raises -> PythonObject:
    var api = DBSCAN_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def kde_native_api_v1_binding() raises -> PythonObject:
    var api = KDE_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)




# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_density_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_density_host() -> PythonObject:
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_density_host")
        module.def_function[density_host_numeric_mode_binding]("density_host_numeric_mode")
        module.def_function[density_host_vendor_binding]("density_host_vendor")
        module.def_function[density_host_column_binding]("density_host_column")
        module.def_function[density_host_sabotage_binding]("density_host_sabotage")
        module.def_function[density_vendor_binding]("density_vendor")
        module.def_function[density_numeric_mode_binding]("density_numeric_mode")
        # The estimators host binding's registrations of these entries, in its
        # order (lane binding-split-2 moved them with their bodies).
        module.def_function[kde_score_samples_binding]("kde_score_samples")
        module.def_function[dbscan_fit_binding]("dbscan_fit")
        module.def_function[dbscan_fit_core_binding]("dbscan_fit_core")
        module.def_function[dbscan_core_arrays_host_binding]("dbscan_core_arrays")
        module.def_function[labeled_reference_predict_binding]("labeled_reference_predict")
        module.def_function[kde_native_api_v1_binding]("kde_native_api_v1")
        module.def_function[dbscan_native_api_v1_binding]("dbscan_native_api_v1")
        var published_module = module.finalize()
        # DBSCAN's member entry (dbscan/density_member.mojo) beside its host kernel table.
        density_member_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(DBSCAN_HOST_API.get_or_create_ptr()[].entries.unsafe_ptr()))
        # AgglomerativeClustering's member entry (hierarchy/hierarchy_member.mojo): its predict runs on
        # this image's labeled-reference queries.
        hierarchy_member_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(DBSCAN_HOST_API.get_or_create_ptr()[].entries.unsafe_ptr()))
        return published_module
    except error:
        abort(String("failed to create _mojolearn_density_host: ", error))
