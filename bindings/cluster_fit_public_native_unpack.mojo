# SPDX-License-Identifier: Apache-2.0
# UNPACK part of the x_cluster fit door: the fits of MiniBatchKMeans (fit,
# partial_fit), BisectingKMeans, MeanShift, OPTICS and AffinityPropagation
# (python/mojolearn/_expansion_cluster.py). The model's settings and X are
# read here, once per fit and in the order the Python method refused them,
# into one typed stage per fit (X and the admitted auxiliary arrays pinned,
# every setting a Mojo value); the typed provider connections' calls under
# GIL release are here too. Every refusal that compares numbers and every
# request is RUN's (cluster/cluster_fit_door_run.mojo), called at the place
# the compare stood. PACK and the operator are
# bindings/cluster_fit_public_native_pack.mojo. Same entries, same operands,
# same order: the bits do not move.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.admitted_family_door import admit_family, admit_family_weights
from providers.python.array_metadata_pyapi_door import ArrayPin
from bindings.native_loaded_module_door import native_loaded_module
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.py_balanced import py_call, py_type, py_contains, py_setattr, py_item
from bindings.family_common_unpack import (
    family_repr,
    family_str,
    family_nonfinite,
    family_shape_repr,
)
from bindings.family_common_pack import family_call
from core.optics_fit_api import OpticsMetric
from bindings.cluster_keys_unpack import cluster_keys
from cluster.cluster_fit_door_run import (
    optics_minkowski_refused, optics_minkowski_metric, optics_euclidean_metric,
)


# ---------------------------------------------------------------- helpers

def _attr(model: PythonObject, name: String) raises -> PythonObject:
    """`getattr(model, name)`; its AttributeError is restored unchanged."""
    return family_raw_get(model, name)


def _attr_or_none(model: PythonObject, name: String) raises -> PythonObject:
    """`getattr(model, name, None)`."""
    return family_raw_get_or(model, name, PythonObject(None))


def _truthy(value: PythonObject) raises -> Bool:
    """`bool(value)`."""
    return Bool(py=family_call(builtin_types()[].t_bool, value))


def _int(value: PythonObject) raises -> PythonObject:
    """`int(value)`."""
    return family_call(builtin_types()[].t_int, value)


def _float(value: PythonObject) raises -> PythonObject:
    """`float(value)`."""
    return family_call(builtin_types()[].t_float, value)


def _eq(value: PythonObject, other: PythonObject) raises -> Bool:
    """`bool(value == other)`."""
    return _truthy(family_call(native_loaded_module("operator").eq, value, other))


def _one_of(value: PythonObject, a: String, b: String) raises -> Bool:
    """`value in (a, b)`."""
    return py_contains(Python.tuple(PythonObject(a), PythonObject(b)), value)


def _set(model: PythonObject, var name: String, value: PythonObject) raises:
    """`setattr(model, name, value)`: PACK's publication of one fitted
    attribute. It is defined here because `partial_fit` writes its stream
    state between its reads (minibatch_partial_stage), exactly where the
    Python method did. (lane typed-core-L4 wave 4f: the resident-table
    forget of a new `cluster_centers_` is gone with the table's x_cluster
    entries: each member state releases its own resident centers when the
    held owner lets it go; no per-set name compare or table lookup.)"""
    py_setattr(model, name^, value)


def _f32(source: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """`_expansion_cluster._f32(source, name)`: `as_f32_c(ndim=2)` and the
    by-name NaN/inf refusal."""
    try:
        return admit_family(source, 2, name, context, finite=True).array
    except error:
        if family_nonfinite(error, name):
            raise Error("mojolearn: " + name + " contains NaN or infinity")
        raise Error(String(error))


def _seed(random_state: PythonObject) raises -> Int:
    """`_expansion_cluster._seed`: None is 0; a non-negative int keeps its
    low 63 bits."""
    if random_state is None:
        return 0
    var b = builtin_types()
    if (py_type(random_state) is not b[].t_int
            or Bool(py=py_call(native_loaded_module("operator").lt, random_state, PythonObject(0)))):
        raise Error("mojolearn: random_state must be None or a non-negative int "
                    + "(the lane's seeded host stream; a RandomState object is not taken)")
    return Int(py=py_call(native_loaded_module("operator").and_, random_state,
                          PythonObject(9223372036854775807)))


def _weights(sample_weight: PythonObject, n: Int, context: PythonObject) raises -> PythonObject:
    """`_expansion_cluster._weights`: None stays None; otherwise
    `check_sample_weight(sample_weight, n, allow_negative=True)`."""
    if sample_weight is None:
        return PythonObject(None)
    var pin = ArrayPin()
    _ = admit_family_weights(sample_weight, n, True, context, pin)
    return pin.keep


def _init_array(init: PythonObject, k: Int, d: Int, context: PythonObject) raises -> PythonObject:
    """Admit explicit initial centers; model execution never invokes init callbacks."""
    ref cpy = Python().cpython()
    if cpy.lib.get_function[Int32]("PyCallable_Check")(init._obj_ptr) != 0:
        raise Error("TypeError: Python init callbacks are not accepted; pass explicit initial centers or use 'k-means++' or 'random'")
    var arr = _f32(init, "init", context)
    if Int(py=arr.shape[0]) != k or Int(py=arr.shape[1]) != d:
        raise Error("The shape of the initial centers " + family_shape_repr(arr) + " does not match "
                    + "the number of clusters " + String(k) + " and features " + String(d) + ".")
    return arr


# ---------------------------------------------------------------- MeanShift
# TOMBSTONE: MeanShiftFit, meanshift_fit_stage, meanshift_fit_call (the MeanShift door's fit UNPACK and typed call)
# deleted by lane typed-core-L4 wave 4e: providers/python/member_xcluster_public_door.mojo `meanshift_public_fit`
# reads in this order and fits through the x_cluster member; recoverable at its parent commit.


# ---------------------------------------------------------------- OPTICS
def _optics_metric(model: PythonObject, context: PythonObject) raises -> OpticsMetric:
    """`OPTICS._metric_code`: (code, p); euclidean at p=2 keeps the
    squared-distance route (-1)."""
    var metric = _attr(model, "metric")
    var params = _attr(model, "metric_params")
    var p_field = _attr(model, "p")
    var p: PythonObject
    if _truthy(params):
        p = _float(family_call(params.get, PythonObject("p"), p_field))
    else:
        p = _float(p_field) if p_field is not None else PythonObject(2.0)
    var pv = Float64(py=p)
    if _eq(metric, PythonObject("minkowski")):
        if optics_minkowski_refused(pv):
            raise Error("p must be >= 1 for minkowski, got " + family_str(p))
        return optics_minkowski_metric(pv)
    if _one_of(metric, "euclidean", "l2"):
        return optics_euclidean_metric()
    var nk = cluster_keys()
    var table = py_item(context, nk[].k_family_cfa_optics_metrics)
    if not py_contains(table, metric):
        var names = py_call(native_loaded_module("operator").add,
                            py_call(native_loaded_module("builtins").sorted, table),
                            Python.list(PythonObject("minkowski")))
        raise Error("NotImplementedError: mojolearn OPTICS: metric=" + family_repr(metric)
                    + " is not implemented; one of " + family_repr(names) + " (x_cluster/NOT_IMPLEMENTED.tsv)")
    return OpticsMetric(Int(py=table[metric]), pv)


# ---------------------------------------------------------------- BisectingKMeans
# TOMBSTONE: BisectFit, bisect_fit_stage, bisect_fit_call (the BisectingKMeans door's fit UNPACK and typed call) deleted by
# lane typed-core-L4 wave 4e: providers.python.member_xcluster_public_door.mojo `bisect_public_fit` reads in this
# order and fits through the x_cluster member; recoverable at its parent commit.


# ---------------------------------------------------------------- AffinityPropagation
# TOMBSTONE: AffinityFit, affinity_fit_stage, affinity_fit_call (the AffinityPropagation door's fit UNPACK and typed
# call) deleted by lane typed-core-L4 wave 4e: providers/python/member_xcluster_public_door.mojo
# `affinity_public_fit` reads in this order and fits through the x_cluster member; recoverable at its parent commit.


# ---------------------------------------------------------------- MiniBatchKMeans
# TOMBSTONE: MiniBatchFit, minibatch_fit_stage, minibatch_fit_call, MiniBatchPartial, minibatch_partial_stage,
# minibatch_partial_call (the MiniBatchKMeans door's fit and partial_fit UNPACK and typed calls) deleted by lane
# typed-core-L4 wave 4f: providers/python/member_xcluster_public_door.mojo `minibatch_public_fit` and
# `minibatch_public_partial_fit` read in this order and run through the x_cluster member (kind 0); recoverable at its
# parent commit.
