# SPDX-License-Identifier: Apache-2.0
"""The door of `SelfOrganizingMap` and `FlowSOM` (lane flowsom-1, 2026-11-29): `fit`, `fit_predict` and `predict`,
reached from bindings/cluster_fit_public_native_pack.mojo (the fits, codes `family_cfa_som_*` /
`family_cfa_flowsom_*`, tested after every older code) and bindings/cluster_public_native_pack.mojo (the predicts,
`family_xc_som_predict` / `family_xc_flowsom_predict`, after every older code), with the binding the family door
resolved and X the lifecycle admitted.

UNPACK: the estimator's parameters read once per call, with their refusals (the reference names: R FlowSOM's `SOM`
and the Python `flowsom` package's `SOMEstimator` / `ConsensusCluster`), X as float32 rows, the given codes and the
importance weights as float32 words. RUN: core/flowsom_api.mojo `FlowsomDriver.run` on the binding's
`flowsom_native_api_v1` table, the GIL released (x_cluster/flowsom.mojo on that binding's column). PACK: the fitted
attributes. Nothing here runs per row: every pass over the rows is the column's."""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type
from bindings.admitted_input_unpack import admit_f32, admit_typed
from bindings.family_common_array_pack import _xc_array
from bindings.cluster_fit_public_native_unpack import _set, _attr, _seed
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_connect_factory_once,
)
from providers.python.x_cluster_out_pyapi_pack import _py_array
from x_cluster.bodies import LINK_WARD, LINK_COMPLETE, LINK_AVERAGE, LINK_SINGLE
from core.flowsom_api import (
    FLOWSOM_ABI, FLOWSOM_COUNT, FLOWSOM_SOM, FLOWSOM_FIT, FLOWSOM_MAP, FLOWSOM_INIT_SAMPLE, FLOWSOM_INIT_PCA,
    FLOWSOM_INIT_GIVEN, FlowsomDriver, FlowsomRequest, FlowsomResultSlot,
)


@fieldwise_init
struct FlowsomConnection(Movable):
    var provider: PythonObject
    var driver: FlowsomDriver


def flowsom_connection(binding: PythonObject) raises -> FlowsomConnection:
    var factory = neural_descriptor_entry(binding, "flowsom_native_api_v1")
    var provider = neural_descriptor_connect_factory_once(factory, String(FLOWSOM_ABI), FLOWSOM_COUNT)
    var driver = FlowsomDriver(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
    var mode = driver.mode()
    if mode != 0 and mode != 1:
        raise Error("flowsom native provider: unsupported compiled numeric mode")
    return FlowsomConnection(provider, driver^)


def _f32_array(values: List[Float32], shape: PythonObject, module: PythonObject,
               context: PythonObject) raises -> PythonObject:
    var flat = _py_array(module, "f", values.unsafe_ptr().bitcast[UInt8](), len(values) * 4)
    return _xc_array(flat, shape, "<f4", "f", context)


def _i32_array(values: List[Int32], shape: PythonObject, module: PythonObject,
               context: PythonObject) raises -> PythonObject:
    var flat = _py_array(module, "i", values.unsafe_ptr().bitcast[UInt8](), len(values) * 4)
    return _xc_array(flat, shape, "<i4", "i", context)


def _is_str(value: PythonObject, b: PythonObject) raises -> Bool:
    return py_type(value) is b.str


def _is_bool(value: PythonObject, b: PythonObject) raises -> Bool:
    return py_type(value) is b.bool


def _int_param(model: PythonObject, name: String, owner: String, lo: Int, b: PythonObject) raises -> Int:
    var value = _attr(model, name)
    if _is_bool(value, b) or _is_str(value, b) or py_type(value) is b.float:
        raise Error("TypeError: " + owner + ": " + name + " must be an integer")
    var v = Int(py=py_call(b.int, value))
    if v < lo:
        raise Error("ValueError: " + owner + ": " + name + " must be at least " + String(lo))
    return v


def _pair(value: PythonObject, name: String, owner: String, b: PythonObject) raises -> Tuple[Float64, Float64]:
    """A (start, end) pair of numbers (R's `alpha = c(0.05, 0.01)`, `radius`)."""
    if (py_type(value) is not b.list and py_type(value) is not b.tuple) or Int(py=py_call(b.len, value)) != 2:
        raise Error("ValueError: " + owner + ": " + name + " must be a (start, end) pair of numbers")
    var a = Float64(py=py_call(b.float, value[0]))
    var c = Float64(py=py_call(b.float, value[1]))
    if not (a >= 0.0 and c >= 0.0) or a != a or c != c:
        raise Error("ValueError: " + owner + ": " + name + " must hold two non-negative numbers")
    return (a, c)


def _distf(value: PythonObject, owner: String, b: PythonObject) raises -> Int:
    """R FlowSOM's `distf`: 1 manhattan, 2 euclidean, 3 chebyshev, 4 cosine, or the name."""
    if _is_str(value, b):
        var s = String(value)
        if s == "manhattan":
            return 1
        if s == "euclidean":
            return 2
        if s == "chebyshev":
            return 3
        if s == "cosine":
            return 4
    elif not _is_bool(value, b) and py_type(value) is b.int:
        var v = Int(py=value)
        if v >= 1 and v <= 4:
            return v
    raise Error("ValueError: " + owner + ": distf must be 1 (manhattan), 2 (euclidean), 3 (chebyshev), 4 (cosine) "
                + "or one of those names")


def _linkage(value: PythonObject, b: PythonObject) raises -> Int:
    if _is_str(value, b):
        var s = String(value)
        if s == "average":
            return LINK_AVERAGE
        if s == "complete":
            return LINK_COMPLETE
        if s == "single":
            return LINK_SINGLE
        if s == "ward":
            return LINK_WARD
    raise Error("ValueError: FlowSOM: linkage must be 'average', 'complete', 'single' or 'ward'")


def _seed_of(model: PythonObject, owner: String) raises -> Int:
    """`seed` (the references' name) or its alias `random_state`, one mechanism; None is 0."""
    var seed = _attr(model, "seed")
    var rs = _attr(model, "random_state")
    if seed is not None and rs is not None:
        raise Error("ValueError: " + owner + ": give seed or random_state, not both (they are one parameter)")
    return _seed(seed if seed is not None else rs)


struct SomUnpacked(Movable):
    var request: FlowsomRequest
    var x: PythonObject
    var codes: PythonObject
    var importance: PythonObject
    var map: Bool

    def __init__(out self, var request: FlowsomRequest, x: PythonObject, codes: PythonObject,
                 importance: PythonObject, map: Bool):
        self.request = request^
        self.x = x
        self.codes = codes
        self.importance = importance
        self.map = map


def _som_unpack(model: PythonObject, source: PythonObject, owner: String, flowsom: Bool, b: PythonObject,
                context: PythonObject) raises -> SomUnpacked:
    """The SOM parameters of either class, in their reference order, and X."""
    var x = admit_f32(source, 2, "X", context)
    var n = x.rows
    var d = x.cols
    if n < 1 or d < 1:
        raise Error("ValueError: " + owner + ": X must have at least one row and one column")
    var xdim = _int_param(model, "xdim", owner, 1, b)
    var ydim = _int_param(model, "ydim", owner, 1, b)
    var rlen = _int_param(model, "rlen", owner, 1, b)
    var mst = _int_param(model, "mst", owner, 1, b)
    var m = xdim * ydim
    if flowsom and m < 2:
        raise Error("ValueError: FlowSOM: xdim * ydim must be at least 2 (the metaclustering clusters the codes)")
    var alpha = _pair(_attr(model, "alpha"), "alpha", owner, b)
    var radius_v = _attr(model, "radius")
    var r0 = -1.0
    var r1 = 0.0
    if radius_v is not None:
        var rr = _pair(radius_v, "radius", owner, b)
        r0 = rr[0]
        r1 = rr[1]
    var distf = _distf(_attr(model, "distf"), owner, b)
    var hood = _attr(model, "neighborhood")
    var gauss = False
    if _is_str(hood, b) and String(hood) == "gaussian":
        gauss = True
    elif not (_is_str(hood, b) and String(hood) == "bubble"):
        raise Error("ValueError: " + owner + ": neighborhood must be 'bubble' or 'gaussian'")
    var training = _attr(model, "training")
    var online = False
    if _is_str(training, b) and String(training) == "online":
        online = True
    elif not (_is_str(training, b) and String(training) == "batch"):
        raise Error("ValueError: " + owner + ": training must be 'batch' or 'online'")
    # init (Python flowsom: init=False draws rows; init=True with initf), initf, codes (R's `codes`)
    var init_v = _attr(model, "init")
    var initf = _attr(model, "initf")
    var codes_v = _attr(model, "codes")
    var init = FLOWSOM_INIT_SAMPLE
    if initf is not None and not (_is_str(initf, b) and String(initf) == "pca"):
        raise Error("TypeError: " + owner + ": initf takes 'pca' (FlowSOM's Initialize_PCA) or None; a Python "
                    + "function is not called. R's default Initialize_KWSP is not built: pass init='pca', "
                    + "init=False (rows of X) or explicit codes")
    if _is_bool(init_v, b):
        if Bool(py=init_v):
            if initf is None:
                raise Error("ValueError: " + owner + ": init=True needs initf; R's default Initialize_KWSP is not "
                            + "built: pass initf='pca', init='pca' or init=False")
            init = FLOWSOM_INIT_PCA
    elif _is_str(init_v, b) and String(init_v) == "pca":
        init = FLOWSOM_INIT_PCA
    elif not (_is_str(init_v, b) and String(init_v) == "sample"):
        raise Error("ValueError: " + owner + ": init must be False or 'sample' (rows of X), True with initf or "
                    + "'pca' (the PCA grid)")
    var codes_keep = PythonObject(None)
    var codes_addr = 0
    if codes_v is not None:
        if init != FLOWSOM_INIT_SAMPLE or (_is_str(init_v, b)):
            raise Error("ValueError: " + owner + ": codes are the initialization; leave init at False")
        var cx = admit_f32(codes_v, 2, "codes", context)
        if cx.rows != m or cx.cols != d:
            raise Error("ValueError: " + owner + ": codes must have shape (xdim * ydim, n_features)")
        codes_keep = cx.array
        codes_addr = cx.address
        init = FLOWSOM_INIT_GIVEN
    if init == FLOWSOM_INIT_SAMPLE and m > n:
        raise Error("ValueError: " + owner + ": xdim * ydim must not exceed n_samples when the codes start from rows "
                    + "of X (pass init='pca' or codes)")
    if init == FLOWSOM_INIT_PCA and n < 2:
        raise Error("ValueError: " + owner + ": the PCA initialization needs at least two rows")
    var imp_v = _attr(model, "importance")
    var imp_keep = PythonObject(None)
    var imp_addr = 0
    if imp_v is not None:
        var ix = admit_f32(imp_v, 1, "importance", context)
        if ix.rows * ix.cols != d:
            raise Error("ValueError: " + owner + ": importance must hold one positive weight per feature")
        var pw = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=ix.address)
        for f in range(d):  # small-loop(features: one weight each, the parameter's own words)
            if not (pw[f] > Float32(0)) or pw[f] == Float32.MAX * Float32(2):
                raise Error("ValueError: " + owner + ": importance must hold one positive weight per feature")
        imp_keep = ix.array
        imp_addr = ix.address
    var map = True
    if not flowsom:
        map = Bool(py=py_call(b.bool, _attr(model, "map")))
    var seed = _seed_of(model, owner)
    var request = FlowsomRequest(x.address, codes_addr, imp_addr, 0, n, d, xdim, ydim, rlen, mst, distf,
                                 1 if gauss else 0, 1 if online else 0, init, seed, 1 if map else 0, 0, 0, 0, 0, 0,
                                 m, alpha[0], alpha[1], r0, r1)
    return SomUnpacked(request^, x.array, codes_keep, imp_keep, map)


def _pack_som(model: PythonObject, result: FlowsomResultSlot, n: Int, d: Int, m: Int, mapped: Bool,
              array_module: PythonObject, context: PythonObject) raises:
    _set(model, "codes_", _f32_array(result.storage[0].codes, Python.tuple(m, d), array_module, context))
    if mapped:
        var labels = _i32_array(result.storage[0].labels, Python.tuple(n), array_module, context)
        _set(model, "cluster_labels_", labels)
        _set(model, "distances_", _f32_array(result.storage[0].dist, Python.tuple(n), array_module, context))
    else:
        _set(model, "cluster_labels_", PythonObject(None))
        _set(model, "distances_", PythonObject(None))
    _set(model, "radius_", PythonObject(result.storage[0].radius))
    _set(model, "n_features_in_", PythonObject(d))


def som_fit(model: PythonObject, binding: PythonObject, source: PythonObject, context: PythonObject) raises:
    """`SelfOrganizingMap.fit(X)`."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var u = _som_unpack(model, source, "SelfOrganizingMap", False, b, context)
    var connection = flowsom_connection(binding)
    var result = FlowsomResultSlot()
    var n = u.request.n
    var d = u.request.d
    var m = u.request.m
    # RUN
    try:
        with GILReleased(Python()):
            connection.driver.run(FLOWSOM_SOM, u.request, result)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = u
        _ = connection
        raise released_error^
    _ = connection.provider  # the provider pin outlives the released call (its last use is never inside it)
    _ = u.x
    _ = u.codes
    _ = u.importance
    # PACK
    mods.released()
    var array_module = mods.module("array")
    _pack_som(model, result, n, d, m, u.map, array_module, context)
    if u.map:
        _set(model, "labels_", _attr(model, "cluster_labels_"))
    else:
        _set(model, "labels_", PythonObject(None))
    _ = result^


def flowsom_fit(model: PythonObject, binding: PythonObject, source: PythonObject, context: PythonObject) raises:
    """`FlowSOM.fit(X)`: the map, the codes' tree and the consensus metaclustering."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var u = _som_unpack(model, source, "FlowSOM", True, b, context)
    var m = u.request.m
    var n_clusters = _int_param(model, "n_clusters", "FlowSOM", 1, b)
    if n_clusters > m:
        raise Error("ValueError: FlowSOM: n_clusters must not exceed xdim * ydim (the codes are clustered)")
    var k_v = _attr(model, "K")
    var k_inner = n_clusters
    if k_v is not None:
        k_inner = _int_param(model, "K", "FlowSOM", 1, b)
    var reps = _int_param(model, "H", "FlowSOM", 1, b)
    var prop = Float64(py=py_call(b.float, _attr(model, "resample_proportion")))
    if not (prop > 0.0 and prop <= 1.0):
        raise Error("ValueError: FlowSOM: resample_proportion must be in (0, 1]")
    # Python flowsom / ConsensusClusterPlus: int(m * proportion) codes per repetition
    var ms = Int(Float64(m) * prop)
    if ms < 2 or ms < k_inner:
        raise Error("ValueError: FlowSOM: each repetition draws int(xdim * ydim * resample_proportion) = "
                    + String(ms) + " codes, fewer than 2 or than K = " + String(k_inner))
    var linkage = _linkage(_attr(model, "linkage"), b)
    u.request.n_clusters = n_clusters
    u.request.k_inner = k_inner
    u.request.reps = reps
    u.request.ms = ms
    u.request.linkage = linkage
    var connection = flowsom_connection(binding)
    var result = FlowsomResultSlot()
    var n = u.request.n
    var d = u.request.d
    # RUN
    try:
        with GILReleased(Python()):
            connection.driver.run(FLOWSOM_FIT, u.request, result)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = u
        _ = connection
        raise released_error^
    _ = connection.provider  # the provider pin outlives the released call (its last use is never inside it)
    _ = u.x
    _ = u.codes
    _ = u.importance
    # PACK
    mods.released()
    var array_module = mods.module("array")
    _pack_som(model, result, n, d, m, True, array_module, context)
    var meta_labels = _i32_array(result.storage[0].meta_labels, Python.tuple(n), array_module, context)
    _set(model, "metacluster_labels_", meta_labels)
    _set(model, "labels_", meta_labels)
    _set(model, "metaclustering_", _i32_array(result.storage[0].meta, Python.tuple(m), array_module, context))
    _set(model, "consensus_matrix_", _f32_array(result.storage[0].consensus, Python.tuple(m, m), array_module,
                                                context))
    # the tree's m - 1 edges in the order Prim added them: (parent, node) and the euclidean length
    var edges = List[Int32](capacity=2 * (m - 1))
    var lengths = List[Float32](capacity=m - 1)
    for s in range(1, m):  # small-loop(codes: one tree edge per code after the first)
        var node = Int(result.storage[0].order[s])
        edges.append(result.storage[0].parent[node])
        edges.append(Int32(node))
        lengths.append(result.storage[0].lengths[node])
    _set(model, "mst_edges_", _i32_array(edges, Python.tuple(m - 1, 2), array_module, context))
    _set(model, "mst_lengths_", _f32_array(lengths, Python.tuple(m - 1), array_module, context))
    _set(model, "n_clusters_", PythonObject(n_clusters))
    _ = result^


def _predict_run(model: PythonObject, binding: PythonObject, source: PythonObject, owner: String, meta_addr: Int,
                 m_meta: Int, context: PythonObject) raises -> PythonObject:
    """The map of X on the fitted `codes_` and the `distf` and `importance` parameters; `meta_addr` != 0: the
    metacluster of each row's code (the m_meta words there), else the code itself."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var x = admit_f32(source, 2, "X", context)
    var n = x.rows
    var d = x.cols
    var codes = admit_f32(_attr(model, "codes_"), 2, "codes_", context)
    var m = codes.rows
    if codes.cols != d:
        raise Error("ValueError: " + owner + ": X has " + String(d) + " features, the codes " + String(codes.cols))
    if meta_addr != 0 and m_meta != m:
        raise Error("ValueError: FlowSOM: metaclustering_ must hold one label per code")
    var distf = _distf(_attr(model, "distf"), owner, b)
    var imp_v = _attr(model, "importance")
    var imp_keep = PythonObject(None)
    var imp_addr = 0
    if imp_v is not None:
        var ix = admit_f32(imp_v, 1, "importance", context)
        if ix.rows * ix.cols != d:
            raise Error("ValueError: " + owner + ": importance must hold one positive weight per feature")
        imp_keep = ix.array
        imp_addr = ix.address
    var request = FlowsomRequest(x.address, codes.address, imp_addr, meta_addr, n, d, m, 1, 1, 1, distf, 0, 0, 0, 0,
                                 1, 0, 0, 0, 0, 0, m, 0.0, 0.0, 0.0, 0.0)
    var connection = flowsom_connection(binding)
    var result = FlowsomResultSlot()
    # RUN
    try:
        with GILReleased(Python()):
            connection.driver.run(FLOWSOM_MAP, request, result)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = x
        _ = codes
        _ = imp_keep
        _ = connection
        raise released_error^
    _ = connection.provider  # the provider pin outlives the released call (its last use is never inside it)
    _ = x^
    _ = codes^
    _ = imp_keep
    # PACK
    mods.released()
    var array_module = mods.module("array")
    var out: PythonObject
    if meta_addr != 0:
        out = _i32_array(result.storage[0].meta_labels, Python.tuple(n), array_module, context)
    else:
        out = _i32_array(result.storage[0].labels, Python.tuple(n), array_module, context)
    _ = result^
    return out


def som_predict(model: PythonObject, binding: PythonObject, source: PythonObject,
                context: PythonObject) raises -> PythonObject:
    """`SelfOrganizingMap.predict(X)`: each row's nearest code."""
    return _predict_run(model, binding, source, "SelfOrganizingMap", 0, 0, context)


def flowsom_predict(model: PythonObject, binding: PythonObject, source: PythonObject,
                    context: PythonObject) raises -> PythonObject:
    """`FlowSOM.predict(X)`: each row's metacluster through its nearest code."""
    var mc = admit_typed(_attr(model, "metaclustering_"), "<i4", 1, "metaclustering_", context)
    var m_meta = mc.shape[0] if len(mc.shape) == 1 else -1
    var out = _predict_run(model, binding, source, "FlowSOM", mc.addr, m_meta, context)
    _ = mc^  # the admitted labels stay alive through the native call above
    return out
