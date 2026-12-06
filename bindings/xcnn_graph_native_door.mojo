# SPDX-License-Identifier: Apache-2.0
"""`GCNConv.forward` and `SAGEConv.forward` (python/mojolearn/_expansion_cnn.py)
as one native call each, through `xcnn_native_call` (bindings/xcnn_native.mojo):
the edge-index admission, the identity graph key and the cached graph, the
CSR views (`x_cnn_csr_build`), the per-entry value moves on the device
(`x_cnn_perm_gather`, `x_cnn_vals_t`; they were NumPy fancy indexing), GCN's
self loops and normalization, and the host or resident propagation, with
the same entries, argument words and residency bits as the Python bodies.
The fields the backward operations read (`_x`, `_g`, `_vals`, `_xdev`,
`_ydev`) are written under the same names; the graph is a dict record of its
exact host arrays. SAGEConv's host-form forward saves its buffers in ONE
native owner, `_sage_saved` (bindings/xcnn_sage_saved_owner_pack.mojo; lane
bm-rest-graph, 2026-11-23: they were the `_xs`, `_max_aux`, `_pre`, `_den`,
`_nograph` and `_y` arrays and the `_x` of lin_l, lin and the ReLU).

Native buffers own allocation, dtype admission and integer edge conversion;
NumPy supplies exact native ndarray containers for completed results.

This file is the UNPACK/PACK boundary (lane doorsplit-cnn-xseq, 2026-11-11):
it reads and writes the layers' Python fields, admits and allocates arrays
and resident handles, and keeps the graph cache. The refusals, shape words,
host word moves and every native entry call are the RUN half in
`x_cnn/graph_run.mojo`; the GIL is released around each entry call there,
where `xcnn_call` released it before the split. The graph build (edges, CSR
views, GCN loops, gather, normalization) and both host-form backwards are
the typed entries of `x_cnn/graph_layer_run.mojo` (lane py-msel-prep-cnn,
2026-11-14), run over native storage (`GraphTableCalls`) with the GIL
released once; a new graph's buffers are published as views pinned by one
native owner (bindings/xcnn_graph_store_owner_pack.mojo; audit lane ACNN,
wave 6: the build had allocated them as host arrays by calling back into
Python from inside its run).
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here
from bindings.py_device_work_released import DeviceWorkReleased
from bindings.py_cpython_table import cpython_table
from bindings.mode_metadata_native_door import _fields
from bindings.native_buffer_owner_pack import native_buffer_view
from bindings.borrowed_buffer_pyapi_unpack import AdmittedBorrowedBuffer
from bindings.neural_block_admission_door import neural_plain_value, neural_string_keys
from bindings.native_loaded_module_door import NativeModules
from bindings.sequential_admission_door import sequential_admit_value
from bindings.sequential_inputs_door import sequential_input
from bindings.xseq_native_common_door import XseqStream
from bindings.xcnn_conv_native_door import _snapshot, _dimension, _relu_backward, xcnn_relu_forward
from core.cast_in import cast_in_kind
from bindings.py_balanced import py_call, py_type, py_get, py_setitem
from bindings.py_optional import py_present
from bindings.xcnn_common_door import (
    xcnn_device_word,
    xcnn_builtins, xcnn_entries, xcnn_ref, xcnn_word, xcnn_ptr, xcnn_mixed, xcnn_idn, XCNN_F_GRAPH, xcnn_is_t,
    xcnn_on_dev, xcnn_new, xcnn_wrap, xcnn_host_of, xcnn_host_f32, xcnn_f32, xcnn_addr,
    xcnn_shape, xcnn_size, xcnn_tuple, xcnn_host_i32, xcnn_device_io_off,
    xcnn_reshape_t, xcnn_out_new, xcnn_plain_scalar,
    xcnn_device_init, xcnn_device_inherit, xcnn_reshape, xcnn_slice_f32, xcnn_state_mapping,
)
# lane XCS (wave 7): the graph layers' resident table is the native owner's (x_cnn/resident_table.mojo); it was a
# Python `_Dev`. The attach tag (`_gdev_for`, `_gdev_g`) and the saved handles (`_xdev`, `_ydev`) stay Python fields:
# they hold the identity of the cache record and the owner, and handle words of slots only their forward rewrites
from bindings.xcnn_common_door import (
    xcnn_res, xcnn_res_get, xcnn_res_upload, xcnn_res_handle, xcnn_res_words, xcnn_res_on, xcnn_res_pop, xcnn_res_put,
)
from bindings.xcnn_resident_owner_pack import xcnn_resident_is
from bindings.xcnn_common_door import xcnn_numpy
from x_cnn.graph_layer_run import (
    GraphEdgeWords, GraphStore, GraphTableCalls, SageShape, SageEntries, SageWeights, SageGrads, SageSaved,
    graph_edges_words_run, gcn_graph_weights, gcn_graph_store_finish, sage_graph_store_finish, gcn_backward_host_run, gcn_forward_host_run, sage_forward_host_run,
    sage_backward_saved_run,
)
from bindings.xcnn_sage_saved_owner_pack import SageSavedOwner, sage_saved_owner_new
from bindings.xcnn_graph_store_owner_pack import graph_store_publish
from x_cnn.graph_run import (
    graph_run_bytes_equal, graph_run_csr_words, graph_run_check_edge_layout, graph_run_check_cache_dims, graph_run_check_index_layout,
    graph_run_check_gemm, graph_run_check_graph_x, graph_run_check_x,
    graph_run_check_bias, graph_run_check_gcn_weight, graph_run_check_root_weight, graph_run_check_linear_input,
    graph_run_check_linear_weights, graph_run_check_linear_gradient, graph_run_check_gradient,
    graph_run_check_channels, graph_run_check_features, graph_run_check_aggr, graph_run_aggr_kind,
    graph_run_sage_res_form, graph_run_gcn_bound, graph_run_fan_in_bound, graph_run_ones,
    graph_run_csr_build, graph_run_gather, graph_run_vals_t,
    graph_run_linear_forward, graph_run_linear_backward, graph_run_gcn_loops,
    graph_run_gcn_norm, graph_run_gcn_backward, graph_run_sage_backward,
)
from x_cnn.graph_dev_run import (
    GraphDevAttach, SageDevIo, graph_dev_attach_run, gcn_forward_dev_run, gcn_backward_dev_run,
    sage_forward_dev_run, sage_backward_dev_run,
)
from bindings.xcnn_keys_unpack import (
    xcnn_keys, XCNN_OPN_GCN_BACKWARD, XCNN_OPN_GCN_CACHED, XCNN_OPN_GCN_CACHED_SET, XCNN_OPN_GCN_FORWARD,
    XCNN_OPN_GCN_INIT, XCNN_OPN_LINEAR_BACKWARD, XCNN_OPN_LINEAR_FORWARD, XCNN_OPN_LINEAR_INIT,
    XCNN_OPN_RELU_BACKWARD, XCNN_OPN_RELU_FORWARD, XCNN_OPN_RELU_INIT, XCNN_OPN_SAGE_BACKWARD, XCNN_OPN_SAGE_CACHED,
    XCNN_OPN_SAGE_CACHED_SET, XCNN_OPN_SAGE_FORWARD, XCNN_OPN_SAGE_INIT,
)
from bindings.py_balanced import py_item
from bindings.torch_parameter_form_pack import torch_parameter_form


def _ones(count: Int, context: PythonObject) raises -> PythonObject:
    var out = xcnn_host_f32([count], context)
    graph_run_ones(Int(py=xcnn_addr(out)), count)
    _ = out
    return out


def _graph_key(n: Int, arrays: PythonObject, views: PythonObject, cached: Bool,
               context: PythonObject) raises -> PythonObject:
    # Original references establish graph identity; metadata is read only from
    # admitted native views retained for this call. No input protocol lookup.
    # p3-cnn-sequence-tsa (hazard A, caller-aliased input): the key also
    # holds an owned byte snapshot of each admitted buffer (one C-level copy
    # through the buffer protocol, compared against the live input by `_key_matches`), so an
    # in-place edit of edge_index / edge_weight (same object, same address)
    # misses and rebuilds the graph and its resident copy. The copy and the
    # compare are far cheaper than the CSR build they guard.
    # fx-rows (2026-11-18): a `cached=True` layer keys by identity and layout
    # only (0.8.55's `_GraphKey`, PyG's cached=True), so its key takes no
    # snapshot (None in the fourth word): no 16 E byte copy at the miss and
    # no compare per forward. The missing snapshot IS the key's stored
    # `cached` word (fx-audit-fixes, 2026-11-18): a hit reads it from the key
    # (`_key_matches`), never from the layer, so a forward does no field read
    # or admission for it. Setting `layer.cached` goes through the native
    # setter (`_graph_cached_set`), which drops the cache, so the next forward
    # misses and builds a key of the new kind.
    var bi = xcnn_builtins()
    var sig = Python.list()
    for i in range(len(views)):  # small-loop(one or two graph inputs)
        var a = views[i]
        var item = PythonObject(None)
        if a is not None:
            var snap = PythonObject(None)
            if not cached:
                snap = py_call(bi.bytes, a[0] if i == 0 else a)
            item = (Python.tuple(a[1], a[6], a[3], snap) if i == 0
                    else Python.tuple(xcnn_tuple(xcnn_shape(a)), String(a.dtype.str), xcnn_addr(a), snap))
        _ = py_call(sig.append, item)
    return Python.tuple(n, arrays, py_call(xcnn_builtins().tuple, sig))


def _graph_cached(fields: PythonObject) raises -> Bool:
    """The layer's `cached` word, read at a cache miss only (the hit reads
    it from the key). A layer made before `cached` existed (a loaded
    pickle) has no field: False."""
    var nk = xcnn_keys()
    var word = py_get(fields, nk[].k_cached, PythonObject(False))
    neural_plain_value(word, 0, PythonObject(None))
    return word is not None and Bool(py=word)


def _graph_cached_set(layer: PythonObject, value: PythonObject, context: PythonObject) raises -> PythonObject:
    """`layer.cached = value`: store the word and drop the graph cache, so
    the next forward misses and keys the graph under the new setting (the
    forward never reads the attribute on a hit)."""
    var fields = _fields(layer)
    var nk = xcnn_keys()
    py_setitem(fields, nk[].k_cached, Bool(py=py_call(xcnn_builtins().bool, value)))
    py_setitem(fields, nk[].k__gcache, PythonObject(None))
    return PythonObject(None)


def _graph_sig_admit(sig: PythonObject) raises:
    # The cached signature `_graph_key` built: per graph input None or an
    # exact 4-tuple (shape, dtype string, address, owned byte snapshot or
    # None for a `cached=True` key). The
    # snapshot is an exact `bytes` (compared by its builtin ==, no Python
    # hook), which the generic neural_plain_value scan does not admit: a
    # cache hit on the second forward raised "Python conversion hooks are
    # not supported" (0.8.66 freeze, identity lane x-cnn-gcn infer-model).
    var bi = xcnn_builtins()
    if py_type(sig) is not bi.tuple:
        raise Error("TypeError: graph cache key requires native metadata")
    for i in range(len(sig)):  # small-loop(one or two graph inputs)
        var item = sig[i]
        if item is None:
            continue
        if py_type(item) is not bi.tuple or len(item) != 4 or (item[3] is not None and py_type(item[3]) is not bi.bytes):
            raise Error("TypeError: graph cache key requires native metadata")
        for j in range(3):  # small-loop(three layout words of one graph input)
            neural_plain_value(item[j], 0, PythonObject(None))


def _key_matches(a: PythonObject, n: Int, arrays: PythonObject, views: PythonObject,
                 context: PythonObject) raises -> Bool:
    """The cached graph key `a` (`_graph_key`, built once at the miss)
    against this call's inputs, without building a new key: n, the original
    owners by identity, each input's layout words, then the live bytes
    against the key's owned snapshot (`graph_run_bytes_equal`, split across
    the host pool, GIL released). The verdict is the one a fresh key's `==`
    gave; the fresh key's Python `bytes` copy of the whole input per forward
    (16 E bytes for a (2, E) int64 edge_index: an allocation, its page faults
    and a copy, then a serial compare; +2 to +3.5 ms per GCN/SAGE call on the
    L40S board, rows of 1.26M edges) is gone (lane fb-neural, 2026-11-17).
    A non-contiguous input keeps the logical-order `bytes` compare.

    A key built under the layer's `cached=True` (fx-rows 2026-11-18) holds no
    snapshot: identity and layout decide the hit and no byte is read (the
    0.25-0.7 ms compare of a 1.26M-edge index per forward on the L40S board,
    gcn/graphsage rows). The key carries the word, so the hit reads no layer
    field (fx-audit-fixes, 2026-11-18); `_graph_cached_set` drops the cache
    when the attribute changes."""
    var bi = xcnn_builtins()
    if py_type(a) is not bi.tuple or len(a) != 3 or py_type(a[1]) is not bi.tuple:
        raise Error("TypeError: graph cache key requires native metadata")
    neural_plain_value(a[0], 0, PythonObject(None))
    _graph_sig_admit(a[2])
    if Int(py=a[0]) != n or len(a[1]) != len(arrays):
        return False
    for i in range(len(arrays)):  # small-loop(original graph buffer owners)
        if a[1][i] is not arrays[i]:
            return False
    var sig = a[2]
    if len(sig) != len(views):
        return False
    for i in range(len(views)):  # small-loop(one or two graph inputs)
        var item = sig[i]
        var v = views[i]
        if v is None or item is None:
            if not (v is None and item is None):
                return False
            continue
        var live = 0
        var nbytes = 0
        var contiguous = True
        if i == 0:
            # the edge view: (pin, shape, strides, address, itemsize, kind, dtype str, native order)
            if not Bool(py=item[0] == v[1]) or not Bool(py=item[1] == v[6]) or not Bool(py=item[2] == v[3]):
                return False
            var rows = Int(py=v[1][0])
            var cols = Int(py=v[1][1])
            var size = Int(py=v[4])
            nbytes = rows * cols * size
            contiguous = nbytes == 0 or ((cols <= 1 or Int(py=v[2][1]) == size)
                                         and (rows <= 1 or Int(py=v[2][0]) == cols * size))
            live = Int(py=v[3])
        else:
            if (not Bool(py=item[0] == xcnn_tuple(xcnn_shape(v))) or not Bool(py=item[1] == PythonObject(String(v.dtype.str)))
                    or not Bool(py=item[2] == xcnn_addr(v))):
                return False
            nbytes = Int(py=v.nbytes)
            contiguous = Bool(py=v.flags.c_contiguous)
            live = Int(py=xcnn_addr(v))
        var snap = item[3]
        if snap is None:
            continue  # a `cached=True` key: identity and layout decide
        if not contiguous:
            if not Bool(py=snap == py_call(bi.bytes, v[0] if i == 0 else v)):
                return False
            continue
        if len(snap) != nbytes:
            return False
        var t = cpython_table()
        var stored = t[].PyBytes_AsString(snap._obj_ptr)
        if stored == 0:
            raise Error("TypeError: graph cache key requires native metadata")
        var equal = False
        var py = Python()
        try:
            with DeviceWorkReleased():
                equal = graph_run_bytes_equal(live, stored, nbytes)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = v
            _ = snap
            raise released_error^
        _ = snap  # the snapshot and the pinned view stay alive through the compare
        _ = v
        if not equal:
            return False
    return True


def _edge_view(source: PythonObject, context: PythonObject) raises -> PythonObject:
    var b = xcnn_builtins()
    var cls = py_type(source)
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var a = Optional[PythonObject]()
    if cls is b.tuple or cls is b.list:
        if len(source) == 2 and (py_type(source[0]) is b.list or py_type(source[0]) is b.tuple) and (py_type(source[1]) is b.list or py_type(source[1]) is b.tuple):
            if len(source[0]) == 0 and len(source[1]) == 0:
                a = xcnn_host_i32([2, 0], context)
    if not a:
        sequential_admit_value(source, context)
        a = py_present(sequential_input(source, context))
    # Retain one real buffer export and immutable layout words for the whole
    # public operation, including signed strides and non-native byte order.
    var pin = native_buffer_view(a.value())
    var borrowed = AdmittedBorrowedBuffer(pin)
    var layout = borrowed.layout.value().copy()
    graph_run_check_edge_layout(layout.shape)
    var dtype = a.value().dtype
    var item = layout.itemsize
    var kind = cast_in_kind(Int(py=dtype.num), item, "edge_index")
    return Python.tuple(pin, xcnn_tuple(layout.shape), xcnn_tuple(layout.strides), layout.address, item, kind,
                        String(dtype.str), String(dtype.byteorder) != ">")


# Audit lane ACNN (wave 6): `GraphDoorCalls` (the door's `GraphCalls`: it allocated every buffer of the graph
# build as a Python host array from inside the typed run, and released the GIL around each entry) is deleted. The
# build runs over native storage (x_cnn/graph_layer_run.mojo `GraphTableCalls`): the caller's edge arrays read with
# the GIL held, the rest (`gcn_graph_store_finish` / `sage_graph_store_finish`) with it released once; its published buffers are views pinned by one owner
# (bindings/xcnn_graph_store_owner_pack.mojo `graph_store_publish`); the host backwards call the same
# `GraphTableCalls` inside one GIL release. `_graph_pack` went with it. rg: no other user of either.


def _edge_words(ei: PythonObject) raises -> GraphEdgeWords:
    """UNPACK the admitted edge view's words (the words `_edges_run` read;
    x_cnn/graph_layer_run.mojo `graph_edges_words_run`, run with the GIL
    held). The caller keeps `ei` (its buffer pin) alive through that call."""
    return GraphEdgeWords(Int(py=ei[3]), Int(py=ei[2][0]), Int(py=ei[2][1]), Int(py=ei[1][1]), Int(py=ei[4]),
                          Int(py=ei[5]), Bool(py=ei[7]))


def _graph_admit(g: PythonObject, context: PythonObject) raises:
    neural_string_keys(g)
    var nk = xcnn_keys()
    neural_plain_value(py_item(g, nk[].k_n), 0, PythonObject(None))
    neural_plain_value(py_item(g, nk[].k_nnz), 0, PythonObject(None))
    var n = Int(py=py_item(g, nk[].k_n))
    var count = Int(py=py_item(g, nk[].k_nnz))
    graph_run_check_cache_dims(n, count)
    for name in ["src", "dst", "csr_f", "csr_t", "order_f", "order_t"]:  # small-loop(cached CSR buffer metadata)
        var array = g[PythonObject(name)]
        if py_type(array) is not py_item(context, nk[].k_ndarray):
            raise Error("TypeError: cached graph storage requires exact native arrays")
        var dtype = array.dtype
        if Int(py=dtype.num) != 5 or not Bool(py=dtype.isnative):
            raise Error("TypeError: cached graph indices require native int32 storage")
        var expected = graph_run_csr_words(n, count) if name.startswith("csr_") else count
        graph_run_check_index_layout(xcnn_shape(array), expected)
        _ = xcnn_addr(array)


# Lane FW-CNN (wave 6): `_vals_t` (the host transposed values, its own crossing) is deleted: `_graph_dev` allocates
# its array and the computation is a step of x_cnn/graph_dev_run.mojo `graph_dev_attach_run` (rg: no other caller).


# ---------------------------------------------------------------- host operations

# `_bias_rows` (the bias broadcast to a Python array for the GCN forward's add) removed 2026-11-22 by lane bm-trees:
# x_cnn/graph_layer_run.mojo `gcn_forward_host_run` writes the rows into its own buffer.


def _linear_forward(lin: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_Linear.forward(x)`."""
    var fields = _linear_fields(lin, context)
    var entries = xcnn_entries(lin, fields, context)
    var fx = _snapshot(x, "x", context)
    var shape = xcnn_shape(fx)
    var nk = xcnn_keys()
    graph_run_check_linear_input(shape, Int(py=py_item(fields, nk[].k_in_features)))
    var values = _linear_weights(fields, context)
    var rows = shape[0]
    var out = xcnn_host_f32([rows, Int(py=py_item(fields, nk[].k_out_features))], context)
    var a_x = xcnn_ptr(fx)
    var a_w = xcnn_ptr(values[0])
    var a_b = xcnn_ptr(values[1])
    var a_out = xcnn_ptr(out)
    var d = Int(py=py_item(fields, nk[].k_in_features))
    var f = Int(py=py_item(fields, nk[].k_out_features))
    var key = xcnn_ref(entries)
    var py = Python()
    try:
        with DeviceWorkReleased():
            graph_run_linear_forward(key, a_x, a_w, a_b, a_out, rows, d, f)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = out
        _ = values
        _ = fx
        raise released_error^
    _ = fx  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    py_setitem(fields, nk[].k__x, fx)
    _ = values
    return out


# ---------------------------------------------------------------- resident graph

# Lane FW-CNN (wave 6): `_adopt` (an old view popped and freed, the new one inserted) and `_csr_upload` (one CSR view
# made resident) are deleted: their steps are `_graph_dev`'s table writes and x_cnn/graph_dev_run.mojo
# `graph_dev_attach_run` (rg: no other caller of either; the `_adopt` of sequence/ and tsa_autoarima are their own).


def _graph_dev(layer: PythonObject, fields: PythonObject, entries: PythonObject, dev: PythonObject, g: PythonObject,
               vals_f: PythonObject, vals_t: PythonObject, context: PythonObject) raises:
    """`_graph_dev(layer, b, dev, g, vals_f, vals_t)`: the resident CSR views
    and values of graph `g`, uploaded once per graph."""
    var b = xcnn_builtins()
    var nk = xcnn_keys()
    neural_plain_value(py_get(fields, nk[].k__gdev_for), 0, PythonObject(None))
    var tag = Python.tuple(PythonObject(Int(g._obj_ptr)), PythonObject(Int(dev._obj_ptr)))
    if Bool(py=py_get(fields, nk[].k__gdev_for) == tag) and py_get(fields, nk[].k__gdev_g) is g:
        return
    var n = Int(py=py_item(g, nk[].k_n))
    var nnz = Int(py=py_item(g, nk[].k_nnz))
    # UNPACK (lane FW-CNN wave 6): the values admitted, the host transposed values' array, the value arrays taken
    # from the table (the ones `xcnn_dev_upload` took), the old CSR views popped from the table; RUN: the device
    # program as one call (x_cnn/graph_dev_run.mojo `graph_dev_attach_run`); PACK: the new views into the table.
    var csr_f = py_item(g, nk[].k_csr_f)
    var csr_t = py_item(g, nk[].k_csr_t)
    var vf = xcnn_f32(vals_f, "values", context)
    var compute_t = vals_t is None
    var vt = xcnn_host_f32([nnz], context) if compute_t else xcnn_f32(vals_t, "values", context)
    var vf_up = vf if Int(py=vf.size) else xcnn_host_f32([1], context)   # a value block of no entry: one zero word
    var vt_up = vt if Int(py=vt.size) else xcnn_host_f32([1], context)
    var vf_count = Int(py=vf_up.size)
    var vt_count = Int(py=vt_up.size)
    var vf_h = xcnn_res_get(fields, entries, "vals_f", vf_count, context)
    var vt_h = xcnn_res_get(fields, entries, "vals_t", vt_count, context)
    var order_f = py_item(g, nk[].k_order_f)
    var order_t = py_item(g, nk[].k_order_t)
    var attach = GraphDevAttach(
        0, 0, xcnn_ptr(csr_f), xcnn_ptr(csr_t), n, nnz, xcnn_ptr(vf) if compute_t else 0, compute_t,
        xcnn_ptr(order_f) if compute_t else 0, xcnn_ptr(order_t) if compute_t else 0,
        xcnn_ptr(vt) if compute_t else 0, xcnn_ptr(vf_up), vf_count, xcnn_word(vf_h), xcnn_ptr(vt_up), vt_count,
        xcnn_word(vt_h))
    # the old views leave the table last, after every admission, right before the run that frees them
    # lane XCS: `h.pop("csr_f", None)` / `h.pop("csr_t", None)` on the layer's native owner (its record's entries)
    attach.old_f = xcnn_res_pop(dev, "csr_f")
    attach.old_t = xcnn_res_pop(dev, "csr_t")
    # audit lane ACNN (wave 6): the tag stops naming the previous graph as its views leave the table (the run frees
    # them first). A run that raises then leaves no tag, so the next forward attaches again whatever its graph; with
    # the tag kept, a forward back on the previous graph matched it and read a table with no views (KeyError). Once
    # per new graph; a success writes the new tag below.
    py_setitem(fields, nk[].k__gdev_for, PythonObject(None))
    var key = xcnn_ref(entries)
    var hf = 0
    var ht = 0
    var py = Python()
    try:
        with DeviceWorkReleased():
            var made = graph_dev_attach_run(key, attach)
            hf = made[0]
            ht = made[1]
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = order_t
        _ = csr_t
        _ = vf
        _ = vt
        _ = tag
        _ = order_f
        _ = csr_f
        _ = vt_up
        _ = vf_up
        raise released_error^
    _ = vf  # every host array the run read stays alive through the call above
    _ = vt
    _ = vf_up
    _ = vt_up
    _ = order_f
    _ = order_t
    # `h["csr_f"] = (hf, words)`, `h["csr_t"] = (ht, words)`: appended to the native table (both were popped above)
    xcnn_res_put(dev, "csr_f", hf, max(Int(py=csr_f.size), 1))
    xcnn_res_put(dev, "csr_t", ht, max(Int(py=csr_t.size), 1))
    py_setitem(fields, nk[].k__gdev_for, tag)
    py_setitem(fields, nk[].k__gdev_g, g)


def _dev_h(dev: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """`dev.h[name][0]` of the layer's native owner (lane XCS, wave 7); a name the table does not hold raises
    KeyError with the name, as the dict subscript did."""
    var h = xcnn_res_handle(dev, name)
    if h == 0:
        raise Error("KeyError: '" + name + "'")
    return PythonObject(h)


def _dev_pair(dev: PythonObject, first: String, second: String, context: PythonObject) raises -> PythonObject:
    """(`_dev_h(dev, first)`, `_dev_h(dev, second)`) of the layer's native owner."""
    return Python.tuple(_dev_h(dev, first, context), _dev_h(dev, second, context))


# Lane FW-CNN (wave 6): the per-entry wrappers `_download`, `_gemm_m`, `_spmm_m`, `_bias_m`, `_add_m` and
# `_graph_op_m` (each resolved the entry and released the GIL for one step of a device program the door composed)
# are deleted: the programs are x_cnn/graph_dev_run.mojo `gcn_forward_dev_run` / `sage_forward_dev_run`, one call
# each (rg: no other caller; the `_download` of survx/ and gaussian_process/ are their own).


# ---------------------------------------------------------------- GCNConv

def _gcn_graph(fields: PythonObject, entries: PythonObject, n: Int, edge_index: PythonObject, edge_weight: PythonObject,
               context: PythonObject) raises -> PythonObject:
    """`GCNConv._graph(n, edge_index, edge_weight)`: (g, vals). UNPACK the
    edge view and the weights' address; RUN x_cnn/graph_layer_run.mojo
    `gcn_graph_run`'s steps (the reads of the caller's arrays with the GIL
    held, the rest released); PACK the cached record."""
    var words = _edge_words(edge_index)
    var weight = 0
    var weight_count = 0
    if edge_weight is not None:
        weight_count = xcnn_size(xcnn_shape(edge_weight))
        weight = xcnn_ptr(edge_weight)
    var nk = xcnn_keys()
    var normalize = Bool(py=py_item(fields, nk[].k_normalize))
    var loops = Bool(py=py_item(fields, nk[].k_add_self_loops))
    var improved = Bool(py=py_item(fields, nk[].k_improved))
    var route = xcnn_idn(entries, XCNN_F_GRAPH)
    xcnn_numpy(context)   # the published views are ndarrays, as the host arrays were (it ran at the first one)
    var key = xcnn_ref(entries)
    # audit lane ACNN (wave 6): the build allocates its buffers natively (x_cnn/graph_layer_run.mojo
    # `GraphTableCalls`; it called back into Python for each buffer, `GraphDoorCalls.alloc_*`). The caller's
    # edge_index and edge_weight are read with the GIL held, as f2ed0dbf1e read them (second run); the rest of the
    # build reads only its own buffers and runs with the GIL released once. PACK: views pinned by one owner, no copy.
    var calls = GraphTableCalls(key)
    var edges = graph_edges_words_run(calls, words, n)
    var wv = gcn_graph_weights(calls, edges, weight, weight_count)
    var store = GraphStore()
    var py = Python()
    with DeviceWorkReleased():
        store = gcn_graph_store_finish(calls, edges, wv[0], wv[1], n, normalize, loops, improved, route)
    _ = edge_index  # the edge view's buffer pin stays alive through the conversion
    _ = edge_weight  # keep the Python object alive through the copy above
    return graph_store_publish(store^, context)


def _gcn_forward_dev(layer: PythonObject, fields: PythonObject, entries: PythonObject, x: PythonObject, g: PythonObject,
                     vals: PythonObject, context: PythonObject) raises -> PythonObject:
    var n = Int(py=x.shape[0])
    var nk = xcnn_keys()
    var f_out = Int(py=py_item(fields, nk[].k_out_channels))
    var d_in = Int(py=py_item(fields, nk[].k_in_channels))
    graph_run_check_x(xcnn_shape(x), d_in)
    var dev = xcnn_res(fields, entries, context)   # lane XCS: the layer's native owner
    _graph_dev(layer, fields, entries, dev, g, vals, PythonObject(None), context)
    var w = _snapshot(py_item(fields, nk[].k_weight_), "weight_", context)
    graph_run_check_gcn_weight(xcnn_shape(w), f_out, d_in)
    var xt = xcnn_is_t(x, context)
    # UNPACK (lane FW-CNN wave 6): a host x's array "x" from the table (the one `xcnn_dev_upload` took; its upload
    # is the run's first step), the scratch and output arrays in the old order, the bias admitted; RUN: the
    # upload, GEMM, SpMM and the bias rows or the read-back as ONE call (x_cnn/graph_dev_run.mojo
    # `gcn_forward_dev_run`; four crossings before, each resolving the entry)
    var x_src = 0
    var x_count = 0
    var xh = PythonObject(None)
    if xt:
        xh = x.h
    else:
        x_count = Int(py=x.size)
        xh = xcnn_res_get(fields, entries, "x", x_count, context)
        x_src = xcnn_ptr(x)
    var hh = xcnn_res_get(fields, entries, "h", n * f_out, context)
    var bias = Bool(py=py_item(fields, nk[].k_bias))
    # fx-cnn-layers (2026-11-18): the resident output takes the unfilled
    # allocation under the resident glue (`xcnn_out_new`, as the pools, the
    # convolutions and batch norm take it). Every word of it is stored below:
    # with a bias by the bias add (`bias_rows_at` over all n * f_out words),
    # without one by the propagation (`spmm_at` stores each output word, +0.0
    # for a row with no entry). It was zero filled on the device first, one
    # memset of the whole output per forward (69.6 MB per call on the
    # 4.35M-row board graph in the L40S call profile; any graph pays 4 n
    # f_out bytes). No bit moves.
    var out = xcnn_out_new(entries, [n, f_out], context) if xt else xcnn_host_f32([n, f_out], context)
    var oh = out.h if (xt and not bias) else xcnn_res_get(fields, entries, "o", n * f_out, context)
    var _hv1 = _dev_pair(dev, "vals_f", "csr_f", context)   # one owner admission for both handles
    # the bias admitted before the run (it was admitted between the SpMM and the bias rows; the same refusal, and
    # the only one after the weight's)
    var bv = PythonObject(None)
    var b_addr = 0
    if bias:
        bv = _snapshot(py_item(fields, nk[].k_bias_), "bias_", context)
        graph_run_check_bias(Int(py=bv.size), f_out)
        b_addr = xcnn_ptr(bv)
    var oh_word = xcnn_word(oh)
    # the output word: `oh` itself for a resident output with no bias (no second read of out.h)
    var y_word = oh_word if (xt and not bias) else (xcnn_word(out.h) if xt else xcnn_ptr(out))
    var words: List[Int] = [xcnn_word(xh), xcnn_ptr(w), xcnn_word(hh), xcnn_word(_hv1[0]), xcnn_word(_hv1[1]),
                            oh_word]
    var nnz = Int(py=py_item(g, nk[].k_nnz))
    var key = xcnn_ref(entries)
    var py = Python()
    try:
        with DeviceWorkReleased():
            gcn_forward_dev_run(key, x_src, x_count, words[0], words[1], words[2], words[3], words[4], words[5], bias,
                                b_addr, y_word, xt, n, f_out, d_in, nnz)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = bv
        _ = out
        _ = w
        _ = xh
        _ = dev
        raise released_error^
    _ = w  # keep the Python objects alive through the native call above
    _ = bv
    _ = out
    py_setitem(fields, nk[].k__x, x)
    py_setitem(fields, nk[].k__g, g)
    py_setitem(fields, nk[].k__vals, vals)
    py_setitem(fields, nk[].k__xdev, Python.tuple(dev, xh))
    return out


def xcnn_gcn_forward(layer: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _graph_layer_fields(layer, context)
    var entries = xcnn_entries(layer, fields, context)
    var x = args[0]
    var edge_index = _edge_view(args[1], context)
    var edge_weight = PythonObject(None) if args[2] is None else _snapshot(args[2], "edge_weight", context)
    if xcnn_is_t(x, context):
        if not xcnn_on_dev(entries, x, context):
            var host = xcnn_host_of(x, context)
            return xcnn_wrap(entries, xcnn_gcn_forward(layer, Python.tuple(host, args[1], args[2]), context), context)
    else:
        x = _snapshot(x, "x", context)
    var shape = xcnn_shape(x)
    var nk = xcnn_keys()
    graph_run_check_graph_x(shape, Int(py=py_item(fields, nk[].k_in_channels)))
    if xcnn_is_t(x, context):
        x = xcnn_reshape_t(x, shape, context)
    var n = shape[0]
    var arrays = Python.tuple(args[1], args[2])
    var views = Python.tuple(edge_index, edge_weight)
    var hit = py_get(fields, nk[].k__gcache)
    if hit is not None and (py_type(hit) is not xcnn_builtins().tuple or len(hit) != 2):
        raise Error("TypeError: graph cache requires a native pair")
    var g = PythonObject(None)
    var vals = PythonObject(None)
    if hit is not None:
        if py_type(hit[0]) is not xcnn_builtins().tuple or len(hit[0]) != 4 or py_type(hit[1]) is not xcnn_builtins().tuple or len(hit[1]) != 2:
            raise Error("TypeError: GCN cache requires native graph metadata")
        for i in range(1, 4):  # small-loop(three cached graph normalization flags)
            neural_plain_value(hit[0][i], 0, PythonObject(None))
    if (hit is not None and Bool(py=hit[0][1] == py_item(fields, nk[].k_improved)) and Bool(py=hit[0][2] == py_item(fields, nk[].k_add_self_loops))
            and Bool(py=hit[0][3] == py_item(fields, nk[].k_normalize)) and _key_matches(hit[0][0], n, arrays, views, context)):
        g = hit[1][0]
        vals = hit[1][1]
    else:
        var gv = _gcn_graph(fields, entries, n, edge_index, edge_weight, context)
        g = gv[0]
        vals = gv[1]
        # the key (and its owned snapshot) is built at the miss only
        var key = Python.tuple(_graph_key(n, arrays, views, _graph_cached(fields), context), py_item(fields, nk[].k_improved),
                               py_item(fields, nk[].k_add_self_loops), py_item(fields, nk[].k_normalize))
        py_setitem(fields, nk[].k__gcache, Python.tuple(key, Python.tuple(g, vals)))
    _graph_admit(g, context)
    if xcnn_mixed(entries):
        return _gcn_forward_dev(layer, fields, entries, x, g, vals, context)
    py_setitem(fields, nk[].k__xdev, PythonObject(None))
    var f_out = Int(py=py_item(fields, nk[].k_out_channels))
    var d_in = Int(py=py_item(fields, nk[].k_in_channels))
    # UNPACK the operands once; RUN the host form (x_cnn/graph_layer_run.mojo
    # `gcn_forward_host_run`, lane bm-trees) with the GIL released around it.
    var fx = xcnn_f32(x, "a", context)
    var fw = xcnn_f32(py_item(fields, nk[].k_weight_), "b", context)
    graph_run_check_gemm(xcnn_size(xcnn_shape(fx)), xcnn_size(xcnn_shape(fw)), n, f_out, d_in)
    var fv = xcnn_host_f32([1], context) if vals is None or len(vals) == 0 else xcnn_f32(vals, "values", context)
    var has_bias = Bool(py=py_item(fields, nk[].k_bias))
    var fb = xcnn_f32(py_item(fields, nk[].k_bias_), "b", context) if has_bias else PythonObject(None)
    var a_b = xcnn_ptr(fb) if has_bias else 0
    var out = xcnn_host_f32([n, f_out], context)
    var a_x = xcnn_ptr(fx)
    var a_w = xcnn_ptr(fw)
    var a_v = xcnn_ptr(fv)
    var a_csr = xcnn_ptr(py_item(g, nk[].k_csr_f))
    var a_out = xcnn_ptr(out)
    var g_n = Int(py=py_item(g, nk[].k_n))
    var nnz = Int(py=py_item(g, nk[].k_nnz))
    var gkey = xcnn_ref(entries)
    var gil = Python()
    try:
        with GILReleased(gil):
            gcn_forward_host_run(gkey, a_x, a_w, a_b, a_v, a_csr, a_out, g_n, f_out, d_in, nnz)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = g
        _ = fb
        _ = out
        _ = vals
        _ = x
        _ = fw
        _ = fx
        raise released_error^
    _ = fx  # keep the Python objects alive through the native call above
    _ = fw
    _ = fv
    _ = fb
    _ = g
    py_setitem(fields, nk[].k__x, x)
    py_setitem(fields, nk[].k__g, g)
    py_setitem(fields, nk[].k__vals, vals)
    return out


# ---------------------------------------------------------------- SAGEConv

def _sage_res_form(fields: PythonObject, entries: PythonObject) raises -> Bool:
    """`SAGEConv._res_form(b)` (RUN `graph_run_sage_res_form`): the
    configuration words are read only when the decision needs them."""
    var mixed = xcnn_mixed(entries)
    var nk = xcnn_keys()
    var project = Bool(py=py_item(fields, nk[].k_project)) if mixed else False
    if not mixed or project:
        return False
    var graph_route = xcnn_idn(entries, XCNN_F_GRAPH)
    if graph_route:
        return True
    return graph_run_sage_res_form(mixed, project, graph_route, Bool(py=py_item(fields, nk[].k_normalize)), String(py=py_item(fields, nk[].k_aggr)))


def _sage_forward_dev(layer: PythonObject, fields: PythonObject, entries: PythonObject, x: PythonObject, g: PythonObject,
                      context: PythonObject) raises -> PythonObject:
    var b = xcnn_builtins()
    var n = Int(py=x.shape[0])
    var nk = xcnn_keys()
    var d_in = Int(py=py_item(fields, nk[].k_in_channels))
    var f_out = Int(py=py_item(fields, nk[].k_out_channels))
    graph_run_check_x(xcnn_shape(x), d_in)
    var dev = xcnn_res(fields, entries, context)   # lane XCS: the layer's native owner
    var aggr = String(py=py_item(fields, nk[].k_aggr))
    var mean = aggr == "mean"
    neural_plain_value(py_get(fields, nk[].k__gdev_for), 0, PythonObject(None))
    var tag = Python.tuple(PythonObject(Int(g._obj_ptr)), PythonObject(Int(dev._obj_ptr)))
    if py_get(fields, nk[].k__gdev_g) is not g or not Bool(py=py_get(fields, nk[].k__gdev_for) == tag):
        var ones = _ones(Int(py=py_item(g, nk[].k_nnz)), context)
        _graph_dev(layer, fields, entries, dev, g, ones, ones, context)
    var xt = xcnn_is_t(x, context)
    # UNPACK (lane FW-CNN wave 6): a host x's array "x" from the table (its upload is the run's first step), every
    # scratch and output array in the old order, the linear and root weights admitted (in their old order: the
    # root weight was admitted between the linear forward and its GEMM); RUN: the device program as ONE call
    # (x_cnn/graph_dev_run.mojo `sage_forward_dev_run`; up to eight crossings before); PACK: the fields.
    var x_src = 0
    var x_count = 0
    var xh = PythonObject(None)
    if xt:
        xh = x.h
    else:
        x_count = Int(py=x.size)
        xh = xcnn_res_get(fields, entries, "x", x_count, context)
        x_src = xcnn_ptr(x)
    var aggh = xcnn_res_get(fields, entries, "agg", n * d_in, context)
    var nnz = Int(py=py_item(g, nk[].k_nnz))
    var max_aggr = aggr == "max"
    var auxh = PythonObject(0)
    var vals_word = 0
    var csr_word = 0
    if max_aggr:
        auxh = xcnn_res_get(fields, entries, "maxaux", 2 * n * d_in, context)
        csr_word = xcnn_word(_dev_h(dev, "csr_f", context))
    else:
        var _hv2 = _dev_pair(dev, "vals_f", "csr_f", context)   # one owner admission for both handles
        vals_word = xcnn_word(_hv2[0])
        csr_word = xcnn_word(_hv2[1])
    var lin = py_item(fields, nk[].k_lin_l)
    var lin_fields = _linear_fields(lin, context)
    var lin_values = _linear_weights(lin_fields, context)
    var norm = Bool(py=py_item(fields, nk[].k_normalize))
    var root = Bool(py=py_item(fields, nk[].k_root_weight))
    # fx-cnn-layers (2026-11-18): unfilled under the resident glue, as in
    # `_gcn_forward_dev`. Every word of the resident output is stored below
    # by exactly one of: the row normalization (`l2norm_fwd_at` stores each
    # row's f_out words), the root add (`add_at` over all words), or the
    # linear forward writing straight into it (GEMM plus `bias_rows_at`, or
    # the fused bias GEMM, over all words).
    var out = xcnn_out_new(entries, [n, f_out], context) if xt else xcnn_host_f32([n, f_out], context)
    # the output's word, read once: its handle when resident, its host address otherwise
    var out_h = out.h if xt else PythonObject(None)
    var out_word = xcnn_word(out_h) if xt else xcnn_ptr(out)
    var preh = xcnn_res_get(fields, entries, "pre", n * f_out, context) if norm else PythonObject(None)
    var pre_word = xcnn_word(preh) if norm else 0
    var ol_word = 0
    if norm and not root:
        ol_word = pre_word
    elif xt and not root:
        ol_word = out_word
    else:
        ol_word = xcnn_word(xcnn_res_get(fields, entries, "ol", n * f_out, context))
    var wr = PythonObject(None)
    var wr_addr = 0
    var r_word = 0
    if root:
        wr = _snapshot(py_item(fields, nk[].k_weight_r_), "weight_r_", context)
        graph_run_check_root_weight(xcnn_shape(wr), f_out, d_in)
        wr_addr = xcnn_ptr(wr)
        r_word = xcnn_word(xcnn_res_get(fields, entries, "r", n * f_out, context))
    # written before the run, as it was written before the normalization step
    py_setitem(fields, nk[].k__ydev, PythonObject(None))
    var denh = PythonObject(None)
    var yh = PythonObject(None)
    if norm:
        denh = xcnn_res_get(fields, entries, "den", n, context)
        yh = out_h if xt else xcnn_res_get(fields, entries, "y", n * f_out, context)
    var io = SageDevIo(x_src, x_count, xcnn_word(xh), xcnn_word(aggh), xcnn_word(auxh) if max_aggr else 0,
                       vals_word, csr_word, xcnn_ptr(lin_values[0]), xcnn_ptr(lin_values[1]), ol_word, wr_addr,
                       r_word, pre_word, xcnn_word(denh) if norm else 0, xcnn_word(yh) if norm else 0, out_word)
    var key = xcnn_ref(entries)
    var py = Python()
    try:
        with DeviceWorkReleased():
            sage_forward_dev_run(key, io, max_aggr, mean, norm, root, xt, n, d_in, f_out, nnz)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = wr
        _ = yh
        _ = aggh
        _ = out
        _ = lin_values
        _ = xh
        _ = denh
        _ = dev
        raise released_error^
    _ = lin_values  # keep the Python objects alive through the native call above
    _ = wr
    _ = out
    if norm:
        py_setitem(fields, nk[].k__ydev, Python.tuple(yh, denh, out if xt else PythonObject(None)))
    py_setitem(fields, nk[].k__x, x)
    py_setitem(fields, nk[].k__g, g)
    py_setitem(fields, nk[].k__xdev, Python.tuple(dev, xh, aggh))
    _ = lin_values
    return out


def xcnn_sage_forward(layer: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _graph_layer_fields(layer, context)
    var entries = xcnn_entries(layer, fields, context)
    var x = args[0]
    var edge_index = _edge_view(args[1], context)
    if xcnn_is_t(x, context):
        if not (_sage_res_form(fields, entries) and xcnn_on_dev(entries, x, context)):
            var host = xcnn_host_of(x, context)
            return xcnn_wrap(entries, xcnn_sage_forward(layer, Python.tuple(host, args[1]), context), context)
    else:
        x = _snapshot(x, "x", context)
    var shape = xcnn_shape(x)
    var nk = xcnn_keys()
    graph_run_check_graph_x(shape, Int(py=py_item(fields, nk[].k_in_channels)))
    if xcnn_is_t(x, context):
        x = xcnn_reshape_t(x, shape, context)
    var n = shape[0]
    var arrays = Python.tuple(args[1])
    var views = Python.tuple(edge_index)
    var hit = py_get(fields, nk[].k__gcache)
    if hit is not None and (py_type(hit) is not xcnn_builtins().tuple or len(hit) != 2):
        raise Error("TypeError: graph cache requires a native pair")
    var g = PythonObject(None)
    if hit is not None and _key_matches(hit[0], n, arrays, views, context):
        g = hit[1]
    else:
        var edge_words = _edge_words(edge_index)
        xcnn_numpy(context)   # the published views are ndarrays, as the host arrays were
        var build_calls = GraphTableCalls(xcnn_ref(entries))
        # RUN over native storage (x_cnn/graph_layer_run.mojo; audit lane ACNN wave 6: it called back into Python
        # for each buffer): the caller's edge_index read into int32 rows with the GIL held, as f2ed0dbf1e read it
        # (second run), then both CSR views with the GIL released once; PACK: views pinned by one owner, no copy
        var build_edges = graph_edges_words_run(build_calls, edge_words, n)
        var store = GraphStore()
        var build_gil = Python()
        try:
            with GILReleased(build_gil):
                store = sage_graph_store_finish(build_calls, build_edges, n)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = fields
            _ = g
            _ = edge_index
            _ = x
            _ = entries
            _ = views
            _ = arrays
            raise released_error^
        _ = edge_index  # the edge view's buffer pin stays alive through the conversion
        var published = graph_store_publish(store^, context)
        g = published[0]
        # the key (and its owned snapshot) is built at the miss only
        py_setitem(fields, nk[].k__gcache, Python.tuple(_graph_key(n, arrays, views, _graph_cached(fields), context), g))
    _graph_admit(g, context)
    if _sage_res_form(fields, entries):
        return _sage_forward_dev(layer, fields, entries, x, g, context)
    py_setitem(fields, nk[].k__xdev, PythonObject(None))
    # UNPACK the configuration, the parameters (the admissions and refusals
    # of the former `_linear_forward` / `_relu_forward` / `_gemm` calls, in
    # their order) and each module's entry once; RUN the host form
    # (x_cnn/graph_layer_run.mojo `sage_forward_host_run`, lane
    # bm-rest-graph) with the GIL released around it; PACK the output and
    # the one saved-state owner.
    var d_in = Int(py=py_item(fields, nk[].k_in_channels))
    var f_out = Int(py=py_item(fields, nk[].k_out_channels))
    var project = Bool(py=py_item(fields, nk[].k_project))
    var kind = graph_run_aggr_kind(String(py=py_item(fields, nk[].k_aggr)))
    var norm = Bool(py=py_item(fields, nk[].k_normalize))
    var root = Bool(py=py_item(fields, nk[].k_root_weight))
    var nnz = Int(py=py_item(g, nk[].k_nnz))
    var e_layer = xcnn_ref(entries)
    var e_lin = e_layer
    var e_relu = e_layer
    var keep = Python.list()   # every array an address below points into, alive through the call
    var wp = 0
    var bp = 0
    if project:
        var plin = py_item(fields, nk[].k_lin)
        var plin_fields = _linear_fields(plin, context)
        graph_run_check_linear_input(shape, Int(py=py_item(plin_fields, nk[].k_in_features)))
        var pvalues = _linear_weights(plin_fields, context)
        # the RUN's projection is (d, d): a weight the layer's channels do not fit is refused here
        graph_run_check_linear_weights(xcnn_shape(pvalues[0]), xcnn_shape(pvalues[1]), d_in, d_in)
        keep.append(pvalues)
        wp = xcnn_ptr(pvalues[0])
        bp = xcnn_ptr(pvalues[1])
        e_lin = xcnn_ref(xcnn_entries(plin, plin_fields, context))
        var relu = py_item(fields, nk[].k__relu_p)
        if py_type(relu) is not py_item(context, nk[].k_xcnn_relu_class):
            raise Error("TypeError: graph projection requires a native ReLU layer")
        e_relu = xcnn_ref(xcnn_entries(relu, _fields(relu), context))
    var lin_l = py_item(fields, nk[].k_lin_l)
    var lin_fields = _linear_fields(lin_l, context)
    graph_run_check_linear_input([n, d_in], Int(py=py_item(lin_fields, nk[].k_in_features)))
    var lvalues = _linear_weights(lin_fields, context)
    graph_run_check_linear_weights(xcnn_shape(lvalues[0]), xcnn_shape(lvalues[1]), f_out, d_in)
    keep.append(lvalues)
    var e_lin_l = xcnn_ref(xcnn_entries(lin_l, lin_fields, context))
    var wr = 0
    if root:
        var fr = xcnn_f32(py_item(fields, nk[].k_weight_r_), "b", context)
        graph_run_check_gemm(n * d_in, xcnn_size(xcnn_shape(fr)), n, f_out, d_in)
        keep.append(fr)
        wr = xcnn_ptr(fr)
    var out = xcnn_host_f32([n, f_out], context)
    var a_x = xcnn_ptr(x)
    var a_csr = xcnn_ptr(py_item(g, nk[].k_csr_f))
    var a_out = xcnn_ptr(out)
    var run_entries = SageEntries(e_layer, e_lin_l, e_lin, e_relu)
    var weights = SageWeights(xcnn_ptr(lvalues[0]), xcnn_ptr(lvalues[1]), wr, wp, bp)
    var saved = SageSaved(SageShape(n, d_in, f_out, nnz, kind, norm, root, project))
    var gil = Python()
    try:
        with GILReleased(gil):
            sage_forward_host_run(run_entries, a_x, a_csr, weights, a_out, saved)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = g
        _ = out
        _ = x
        _ = keep
        raise released_error^
    _ = keep  # keep the Python objects alive through the native call above
    _ = x
    _ = g
    py_setitem(fields, nk[].k__x, x)
    py_setitem(fields, nk[].k__g, g)
    # the saved state; with normalize its `y` is the returned array, held by the owner
    py_setitem(fields, nk[].k__sage_saved, sage_saved_owner_new(saved^, out if norm else PythonObject(None)))
    return out
# ---------------------------------------------------------------- lifecycle and backward owners

def _graph_layer_fields(layer: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _fields(layer)
    # One admission dictionary and module view for the whole field list.
    var mods = NativeModules()
    var admission = Python.dict(admission_context=context)
    for name in ["in_channels", "out_channels", "improved", "add_self_loops", "normalize", "bias", "numeric_mode", "project", "root_weight", "aggr"]:  # small-loop(graph layer configuration)
        var value = py_get(fields, PythonObject(name))
        # fx-cnn-layers (2026-11-18): None and exact int / float / bool / str
        # are what the scan admits at its first test; it runs for the rest
        if not xcnn_plain_scalar(value):
            neural_plain_value(mods, value, 0, admission)
    return fields


def _linear_fields(layer: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = xcnn_keys()
    if py_type(layer) is not py_item(context, nk[].k_xcnn_linear_class):
        raise Error("TypeError: graph projection requires a native linear layer")
    var fields = _fields(layer)
    var mods = NativeModules()
    var admission = Python.dict(admission_context=context)
    for name in ["in_features", "out_features", "numeric_mode"]:  # small-loop(linear configuration)
        neural_plain_value(mods, fields[PythonObject(name)], 0, admission)
    return fields


def _linear_init(layer: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    xcnn_device_word(args, 4)
    neural_plain_value(args, 0, Python.dict(admission_context=context))
    var fields = _fields(layer)
    xcnn_device_init(layer, fields, args[4], context)
    var d = _dimension(args[0], "in_features", context)
    var f = _dimension(args[1], "out_features", context)
    graph_run_check_features(d, f)
    var nk = xcnn_keys()
    py_setitem(fields, nk[].k_in_features, d)
    py_setitem(fields, nk[].k_out_features, f)
    py_setitem(fields, nk[].k_numeric_mode, args[3])
    var seed = PythonObject(None) if args[2] is None else py_call(xcnn_builtins().int, args[2])
    var stream = XseqStream(seed, context)
    var bound = graph_run_fan_in_bound(d)
    var w = xcnn_host_f32([f, d], context)
    var bias = xcnn_host_f32([f], context)
    stream.fill_uniform(context, xcnn_addr(w), f * d, -bound, bound)
    stream.fill_uniform(context, xcnn_addr(bias), f, -bound, bound)
    py_setitem(fields, nk[].k_weight_, w)
    py_setitem(fields, nk[].k_bias_, bias)
    return PythonObject(None)


def _linear_new(d: Int, f: Int, seed: PythonObject, mode: PythonObject, device: PythonObject,
                context: PythonObject) raises -> PythonObject:
    var nk = xcnn_keys()
    var layer = py_call(xcnn_builtins().object.__new__, py_item(context, nk[].k_xcnn_linear_class))
    _ = _linear_init(layer, Python.tuple(d, f, seed, mode, device), context)
    return layer


def _linear_weights(fields: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = xcnn_keys()
    var d = Int(py=py_item(fields, nk[].k_in_features))
    var f = Int(py=py_item(fields, nk[].k_out_features))
    var w = _snapshot(py_item(fields, nk[].k_weight_), "weight_", context)
    var bias = _snapshot(py_item(fields, nk[].k_bias_), "bias_", context)
    graph_run_check_linear_weights(xcnn_shape(w), xcnn_shape(bias), f, d)
    return Python.tuple(w, bias)


def _linear_backward(lin: PythonObject, gradient: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _linear_fields(lin, context)
    var nk = xcnn_keys()
    if py_get(fields, nk[].k__x) is None:
        raise Error("RuntimeError: linear backward requires a prior forward")
    var x = _snapshot(py_item(fields, nk[].k__x), "x", context)
    var g = _snapshot(gradient, "grad_out", context)
    var d = Int(py=py_item(fields, nk[].k_in_features))
    var f = Int(py=py_item(fields, nk[].k_out_features))
    var shape = xcnn_shape(x)
    graph_run_check_linear_gradient(shape, xcnn_shape(g), d, f)
    var values = _linear_weights(fields, context)
    var w = values[0]
    var dx = xcnn_host_f32(shape, context)
    var dw = xcnn_host_f32([f, d], context)
    var db = xcnn_host_f32([f], context)
    var entries = xcnn_entries(lin, fields, context)
    var a_x = xcnn_ptr(x)
    var a_w = xcnn_ptr(w)
    var a_g = xcnn_ptr(g)
    var a_dx = xcnn_ptr(dx)
    var a_dw = xcnn_ptr(dw)
    var a_db = xcnn_ptr(db)
    var rows = shape[0]
    var key = xcnn_ref(entries)
    var py = Python()
    try:
        with DeviceWorkReleased():
            graph_run_linear_backward(key, a_x, a_w, a_g, a_dx, a_dw, a_db, rows, d, f)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = g
        _ = dw
        _ = dx
        _ = x
        _ = db
        raise released_error^
    py_setitem(fields, nk[].k_grad_weight_, dw)
    py_setitem(fields, nk[].k_grad_bias_, db)
    _ = x
    _ = w
    _ = g
    return dx


def _graph_init(layer: PythonObject, args: PythonObject, sage: Bool, context: PythonObject) raises -> PythonObject:
    xcnn_device_word(args, 10 if sage else 9)
    neural_plain_value(args, 0, Python.dict(admission_context=context))
    var fields = _fields(layer)
    # The layer's device, checked once here (the last init argument); its
    # child layers take it where they take its numeric mode.
    var device = args[10] if sage else args[9]
    xcnn_device_init(layer, fields, device, context)
    var d = _dimension(args[0], "in_channels", context)
    var f = _dimension(args[1], "out_channels", context)
    graph_run_check_channels(d, f)
    var b = xcnn_builtins()
    var mode = args[8] if sage else args[7]
    var seed0 = args[7] if sage else args[6]
    var seed = PythonObject(None) if seed0 is None else py_call(b.int, seed0)
    var stream = XseqStream(seed, context)
    var nk = xcnn_keys()
    py_setitem(fields, nk[].k_in_channels, d)
    py_setitem(fields, nk[].k_out_channels, f)
    py_setitem(fields, nk[].k_numeric_mode, mode)
    py_setitem(fields, nk[].k_bias, Bool(py=py_call(b.bool, args[5])))
    # fx-rows (2026-11-18): `cached=True` (the PyG name) keys the graph cache
    # by array identity and layout only; the default False keeps the content
    # compare (`_key_matches`). The word follows the numeric mode.
    py_setitem(fields, nk[].k_cached, Bool(py=py_call(b.bool, args[9] if sage else args[8])))
    if not sage:
        py_setitem(fields, nk[].k_improved, Bool(py=py_call(b.bool, args[2])))
        py_setitem(fields, nk[].k_add_self_loops, Bool(py=py_call(b.bool, args[3])))
        py_setitem(fields, nk[].k_normalize, Bool(py=py_call(b.bool, args[4])))
        var bound = graph_run_gcn_bound(d, f)
        var w = xcnn_host_f32([f, d], context)
        stream.fill_uniform(context, xcnn_addr(w), d * f, -bound, bound)
        py_setitem(fields, nk[].k_weight_, w)
        py_setitem(fields, nk[].k_bias_, xcnn_host_f32([f], context))
        return PythonObject(None)
    if py_type(args[2]) is not b.str:
        raise Error("TypeError: SAGE aggregation requires a native string")
    var aggr = String(args[2])
    graph_run_check_aggr(aggr)
    py_setitem(fields, nk[].k_aggr, args[2])
    py_setitem(fields, nk[].k_normalize, Bool(py=py_call(b.bool, args[3])))
    py_setitem(fields, nk[].k_root_weight, Bool(py=py_call(b.bool, args[4])))
    var lin_l = _linear_new(d, f, PythonObject(Int(stream.child_seed())), mode, device, context)
    if not Bool(py=py_item(fields, nk[].k_bias)):
        py_setitem(_fields(lin_l), nk[].k_bias_, xcnn_host_f32([f], context))
    py_setitem(fields, nk[].k_lin_l, lin_l)
    var wr = xcnn_host_f32([f, d], context)
    var bound = graph_run_fan_in_bound(d)
    stream.fill_uniform(context, xcnn_addr(wr), d * f, -bound, bound)
    py_setitem(fields, nk[].k_weight_r_, wr)
    var project = Bool(py=py_call(b.bool, args[6]))
    py_setitem(fields, nk[].k_project, project)
    py_setitem(fields, nk[].k_lin, PythonObject(None))
    if project:
        py_setitem(fields, nk[].k_lin, _linear_new(d, d, PythonObject(Int(stream.child_seed())), mode, device, context))
        var relu = py_call(b.object.__new__, py_item(context, nk[].k_xcnn_relu_class))
        py_setitem(_fields(relu), nk[].k_numeric_mode, mode)
        xcnn_device_inherit(_fields(relu), fields)
        py_setitem(fields, nk[].k__relu_p, relu)
    return PythonObject(None)


def _graph_gradient(layer: PythonObject, gradient: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _graph_layer_fields(layer, context)
    var nk = xcnn_keys()
    if py_get(fields, nk[].k__x) is None or py_get(fields, nk[].k__g) is None:
        raise Error("RuntimeError: graph backward requires a prior forward")
    _graph_admit(py_item(fields, nk[].k__g), context)
    var g = gradient if xcnn_is_t(gradient, context) else _snapshot(gradient, "grad_out", context)
    var xs = xcnn_shape(py_item(fields, nk[].k__x))
    graph_run_check_gradient(xs, xcnn_shape(g), Int(py=py_item(fields, nk[].k_out_channels)))
    return g


def _resident_saved(fields: PythonObject, entries: PythonObject, context: PythonObject) raises -> Bool:
    var nk = xcnn_keys()
    var saved = py_get(fields, nk[].k__xdev)
    if saved is None:
        return False
    var b = xcnn_builtins()
    # lane XCS: the saved owner is the layer's native owner (was a `_Dev` of the connected class)
    if py_type(saved) is not b.tuple or len(saved) < 2 or not xcnn_resident_is(saved[0]):
        raise Error("TypeError: graph resident state requires native storage metadata")
    for i in range(1, len(saved)):  # small-loop(saved native buffer handles)
        if py_type(saved[i]) is not b.int:
            raise Error("TypeError: graph resident state requires native handle words")
    return xcnn_res_on(saved[0], entries)


def _resident_ones(layer: PythonObject, entries: PythonObject, count: Int, context: PythonObject) raises -> PythonObject:
    # Preserve the existing resident bias-gradient operand: upload only when
    # its allocation size changes, rather than adding an upload per backward.
    var n = max(count, 1)
    # lane XCS: the layer's native owner (`xcnn_dev(layer)` read `_fields(layer)` the same way)
    var fields = _fields(layer)
    var dev = xcnn_res(fields, entries, context)
    var cached = xcnn_res_handle(dev, "ones")
    if cached != 0 and xcnn_res_words(dev, "ones") == n:
        return PythonObject(cached)
    return xcnn_res_upload(fields, entries, "ones", _ones(n, context), context)


# TOMBSTONE: the hand chain of GCNConv's resident backward (x_cnn_gemm_m bias, x_cnn_spmm_m, x_cnn_gemm_m dW, x_cnn_gemm_m dX:
# four entry crossings, removed: superseded by the tape) deleted 2026-11-09 by lane/x9-moe-gcn-rules; code recoverable at origin/integ/pre-0867-w2 f59d913b0b.
# Restore: git apply experiments/removed/XCNN_GRAPH_HAND_BACKWARD.patch
def _gcn_backward_dev(layer: PythonObject, fields: PythonObject, entries: PythonObject, grad: PythonObject,
                      context: PythonObject) raises -> PythonObject:
    """The resident backward as one native call: the tape over the forward's
    resident buffers (autograd/rules_graph.mojo `gcn_backward_autograd`),
    the same entries' bodies on the same arguments."""
    var nk = xcnn_keys()
    var saved = py_item(fields, nk[].k__xdev)
    var dev = saved[0]
    var xh = saved[1]
    var graph = py_item(fields, nk[].k__g)
    var n = xcnn_shape(grad)[0]
    var d = Int(py=py_item(fields, nk[].k_in_channels))
    var f = Int(py=py_item(fields, nk[].k_out_channels))
    var gt = xcnn_is_t(grad, context)
    # a host gradient's array "G" from the table (the one `xcnn_dev_upload` took); its upload is the first step of
    # the backward's one call (x_cnn/graph_dev_run.mojo `gcn_backward_dev_run`; lane FW-CNN wave 6)
    var g_src = 0
    var g_count = 0
    var gh = PythonObject(None)
    if gt:
        gh = grad.h
    else:
        g_count = Int(py=grad.size)
        gh = xcnn_res_get(fields, entries, "G", g_count, context)
        g_src = xcnn_ptr(grad)
    var bias = Bool(py=py_item(fields, nk[].k_bias))
    var gb = xcnn_host_f32([f], context)
    var ones = PythonObject(None)
    var ones_addr = PythonObject(0)
    var ones_dev = 0
    var bv = PythonObject(None)
    var b_addr = PythonObject(0)
    var gb_addr = PythonObject(0)
    if bias:
        var resident = not xcnn_device_io_off(entries, context)
        if resident:
            ones_addr = _resident_ones(layer, entries, n, context)
            ones_dev = 1
        else:
            ones = _ones(n, context)
            ones_addr = xcnn_addr(ones)
        bv = _snapshot(py_item(fields, nk[].k_bias_), "bias_", context)
        graph_run_check_bias(Int(py=bv.size), f)
        b_addr = xcnn_addr(bv)
        gb_addr = xcnn_addr(gb)
    var w = _snapshot(py_item(fields, nk[].k_weight_), "weight_", context)
    graph_run_check_gcn_weight(xcnn_shape(w), f, d)
    var gw = xcnn_host_f32([f, d], context)
    # the forward's h and output arrays (the same sizes: no reallocation;
    # recorded as the tape's values, never read)
    var hh = xcnn_res_get(fields, entries, "h", n * f, context)
    var oh = xcnn_res_get(fields, entries, "o", n * f, context)
    var dh = xcnn_res_get(fields, entries, "dh", n * f, context)
    var dx = xcnn_new(entries, [n, d], False, context) if gt else xcnn_host_f32([n, d], context)
    var _hv = _dev_pair(dev, "vals_t", "csr_t", context)   # one owner admission for both handles
    var addrs: List[Int] = [
        xcnn_word(gh), xcnn_word(xh), xcnn_word(hh), xcnn_word(oh), xcnn_ptr(w), xcnn_ptr(gw),
        xcnn_word(dx.h) if gt else xcnn_ptr(dx), xcnn_word(dh), xcnn_word(_hv[0]), xcnn_word(_hv[1]),
        xcnn_word(b_addr), xcnn_word(gb_addr), xcnn_word(ones_addr),
    ]
    var nnz = Int(py=py_item(graph, nk[].k_nnz))
    var key = xcnn_ref(entries)
    var py = Python()
    try:
        with DeviceWorkReleased():
            gcn_backward_dev_run(key, g_src, g_count, addrs, n, d, f, nnz, bias, gt, ones_dev)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = bv
        _ = ones
        _ = gw
        _ = w
        _ = dx
        _ = gb
        raise released_error^
    _ = gw
    _ = gb
    _ = dx
    py_setitem(fields, nk[].k_grad_bias_, gb)
    py_setitem(fields, nk[].k_grad_weight_, gw)
    _ = ones
    _ = bv
    _ = w
    _ = grad
    return dx


def _gcn_backward(layer: PythonObject, gradient: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _graph_layer_fields(layer, context)
    var entries = xcnn_entries(layer, fields, context)
    var g = _graph_gradient(layer, gradient, context)
    if xcnn_is_t(g, context):
        if _resident_saved(fields, entries, context) and xcnn_on_dev(entries, g, context):
            return _gcn_backward_dev(layer, fields, entries, g, context)
        return xcnn_wrap(entries, _gcn_backward(layer, xcnn_host_of(g, context), context), context)
    if _resident_saved(fields, entries, context):
        return _gcn_backward_dev(layer, fields, entries, g, context)
    return _gcn_backward_host(fields, entries, g, context)


# TOMBSTONE: the host-form hand chain of GCNConv's backward (x_cnn_gemm bias, x_cnn_spmm transposed, x_cnn_gemm dW,
# x_cnn_gemm dX: four entry crossings, removed: superseded by the tape) deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/XCNN_GRAPH_HOST_HAND_BACKWARD.patch
def _gcn_backward_host(fields: PythonObject, entries: PythonObject, g: PythonObject,
                       context: PythonObject) raises -> PythonObject:
    """The host-form backward (the CPU binding, or a forward kept on the
    host). UNPACK the saved arrays and the fitted weights, RUN
    x_cnn/graph_layer_run.mojo `gcn_backward_host_run` (the transposed
    values and the tape: autograd/rules_graph.mojo `gcn_backward_autograd` on
    the GPU binding, autograd/rules_graph_host.mojo on the CPU binding), PACK
    the gradients."""
    var n = xcnn_shape(g)[0]
    var nk = xcnn_keys()
    var d = Int(py=py_item(fields, nk[].k_in_channels))
    var f = Int(py=py_item(fields, nk[].k_out_channels))
    var graph = py_item(fields, nk[].k__g)
    var bias = Bool(py=py_item(fields, nk[].k_bias))
    var vals = py_item(fields, nk[].k__vals)
    var x = xcnn_f32(py_item(fields, nk[].k__x), "x", context)
    var w = _snapshot(py_item(fields, nk[].k_weight_), "weight_", context)
    graph_run_check_gcn_weight(xcnn_shape(w), f, d)
    var gw = xcnn_host_f32([f, d], context)
    var gb = xcnn_host_f32([f], context)
    var dx = xcnn_host_f32([n, d], context)
    var bv = PythonObject(None)
    var b_addr = 0
    if bias:
        bv = _snapshot(py_item(fields, nk[].k_bias_), "bias_", context)
        graph_run_check_bias(Int(py=bv.size), f)
        b_addr = xcnn_ptr(bv)
    # audit lane ACNN (wave 6): the run's entries through `GraphTableCalls` with the GIL released once around the
    # whole run (it was released around each of its two entries by `GraphDoorCalls`, a Python-holding struct)
    var a_csr_t = xcnn_ptr(py_item(graph, nk[].k_csr_t))
    var a_order_f = xcnn_ptr(py_item(graph, nk[].k_order_f))
    var a_order_t = xcnn_ptr(py_item(graph, nk[].k_order_t))
    var a_vals = xcnn_ptr(vals)
    var g_nnz = Int(py=py_item(graph, nk[].k_nnz))
    var a_g = xcnn_ptr(g)
    var a_x = xcnn_ptr(x)
    var a_w = xcnn_ptr(w)
    var a_gw = xcnn_ptr(gw)
    var a_gb = xcnn_ptr(gb)
    var a_dx = xcnn_ptr(dx)
    var calls = GraphTableCalls(xcnn_ref(entries))
    var py = Python()
    try:
        with DeviceWorkReleased():
            gcn_backward_host_run(calls, a_csr_t, a_order_f, a_order_t, a_vals, g_nnz, n, d, f, a_g, a_x, a_w, bias, b_addr,
                                  a_gw, a_gb, a_dx)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = bv
        _ = gw
        _ = vals
        _ = w
        _ = dx
        _ = x
        _ = graph
        _ = gb
        raise released_error^
    _ = graph
    _ = vals
    _ = x
    _ = w
    _ = bv
    _ = g
    py_setitem(fields, nk[].k_grad_bias_, gb)
    py_setitem(fields, nk[].k_grad_weight_, gw)
    return dx


# TOMBSTONE: the hand chain of SAGEConv's resident backward (x_cnn_graph_op_m normalisation, x_cnn_linear_backward_m,
# x_cnn_spmm_m mean scale, x_cnn_spmm_m / x_cnn_graph_op_m aggregate, x_cnn_gemm_m x2 + x_cnn_map2_m root, x_cnn_res_download:
# up to nine entry crossings, removed: superseded by the tape) deleted 2026-11-09 by lane/x9-moe-gcn-rules; code recoverable at origin/integ/pre-0867-w2 f59d913b0b.
# Restore: git apply experiments/removed/XCNN_GRAPH_HAND_BACKWARD.patch
def _sage_backward_dev(layer: PythonObject, fields: PythonObject, entries: PythonObject, grad: PythonObject,
                       context: PythonObject) raises -> PythonObject:
    """The resident backward (no projection) as one native call: the tape
    over the forward's resident buffers (autograd/rules_graph.mojo
    `sage_backward_autograd`), the same entries' bodies on the same
    arguments."""
    var nk = xcnn_keys()
    var saved = py_item(fields, nk[].k__xdev)
    var dev = saved[0]
    var xh = saved[1]
    var aggh = saved[2]
    var graph = py_item(fields, nk[].k__g)
    var n = xcnn_shape(grad)[0]
    var d = Int(py=py_item(fields, nk[].k_in_channels))
    var f = Int(py=py_item(fields, nk[].k_out_channels))
    var gt = xcnn_is_t(grad, context)
    # a host gradient's array "G" from the table; its upload is the first step of the backward's one call
    # (x_cnn/graph_dev_run.mojo `sage_backward_dev_run`; lane FW-CNN wave 6)
    var g_src = 0
    var g_count = 0
    var gh = PythonObject(None)
    if gt:
        gh = grad.h
    else:
        g_count = Int(py=grad.size)
        gh = xcnn_res_get(fields, entries, "G", g_count, context)
        g_src = xcnn_ptr(grad)
    var norm = Bool(py=py_item(fields, nk[].k_normalize))
    var root = Bool(py=py_item(fields, nk[].k_root_weight))
    var aggr = String(py_item(fields, nk[].k_aggr))
    var kind = graph_run_aggr_kind(aggr)
    var outh = PythonObject(0)
    var preh = PythonObject(0)
    var gpre = PythonObject(0)
    var denh = PythonObject(0)
    if norm:
        var yd = py_item(fields, nk[].k__ydev)
        var b = xcnn_builtins()
        if py_type(yd) is not b.tuple or len(yd) != 3 or py_type(yd[0]) is not b.int or py_type(yd[1]) is not b.int:
            raise Error("TypeError: SAGE normalization requires native saved handle metadata")
        if yd[2] is not None and not xcnn_is_t(yd[2], context):
            raise Error("TypeError: SAGE normalization requires a native retained tensor")
        outh = yd[0]
        denh = yd[1]
        preh = xcnn_res_get(fields, entries, "pre", n * f, context)
        gpre = xcnn_res_get(fields, entries, "G2", n * f, context)
    else:
        # the forward's lin_l output array (recorded as the tape's value, never read)
        outh = xcnn_res_get(fields, entries, "ol", n * f, context)
    var lin = _linear_fields(py_item(fields, nk[].k_lin_l), context)
    var values = _linear_weights(lin, context)
    var dagg = xcnn_res_get(fields, entries, "dagg", n * d, context)
    var dw = xcnn_host_f32([f, d], context)
    var db = xcnn_host_f32([f], context)
    var dx = xcnn_new(entries, [n, d], False, context) if gt else xcnn_host_f32([n, d], context)
    var dxa = dx.h if gt else xcnn_addr(dx)
    var dxs = dx.h if gt and not root else xcnn_res_get(fields, entries, "dxs", n * d, context)
    var dsc = xcnn_res_get(fields, entries, "dsc", n * d, context) if kind == 1 else PythonObject(0)
    var maxaux = _dev_h(dev, "maxaux", context) if kind == 2 else PythonObject(0)
    var _hf = _dev_pair(dev, "vals_f", "csr_f", context)   # one owner admission for both handles
    var _ht = _dev_pair(dev, "vals_t", "csr_t", context)
    var wr = PythonObject(None)
    var wr_addr = PythonObject(0)
    var gwr = PythonObject(None)
    var gwr_addr = PythonObject(0)
    var grh = PythonObject(0)
    if root:
        wr = _snapshot(py_item(fields, nk[].k_weight_r_), "weight_r_", context)
        graph_run_check_root_weight(xcnn_shape(wr), f, d)
        wr_addr = xcnn_addr(wr)
        gwr = xcnn_host_f32([f, d], context)
        gwr_addr = xcnn_addr(gwr)
        grh = xcnn_res_get(fields, entries, "gr", n * d, context)
    var addrs: List[Int] = [
        xcnn_word(gh), xcnn_word(xh), xcnn_word(aggh), xcnn_word(outh), xcnn_ptr(values[0]),
        xcnn_ptr(values[1]), xcnn_ptr(dw), xcnn_ptr(db), xcnn_word(dagg), xcnn_word(dxa), xcnn_word(dxs),
        xcnn_word(_hf[0]), xcnn_word(_hf[1]), xcnn_word(_ht[0]), xcnn_word(_ht[1]), xcnn_word(maxaux),
        xcnn_word(dsc), xcnn_word(wr_addr), xcnn_word(gwr_addr), xcnn_word(grh), xcnn_word(preh),
        xcnn_word(gpre), xcnn_word(denh),
    ]
    var nnz = Int(py=py_item(graph, nk[].k_nnz))
    var key = xcnn_ref(entries)
    var py = Python()
    try:
        with DeviceWorkReleased():
            sage_backward_dev_run(key, g_src, g_count, addrs, n, d, f, nnz, kind, norm, root, gt)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = wr
        _ = lin
        _ = values
        _ = dw
        _ = dx
        _ = gwr
        _ = db
        raise released_error^
    _ = values
    _ = dx
    _ = wr
    _ = gwr
    py_setitem(lin, nk[].k_grad_weight_, dw)
    py_setitem(lin, nk[].k_grad_bias_, db if Bool(py=py_item(fields, nk[].k_bias)) else xcnn_host_f32([f], context))
    if root:
        py_setitem(fields, nk[].k_grad_weight_r_, gwr)
    _ = values
    _ = wr
    _ = grad
    return dx


def _sage_backward(layer: PythonObject, gradient: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _graph_layer_fields(layer, context)
    var entries = xcnn_entries(layer, fields, context)
    var g = _graph_gradient(layer, gradient, context)
    if xcnn_is_t(g, context):
        if _resident_saved(fields, entries, context) and xcnn_on_dev(entries, g, context):
            return _sage_backward_dev(layer, fields, entries, g, context)
        return xcnn_wrap(entries, _sage_backward(layer, xcnn_host_of(g, context), context), context)
    if _resident_saved(fields, entries, context):
        return _sage_backward_dev(layer, fields, entries, g, context)
    return _sage_backward_host(fields, entries, g, context)


# TOMBSTONE: the host-form hand chain of SAGEConv's backward (x_cnn_graph_op normalisation, x_cnn_linear_backward,
# x_cnn_spmm mean scale, x_cnn_spmm / x_cnn_graph_op aggregate, the projection's x_cnn_relu_backward +
# x_cnn_linear_backward, x_cnn_gemm x2 + x_cnn_add root: up to ten entry crossings, removed: superseded by the tape)
# deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/XCNN_GRAPH_HOST_HAND_BACKWARD.patch
def _sage_backward_host(fields: PythonObject, entries: PythonObject, g: PythonObject,
                        context: PythonObject) raises -> PythonObject:
    """The host-form backward (the CPU binding, project=True, or a forward
    kept on the host). UNPACK the forward's saved state (one downcast of
    the layer's `_sage_saved` owner), the input and the current weights;
    RUN x_cnn/graph_layer_run.mojo `sage_backward_saved_run` (the tape over
    host buffers, autograd/graph_tape.mojo `sage_cfg`, its scratch native);
    PACK the gradients."""
    var n = xcnn_shape(g)[0]
    var nk = xcnn_keys()
    var d = Int(py=py_item(fields, nk[].k_in_channels))
    var f = Int(py=py_item(fields, nk[].k_out_channels))
    var graph = py_item(fields, nk[].k__g)
    var owner = py_get(fields, nk[].k__sage_saved)
    if owner is None:
        raise Error("RuntimeError: graph backward requires a prior forward")
    # the downcast admits only the exact native owner type
    ref saved = owner.downcast_value_ptr[SageSavedOwner]()[].saved
    var s = saved.shape
    if s.n != n or s.d != d or s.f != f or s.nnz != Int(py=py_item(graph, nk[].k_nnz)):
        raise Error("RuntimeError: graph backward requires a prior forward")
    var root = s.root
    var project = s.project
    var keep = Python.list()   # every array an address below points into, alive through the call
    var x = xcnn_f32(py_item(fields, nk[].k__x), "x", context)
    keep.append(x)
    var lin = _linear_fields(py_item(fields, nk[].k_lin_l), context)
    var values = _linear_weights(lin, context)
    keep.append(values)
    var dw = xcnn_host_f32([f, d], context)
    var db = xcnn_host_f32([f], context)
    var dx = xcnn_host_f32([n, d], context)
    var wr_addr = 0
    var gwr = PythonObject(None)
    var gwr_addr = 0
    if root:
        var wr = _snapshot(py_item(fields, nk[].k_weight_r_), "weight_r_", context)
        graph_run_check_root_weight(xcnn_shape(wr), f, d)
        keep.append(wr)
        wr_addr = xcnn_ptr(wr)
        gwr = xcnn_host_f32([f, d], context)
        gwr_addr = xcnn_ptr(gwr)
    var wp = 0
    var bp = 0
    var plin = PythonObject(None)
    var dwp = PythonObject(None)
    var dbp = PythonObject(None)
    var dwp_addr = 0
    var dbp_addr = 0
    if project:
        plin = _linear_fields(py_item(fields, nk[].k_lin), context)
        var pvalues = _linear_weights(plin, context)
        graph_run_check_linear_weights(xcnn_shape(pvalues[0]), xcnn_shape(pvalues[1]), d, d)
        dwp = xcnn_host_f32([d, d], context)
        dbp = xcnn_host_f32([d], context)
        keep.append(pvalues)
        wp = xcnn_ptr(pvalues[0])
        bp = xcnn_ptr(pvalues[1])
        dwp_addr = xcnn_ptr(dwp)
        dbp_addr = xcnn_ptr(dbp)
    graph_run_check_linear_weights(xcnn_shape(values[0]), xcnn_shape(values[1]), f, d)
    var weights = SageWeights(xcnn_ptr(values[0]), xcnn_ptr(values[1]), wr_addr, wp, bp)
    var grads = SageGrads(xcnn_ptr(dw), xcnn_ptr(db), xcnn_ptr(dx), gwr_addr, dwp_addr, dbp_addr)
    # audit lane ACNN (wave 6): the tape through `GraphTableCalls` with the GIL released once around the run (it
    # was released around the tape entry by `GraphDoorCalls`, a Python-holding struct)
    var a_csr_f = xcnn_ptr(py_item(graph, nk[].k_csr_f))
    var a_csr_t = xcnn_ptr(py_item(graph, nk[].k_csr_t))
    var a_x = xcnn_ptr(x)
    var a_g = xcnn_ptr(g)
    var calls = GraphTableCalls(xcnn_ref(entries))
    var py = Python()
    try:
        with DeviceWorkReleased():
            sage_backward_saved_run(calls, a_csr_f, a_csr_t, saved, a_x, a_g, weights, grads)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = dbp
        _ = dwp
        _ = lin
        _ = owner
        _ = dw
        _ = dx
        _ = graph
        _ = gwr
        _ = keep
        _ = plin
        _ = db
        raise released_error^
    _ = graph
    _ = owner  # the saved state the RUN read stays alive through the call above
    _ = dwp
    _ = dbp
    py_setitem(lin, nk[].k_grad_weight_, dw)
    py_setitem(lin, nk[].k_grad_bias_, db if Bool(py=py_item(fields, nk[].k_bias)) else xcnn_host_f32([f], context))
    if project:
        py_setitem(plin, nk[].k_grad_weight_, dwp)
        py_setitem(plin, nk[].k_grad_bias_, dbp)
    if root:
        py_setitem(fields, nk[].k_grad_weight_r_, gwr)
    _ = keep
    _ = g
    return dx


def xcnn_graph_parameters(layer: PythonObject, sage: Bool, form: Int, context: PythonObject) raises -> PythonObject:
    """torch's `parameters()` (form 1) / `named_parameters()` (form 2) of a
    GCNConv or SAGEConv layer (lane fx-leftovers item 2, 2026-11-21): every
    entry of its `state_dict()` is a trainable weight or bias, in PyG's
    order. Copies, as `state_dict()`'s are. Cold API call."""
    return torch_parameter_form(xcnn_graph_state(layer, sage, False, Python.tuple(), context), form)


def xcnn_graph_state(layer: PythonObject, sage: Bool, load: Bool, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """GCNConv / SAGEConv `state_dict()` / `load_state_dict(sd)` with PyG's
    names and layouts (lane api-torch round 3). GCNConv: `bias` (bias=True),
    `lin.weight` `(out, in)`. SAGEConv: `lin.weight` `(in, in)` and
    `lin.bias` (project=True), `lin_l.weight` `(out, in)`, `lin_l.bias`
    (bias=True), `lin_r.weight` `(out, in)` (root_weight=True); PyG's order.
    state_dict returns copies; load_state_dict is torch's `strict=True` and
    checks every name and shape before any field changes (the forward reads
    the weights from these fields at each call: nothing else to refresh).
    Cold API call."""
    var nk = xcnn_keys()
    var fields = _graph_layer_fields(layer, context)
    var d = Int(py=py_item(fields, nk[].k_in_channels))
    var f = Int(py=py_item(fields, nk[].k_out_channels))
    var bias = Bool(py=py_item(fields, nk[].k_bias))
    var names = List[String]()
    var owners = List[PythonObject]()
    var slots = List[String]()
    var shapes = List[List[Int]]()
    if not sage:
        if bias:
            names.append("bias")
            owners.append(fields)
            slots.append("bias_")
            shapes.append([f])
        names.append("lin.weight")
        owners.append(fields)
        slots.append("weight_")
        shapes.append([f, d])
    else:
        var lin = py_get(fields, nk[].k_lin)
        if lin is not None:
            var lf = _linear_fields(lin, context)
            names.append("lin.weight")
            owners.append(lf)
            slots.append("weight_")
            shapes.append([d, d])
            names.append("lin.bias")
            owners.append(lf)
            slots.append("bias_")
            shapes.append([d])
        var ll = _linear_fields(py_item(fields, nk[].k_lin_l), context)
        names.append("lin_l.weight")
        owners.append(ll)
        slots.append("weight_")
        shapes.append([f, d])
        if bias:
            names.append("lin_l.bias")
            owners.append(ll)
            slots.append("bias_")
            shapes.append([f])
        if Bool(py=py_item(fields, nk[].k_root_weight)):
            names.append("lin_r.weight")
            owners.append(fields)
            slots.append("weight_r_")
            shapes.append([f, d])
    var what = String("SAGEConv") if sage else String("GCNConv")
    var b = xcnn_builtins()
    if not load:
        var result = b.dict()
        for k in range(len(names)):  # driver-loop: over the layer's named tensors
            var held = xcnn_f32(py_item(owners[k], PythonObject(slots[k])), slots[k], context)
            var size = xcnn_size(shapes[k])
            if xcnn_size(xcnn_shape(held)) != size:
                raise Error("RuntimeError: " + what + ".state_dict: '" + slots[k] + "' has the wrong size")
            py_setitem(result, PythonObject(names[k]), xcnn_reshape(xcnn_slice_f32(held, 0, size, context), shapes[k], context))
        return result
    var sd = xcnn_state_mapping(args[0], names, what)
    var values = List[PythonObject]()
    for k in range(len(names)):  # driver-loop: over the layer's named tensors (checked before any write)
        var given = xcnn_f32(sd[PythonObject(names[k])], names[k], context)
        var shape = xcnn_shape(given)
        var same = len(shape) == len(shapes[k])
        if same:
            for j in range(len(shape)):  # small-loop(rank 1 or 2)
                if shape[j] != shapes[k][j]:
                    same = False
        if not same:
            raise Error("ValueError: " + what + ".load_state_dict: '" + names[k] + "' has the wrong shape")
        var size = xcnn_size(shapes[k])
        values.append(xcnn_reshape(xcnn_slice_f32(given, 0, size, context), shapes[k], context))
    for k in range(len(names)):  # driver-loop: over the checked tensors
        py_setitem(owners[k], PythonObject(slots[k]), values[k])
    return layer


def xcnn_graph_layers(layer: PythonObject, operation: Int, name: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    if operation == XCNN_OPN_GCN_INIT or operation == XCNN_OPN_SAGE_INIT:
        return _graph_init(layer, args, operation == XCNN_OPN_SAGE_INIT, context)
    if operation == XCNN_OPN_GCN_CACHED or operation == XCNN_OPN_SAGE_CACHED:
        return PythonObject(_graph_cached(_fields(layer)))
    if operation == XCNN_OPN_GCN_CACHED_SET or operation == XCNN_OPN_SAGE_CACHED_SET:
        return _graph_cached_set(layer, args[0], context)
    if operation == XCNN_OPN_GCN_FORWARD:
        return xcnn_gcn_forward(layer, args, context)
    if operation == XCNN_OPN_SAGE_FORWARD:
        return xcnn_sage_forward(layer, args, context)
    if operation == XCNN_OPN_GCN_BACKWARD:
        return _gcn_backward(layer, args[0], context)
    if operation == XCNN_OPN_SAGE_BACKWARD:
        return _sage_backward(layer, args[0], context)
    if operation == XCNN_OPN_LINEAR_INIT:
        return _linear_init(layer, args, context)
    if operation == XCNN_OPN_LINEAR_FORWARD:
        return _linear_forward(layer, args[0], context)
    if operation == XCNN_OPN_LINEAR_BACKWARD:
        return _linear_backward(layer, args[0], context)
    if operation == XCNN_OPN_RELU_INIT:
        neural_plain_value(args, 0, Python.dict(admission_context=context))
        var nk = xcnn_keys()
        var relu_fields = _fields(layer)
        xcnn_device_init(layer, relu_fields, args[1], context)
        py_setitem(relu_fields, nk[].k_numeric_mode, args[0])
        return PythonObject(None)
    if operation == XCNN_OPN_RELU_FORWARD:
        return xcnn_relu_forward(layer, args[0], context)
    if operation == XCNN_OPN_RELU_BACKWARD:
        return _relu_backward(layer, args[0], context)
    raise Error("RuntimeError: unknown native graph layer operation " + String(py=name))
