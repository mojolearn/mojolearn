# SPDX-License-Identifier: Apache-2.0
"""The native owner of one cached GCNConv / SAGEConv graph (audit lane ACNN, wave 6).

The graph build on a cache miss runs Python-free over native storage (x_cnn/graph_layer_run.mojo: the caller's
edge arrays read with the GIL held, then `gcn_graph_store_finish` / `sage_graph_store_finish` with the GIL released
once) into one `GraphStore`. `graph_store_publish` moves it into ONE
`GraphStoreOwner` and publishes each buffer as an array view pinned by that owner
(bindings/member_view_array_pack.mojo `member_view_array`: a mojolearn Array over the words whose `_pin` is the
owner, as an exact ndarray when NumPy is connected), the record bindings/xcnn_graph_native_door.mojo
`_graph_admit` checks: n, nnz and the six int32 arrays, plus GCN's float32 values. No copy: the views read the
owner's words. Before, the build called back into Python from inside its run to allocate each buffer as a host
array (`GraphDoorCalls`).

The owner holds native lists only and pins no Python object, so the views it backs form no cycle. It is freed when
the last view (and so the cache record, `_g`, `_vals`, `_gdev_g` and any array the user took) is gone.

The type is registered ONCE, by `_mojolearn_runtime_xseq_host` (the image that publishes `xcnn_native_call`, the
only door that allocates it), the pattern of bindings/xcnn_sage_saved_owner_pack.mojo. SERIAL BY NATURE: one
type registration per process; seven views per cache miss.
"""
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder, lookup_py_type_object
from bindings.py_type_registry import py_type_absent, py_type_attach
from bindings.member_view_array_pack import member_view_array
from x_cnn.graph_layer_run import GraphStore
from x_cnn.graph_run import graph_run_csr_words


struct GraphStoreOwner(Movable, Writable):
    """One cached graph's published buffers."""

    var store: GraphStore

    def __init__(out self, var store: GraphStore):
        self.store = store^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("GraphStoreOwner(native)")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


def register_graph_store_owner(mut module: PythonModuleBuilder) raises:
    """Module setup of the ONE registering image (before `finalize()`)."""
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[GraphStoreOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[GraphStoreOwner]("_GraphStoreOwner")
        return
    py_type_attach(module.module, "_GraphStoreOwner", existing)


def graph_store_publish(var store: GraphStore, context: PythonObject) raises -> PythonObject:
    """PACK: (the cached graph record, GCN's values view or None) as a Python pair, the pair the door's
    `_gcn_graph` returned. The caller has connected NumPy (`xcnn_numpy`), so
    every view is an exact ndarray, as the door's host arrays were; writable, C order, the old shapes ((nnz,) and
    (graph_run_csr_words(n, nnz),))."""
    var owner = PythonObject(alloc=GraphStoreOwner(store^))
    ref s = owner.downcast_value_ptr[GraphStoreOwner]()[].store
    var n = s.n
    var nnz = s.nnz
    var words = graph_run_csr_words(n, nnz)
    var src = member_view_array(owner, Int(s.src.unsafe_ptr()), nnz, 0, "<i4", context)
    var dst = member_view_array(owner, Int(s.dst.unsafe_ptr()), nnz, 0, "<i4", context)
    var csr_f = member_view_array(owner, Int(s.csr_f.unsafe_ptr()), words, 0, "<i4", context)
    var order_f = member_view_array(owner, Int(s.order_f.unsafe_ptr()), nnz, 0, "<i4", context)
    var csr_t = member_view_array(owner, Int(s.csr_t.unsafe_ptr()), words, 0, "<i4", context)
    var order_t = member_view_array(owner, Int(s.order_t.unsafe_ptr()), nnz, 0, "<i4", context)
    var vals = PythonObject(None)
    if s.has_vals:
        vals = member_view_array(owner, Int(s.vals.unsafe_ptr()), nnz, 0, "<f4", context)
    var g = Python.dict(n=n, nnz=nnz, src=src, dst=dst, csr_f=csr_f, order_f=order_f, csr_t=csr_t, order_t=order_t)
    _ = owner
    return Python.tuple(g, vals)
