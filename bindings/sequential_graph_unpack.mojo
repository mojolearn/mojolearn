# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK of Sequential's `graph=` (lane nf-leftovers-2, 2026-12-02): the graph the graph layers read
(autograd/nn_graph_kinds.mojo, codes 100..103).

`graph` is PyTorch Geometric's edge index, an integer array of shape (2, E) (row 0 the sources, row 1 the targets),
or a pair (edge_index, edge_weight) with edge_weight a float array of E weights (gcn_conv reads them; the other
layers ignore them, as PyG's do). It is admitted once a call: the edge index as C-order int32 words, each index
checked once against the sample's node count (its first axis), the weights as C-order float32 words. Its addresses
and sizes join the request after every other mark (autograd/model_descriptor.mojo MODEL_GRAPH_MARK); the call
uploads it and builds its CSR views on the running column, once a call, at its first graph layer."""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call
from bindings.tensor_view import base_format, shape_text
from bindings.admitted_input_unpack import AdmittedBuf, AdmittedTypedPin, admit_view, admitted_typed_c
from bindings.admitted_input_run import admitted_view_kind
from autograd.model_descriptor import MODEL_GRAPH_MARK

comptime _MAX_EDGES = 1 << 29


struct SequentialGraph(Movable):
    """The admitted graph of one call (`given` False: graph=None)."""

    var given: Bool
    var edges: Optional[AdmittedBuf]
    var weights: Optional[AdmittedBuf]
    var nodes: Int
    var count: Int
    #: the edge list's address (a one-word pad for E = 0, never read)
    var pad: List[Int32]

    def __init__(out self):
        self.given = False
        self.edges = None
        self.weights = None
        self.nodes = 0
        self.count = 0
        self.pad = List[Int32](length=2, fill=Int32(0))

    def edges_address(self) -> Int:
        if self.count > 0 and self.edges:
            return self.edges.value().addr
        return Int(self.pad.unsafe_ptr())

    def weights_address(self) -> Int:
        if self.weights:
            return self.weights.value().addr
        return 0

    def append_to(self, mut addresses: List[Int], mut options: List[Int]):
        """The request's graph words, after every other mark (MODEL_GRAPH_MARK); nothing without a graph."""
        if not self.given:
            return
        addresses.append(self.edges_address())
        addresses.append(self.weights_address())
        options.append(self.nodes)
        options.append(self.count)
        options.append(MODEL_GRAPH_MARK)


def _typed(source: PythonObject, name: String, rank: Int, typestr: String, context: PythonObject) raises -> AdmittedBuf:
    var hold = AdmittedTypedPin()
    var view = admit_view(source, name, context, hold)
    if base_format(view.fmt).startswith("Z") or (view.is_array and view.dtype.startswith("<c")):
        raise Error("TypeError: graph: " + name + " is complex")
    if len(view.shape) != rank:
        raise Error("ValueError: graph: " + name + " must have " + String(rank) + " axes, got shape "
                    + shape_text(view.shape))
    _ = admitted_view_kind(view, name)  # a numeric buffer, refused in words otherwise
    return admitted_typed_c(view, hold^, typestr, name, context, False)


def sequential_graph(source: PythonObject, sample: PythonObject, context: PythonObject) raises -> SequentialGraph:
    """Admit `graph=` (module note) against the model's sample shape `sample` ((nodes, channels))."""
    var g = SequentialGraph()
    if source is None:
        return g^
    var b = native_loaded_module("builtins")
    if sample is None or len(sample) != 2:
        raise Error("ValueError: graph= needs samples of shape (nodes, channels): give X as (1, nodes, channels)")
    var nodes = Int(py=sample[0])
    var ei_source = source
    var w_source = PythonObject(None)
    if Bool(py=py_call(b.isinstance, source, b.tuple)):
        if len(source) != 2:
            raise Error("ValueError: graph must be edge_index or (edge_index, edge_weight)")
        ei_source = source[0]
        w_source = source[1]
    var ei = _typed(ei_source, "edge_index", 2, "<i4", context)
    if ei.shape[0] != 2:
        raise Error("ValueError: graph: edge_index must have shape (2, E), got " + shape_text(ei.shape))
    var e = ei.shape[1]
    if e > _MAX_EDGES:
        raise Error("ValueError: graph: edge_index has more than 2**29 edges")
    var ip = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=ei.addr)
    for k in range(2 * e):  # admission: every index checked once (as bindings/neuralops_door.mojo checks them)
        var v = Int(ip[k])
        if v < 0 or v >= nodes:
            raise Error("ValueError: graph: edge " + String(k % e) + " names node " + String(v) + "; the samples have "
                        + String(nodes) + " nodes")
    if w_source is not None:
        var w = _typed(w_source, "edge_weight", 1, "<f4", context)
        if w.shape[0] != e:
            raise Error("ValueError: graph: edge_weight has " + String(w.shape[0]) + " entries; edge_index has "
                        + String(e) + " edges")
        g.weights = Optional[AdmittedBuf](w^)
    g.edges = Optional[AdmittedBuf](ei^)
    g.nodes = nodes
    g.count = e
    g.given = True
    return g^
