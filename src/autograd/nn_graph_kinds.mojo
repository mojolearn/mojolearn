# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The graph convolutions and the spectral convolutions of `mojolearn.neuralops` as Sequential layers (lane
nf-leftovers-2, 2026-12-02; neuralops/REGISTRATION.md section 8): layer codes 100..104, and 108, 109 (lane S7).

  code  layer             arguments (a0 .. a5; f)                                              parameters (PyG / FNO)
  100   gcn_conv          out_channels, bias 0/1, improved 0/1, add_self_loops 0/1,            lin.weight (O, I), bias (O)
                          normalize 0/1, 0
  101   sage_conv         out_channels, bias 0/1, 0, 0, 0, 0                                     lin_l.weight (O, I),
                                                                                                 lin_l.bias (O),
                                                                                                 lin_r.weight (O, I)
  102   gat_conv          out_channels, heads, concat 0/1, bias 0/1, add_self_loops 0/1, 0;      lin.weight (H O, I),
                          f negative_slope                                                       att_src (1, H, O),
                                                                                                 att_dst (1, H, O),
                                                                                                 bias (H O or O)
  103   gin_conv          hidden, out_channels, 0, 0, 0, 0; f the (1 + eps) word (one rounding   nn.0.weight (Hd, I),
                          of the float64 sum, the word mojolearn.neuralops.gin_conv reads)       nn.0.bias, nn.2.weight
                                                                                                 (O, Hd), nn.2.bias
  104   spectral_conv1d   out_channels, modes, 0, 0, 0, 0                                        weight (I, O, modes, 2)
  108   spectral_conv2d   out_channels, modes1, modes2, 0, 0, 0                                  weight (I, O, 2 modes1,
                                                                                                 modes2, 2)
  109   spectral_conv3d   out_channels, modes1, modes2, modes3, 0, 0                             weight (I, O, 2 modes1,
                                                                                                 2 modes2, modes3, 2)

ONE BODY. Each layer runs the program `mojolearn.neuralops` runs for the same operation (neuralops/no_plan.mojo
`no_build_gcn` .. `no_build_spectral` and their `_backward` lists), step for step, through the model's executor:
every point step is one launch of OP_NGK_STEP (autograd/nn_graph_ops.mojo), whose element body is
neuralops/no_body.mojo `no_step_point`; the spectral layer's DFT steps are the FFT family's passes through the
executor (autograd/spectral_api.mojo `spx_pass`, the passes `fft_host_pass` / `fft_device_pass` run, with the
neuralops runners' scale word). So a Sequential graph layer writes the words `mojolearn.neuralops.gcn_conv` (and
`gcn_conv_backward`, ..) writes for the same input, on every column.

THE GRAPH. A graph layer's sample is (nodes, channels) and one graph is one batch (B = 1; the batch of a fit or a
predict is the graph): `Sequential.fit(X, y, graph=edge_index)` and `predict(X, graph=edge_index)` take PyG's
(2, E) edge index, or (edge_index, edge_weight) for gcn_conv (bindings/sequential_execution_pack.mojo admits it in
UNPACK, once a call, every index checked against the node count). The call's graph rides to the layers in the
BlockKindRuntime (autograd/nn_block_kinds.mojo, field `graph`, an NgkGraph): the edge list is uploaded at the first
graph layer of the call and its CSR views are built on the executor by `no_graph_steps` once per self-loop rule
(gcn_conv's remaining loops with fill 1 or 2, gat_conv's replaced loops, none), then reused by every later layer,
batch and epoch of the call and by the backward. A model without a graph layer refuses graph=; a graph layer
without one refuses at its first forward.

THE BACKWARD. Training records one custom node per layer (tag NGK_TAG) over [h, the layer's parameters] with the
layer's words and its graph view in the saved words; ModelRules answers the tag with NgkRules, which builds the
layer's `_backward` program over the node's buffers (upstream, inputs) into the tape's zeroed destinations.

Host work here is the program building (a list of steps; driver loops over model structure and the program's
steps) and the argument words, once per recorded layer; no host loop reads or writes data.
"""
from std.memory import bitcast
from autograd.tape import Tape, Tensor, BackwardRules
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_shape, rn_with_batch
from autograd.spectral_api import spx_pass
from autograd.nn_graph_ops import OP_NGK_STEP
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_FILL
from checks.numerics import ftz, identical_div, identical_sqrt
from x_fft.fft_plan import FftPass
from neuralops.no_body import no_count, NO_FFT, NO_FFT_FORWARD, NO_FFT_INVERSE
from neuralops.no_plan import (
    NoProgram, NoGraphIds, NO_BUF_SCRATCH, NO_BUF_OUTPUT, NO_NONE, NO_LOOPS_KEEP, NO_LOOPS_REMAINING,
    NO_LOOPS_REPLACE, no_graph_steps, no_build_gcn, no_build_gcn_backward, no_build_sage, no_build_sage_backward,
    no_build_gat, no_build_gat_backward, no_build_gin, no_build_gin_backward, no_build_spectral,
    no_build_spectral_backward, no_build_spectral2d, no_build_spectral2d_backward, no_build_spectral3d,
    no_build_spectral3d_backward,
)

comptime LAYER_GCN_CONV = 100
comptime LAYER_SAGE_CONV = 101
comptime LAYER_GAT_CONV = 102
comptime LAYER_GIN_CONV = 103
comptime LAYER_SPECTRAL_CONV1D = 104
comptime LAYER_SPECTRAL_CONV2D = 108
comptime LAYER_SPECTRAL_CONV3D = 109
comptime NGK_FIRST = 100
comptime NGK_LAST = 104
#: the largest side of a 3-D spectral layer's second axis (pde/neuralops_spectral.mojo `spec3_sides` holds it in 15 bits)
comptime NGK_SPEC3_SIDE = 32767
#: the custom tape tag of every layer here (one node per layer; the saved words name the layer)
comptime NGK_TAG = 7730
comptime _ARGS = 6
#: the saved words of a recorded node: i0 code, i1 nodes (the batch for the spectral layer), i2 in channels, i3 the
#: graph view's edge capacity, i4 .. i9 the layer's a0 .. a5, f0 its f word; p0 .. p3 the view's edge list, target
#: view, source view and edge weights (executor storage of the call's NgkGraph, alive through the backward). A spectral
#: layer over a plane or a volume has i8 the depth (1 for a plane), i9 the height and i10 the width of its grid: the words
#: a4 and a5, which its description leaves 0.


def is_nn_graph_kind(code: Int) -> Bool:
    return (code >= NGK_FIRST and code <= NGK_LAST) or code == LAYER_SPECTRAL_CONV2D or code == LAYER_SPECTRAL_CONV3D


def is_ngk_spectral(code: Int) -> Bool:
    return code == LAYER_SPECTRAL_CONV1D or code == LAYER_SPECTRAL_CONV2D or code == LAYER_SPECTRAL_CONV3D


def _mode_words(code: Int, xargs: List[Int], i: Int) -> Int:
    """The complex weights of one pair of channels of a spectral layer: its kept modes."""
    if code == LAYER_SPECTRAL_CONV1D:
        return _x(xargs, i, 1)
    if code == LAYER_SPECTRAL_CONV2D:
        return 2 * _x(xargs, i, 1) * _x(xargs, i, 2)
    return 4 * _x(xargs, i, 1) * _x(xargs, i, 2) * _x(xargs, i, 3)


def is_ngk_graph_layer(code: Int) -> Bool:
    """A layer that reads the call's graph (every code here but the spectral convolution)."""
    return code >= LAYER_GCN_CONV and code <= LAYER_GIN_CONV


def ngk_owns(tag: Int) -> Bool:
    return tag == NGK_TAG


def _x(xargs: List[Int], i: Int, k: Int) -> Int:
    return xargs[_ARGS * i + k]


def _name(code: Int) -> String:
    if code == LAYER_GCN_CONV:
        return "gcn_conv"
    if code == LAYER_SAGE_CONV:
        return "sage_conv"
    if code == LAYER_GAT_CONV:
        return "gat_conv"
    if code == LAYER_GIN_CONV:
        return "gin_conv"
    if code == LAYER_SPECTRAL_CONV2D:
        return "spectral_conv2d"
    if code == LAYER_SPECTRAL_CONV3D:
        return "spectral_conv3d"
    return "spectral_conv1d"


def _flag(v: Int) -> Bool:
    return v == 1


def _gat_width(xargs: List[Int], i: Int) -> Int:
    """gat_conv's output width: heads * out_channels concatenated, out_channels averaged."""
    return _x(xargs, i, 0) * _x(xargs, i, 1) if _x(xargs, i, 2) == 1 else _x(xargs, i, 0)


def _out_channels(code: Int, xargs: List[Int], i: Int) -> Int:
    if code == LAYER_GAT_CONV:
        return _gat_width(xargs, i)
    if code == LAYER_GIN_CONV:
        return _x(xargs, i, 1)
    return _x(xargs, i, 0)


# ---------------------------------------------------------------- description
def _grid_shape(code: Int, xargs: List[Int], i: Int, cur: ShapeN, what: String) raises -> ShapeN:
    """A spectral layer over a plane or a volume: (I, [D,] H, W) to (O, [D,] H, W)."""
    var axes = 2 if code == LAYER_SPECTRAL_CONV2D else 3
    if cur.ndim != axes + 1:
        raise Error(what + ": the sample must be " + ("(in_channels, height, width)" if axes == 2
                    else "(in_channels, depth, height, width)"))
    if _x(xargs, i, 0) < 1:
        raise Error(what + ": out_channels must be positive")
    for k in range(axes + 1, _ARGS):  # small-loop(the unused layer words)
        if _x(xargs, i, k) != 0:
            raise Error(what + ": malformed layer words")
    var dims: List[Int] = [_x(xargs, i, 0)]
    for k in range(axes):  # small-loop(the grid's two or three axes)
        var side = cur.d[1 + k]
        var modes = _x(xargs, i, 1 + k)
        if side < 2:
            raise Error(what + ": the sample needs at least 2 points on each axis")
        # a leading axis keeps the modes 0 .. m - 1 and -m .. -1, the last one 0 .. m - 1: m at most half the side
        if modes < 1 or modes > side // 2:
            raise Error(what + ": modes" + String(k + 1) + " must be between 1 and " + String(side // 2)
                        + ", half the points of its axis, got " + String(modes))
        dims.append(side)
    if axes == 3 and cur.d[2] > NGK_SPEC3_SIDE:
        raise Error(what + ": the height must be at most " + String(NGK_SPEC3_SIDE))
    return rn_shape(dims, "model")


def ngk_shape(code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN, name: String) raises -> ShapeN:
    """Validate layer i; a graph layer maps (nodes, I) to (nodes, O); spectral_conv1d (I, points) to (O, points)."""
    var what = name + " (" + _name(code) + ")"
    if code == LAYER_SPECTRAL_CONV2D or code == LAYER_SPECTRAL_CONV3D:
        return _grid_shape(code, xargs, i, cur, what)
    if cur.ndim != 2:
        if code == LAYER_SPECTRAL_CONV1D:
            raise Error(what + ": the sample must be (in_channels, points)")
        raise Error(what + ": the sample must be (nodes, channels)")
    var rows = cur.d[0]
    var cols = cur.d[1]
    var o = _x(xargs, i, 0)
    if o < 1:
        raise Error(what + ": out_channels must be positive")
    if code == LAYER_GCN_CONV:
        for k in range(1, 5):  # small-loop(4 flag words)
            if _x(xargs, i, k) != 0 and _x(xargs, i, k) != 1:
                raise Error(what + ": malformed layer words")
        if _x(xargs, i, 5) != 0:
            raise Error(what + ": malformed layer words")
        return rn_shape([rows, o], "model")
    if code == LAYER_SAGE_CONV:
        if ((_x(xargs, i, 1) != 0 and _x(xargs, i, 1) != 1) or _x(xargs, i, 2) != 0 or _x(xargs, i, 3) != 0
                or _x(xargs, i, 4) != 0 or _x(xargs, i, 5) != 0):
            raise Error(what + ": malformed layer words")
        return rn_shape([rows, o], "model")
    if code == LAYER_GAT_CONV:
        if _x(xargs, i, 1) < 1:
            raise Error(what + ": heads must be positive")
        for k in range(2, 5):  # small-loop(3 flag words)
            if _x(xargs, i, k) != 0 and _x(xargs, i, k) != 1:
                raise Error(what + ": malformed layer words")
        if _x(xargs, i, 5) != 0 or not (f >= Float32(0)):
            raise Error(what + ": negative_slope must be 0 or greater")
        return rn_shape([rows, _gat_width(xargs, i)], "model")
    if code == LAYER_GIN_CONV:
        if _x(xargs, i, 1) < 1:
            raise Error(what + ": out_channels must be positive")
        if _x(xargs, i, 2) != 0 or _x(xargs, i, 3) != 0 or _x(xargs, i, 4) != 0 or _x(xargs, i, 5) != 0:
            raise Error(what + ": malformed layer words")
        return rn_shape([rows, _x(xargs, i, 1)], "model")
    if code == LAYER_SPECTRAL_CONV1D:
        var modes = _x(xargs, i, 1)
        if cols < 2:
            raise Error(what + ": the sample needs at least 2 points")
        if modes < 1 or modes > cols // 2:
            raise Error(what + ": modes must be between 1 and points // 2 (" + String(cols // 2) + ")")
        if _x(xargs, i, 2) != 0 or _x(xargs, i, 3) != 0 or _x(xargs, i, 4) != 0 or _x(xargs, i, 5) != 0:
            raise Error(what + ": malformed layer words")
        return rn_shape([o, cols], "model")
    raise Error(name + ": unknown layer code " + String(code))


def ngk_sizes(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Int]:
    """The parameter tensors' sizes, in params_ order (the module table)."""
    var out = List[Int]()
    # (cur.d holds RN_MAX_RANK words, 1 past the rank: reading two is safe for any code; only ours append)
    var fin = cur.d[0] if is_ngk_spectral(code) else cur.d[1]
    var o = _x(xargs, i, 0)
    if code == LAYER_GCN_CONV:
        out.append(o * fin)
        if _flag(_x(xargs, i, 1)):
            out.append(o)
    elif code == LAYER_SAGE_CONV:
        out.append(o * fin)
        if _flag(_x(xargs, i, 1)):
            out.append(o)
        out.append(o * fin)
    elif code == LAYER_GAT_CONV:
        var hw = o * _x(xargs, i, 1)
        out.append(hw * fin)
        out.append(hw)
        out.append(hw)
        if _flag(_x(xargs, i, 3)):
            out.append(_gat_width(xargs, i))
    elif code == LAYER_GIN_CONV:
        var hidden = o
        var fo = _x(xargs, i, 1)
        out.append(hidden * fin)
        out.append(hidden)
        out.append(fo * hidden)
        out.append(fo)
    elif is_ngk_spectral(code):
        out.append(fin * o * _mode_words(code, xargs, i) * 2)
    return out^


def ngk_names(code: Int, xargs: List[Int], i: Int) -> List[String]:
    """PyTorch Geometric's names (GCNConv, SAGEConv, GATConv, GINConv(nn=Sequential(Linear, ReLU, Linear))) and the
    spectral weight's, so load_state_dict takes those modules' weights."""
    var out = List[String]()
    if code == LAYER_GCN_CONV:
        out.append(".lin.weight")
        if _flag(_x(xargs, i, 1)):
            out.append(".bias")
    elif code == LAYER_SAGE_CONV:
        out.append(".lin_l.weight")
        if _flag(_x(xargs, i, 1)):
            out.append(".lin_l.bias")
        out.append(".lin_r.weight")
    elif code == LAYER_GAT_CONV:
        out.append(".lin.weight")
        out.append(".att_src")
        out.append(".att_dst")
        if _flag(_x(xargs, i, 3)):
            out.append(".bias")
    elif code == LAYER_GIN_CONV:
        out.append(".nn.0.weight")
        out.append(".nn.0.bias")
        out.append(".nn.2.weight")
        out.append(".nn.2.bias")
    elif is_ngk_spectral(code):
        out.append(".weight")
    return out^


def _bound(fan_in: Int) -> Float32:
    """nn.Linear's default bound 1 / sqrt(fan_in)."""
    return ftz(identical_div(Float32(1), ftz(identical_sqrt(Float32(fan_in)))))


def ngk_bounds(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Float32]:
    """Uniform bounds (every Sequential init is uniform): +-1/sqrt(fan_in) for each projection and its bias, the
    attention vectors +-1/sqrt(out_channels), the spectral weight +-1/(I O) (the FNO scale)."""
    var out = List[Float32]()
    # (cur.d holds RN_MAX_RANK words, 1 past the rank: reading two is safe for any code; only ours append)
    var fin = cur.d[0] if is_ngk_spectral(code) else cur.d[1]
    var o = _x(xargs, i, 0)
    if code == LAYER_GCN_CONV:
        out.append(_bound(fin))
        if _flag(_x(xargs, i, 1)):
            out.append(_bound(fin))
    elif code == LAYER_SAGE_CONV:
        out.append(_bound(fin))
        if _flag(_x(xargs, i, 1)):
            out.append(_bound(fin))
        out.append(_bound(fin))
    elif code == LAYER_GAT_CONV:
        out.append(_bound(fin))
        out.append(_bound(o))
        out.append(_bound(o))
        if _flag(_x(xargs, i, 3)):
            out.append(_bound(fin))
    elif code == LAYER_GIN_CONV:
        out.append(_bound(fin))
        out.append(_bound(fin))
        out.append(_bound(o))
        out.append(_bound(o))
    elif is_ngk_spectral(code):
        out.append(ftz(identical_div(Float32(1), Float32(fin * o))))
    return out^


def ngk_dims(code: Int, xargs: List[Int], i: Int, cur: ShapeN, slot: Int) -> List[Int]:
    """The shape of tensor `slot` (PyG's layouts; params_' own)."""
    var out = List[Int]()
    # (cur.d holds RN_MAX_RANK words, 1 past the rank: reading two is safe for any code; only ours append)
    var fin = cur.d[0] if is_ngk_spectral(code) else cur.d[1]
    var o = _x(xargs, i, 0)
    var bias = _flag(_x(xargs, i, 1))
    if code == LAYER_GCN_CONV:
        if slot == 0:
            out.append(o)
            out.append(fin)
        else:
            out.append(o)
    elif code == LAYER_SAGE_CONV:
        if slot == 1 and bias:
            out.append(o)
        else:
            out.append(o)
            out.append(fin)
    elif code == LAYER_GAT_CONV:
        var heads = _x(xargs, i, 1)
        if slot == 0:
            out.append(heads * o)
            out.append(fin)
        elif slot == 1 or slot == 2:
            out.append(1)
            out.append(heads)
            out.append(o)
        else:
            out.append(_gat_width(xargs, i))
    elif code == LAYER_GIN_CONV:
        var fo = _x(xargs, i, 1)
        if slot == 0:
            out.append(o)
            out.append(fin)
        elif slot == 1:
            out.append(o)
        elif slot == 2:
            out.append(fo)
            out.append(o)
        else:
            out.append(fo)
    elif is_ngk_spectral(code):
        out.append(fin)
        out.append(o)
        if code == LAYER_SPECTRAL_CONV1D:
            out.append(_x(xargs, i, 1))
        else:
            out.append(2 * _x(xargs, i, 1))
            if code == LAYER_SPECTRAL_CONV3D:
                out.append(2 * _x(xargs, i, 2))
                out.append(_x(xargs, i, 3))
            else:
                out.append(_x(xargs, i, 2))
        out.append(2)
    return out^


# ---------------------------------------------------------------- the call's graph
struct NgkGraph(Movable):
    """The graph of one fit or predict call (module note): the caller's host edge list and weights, their
    executor copies (made at the first graph layer), and the CSR views built per self-loop rule. Executor storage
    only through `ex.alloc`; `release` frees it."""

    var edges_host: Int
    var weights_host: Int
    var n: Int
    var e: Int
    var given: Bool
    var dev_edges: Int
    var dev_w: Int
    #: per built view: its key (loops rule, fill word), its edge list, target view, source view, weights, capacity
    var keys: List[Int]
    var v_edges: List[Int]
    var v_tgt: List[Int]
    var v_src: List[Int]
    var v_w: List[Int]
    var v_cap: List[Int]
    var held: List[Int]

    def __init__(out self):
        self.edges_host = 0
        self.weights_host = 0
        self.n = 0
        self.e = 0
        self.given = False
        self.dev_edges = 0
        self.dev_w = 0
        self.keys = List[Int]()
        self.v_edges = List[Int]()
        self.v_tgt = List[Int]()
        self.v_src = List[Int]()
        self.v_w = List[Int]()
        self.v_cap = List[Int]()
        self.held = List[Int]()

    def set_input(mut self, words_addr: Int) raises:
        """The call's graph words at `words_addr` (autograd/model_descriptor.mojo MODEL_GRAPH_MARK: edge list
        address, weights address or 0, nodes, edges), or 0 for a call without a graph."""
        if words_addr == 0:
            return
        var w = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=words_addr)
        self.edges_host = w[unsafe_offset=0]
        self.weights_host = w[unsafe_offset=1]
        self.n = w[unsafe_offset=2]
        self.e = w[unsafe_offset=3]
        if self.n < 1 or self.e < 0 or (self.e > 0 and self.edges_host == 0):
            raise Error("model: damaged graph words")
        self.given = True

    def release[E: Exec](mut self, mut ex: E) raises:
        for k in range(len(self.held)):  # driver-loop: over the call's graph buffers
            ex.free(FP(unsafe_from_address=self.held[k]))
        self.held.clear()
        self.keys.clear()
        self.v_edges.clear()
        self.v_tgt.clear()
        self.v_src.clear()
        self.v_w.clear()
        self.v_cap.clear()
        self.dev_edges = 0
        self.dev_w = 0


def ngk_has_graph_layer(kinds: List[Int]) -> Bool:
    for i in range(len(kinds)):  # driver-loop: over layers (operation setup)
        if is_ngk_graph_layer(kinds[i]):
            return True
    return False


def _view_key(loops: Int, fill: Float32) -> Int:
    return loops * (1 << 32) + Int(bitcast[DType.uint32](fill))


def _ngk_view[E: Exec](mut g: NgkGraph, mut ex: E, loops: Int, fill: Float32, what: String) raises -> Int:
    """The index of the view under (loops, fill), built on the executor at its first use in the call."""
    if not g.given:
        raise Error("model: " + what + " needs the graph: fit(..., graph=edge_index) and predict(..., "
                    + "graph=edge_index)")
    var key = _view_key(loops, fill)
    for k in range(len(g.keys)):  # driver-loop: over the call's built views (at most three)
        if g.keys[k] == key:
            return k
    if g.dev_edges == 0:
        var words = 2 * g.e if g.e > 0 else 1
        var de = ex.alloc(words)
        g.held.append(Int(de))
        if g.e > 0:
            ex.upload(de, FP(unsafe_from_address=g.edges_host), 2 * g.e)
        g.dev_edges = Int(de)
        if g.weights_host != 0 and g.e > 0:
            var dw = ex.alloc(g.e)
            g.held.append(Int(dw))
            ex.upload(dw, FP(unsafe_from_address=g.weights_host), g.e)
            g.dev_w = Int(dw)
    var p = NoProgram()
    var ei = p.ints(2 * g.e, g.dev_edges)
    var w_in = NO_NONE
    if g.dev_w != 0:
        w_in = p.input(g.e, g.dev_w)
    var ids = no_graph_steps(p, g.n, g.e, ei, loops, w_in, fill)
    var made = List[Int]()
    var addrs = _ngk_run(ex, p, True, made)
    for k in range(len(made)):  # driver-loop: over the build's buffers (kept for the call)
        g.held.append(made[k])
    g.keys.append(key)
    g.v_edges.append(addrs[1][ids.edges])
    g.v_tgt.append(addrs[1][ids.tgt])
    g.v_src.append(addrs[1][ids.src])
    g.v_w.append(addrs[0][ids.w])
    g.v_cap.append(ids.cap)
    return len(g.keys) - 1


def _graph_ids(mut p: NoProgram, n: Int, cap: Int, edges: Int, tgt: Int, src: Int, w: Int) -> NoGraphIds:
    """A built view's buffers as a program's inputs."""
    var e = p.ints(2 * cap, edges)
    var t = p.ints(n + 1 + 2 * cap, tgt)
    var s = p.ints(n + 1 + 2 * cap, src)
    var wi = p.input(cap, w)
    return NoGraphIds(e, t, s, wi, cap)


# ---------------------------------------------------------------- the program on the executor
def _ngk_zero[E: Exec](mut ex: E, dst: FP, n: Int) raises:
    var a = Args()
    a.p0 = dst
    a.f0 = Float32(0)
    ex.launch[OP_FILL](a, n)


def _ngk_pass(kind: Int, axis: Int, length: Int) -> FftPass:
    """The pass neuralops/host/no_host.mojo `_fft_pass` and neuralops/device/no_device.mojo `_fft_pass` build:
    forward unscaled, inverse scaled by the one rounding of 1 / length, or inverse unscaled."""
    var inverse = kind != NO_FFT_FORWARD
    var scale = Float32(1)
    var scaled = False
    if kind == NO_FFT_INVERSE and length > 1:
        scale = Float32(Float64(1) / Float64(length))
        scaled = True
    return FftPass(axis, length, length, inverse, False, scale, scaled)


def _ngk_fft[E: Exec](
    mut ex: E, src: FP, tmp: FP, dst: FP, lines: Int, length: Int, kind: Int, rows: Int, alone: Bool,
) raises:
    """A DFT step (neuralops/host/no_host.mojo `_host_fft`): the same passes in the same order, through the
    executor (autograd/spectral_api.mojo spx_pass, the FFT family's bodies)."""
    if rows == 0:
        var dims: List[Int] = [lines, length]
        spx_pass(ex, src, False, dims, _ngk_pass(kind, 1, length), False, dst)
        return
    var dims2: List[Int] = [lines, rows, length]
    if alone:  # the rows' axis alone: the leading axis of a 3-D transform
        spx_pass(ex, src, False, dims2, _ngk_pass(kind, 1, rows), False, dst)
        return
    spx_pass(ex, src, False, dims2, _ngk_pass(kind, 2, length), False, tmp)
    spx_pass(ex, tmp, False, dims2, _ngk_pass(kind, 1, rows), False, dst)


def _ngk_run[E: Exec](mut ex: E, p: NoProgram, zero_outputs: Bool, mut made: List[Int]) raises -> Tuple[List[Int], List[Int]]:
    """RUN a neuralops program on the executor: scratch made here (zero filled; its addresses appended to `made`
    for the caller to free or keep), outputs zero filled in place when `zero_outputs` (the neuralops runners'
    rule; a backward's destinations are zeroed by the tape), then one launch per point step, in order. Returns
    the float and int buffer addresses by program id."""
    var fa = List[Int]()
    for b in range(len(p.f_len)):  # driver-loop: over the program's buffers
        if p.f_kind[b] == NO_BUF_SCRATCH:
            var buf = ex.alloc(p.f_len[b])
            _ngk_zero(ex, buf, p.f_len[b])
            made.append(Int(buf))
            fa.append(Int(buf))
        else:
            fa.append(p.f_addr[b])
            if zero_outputs and p.f_kind[b] == NO_BUF_OUTPUT:
                _ngk_zero(ex, FP(unsafe_from_address=p.f_addr[b]), p.f_len[b])
    var ia = List[Int]()
    for b in range(len(p.i_len)):  # driver-loop: over the program's int buffers
        if p.i_kind[b] == NO_BUF_SCRATCH:
            # int32 words in float32-sized storage; the zero fill writes the int 0's bits
            var buf = ex.alloc(p.i_len[b])
            _ngk_zero(ex, buf, p.i_len[b])
            made.append(Int(buf))
            ia.append(Int(buf))
        else:
            ia.append(p.i_addr[b])
    # the word an unused slot points at (never read: no body reads a slot its code does not name)
    var dummy = ex.alloc(1)
    made.append(Int(dummy))
    var df = Int(dummy)
    # audit-e-neural: the step's address lists made once a run and refilled a step (they were two heap lists a step,
    # every graph layer's forward and backward of every batch)
    var f = List[Int](length=5, fill=0)
    var q = List[Int](length=4, fill=0)
    for s in range(p.step_count()):  # driver-loop: over the program's steps (step s + 1 reads step s)
        var op = p.step_word(s, 0)
        for k in range(5):  # driver-loop: over the step's buffer slots
            var b = p.step_word(s, 1 + k)
            f[k] = fa[b] if b >= 0 else df
        for k in range(4):  # driver-loop: over the step's int buffer slots
            var b = p.step_word(s, 6 + k)
            q[k] = ia[b] if b >= 0 else df
        var n0 = p.step_word(s, 10)
        var n1 = p.step_word(s, 11)
        var n2 = p.step_word(s, 12)
        var n3 = p.step_word(s, 13)
        var n4 = p.step_word(s, 14)
        var n5 = p.step_word(s, 15)
        var n6 = p.step_word(s, 16)
        var n7 = p.step_word(s, 17)
        if op == NO_FFT:
            _ngk_fft(ex, FP(unsafe_from_address=f[0]), FP(unsafe_from_address=f[1]), FP(unsafe_from_address=f[2]),
                     n0, n1, n2, n3, n4 == 1)
            continue
        var count = no_count(op, n0, n1, n2, n3, n4, n5, n6)
        if count <= 0:
            continue
        var a = Args()
        a.p0 = FP(unsafe_from_address=f[0])
        a.p1 = FP(unsafe_from_address=f[1])
        a.p2 = FP(unsafe_from_address=f[2])
        a.p3 = FP(unsafe_from_address=f[3])
        a.p4 = FP(unsafe_from_address=f[4])
        a.p5 = FP(unsafe_from_address=q[0])
        a.p6 = FP(unsafe_from_address=q[1])
        a.p7 = FP(unsafe_from_address=q[2])
        a.p8 = FP(unsafe_from_address=q[3])
        a.i0 = n0
        a.i1 = n1
        a.i2 = n2
        a.i3 = n3
        a.i4 = n4
        a.i5 = n5
        a.i6 = n6
        a.i7 = n7
        a.i8 = op
        a.f0 = p.step_coef(s, 18)
        a.f1 = p.step_coef(s, 19)
        ex.launch[OP_NGK_STEP](a, count)
    return (fa^, ia^)


def _free_all[E: Exec](mut ex: E, mut made: List[Int]) raises:
    """Free a program's scratch once its launches are queued (the executor orders the free after them, as
    autograd/spectral_api.mojo spx_execute frees its intermediates)."""
    for k in range(len(made)):  # driver-loop: over the program's scratch buffers
        ex.free(FP(unsafe_from_address=made[k]))
    made.clear()


# ---------------------------------------------------------------- the layer's program (forward and backward)
def _loops_fill(code: Int, a: List[Int]) -> Tuple[Int, Float32]:
    """The self-loop rule and loop weight of a graph layer, as bindings/neuralops_door.mojo sets them: gcn_conv's
    remaining loops (fill 2 when improved) only when it normalizes, gat_conv's replaced loops, none otherwise."""
    if code == LAYER_GCN_CONV:
        var loops = NO_LOOPS_REMAINING if (a[3] == 1 and a[4] == 1) else NO_LOOPS_KEEP
        return (loops, Float32(2) if a[2] == 1 else Float32(1))
    if code == LAYER_GAT_CONV:
        return (NO_LOOPS_REPLACE if a[4] == 1 else NO_LOOPS_KEEP, Float32(1))
    return (NO_LOOPS_KEEP, Float32(1))


def _layer_words(xargs: List[Int], i: Int) -> List[Int]:
    var a = List[Int]()
    for k in range(_ARGS):  # small-loop(6 layer words)
        a.append(_x(xargs, i, k))
    return a^


def _build_forward(mut p: NoProgram, code: Int, a: List[Int], f: Float32, rows: Int, fin: Int, cols: Int,
                   g: NoGraphIds, x: Int, prm: List[Int], y: Int):
    """The forward program of layer `code` over the program ids x, prm (its parameters in params_ order), y."""
    var o = a[0]
    if code == LAYER_GCN_CONV:
        var b = prm[1] if a[1] == 1 else NO_NONE
        no_build_gcn(p, g, rows, x, prm[0], b, y, fin, o, a[4] == 1)
    elif code == LAYER_SAGE_CONV:
        var bl = prm[1] if a[1] == 1 else NO_NONE
        var wr = prm[2] if a[1] == 1 else prm[1]
        no_build_sage(p, g, rows, x, prm[0], bl, wr, y, fin, o)
    elif code == LAYER_GAT_CONV:
        var b = prm[3] if a[3] == 1 else NO_NONE
        no_build_gat(p, g, rows, x, prm[0], prm[1], prm[2], b, y, fin, a[1], o, a[2] == 1, f)
    elif code == LAYER_GIN_CONV:
        no_build_gin(p, g, rows, x, prm[0], prm[1], prm[2], prm[3], y, fin, o, a[1], f)
    elif code == LAYER_SPECTRAL_CONV2D:
        no_build_spectral2d(p, x, prm[0], y, rows, fin, o, a[5], cols, a[1], a[2])
    elif code == LAYER_SPECTRAL_CONV3D:
        no_build_spectral3d(p, x, prm[0], y, rows, fin, o, a[4], a[5], cols, a[1], a[2], a[3])
    else:
        no_build_spectral(p, x, prm[0], y, rows, fin, o, cols, a[1])


def _build_backward(mut p: NoProgram, code: Int, a: List[Int], f: Float32, rows: Int, fin: Int, cols: Int,
                    g: NoGraphIds, go: Int, x: Int, prm: List[Int], dx: Int, dprm: List[Int]):
    """The backward program of layer `code`: dx and the parameters' gradients dprm (params_ order)."""
    var o = a[0]
    if code == LAYER_GCN_CONV:
        var db = dprm[1] if a[1] == 1 else NO_NONE
        no_build_gcn_backward(p, g, rows, go, x, prm[0], dx, dprm[0], db, fin, o, a[4] == 1)
    elif code == LAYER_SAGE_CONV:
        var dbl = dprm[1] if a[1] == 1 else NO_NONE
        var wr = prm[2] if a[1] == 1 else prm[1]
        var dwr = dprm[2] if a[1] == 1 else dprm[1]
        no_build_sage_backward(p, g, rows, go, x, prm[0], wr, dx, dprm[0], dbl, dwr, fin, o)
    elif code == LAYER_GAT_CONV:
        var db = dprm[3] if a[3] == 1 else NO_NONE
        no_build_gat_backward(p, g, rows, go, x, prm[0], prm[1], prm[2], dx, dprm[0], dprm[1], dprm[2], db, fin,
                              a[1], o, a[2] == 1, f)
    elif code == LAYER_GIN_CONV:
        no_build_gin_backward(p, g, rows, go, x, prm[0], prm[1], prm[2], dx, dprm[0], dprm[1], dprm[2], dprm[3], fin,
                              o, a[1], f)
    elif code == LAYER_SPECTRAL_CONV2D:
        no_build_spectral2d_backward(p, go, x, prm[0], dx, dprm[0], rows, fin, o, a[5], cols, a[1], a[2])
    elif code == LAYER_SPECTRAL_CONV3D:
        no_build_spectral3d_backward(p, go, x, prm[0], dx, dprm[0], rows, fin, o, a[4], a[5], cols, a[1], a[2], a[3])
    else:
        no_build_spectral_backward(p, go, x, prm[0], dx, dprm[0], rows, fin, o, cols, a[1])


# ---------------------------------------------------------------- forward
def ngk_forward[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN,
    P: FP, Gr: FP, off: Int, h: Tensor, train: Bool, graph_addr: Int,
) raises -> Tensor:
    """Record layer i on the tape from h ((B,) + cur) (module note); `graph_addr` the call's NgkGraph (0: none)."""
    if not is_nn_graph_kind(code):
        raise Error("model: unknown graph layer code " + String(code))
    var a = _layer_words(xargs, i)
    var B = tape.rows(h) * tape.cols(h) // cur.count()
    var spectral = is_ngk_spectral(code)
    # rows: the graph's nodes (B = 1), or the spectral layer's batch; fin the in channels; cols the points of the last
    # axis; points the grid's (1 for a graph layer, whose sample has none)
    var rows = B if spectral else cur.d[0]
    var fin = cur.d[0] if spectral else cur.d[1]
    var cols = cur.d[cur.ndim - 1]
    var points = cur.count() // fin if spectral else 1
    if code == LAYER_SPECTRAL_CONV2D or code == LAYER_SPECTRAL_CONV3D:
        a[4] = cur.d[1] if code == LAYER_SPECTRAL_CONV3D else 1
        a[5] = cur.d[cur.ndim - 2]
    var o_ch = _out_channels(code, xargs, i)
    var out_count = rows * o_ch * points
    var p = NoProgram()
    var g = NoGraphIds(NO_NONE, NO_NONE, NO_NONE, NO_NONE, 0)
    var view_edges = 0
    var view_tgt = 0
    var view_src = 0
    var view_w = 0
    var cap = 0
    if not spectral:
        if B != 1:
            raise Error("model: " + _name(code) + " takes one graph a batch: give fit and predict one sample "
                        + "(1, nodes, channels), or batch_size=1")
        if graph_addr == 0:
            raise Error("model: " + _name(code) + " needs the graph: fit(..., graph=edge_index) and predict(..., "
                        + "graph=edge_index)")
        var gp = MutPointer[NgkGraph, MutUntrackedOrigin](unsafe_from_address=graph_addr)
        if gp[].given and gp[].n != rows:
            raise Error("model: " + _name(code) + ": the graph has " + String(gp[].n) + " nodes; the sample has "
                        + String(rows))
        var lf = _loops_fill(code, a)
        var k = _ngk_view(gp[], ex, lf[0], lf[1], _name(code))
        view_edges = gp[].v_edges[k]
        view_tgt = gp[].v_tgt[k]
        view_src = gp[].v_src[k]
        view_w = gp[].v_w[k]
        cap = gp[].v_cap[k]
        g = _graph_ids(p, rows, cap, view_edges, view_tgt, view_src, view_w)
    var X = tape.value_of(ex, h)
    var Y = tape.reserve(ex, out_count)
    var sizes = ngk_sizes(code, xargs, i, cur)
    var x_id = p.input(rows * fin * points, Int(X))
    var prm = List[Int]()
    var at = off
    for k in range(len(sizes)):  # driver-loop: over the layer's parameter tensors
        prm.append(p.input(sizes[k], Int(P.unsafe_offset(at))))
        at += sizes[k]
    var y_id = p.output(out_count, Int(Y))
    _build_forward(p, code, a, f, rows, fin, cols, g, x_id, prm, y_id)
    var made = List[Int]()
    _ = _ngk_run(ex, p, True, made)
    _free_all(ex, made)
    var sample: List[Int] = [rows, o_ch]
    if spectral:
        sample = [o_ch]
        for k in range(1, cur.ndim):  # small-loop(the grid's one to three axes)
            sample.append(cur.d[k])
    var shape = rn_with_batch(B, rn_shape(sample, "model"), "model")
    if not train:
        return tape.variable_nd(ex, Y, shape, False)
    var inputs: List[Tensor] = [h]
    at = off
    for k in range(len(sizes)):  # driver-loop: over the layer's parameter tensors
        inputs.append(tape.variable_into(ex, P.unsafe_offset(at), Gr.unsafe_offset(at), 1, sizes[k]))
        at += sizes[k]
    var saved = Args()
    saved.i0 = code
    saved.i1 = rows
    saved.i2 = fin
    saved.i3 = cap
    saved.i4 = a[0]
    saved.i5 = a[1]
    saved.i6 = a[2]
    saved.i7 = a[3]
    saved.i8 = a[4]
    saved.i9 = a[5]
    saved.i10 = cols
    saved.f0 = f
    if not spectral:
        saved.p0 = FP(unsafe_from_address=view_edges)
        saved.p1 = FP(unsafe_from_address=view_tgt)
        saved.p2 = FP(unsafe_from_address=view_src)
        saved.p3 = FP(unsafe_from_address=view_w)
    return tape.custom_nd(ex, inputs, Y, shape, NGK_TAG, saved)


# ---------------------------------------------------------------- backward
@fieldwise_init
struct NgkRules(BackwardRules, ImplicitlyCopyable, Movable):
    """The VJP of a recorded graph or spectral layer: the layer's `_backward` program (module note)."""

    def supports(self, tag: Int) -> Bool:
        return tag == NGK_TAG

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return True  # the programs accumulate into some destinations (SAGE's dx): zeros first, as the runners do

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag != NGK_TAG:
            raise Error("NgkRules: unknown tag " + String(tag))
        var code = saved.i0
        var n = saved.i1
        var fin = saved.i2
        var cap = saved.i3
        var width = saved.i10
        var a: List[Int] = [saved.i4, saved.i5, saved.i6, saved.i7, saved.i8, saved.i9]
        var spectral = is_ngk_spectral(code)
        var points = 1
        if code == LAYER_SPECTRAL_CONV1D:
            points = width
        elif spectral:
            points = a[4] * a[5] * width
        var o_ch = a[0]
        if code == LAYER_GAT_CONV:
            o_ch = a[0] * a[1] if a[2] == 1 else a[0]
        elif code == LAYER_GIN_CONV:
            o_ch = a[1]
        var p = NoProgram()
        var g = NoGraphIds(NO_NONE, NO_NONE, NO_NONE, NO_NONE, 0)
        if not spectral:
            g = _graph_ids(p, n, cap, Int(saved.p0), Int(saved.p1), Int(saved.p2), Int(saved.p3))
        var x_count = n * fin * points
        var go = p.input(n * o_ch * points, Int(upstream))
        var x = p.input(x_count, Int(inputs[0]))
        var dx = p.output(x_count, Int(gradients[0]))
        var prm = List[Int]()
        var dprm = List[Int]()
        for k in range(1, len(inputs)):  # driver-loop: over the layer's parameter tensors
            var count = rows[k] * cols[k]
            prm.append(p.input(count, Int(inputs[k])))
            dprm.append(p.output(count, Int(gradients[k])))
        _build_backward(p, code, a, saved.f0, n, fin, width, g, go, x, prm, dx, dprm)
        var made = List[Int]()
        _ = _ngk_run(ex, p, False, made)
        _free_all(ex, made)
