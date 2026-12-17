# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# MESSAGE PASSING WITH EDGE FEATURES AS SESSION OPERATIONS (lane gnn-edge-1, 2026-11-29).
#
# Session codes 300..309 (bindings/mojolearn/ops.py, the ops door; 303..309 reserved for this family), tested by
# OpsSession._op_run_tensors (autograd/ops_api.mojo) on its no-match path, after every other operation's test, so
# no existing operation pays a compare. Frontend codes are 1000 + the session code
# (autograd/autograd_ops_frontend_run.mojo), unpacked by bindings/autograd_ops_frontend_pyapi_door.mojo only
# where every older name has failed. A Program captures and replays them like every operation
# (autograd/program.mojo PROGRAM_MAX_CODE); dmpnn's last integer is its dropout counter, which a training replay
# advances from the captured one each step (autograd/program_replay_metadata.mojo, resolved once per fit).
#
# Each operation is a COMPOSITION of tape nodes that already exist (tape.linear, tape.add / subtract / scale, the
# activations, layer_norm, rankn_concat, rankn_matmul, dropout) and of the two edge nodes of autograd/gnn_rules.mojo
# (the gather by edge endpoint and the fixed-order aggregation into target nodes), so forward and backward are the
# tape's on every executor: the host column and every vendor run the same bodies in the same order. The edge
# indices are checked and their runs built ONCE per call (gnn_index), and every step of the call reads them; an
# index that is a session upload is checked and laid out once for the session (GnnIndexCache, lane devices-gaps-b),
# so a training loop over a fixed graph reads nothing back and rebuilds nothing at its steps. The
# model-structure loops below (message-passing steps, processor steps, FFN layers) are driver loops: each iteration
# records whole-tensor nodes; nothing loops over nodes, edges or values on the host.
#
#   300 nn_conv(x, src, dst, weight[, root_weight][, bias][, x_dst])
#       ints [aggr (0 sum, 1 mean, 2 max), has_root, has_bias, has_x_dst]
#       PyG NNConv / ECConv: y_i = aggr_{e: dst_e = i} x_{src_e} W_e (+ x_i root_weight) (+ bias); W_e the edge's
#       (in, out) matrix from `weight` (E, in, out) or (E, in * out): the output of any edge network the caller
#       composed from the edge features.
#   301 dmpnn(V, E, src, dst, [rev], batch, W_i, [b_i], W_h, [b_h], W_o, b_o, [V_d, W_d, b_d], [X_d],
#             (W_k, b_k) * n_ffn)
#       ints [depth, activation, aggregation (0 mean, 1 sum, 2 norm), atom_messages, undirected, has_rev, has_b_i,
#             has_b_h, num_molecules, n_ffn, ffn_activation, training, has_vd, has_xd, seed low 32, seed high 32,
#             counter]
#       floats [dropout, aggregation_norm]
#       Chemprop's directed-edge MPNN (chemprop v2 BondMessagePassing / AtomMessagePassing, the readout
#       aggregations and the feed-forward head), many molecules as one disjoint graph.
#   302 mesh_block(Xg, Xm, E_g2m, src_g2m, dst_g2m, E_mesh, src_mesh, dst_mesh, E_m2g, src_m2g, dst_m2g, weights...)
#       ints [activation, gnn_msg_steps (-1: from the weight count)], floats [eps]
#       GraphCast's encoder-processor-decoder: embedding MLPs, the grid-to-mesh interaction network, L mesh
#       interaction steps, the mesh-to-grid interaction network and the output MLP (L from the weight count).
from sequence.exec_trait import Exec
from autograd.tape import Tape, Tensor
from autograd.ops import RELU, SIGMOID, TANH
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_as_shape, rn_shape
from autograd.rankn_bmm import rankn_matmul
from autograd.rankn_layout import rankn_concat
from autograd.layers import layer_norm
from autograd.import_api import imp_unary
from autograd.import_ops import IMP_LEAKY_RELU, IMP_ELU, IMP_SILU, IMP_GELU_ERF
from checks.numerics import identical_div
from autograd.session_ops_rest import sor_batch_norm
from autograd.gnn_rules import (
    GnnIndex, GnnIndexCache, gnn_index, gnn_gather, gnn_segment, GNN_AGG_SUM, GNN_AGG_MEAN, GNN_AGG_MAX,
)

comptime OPS_GNN_NN_CONV = 300
comptime OPS_GNN_DMPNN = 301
comptime OPS_GNN_MESH_BLOCK = 302
comptime OPS_GNN_FIRST = 300
comptime OPS_GNN_LAST = 309

#: Activations (the door's words): chemprop's choices and GraphCast's swish.
comptime GNN_ACT_RELU = 0
comptime GNN_ACT_LEAKY_RELU = 1
comptime GNN_ACT_TANH = 2
comptime GNN_ACT_ELU = 3
comptime GNN_ACT_SELU = 4
comptime GNN_ACT_SILU = 5
comptime GNN_ACT_GELU = 6
comptime GNN_ACT_SIGMOID = 7
comptime GNN_ACT_LAST = 7

#: D-MPNN readouts (chemprop's MeanAggregation, SumAggregation, NormAggregation).
comptime GNN_READ_MEAN = 0
comptime GNN_READ_SUM = 1
comptime GNN_READ_NORM = 2

#: mesh_block's operand layout: 11 graph tensors, then per MLP six weights (W1, b1, W2, b2, ln_weight, ln_bias):
#: five embedders, three grid-to-mesh MLPs, two per processor step, two mesh-to-grid MLPs, then the output MLP's four.
comptime GNN_MESH_DATA = 11
comptime GNN_MESH_FIXED = 64

# torch.nn.SELU's constants
comptime _SELU_ALPHA = Float32(1.6732632423543772)
comptime _SELU_SCALE = Float32(1.0507009873554805)
# a dropout site's seed: the caller's seed plus site * this odd constant (wrapping), so the sites' masks differ
comptime _GNN_SITE_STEP = UInt64(0x5851F42D4C957F2D)


# ---------------------------------------------------------------- argument checks (metadata only)
def _gnn_kind(name: String, iw: List[Bool], k: Int, ids: Bool, role: String) raises:
    """Operand k must be an ids tensor (Session.ids) when `ids`, else a floating-point tensor."""
    if iw[k] != ids:
        if ids:
            raise Error("ValueError: ops: " + name + ": " + role + " must be an integer tensor made with Session.ids")
        raise Error("ValueError: ops: " + name + ": " + role + " must be a floating-point tensor")


def _gnn_matrix(mut tape: Tape, t: Tensor, name: String, role: String) raises -> Tuple[Int, Int]:
    var s = tape.shape_of(t)
    if s.ndim != 2:
        raise Error("ValueError: ops: " + name + ": " + role + " must be a 2-D tensor, got " + String(s.ndim)
                    + " dimensions")
    return (s.d[0], s.d[1])


def _gnn_shape2(mut tape: Tape, t: Tensor, rows: Int, cols: Int, name: String, role: String) raises:
    var rc = _gnn_matrix(tape, t, name, role)
    if rc[0] != rows or rc[1] != cols:
        raise Error("ValueError: ops: " + name + ": " + role + " must be (" + String(rows) + ", " + String(cols)
                    + "), got (" + String(rc[0]) + ", " + String(rc[1]) + ")")


def _gnn_count(mut tape: Tape, t: Tensor) raises -> Int:
    return tape.shape_of(t).count()


def _gnn_act_code(code: Int, what: String) raises -> Int:
    if code < 0 or code > GNN_ACT_LAST:
        raise Error("ValueError: ops: " + what + ": unknown activation code " + String(code))
    return code


# ---------------------------------------------------------------- shared pieces (tape compositions)
def _gnn_act[E: Exec](mut tape: Tape, mut ex: E, x: Tensor, act: Int) raises -> Tensor:
    """The activation `act` (GNN_ACT_*) of x, one elementwise node (SELU: ELU then one scale, torch's form)."""
    if act == GNN_ACT_RELU:
        return tape.relu(ex, x)
    if act == GNN_ACT_TANH:
        return tape.tanh(ex, x)
    if act == GNN_ACT_SIGMOID:
        return tape.sigmoid(ex, x)
    if act == GNN_ACT_LEAKY_RELU:
        return imp_unary(tape, ex, x, IMP_LEAKY_RELU, Float32(0.01))
    if act == GNN_ACT_ELU:
        return imp_unary(tape, ex, x, IMP_ELU, Float32(1.0))
    if act == GNN_ACT_SELU:
        return tape.scale(ex, imp_unary(tape, ex, x, IMP_ELU, _SELU_ALPHA), _SELU_SCALE)
    if act == GNN_ACT_SILU:
        return imp_unary(tape, ex, x, IMP_SILU)
    if act == GNN_ACT_GELU:
        return imp_unary(tape, ex, x, IMP_GELU_ERF)
    raise Error("ValueError: ops: unknown activation code " + String(act))


def _gnn_dense[E: Exec](
    mut tape: Tape, mut ex: E, x: Tensor, w: Tensor, b: Optional[Tensor], act: Int, apply_act: Bool,
) raises -> Tensor:
    """x @ w (+ b), then the activation when `apply_act`: fused into the dense node for relu, sigmoid and tanh
    (one launch), a separate elementwise node otherwise."""
    if not apply_act:
        return tape.linear(ex, x, w, b, 0)
    if act == GNN_ACT_RELU:
        return tape.linear(ex, x, w, b, RELU)
    if act == GNN_ACT_TANH:
        return tape.linear(ex, x, w, b, TANH)
    if act == GNN_ACT_SIGMOID:
        return tape.linear(ex, x, w, b, SIGMOID)
    return _gnn_act(tape, ex, tape.linear(ex, x, w, b, 0), act)


def _gnn_cat2[E: Exec](mut tape: Tape, mut ex: E, a: Tensor, b: Tensor) raises -> Tensor:
    var parts = List[Tensor]()
    parts.append(a)
    parts.append(b)
    return rankn_concat(tape, ex, parts, 1)


def _gnn_cat3[E: Exec](mut tape: Tape, mut ex: E, a: Tensor, b: Tensor, c: Tensor) raises -> Tensor:
    var parts = List[Tensor]()
    parts.append(a)
    parts.append(b)
    parts.append(c)
    return rankn_concat(tape, ex, parts, 1)


def _gnn_any_grad(mut tape: Tape, x: List[Tensor]) raises -> Bool:
    if not tape.is_recording():
        return False
    for k in range(len(x)):  # driver-loop: over the operation's operand tensors (model structure), metadata only
        if tape.requires_grad(x[k]):
            return True
    return False


# ---------------------------------------------------------------- 300 nn_conv
def gnn_nn_conv[E: Exec](
    mut tape: Tape, mut ex: E, x: List[Tensor], iw: List[Bool], ints: List[Int],
    mut cache: GnnIndexCache, keys: List[Int],
) raises -> Tensor:
    """PyG NNConv on the tape: operands [x (N, in), src (E), dst (E), weight (E, in, out) or (E, in * out),
    [root_weight (in_dst, out)], [bias (1, out)], [x_dst (N_dst, in_dst)]], ints [aggr, has_root, has_bias,
    has_x_dst]; an (N, out) tensor, or (N_dst, out) for a bipartite pair (PyG's (x_src, x_dst)): the messages
    gather x by src, aggregate into the x_dst rows, and the root term reads x_dst."""
    var name = String("nn_conv")
    if len(ints) != 4:
        raise Error("ValueError: ops: nn_conv takes four integers (aggr, has_root, has_bias, has_x_dst)")
    var aggr = ints[0]
    if aggr != GNN_AGG_SUM and aggr != GNN_AGG_MEAN and aggr != GNN_AGG_MAX:
        raise Error("ValueError: ops: nn_conv: aggr must be 'add', 'sum', 'mean' or 'max'")
    var has_root = ints[1] != 0
    var has_bias = ints[2] != 0
    var has_xd = ints[3] != 0
    var want = 4 + (1 if has_root else 0) + (1 if has_bias else 0) + (1 if has_xd else 0)
    if len(x) != want:
        raise Error("ValueError: ops: nn_conv takes " + String(want) + " tensors, got " + String(len(x)))
    _gnn_kind(name, iw, 0, False, "x")
    _gnn_kind(name, iw, 1, True, "src")
    _gnn_kind(name, iw, 2, True, "dst")
    _gnn_kind(name, iw, 3, False, "weight")
    var nf = _gnn_matrix(tape, x[0], name, "x")
    var N = nf[0]
    var fin = nf[1]
    var n_edges = _gnn_count(tape, x[1])
    if _gnn_count(tape, x[2]) != n_edges:
        raise Error("ValueError: ops: nn_conv: src and dst must hold one id per edge (" + String(n_edges) + " and "
                    + String(_gnn_count(tape, x[2])) + ")")
    var ws = tape.shape_of(x[3])
    var fout = 0
    if ws.ndim == 3 and ws.d[0] == n_edges and ws.d[1] == fin:
        fout = ws.d[2]
    elif ws.ndim == 2 and ws.d[0] == n_edges and ws.d[1] % fin == 0:
        fout = ws.d[1] // fin
    else:
        raise Error("ValueError: ops: nn_conv: weight must be (num_edges, in_channels, out_channels) or "
                    + "(num_edges, in_channels * out_channels) with num_edges " + String(n_edges)
                    + " and in_channels " + String(fin))
    # the target nodes: x itself, or the bipartite pair's x_dst (the last operand)
    var k_root = 4
    var k_bias = 4 + (1 if has_root else 0)
    var k_xd = len(x) - 1
    var n_dst = N
    var fin_dst = fin
    if has_xd:
        _gnn_kind(name, iw, k_xd, False, "x_dst")
        var xd = _gnn_matrix(tape, x[k_xd], name, "x_dst")
        n_dst = xd[0]
        fin_dst = xd[1]
    if has_root:
        _gnn_kind(name, iw, k_root, False, "root_weight")
        _gnn_shape2(tape, x[k_root], fin_dst, fout, name, "root_weight")
    if has_bias:
        _gnn_kind(name, iw, k_bias, False, "bias")
        _gnn_shape2(tape, x[k_bias], 1, fout, name, "bias")
    # the indices: the source runs only for x's gradient, the target runs for the aggregation
    var grad_x = tape.is_recording() and tape.requires_grad(x[0])
    var src = gnn_index(tape, ex, tape.value_of(ex, x[1]), n_edges, N, grad_x, "nn_conv", "src id", cache, keys[1])
    var dst = gnn_index(tape, ex, tape.value_of(ex, x[2]), n_edges, n_dst, True, "nn_conv", "dst id", cache, keys[2])
    var xj = gnn_gather(tape, ex, x[0], src)
    var d3: List[Int] = [n_edges, 1, fin]
    var w3: List[Int] = [n_edges, fin, fout]
    var msg = rankn_matmul(tape, ex, rn_as_shape(tape, ex, xj, rn_shape(d3, name)),
                           rn_as_shape(tape, ex, x[3], rn_shape(w3, name)))
    var y = gnn_segment(tape, ex, rn_as_shape(tape, ex, msg, ShapeN.matrix(n_edges, fout)), dst, aggr)
    if has_root:
        var bias = Optional[Tensor](x[k_bias]) if has_bias else Optional[Tensor](None)
        y = tape.add(ex, y, tape.linear(ex, x[k_xd] if has_xd else x[0], x[k_root], bias, 0))
    elif has_bias:
        y = tape.add(ex, y, x[k_bias])
    return y


# ---------------------------------------------------------------- 301 dmpnn
def _gnn_dropout[E: Exec](
    mut tape: Tape, mut ex: E, x: Tensor, p: Float32, training: Bool, seed: UInt64, site: Int, counter: Int,
) raises -> Tensor:
    """torch.nn.Dropout in training mode (p > 0), the identity otherwise; each site its own seed."""
    if not training or not (p > Float32(0)):
        return x
    return tape.dropout(ex, x, p, seed + UInt64(site) * _GNN_SITE_STEP, counter)


def gnn_dmpnn[E: Exec](
    mut tape: Tape, mut ex: E, x: List[Tensor], iw: List[Bool], ints: List[Int], fs: List[Float32],
    mut cache: GnnIndexCache, keys: List[Int],
) raises -> Tensor:
    """Chemprop's D-MPNN over a batch of molecules as one disjoint graph; the layout is this file's header. Returns
    the (num_molecules, hidden) fingerprints, or with a feed-forward head its (num_molecules, outputs) predictions.

    Bond messages (chemprop v2 BondMessagePassing): H0 = W_i [V[src], E]; H = act(H0); for depth - 1 steps
    (undirected: H = (H + H[rev]) / 2) M = S[src] - H[rev] with S = the sum of H into each bond's target atom,
    H = dropout(act(H0 + W_h M)). Atom messages (AtomMessagePassing): H0 = W_i V[src], M = S'[src] with S' the sum
    of [H, E] into each target atom, the same update. Then M_v = the sum of H into each atom, H_v =
    dropout(act(W_o [V, M_v])), the readout of each molecule's atoms (mean, sum, or sum / aggregation_norm) and the
    head: Linear, then (act, dropout, Linear) for each further layer (chemprop v2's MLP). Every sum is the fixed-order
    aggregation of autograd/gnn_rules.mojo. With atom descriptors V_d (chemprop v2's d_vd): H_v =
    dropout(W_d [H_v, V_d] + b_d) after the output layer; with molecule descriptors X_d: the fingerprint is
    [readout, X_d] before the head (chemprop v2 MPNN.fingerprint). With batch_norm (ints[17], chemprop v2
    MPNN(batch_norm=True)): the readout batch-normalized over the molecules (torch.nn.BatchNorm1d of the
    fingerprint width: weight, bias and the running statistics the last four operands, momentum and eps the floats
    3 and 4; training uses the batch's statistics and updates the running ones in place) before X_d is joined."""
    var name = String("dmpnn")
    var has_bn = len(ints) == 18 and ints[17] != 0
    if not ((len(ints) == 17 or len(ints) == 18) and len(fs) == (5 if has_bn else 3)):
        raise Error("ValueError: ops: dmpnn takes 18 integers and 3 floats (5 with batch_norm)")
    var depth = ints[0]
    var act = _gnn_act_code(ints[1], name)
    var readout = ints[2]
    var atom_messages = ints[3] != 0
    var undirected = ints[4] != 0
    var has_rev = ints[5] != 0
    var has_b_i = ints[6] != 0
    var has_b_h = ints[7] != 0
    var B = ints[8]
    var n_ffn = ints[9]
    var ffn_act = _gnn_act_code(ints[10], name)
    var training = ints[11] != 0
    var has_vd = ints[12] != 0
    var has_xd = ints[13] != 0
    var lo = ints[14]
    var hi = ints[15]
    var counter = ints[16]
    var p = fs[0]
    var norm = fs[1]
    # the head's own dropout: chemprop v2 MLP.build(..., dropout) of the predictor
    # (chemprop/nn/predictors.py:115, chemprop/nn/ffn.py:45-56), separate from the message passing's
    # (chemprop/nn/message_passing/base.py:62); the door passes `dropout` when ffn_dropout is None
    var p_ffn = fs[2]
    if not (p_ffn >= Float32(0) and p_ffn < Float32(1)):
        raise Error("ValueError: ops: dmpnn: ffn_dropout must be in [0, 1)")
    if depth < 1:
        raise Error("ValueError: ops: dmpnn: depth must be at least 1, got " + String(depth))
    if readout != GNN_READ_MEAN and readout != GNN_READ_SUM and readout != GNN_READ_NORM:
        raise Error("ValueError: ops: dmpnn: aggregation must be 'mean', 'sum' or 'norm'")
    if B < 1:
        raise Error("ValueError: ops: dmpnn: num_molecules must be a positive integer, got " + String(B))
    if n_ffn < 0:
        raise Error("ValueError: ops: dmpnn: the head's layer count must be >= 0")
    if not (p >= Float32(0) and p < Float32(1)):
        raise Error("ValueError: ops: dmpnn: dropout must be in [0, 1)")
    if readout == GNN_READ_NORM and not (norm > Float32(0)):
        raise Error("ValueError: ops: dmpnn: aggregation_norm must be positive")
    if lo < 0 or hi < 0 or lo > 0xFFFFFFFF or hi > 0xFFFFFFFF:
        raise Error("ValueError: ops: dmpnn: the seed words must be 32-bit non-negative values")
    if counter < 0 or counter > 0xFFFFFFFF:
        raise Error("ValueError: ops: dmpnn: counter must be in [0, 2^32)")
    var need_rev = (not atom_messages) or undirected
    if need_rev and not has_rev:
        raise Error("ValueError: ops: dmpnn: rev (each bond's reverse bond) is required for bond messages and for "
                    + "undirected=True")
    # V, E, src, dst, batch, W_i, W_h, W_o, b_o, the optional rev, b_i and b_h, V_d W_d b_d, X_d, two per head layer
    var want = (9 + (1 if has_rev else 0) + (1 if has_b_i else 0) + (1 if has_b_h else 0) + (3 if has_vd else 0)
                + (1 if has_xd else 0) + 2 * n_ffn + (4 if has_bn else 0))
    if len(x) != want:
        raise Error("ValueError: ops: dmpnn takes " + String(want) + " tensors here, got " + String(len(x)))
    # operands
    _gnn_kind(name, iw, 0, False, "atom_features")
    _gnn_kind(name, iw, 1, False, "bond_features")
    _gnn_kind(name, iw, 2, True, "src")
    _gnn_kind(name, iw, 3, True, "dst")
    var k = 4
    var k_rev = -1
    if has_rev:
        _gnn_kind(name, iw, k, True, "rev")
        k_rev = k
        k += 1
    _gnn_kind(name, iw, k, True, "batch")
    var k_batch = k
    k += 1
    for j in range(k, want):  # driver-loop: over the weight operands (model structure), metadata only
        _gnn_kind(name, iw, j, False, "every weight")
    var va = _gnn_matrix(tape, x[0], name, "atom_features")
    var eb = _gnn_matrix(tape, x[1], name, "bond_features")
    var Na = va[0]
    var Fa = va[1]
    var Nb = eb[0]
    var Fb = eb[1]
    if _gnn_count(tape, x[2]) != Nb or _gnn_count(tape, x[3]) != Nb:
        raise Error("ValueError: ops: dmpnn: src and dst must hold one id per bond (" + String(Nb) + " bonds)")
    if has_rev and _gnn_count(tape, x[k_rev]) != Nb:
        raise Error("ValueError: ops: dmpnn: rev must hold one id per bond (" + String(Nb) + " bonds)")
    if _gnn_count(tape, x[k_batch]) != Na:
        raise Error("ValueError: ops: dmpnn: batch must hold one molecule id per atom (" + String(Na) + " atoms)")
    var W_i = x[k]
    k += 1
    var b_i = Optional[Tensor](None)
    if has_b_i:
        b_i = Optional[Tensor](x[k])
        k += 1
    var W_h = x[k]
    k += 1
    var b_h = Optional[Tensor](None)
    if has_b_h:
        b_h = Optional[Tensor](x[k])
        k += 1
    var W_o = x[k]
    var b_o = x[k + 1]
    k += 2
    var k_vd = -1
    if has_vd:
        k_vd = k
        k += 3
    var k_xd = -1
    if has_xd:
        k_xd = k
        k += 1
    var k_ffn = k
    var wi = _gnn_matrix(tape, W_i, name, "W_i")
    var h = wi[1]
    _gnn_shape2(tape, W_i, (Fa if atom_messages else Fa + Fb), h, name, "W_i")
    _gnn_shape2(tape, W_h, (h + Fb if atom_messages else h), h, name, "W_h")
    _gnn_shape2(tape, W_o, Fa + h, h, name, "W_o")
    _gnn_shape2(tape, b_o, 1, h, name, "b_o")
    if has_b_i:
        _gnn_shape2(tape, b_i.value(), 1, h, name, "b_i")
    if has_b_h:
        _gnn_shape2(tape, b_h.value(), 1, h, name, "b_h")
    var width = h
    if has_vd:
        var vd = _gnn_matrix(tape, x[k_vd], name, "V_d")
        if vd[0] != Na:
            raise Error("ValueError: ops: dmpnn: V_d must hold one row per atom (" + String(Na) + " atoms)")
        width = h + vd[1]
        _gnn_shape2(tape, x[k_vd + 1], width, width, name, "W_d")
        _gnn_shape2(tape, x[k_vd + 2], 1, width, name, "b_d")
    if has_xd:
        var xd = _gnn_matrix(tape, x[k_xd], name, "X_d")
        if xd[0] != B:
            raise Error("ValueError: ops: dmpnn: X_d must hold one row per molecule (" + String(B) + " molecules)")
        width += xd[1]
    for j in range(n_ffn):  # driver-loop: over the head's layers (model structure), metadata only
        var wk = _gnn_matrix(tape, x[k_ffn + 2 * j], name, "a head weight")
        if wk[0] != width:
            raise Error("ValueError: ops: dmpnn: head layer " + String(j) + " must take " + String(width)
                        + " inputs, got " + String(wk[0]))
        width = wk[1]
        _gnn_shape2(tape, x[k_ffn + 2 * j + 1], 1, width, name, "a head bias")
    # the indices, each checked and its runs built once for every step
    var grad = _gnn_any_grad(tape, x)
    var src = gnn_index(tape, ex, tape.value_of(ex, x[2]), Nb, Na, grad, name, "src id", cache, keys[2])
    var dst = gnn_index(tape, ex, tape.value_of(ex, x[3]), Nb, Na, True, name, "dst id", cache, keys[3])
    var rev = GnnIndex(src.ids, Nb, Nb, 0, src.run_begin, src.perm, False)
    if has_rev:
        rev = gnn_index(tape, ex, tape.value_of(ex, x[k_rev]), Nb, Nb, grad and need_rev, name, "rev id", cache, keys[k_rev])
    var mol = gnn_index(tape, ex, tape.value_of(ex, x[k_batch]), Na, B, True, name, "batch id", cache, keys[k_batch])
    var seed = (UInt64(hi) << 32) | UInt64(lo)
    var site = 0
    # initialize
    var vs = gnn_gather(tape, ex, x[0], src)
    var H0: Tensor
    if atom_messages:
        H0 = tape.linear(ex, vs, W_i, b_i, 0)
    else:
        H0 = tape.linear(ex, _gnn_cat2(tape, ex, vs, x[1]), W_i, b_i, 0)
    var H = _gnn_act(tape, ex, H0, act)
    # message passing
    for _ in range(1, depth):  # driver-loop: over message-passing steps (model structure)
        if undirected:
            H = tape.scale(ex, tape.add(ex, H, gnn_gather(tape, ex, H, rev)), Float32(0.5))
        var M: Tensor
        if atom_messages:
            M = gnn_gather(tape, ex, gnn_segment(tape, ex, _gnn_cat2(tape, ex, H, x[1]), dst, GNN_AGG_SUM), src)
        else:
            M = tape.subtract(ex, gnn_gather(tape, ex, gnn_segment(tape, ex, H, dst, GNN_AGG_SUM), src),
                              gnn_gather(tape, ex, H, rev))
        H = _gnn_act(tape, ex, tape.add(ex, H0, tape.linear(ex, M, W_h, b_h, 0)), act)
        H = _gnn_dropout(tape, ex, H, p, training, seed, site, counter)
        site += 1
    # finalize: the atoms' sums, the output layer, the readout
    var Mv = gnn_segment(tape, ex, H, dst, GNN_AGG_SUM)
    var Hv = _gnn_dense(tape, ex, _gnn_cat2(tape, ex, x[0], Mv), W_o, Optional[Tensor](b_o), act, True)
    Hv = _gnn_dropout(tape, ex, Hv, p, training, seed, site, counter)
    site += 1
    if has_vd:
        Hv = tape.linear(ex, _gnn_cat2(tape, ex, Hv, x[k_vd]), x[k_vd + 1], Optional[Tensor](x[k_vd + 2]), 0)
        Hv = _gnn_dropout(tape, ex, Hv, p, training, seed, site, counter)
        site += 1
    var fp: Tensor
    if readout == GNN_READ_MEAN:
        fp = gnn_segment(tape, ex, Hv, mol, GNN_AGG_MEAN)
    else:
        fp = gnn_segment(tape, ex, Hv, mol, GNN_AGG_SUM)
        if readout == GNN_READ_NORM:
            fp = tape.scale(ex, fp, identical_div(Float32(1), norm))
    if has_bn:
        # chemprop's MPNN.bn: BatchNorm1d over the fingerprints (molecules the batch, the width the channels),
        # Session.batch_norm's body (the same records, the running statistics updated in place when training)
        var k_bn = k_ffn + 2 * n_ffn
        if not (fs[3] >= Float32(0) and fs[3] <= Float32(1)) or not (fs[4] > Float32(0)):
            raise Error("ValueError: ops: dmpnn: bn_momentum must be in [0, 1] and bn_eps positive")
        fp = sor_batch_norm(tape, ex, fp, Optional[Tensor](x[k_bn + 2]), Optional[Tensor](x[k_bn + 3]),
                            Optional[Tensor](x[k_bn]), Optional[Tensor](x[k_bn + 1]), training, fs[3], fs[4])
    if has_xd:
        fp = _gnn_cat2(tape, ex, fp, x[k_xd])
    # the feed-forward head
    for j in range(n_ffn):  # driver-loop: over the head's layers (model structure)
        if j > 0:
            fp = _gnn_dropout(tape, ex, _gnn_act(tape, ex, fp, ffn_act), p_ffn, training, seed, site, counter)
            site += 1
        fp = tape.linear(ex, fp, x[k_ffn + 2 * j], Optional[Tensor](x[k_ffn + 2 * j + 1]), 0)
    return fp


# ---------------------------------------------------------------- 302 mesh_block
def _gnn_mlp[E: Exec](
    mut tape: Tape, mut ex: E, h: Tensor, x: List[Tensor], at: Int, act: Int, eps: Float32, norm: Bool,
) raises -> Tensor:
    """GraphCast's MLP: Linear (x[at], x[at + 1]), the activation, Linear (x[at + 2], x[at + 3]), and with `norm`
    LayerNorm (x[at + 4], x[at + 5])."""
    var z = _gnn_dense(tape, ex, h, x[at], Optional[Tensor](x[at + 1]), act, True)
    z = tape.linear(ex, z, x[at + 2], Optional[Tensor](x[at + 3]), 0)
    if norm:
        z = layer_norm(tape, ex, z, x[at + 4], x[at + 5], eps)
    return z


def _gnn_interaction[E: Exec](
    mut tape: Tape, mut ex: E, e: Tensor, vs: Tensor, vd: Tensor, src: GnnIndex, dst: GnnIndex,
    x: List[Tensor], at_edge: Int, at_node: Int, act: Int, eps: Float32, keep_edges: Bool,
) raises -> Tuple[Tensor, Tensor]:
    """One interaction network step with residuals (GraphCast's DeepTypedGraphNet step): e' = MLP([e, vs[src],
    vd[dst]]), a = the sum of e' into each target node, vd' = MLP([vd, a]); returns (e + e', vd + vd'). Without
    `keep_edges` the edges' residual is not formed (no later step reads it) and e is returned."""
    var e_new = _gnn_mlp(tape, ex, _gnn_cat3(tape, ex, e, gnn_gather(tape, ex, vs, src), gnn_gather(tape, ex, vd, dst)),
                         x, at_edge, act, eps, True)
    var agg = gnn_segment(tape, ex, e_new, dst, GNN_AGG_SUM)
    var v_new = _gnn_mlp(tape, ex, _gnn_cat2(tape, ex, vd, agg), x, at_node, act, eps, True)
    var v_out = tape.add(ex, vd, v_new)
    if keep_edges:
        return (tape.add(ex, e, e_new), v_out)
    return (e, v_out)


def gnn_mesh_block[E: Exec](
    mut tape: Tape, mut ex: E, x: List[Tensor], iw: List[Bool], ints: List[Int], fs: List[Float32],
    mut cache: GnnIndexCache, keys: List[Int],
) raises -> Tensor:
    """GraphCast's encoder-processor-decoder on the tape; the layout is this file's header and GNN_MESH_*. Returns
    the (num_grid_nodes, outputs) grid predictions."""
    var name = String("mesh_block")
    if len(ints) != 2 or len(fs) != 1:
        raise Error("ValueError: ops: mesh_block takes two integers (activation, gnn_msg_steps) and one float (eps)")
    var act = _gnn_act_code(ints[0], name)
    var eps = fs[0]
    if not (eps > Float32(0)):
        raise Error("ValueError: ops: mesh_block: eps must be positive")
    var n = len(x)
    var rest = n - GNN_MESH_DATA - GNN_MESH_FIXED
    if rest < 12 or rest % 12 != 0:
        raise Error("ValueError: ops: mesh_block: weights must hold 64 + 12 * processor_steps tensors with "
                    + "processor_steps >= 1, got " + String(n - GNN_MESH_DATA))
    var steps = rest // 12
    if ints[1] != -1 and ints[1] != steps:
        raise Error("ValueError: ops: mesh_block: gnn_msg_steps is " + String(ints[1]) + " but the weights hold "
                    + String(steps) + " processor steps")
    _gnn_kind(name, iw, 0, False, "grid_nodes")
    _gnn_kind(name, iw, 1, False, "mesh_nodes")
    for s in range(3):  # driver-loop: over the three edge sets (model structure), metadata only
        _gnn_kind(name, iw, 2 + 3 * s, False, "edge features")
        _gnn_kind(name, iw, 3 + 3 * s, True, "src")
        _gnn_kind(name, iw, 4 + 3 * s, True, "dst")
    for j in range(GNN_MESH_DATA, n):  # driver-loop: over the weight operands (model structure), metadata only
        _gnn_kind(name, iw, j, False, "every weight")
    var g = _gnn_matrix(tape, x[0], name, "grid_nodes")
    var m = _gnn_matrix(tape, x[1], name, "mesh_nodes")
    var Ng = g[0]
    var Nm = m[0]
    var e1 = _gnn_matrix(tape, x[2], name, "grid2mesh edge features")
    var e2 = _gnn_matrix(tape, x[5], name, "mesh edge features")
    var e3 = _gnn_matrix(tape, x[8], name, "mesh2grid edge features")
    if _gnn_count(tape, x[3]) != e1[0] or _gnn_count(tape, x[4]) != e1[0]:
        raise Error("ValueError: ops: mesh_block: grid2mesh src and dst must hold one id per edge")
    if _gnn_count(tape, x[6]) != e2[0] or _gnn_count(tape, x[7]) != e2[0]:
        raise Error("ValueError: ops: mesh_block: mesh src and dst must hold one id per edge")
    if _gnn_count(tape, x[9]) != e3[0] or _gnn_count(tape, x[10]) != e3[0]:
        raise Error("ValueError: ops: mesh_block: mesh2grid src and dst must hold one id per edge")
    # the weights' shapes chain (each MLP: (in, hidden), (1, hidden), (hidden, out), (1, out), LayerNorm (1, out)):
    # the dense nodes refuse a mismatched product themselves; the layer norms check their (1, width) operands.
    var grad = _gnn_any_grad(tape, x)
    var g2m_src = gnn_index(tape, ex, tape.value_of(ex, x[3]), e1[0], Ng, grad, name, "grid2mesh src id", cache, keys[3])
    var g2m_dst = gnn_index(tape, ex, tape.value_of(ex, x[4]), e1[0], Nm, True, name, "grid2mesh dst id", cache, keys[4])
    var mesh_src = gnn_index(tape, ex, tape.value_of(ex, x[6]), e2[0], Nm, grad, name, "mesh src id", cache, keys[6])
    var mesh_dst = gnn_index(tape, ex, tape.value_of(ex, x[7]), e2[0], Nm, True, name, "mesh dst id", cache, keys[7])
    var m2g_src = gnn_index(tape, ex, tape.value_of(ex, x[9]), e3[0], Nm, grad, name, "mesh2grid src id", cache, keys[9])
    var m2g_dst = gnn_index(tape, ex, tape.value_of(ex, x[10]), e3[0], Ng, True, name, "mesh2grid dst id", cache, keys[10])
    var w = GNN_MESH_DATA
    # the embedders
    var vg = _gnn_mlp(tape, ex, x[0], x, w, act, eps, True)
    var vm = _gnn_mlp(tape, ex, x[1], x, w + 6, act, eps, True)
    var eg2m = _gnn_mlp(tape, ex, x[2], x, w + 12, act, eps, True)
    var emesh = _gnn_mlp(tape, ex, x[5], x, w + 18, act, eps, True)
    var em2g = _gnn_mlp(tape, ex, x[8], x, w + 24, act, eps, True)
    # the encoder: grid to mesh, then the grid nodes' own update
    var enc = _gnn_interaction(tape, ex, eg2m, vg, vm, g2m_src, g2m_dst, x, w + 30, w + 36, act, eps, False)
    vm = enc[1]
    vg = tape.add(ex, vg, _gnn_mlp(tape, ex, vg, x, w + 42, act, eps, True))
    # the processor
    var at = w + 48
    for s in range(steps):  # driver-loop: over processor steps (model structure)
        var step = _gnn_interaction(tape, ex, emesh, vm, vm, mesh_src, mesh_dst, x, at, at + 6, act, eps,
                                    s + 1 < steps)
        emesh = step[0]
        vm = step[1]
        at += 12
    # the decoder: mesh to grid, then the output MLP (no LayerNorm)
    var dec = _gnn_interaction(tape, ex, em2g, vm, vg, m2g_src, m2g_dst, x, at, at + 6, act, eps, False)
    at += 12
    return _gnn_mlp(tape, ex, dec[1], x, at, act, eps, False)


# ---------------------------------------------------------------- the session entry
def gnn_session_op[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, x: List[Tensor], iw: List[Bool], ints: List[Int], fs: List[Float32],
    mut cache: GnnIndexCache, keys: List[Int],
) raises -> Tensor:
    """Record session operation `code` (300..302) on the tape; `iw[k]` says whether operand k is an ids tensor and
    `keys[k]` its `GnnIndexCache` key (0: not kept; OpsSession._gnn_op passes a session-owned upload's address)."""
    if len(keys) != len(x):
        raise Error("gnn: one index key per operand (internal)")
    if code == OPS_GNN_NN_CONV:
        if len(fs) != 0:
            raise Error("ValueError: ops: nn_conv takes no floats")
        return gnn_nn_conv(tape, ex, x, iw, ints, cache, keys)
    if code == OPS_GNN_DMPNN:
        return gnn_dmpnn(tape, ex, x, iw, ints, fs, cache, keys)
    if code == OPS_GNN_MESH_BLOCK:
        return gnn_mesh_block(tape, ex, x, iw, ints, fs, cache, keys)
    raise Error("ops: unknown operation code " + String(code))


def gnn_session_op[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, x: List[Tensor], iw: List[Bool], ints: List[Int], fs: List[Float32],
) raises -> Tensor:
    """`gnn_session_op` with nothing kept: every index is checked and laid out for this call alone (the native
    checks' entry; a session passes its cache)."""
    var cache = GnnIndexCache()
    var keys = List[Int](length=len(x), fill=0)
    return gnn_session_op(tape, ex, code, x, iw, ints, fs, cache, keys)
