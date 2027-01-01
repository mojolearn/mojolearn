# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The arithmetic of the neural-operator family (`mojolearn.neuralops`, lane nf-neural-ops, 2026-12-01), written
ONCE and called by the device kernel (neuralops/device/no_device.mojo) and the host column
(neuralops/host/no_host.mojo), so the two write the same words (AGENTS.md "One body per operation"). No GPU import:
the host binding compiles this file.

THE PROGRAM. Every public operation (a graph convolution's forward or backward, the message-passing network, the
spectral convolution, DeepONet) is a short list of STEPS over float32 buffers (neuralops/no_plan.mojo builds it once
per call, on the host, before RUN). A step is one primitive below, run over its element count: element i of a step
reads only buffers an EARLIER step wrote, and writes only its own output words, so the order in which a column
visits the elements of one step never changes a word. `no_step_point` is the one dispatch both columns call: the
device launches it once per step over every element (one thread per element), the host splits the elements of a
step across its cores in fixed chunks. The FFT passes of the spectral convolution are the FFT family's
(x_fft/host/fft_host.mojo, x_fft/device/fft_device.mojo), called by the two runners between steps.

THE ELEMENTS. Matrices are float32 C-order: a (rows, cols) buffer holds element (r, c) at r * cols + c. A graph is
an edge list (src, dst) in PyTorch Geometric's flow source_to_target (the message of edge e goes from src[e] to
dst[e]) and two CSR views of it, made by neuralops/no_plan.mojo from the edge list once per call (integer work):
  q = [rowptr (rows + 1) | col (nnz) | eid (nnz)]
  the TARGET view: row i holds the edges whose dst is i, col = src; the SOURCE view: row j holds the edges whose
  src is j, col = dst. Within a row the edges are in ascending (col, edge id) order. eid maps a CSR slot to the edge
  id that indexes every per-edge buffer (edge weights, attention scores, messages).

THE HAZARD ROWS OF THIS FAMILY (docs/families/neuralops.md has the table):
  1. Every product that feeds a sum is the pinned multiply (`identical_mul`: no fused multiply-add on any vendor or
     on the host), and every sum and product is flushed (`ftz`).
  2. EVERY REDUCTION HAS ONE SHAPE, `NoFold` (neuralops/no_fold.mojo): the pinned GEMM contract's fold, by the
     contract's own helpers (leaves of contract_leaf_size(k) terms, one ordered chain for k <= 128, the balanced
     tree above); a channel dot is the contract's multiply-add chain, so a linear step is the pinned GEMM's cell
     bit for bit. The shape depends only on the term count. The graph row folds are the bodies x_cnn's GCNConv and
     SAGEConv share (neuralops/no_graph_fold.mojo). The term order of each reduction is stated at its body: a channel dot runs k = 0, 1, ..; a graph row
     runs its CSR slots in order (ascending neighbour, then edge id); a column sum runs r = 0, 1, ...
  3. Decisions made on floating words: ReLU's branch (y > 0 keeps the gradient; 0 passes nothing), the leaky ReLU
     of the attention scores (s > 0 is the identity branch; the backward reads the stored score: for a slope >= 0,
     s > 0 exactly when the pre-activation is > 0); the attention softmax's maximum (the first maximum in CSR
     order, core/lse_line.mojo; its sum is that body's 32 slots, not the contract's fold); GCN's degree (deg > 0
     takes 1 / sqrt(deg), any other degree 0, as PyG's masked inf); the mean of an empty neighbourhood (0); the spectral truncation (an integer
     test on the mode index).
  4. exp, rsqrt, sigmoid, tanh and division are the portable correctly-rounded forms (`identical_exp`,
     `identical_rsqrt`, `identical_sigmoid`, `identical_tanh`, `identical_div`), never a vendor's.
"""
from checks.numerics import ftz, identical_mul, identical_div, identical_tanh
from core.lse_line import lse_softmax_gathered
from neuralops.no_fold import NoFold
from neuralops.no_graph_fold import graph_row_fold, graph_mean, gcn_dis, gcn_norm_value, GF_SUM, GF_COEF, GF_EDGE
from neuralops.no_graph_build import (
    g_prep_point, g_perm_init_point, g_bitonic_point, g_rowptr_point, g_fill_point, g_weight_point, m_edges_point,
    m_molcsr_point, m_molof_point,
)
from neuralops.no_cells import (
    edge_matvec_point, edge_matvec_t_point, edge_outer_point, gru_gate_point, gru_gate_back_point, gru_dgh_point,
    lstm_gate_point, lstm_dc_point, lstm_gate_back_point, gate_mul_point, node_dot_point, mol_softmax_point,
    mol_softmax_back_point, node_scale_gather_point,
)
from pde.neuralops_spectral import (
    no_r2c_point, no_c2r_point, no_spec_mul_point, no_spec_grad_point, no_spec_dx_point, no_spec_dw_point,
    no_spec2_mul_point, no_spec2_grad_point, no_spec2_dx_point, no_spec2_dw_point,
)
from chem.neuralops_features import no_atom_feature_point, no_bond_feature_point, NO_ATOM_FEATURES, NO_BOND_FEATURES

#: One float32 word of a buffer: the same type on the device kernel and the host.
comptime NoPtr = MutPointer[Float32, MutAnyOrigin]
#: One int32 word of a CSR view, an edge list or an index buffer.
comptime NoIPtr = MutPointer[Int32, MutAnyOrigin]

#: The activations a linear step applies (and its backward undoes).
comptime NO_ACT_NONE = 0
comptime NO_ACT_RELU = 1
comptime NO_ACT_TANH = 2

#: How a linear step adds its bias: none, one word per output column, one scalar for every word.
comptime NO_BIAS_NONE = 0
comptime NO_BIAS_COLUMN = 1
comptime NO_BIAS_SCALAR = 2

#: The aggregation modes of NO_AGG (the term of CSR slot e of row i, neighbour col[e], edge id eid[e]):
#:   SUM    h[col, f]                      (GIN, the transposed folds)
#:   COEF   vals[eid * H + f // (F / H)] * h[col, f]   (GCN's normalised weights, GAT's attention per head)
#:   MEAN   h[col, f], the fold divided by the row's slot count (0 for an empty row)  (SAGE mean)
#:   EDGE   h[eid, f]                      (a per-edge buffer: messages, edge gradients)
comptime NO_AGG_SUM = 0
comptime NO_AGG_COEF = 1
comptime NO_AGG_MEAN = 2
comptime NO_AGG_EDGE = 3

#: The FFT pass kinds of NO_FFT (run by the two runners, not by `no_step_point`).
comptime NO_FFT_FORWARD = 0
comptime NO_FFT_INVERSE = 1
comptime NO_FFT_INVERSE_UNSCALED = 2

# ---------------------------------------------------------------- the step codes

comptime NO_ZERO = 1
comptime NO_LINEAR = 2
comptime NO_ACT_BACK = 3
comptime NO_LINEAR_DX = 4
comptime NO_LINEAR_DW = 5
comptime NO_LINEAR_DB = 6
comptime NO_AGG = 7
comptime NO_MEAN_SCALE = 8
comptime NO_GCN_DEG = 9
comptime NO_GCN_NORM = 10
comptime NO_ADD_BIAS = 11
comptime NO_HEAD_DOT = 12
comptime NO_EDGE_SCORE = 13
comptime NO_EDGE_SOFTMAX = 14
comptime NO_EDGE_DOT = 15
comptime NO_EDGE_SOFTMAX_BACK = 16
comptime NO_HEAD_OUTER_ADD = 17
comptime NO_HEAD_ATT_GRAD = 18
comptime NO_HEAD_MEAN = 19
comptime NO_HEAD_SPREAD = 20
comptime NO_EDGE_MATVEC = 21
comptime NO_GATHER_ROWS = 22
comptime NO_COPY = 23
comptime NO_R2C = 24
comptime NO_C2R = 25
comptime NO_SPEC_MUL = 26
comptime NO_SPEC_GRAD = 27
comptime NO_SPEC_DX = 28
comptime NO_SPEC_DW = 29
comptime NO_ATOM_FEAT = 30
comptime NO_BOND_FEAT = 31
#: Not a point step: the runners call the FFT family's pass (n0 lines; n1 points of the last axis; n2 the pass kind
#: NO_FFT_*; n3 the rows of a 2-D transform, 0 for 1-D: then axis 2 from p0 into p1, axis 1 from p1 into p2; n4 1:
#: the rows' axis alone, from p0 into p2, which is the leading axis of a 3-D transform).
comptime NO_FFT = 32
# round 2: the graph views on the device (neuralops/no_graph_build.mojo), integer steps over int buffers q0 .. q3
comptime NO_G_PREP = 33
comptime NO_G_PERM_INIT = 34
comptime NO_G_BITONIC = 35
comptime NO_G_ROWPTR = 36
comptime NO_G_FILL = 37
comptime NO_G_WEIGHT = 38
comptime NO_M_EDGES = 39
comptime NO_M_MOLCSR = 40
comptime NO_M_MOLOF = 41
# round 2: the full message-passing network's cells (neuralops/no_cells.mojo)
comptime NO_EDGE_MATVEC_T = 42
comptime NO_EDGE_OUTER = 43
comptime NO_GRU_GATE = 44
comptime NO_GRU_GATE_BACK = 45
comptime NO_GRU_DGH = 46
comptime NO_LSTM_GATE = 47
comptime NO_LSTM_DC = 48
comptime NO_LSTM_GATE_BACK = 49
comptime NO_GATE_MUL = 50
comptime NO_NODE_DOT = 51
comptime NO_MOL_SOFTMAX = 52
comptime NO_MOL_SOFTMAX_BACK = 53
comptime NO_NODE_SCALE_GATHER = 54
comptime NO_COPY_COLS = 55
comptime NO_ADD = 56
# round 2: the 2-D spectral convolution (pde/neuralops_spectral.mojo)
comptime NO_SPEC2_MUL = 57
comptime NO_SPEC2_GRAD = 58
comptime NO_SPEC2_DX = 59
comptime NO_SPEC2_DW = 60
# lane S7: the 3-D spectral convolution, the 2-D bodies over flattened rows (n3 D H, n5 2 m0 m1, n7 spec3_sides(H, m1))
comptime NO_SPEC3_MUL = 61
comptime NO_SPEC3_GRAD = 62
comptime NO_SPEC3_DX = 63
comptime NO_SPEC3_DW = 64
comptime NO_OP_LAST = 64


@always_inline
def no_dot(a: NoPtr, ia: Int, sa: Int, b: NoPtr, ib: Int, sb: Int, k: Int) -> Float32:
    """sum_j a[ia + j sa] * b[ib + j sb], j = 0 .. k - 1 in order, folded by `NoFold`."""
    var f = NoFold(k)
    for j in range(k):  # the dot's terms, in order: the contract's multiply-add step
        f.push_mul_add(a[unsafe_offset=ia + j * sa], b[unsafe_offset=ib + j * sb])
    return f.result()


@always_inline
def no_sum(a: NoPtr, ia: Int, sa: Int, k: Int) -> Float32:
    """sum_j a[ia + j sa], j = 0 .. k - 1 in order, folded by `NoFold`."""
    var f = NoFold(k)
    for j in range(k):  # the sum's terms, in order
        f.push(a[unsafe_offset=ia + j * sa])
    return f.result()


# ---------------------------------------------------------------- activations


@always_inline
def no_act(v: Float32, act: Int) -> Float32:
    """The activation of a linear step: ReLU (v > 0 keeps v, else +0), tanh (the portable form), or none."""
    if act == NO_ACT_RELU:
        return v if v > Float32(0) else Float32(0)
    if act == NO_ACT_TANH:
        return identical_tanh(v)
    return v


@always_inline
def no_act_back(g: Float32, y: Float32, act: Int) -> Float32:
    """The gradient through the activation, read from its OUTPUT y: ReLU passes g where y > 0 (hazard row 3: at
    y == 0 nothing passes, as torch's relu backward at 0); tanh multiplies by 1 - y * y."""
    if act == NO_ACT_RELU:
        return g if y > Float32(0) else Float32(0)
    if act == NO_ACT_TANH:
        return ftz(identical_mul(g, ftz(Float32(1) - ftz(identical_mul(y, y)))))
    return g


# ---------------------------------------------------------------- the dense steps


@always_inline
def no_linear_point(i: Int, x: NoPtr, w: NoPtr, b: NoPtr, y: NoPtr, add: NoPtr, rows: Int, fin: Int, fout: Int,
                    bias: Int, act: Int, addend: Int, ldx: Int, addend_first: Int):
    """y[r, o] = act((dot(x[r, :fin], w[o, :]) + bias) + addend[r, o]): the dot over k = 0 .. fin - 1 (x's rows
    are `ldx` words apart; the pinned GEMM's cell), then the bias word, then the addend, then the activation, in
    this order; with `addend_first` (PyG NNConv: aggregate + root, then + bias) the addend comes before the bias."""
    var r = i // fout
    var o = i - r * fout
    var v = no_dot(x, r * ldx, 1, w, o * fin, 1, fin)
    if addend != 0 and addend_first != 0:
        v = ftz(add[unsafe_offset=i] + v)
    if bias == NO_BIAS_COLUMN:
        v = ftz(v + b[unsafe_offset=o])
    elif bias == NO_BIAS_SCALAR:
        v = ftz(v + b[unsafe_offset=0])
    if addend != 0 and addend_first == 0:
        v = ftz(v + add[unsafe_offset=i])
    y[unsafe_offset=i] = no_act(v, act)


@always_inline
def no_act_back_point(i: Int, g: NoPtr, y: NoPtr, dst: NoPtr, act: Int):
    dst[unsafe_offset=i] = no_act_back(g[unsafe_offset=i], y[unsafe_offset=i], act)


@always_inline
def no_linear_dx_point(i: Int, g: NoPtr, w: NoPtr, dx: NoPtr, rows: Int, fin: Int, fout: Int, acc: Int):
    """dx[r, k] (+)= sum_o g[r, o] w[o, k], o = 0 .. fout - 1 in order; with `acc` the fold is added to the word
    already there (existing + fold)."""
    var r = i // fin
    var k = i - r * fin
    var v = no_dot(g, r * fout, 1, w, k, fin, fout)
    if acc != 0:
        v = ftz(dx[unsafe_offset=i] + v)
    dx[unsafe_offset=i] = v


@always_inline
def no_linear_dw_point(i: Int, g: NoPtr, x: NoPtr, dw: NoPtr, rows: Int, fin: Int, fout: Int, acc: Int, ldx: Int):
    """dw[o, k] (+)= sum_r g[r, o] x[r, k], r = 0 .. rows - 1 in order."""
    var o = i // fin
    var k = i - o * fin
    var v = no_dot(g, o, fout, x, k, ldx, rows)
    if acc != 0:
        v = ftz(dw[unsafe_offset=i] + v)
    dw[unsafe_offset=i] = v


@always_inline
def no_linear_db_point(i: Int, g: NoPtr, db: NoPtr, rows: Int, fout: Int, acc: Int):
    """db[o] (+)= sum_r g[r, o], r = 0 .. rows - 1 in order."""
    var v = no_sum(g, i, fout, rows)
    if acc != 0:
        v = ftz(db[unsafe_offset=i] + v)
    db[unsafe_offset=i] = v


@always_inline
def no_add_bias_point(i: Int, x: NoPtr, b: NoPtr, y: NoPtr, fout: Int):
    """y[r, f] = x[r, f] + b[f] (x and y may be one buffer: the element reads its own word first)."""
    var f = i % fout
    y[unsafe_offset=i] = ftz(x[unsafe_offset=i] + b[unsafe_offset=f])


@always_inline
def no_copy_point(i: Int, x: NoPtr, y: NoPtr):
    y[unsafe_offset=i] = x[unsafe_offset=i]


@always_inline
def no_zero_point(i: Int, y: NoPtr):
    y[unsafe_offset=i] = Float32(0)


@always_inline
def no_gather_rows_point(i: Int, x: NoPtr, y: NoPtr, idx: NoIPtr, f_count: Int, off: Int, acc: Int):
    """y[r, f] (+)= x[idx[off + r], f] (a copy, or existing + copy): the readout's backward (idx = each atom's
    molecule) and the messages' backward (idx = the edge list's target row, off = the edge count)."""
    var r = i // f_count
    var f = i - r * f_count
    var v = x[unsafe_offset=Int(idx[unsafe_offset=off + r]) * f_count + f]
    if acc != 0:
        v = ftz(y[unsafe_offset=i] + v)
    y[unsafe_offset=i] = v


# ---------------------------------------------------------------- the graph steps


@always_inline
def no_agg_point(i: Int, h: NoPtr, vals: NoPtr, y: NoPtr, self_in: NoPtr, q: NoIPtr, rows: Int, f_count: Int,
                 mode: Int, heads: Int, self_flag: Int, acc: Int, nnz: Int, mean_after: Int, c_self: Float32):
    """y[i_row, f] (+)= the fold over row i_row's CSR slots of the mode's term (`graph_row_fold`, the body x_cnn's
    `spmm_at` calls), then (MEAN, or `mean_after`) the mean (`graph_mean`), then (self_flag) + c_self *
    self_in[i_row, f] (GIN's (1 + eps) x_i), then (acc) added to the word already there."""
    var r = i // f_count
    var f = i - r * f_count
    var lo = Int(q[unsafe_offset=r])
    var hi = Int(q[unsafe_offset=r + 1])
    var head_width = f_count // heads if heads > 0 else f_count
    var head = f // head_width if head_width > 0 else 0
    var kind = GF_SUM
    if mode == NO_AGG_COEF:
        kind = GF_COEF
    elif mode == NO_AGG_EDGE:
        kind = GF_EDGE
    var v = graph_row_fold(h, vals, q, lo, hi, rows + 1, rows + 1 + nnz, f_count, f, kind, heads, head)
    if mode == NO_AGG_MEAN or mean_after != 0:
        v = graph_mean(v, hi - lo)
    if self_flag != 0:
        v = ftz(v + ftz(identical_mul(c_self, self_in[unsafe_offset=i])))
    if acc != 0:
        v = ftz(y[unsafe_offset=i] + v)
    y[unsafe_offset=i] = v


@always_inline
def no_mean_scale_point(i: Int, x: NoPtr, y: NoPtr, q: NoIPtr, f_count: Int):
    """y[r, f] = x[r, f] / (row r's slot count), 0 for an empty row (`graph_mean`, x_cnn's mode 3): the mean's
    backward scale, before the SUM fold of the transposed view."""
    var r = i // f_count
    y[unsafe_offset=i] = graph_mean(x[unsafe_offset=i], Int(q[unsafe_offset=r + 1]) - Int(q[unsafe_offset=r]))


@always_inline
def no_gcn_deg_point(i: Int, w: NoPtr, dis: NoPtr, q: NoIPtr, rows: Int, nnz: Int):
    """PyG gcn_norm: deg[i] = the fold of row i's weights in the TARGET view (slot order), dis[i] = `gcn_dis` (the
    bodies x_cnn's `gcn_deg_at` calls)."""
    var lo = Int(q[unsafe_offset=i])
    var hi = Int(q[unsafe_offset=i + 1])
    var eid_base = rows + 1 + nnz
    var fold = NoFold(hi - lo)
    for s in range(lo, hi):  # the row's slots, in CSR order
        fold.push(w[unsafe_offset=Int(q[unsafe_offset=eid_base + s])])
    dis[unsafe_offset=i] = gcn_dis(fold.result())


@always_inline
def no_gcn_norm_point(e: Int, w: NoPtr, dis: NoPtr, norm: NoPtr, edges: NoIPtr, n_edges: Int):
    """norm[e] = `gcn_norm_value`(dis[src[e]], w[e], dis[dst[e]]) (x_cnn's `gcn_norm_at` body)."""
    var s = Int(edges[unsafe_offset=e])
    var d = Int(edges[unsafe_offset=n_edges + e])
    norm[unsafe_offset=e] = gcn_norm_value(dis[unsafe_offset=s], w[unsafe_offset=e], dis[unsafe_offset=d])


@always_inline
def no_head_dot_point(i: Int, z: NoPtr, att: NoPtr, a: NoPtr, heads: Int, width: Int):
    """a[j, h] = sum_c z[j, h * width + c] * att[h * width + c], c in order (GAT's alpha_src / alpha_dst)."""
    var j = i // heads
    var h = i - j * heads
    a[unsafe_offset=i] = no_dot(z, j * heads * width + h * width, 1, att, h * width, 1, width)


@always_inline
def no_leaky(v: Float32, slope: Float32) -> Float32:
    """Leaky ReLU: v when v > 0, else slope * v."""
    return v if v > Float32(0) else ftz(identical_mul(slope, v))


@always_inline
def no_edge_score_point(i: Int, a_src: NoPtr, a_dst: NoPtr, s: NoPtr, edges: NoIPtr, n_edges: Int, heads: Int,
                        slope: Float32):
    """s[e, h] = leaky(a_src[src[e], h] + a_dst[dst[e], h])."""
    var e = i // heads
    var h = i - e * heads
    var j = Int(edges[unsafe_offset=e])
    var t = Int(edges[unsafe_offset=n_edges + e])
    s[unsafe_offset=i] = no_leaky(ftz(a_src[unsafe_offset=j * heads + h] + a_dst[unsafe_offset=t * heads + h]), slope)


@always_inline
def no_edge_softmax_point(i: Int, s: NoPtr, alpha: NoPtr, q: NoIPtr, rows: Int, heads: Int, nnz: Int):
    """The softmax of target row r's scores of head h over its slots in CSR order: the one body (core/lse_line.mojo
    `lse_softmax_gathered`) over the row's edge ids, each exponential once."""
    var r = i // heads
    var h = i - r * heads
    var lo = Int(q[unsafe_offset=r])
    var hi = Int(q[unsafe_offset=r + 1])
    if hi <= lo:
        return
    lse_softmax_gathered(s, alpha, q, rows + 1 + nnz + lo, hi - lo, heads, h)


@always_inline
def no_edge_dot_point(i: Int, g: NoPtr, z: NoPtr, d: NoPtr, edges: NoIPtr, n_edges: Int, heads: Int, width: Int):
    """d[e, h] = sum_c g[dst[e], h * width + c] * z[src[e], h * width + c], c in order: the gradient of the loss with
    respect to edge e's attention coefficient of head h."""
    var e = i // heads
    var h = i - e * heads
    var j = Int(edges[unsafe_offset=e])
    var t = Int(edges[unsafe_offset=n_edges + e])
    var hw = heads * width
    d[unsafe_offset=i] = no_dot(g, t * hw + h * width, 1, z, j * hw + h * width, 1, width)


@always_inline
def no_edge_softmax_back_point(i: Int, alpha: NoPtr, d: NoPtr, dpre: NoPtr, s: NoPtr, q: NoIPtr, rows: Int,
                               heads: Int, nnz: Int, slope: Float32):
    """Target row r, head h: t = the fold of alpha * d in slot order; for each slot, the softmax backward
    alpha * (d - t), then the leaky ReLU's backward read from the stored score (s > 0: the identity; else times
    the slope; hazard row 3)."""
    var r = i // heads
    var h = i - r * heads
    var lo = Int(q[unsafe_offset=r])
    var hi = Int(q[unsafe_offset=r + 1])
    var eid_base = rows + 1 + nnz
    var fold = NoFold(hi - lo)
    for k in range(lo, hi):  # the row's slots, in CSR order
        var e = Int(q[unsafe_offset=eid_base + k])
        fold.push(ftz(identical_mul(alpha[unsafe_offset=e * heads + h], d[unsafe_offset=e * heads + h])))
    var t = fold.result()
    for k in range(lo, hi):  # the row's slots: each writes its own edge's word
        var e = Int(q[unsafe_offset=eid_base + k])
        var w = e * heads + h
        var de = ftz(identical_mul(alpha[unsafe_offset=w], ftz(d[unsafe_offset=w] - t)))
        dpre[unsafe_offset=w] = de if s[unsafe_offset=w] > Float32(0) else ftz(identical_mul(slope, de))


@always_inline
def no_head_outer_add_point(i: Int, a: NoPtr, att: NoPtr, dz: NoPtr, heads: Int, width: Int):
    """dz[j, h * width + c] += a[j, h] * att[h * width + c]."""
    var hw = heads * width
    var j = i // hw
    var hc = i - j * hw
    var h = hc // width
    dz[unsafe_offset=i] = ftz(dz[unsafe_offset=i] + ftz(identical_mul(a[unsafe_offset=j * heads + h], att[unsafe_offset=hc])))


@always_inline
def no_head_att_grad_point(i: Int, a: NoPtr, z: NoPtr, datt: NoPtr, rows: Int, heads: Int, width: Int):
    """datt[h * width + c] = sum_j a[j, h] * z[j, h * width + c], j = 0 .. rows - 1 in order."""
    var h = i // width
    # a[j, h] is word j * heads + h; z[j, h * width + c] is word j * heads * width + i
    datt[unsafe_offset=i] = no_dot(a, h, heads, z, i, heads * width, rows)


@always_inline
def no_head_mean_point(i: Int, x: NoPtr, y: NoPtr, heads: Int, width: Int):
    """y[r, c] = (sum_h x[r, h * width + c], h in order) / heads (GATConv concat=False)."""
    var r = i // width
    var c = i - r * width
    var v = no_sum(x, r * heads * width + c, width, heads)
    y[unsafe_offset=i] = identical_div(v, Float32(heads))


@always_inline
def no_head_spread_point(i: Int, g: NoPtr, y: NoPtr, heads: Int, width: Int):
    """y[r, h * width + c] = g[r, c] / heads: the head mean's backward."""
    var hw = heads * width
    var r = i // hw
    var c = (i - r * hw) % width
    y[unsafe_offset=i] = identical_div(g[unsafe_offset=r * width + c], Float32(heads))


@always_inline
def no_copy_cols_point(i: Int, x: NoPtr, y: NoPtr, cols: Int, src_width: Int, dst_width: Int, src_off: Int,
                       dst_off: Int, acc: Int):
    """y[r, dst_off + c] (+)= x[r, src_off + c] for c < cols (a column block moved between row layouts)."""
    var r = i // cols
    var c = i - r * cols
    var v = x[unsafe_offset=r * src_width + src_off + c]
    var at = r * dst_width + dst_off + c
    if acc != 0:
        v = ftz(y[unsafe_offset=at] + v)
    y[unsafe_offset=at] = v


@always_inline
def no_add_point(i: Int, a: NoPtr, b: NoPtr, y: NoPtr):
    y[unsafe_offset=i] = ftz(a[unsafe_offset=i] + b[unsafe_offset=i])


# ---------------------------------------------------------------- the dispatch both columns call


def no_step_count(op: Int, n0: Int, n1: Int, n2: Int, n3: Int, n4: Int) -> Int:
    """The element count of a step (its launch size on the device, its task range on the host)."""
    if op == NO_ZERO or op == NO_COPY or op == NO_R2C or op == NO_C2R or op == NO_ACT_BACK or op == NO_ADD:
        return n0
    if op == NO_LINEAR:
        return n0 * n2
    if op == NO_LINEAR_DX:
        return n0 * n1
    if op == NO_LINEAR_DW:
        return n2 * n1
    if op == NO_LINEAR_DB:
        return n2
    if op == NO_AGG or op == NO_MEAN_SCALE or op == NO_ADD_BIAS or op == NO_GATHER_ROWS:
        return n0 * n1
    if op == NO_GCN_DEG or op == NO_GCN_NORM:
        return n0
    if op == NO_HEAD_DOT or op == NO_EDGE_SCORE or op == NO_EDGE_SOFTMAX or op == NO_EDGE_DOT:
        return n0 * n1
    if op == NO_EDGE_SOFTMAX_BACK:
        return n0 * n1
    if op == NO_HEAD_OUTER_ADD or op == NO_HEAD_SPREAD:
        return n0 * n1 * n2
    if op == NO_HEAD_ATT_GRAD:
        return n1 * n2
    if op == NO_HEAD_MEAN:
        return n0 * n2
    if op == NO_EDGE_MATVEC or op == NO_EDGE_MATVEC_T:
        return n0 * n1
    if op == NO_EDGE_OUTER:
        return n0 * n1 * n1
    if op == NO_GRU_GATE or op == NO_GRU_GATE_BACK or op == NO_LSTM_GATE or op == NO_LSTM_DC:
        return n0 * n1
    if op == NO_LSTM_GATE_BACK or op == NO_GATE_MUL or op == NO_NODE_SCALE_GATHER:
        return n0 * n1
    if op == NO_GRU_DGH:
        return n0 * 3 * n1
    if op == NO_NODE_DOT or op == NO_MOL_SOFTMAX or op == NO_MOL_SOFTMAX_BACK:
        return n0
    if op == NO_COPY_COLS:
        return n0 * n1
    if op == NO_SPEC_MUL:
        return n0 * n2 * n3
    if op == NO_SPEC_GRAD:
        return n0 * n2 * n4
    if op == NO_SPEC_DX:
        return n0 * n1 * n3
    if op == NO_SPEC_DW:
        return n1 * n2 * n4
    if op == NO_ATOM_FEAT:
        return n0 * NO_ATOM_FEATURES
    if op == NO_BOND_FEAT:
        return n0 * NO_BOND_FEATURES
    if op == NO_G_PREP or op == NO_G_FILL or op == NO_G_WEIGHT:
        return n0
    if op == NO_G_PERM_INIT or op == NO_G_BITONIC:
        return n0
    if op == NO_G_ROWPTR:
        return n0 + 1
    if op == NO_M_EDGES:
        return 2 * n0
    if op == NO_M_MOLCSR:
        return n0 + 1 + 2 * n1
    if op == NO_M_MOLOF:
        return n1
    return 0


def no_spec2_count(op: Int, n0: Int, n1: Int, n2: Int, n3: Int, n4: Int, n5: Int, n6: Int) -> Int:
    """The element count of a 2-D or 3-D spectral step (B n0, Cin n1, Cout n2, H n3, W n4, m1 n5, m2 n6)."""
    if op == NO_SPEC2_MUL or op == NO_SPEC3_MUL:
        return n0 * n2 * n3 * n4
    if op == NO_SPEC2_GRAD or op == NO_SPEC3_GRAD:
        return n0 * n2 * 2 * n5 * n6
    if op == NO_SPEC2_DX or op == NO_SPEC3_DX:
        return n0 * n1 * n3 * n4
    if op == NO_SPEC2_DW or op == NO_SPEC3_DW:
        return n1 * n2 * 2 * n5 * n6
    return 0


def no_count(op: Int, n0: Int, n1: Int, n2: Int, n3: Int, n4: Int, n5: Int, n6: Int) -> Int:
    """The element count of any point step (the 2-D and 3-D spectral codes are the last ones)."""
    if op >= NO_SPEC2_MUL:
        return no_spec2_count(op, n0, n1, n2, n3, n4, n5, n6)
    return no_step_count(op, n0, n1, n2, n3, n4)


@always_inline
def no_step_point(op: Int, i: Int, p0: NoPtr, p1: NoPtr, p2: NoPtr, p3: NoPtr, p4: NoPtr, q0: NoIPtr, q1: NoIPtr,
                  q2: NoIPtr, q3: NoIPtr, n0: Int, n1: Int, n2: Int, n3: Int, n4: Int, n5: Int, n6: Int, n7: Int,
                  c0: Float32, c1: Float32):
    """Element i of one step (neuralops/no_plan.mojo's step helpers name each argument per code). The device
    kernel and the host chunks both call THIS, so the two columns run one body."""
    if op == NO_LINEAR:
        no_linear_point(i, p0, p1, p2, p3, p4, n0, n1, n2, n3, n4, n5, n6, n7)
    elif op == NO_LINEAR_DX:
        no_linear_dx_point(i, p0, p1, p2, n0, n1, n2, n3)
    elif op == NO_LINEAR_DW:
        no_linear_dw_point(i, p0, p1, p2, n0, n1, n2, n3, n6)
    elif op == NO_LINEAR_DB:
        no_linear_db_point(i, p0, p2, n0, n2, n3)
    elif op == NO_ACT_BACK:
        no_act_back_point(i, p0, p1, p2, n1)
    elif op == NO_AGG:
        no_agg_point(i, p0, p1, p2, p3, q0, n0, n1, n2, n3, n4, n5, n6, n7, c0)
    elif op == NO_MEAN_SCALE:
        no_mean_scale_point(i, p0, p2, q0, n1)
    elif op == NO_GCN_DEG:
        no_gcn_deg_point(i, p0, p2, q0, n0, n6)
    elif op == NO_GCN_NORM:
        no_gcn_norm_point(i, p0, p1, p2, q1, n0)
    elif op == NO_ADD_BIAS:
        no_add_bias_point(i, p0, p1, p2, n1)
    elif op == NO_HEAD_DOT:
        no_head_dot_point(i, p0, p1, p2, n1, n2)
    elif op == NO_EDGE_SCORE:
        no_edge_score_point(i, p0, p1, p2, q1, n0, n1, c0)
    elif op == NO_EDGE_SOFTMAX:
        no_edge_softmax_point(i, p0, p2, q0, n0, n1, n6)
    elif op == NO_EDGE_DOT:
        no_edge_dot_point(i, p0, p1, p2, q1, n0, n1, n2)
    elif op == NO_EDGE_SOFTMAX_BACK:
        no_edge_softmax_back_point(i, p0, p1, p2, p3, q0, n0, n1, n6, c0)
    elif op == NO_HEAD_OUTER_ADD:
        no_head_outer_add_point(i, p0, p1, p2, n1, n2)
    elif op == NO_HEAD_ATT_GRAD:
        no_head_att_grad_point(i, p0, p1, p2, n0, n1, n2)
    elif op == NO_HEAD_MEAN:
        no_head_mean_point(i, p0, p2, n1, n2)
    elif op == NO_HEAD_SPREAD:
        no_head_spread_point(i, p0, p2, n1, n2)
    elif op == NO_GATHER_ROWS:
        no_gather_rows_point(i, p0, p2, q1, n1, n2, n3)
    elif op == NO_COPY:
        no_copy_point(i, p0, p2)
    elif op == NO_ZERO:
        no_zero_point(i, p2)
    elif op == NO_ADD:
        no_add_point(i, p0, p1, p2)
    elif op == NO_COPY_COLS:
        no_copy_cols_point(i, p0, p2, n1, n2, n3, n4, n5, n6)
    elif op == NO_R2C:
        no_r2c_point(i, p0, p2)
    elif op == NO_C2R:
        no_c2r_point(i, p0, p2)
    elif op == NO_SPEC_MUL:
        no_spec_mul_point(i, p0, p1, p2, n0, n1, n2, n3, n4)
    elif op == NO_SPEC_GRAD:
        no_spec_grad_point(i, p0, p2, n3, n4, c0, c1)
    elif op == NO_SPEC_DX:
        no_spec_dx_point(i, p0, p1, p2, n1, n2, n3, n4)
    elif op == NO_SPEC_DW:
        no_spec_dw_point(i, p0, p1, p2, n0, n1, n2, n3, n4)
    elif op == NO_SPEC2_MUL:
        no_spec2_mul_point(i, p0, p1, p2, n0, n1, n2, n3, n4, n5, n6)
    elif op == NO_SPEC2_GRAD:
        no_spec2_grad_point(i, p0, p2, n3, n4, n5, n6, c0, c1)
    elif op == NO_SPEC2_DX:
        no_spec2_dx_point(i, p0, p1, p2, n1, n2, n3, n4, n5, n6)
    elif op == NO_SPEC2_DW:
        no_spec2_dw_point(i, p0, p1, p2, n0, n1, n2, n3, n4, n5, n6)
    elif op == NO_SPEC3_MUL:
        no_spec2_mul_point[True](i, p0, p1, p2, n0, n1, n2, n3, n4, n5, n6, n7)
    elif op == NO_SPEC3_GRAD:
        no_spec2_grad_point[True](i, p0, p2, n3, n4, n5, n6, c0, c1, n7)
    elif op == NO_SPEC3_DX:
        no_spec2_dx_point[True](i, p0, p1, p2, n1, n2, n3, n4, n5, n6, n7)
    elif op == NO_SPEC3_DW:
        no_spec2_dw_point[True](i, p0, p1, p2, n0, n1, n2, n3, n4, n5, n6, n7)
    elif op == NO_ATOM_FEAT:
        no_atom_feature_point(i, q0, q1, q2, q3, p2)
    elif op == NO_BOND_FEAT:
        no_bond_feature_point(i, q0, p2, n1)
    elif op == NO_G_PREP:
        g_prep_point(i, q0, q1, q2, n1, n0, n2)
    elif op == NO_G_PERM_INIT:
        g_perm_init_point(i, q0, n1)
    elif op == NO_G_BITONIC:
        g_bitonic_point(i, q0, q1, q2, n1, n2, n3, n4, n5)
    elif op == NO_G_ROWPTR:
        g_rowptr_point(i, q3, q0, q1, q2, n1, n2, n0)
    elif op == NO_G_FILL:
        g_fill_point(i, q3, q0, q1, n0, n2, n3)
    elif op == NO_G_WEIGHT:
        g_weight_point(i, p0, p2, q0, q1, q2, n1, n0, n3, n4, n5, c0)
    elif op == NO_M_EDGES:
        m_edges_point(i, q0, q1, q2, n0)
    elif op == NO_M_MOLCSR:
        m_molcsr_point(i, q0, q2, n0, n1)
    elif op == NO_M_MOLOF:
        m_molof_point(i, q0, q2, n0)
    elif op == NO_EDGE_MATVEC:
        edge_matvec_point(i, p0, p1, p2, q1, n1)
    elif op == NO_EDGE_MATVEC_T:
        edge_matvec_t_point(i, p0, p1, p2, n1)
    elif op == NO_EDGE_OUTER:
        edge_outer_point(i, p0, p1, p2, q1, n1, n3)
    elif op == NO_GRU_GATE:
        gru_gate_point(i, p0, p1, p2, p3, p4, n1)
    elif op == NO_GRU_GATE_BACK:
        gru_gate_back_point(i, p0, p1, p2, p3, p4, n1)
    elif op == NO_GRU_DGH:
        gru_dgh_point(i, p0, p1, p2, n1)
    elif op == NO_LSTM_GATE:
        lstm_gate_point(i, p0, p1, p2, p3, p4, n1)
    elif op == NO_LSTM_DC:
        lstm_dc_point(i, p0, p1, p2, p3, n1)
    elif op == NO_LSTM_GATE_BACK:
        lstm_gate_back_point(i, p0, p1, p2, p3, p4, n1)
    elif op == NO_GATE_MUL:
        gate_mul_point(i, p0, p1, p2, n1, n2, n3)
    elif op == NO_NODE_DOT:
        node_dot_point(i, p0, p1, p2, q1, n1)
    elif op == NO_MOL_SOFTMAX:
        mol_softmax_point(i, p0, p2, q0)
    elif op == NO_MOL_SOFTMAX_BACK:
        mol_softmax_back_point(i, p0, p1, p2, q0)
    elif op == NO_NODE_SCALE_GATHER:
        node_scale_gather_point(i, p0, p1, p2, q1, n1, n3)
