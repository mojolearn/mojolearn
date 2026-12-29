# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of GCNConv / SAGEConv on resident arrays, one call per operation (lane FW-CNN, wave 6).

bindings/xcnn_graph_native_door.mojo composed these device programs itself: a host x uploaded through the layer's
resident-array table (`xcnn_dev_upload`), then GEMM, SpMM or the graph operation, the linear forward, the root
GEMM and add, the bias rows, the row normalization and the read-back of the output, each its own typed call in its
own GIL window with Python reads between; the per-graph attachment of the CSR views and values (two CSR uploads,
the old views freed, the transposed values computed on the host, two value uploads); and the incoming gradient's
upload before each backward tape. They are MOVED here unchanged: the same entries (x_cnn/graph_run.mojo), the same
argument and residency words, in the same order. The door admits every operand, allocates every buffer through the
layer's table (the same arrays, in the same order) and makes ONE call with the GIL released once. Typed values and
addresses only: no Python object, no Python import."""
from core.entry_table import EntryRef
from x_cnn.door_run import xcnn_run_upload
from x_cnn.graph_run import (
    graph_run_gemm_m, graph_run_spmm_m, graph_run_bias_m, graph_run_add_m, graph_run_graph_op_m,
    graph_run_linear_forward_m, graph_run_download, graph_run_csr_upload, graph_run_res_free, graph_run_vals_t,
    graph_run_gcn_backward, graph_run_sage_backward, graph_run_relu_m, graph_run_sage_lstm,
)
from x_cnn.shape_words import GRAPH_OP_LSTM


# ---------------------------------------------------------------- the graph's resident views (once per graph)

@fieldwise_init
struct GraphDevAttach(Copyable, Movable):
    """One graph's resident attachment (UNPACK): the old CSR handles to free (0: none), the host CSR views, the
    host forward values and their resident array, the transposed values (computed here into the host `vals_t`
    from the CSR orders when `compute_t`, else given) and their resident array, and the upload sources: a value
    block of no entry goes up as the door's one zero word (`*_src` points at it, `*_count` 1)."""
    var old_f: Int
    var old_t: Int
    var csr_f: Int
    var csr_t: Int
    var n: Int
    var nnz: Int
    var vals_f: Int
    var compute_t: Bool
    var order_f: Int
    var order_t: Int
    var vals_t: Int
    var vf_src: Int
    var vf_count: Int
    var vf_h: Int
    var vt_src: Int
    var vt_count: Int
    var vt_h: Int


def graph_dev_attach_run(entry: EntryRef, a: GraphDevAttach) raises -> Tuple[Int, Int]:
    """`_graph_dev`'s device program: the old resident CSR views freed, the two CSR views made resident (their
    handles returned, forward then transposed), the transposed values computed (`x_cnn_vals_t`) when asked, then
    the forward and transposed values uploaded into their arrays. The door freed each old view right after its
    replacement was made; here both go first (lower peak, the same final table).

    A step that raises after a new view was made frees the views made so far before re-raising (audit lane ACNN,
    wave 6): the door records the views only after this returns, so an unrecorded handle would leak (the door's old
    `_adopt` recorded each view as soon as it was made)."""
    if a.old_f != 0:
        graph_run_res_free(entry, a.old_f)
    if a.old_t != 0:
        graph_run_res_free(entry, a.old_t)
    var hf = 0
    var ht = 0
    try:
        hf = graph_run_csr_upload(entry, a.csr_f, a.n, a.nnz)
        ht = graph_run_csr_upload(entry, a.csr_t, a.n, a.nnz)
        if a.compute_t:
            graph_run_vals_t(entry, a.vals_f, a.order_f, a.order_t, a.vals_t, a.nnz)
        xcnn_run_upload(entry, a.vf_h, a.vf_src, a.vf_count)
        xcnn_run_upload(entry, a.vt_h, a.vt_src, a.vt_count)
    except error:
        if ht != 0:
            graph_run_res_free(entry, ht)
        if hf != 0:
            graph_run_res_free(entry, hf)
        raise error
    return (hf, ht)


# ---------------------------------------------------------------- GCNConv

def gcn_forward_dev_run(entry: EntryRef, x_src: Int, x_count: Int, x: Int, w: Int, h: Int, vals_f: Int, csr_f: Int,
                        o: Int, has_bias: Bool, bias: Int, y: Int, y_resident: Bool, n: Int, f_out: Int, d_in: Int,
                        nnz: Int) raises:
    """`_gcn_forward_dev`: a host x (`x_src`; 0: `x` resident) uploaded, `h = x W^T` (GEMM, residency 0b101),
    `o = A_hat h` (SpMM mode 0, 0b1111), then the bias rows into `y` (0b101 resident y, 0b001 host y) or, with no
    bias and a host y, `o` read back into `y` (with no bias and a resident y, `o` is `y`)."""
    if x_src != 0:
        xcnn_run_upload(entry, x, x_src, x_count)
    graph_run_gemm_m(entry, x, w, h, 0b101, n, f_out, d_in, 1)
    graph_run_spmm_m(entry, vals_f, h, csr_f, o, 0b1111, n, f_out, nnz, 0)
    if has_bias:
        graph_run_bias_m(entry, o, bias, y, 0b101 if y_resident else 0b001, n * f_out, f_out)
    elif not y_resident:
        graph_run_download(entry, o, y, n * f_out)


def gcn_backward_dev_run(entry: EntryRef, g_src: Int, g_count: Int, addrs: List[Int], n: Int, d: Int, f: Int,
                         nnz: Int, bias: Bool, resident_grad: Bool, ones_dev: Int) raises:
    """`_gcn_backward_dev`: a host gradient (`g_src`; 0: resident) uploaded into its array (address word 0), then
    the resident backward tape (`graph_run_gcn_backward`, the door's 13 address words)."""
    if g_src != 0:
        xcnn_run_upload(entry, addrs[0], g_src, g_count)
    graph_run_gcn_backward(entry, addrs, n, d, f, nnz, bias, resident_grad, ones_dev, False)


# ---------------------------------------------------------------- SAGEConv

@fieldwise_init
struct SageDevIo(Copyable, Movable):
    """`_sage_forward_dev`'s operands (UNPACK): handle words of the resident arrays, host addresses of the weights,
    and `out` (the output: its handle word when resident, its host address otherwise). With project=True `wp` and
    `bp` are the projection's weight and bias (host), `hp` and `xs` its linear and ReLU outputs (resident); with the
    LSTM aggregation `lstm` is its weights (host), `maxaux` the state it leaves and `steps` the most neighbours a node
    has. A word the configuration does not use is 0."""
    var x_src: Int
    var x_count: Int
    var x: Int
    var agg: Int
    var maxaux: Int
    var vals_f: Int
    var csr_f: Int
    var w: Int
    var b: Int
    var ol: Int
    var wr: Int
    var r: Int
    var pre: Int
    var den: Int
    var y: Int
    var out: Int
    var wp: Int
    var bp: Int
    var hp: Int
    var xs: Int
    var lstm: Int
    var steps: Int


def sage_forward_dev_run(entry: EntryRef, io: SageDevIo, graph_kind: Int, mean: Bool, norm: Bool, root: Bool,
                         y_resident: Bool, n: Int, d_in: Int, f_out: Int, nnz: Int) raises:
    """`_sage_forward_dev`: a host x uploaded; with a projection its linear forward and ReLU, whose rows the
    aggregation then reads for x's; the aggregation (max, softmax and the LSTM: the graph operation `graph_kind`, 0,
    GRAPH_OP_SOFTMAX and GRAPH_OP_LSTM; -1: sum / mean: SpMM mode 0 / 1, 0b1111); the linear forward into `ol`
    (0b1001); with the root weight its GEMM into `r`
    and the add into `pre` (normalize), the resident output or the host output; without it, a host output with no
    normalization reads `ol` back; with normalization the row normalization (graph operation kind 2) into `y`,
    read back into a host output."""
    if io.x_src != 0:
        xcnn_run_upload(entry, io.x, io.x_src, io.x_count)
    var src = io.x
    if io.wp != 0:
        graph_run_linear_forward_m(entry, io.x, io.wp, io.bp, io.hp, 0b1001, n, d_in, d_in)
        graph_run_relu_m(entry, io.hp, io.xs, 0b101, n * d_in)
        src = io.xs
    if graph_kind == GRAPH_OP_LSTM:
        graph_run_sage_lstm(entry, src, io.lstm, io.maxaux, io.agg, io.csr_f, False, n, d_in, nnz, io.steps)
    elif graph_kind >= 0:
        graph_run_graph_op_m(entry, src, src, io.maxaux, io.agg, io.csr_f, 0b11111, n, d_in, nnz, graph_kind)
    else:
        graph_run_spmm_m(entry, io.vals_f, src, io.csr_f, io.agg, 0b1111, n, d_in, nnz, 1 if mean else 0)
    graph_run_linear_forward_m(entry, io.agg, io.w, io.b, io.ol, 0b1001, n, d_in, f_out)
    if root:
        graph_run_gemm_m(entry, io.x, io.wr, io.r, 0b101, n, f_out, d_in, 1)
        if norm:
            graph_run_add_m(entry, io.ol, io.r, io.pre, 0b111, n * f_out)
        elif y_resident:
            graph_run_add_m(entry, io.ol, io.r, io.out, 0b111, n * f_out)
        else:
            graph_run_add_m(entry, io.ol, io.r, io.out, 0b011, n * f_out)
    elif not y_resident and not norm:
        graph_run_download(entry, io.ol, io.out, n * f_out)
    if norm:
        graph_run_graph_op_m(entry, io.pre, io.pre, io.den, io.y, 0, 0b01111, n, f_out, 0, 2)
        if not y_resident:
            graph_run_download(entry, io.y, io.out, n * f_out)


def sage_backward_dev_run(entry: EntryRef, g_src: Int, g_count: Int, addrs: List[Int], n: Int, d: Int, f: Int,
                          nnz: Int, kind: Int, norm: Bool, root: Bool, resident_grad: Bool, project: Bool,
                          steps: Int) raises:
    """`_sage_backward_dev`: a host gradient (`g_src`; 0: resident) uploaded into its array (address word 0), then
    the resident backward tape (`graph_run_sage_backward`)."""
    if g_src != 0:
        xcnn_run_upload(entry, addrs[0], g_src, g_count)
    graph_run_sage_backward(entry, addrs, n, d, f, nnz, kind, norm, root, resident_grad, False, project, steps)
