# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The convolutional operations whose request is read, refused and answered the same way on both columns: adaptive
pooling and the graph operations (lane w1078, 2026-12-28: x_cnn/entry_runs.mojo and x_cnn/host/entry_runs_host.mojo
each held them). A column names its bodies once, as a `XcnnGraphColumn` whose methods are inlined; the choice is made at
compile time, so a call costs what it cost. A null address is refused in one set of words on both columns (the CPU
file's four graph runs said "mojolearn: null ..." where the GPU file and the CPU file's other in-place runs said
"x_cnn: null ..."). Argument layout per operation: `core/xcnn_entry_table.mojo`. No device import, no state."""
from std.memory import unsafe_memcpy
from core.hostptr import f32_ptr, i32_ptr, read_f32, read_i32, copy_f32
from x_cnn.entry_args import xcnn_adaptive_words, xcnn_addrs, xcnn_need
from x_cnn.ops import FP, IP, GRAPH_OP_LSTM, graph_op_backward, graph_op_reads_csr


def xcnn_f32(addr: Int) raises -> FP:
    """The caller's float32 array, by address (DEVIATIONS 5716, 5719: read and written in place)."""
    if addr == 0:
        raise Error("x_cnn: null float32 buffer address")
    return FP(unsafe_from_address=addr)


def xcnn_i32(addr: Int) raises -> IP:
    if addr == 0:
        raise Error("x_cnn: null int32 buffer address")
    return IP(unsafe_from_address=addr)


trait XcnnGraphColumn:
    """One column's bodies of these operations."""

    @staticmethod
    def csr(addr: Int, n: Int, F: Int, nnz: Int, mode: Int) raises -> Tuple[List[Int32], List[Int32]]:
        """Validate a CSR block [rowptr | col | row] against [n, F, nnz, mode]: (the block, the int32 params)."""
        ...

    @staticmethod
    def adaptive_pool(x: List[Float32], idx: List[Int32], prm: List[Int32], kind: Int, mut idx_out: List[Int32]) raises -> List[Float32]:
        ...

    @staticmethod
    def gcn_norm(w: List[Float32], csr: List[Int32], prm: List[Int32]) raises -> List[Float32]:
        ...

    @staticmethod
    def graph_op(a: List[Float32], b: List[Float32], aux: List[Float32], csr: List[Int32], prm: List[Int32], kind: Int) raises -> List[Float32]:
        ...

    @staticmethod
    def sage_lstm(a: List[Int], dev: Int, n: Int, d: Int, nnz: Int, steps: Int) raises:
        """a = [x, weights, state, out, csr]; bit k of `dev`: a[k] is a device handle (a GPU column alone has any)."""
        ...

    @staticmethod
    def csr_build(rows: IP, cols: IP, nnz: Int, n: Int, csr_out: IP, order_out: IP) raises:
        ...

    @staticmethod
    def perm_gather(src: FP, idx: IP, dst: FP, n_src: Int, n: Int) raises:
        ...

    @staticmethod
    def vals_t(vals_f: FP, order_f: IP, order_t: IP, dst: FP, nnz: Int) raises:
        ...

    @staticmethod
    def gcn_loops(src: IP, dst: IP, w: FP, nnz: Int, n: Int, fill: Float32, src_out: IP, dst_out: IP, w_out: FP) raises -> Int:
        ...

    @staticmethod
    def gcn_backward(a: List[Int], p: List[Int]) raises:
        ...

    @staticmethod
    def sage_backward(a: List[Int], p: List[Int]) raises:
        ...


def adaptive_pool_run[C: XcnnGraphColumn](a: List[Int], p: List[Int]) raises -> Int:
    """a = [in, out, idx]; params = [N, C, H, W, OH, OW, kind]: kind 0 avg
    forward (in x, out y), 1 avg backward (in g, out dx), 2 max forward (in
    x, out y, idx written), 3 max backward (in g, out dx, idx read)."""
    xcnn_addrs(a, 3)
    var t = xcnn_adaptive_words(p)
    var kind = t[1]
    var nc = Int(t[0][0]) * Int(t[0][1])
    var nin = nc * Int(t[0][2]) * Int(t[0][3])
    var nout = nc * Int(t[0][4]) * Int(t[0][5])
    var n_read = nin if kind == 0 or kind == 2 else nout
    var n_write = nout if kind == 0 or kind == 2 else nin
    var src = read_f32(a[0], n_read)
    var idx = read_i32(a[2], nout) if kind == 3 else List[Int32](length=nout, fill=Int32(0))
    var po = f32_ptr(a[1])
    var pi = i32_ptr(a[2])
    var idx_out = List[Int32]()
    var y = C.adaptive_pool(src, idx, t[0], kind, idx_out)
    copy_f32(y.unsafe_ptr(), po, n_write)
    if kind == 2:
        unsafe_memcpy(dest=pi, src=idx_out.unsafe_ptr(), count=nout)
        _ = len(idx_out)
    return n_write


def gcn_norm_run[C: XcnnGraphColumn](a: List[Int], p: List[Int]) raises -> Int:
    """a = [w, vals, csr]: vals[e] = PyG gcn_norm of the CSR (rows = targets,
    self loops included)."""
    xcnn_addrs(a, 3)
    xcnn_need(p, 4, "gcn_norm")
    var t = C.csr(a[2], p[0], p[1], p[2], p[3])
    var nnz = Int(t[1][2])
    if nnz <= 0:
        raise Error("x_cnn gcn_norm: at least one edge (the self loops) is required")
    var w = read_f32(a[0], nnz)
    var pv = f32_ptr(a[1])
    var y = C.gcn_norm(w, t[0], t[1])
    copy_f32(y.unsafe_ptr(), pv, nnz)
    return nnz


def xcnn_lstm_steps(p: List[Int]) raises -> Int:
    """The steps of an LSTM aggregation's parameters [n, F, nnz, kind, steps]."""
    xcnn_need(p, 5, "graph op")
    if p[4] < 1:
        raise Error("x_cnn graph op: the LSTM aggregation takes at least one step")
    return p[4]


def graph_op_run[C: XcnnGraphColumn](a: List[Int], p: List[Int]) raises -> Int:
    """a = [a, b, aux, out, csr]; params = [n, F, nnz, kind]: kind 0 SAGE max
    forward (a = h; aux 2nF written), 1 its backward (a = h, b = g, aux read;
    the TRANSPOSED csr), 2 row L2 normalize forward (a = x; aux n written), 3
    its backward (a = y, b = g, aux read), 4 and 5 SAGE softmax as 0 and 1.
    A kind with no graph passes nnz 0 and a rowptr of zeros. 6 is SAGE's LSTM
    aggregation (autograd/sage_lstm_run.mojo): b its weights, aux the state
    it leaves for its backward, and a fifth parameter, its steps."""
    xcnn_addrs(a, 5)
    xcnn_need(p, 4, "graph op")
    var kind = p[3]
    if kind < 0 or kind > GRAPH_OP_LSTM:
        raise Error("x_cnn graph op: kind in 0..6")
    var n = p[0]
    var F = p[1]
    var nnz = p[2]
    var t = C.csr(a[4], n, F, nnz, 0)
    if kind == GRAPH_OP_LSTM:
        C.sage_lstm(a, 0, n, F, nnz, xcnn_lstm_steps(p))
        return n * F
    var naux = 2 * n * F if graph_op_reads_csr(kind) else n
    var va = read_f32(a[0], n * F)
    var vb = read_f32(a[1], n * F) if graph_op_backward(kind) else va.copy()
    var aux = read_f32(a[2], naux)
    var po = f32_ptr(a[3])
    var pa = f32_ptr(a[2])
    var r = C.graph_op(va, vb, aux, t[0], t[1], kind)
    copy_f32(r.unsafe_ptr(), po, n * F)
    copy_f32(r.unsafe_ptr().unsafe_offset(n * F), pa, naux)
    return n * F


def csr_build_run[C: XcnnGraphColumn](a: List[Int], p: List[Int]) raises -> Int:
    """a = [rows, cols, csr, order]: the CSR view of an edge list. params =
    [n, nnz]. Returns n + 1 + 2 * nnz."""
    xcnn_addrs(a, 4)
    xcnn_need(p, 2, "csr_build")
    var n = p[0]
    var nnz = p[1]
    if n <= 0 or nnz < 0:
        raise Error("x_cnn csr_build: positive n and nnz >= 0 required")
    var pc = xcnn_i32(a[2])
    var rows = xcnn_i32(a[0]) if nnz > 0 else pc
    var cols = xcnn_i32(a[1]) if nnz > 0 else pc
    var order = xcnn_i32(a[3]) if nnz > 0 else pc
    C.csr_build(rows, cols, nnz, n, pc, order)
    return n + 1 + 2 * nnz


def perm_gather_run[C: XcnnGraphColumn](a: List[Int], p: List[Int]) raises -> Int:
    """out[i] = src[idx[i]]: a = [src f32, idx i32, out f32], params =
    [n_src, n]. Returns n."""
    xcnn_need(p, 2, "perm_gather")
    var n_src = p[0]
    var n = p[1]
    if n < 0 or n_src < 0:
        raise Error("x_cnn perm_gather: n >= 0 required")
    if n == 0:
        return 0
    xcnn_addrs(a, 3)
    C.perm_gather(xcnn_f32(a[0]), xcnn_i32(a[1]), xcnn_f32(a[2]), n_src, n)
    return n


def vals_t_run[C: XcnnGraphColumn](a: List[Int], p: List[Int]) raises -> Int:
    """`_Graph.vals_t`: a = [vals_f f32, order_f i32, order_t i32, out f32],
    params = [nnz]. Returns nnz."""
    xcnn_need(p, 1, "vals_t")
    var nnz = p[0]
    if nnz < 0:
        raise Error("x_cnn vals_t: nnz >= 0 required")
    if nnz == 0:
        return 0
    xcnn_addrs(a, 4)
    C.vals_t(xcnn_f32(a[0]), xcnn_i32(a[1]), xcnn_i32(a[2]), xcnn_f32(a[3]), nnz)
    return nnz


def gcn_loops_run[C: XcnnGraphColumn](a: List[Int], p: List[Int]) raises -> Int:
    """GCN's remaining self loops: a = [src, dst (int32 [nnz]), w (float32
    [nnz]), src_out, dst_out (int32 [nnz + n]), w_out (float32 [nnz + n])];
    params = [n, nnz, improved]. Returns K: the outputs' first K + n slots are
    the edge list."""
    xcnn_need(p, 3, "gcn_loops")
    var n = p[0]
    var nnz = p[1]
    var fill = Float32(2.0) if p[2] != 0 else Float32(1.0)
    if n <= 0 or nnz < 0 or len(a) != 6:
        raise Error("x_cnn gcn_loops: addrs [src, dst, w, src_out, dst_out, w_out], positive n and nnz >= 0 required")
    var so = xcnn_i32(a[3])
    var dso = xcnn_i32(a[4])
    var wo = xcnn_f32(a[5])
    var src = xcnn_i32(a[0]) if nnz > 0 else so
    var dst = xcnn_i32(a[1]) if nnz > 0 else so
    var w = xcnn_f32(a[2]) if nnz > 0 else wo
    return C.gcn_loops(src, dst, w, nnz, n, fill, so, dso, wo)


def gcn_backward_t_run[C: XcnnGraphColumn](a: List[Int], p: List[Int]) raises -> Int:
    """GCNConv's backward on the tape in one call (autograd/rules_graph.mojo, autograd/rules_graph_host.mojo): 13
    addresses; params = [n, d, f, nnz, bias, dx resident, ones resident(, resident)] (the host form's last three 0)."""
    xcnn_addrs(a, 13)
    xcnn_need(p, 2, "gcn backward")
    C.gcn_backward(a, p)
    return p[0] * p[1]


def sage_backward_t_run[C: XcnnGraphColumn](a: List[Int], p: List[Int]) raises -> Int:
    """SAGEConv's backward on the tape in one call (the same files): autograd/graph_tape.mojo `sage_cfg`'s addresses and
    params."""
    xcnn_need(p, 2, "sage backward")
    C.sage_backward(a, p)
    return p[0] * p[1]
