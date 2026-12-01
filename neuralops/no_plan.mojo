# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed program of the neural-operator family (lane nf-neural-ops, 2026-12-01): what RUN reads, on either
column, and the builders that write it once per call on the host (the door, bindings/neuralops_door.mojo, calls
them in UNPACK; the native checks call them directly).

ONE PROGRAM, TWO COLUMNS. A program is a table of float32 buffers, a table of int32 buffers and a list of steps
(neuralops/no_body.mojo has the step codes and the meaning of every argument). Its words (Int64):
  [0] NO_MAGIC, [1] float buffers F, [2] int buffers I, [3] steps S,
  then F x (length, kind, address), I x (length, address), S x NO_STEP_WORDS:
  (op, p0 .. p4, q0, q1, n0 .. n7, c0 bits, c1 bits).
A buffer's kind: SCRATCH (made by the runner, zero filled), INPUT (caller memory, read only, alive for the call),
OUTPUT (caller memory the runner fills: zero filled first on the host, downloaded whole from the device). An int
buffer is always an input (the graph views the builders made, owned by the job). Every float word a step reads is a
caller's input, a buffer an earlier step wrote, or a coefficient made HERE (c0, c1) by one rounding of a float64
expression of the caller's parameters, so both columns read the same words.

THE GRAPH (`NoGraph`, integer work once per call, before RUN): the edge list as the caller gave it (PyTorch
Geometric's edge_index, row 0 the sources, row 1 the targets), each index checked against the node count; the
self-loop rule of the layer (GCN: add_remaining_self_loops, a node's existing loop keeps its weight, the last in edge
order; GAT: remove_self_loops then add_self_loops; SAGE, GIN and the message-passing network: the edges as given);
then the two CSR views (neuralops/no_body.mojo), each by two stable counting passes (by the other end, then by the
row), so the slots of a row are in ascending (other end, edge id) order. The views are the same words on every
column: no float is read.
"""
from std.memory import bitcast
from neuralops.no_body import (
    NO_ZERO, NO_LINEAR, NO_ACT_BACK, NO_LINEAR_DX, NO_LINEAR_DW, NO_LINEAR_DB, NO_AGG, NO_MEAN_SCALE, NO_GCN_DEG,
    NO_GCN_NORM, NO_ADD_BIAS, NO_HEAD_DOT, NO_EDGE_SCORE, NO_EDGE_SOFTMAX, NO_EDGE_DOT, NO_EDGE_SOFTMAX_BACK,
    NO_HEAD_OUTER_ADD, NO_HEAD_ATT_GRAD, NO_HEAD_MEAN, NO_HEAD_SPREAD, NO_EDGE_MSG, NO_GATHER_ROWS, NO_COPY, NO_R2C,
    NO_C2R, NO_SPEC_MUL, NO_SPEC_GRAD, NO_SPEC_DX, NO_SPEC_DW, NO_ATOM_FEAT, NO_BOND_FEAT, NO_FFT, NO_OP_LAST,
    NO_ACT_NONE, NO_ACT_RELU, NO_BIAS_NONE, NO_BIAS_COLUMN, NO_BIAS_SCALAR, NO_AGG_SUM, NO_AGG_COEF, NO_AGG_MEAN,
    NO_AGG_EDGE, NO_FFT_FORWARD, NO_FFT_INVERSE, NO_FFT_INVERSE_UNSCALED,
)
from chem.neuralops_features import NO_ATOM_FEATURES, NO_BOND_FEATURES

comptime NO_MAGIC = 0x4E4F5031  # "NOP1"
comptime NO_HEAD = 4
comptime NO_STEP_WORDS = 18

comptime NO_BUF_SCRATCH = 0
comptime NO_BUF_INPUT = 1
comptime NO_BUF_OUTPUT = 2

#: The self-loop rules of `no_graph_build`.
comptime NO_LOOPS_KEEP = 0
comptime NO_LOOPS_REMAINING = 1
comptime NO_LOOPS_REPLACE = 2

#: No buffer.
comptime NO_NONE = -1


struct NoStep(Copyable, Movable):
    """One step while it is built (neuralops/no_body.mojo `no_step_point` names each slot per code)."""
    var op: Int
    var p: List[Int]
    var q0: Int
    var q1: Int
    var n: List[Int]
    var c0: Float32
    var c1: Float32

    def __init__(out self, op: Int):
        self.op = op
        self.p = List[Int](length=5, fill=NO_NONE)
        self.q0 = NO_NONE
        self.q1 = NO_NONE
        self.n = List[Int](length=8, fill=0)
        self.c0 = Float32(0)
        self.c1 = Float32(0)


struct NoProgram(Movable):
    """The buffers and steps of one call (module docstring)."""
    var f_len: List[Int]
    var f_kind: List[Int]
    var f_addr: List[Int]
    var i_len: List[Int]
    var i_addr: List[Int]
    var steps: List[Int64]

    def __init__(out self):
        self.f_len = List[Int]()
        self.f_kind = List[Int]()
        self.f_addr = List[Int]()
        self.i_len = List[Int]()
        self.i_addr = List[Int]()
        self.steps = List[Int64]()

    def _f(mut self, length: Int, kind: Int, addr: Int) -> Int:
        self.f_len.append(length if length > 0 else 1)
        self.f_kind.append(kind)
        self.f_addr.append(addr)
        return len(self.f_len) - 1

    def scratch(mut self, length: Int) -> Int:
        return self._f(length, NO_BUF_SCRATCH, 0)

    def input(mut self, length: Int, addr: Int) -> Int:
        return self._f(length, NO_BUF_INPUT, addr)

    def output(mut self, length: Int, addr: Int) -> Int:
        return self._f(length, NO_BUF_OUTPUT, addr)

    def ints(mut self, length: Int, addr: Int) -> Int:
        self.i_len.append(length if length > 0 else 1)
        self.i_addr.append(addr)
        return len(self.i_len) - 1

    def push(mut self, s: NoStep):
        self.steps.append(Int64(s.op))
        for k in range(5):  # driver-loop: over the step's buffer slots
            self.steps.append(Int64(s.p[k]))
        self.steps.append(Int64(s.q0))
        self.steps.append(Int64(s.q1))
        for k in range(8):  # driver-loop: over the step's size words
            self.steps.append(Int64(s.n[k]))
        self.steps.append(Int64(Int(bitcast[DType.uint32](s.c0))))
        self.steps.append(Int64(Int(bitcast[DType.uint32](s.c1))))

    def step_count(self) -> Int:
        return len(self.steps) // NO_STEP_WORDS

    def step_word(self, s: Int, k: Int) -> Int:
        return Int(self.steps[s * NO_STEP_WORDS + k])

    def step_coef(self, s: Int, k: Int) -> Float32:
        return bitcast[DType.float32](UInt32(Int(self.steps[s * NO_STEP_WORDS + k])))

    def words(self) -> List[Int64]:
        var w = List[Int64]()
        w.append(Int64(NO_MAGIC))
        w.append(Int64(len(self.f_len)))
        w.append(Int64(len(self.i_len)))
        w.append(Int64(self.step_count()))
        for b in range(len(self.f_len)):  # driver-loop: over the program's buffers
            w.append(Int64(self.f_len[b]))
            w.append(Int64(self.f_kind[b]))
            w.append(Int64(self.f_addr[b]))
        for b in range(len(self.i_len)):  # driver-loop: over the program's int buffers
            w.append(Int64(self.i_len[b]))
            w.append(Int64(self.i_addr[b]))
        for k in range(len(self.steps)):  # driver-loop: over the step words
            w.append(self.steps[k])
        return w^


def _word(addr: Int, i: Int) -> Int:
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr)
    return Int(p[i])


def no_program_read(addr: Int, count: Int) raises -> NoProgram:
    """The program at `addr` (the door's words, alive for the call), its invariants checked again: every buffer id
    a step names exists, every step code is known, every address of an input or output is set."""
    if count < NO_HEAD or _word(addr, 0) != NO_MAGIC:
        raise Error("RuntimeError: neuralops program: bad header")
    var nf = _word(addr, 1)
    var ni = _word(addr, 2)
    var ns = _word(addr, 3)
    if nf < 0 or ni < 0 or ns < 0 or count != NO_HEAD + 3 * nf + 2 * ni + ns * NO_STEP_WORDS:
        raise Error("RuntimeError: neuralops program: " + String(count) + " words do not match its tables")
    var p = NoProgram()
    var at = NO_HEAD
    for _ in range(nf):  # driver-loop: over the program's buffers
        var length = _word(addr, at)
        var kind = _word(addr, at + 1)
        var a = _word(addr, at + 2)
        if length < 1 or kind < NO_BUF_SCRATCH or kind > NO_BUF_OUTPUT or (kind != NO_BUF_SCRATCH and a == 0):
            raise Error("RuntimeError: neuralops program: a bad buffer")
        _ = p._f(length, kind, a)
        at += 3
    for _ in range(ni):  # driver-loop: over the program's int buffers
        var length = _word(addr, at)
        var a = _word(addr, at + 1)
        if length < 1 or a == 0:
            raise Error("RuntimeError: neuralops program: a bad int buffer")
        _ = p.ints(length, a)
        at += 2
    for s in range(ns):  # driver-loop: over the program's steps
        var op = _word(addr, at)
        if op < 1 or op > NO_OP_LAST:
            raise Error("RuntimeError: neuralops program: unknown step " + String(op))
        for k in range(1, 6):  # driver-loop: over the step's buffer slots
            var b = _word(addr, at + k)
            if b < NO_NONE or b >= nf:
                raise Error("RuntimeError: neuralops program: step " + String(s) + " names no buffer " + String(b))
        for k in range(6, 8):  # driver-loop: over the step's int buffer slots
            var b = _word(addr, at + k)
            if b < NO_NONE or b >= ni:
                raise Error("RuntimeError: neuralops program: step " + String(s) + " names no int buffer")
        for k in range(NO_STEP_WORDS):  # driver-loop: over the step words
            p.steps.append(Int64(_word(addr, at + k)))
        at += NO_STEP_WORDS
    return p^


# ---------------------------------------------------------------- the graph (integer work, once per call)


struct NoGraph(Movable):
    """The edge list and its two CSR views (module docstring), and GCN's per-edge weights in edge order."""
    var n: Int
    var e: Int
    var edges: List[Int32]
    var tgt: List[Int32]
    var src: List[Int32]
    var w: List[Float32]

    def __init__(out self, n: Int):
        self.n = n
        self.e = 0
        self.edges = List[Int32]()
        self.tgt = List[Int32]()
        self.src = List[Int32]()
        self.w = List[Float32]()

    def edges_addr(self) -> Int:
        return Int(self.edges.unsafe_ptr())

    def tgt_addr(self) -> Int:
        return Int(self.tgt.unsafe_ptr())

    def src_addr(self) -> Int:
        return Int(self.src.unsafe_ptr())

    def w_addr(self) -> Int:
        return Int(self.w.unsafe_ptr())


def _csr(rows: List[Int32], cols: List[Int32], n: Int) -> List[Int32]:
    """[rowptr (n + 1) | col (e) | eid (e)]: the edges by row, a row's slots in ascending (col, edge id) order: a
    stable counting pass by column, then one by row (each pass keeps the order of equal keys)."""
    var e = len(rows)
    var out = List[Int32](length=n + 1 + 2 * e, fill=Int32(0))
    var cnt = List[Int](length=n + 1, fill=0)
    var by_col = List[Int](length=e if e > 0 else 1, fill=0)
    # admission: counting passes over the edge list, once per call before RUN (integer only: the same views on
    # every column; the device never sees an unsorted edge)
    for k in range(e):  # admission: the edges, in id order
        cnt[Int(cols[k]) + 1] += 1
    for c in range(n):  # admission: the prefix of the counts
        cnt[c + 1] += cnt[c]
    for k in range(e):  # admission: the edges, in id order (stable)
        var c = Int(cols[k])
        by_col[cnt[c]] = k
        cnt[c] += 1
    for r in range(n + 1):  # admission: reset the counts
        cnt[r] = 0
    for k in range(e):  # admission: the edges
        cnt[Int(rows[k]) + 1] += 1
    for r in range(n):  # admission: the prefix of the counts
        cnt[r + 1] += cnt[r]
    for r in range(n + 1):  # admission: the row pointers
        out[r] = Int32(cnt[r])
    for t in range(e):  # admission: the edges in column order (stable by row)
        var k = by_col[t]
        var r = Int(rows[k])
        var at = cnt[r]
        cnt[r] += 1
        out[n + 1 + at] = cols[k]
        out[n + 1 + e + at] = Int32(k)
    return out^


def no_graph_build(src_addr: Int, dst_addr: Int, e_in: Int, n: Int, loops: Int, weight_addr: Int,
                   fill: Float32) raises -> NoGraph:
    """The graph of one call: `e_in` edges with int64 sources at `src_addr` and targets at `dst_addr` (row 0 and
    row 1 of the caller's edge_index), each checked to lie in [0, n); the self-loop rule `loops`; edge weights from
    `weight_addr` (float32, one per input edge; 0 for none: every weight 1) with `fill` the weight of an added loop.
    Copies and integer work only."""
    var sp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src_addr)
    var dp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_addr)
    var wp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=weight_addr)
    var g = NoGraph(n)
    var s_list = List[Int32]()
    var d_list = List[Int32]()
    for k in range(e_in):  # admission: the caller's edges, checked once
        var s = Int(sp[k])
        var d = Int(dp[k])
        if s < 0 or s >= n or d < 0 or d >= n:
            raise Error("ValueError: edge " + String(k) + " joins node " + String(s) + " to node " + String(d)
                        + "; the graph has " + String(n) + " nodes")
        if loops != NO_LOOPS_KEEP and s == d:
            continue
        s_list.append(Int32(s))
        d_list.append(Int32(d))
        g.w.append(wp[k] if weight_addr != 0 else Float32(1))
    if loops != NO_LOOPS_KEEP:
        var kept = len(s_list)
        for i in range(n):  # admission: one loop per node, in node order
            s_list.append(Int32(i))
            d_list.append(Int32(i))
            g.w.append(fill)
        if loops == NO_LOOPS_REMAINING and weight_addr != 0:
            for k in range(e_in):  # admission: an existing loop's weight (the last in edge order wins)
                if Int(sp[k]) == Int(dp[k]):
                    g.w[kept + Int(sp[k])] = wp[k]
    g.e = len(s_list)
    for k in range(g.e):  # admission: the edge list [src | dst]
        g.edges.append(s_list[k])
    for k in range(g.e):  # admission
        g.edges.append(d_list[k])
    if g.e == 0:
        # an edgeless graph: the edge list keeps one unread word per row so its buffer has an address
        g.edges.append(Int32(0))
        g.edges.append(Int32(0))
    g.tgt = _csr(d_list, s_list, n)
    g.src = _csr(s_list, d_list, n)
    if len(g.w) == 0:
        g.w.append(Float32(0))
    return g^


@fieldwise_init
struct NoGraphIds(ImplicitlyCopyable, Movable):
    """The program's ids of a graph's buffers."""
    var edges: Int
    var tgt: Int
    var src: Int
    var w: Int


def no_graph_ids(mut p: NoProgram, g: NoGraph) -> NoGraphIds:
    var edges = p.ints(len(g.edges), g.edges_addr())
    var tgt = p.ints(len(g.tgt), g.tgt_addr())
    var src = p.ints(len(g.src), g.src_addr())
    var w = p.input(len(g.w), g.w_addr())
    return NoGraphIds(edges, tgt, src, w)


# ---------------------------------------------------------------- step helpers


def st_linear(mut p: NoProgram, x: Int, w: Int, b: Int, y: Int, add: Int, rows: Int, fin: Int, fout: Int,
              bias: Int, act: Int, ldx: Int):
    var s = NoStep(NO_LINEAR)
    s.p[0] = x
    s.p[1] = w
    s.p[2] = b
    s.p[3] = y
    s.p[4] = add
    s.n[0] = rows
    s.n[1] = fin
    s.n[2] = fout
    s.n[3] = bias if b != NO_NONE else NO_BIAS_NONE
    s.n[4] = act
    s.n[5] = 1 if add != NO_NONE else 0
    s.n[6] = ldx
    p.push(s)


def st_act_back(mut p: NoProgram, g: Int, y: Int, dst: Int, count: Int, act: Int):
    var s = NoStep(NO_ACT_BACK)
    s.p[0] = g
    s.p[1] = y
    s.p[2] = dst
    s.n[0] = count
    s.n[1] = act
    p.push(s)


def st_dx(mut p: NoProgram, g: Int, w: Int, dx: Int, rows: Int, fin: Int, fout: Int, acc: Bool):
    var s = NoStep(NO_LINEAR_DX)
    s.p[0] = g
    s.p[1] = w
    s.p[2] = dx
    s.n[0] = rows
    s.n[1] = fin
    s.n[2] = fout
    s.n[3] = 1 if acc else 0
    p.push(s)


def st_dw(mut p: NoProgram, g: Int, x: Int, dw: Int, rows: Int, fin: Int, fout: Int, acc: Bool, ldx: Int):
    var s = NoStep(NO_LINEAR_DW)
    s.p[0] = g
    s.p[1] = x
    s.p[2] = dw
    s.n[0] = rows
    s.n[1] = fin
    s.n[2] = fout
    s.n[3] = 1 if acc else 0
    s.n[6] = ldx
    p.push(s)


def st_db(mut p: NoProgram, g: Int, db: Int, rows: Int, fout: Int, acc: Bool):
    var s = NoStep(NO_LINEAR_DB)
    s.p[0] = g
    s.p[2] = db
    s.n[0] = rows
    s.n[2] = fout
    s.n[3] = 1 if acc else 0
    p.push(s)


def st_agg(mut p: NoProgram, h: Int, vals: Int, y: Int, self_in: Int, csr: Int, rows: Int, f_count: Int, mode: Int,
           heads: Int, acc: Bool, nnz: Int, c_self: Float32):
    var s = NoStep(NO_AGG)
    s.p[0] = h
    s.p[1] = vals
    s.p[2] = y
    s.p[3] = self_in
    s.q0 = csr
    s.n[0] = rows
    s.n[1] = f_count
    s.n[2] = mode
    s.n[3] = heads
    s.n[4] = 1 if self_in != NO_NONE else 0
    s.n[5] = 1 if acc else 0
    s.n[6] = nnz
    s.c0 = c_self
    p.push(s)


def st_simple(mut p: NoProgram, op: Int, a: Int, b: Int, dst: Int, n0: Int, n1: Int, n2: Int):
    """A step whose arguments are p0, p1, p2 and n0 .. n2 (copies, the head and edge steps)."""
    var s = NoStep(op)
    s.p[0] = a
    s.p[1] = b
    s.p[2] = dst
    s.n[0] = n0
    s.n[1] = n1
    s.n[2] = n2
    p.push(s)


def st_edges(mut p: NoProgram, op: Int, a: Int, b: Int, dst: Int, extra: Int, edges: Int, csr: Int, n0: Int,
             n1: Int, n2: Int, n4: Int, nnz: Int, slope: Float32):
    """A graph step that reads the edge list (q1) and / or a CSR view (q0)."""
    var s = NoStep(op)
    s.p[0] = a
    s.p[1] = b
    s.p[2] = dst
    s.p[3] = extra
    s.q0 = csr
    s.q1 = edges
    s.n[0] = n0
    s.n[1] = n1
    s.n[2] = n2
    s.n[4] = n4
    s.n[6] = nnz
    s.c0 = slope
    p.push(s)


def st_fft(mut p: NoProgram, src: Int, dst: Int, lines: Int, length: Int, kind: Int):
    var s = NoStep(NO_FFT)
    s.p[0] = src
    s.p[2] = dst
    s.n[0] = lines
    s.n[1] = length
    s.n[2] = kind
    p.push(s)


# ---------------------------------------------------------------- the graph convolutions


def no_build_gcn(mut p: NoProgram, g: NoGraph, x: Int, w: Int, b: Int, y: Int, fin: Int, fout: Int,
                 normalize: Bool):
    """GCNConv forward: z = x W^T; y = A_hat z (A_hat = D^-1/2 (A + loops) D^-1/2 when `normalize`, else the edge
    weights), in the target view's slot order; y += bias. (PyG: lin, propagate, bias.)"""
    var ids = no_graph_ids(p, g)
    var n = g.n
    var vals = ids.w
    if normalize:
        var dis = p.scratch(n)
        var norm = p.scratch(g.e)
        st_edges(p, NO_GCN_DEG, ids.w, NO_NONE, dis, NO_NONE, NO_NONE, ids.tgt, n, 0, 0, 0, g.e, Float32(0))
        st_edges(p, NO_GCN_NORM, ids.w, dis, norm, NO_NONE, ids.edges, NO_NONE, g.e, 0, 0, 0, 0, Float32(0))
        vals = norm
    var z = p.scratch(n * fout)
    st_linear(p, x, w, NO_NONE, z, NO_NONE, n, fin, fout, NO_BIAS_NONE, NO_ACT_NONE, fin)
    st_agg(p, z, vals, y, NO_NONE, ids.tgt, n, fout, NO_AGG_COEF, 1, False, g.e, Float32(0))
    if b != NO_NONE:
        st_simple(p, NO_ADD_BIAS, y, b, y, n, fout, 0)


def no_build_gcn_backward(mut p: NoProgram, g: NoGraph, go: Int, x: Int, w: Int, dx: Int, dw: Int, db: Int,
                          fin: Int, fout: Int, normalize: Bool):
    """GCNConv backward: db = the column sums of g; dz = A_hat^T g (the SOURCE view, the same coefficients);
    dW = dz^T x; dx = dz W."""
    var ids = no_graph_ids(p, g)
    var n = g.n
    var vals = ids.w
    if normalize:
        var dis = p.scratch(n)
        var norm = p.scratch(g.e)
        st_edges(p, NO_GCN_DEG, ids.w, NO_NONE, dis, NO_NONE, NO_NONE, ids.tgt, n, 0, 0, 0, g.e, Float32(0))
        st_edges(p, NO_GCN_NORM, ids.w, dis, norm, NO_NONE, ids.edges, NO_NONE, g.e, 0, 0, 0, 0, Float32(0))
        vals = norm
    if db != NO_NONE:
        st_db(p, go, db, n, fout, False)
    var dz = p.scratch(n * fout)
    st_agg(p, go, vals, dz, NO_NONE, ids.src, n, fout, NO_AGG_COEF, 1, False, g.e, Float32(0))
    st_dw(p, dz, x, dw, n, fin, fout, False, fin)
    st_dx(p, dz, w, dx, n, fin, fout, False)


def no_build_sage(mut p: NoProgram, g: NoGraph, x: Int, wl: Int, bl: Int, wr: Int, y: Int, fin: Int, fout: Int):
    """SAGEConv (mean aggregation, root weight) forward: a = the mean of the sources' x over the target view;
    t = x W_r^T; y = (a W_l^T + b_l) + t (PyG: lin_l(aggr), then + lin_r(x))."""
    var ids = no_graph_ids(p, g)
    var n = g.n
    var a = p.scratch(n * fin)
    st_agg(p, x, NO_NONE, a, NO_NONE, ids.tgt, n, fin, NO_AGG_MEAN, 1, False, g.e, Float32(0))
    var t = p.scratch(n * fout)
    st_linear(p, x, wr, NO_NONE, t, NO_NONE, n, fin, fout, NO_BIAS_NONE, NO_ACT_NONE, fin)
    st_linear(p, a, wl, bl, y, t, n, fin, fout, NO_BIAS_COLUMN, NO_ACT_NONE, fin)


def no_build_sage_backward(mut p: NoProgram, g: NoGraph, go: Int, x: Int, wl: Int, wr: Int, dx: Int, dwl: Int,
                           dbl: Int, dwr: Int, fin: Int, fout: Int):
    """SAGEConv backward: db_l = sums of g; dW_l = g^T a; dW_r = g^T x; dx = g W_r, then + the mean's transpose
    of g W_l (scaled by 1 / count on the target rows, folded over the SOURCE view)."""
    var ids = no_graph_ids(p, g)
    var n = g.n
    var a = p.scratch(n * fin)
    st_agg(p, x, NO_NONE, a, NO_NONE, ids.tgt, n, fin, NO_AGG_MEAN, 1, False, g.e, Float32(0))
    if dbl != NO_NONE:
        st_db(p, go, dbl, n, fout, False)
    st_dw(p, go, a, dwl, n, fin, fout, False, fin)
    st_dw(p, go, x, dwr, n, fin, fout, False, fin)
    st_dx(p, go, wr, dx, n, fin, fout, False)
    var da = p.scratch(n * fin)
    st_dx(p, go, wl, da, n, fin, fout, False)
    var sc = p.scratch(n * fin)
    var s = NoStep(NO_MEAN_SCALE)
    s.p[0] = da
    s.p[2] = sc
    s.q0 = ids.tgt
    s.n[0] = n
    s.n[1] = fin
    p.push(s)
    st_agg(p, sc, NO_NONE, dx, NO_NONE, ids.src, n, fin, NO_AGG_SUM, 1, True, g.e, Float32(0))


def no_build_gin(mut p: NoProgram, g: NoGraph, x: Int, w1: Int, b1: Int, w2: Int, b2: Int, y: Int, fin: Int,
                 hidden: Int, fout: Int, one_eps: Float32):
    """GINConv with nn = Linear, ReLU, Linear: h = sum of the sources' x + (1 + eps) x; y = nn(h)."""
    var ids = no_graph_ids(p, g)
    var n = g.n
    var h = p.scratch(n * fin)
    st_agg(p, x, NO_NONE, h, x, ids.tgt, n, fin, NO_AGG_SUM, 1, False, g.e, one_eps)
    var t = p.scratch(n * hidden)
    st_linear(p, h, w1, b1, t, NO_NONE, n, fin, hidden, NO_BIAS_COLUMN, NO_ACT_RELU, fin)
    st_linear(p, t, w2, b2, y, NO_NONE, n, hidden, fout, NO_BIAS_COLUMN, NO_ACT_NONE, hidden)


def no_build_gin_backward(mut p: NoProgram, g: NoGraph, go: Int, x: Int, w1: Int, b1: Int, w2: Int, dx: Int,
                          dw1: Int, db1: Int, dw2: Int, db2: Int, fin: Int, hidden: Int, fout: Int, one_eps: Float32):
    """GINConv backward: the MLP's backward (ReLU read from its output), then dx = sum over the SOURCE view of dh
    + (1 + eps) dh."""
    var ids = no_graph_ids(p, g)
    var n = g.n
    var h = p.scratch(n * fin)
    st_agg(p, x, NO_NONE, h, x, ids.tgt, n, fin, NO_AGG_SUM, 1, False, g.e, one_eps)
    var t = p.scratch(n * hidden)
    st_linear(p, h, w1, b1, t, NO_NONE, n, fin, hidden, NO_BIAS_COLUMN, NO_ACT_RELU, fin)
    st_db(p, go, db2, n, fout, False)
    st_dw(p, go, t, dw2, n, hidden, fout, False, hidden)
    var dt = p.scratch(n * hidden)
    st_dx(p, go, w2, dt, n, hidden, fout, False)
    var dt2 = p.scratch(n * hidden)
    st_act_back(p, dt, t, dt2, n * hidden, NO_ACT_RELU)
    st_db(p, dt2, db1, n, hidden, False)
    st_dw(p, dt2, h, dw1, n, fin, hidden, False, fin)
    var dh = p.scratch(n * fin)
    st_dx(p, dt2, w1, dh, n, fin, hidden, False)
    st_agg(p, dh, NO_NONE, dx, dh, ids.src, n, fin, NO_AGG_SUM, 1, False, g.e, one_eps)


def _gat_forward_parts(mut p: NoProgram, ids: NoGraphIds, n: Int, e: Int, x: Int, w: Int, att_s: Int, att_d: Int,
                       fin: Int, heads: Int, width: Int, slope: Float32) -> Tuple[Int, Int, Int, Int, Int]:
    """z = x W^T; a_src, a_dst; the scores s (leaky ReLU); alpha (softmax per target and head). Returns the ids
    (z, a_src, a_dst, s, alpha)."""
    var hw = heads * width
    var z = p.scratch(n * hw)
    st_linear(p, x, w, NO_NONE, z, NO_NONE, n, fin, hw, NO_BIAS_NONE, NO_ACT_NONE, fin)
    var a_s = p.scratch(n * heads)
    var a_d = p.scratch(n * heads)
    st_simple(p, NO_HEAD_DOT, z, att_s, a_s, n, heads, width)
    st_simple(p, NO_HEAD_DOT, z, att_d, a_d, n, heads, width)
    var s = p.scratch(e * heads)
    st_edges(p, NO_EDGE_SCORE, a_s, a_d, s, NO_NONE, ids.edges, NO_NONE, e, heads, 0, 0, 0, slope)
    var alpha = p.scratch(e * heads)
    st_edges(p, NO_EDGE_SOFTMAX, s, NO_NONE, alpha, NO_NONE, NO_NONE, ids.tgt, n, heads, 0, 0, e, Float32(0))
    return (z, a_s, a_d, s, alpha)


def no_build_gat(mut p: NoProgram, g: NoGraph, x: Int, w: Int, att_s: Int, att_d: Int, b: Int, y: Int, fin: Int,
                 heads: Int, width: Int, concat: Bool, slope: Float32):
    """GATConv forward (PyG, dropout 0): the heads' attention-weighted sums of z over the target view; concatenated
    (n, heads * width), or their mean (n, width); then + bias."""
    var ids = no_graph_ids(p, g)
    var n = g.n
    var parts = _gat_forward_parts(p, ids, n, g.e, x, w, att_s, att_d, fin, heads, width, slope)
    var z = parts[0]
    var alpha = parts[4]
    var hw = heads * width
    if concat:
        st_agg(p, z, alpha, y, NO_NONE, ids.tgt, n, hw, NO_AGG_COEF, heads, False, g.e, Float32(0))
        if b != NO_NONE:
            st_simple(p, NO_ADD_BIAS, y, b, y, n, hw, 0)
    else:
        var o = p.scratch(n * hw)
        st_agg(p, z, alpha, o, NO_NONE, ids.tgt, n, hw, NO_AGG_COEF, heads, False, g.e, Float32(0))
        st_simple(p, NO_HEAD_MEAN, o, NO_NONE, y, n, heads, width)
        if b != NO_NONE:
            st_simple(p, NO_ADD_BIAS, y, b, y, n, width, 0)


def no_build_gat_backward(mut p: NoProgram, g: NoGraph, go: Int, x: Int, w: Int, att_s: Int, att_d: Int, dx: Int,
                          dw: Int, datt_s: Int, datt_d: Int, db: Int, fin: Int, heads: Int, width: Int, concat: Bool,
                          slope: Float32):
    """GATConv backward (module docstring of neuralops/no_body.mojo for each step): the bias, the head mean, the
    attention coefficients' gradient (edge dots), the softmax and leaky ReLU backward, the gradients of a_src and
    a_dst (edge folds over the SOURCE and TARGET views), dz = the transposed attention fold + the two outer terms,
    the attention vectors' gradients, then the projection's."""
    var ids = no_graph_ids(p, g)
    var n = g.n
    var e = g.e
    var hw = heads * width
    var parts = _gat_forward_parts(p, ids, n, e, x, w, att_s, att_d, fin, heads, width, slope)
    var z = parts[0]
    var s = parts[3]
    var alpha = parts[4]
    var gh = go
    if db != NO_NONE:
        st_db(p, go, db, n, hw if concat else width, False)
    if not concat:
        gh = p.scratch(n * hw)
        st_simple(p, NO_HEAD_SPREAD, go, NO_NONE, gh, n, heads, width)
    var d = p.scratch(e * heads)
    st_edges(p, NO_EDGE_DOT, gh, z, d, NO_NONE, ids.edges, NO_NONE, e, heads, width, 0, 0, Float32(0))
    var dpre = p.scratch(e * heads)
    st_edges(p, NO_EDGE_SOFTMAX_BACK, alpha, d, dpre, s, NO_NONE, ids.tgt, n, heads, 0, 0, e, slope)
    var da_s = p.scratch(n * heads)
    var da_d = p.scratch(n * heads)
    st_agg(p, dpre, NO_NONE, da_s, NO_NONE, ids.src, n, heads, NO_AGG_EDGE, 1, False, e, Float32(0))
    st_agg(p, dpre, NO_NONE, da_d, NO_NONE, ids.tgt, n, heads, NO_AGG_EDGE, 1, False, e, Float32(0))
    var dz = p.scratch(n * hw)
    st_agg(p, gh, alpha, dz, NO_NONE, ids.src, n, hw, NO_AGG_COEF, heads, False, e, Float32(0))
    st_simple(p, NO_HEAD_OUTER_ADD, da_s, att_s, dz, n, heads, width)
    st_simple(p, NO_HEAD_OUTER_ADD, da_d, att_d, dz, n, heads, width)
    st_simple(p, NO_HEAD_ATT_GRAD, da_s, z, datt_s, n, heads, width)
    st_simple(p, NO_HEAD_ATT_GRAD, da_d, z, datt_d, n, heads, width)
    st_dw(p, dz, x, dw, n, fin, hw, False, fin)
    st_dx(p, dz, w, dx, n, fin, hw, False)


# ---------------------------------------------------------------- the message-passing network


struct NoMolecules(Movable):
    """A batch of molecules as the network reads it: the packed atom columns, the directed edge list's bond types
    and the molecule view (rows = molecules, cols = their atoms), plus the per-atom molecule index."""
    var atoms: Int
    var molecules: Int
    var atom_cols: List[Int32]
    var bond_types: List[Int32]
    var mol_csr: List[Int32]
    var mol_of: List[Int32]

    def __init__(out self):
        self.atoms = 0
        self.molecules = 0
        self.atom_cols = List[Int32]()
        self.bond_types = List[Int32]()
        self.mol_csr = List[Int32]()
        self.mol_of = List[Int32]()


def no_molecules_build(atom_ptr: Int, m: Int, atomic_num: Int, charge: Int, arom: Int, hs: Int, a: Int,
                       bond_type: Int, b: Int) raises -> NoMolecules:
    """The network's view of the chem family's batched graph (int32 columns at the given addresses): the four atom
    columns packed, each bond's type once per direction (forward edge first: the edge list `no_graph_build` reads
    is [begin | end] then [end | begin]), and the molecule CSR [atom_ptr | atom ids | atom ids]. Copies only."""
    var ap = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=atom_ptr)
    var zp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=atomic_num)
    var cp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=charge)
    var rp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=arom)
    var hp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=hs)
    var tp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=bond_type)
    var mol = NoMolecules()
    mol.atoms = a
    mol.molecules = m
    if Int(ap[0]) != 0 or Int(ap[m]) != a:
        raise Error("ValueError: atom_ptr must run from 0 to the atom count " + String(a))
    for k in range(m):  # admission: the molecules' atom ranges
        if Int(ap[k + 1]) < Int(ap[k]):
            raise Error("ValueError: atom_ptr must not decrease (molecule " + String(k) + ")")
    for k in range(a):  # admission: the packed atom columns
        mol.atom_cols.append(zp[k])
    for k in range(a):  # admission
        mol.atom_cols.append(cp[k])
    for k in range(a):  # admission
        mol.atom_cols.append(rp[k])
    for k in range(a):  # admission
        mol.atom_cols.append(hp[k])
    for _ in range(2):  # admission: the bond types, once per direction
        for k in range(b):  # admission
            mol.bond_types.append(tp[k])
    for k in range(m + 1):  # admission: the molecule view's row pointers
        mol.mol_csr.append(ap[k])
    for _ in range(2):  # admission: its columns and slot ids (both the atom ids)
        for k in range(a):  # admission
            mol.mol_csr.append(Int32(k))
    for k in range(m):  # admission: each atom's molecule
        for _ in range(Int(ap[k]), Int(ap[k + 1])):  # admission
            mol.mol_of.append(Int32(k))
    if len(mol.mol_of) == 0:
        mol.mol_of.append(Int32(0))
    if len(mol.bond_types) == 0:
        mol.bond_types.append(Int32(0))
    return mol^


@fieldwise_init
struct NoMpnnIds(ImplicitlyCopyable, Movable):
    """The program ids of the network's nine parameters (PyTorch state_dict names in the Python module)."""
    var w_in: Int
    var b_in: Int
    var w_mh: Int
    var w_me: Int
    var b_m: Int
    var w_uh: Int
    var w_um: Int
    var b_u: Int
    var w_out: Int
    var b_out: Int


def _mpnn_forward(mut p: NoProgram, g: NoGraph, ids: NoGraphIds, mol_cols: Int, bond_types: Int, mol_csr: Int,
                  w: NoMpnnIds, hidden: Int, steps: Int, out_features: Int, y: Int, m: Int) -> List[Int]:
    """The forward of `no_build_mpnn`; returns the ids it made: [x, ea, le, r, h_0 .. h_T, m_1 .. m_T, a_1 .. a_T]."""
    var n = g.n
    var e = g.e
    var x = p.scratch(n * NO_ATOM_FEATURES)
    var feat = NoStep(NO_ATOM_FEAT)
    feat.q0 = mol_cols
    feat.p[2] = x
    feat.n[0] = n
    p.push(feat)
    var ea = p.scratch(e * NO_BOND_FEATURES)
    var bf = NoStep(NO_BOND_FEAT)
    bf.q0 = bond_types
    bf.p[2] = ea
    bf.n[0] = e
    p.push(bf)
    var le = p.scratch(e * hidden)
    st_linear(p, ea, w.w_me, w.b_m, le, NO_NONE, e, NO_BOND_FEATURES, hidden, NO_BIAS_COLUMN, NO_ACT_NONE,
              NO_BOND_FEATURES)
    var hs = List[Int]()
    var ms = List[Int]()
    var aggs = List[Int]()
    var h0 = p.scratch(n * hidden)
    st_linear(p, x, w.w_in, w.b_in, h0, NO_NONE, n, NO_ATOM_FEATURES, hidden, NO_BIAS_COLUMN, NO_ACT_RELU,
              NO_ATOM_FEATURES)
    hs.append(h0)
    var lh = p.scratch(n * hidden)
    var u = p.scratch(n * hidden)
    for t in range(steps):  # driver-loop: over the message-passing steps (step t + 1 reads step t)
        var h = hs[t]
        st_linear(p, h, w.w_mh, NO_NONE, lh, NO_NONE, n, hidden, hidden, NO_BIAS_NONE, NO_ACT_NONE, hidden)
        var msg = p.scratch(e * hidden)
        var es = NoStep(NO_EDGE_MSG)
        es.p[0] = lh
        es.p[1] = le
        es.p[2] = msg
        es.q1 = ids.edges
        es.n[0] = e
        es.n[1] = hidden
        es.n[4] = NO_ACT_RELU
        p.push(es)
        ms.append(msg)
        var a = p.scratch(n * hidden)
        st_agg(p, msg, NO_NONE, a, NO_NONE, ids.tgt, n, hidden, NO_AGG_EDGE, 1, False, e, Float32(0))
        aggs.append(a)
        st_linear(p, h, w.w_uh, NO_NONE, u, NO_NONE, n, hidden, hidden, NO_BIAS_NONE, NO_ACT_NONE, hidden)
        var h1 = p.scratch(n * hidden)
        st_linear(p, a, w.w_um, w.b_u, h1, u, n, hidden, hidden, NO_BIAS_COLUMN, NO_ACT_RELU, hidden)
        hs.append(h1)
    var r = p.scratch(m * hidden)
    st_agg(p, hs[steps], NO_NONE, r, NO_NONE, mol_csr, m, hidden, NO_AGG_SUM, 1, False, n, Float32(0))
    st_linear(p, r, w.w_out, w.b_out, y, NO_NONE, m, hidden, out_features, NO_BIAS_COLUMN, NO_ACT_NONE, hidden)
    var made: List[Int] = [x, ea, le, r]
    for k in range(len(hs)):  # driver-loop: over the kept states
        made.append(hs[k])
    for k in range(len(ms)):  # driver-loop: over the kept messages
        made.append(ms[k])
    for k in range(len(aggs)):  # driver-loop: over the kept aggregates
        made.append(aggs[k])
    return made^


def no_build_mpnn(mut p: NoProgram, g: NoGraph, mol: NoMolecules, w: NoMpnnIds, hidden: Int, steps: Int,
                  out_features: Int, y: Int):
    """The molecular message-passing network forward (docs/families/neuralops.md "mpnn"):
      x = the atom features, ea = the bond features (chem/neuralops_features.mojo);
      le = ea W_me^T + b_m (once); h_0 = relu(x W_in^T + b_in);
      for t = 1 .. T: m_e = relu(h_{t-1}[src_e] W_mh^T + le_e); a_i = the sum of the messages into i (target view);
                      h_t = relu((a W_um^T + b_u) + h_{t-1} W_uh^T);
      r = the sum of h_T over each molecule's atoms; y = r W_out^T + b_out."""
    var ids = no_graph_ids(p, g)
    var cols = p.ints(len(mol.atom_cols), Int(mol.atom_cols.unsafe_ptr()))
    var types = p.ints(len(mol.bond_types), Int(mol.bond_types.unsafe_ptr()))
    var mcsr = p.ints(len(mol.mol_csr), Int(mol.mol_csr.unsafe_ptr()))
    _ = _mpnn_forward(p, g, ids, cols, types, mcsr, w, hidden, steps, out_features, y, mol.molecules)


@fieldwise_init
struct NoMpnnGrads(ImplicitlyCopyable, Movable):
    """The program ids of the nine parameter gradients (outputs)."""
    var w_in: Int
    var b_in: Int
    var w_mh: Int
    var w_me: Int
    var b_m: Int
    var w_uh: Int
    var w_um: Int
    var b_u: Int
    var w_out: Int
    var b_out: Int


def no_build_mpnn_backward(mut p: NoProgram, g: NoGraph, mol: NoMolecules, w: NoMpnnIds, d: NoMpnnGrads, go: Int,
                           hidden: Int, steps: Int, out_features: Int):
    """The network's parameter gradients for the output gradient `go` (molecules, out_features): the forward
    again (its states kept), then the steps in reverse; a weight shared by the T steps accumulates its gradient over
    them, t = T first (existing + new)."""
    var ids = no_graph_ids(p, g)
    var cols = p.ints(len(mol.atom_cols), Int(mol.atom_cols.unsafe_ptr()))
    var types = p.ints(len(mol.bond_types), Int(mol.bond_types.unsafe_ptr()))
    var mcsr = p.ints(len(mol.mol_csr), Int(mol.mol_csr.unsafe_ptr()))
    var mof = p.ints(len(mol.mol_of), Int(mol.mol_of.unsafe_ptr()))
    var n = g.n
    var e = g.e
    var m = mol.molecules
    var y = p.scratch(m * out_features)
    var made = _mpnn_forward(p, g, ids, cols, types, mcsr, w, hidden, steps, out_features, y, m)
    var x = made[0]
    var ea = made[1]
    var r = made[3]
    var h_at = 4
    var m_at = 4 + steps + 1
    var a_at = m_at + steps
    st_db(p, go, d.b_out, m, out_features, False)
    st_dw(p, go, r, d.w_out, m, hidden, out_features, False, hidden)
    var dr = p.scratch(m * hidden)
    st_dx(p, go, w.w_out, dr, m, hidden, out_features, False)
    var dh = p.scratch(n * hidden)
    var gather = NoStep(NO_GATHER_ROWS)
    gather.p[0] = dr
    gather.p[2] = dh
    gather.q1 = mof
    gather.n[0] = n
    gather.n[1] = hidden
    p.push(gather)
    var dpre = p.scratch(n * hidden)
    var da = p.scratch(n * hidden)
    var dm = p.scratch(e * hidden)
    var dmpre = p.scratch(e * hidden)
    var dlh = p.scratch(n * hidden)
    var acc = False
    var t = steps
    while t >= 1:  # driver-loop: over the message-passing steps, last first
        var h_t = made[h_at + t]
        var h_prev = made[h_at + t - 1]
        var msg = made[m_at + t - 1]
        var agg = made[a_at + t - 1]
        st_act_back(p, dh, h_t, dpre, n * hidden, NO_ACT_RELU)
        st_db(p, dpre, d.b_u, n, hidden, acc)
        st_dw(p, dpre, agg, d.w_um, n, hidden, hidden, acc, hidden)
        st_dw(p, dpre, h_prev, d.w_uh, n, hidden, hidden, acc, hidden)
        st_dx(p, dpre, w.w_um, da, n, hidden, hidden, False)
        # the messages' gradient: dm_e = da[dst_e] (the edge list's second row: offset e), then the ReLU
        var gm = NoStep(NO_GATHER_ROWS)
        gm.p[0] = da
        gm.p[2] = dm
        gm.q1 = ids.edges
        gm.n[0] = e
        gm.n[1] = hidden
        gm.n[2] = e
        p.push(gm)
        st_act_back(p, dm, msg, dmpre, e * hidden, NO_ACT_RELU)
        st_db(p, dmpre, d.b_m, e, hidden, acc)
        st_dw(p, dmpre, ea, d.w_me, e, NO_BOND_FEATURES, hidden, acc, NO_BOND_FEATURES)
        st_agg(p, dmpre, NO_NONE, dlh, NO_NONE, ids.src, n, hidden, NO_AGG_EDGE, 1, False, e, Float32(0))
        st_dw(p, dlh, h_prev, d.w_mh, n, hidden, hidden, acc, hidden)
        # dh for step t - 1: through the update's h term, then the message term
        st_dx(p, dpre, w.w_uh, dh, n, hidden, hidden, False)
        st_dx(p, dlh, w.w_mh, dh, n, hidden, hidden, True)
        acc = True
        t -= 1
    var h0 = made[h_at]
    st_act_back(p, dh, h0, dpre, n * hidden, NO_ACT_RELU)
    st_db(p, dpre, d.b_in, n, hidden, False)
    st_dw(p, dpre, x, d.w_in, n, NO_ATOM_FEATURES, hidden, False, NO_ATOM_FEATURES)
    # with steps == 0 the shared weights take no gradient: their outputs keep the runner's zero fill


# ---------------------------------------------------------------- the spectral convolution (1-D)


def no_build_spectral(mut p: NoProgram, x: Int, w: Int, y: Int, batch: Int, cin: Int, cout: Int, n: Int,
                      modes: Int):
    """SpectralConv1d forward (pde/neuralops_spectral.mojo): R2C, the forward DFT of the B Cin lines, the mode
    product with its mirrored conjugates, the inverse DFT (scaled 1 / N), the real part."""
    var xc = p.scratch(2 * batch * cin * n)
    var xf = p.scratch(2 * batch * cin * n)
    var yf = p.scratch(2 * batch * cout * n)
    var yc = p.scratch(2 * batch * cout * n)
    st_simple(p, NO_R2C, x, NO_NONE, xc, batch * cin * n, 0, 0)
    st_fft(p, xc, xf, batch * cin, n, NO_FFT_FORWARD)
    var s = NoStep(NO_SPEC_MUL)
    s.p[0] = xf
    s.p[1] = w
    s.p[2] = yf
    s.n[0] = batch
    s.n[1] = cin
    s.n[2] = cout
    s.n[3] = n
    s.n[4] = modes
    p.push(s)
    st_fft(p, yf, yc, batch * cout, n, NO_FFT_INVERSE)
    st_simple(p, NO_C2R, yc, NO_NONE, y, batch * cout * n, 0, 0)


def no_build_spectral_backward(mut p: NoProgram, go: Int, x: Int, w: Int, dx: Int, dw: Int, batch: Int, cin: Int,
                               cout: Int, n: Int, modes: Int):
    """SpectralConv1d backward (pde/neuralops_spectral.mojo): G = DFT(g); Gamma (the words c0 = 1 / N and
    c1 = 2 / N made here, each one rounding of a float64 quotient); X = DFT(x); dW = sum_b Gamma conj(X);
    dX = sum_o Gamma conj(W), zero above the modes; dx = the real part of the unscaled inverse DFT of dX."""
    var gc = p.scratch(2 * batch * cout * n)
    var gf = p.scratch(2 * batch * cout * n)
    st_simple(p, NO_R2C, go, NO_NONE, gc, batch * cout * n, 0, 0)
    st_fft(p, gc, gf, batch * cout, n, NO_FFT_FORWARD)
    var gam = p.scratch(2 * batch * cout * modes)
    var s = NoStep(NO_SPEC_GRAD)
    s.p[0] = gf
    s.p[2] = gam
    s.n[0] = batch
    s.n[2] = cout
    s.n[3] = n
    s.n[4] = modes
    s.c0 = Float32(Float64(1) / Float64(n))
    s.c1 = Float32(Float64(2) / Float64(n))
    p.push(s)
    var xc = p.scratch(2 * batch * cin * n)
    var xf = p.scratch(2 * batch * cin * n)
    st_simple(p, NO_R2C, x, NO_NONE, xc, batch * cin * n, 0, 0)
    st_fft(p, xc, xf, batch * cin, n, NO_FFT_FORWARD)
    var sw = NoStep(NO_SPEC_DW)
    sw.p[0] = gam
    sw.p[1] = xf
    sw.p[2] = dw
    sw.n[0] = batch
    sw.n[1] = cin
    sw.n[2] = cout
    sw.n[3] = n
    sw.n[4] = modes
    p.push(sw)
    var dxf = p.scratch(2 * batch * cin * n)
    var sx = NoStep(NO_SPEC_DX)
    sx.p[0] = gam
    sx.p[1] = w
    sx.p[2] = dxf
    sx.n[0] = batch
    sx.n[1] = cin
    sx.n[2] = cout
    sx.n[3] = n
    sx.n[4] = modes
    p.push(sx)
    var dxc = p.scratch(2 * batch * cin * n)
    st_fft(p, dxf, dxc, batch * cin, n, NO_FFT_INVERSE_UNSCALED)
    st_simple(p, NO_C2R, dxc, NO_NONE, dx, batch * cin * n, 0, 0)


# ---------------------------------------------------------------- DeepONet


def no_build_deeponet(mut p: NoProgram, u: Int, yq: Int, bw: List[Int], bb: List[Int], bdims: List[Int],
                      tw: List[Int], tb: List[Int], tdims: List[Int], bias: Int, out: Int, batch: Int, points: Int,
                      act: Int) -> List[Int]:
    """DeepONet forward (DeepXDE's DeepONet, unstacked): the branch net on u (batch, sensors), its hidden layers
    activated and its last layer linear; the trunk net on the query points (points, dims), EVERY layer activated;
    out[b, q] = sum_k branch[b, k] trunk[q, k] + bias (one scalar). `bdims` / `tdims` are the layer widths, the
    input width first. Returns the ids of every layer output, branch then trunk."""
    var made = List[Int]()
    var h = u
    var nb = len(bw)
    for l in range(nb):  # driver-loop: over the branch layers
        var o = p.scratch(batch * bdims[l + 1])
        st_linear(p, h, bw[l], bb[l], o, NO_NONE, batch, bdims[l], bdims[l + 1], NO_BIAS_COLUMN,
                  act if l < nb - 1 else NO_ACT_NONE, bdims[l])
        made.append(o)
        h = o
    var t = yq
    var nt = len(tw)
    for l in range(nt):  # driver-loop: over the trunk layers
        var o = p.scratch(points * tdims[l + 1])
        st_linear(p, t, tw[l], tb[l], o, NO_NONE, points, tdims[l], tdims[l + 1], NO_BIAS_COLUMN, act, tdims[l])
        made.append(o)
        t = o
    var width = bdims[nb]
    st_linear(p, h, t, bias, out, NO_NONE, batch, width, points, NO_BIAS_SCALAR, NO_ACT_NONE, width)
    return made^


def no_build_deeponet_backward(mut p: NoProgram, go: Int, u: Int, yq: Int, bw: List[Int], bb: List[Int],
                               bdims: List[Int], tw: List[Int], tb: List[Int], tdims: List[Int], bias: Int,
                               dbw: List[Int], dbb: List[Int], dtw: List[Int], dtb: List[Int], dbias: Int, batch: Int,
                               points: Int, act: Int):
    """DeepONet backward: the head (dbias = the sum of g; d branch = g trunk; d trunk = g^T branch), then each net's
    layers in reverse (the activation's backward read from the layer's output)."""
    var out = p.scratch(batch * points)
    var made = no_build_deeponet(p, u, yq, bw, bb, bdims, tw, tb, tdims, bias, out, batch, points, act)
    var nb = len(bw)
    var nt = len(tw)
    var hb = made[nb - 1]
    var ht = made[nb + nt - 1]
    var width = bdims[nb]
    st_db(p, go, dbias, batch * points, 1, False)
    var dhb = p.scratch(batch * width)
    st_dx(p, go, ht, dhb, batch, width, points, False)
    var dht = p.scratch(points * width)
    st_dw(p, go, hb, dht, batch, width, points, False, width)
    var gcur = dht
    var l = nt - 1
    while l >= 0:  # driver-loop: over the trunk layers, last first
        var o = made[nb + l]
        var dpre = p.scratch(points * tdims[l + 1])
        st_act_back(p, gcur, o, dpre, points * tdims[l + 1], act)
        var inp = yq if l == 0 else made[nb + l - 1]
        st_dw(p, dpre, inp, dtw[l], points, tdims[l], tdims[l + 1], False, tdims[l])
        st_db(p, dpre, dtb[l], points, tdims[l + 1], False)
        if l > 0:
            var dprev = p.scratch(points * tdims[l])
            st_dx(p, dpre, tw[l], dprev, points, tdims[l], tdims[l + 1], False)
            gcur = dprev
        l -= 1
    gcur = dhb
    l = nb - 1
    while l >= 0:  # driver-loop: over the branch layers, last first
        var o = made[l]
        var dpre = gcur
        if l < nb - 1:
            dpre = p.scratch(batch * bdims[l + 1])
            st_act_back(p, gcur, o, dpre, batch * bdims[l + 1], act)
        var inp = u if l == 0 else made[l - 1]
        st_dw(p, dpre, inp, dbw[l], batch, bdims[l], bdims[l + 1], False, bdims[l])
        st_db(p, dpre, dbb[l], batch, bdims[l + 1], False)
        if l > 0:
            var dprev = p.scratch(batch * bdims[l])
            st_dx(p, dpre, bw[l], dprev, batch, bdims[l], bdims[l + 1], False)
            gcur = dprev
        l -= 1
