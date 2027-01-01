# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed program of the neural-operator family (lane nf-neural-ops, 2026-12-01; round 2): what RUN reads, on
either column, and the builders that write it once per call on the host (the door, bindings/neuralops_door.mojo,
calls them in UNPACK; the native checks call them directly). A builder writes WORDS only: it reads no value of any
input, so nothing a step computes is computed on the host.

ONE PROGRAM, TWO COLUMNS. A program is a table of float32 buffers, a table of int32 buffers and a list of steps
(neuralops/no_body.mojo has the step codes and the meaning of every argument). Its words (Int64):
  [0] NO_MAGIC, [1] float buffers F, [2] int buffers I, [3] steps S,
  then F x (length, kind, address), I x (length, kind, address), S x NO_STEP_WORDS:
  (op, p0 .. p4, q0 .. q3, n0 .. n7, c0 bits, c1 bits).
A buffer's kind: SCRATCH (made by the runner, zero filled), INPUT (caller memory, read only, alive for the call),
OUTPUT (float only: caller memory the runner fills: zero filled first on the host, downloaded whole from the
device). Every float word a step reads is a caller's input, a buffer an earlier step wrote, or a coefficient made
HERE (c0, c1) by one rounding of a float64 expression of the caller's parameters, so both columns read the same
words.

THE GRAPH (`no_graph_steps`, round 2): the views are built by steps on the column that runs the program
(neuralops/no_graph_build.mojo: the edge list with the layer's self-loop rule, a bitonic sort per view, a binary
search per row, the per-edge weights). The loops over the sort's stages are the program's driver loops (a function
of the edge count only).
"""
from std.memory import bitcast
from neuralops.no_body import (
    NO_ZERO, NO_LINEAR, NO_ACT_BACK, NO_LINEAR_DX, NO_LINEAR_DW, NO_LINEAR_DB, NO_AGG, NO_MEAN_SCALE, NO_GCN_DEG,
    NO_GCN_NORM, NO_ADD_BIAS, NO_HEAD_DOT, NO_EDGE_SCORE, NO_EDGE_SOFTMAX, NO_EDGE_DOT, NO_EDGE_SOFTMAX_BACK,
    NO_HEAD_OUTER_ADD, NO_HEAD_ATT_GRAD, NO_HEAD_MEAN, NO_HEAD_SPREAD, NO_EDGE_MATVEC, NO_GATHER_ROWS, NO_COPY,
    NO_R2C, NO_C2R, NO_SPEC_MUL, NO_SPEC_GRAD, NO_SPEC_DX, NO_SPEC_DW, NO_ATOM_FEAT, NO_BOND_FEAT, NO_FFT,
    NO_G_PREP, NO_G_PERM_INIT, NO_G_BITONIC, NO_G_ROWPTR, NO_G_FILL, NO_G_WEIGHT, NO_M_EDGES, NO_M_MOLCSR,
    NO_M_MOLOF, NO_EDGE_MATVEC_T, NO_EDGE_OUTER, NO_GRU_GATE, NO_GRU_GATE_BACK, NO_GRU_DGH, NO_LSTM_GATE, NO_LSTM_DC,
    NO_LSTM_GATE_BACK, NO_GATE_MUL, NO_NODE_DOT, NO_MOL_SOFTMAX, NO_MOL_SOFTMAX_BACK, NO_NODE_SCALE_GATHER,
    NO_COPY_COLS, NO_ADD, NO_SPEC2_MUL, NO_SPEC2_GRAD, NO_SPEC2_DX, NO_SPEC2_DW, NO_OP_LAST,
    NO_SPEC3_MUL, NO_SPEC3_GRAD, NO_SPEC3_DX, NO_SPEC3_DW,
    NO_ACT_NONE, NO_ACT_RELU, NO_BIAS_NONE, NO_BIAS_COLUMN, NO_BIAS_SCALAR, NO_AGG_SUM, NO_AGG_COEF, NO_AGG_MEAN,
    NO_AGG_EDGE, NO_FFT_FORWARD, NO_FFT_INVERSE, NO_FFT_INVERSE_UNSCALED,
)
from neuralops.no_graph_build import G_VIEW_TARGET, G_VIEW_SOURCE
from chem.neuralops_features import NO_ATOM_FEATURES, NO_BOND_FEATURES
from pde.neuralops_spectral import spec3_sides

comptime NO_MAGIC = 0x4E4F5032  # "NOP2" (round 2: int buffer kinds, four int slots per step)
comptime NO_HEAD = 4
comptime NO_STEP_WORDS = 20

comptime NO_BUF_SCRATCH = 0
comptime NO_BUF_INPUT = 1
comptime NO_BUF_OUTPUT = 2
#: (lane w913) an input and an output whose address is device memory on the session's queue: read, or written and
#: published, where it lies (neuralops/device/no_device.mojo). Never in a program of the host column.
comptime NO_BUF_INPUT_THERE = 3
comptime NO_BUF_OUTPUT_THERE = 4

#: The self-loop rules of `no_graph_steps` (neuralops/no_graph_build.mojo G_LOOPS_*).
comptime NO_LOOPS_KEEP = 0
comptime NO_LOOPS_REMAINING = 1
comptime NO_LOOPS_REPLACE = 2

#: No buffer.
comptime NO_NONE = -1


struct NoStep(Copyable, Movable):
    """One step while it is built (neuralops/no_body.mojo `no_step_point` names each slot per code)."""
    var op: Int
    var p: List[Int]
    var q: List[Int]
    var n: List[Int]
    var c0: Float32
    var c1: Float32

    def __init__(out self, op: Int):
        self.op = op
        self.p = List[Int](length=5, fill=NO_NONE)
        self.q = List[Int](length=4, fill=NO_NONE)
        self.n = List[Int](length=8, fill=0)
        self.c0 = Float32(0)
        self.c1 = Float32(0)


struct NoProgram(Movable):
    """The buffers and steps of one call (module docstring)."""
    var f_len: List[Int]
    var f_kind: List[Int]
    var f_addr: List[Int]
    var i_len: List[Int]
    var i_kind: List[Int]
    var i_addr: List[Int]
    var steps: List[Int64]

    def __init__(out self):
        self.f_len = List[Int]()
        self.f_kind = List[Int]()
        self.f_addr = List[Int]()
        self.i_len = List[Int]()
        self.i_kind = List[Int]()
        self.i_addr = List[Int]()
        self.steps = List[Int64]()

    def _f(mut self, length: Int, kind: Int, addr: Int) -> Int:
        self.f_len.append(length if length > 0 else 1)
        self.f_kind.append(kind)
        self.f_addr.append(addr)
        return len(self.f_len) - 1

    def _i(mut self, length: Int, kind: Int, addr: Int) -> Int:
        self.i_len.append(length if length > 0 else 1)
        self.i_kind.append(kind)
        self.i_addr.append(addr)
        return len(self.i_len) - 1

    def scratch(mut self, length: Int) -> Int:
        return self._f(length, NO_BUF_SCRATCH, 0)

    def input(mut self, length: Int, addr: Int, there: Bool = False) -> Int:
        """A float32 input: caller memory, or (`there`) device memory."""
        return self._f(length, NO_BUF_INPUT_THERE if there else NO_BUF_INPUT, addr)

    def output(mut self, length: Int, addr: Int, there: Bool = False) -> Int:
        """A float32 output: caller memory, or (`there`) device memory."""
        return self._f(length, NO_BUF_OUTPUT_THERE if there else NO_BUF_OUTPUT, addr)

    def ints(mut self, length: Int, addr: Int) -> Int:
        """An int32 input (caller memory)."""
        return self._i(length, NO_BUF_INPUT, addr)

    def iscratch(mut self, length: Int) -> Int:
        """An int32 buffer the runner makes (zero filled) and the steps fill."""
        return self._i(length, NO_BUF_SCRATCH, 0)

    def push(mut self, s: NoStep):
        self.steps.append(Int64(s.op))
        for k in range(5):  # driver-loop: over the step's buffer slots
            self.steps.append(Int64(s.p[k]))
        for k in range(4):  # driver-loop: over the step's int buffer slots
            self.steps.append(Int64(s.q[k]))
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
            w.append(Int64(self.i_kind[b]))
            w.append(Int64(self.i_addr[b]))
        for k in range(len(self.steps)):  # driver-loop: over the step words
            w.append(self.steps[k])
        return w^


def _word(addr: Int, i: Int) -> Int:
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr)
    return Int(p[unsafe_offset=i])


def no_program_read(addr: Int, count: Int) raises -> NoProgram:
    """The program at `addr` (the door's words, alive for the call), its invariants checked again: every buffer id
    a step names exists, every step code is known, every address of an input or output is set."""
    if count < NO_HEAD or _word(addr, 0) != NO_MAGIC:
        raise Error("RuntimeError: neuralops program: bad header")
    var nf = _word(addr, 1)
    var ni = _word(addr, 2)
    var ns = _word(addr, 3)
    if nf < 0 or ni < 0 or ns < 0 or count != NO_HEAD + 3 * nf + 3 * ni + ns * NO_STEP_WORDS:
        raise Error("RuntimeError: neuralops program: " + String(count) + " words do not match its tables")
    var p = NoProgram()
    var at = NO_HEAD
    for _ in range(nf):  # driver-loop: over the program's buffers
        var length = _word(addr, at)
        var kind = _word(addr, at + 1)
        var a = _word(addr, at + 2)
        if length < 1 or kind < NO_BUF_SCRATCH or kind > NO_BUF_OUTPUT_THERE or (kind != NO_BUF_SCRATCH and a == 0):
            raise Error("RuntimeError: neuralops program: a bad buffer")
        _ = p._f(length, kind, a)
        at += 3
    for _ in range(ni):  # driver-loop: over the program's int buffers
        var length = _word(addr, at)
        var kind = _word(addr, at + 1)
        var a = _word(addr, at + 2)
        if length < 1 or (kind != NO_BUF_SCRATCH and kind != NO_BUF_INPUT) or (kind == NO_BUF_INPUT and a == 0):
            raise Error("RuntimeError: neuralops program: a bad int buffer")
        _ = p._i(length, kind, a)
        at += 3
    for s in range(ns):  # driver-loop: over the program's steps
        var op = _word(addr, at)
        if op < 1 or op > NO_OP_LAST:
            raise Error("RuntimeError: neuralops program: unknown step " + String(op))
        for k in range(1, 6):  # driver-loop: over the step's buffer slots
            var b = _word(addr, at + k)
            if b < NO_NONE or b >= nf:
                raise Error("RuntimeError: neuralops program: step " + String(s) + " names no buffer " + String(b))
        for k in range(6, 10):  # driver-loop: over the step's int buffer slots
            var b = _word(addr, at + k)
            if b < NO_NONE or b >= ni:
                raise Error("RuntimeError: neuralops program: step " + String(s) + " names no int buffer")
        for k in range(NO_STEP_WORDS):  # driver-loop: over the step words
            p.steps.append(Int64(_word(addr, at + k)))
        at += NO_STEP_WORDS
    return p^


# ---------------------------------------------------------------- the graph views (steps, on the running column)


@fieldwise_init
struct NoGraphIds(ImplicitlyCopyable, Movable):
    """The program's ids of a graph's buffers: the edge list [src (cap) | dst (cap)], the two views, the per-edge
    weights, and the edge capacity (the caller's edges plus the added loops)."""
    var edges: Int
    var tgt: Int
    var src: Int
    var w: Int
    var cap: Int


def _sort_view(mut p: NoProgram, edges: Int, drop: Int, csr: Int, perm: Int, n: Int, cap: Int, pw: Int, view: Int):
    """One view: the permutation's start, the bitonic network (stage sizes k = 2, 4, .. pw; distances j = k / 2 ..
    1), the row pointers and the slots."""
    var init = NoStep(NO_G_PERM_INIT)
    init.q[0] = perm
    init.n[0] = pw
    init.n[1] = cap
    p.push(init)
    var k = 2
    while k <= pw:  # driver-loop: over the sort's stage sizes (a function of the edge count)
        var j = k // 2
        while j >= 1:  # driver-loop: over the stage's distances
            var s = NoStep(NO_G_BITONIC)
            s.q[0] = perm
            s.q[1] = edges
            s.q[2] = drop
            s.n[0] = pw
            s.n[1] = j
            s.n[2] = k
            s.n[3] = cap
            s.n[4] = view
            s.n[5] = n
            p.push(s)
            j = j // 2
        k = k * 2
    var rp = NoStep(NO_G_ROWPTR)
    rp.q[0] = perm
    rp.q[1] = edges
    rp.q[2] = drop
    rp.q[3] = csr
    rp.n[0] = n
    rp.n[1] = cap
    rp.n[2] = view
    p.push(rp)
    var fl = NoStep(NO_G_FILL)
    fl.q[0] = perm
    fl.q[1] = edges
    fl.q[3] = csr
    fl.n[0] = cap
    fl.n[2] = view
    fl.n[3] = n
    p.push(fl)


def no_gcn_loops(add_self_loops: Bool, normalize: Bool) -> Int:
    """gcn_conv's self-loop rule: PyG's GCNConv adds the remaining self loops inside gcn_norm only (normalize=True);
    otherwise the edges are kept as given. The door and the oracle check (checks/native_tests/oracle_neuralops.mojo)
    both ask here (lane oracle-G6, 2026-12-04: moved verbatim out of bindings/neuralops_door.mojo)."""
    return NO_LOOPS_REMAINING if (add_self_loops and normalize) else NO_LOOPS_KEEP


def no_gcn_fill(improved: Bool) -> Float32:
    """The weight of an added self loop: 2 when `improved`, else 1."""
    return Float32(2) if improved else Float32(1)


def no_gat_loops(add_self_loops: Bool) -> Int:
    """gat_conv's self-loop rule: PyG's GATConv removes the existing self loops and adds one per node."""
    return NO_LOOPS_REPLACE if add_self_loops else NO_LOOPS_KEEP


def no_gin_one_eps(eps: Float64) -> Float32:
    """gin_conv's 1 + eps: one rounding of the float64 sum to float32 (the coefficient word both columns read)."""
    return Float32(1.0 + eps)


def no_graph_steps(mut p: NoProgram, n: Int, e_in: Int, ei: Int, loops: Int, w_in: Int, fill: Float32) -> NoGraphIds:
    """The steps that build a graph's views from the int32 edge list `ei` ([src (e_in) | dst (e_in)], the caller's
    edge_index, checked by the door) under the self-loop rule `loops`, with the per-edge weights from `w_in` (one
    float32 per input edge; NO_NONE: every weight 1) and `fill` the weight of an added loop."""
    var extra = n if loops != NO_LOOPS_KEEP else 0
    var cap = e_in + extra
    var pw = 1
    while pw < cap:  # driver-loop: the sort's power-of-two size
        pw = pw * 2
    var edges = p.iscratch(2 * cap)
    var drop = p.iscratch(cap)
    var perm_t = p.iscratch(pw)
    var perm_s = p.iscratch(pw)
    var tgt = p.iscratch(n + 1 + 2 * cap)
    var src = p.iscratch(n + 1 + 2 * cap)
    var prep = NoStep(NO_G_PREP)
    prep.q[0] = ei
    prep.q[1] = edges
    prep.q[2] = drop
    prep.n[0] = cap
    prep.n[1] = e_in
    prep.n[2] = loops
    p.push(prep)
    _sort_view(p, edges, drop, tgt, perm_t, n, cap, pw, G_VIEW_TARGET)
    _sort_view(p, edges, drop, src, perm_s, n, cap, pw, G_VIEW_SOURCE)
    var w = p.scratch(cap)
    var ws = NoStep(NO_G_WEIGHT)
    ws.p[0] = w_in
    ws.p[2] = w
    ws.q[0] = perm_t
    ws.q[1] = edges
    ws.q[2] = drop
    ws.n[0] = cap
    ws.n[1] = e_in
    ws.n[3] = n
    ws.n[4] = loops
    ws.n[5] = 1 if w_in != NO_NONE else 0
    ws.c0 = fill
    p.push(ws)
    return NoGraphIds(edges, tgt, src, w, cap)


# ---------------------------------------------------------------- step helpers


def st_linear(mut p: NoProgram, x: Int, w: Int, b: Int, y: Int, add: Int, rows: Int, fin: Int, fout: Int,
              bias: Int, act: Int, ldx: Int, addend_first: Int = 0):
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
    s.n[7] = addend_first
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
           heads: Int, acc: Bool, nnz: Int, c_self: Float32, mean_after: Int = 0):
    var s = NoStep(NO_AGG)
    s.p[0] = h
    s.p[1] = vals
    s.p[2] = y
    s.p[3] = self_in
    s.q[0] = csr
    s.n[0] = rows
    s.n[1] = f_count
    s.n[2] = mode
    s.n[3] = heads
    s.n[4] = 1 if self_in != NO_NONE else 0
    s.n[5] = 1 if acc else 0
    s.n[6] = nnz
    s.n[7] = mean_after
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
    s.q[0] = csr
    s.q[1] = edges
    s.n[0] = n0
    s.n[1] = n1
    s.n[2] = n2
    s.n[4] = n4
    s.n[6] = nnz
    s.c0 = slope
    p.push(s)


def st_cell(mut p: NoProgram, op: Int, a: Int, b: Int, c: Int, d: Int, e: Int, rows: Int, width: Int):
    """A cell step over rows x width (neuralops/no_cells.mojo): p0 .. p4 as the code names them."""
    var s = NoStep(op)
    s.p[0] = a
    s.p[1] = b
    s.p[2] = c
    s.p[3] = d
    s.p[4] = e
    s.n[0] = rows
    s.n[1] = width
    p.push(s)


def st_cols(mut p: NoProgram, x: Int, y: Int, rows: Int, cols: Int, src_width: Int, dst_width: Int, src_off: Int,
            dst_off: Int, acc: Bool):
    var s = NoStep(NO_COPY_COLS)
    s.p[0] = x
    s.p[2] = y
    s.n[0] = rows
    s.n[1] = cols
    s.n[2] = src_width
    s.n[3] = dst_width
    s.n[4] = src_off
    s.n[5] = dst_off
    s.n[6] = 1 if acc else 0
    p.push(s)


def st_fft(mut p: NoProgram, src: Int, dst: Int, lines: Int, length: Int, kind: Int, rows: Int = 0,
           temp: Int = NO_NONE):
    """A DFT step: 1-D along the last axis (rows 0), or 2-D over (rows, length) through `temp`."""
    var s = NoStep(NO_FFT)
    s.p[0] = src
    s.p[1] = temp
    s.p[2] = dst
    s.n[0] = lines
    s.n[1] = length
    s.n[2] = kind
    s.n[3] = rows
    p.push(s)


def st_fft_lead(mut p: NoProgram, src: Int, dst: Int, lines: Int, lead: Int, inner: Int, kind: Int):
    """A DFT step along the leading axis of `lines` blocks of (lead, inner)."""
    var s = NoStep(NO_FFT)
    s.p[0] = src
    s.p[2] = dst
    s.n[0] = lines
    s.n[1] = inner
    s.n[2] = kind
    s.n[3] = lead
    s.n[4] = 1
    p.push(s)


# ---------------------------------------------------------------- the graph convolutions


def no_build_gcn(mut p: NoProgram, g: NoGraphIds, n: Int, x: Int, w: Int, b: Int, y: Int, fin: Int, fout: Int,
                 normalize: Bool):
    """GCNConv forward: z = x W^T; y = A_hat z (A_hat = D^-1/2 (A + loops) D^-1/2 when `normalize`, else the edge
    weights), in the target view's slot order; y += bias. (PyG: lin, propagate, bias.)"""
    var vals = g.w
    if normalize:
        var dis = p.scratch(n)
        var norm = p.scratch(g.cap)
        st_edges(p, NO_GCN_DEG, g.w, NO_NONE, dis, NO_NONE, NO_NONE, g.tgt, n, 0, 0, 0, g.cap, Float32(0))
        st_edges(p, NO_GCN_NORM, g.w, dis, norm, NO_NONE, g.edges, NO_NONE, g.cap, 0, 0, 0, 0, Float32(0))
        vals = norm
    var z = p.scratch(n * fout)
    st_linear(p, x, w, NO_NONE, z, NO_NONE, n, fin, fout, NO_BIAS_NONE, NO_ACT_NONE, fin)
    st_agg(p, z, vals, y, NO_NONE, g.tgt, n, fout, NO_AGG_COEF, 1, False, g.cap, Float32(0))
    if b != NO_NONE:
        st_simple(p, NO_ADD_BIAS, y, b, y, n, fout, 0)


def no_build_gcn_backward(mut p: NoProgram, g: NoGraphIds, n: Int, go: Int, x: Int, w: Int, dx: Int, dw: Int, db: Int,
                          fin: Int, fout: Int, normalize: Bool):
    """GCNConv backward: db = the column sums of g; dz = A_hat^T g (the SOURCE view, the same coefficients);
    dW = dz^T x; dx = dz W."""
    var vals = g.w
    if normalize:
        var dis = p.scratch(n)
        var norm = p.scratch(g.cap)
        st_edges(p, NO_GCN_DEG, g.w, NO_NONE, dis, NO_NONE, NO_NONE, g.tgt, n, 0, 0, 0, g.cap, Float32(0))
        st_edges(p, NO_GCN_NORM, g.w, dis, norm, NO_NONE, g.edges, NO_NONE, g.cap, 0, 0, 0, 0, Float32(0))
        vals = norm
    if db != NO_NONE:
        st_db(p, go, db, n, fout, False)
    var dz = p.scratch(n * fout)
    st_agg(p, go, vals, dz, NO_NONE, g.src, n, fout, NO_AGG_COEF, 1, False, g.cap, Float32(0))
    st_dw(p, dz, x, dw, n, fin, fout, False, fin)
    st_dx(p, dz, w, dx, n, fin, fout, False)


def no_build_sage(mut p: NoProgram, g: NoGraphIds, n: Int, x: Int, wl: Int, bl: Int, wr: Int, y: Int, fin: Int, fout: Int):
    """SAGEConv (mean aggregation, root weight) forward: a = the mean of the sources' x over the target view;
    t = x W_r^T; y = (a W_l^T + b_l) + t (PyG: lin_l(aggr), then + lin_r(x))."""
    var a = p.scratch(n * fin)
    st_agg(p, x, NO_NONE, a, NO_NONE, g.tgt, n, fin, NO_AGG_MEAN, 1, False, g.cap, Float32(0))
    var t = p.scratch(n * fout)
    st_linear(p, x, wr, NO_NONE, t, NO_NONE, n, fin, fout, NO_BIAS_NONE, NO_ACT_NONE, fin)
    st_linear(p, a, wl, bl, y, t, n, fin, fout, NO_BIAS_COLUMN, NO_ACT_NONE, fin)


def no_build_sage_backward(mut p: NoProgram, g: NoGraphIds, n: Int, go: Int, x: Int, wl: Int, wr: Int, dx: Int, dwl: Int,
                           dbl: Int, dwr: Int, fin: Int, fout: Int):
    """SAGEConv backward: db_l = sums of g; dW_l = g^T a; dW_r = g^T x; dx = g W_r, then + the mean's transpose
    of g W_l (scaled by 1 / count on the target rows, folded over the SOURCE view)."""
    var a = p.scratch(n * fin)
    st_agg(p, x, NO_NONE, a, NO_NONE, g.tgt, n, fin, NO_AGG_MEAN, 1, False, g.cap, Float32(0))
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
    s.q[0] = g.tgt
    s.n[0] = n
    s.n[1] = fin
    p.push(s)
    st_agg(p, sc, NO_NONE, dx, NO_NONE, g.src, n, fin, NO_AGG_SUM, 1, True, g.cap, Float32(0))


def no_build_gin(mut p: NoProgram, g: NoGraphIds, n: Int, x: Int, w1: Int, b1: Int, w2: Int, b2: Int, y: Int, fin: Int,
                 hidden: Int, fout: Int, one_eps: Float32):
    """GINConv with nn = Linear, ReLU, Linear: h = sum of the sources' x + (1 + eps) x; y = nn(h)."""
    var h = p.scratch(n * fin)
    st_agg(p, x, NO_NONE, h, x, g.tgt, n, fin, NO_AGG_SUM, 1, False, g.cap, one_eps)
    var t = p.scratch(n * hidden)
    st_linear(p, h, w1, b1, t, NO_NONE, n, fin, hidden, NO_BIAS_COLUMN, NO_ACT_RELU, fin)
    st_linear(p, t, w2, b2, y, NO_NONE, n, hidden, fout, NO_BIAS_COLUMN, NO_ACT_NONE, hidden)


def no_build_gin_backward(mut p: NoProgram, g: NoGraphIds, n: Int, go: Int, x: Int, w1: Int, b1: Int, w2: Int, dx: Int,
                          dw1: Int, db1: Int, dw2: Int, db2: Int, fin: Int, hidden: Int, fout: Int, one_eps: Float32):
    """GINConv backward: the MLP's backward (ReLU read from its output), then dx = sum over the SOURCE view of dh
    + (1 + eps) dh."""
    var h = p.scratch(n * fin)
    st_agg(p, x, NO_NONE, h, x, g.tgt, n, fin, NO_AGG_SUM, 1, False, g.cap, one_eps)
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
    st_agg(p, dh, NO_NONE, dx, dh, g.src, n, fin, NO_AGG_SUM, 1, False, g.cap, one_eps)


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


def no_build_gat(mut p: NoProgram, g: NoGraphIds, n: Int, x: Int, w: Int, att_s: Int, att_d: Int, b: Int, y: Int, fin: Int,
                 heads: Int, width: Int, concat: Bool, slope: Float32):
    """GATConv forward (PyG, dropout 0): the heads' attention-weighted sums of z over the target view; concatenated
    (n, heads * width), or their mean (n, width); then + bias."""
    var parts = _gat_forward_parts(p, g, n, g.cap, x, w, att_s, att_d, fin, heads, width, slope)
    var z = parts[0]
    var alpha = parts[4]
    var hw = heads * width
    if concat:
        st_agg(p, z, alpha, y, NO_NONE, g.tgt, n, hw, NO_AGG_COEF, heads, False, g.cap, Float32(0))
        if b != NO_NONE:
            st_simple(p, NO_ADD_BIAS, y, b, y, n, hw, 0)
    else:
        var o = p.scratch(n * hw)
        st_agg(p, z, alpha, o, NO_NONE, g.tgt, n, hw, NO_AGG_COEF, heads, False, g.cap, Float32(0))
        st_simple(p, NO_HEAD_MEAN, o, NO_NONE, y, n, heads, width)
        if b != NO_NONE:
            st_simple(p, NO_ADD_BIAS, y, b, y, n, width, 0)


def no_build_gat_backward(mut p: NoProgram, g: NoGraphIds, n: Int, go: Int, x: Int, w: Int, att_s: Int, att_d: Int, dx: Int,
                          dw: Int, datt_s: Int, datt_d: Int, db: Int, fin: Int, heads: Int, width: Int, concat: Bool,
                          slope: Float32):
    """GATConv backward (module docstring of neuralops/no_body.mojo for each step): the bias, the head mean, the
    attention coefficients' gradient (edge dots), the softmax and leaky ReLU backward, the gradients of a_src and
    a_dst (edge folds over the SOURCE and TARGET views), dz = the transposed attention fold + the two outer terms,
    the attention vectors' gradients, then the projection's."""
    var e = g.cap
    var hw = heads * width
    var parts = _gat_forward_parts(p, g, n, e, x, w, att_s, att_d, fin, heads, width, slope)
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
    st_edges(p, NO_EDGE_DOT, gh, z, d, NO_NONE, g.edges, NO_NONE, e, heads, width, 0, 0, Float32(0))
    var dpre = p.scratch(e * heads)
    st_edges(p, NO_EDGE_SOFTMAX_BACK, alpha, d, dpre, s, NO_NONE, g.tgt, n, heads, 0, 0, e, slope)
    var da_s = p.scratch(n * heads)
    var da_d = p.scratch(n * heads)
    st_agg(p, dpre, NO_NONE, da_s, NO_NONE, g.src, n, heads, NO_AGG_EDGE, 1, False, e, Float32(0))
    st_agg(p, dpre, NO_NONE, da_d, NO_NONE, g.tgt, n, heads, NO_AGG_EDGE, 1, False, e, Float32(0))
    var dz = p.scratch(n * hw)
    st_agg(p, gh, alpha, dz, NO_NONE, g.src, n, hw, NO_AGG_COEF, heads, False, e, Float32(0))
    st_simple(p, NO_HEAD_OUTER_ADD, da_s, att_s, dz, n, heads, width)
    st_simple(p, NO_HEAD_OUTER_ADD, da_d, att_d, dz, n, heads, width)
    st_simple(p, NO_HEAD_ATT_GRAD, da_s, z, datt_s, n, heads, width)
    st_simple(p, NO_HEAD_ATT_GRAD, da_d, z, datt_d, n, heads, width)
    st_dw(p, dz, x, dw, n, fin, hw, False, fin)
    st_dx(p, dz, w, dx, n, fin, hw, False)


# ---------------------------------------------------------------- the message-passing network (round 2: the full MPNN)
#
# Gilmer et al.'s MPNN as PyTorch Geometric's QM9 example writes it (examples/qm9_nn_conv.py): lin0 + ReLU on the
# atom features; T rounds of an edge network (NNConv: m_e = h_src A(e), A(e) = the (H, H) reshape of nn(e) with nn
# one Linear(4, H H); aggregation 'add' or 'mean'; + root (lin, no bias) + bias; ReLU) feeding a GRU update
# (torch.nn.GRU, one layer); Set2Set readout (processing steps S, an LSTM of input 2 H and hidden H); lin1 + ReLU;
# lin2. The parameters, in the order of NO_MPNN_* below, carry PyG's state_dict names in the Python module.

comptime NO_MPNN_PARAMS = 18
comptime MP_LIN0_W = 0
comptime MP_LIN0_B = 1
comptime MP_NN_W = 2
comptime MP_NN_B = 3
comptime MP_ROOT_W = 4
comptime MP_CONV_B = 5
comptime MP_GRU_WIH = 6
comptime MP_GRU_WHH = 7
comptime MP_GRU_BIH = 8
comptime MP_GRU_BHH = 9
comptime MP_LSTM_WIH = 10
comptime MP_LSTM_WHH = 11
comptime MP_LSTM_BIH = 12
comptime MP_LSTM_BHH = 13
comptime MP_LIN1_W = 14
comptime MP_LIN1_B = 15
comptime MP_LIN2_W = 16
comptime MP_LIN2_B = 17


@fieldwise_init
struct NoMolIds(ImplicitlyCopyable, Movable):
    """The program ids of the chem graph record's int32 columns (inputs, read in place)."""
    var atom_ptr: Int
    var atomic_num: Int
    var charge: Int
    var arom: Int
    var hs: Int
    var begin: Int
    var end_atoms: Int
    var bond_type: Int
    var molecules: Int
    var atoms: Int
    var bonds: Int


@fieldwise_init
struct NoMpnnShape(ImplicitlyCopyable, Movable):
    var hidden: Int
    var out_features: Int
    var steps: Int
    var s2s_steps: Int
    var aggr_mean: Bool


struct NoMpnnKept(Movable):
    """What the backward reads of the forward: the graph and molecule views, the features, the edge matrices, the
    states and saved gates of every round and Set2Set step."""
    var g: NoGraphIds
    var mcsr: Int
    var mof: Int
    var x: Int
    var ea: Int
    var ae: Int
    var hs: List[Int]
    var convs: List[Int]
    var gsave: List[Int]
    var qs: List[Int]
    var hl: List[Int]
    var cs: List[Int]
    var lsave: List[Int]
    var alphas: List[Int]
    var z1: Int

    def __init__(out self, g: NoGraphIds):
        self.g = g
        self.mcsr = NO_NONE
        self.mof = NO_NONE
        self.x = NO_NONE
        self.ea = NO_NONE
        self.ae = NO_NONE
        self.hs = List[Int]()
        self.convs = List[Int]()
        self.gsave = List[Int]()
        self.qs = List[Int]()
        self.hl = List[Int]()
        self.cs = List[Int]()
        self.lsave = List[Int]()
        self.alphas = List[Int]()
        self.z1 = NO_NONE


def _mpnn_forward(mut p: NoProgram, mol: NoMolIds, w: List[Int], sh: NoMpnnShape, y: Int) -> NoMpnnKept:
    var a = mol.atoms
    var m = mol.molecules
    var b = mol.bonds
    var e = 2 * b
    var h = sh.hidden
    var ei = p.iscratch(2 * e)
    var me = NoStep(NO_M_EDGES)
    me.q[0] = mol.begin
    me.q[1] = mol.end_atoms
    me.q[2] = ei
    me.n[0] = b
    p.push(me)
    var g = no_graph_steps(p, a, e, ei, NO_LOOPS_KEEP, NO_NONE, Float32(1))
    var k = NoMpnnKept(g)
    k.mcsr = p.iscratch(m + 1 + 2 * a)
    var mc = NoStep(NO_M_MOLCSR)
    mc.q[0] = mol.atom_ptr
    mc.q[2] = k.mcsr
    mc.n[0] = m
    mc.n[1] = a
    p.push(mc)
    k.mof = p.iscratch(a)
    var mo = NoStep(NO_M_MOLOF)
    mo.q[0] = mol.atom_ptr
    mo.q[2] = k.mof
    mo.n[0] = m
    mo.n[1] = a
    p.push(mo)
    k.x = p.scratch(a * NO_ATOM_FEATURES)
    var af = NoStep(NO_ATOM_FEAT)
    af.q[0] = mol.atomic_num
    af.q[1] = mol.charge
    af.q[2] = mol.arom
    af.q[3] = mol.hs
    af.p[2] = k.x
    af.n[0] = a
    p.push(af)
    k.ea = p.scratch(e * NO_BOND_FEATURES)
    var bf = NoStep(NO_BOND_FEAT)
    bf.q[0] = mol.bond_type
    bf.p[2] = k.ea
    bf.n[0] = e
    bf.n[1] = b
    p.push(bf)
    k.ae = p.scratch(e * h * h)
    st_linear(p, k.ea, w[MP_NN_W], w[MP_NN_B], k.ae, NO_NONE, e, NO_BOND_FEATURES, h * h, NO_BIAS_COLUMN,
              NO_ACT_NONE, NO_BOND_FEATURES)
    var h0 = p.scratch(a * h)
    st_linear(p, k.x, w[MP_LIN0_W], w[MP_LIN0_B], h0, NO_NONE, a, NO_ATOM_FEATURES, h, NO_BIAS_COLUMN, NO_ACT_RELU,
              NO_ATOM_FEATURES)
    k.hs.append(h0)
    var msg = p.scratch(e * h)
    var agg = p.scratch(a * h)
    var gi = p.scratch(a * 3 * h)
    var gh = p.scratch(a * 3 * h)
    for t in range(sh.steps):  # driver-loop: over the message-passing rounds (round t + 1 reads round t)
        var hp = k.hs[t]
        var mv = NoStep(NO_EDGE_MATVEC)
        mv.p[0] = hp
        mv.p[1] = k.ae
        mv.p[2] = msg
        mv.q[1] = g.edges
        mv.n[0] = e
        mv.n[1] = h
        p.push(mv)
        st_agg(p, msg, NO_NONE, agg, NO_NONE, g.tgt, a, h, NO_AGG_EDGE, 1, False, g.cap, Float32(0),
               1 if sh.aggr_mean else 0)
        var conv = p.scratch(a * h)
        st_linear(p, hp, w[MP_ROOT_W], w[MP_CONV_B], conv, agg, a, h, h, NO_BIAS_COLUMN, NO_ACT_RELU, h, 1)
        k.convs.append(conv)
        st_linear(p, conv, w[MP_GRU_WIH], w[MP_GRU_BIH], gi, NO_NONE, a, h, 3 * h, NO_BIAS_COLUMN, NO_ACT_NONE, h)
        st_linear(p, hp, w[MP_GRU_WHH], w[MP_GRU_BHH], gh, NO_NONE, a, h, 3 * h, NO_BIAS_COLUMN, NO_ACT_NONE, h)
        var hn = p.scratch(a * h)
        var sv = p.scratch(a * 4 * h)
        st_cell(p, NO_GRU_GATE, gi, gh, hn, sv, hp, a, h)
        k.gsave.append(sv)
        k.hs.append(hn)
    var ht = k.hs[sh.steps]
    # Set2Set: q*_0, the LSTM's h and c start at zero
    k.qs.append(p.scratch(m * 2 * h))
    k.hl.append(p.scratch(m * h))
    k.cs.append(p.scratch(m * h))
    var gx = p.scratch(m * 4 * h)
    var gates = p.scratch(m * 4 * h)
    var en = p.scratch(a)
    for s in range(sh.s2s_steps):  # driver-loop: over Set2Set's processing steps
        st_linear(p, k.qs[s], w[MP_LSTM_WIH], w[MP_LSTM_BIH], gx, NO_NONE, m, 2 * h, 4 * h, NO_BIAS_COLUMN,
                  NO_ACT_NONE, 2 * h)
        st_linear(p, k.hl[s], w[MP_LSTM_WHH], w[MP_LSTM_BHH], gates, gx, m, h, 4 * h, NO_BIAS_COLUMN, NO_ACT_NONE, h)
        var cn = p.scratch(m * h)
        var hn = p.scratch(m * h)
        var ls = p.scratch(m * 5 * h)
        st_cell(p, NO_LSTM_GATE, gates, k.cs[s], cn, hn, ls, m, h)
        k.cs.append(cn)
        k.hl.append(hn)
        k.lsave.append(ls)
        var nd = NoStep(NO_NODE_DOT)
        nd.p[0] = ht
        nd.p[1] = hn
        nd.p[2] = en
        nd.q[1] = k.mof
        nd.n[0] = a
        nd.n[1] = h
        p.push(nd)
        var al = p.scratch(a)
        var sm = NoStep(NO_MOL_SOFTMAX)
        sm.p[0] = en
        sm.p[2] = al
        sm.q[0] = k.mcsr
        sm.n[0] = m
        p.push(sm)
        k.alphas.append(al)
        var r = p.scratch(m * h)
        st_agg(p, ht, al, r, NO_NONE, k.mcsr, m, h, NO_AGG_COEF, 1, False, a, Float32(0))
        var q = p.scratch(m * 2 * h)
        st_cols(p, hn, q, m, h, h, 2 * h, 0, 0, False)
        st_cols(p, r, q, m, h, h, 2 * h, 0, h, False)
        k.qs.append(q)
    k.z1 = p.scratch(m * h)
    st_linear(p, k.qs[sh.s2s_steps], w[MP_LIN1_W], w[MP_LIN1_B], k.z1, NO_NONE, m, 2 * h, h, NO_BIAS_COLUMN,
              NO_ACT_RELU, 2 * h)
    st_linear(p, k.z1, w[MP_LIN2_W], w[MP_LIN2_B], y, NO_NONE, m, h, sh.out_features, NO_BIAS_COLUMN, NO_ACT_NONE, h)
    return k^


def no_build_mpnn(mut p: NoProgram, mol: NoMolIds, w: List[Int], sh: NoMpnnShape, y: Int):
    """The network's forward (the comment above) into y (molecules, out_features)."""
    _ = _mpnn_forward(p, mol, w, sh, y)


def no_build_mpnn_backward(mut p: NoProgram, mol: NoMolIds, w: List[Int], d: List[Int], sh: NoMpnnShape, go: Int):
    """The parameter gradients `d` (NO_MPNN_* order) for the output gradient `go`: the forward again (its states
    kept), the head, Set2Set's steps in reverse, the rounds in reverse; a weight shared by the steps or rounds
    accumulates its gradient over them, the last step first (existing + new)."""
    var a = mol.atoms
    var m = mol.molecules
    var e = 2 * mol.bonds
    var h = sh.hidden
    var o = sh.out_features
    var y = p.scratch(m * o)
    var k = _mpnn_forward(p, mol, w, sh, y)
    var ht = k.hs[sh.steps]
    st_db(p, go, d[MP_LIN2_B], m, o, False)
    st_dw(p, go, k.z1, d[MP_LIN2_W], m, h, o, False, h)
    var dz1 = p.scratch(m * h)
    st_dx(p, go, w[MP_LIN2_W], dz1, m, h, o, False)
    var dz1p = p.scratch(m * h)
    st_act_back(p, dz1, k.z1, dz1p, m * h, NO_ACT_RELU)
    st_db(p, dz1p, d[MP_LIN1_B], m, h, False)
    st_dw(p, dz1p, k.qs[sh.s2s_steps], d[MP_LIN1_W], m, 2 * h, h, False, 2 * h)
    var dqs = p.scratch(m * 2 * h)
    st_dx(p, dz1p, w[MP_LIN1_W], dqs, m, 2 * h, h, False)
    var dht = p.scratch(a * h)
    var dhl = p.scratch(m * h)
    var dhl_next = p.scratch(m * h)
    var dc_next = p.scratch(m * h)
    var dr = p.scratch(m * h)
    var da = p.scratch(a)
    var de = p.scratch(a)
    var dct = p.scratch(m * h)
    var dg = p.scratch(m * 4 * h)
    var s = sh.s2s_steps
    while s >= 1:  # driver-loop: over Set2Set's steps, last first
        var acc = s < sh.s2s_steps
        var hl_s = k.hl[s]
        var ls = k.lsave[s - 1]
        var al = k.alphas[s - 1]
        st_cols(p, dqs, dhl, m, h, 2 * h, h, 0, 0, False)
        st_simple(p, NO_ADD, dhl, dhl_next, dhl, m * h, 0, 0)
        st_cols(p, dqs, dr, m, h, 2 * h, h, h, 0, False)
        var nd = NoStep(NO_NODE_DOT)
        nd.p[0] = ht
        nd.p[1] = dr
        nd.p[2] = da
        nd.q[1] = k.mof
        nd.n[0] = a
        nd.n[1] = h
        p.push(nd)
        var g1 = NoStep(NO_NODE_SCALE_GATHER)
        g1.p[0] = al
        g1.p[1] = dr
        g1.p[2] = dht
        g1.q[1] = k.mof
        g1.n[0] = a
        g1.n[1] = h
        g1.n[3] = 1
        p.push(g1)
        var sb = NoStep(NO_MOL_SOFTMAX_BACK)
        sb.p[0] = al
        sb.p[1] = da
        sb.p[2] = de
        sb.q[0] = k.mcsr
        sb.n[0] = m
        p.push(sb)
        st_agg(p, ht, de, dhl, NO_NONE, k.mcsr, m, h, NO_AGG_COEF, 1, True, a, Float32(0))
        var g2 = NoStep(NO_NODE_SCALE_GATHER)
        g2.p[0] = de
        g2.p[1] = hl_s
        g2.p[2] = dht
        g2.q[1] = k.mof
        g2.n[0] = a
        g2.n[1] = h
        g2.n[3] = 1
        p.push(g2)
        st_cell(p, NO_LSTM_DC, dhl, dc_next, dct, ls, NO_NONE, m, h)
        st_cell(p, NO_LSTM_GATE_BACK, dhl, dct, dg, ls, k.cs[s - 1], m, h)
        var gm = NoStep(NO_GATE_MUL)
        gm.p[0] = dct
        gm.p[1] = ls
        gm.p[2] = dc_next
        gm.n[0] = m
        gm.n[1] = h
        gm.n[2] = 1
        gm.n[3] = 5
        p.push(gm)
        st_dw(p, dg, k.hl[s - 1], d[MP_LSTM_WHH], m, h, 4 * h, acc, h)
        st_db(p, dg, d[MP_LSTM_BHH], m, 4 * h, acc)
        st_dw(p, dg, k.qs[s - 1], d[MP_LSTM_WIH], m, 2 * h, 4 * h, acc, 2 * h)
        st_db(p, dg, d[MP_LSTM_BIH], m, 4 * h, acc)
        st_dx(p, dg, w[MP_LSTM_WHH], dhl_next, m, h, 4 * h, False)
        st_dx(p, dg, w[MP_LSTM_WIH], dqs, m, 2 * h, 4 * h, False)
        s -= 1
    # the rounds, last first; dh starts as Set2Set's gradient of h_T
    var dh = dht
    var dgi = p.scratch(a * 3 * h)
    var dgh = p.scratch(a * 3 * h)
    var dconv = p.scratch(a * h)
    var dpre = p.scratch(a * h)
    var dpre_s = p.scratch(a * h)
    var dmsg = p.scratch(e * h)
    var dv = p.scratch(e * h)
    var dae = p.scratch(e * h * h)
    var t = sh.steps
    while t >= 1:  # driver-loop: over the rounds, last first
        var acc = t < sh.steps
        var hp = k.hs[t - 1]
        var conv = k.convs[t - 1]
        var sv = k.gsave[t - 1]
        var dhp = p.scratch(a * h)
        st_cell(p, NO_GRU_GATE_BACK, dh, sv, hp, dgi, dhp, a, h)
        st_cell(p, NO_GRU_DGH, dgi, sv, dgh, NO_NONE, NO_NONE, a, h)
        st_dw(p, dgi, conv, d[MP_GRU_WIH], a, h, 3 * h, acc, h)
        st_db(p, dgi, d[MP_GRU_BIH], a, 3 * h, acc)
        st_dx(p, dgi, w[MP_GRU_WIH], dconv, a, h, 3 * h, False)
        st_dw(p, dgh, hp, d[MP_GRU_WHH], a, h, 3 * h, acc, h)
        st_db(p, dgh, d[MP_GRU_BHH], a, 3 * h, acc)
        st_dx(p, dgh, w[MP_GRU_WHH], dhp, a, h, 3 * h, True)
        st_act_back(p, dconv, conv, dpre, a * h, NO_ACT_RELU)
        st_db(p, dpre, d[MP_CONV_B], a, h, acc)
        st_dw(p, dpre, hp, d[MP_ROOT_W], a, h, h, acc, h)
        st_dx(p, dpre, w[MP_ROOT_W], dhp, a, h, h, True)
        var dsrc = dpre
        if sh.aggr_mean:
            var ms = NoStep(NO_MEAN_SCALE)
            ms.p[0] = dpre
            ms.p[2] = dpre_s
            ms.q[0] = k.g.tgt
            ms.n[0] = a
            ms.n[1] = h
            p.push(ms)
            dsrc = dpre_s
        # the messages' gradient: dmsg_e = the aggregate's gradient at dst_e (the edge list's second row)
        var gm = NoStep(NO_GATHER_ROWS)
        gm.p[0] = dsrc
        gm.p[2] = dmsg
        gm.q[1] = k.g.edges
        gm.n[0] = e
        gm.n[1] = h
        gm.n[2] = k.g.cap
        p.push(gm)
        var eo = NoStep(NO_EDGE_OUTER)
        eo.p[0] = hp
        eo.p[1] = dmsg
        eo.p[2] = dae
        eo.q[1] = k.g.edges
        eo.n[0] = e
        eo.n[1] = h
        eo.n[3] = 1 if acc else 0
        p.push(eo)
        st_cell(p, NO_EDGE_MATVEC_T, k.ae, dmsg, dv, NO_NONE, NO_NONE, e, h)
        st_agg(p, dv, NO_NONE, dhp, NO_NONE, k.g.src, a, h, NO_AGG_EDGE, 1, True, k.g.cap, Float32(0))
        dh = dhp
        t -= 1
    st_dw(p, dae, k.ea, d[MP_NN_W], e, NO_BOND_FEATURES, h * h, False, NO_BOND_FEATURES)
    st_db(p, dae, d[MP_NN_B], e, h * h, False)
    var dpre0 = p.scratch(a * h)
    st_act_back(p, dh, k.hs[0], dpre0, a * h, NO_ACT_RELU)
    st_db(p, dpre0, d[MP_LIN0_B], a, h, False)
    st_dw(p, dpre0, k.x, d[MP_LIN0_W], a, NO_ATOM_FEATURES, h, False, NO_ATOM_FEATURES)
    # with steps == 0 (or s2s_steps == 0) the weights of the skipped part keep the runner's zero fill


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


# ---------------------------------------------------------------- the spectral convolution (2-D, round 2)


def no_build_spectral2d(mut p: NoProgram, x: Int, w: Int, y: Int, batch: Int, cin: Int, cout: Int, hh: Int, ww: Int,
                        m1: Int, m2: Int):
    """SpectralConv 2-D forward (pde/neuralops_spectral.mojo): R2C, the forward 2-D DFT of the B Cin planes (last
    axis, then rows, through a temporary), the corner-mode product with its mirrored conjugates, the inverse 2-D DFT
    (each axis scaled 1 / its length), the real part."""
    var plane = hh * ww
    var xc = p.scratch(2 * batch * cin * plane)
    var xf = p.scratch(2 * batch * cin * plane)
    var tx = p.scratch(2 * batch * cin * plane)
    var yf = p.scratch(2 * batch * cout * plane)
    var yc = p.scratch(2 * batch * cout * plane)
    var ty = p.scratch(2 * batch * cout * plane)
    st_simple(p, NO_R2C, x, NO_NONE, xc, batch * cin * plane, 0, 0)
    st_fft(p, xc, xf, batch * cin, ww, NO_FFT_FORWARD, hh, tx)
    var s = NoStep(NO_SPEC2_MUL)
    s.p[0] = xf
    s.p[1] = w
    s.p[2] = yf
    s.n[0] = batch
    s.n[1] = cin
    s.n[2] = cout
    s.n[3] = hh
    s.n[4] = ww
    s.n[5] = m1
    s.n[6] = m2
    p.push(s)
    st_fft(p, yf, yc, batch * cout, ww, NO_FFT_INVERSE, hh, ty)
    st_simple(p, NO_C2R, yc, NO_NONE, y, batch * cout * plane, 0, 0)


def no_build_spectral2d_backward(mut p: NoProgram, go: Int, x: Int, w: Int, dx: Int, dw: Int, batch: Int, cin: Int,
                                 cout: Int, hh: Int, ww: Int, m1: Int, m2: Int):
    """SpectralConv 2-D backward: G = DFT2(g); Gamma (c0 = 1 / (H W), c1 = 2 / (H W), made here); X = DFT2(x);
    dW = sum_b Gamma conj(X); dX = sum_o Gamma conj(W) on the kept modes; dx = the real part of the unscaled inverse
    2-D DFT of dX."""
    var plane = hh * ww
    var gc = p.scratch(2 * batch * cout * plane)
    var gf = p.scratch(2 * batch * cout * plane)
    var tg = p.scratch(2 * batch * cout * plane)
    st_simple(p, NO_R2C, go, NO_NONE, gc, batch * cout * plane, 0, 0)
    st_fft(p, gc, gf, batch * cout, ww, NO_FFT_FORWARD, hh, tg)
    var gam = p.scratch(2 * batch * cout * 2 * m1 * m2)
    var sg = NoStep(NO_SPEC2_GRAD)
    sg.p[0] = gf
    sg.p[2] = gam
    sg.n[0] = batch
    sg.n[2] = cout
    sg.n[3] = hh
    sg.n[4] = ww
    sg.n[5] = m1
    sg.n[6] = m2
    sg.c0 = Float32(Float64(1) / Float64(plane))
    sg.c1 = Float32(Float64(2) / Float64(plane))
    p.push(sg)
    var xc = p.scratch(2 * batch * cin * plane)
    var xf = p.scratch(2 * batch * cin * plane)
    var tx = p.scratch(2 * batch * cin * plane)
    st_simple(p, NO_R2C, x, NO_NONE, xc, batch * cin * plane, 0, 0)
    st_fft(p, xc, xf, batch * cin, ww, NO_FFT_FORWARD, hh, tx)
    var sw = NoStep(NO_SPEC2_DW)
    sw.p[0] = gam
    sw.p[1] = xf
    sw.p[2] = dw
    sw.n[0] = batch
    sw.n[1] = cin
    sw.n[2] = cout
    sw.n[3] = hh
    sw.n[4] = ww
    sw.n[5] = m1
    sw.n[6] = m2
    p.push(sw)
    var dxf = p.scratch(2 * batch * cin * plane)
    var sx = NoStep(NO_SPEC2_DX)
    sx.p[0] = gam
    sx.p[1] = w
    sx.p[2] = dxf
    sx.n[0] = batch
    sx.n[1] = cin
    sx.n[2] = cout
    sx.n[3] = hh
    sx.n[4] = ww
    sx.n[5] = m1
    sx.n[6] = m2
    p.push(sx)
    var dxc = p.scratch(2 * batch * cin * plane)
    st_fft(p, dxf, dxc, batch * cin, ww, NO_FFT_INVERSE_UNSCALED, hh, tx)
    st_simple(p, NO_C2R, dxc, NO_NONE, dx, batch * cin * plane, 0, 0)


# ---------------------------------------------------------------- the spectral convolution (3-D, lane S7)


def _spec3_step(op: Int, p0: Int, p1: Int, p2: Int, batch: Int, cin: Int, cout: Int, dd: Int, hh: Int, ww: Int, m0: Int,
                m1: Int, m2: Int) -> NoStep:
    """A mode step of the 3-D layer: the 2-D step over D H flattened rows (pde/neuralops_spectral.mojo)."""
    var s = NoStep(op)
    s.p[0] = p0
    s.p[1] = p1
    s.p[2] = p2
    s.n[0] = batch
    s.n[1] = cin
    s.n[2] = cout
    s.n[3] = dd * hh
    s.n[4] = ww
    s.n[5] = 2 * m0 * m1
    s.n[6] = m2
    s.n[7] = spec3_sides(hh, m1)
    return s^


def _st_fft3(mut p: NoProgram, src: Int, dst: Int, lines: Int, dd: Int, hh: Int, ww: Int, kind: Int, temp: Int):
    """The DFT of `lines` volumes of (D, H, W): the last axis from src into dst, the rows from dst into temp, the
    leading axis from temp into dst. src keeps its words."""
    st_fft(p, src, dst, lines * dd * hh, ww, kind)
    st_fft_lead(p, dst, temp, lines * dd, hh, ww, kind)
    st_fft_lead(p, temp, dst, lines, dd, hh * ww, kind)


def no_build_spectral3d(mut p: NoProgram, x: Int, w: Int, y: Int, batch: Int, cin: Int, cout: Int, dd: Int, hh: Int,
                        ww: Int, m0: Int, m1: Int, m2: Int):
    """SpectralConv 3-D forward: R2C, the forward 3-D DFT of the B Cin volumes, the product on the four corner blocks
    with its mirrored conjugates, the inverse 3-D DFT (each axis scaled 1 / its length), the real part."""
    var cells = dd * hh * ww
    var xc = p.scratch(2 * batch * cin * cells)
    var xf = p.scratch(2 * batch * cin * cells)
    var yf = p.scratch(2 * batch * cout * cells)
    var yc = p.scratch(2 * batch * cout * cells)
    st_simple(p, NO_R2C, x, NO_NONE, xc, batch * cin * cells, 0, 0)
    var tx = p.scratch(2 * batch * cin * cells)
    _st_fft3(p, xc, xf, batch * cin, dd, hh, ww, NO_FFT_FORWARD, tx)
    p.push(_spec3_step(NO_SPEC3_MUL, xf, w, yf, batch, cin, cout, dd, hh, ww, m0, m1, m2))
    var ty = p.scratch(2 * batch * cout * cells)
    _st_fft3(p, yf, yc, batch * cout, dd, hh, ww, NO_FFT_INVERSE, ty)
    st_simple(p, NO_C2R, yc, NO_NONE, y, batch * cout * cells, 0, 0)


def no_build_spectral3d_backward(mut p: NoProgram, go: Int, x: Int, w: Int, dx: Int, dw: Int, batch: Int, cin: Int,
                                 cout: Int, dd: Int, hh: Int, ww: Int, m0: Int, m1: Int, m2: Int):
    """SpectralConv 3-D backward, the 2-D one's steps: G = DFT3(g); Gamma (c0 = 1 / (D H W), c1 = 2 / (D H W));
    X = DFT3(x); dW = sum_b Gamma conj(X); dX = sum_o Gamma conj(W) on the kept modes; dx = the real part of the
    unscaled inverse DFT of dX."""
    var cells = dd * hh * ww
    var gc = p.scratch(2 * batch * cout * cells)
    var gf = p.scratch(2 * batch * cout * cells)
    var tg = p.scratch(2 * batch * cout * cells)
    st_simple(p, NO_R2C, go, NO_NONE, gc, batch * cout * cells, 0, 0)
    _st_fft3(p, gc, gf, batch * cout, dd, hh, ww, NO_FFT_FORWARD, tg)
    var gam = p.scratch(2 * batch * cout * 4 * m0 * m1 * m2)
    var sg = _spec3_step(NO_SPEC3_GRAD, gf, NO_NONE, gam, batch, cin, cout, dd, hh, ww, m0, m1, m2)
    sg.c0 = Float32(Float64(1) / Float64(cells))
    sg.c1 = Float32(Float64(2) / Float64(cells))
    p.push(sg)
    var xc = p.scratch(2 * batch * cin * cells)
    var xf = p.scratch(2 * batch * cin * cells)
    var tx = p.scratch(2 * batch * cin * cells)
    st_simple(p, NO_R2C, x, NO_NONE, xc, batch * cin * cells, 0, 0)
    _st_fft3(p, xc, xf, batch * cin, dd, hh, ww, NO_FFT_FORWARD, tx)
    p.push(_spec3_step(NO_SPEC3_DW, gam, xf, dw, batch, cin, cout, dd, hh, ww, m0, m1, m2))
    var dxf = p.scratch(2 * batch * cin * cells)
    p.push(_spec3_step(NO_SPEC3_DX, gam, w, dxf, batch, cin, cout, dd, hh, ww, m0, m1, m2))
    var dxc = p.scratch(2 * batch * cin * cells)
    _st_fft3(p, dxf, dxc, batch * cin, dd, hh, ww, NO_FFT_INVERSE_UNSCALED, tx)
    st_simple(p, NO_C2R, dxc, NO_NONE, dx, batch * cin * cells, 0, 0)


# ---------------------------------------------------------------- DeepONet


def no_build_deeponet(mut p: NoProgram, u: Int, yq: Int, bw: List[Int], bb: List[Int], bdims: List[Int],
                      tw: List[Int], tb: List[Int], tdims: List[Int], bias: Int, y_out: Int, batch: Int, points: Int,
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
    st_linear(p, h, t, bias, y_out, NO_NONE, batch, width, points, NO_BIAS_SCALAR, NO_ACT_NONE, width)
    return made^


def no_build_deeponet_backward(mut p: NoProgram, go: Int, u: Int, yq: Int, bw: List[Int], bb: List[Int],
                               bdims: List[Int], tw: List[Int], tb: List[Int], tdims: List[Int], bias: Int,
                               dbw: List[Int], dbb: List[Int], dtw: List[Int], dtb: List[Int], dbias: Int, batch: Int,
                               points: Int, act: Int):
    """DeepONet backward: the head (dbias = the sum of g; d branch = g trunk; d trunk = g^T branch), then each net's
    layers in reverse (the activation's backward read from the layer's output)."""
    var y_out = p.scratch(batch * points)
    var made = no_build_deeponet(p, u, yq, bw, bb, bdims, tw, tb, tdims, bias, y_out, batch, points, act)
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
