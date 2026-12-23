# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""linalg.ldl AND linalg.clarkson_woodruff_transform (lane w746, 2026-12-23), float32, on the host column and on this
library's GPU: every unit is one function of this file, called by the host's tasks and by the kernels alike.

LDL^T (Bunch and Kaufman 1977; LAPACK sytf2's pivot rule): P A P^T = L D L^T, D with blocks of order 1 and 2. A step is the
lead (one thread: the pivot from one or two columns, the exchange of two rows and columns, the step's columns of L), then
one unit per row of the trailing triangle. The upper factorization is the lower one of A with its order reversed.
Searched before adding: the Cholesky estimator's body has no pivoting and refuses an indefinite matrix; no other symmetric
factorization in src/.

THE SKETCH S A: row j of A is added, with the sign s_j, to row h_j of the answer. h and s are the count sketch's draws
(x_neighbors/kfeat_rng.mojo `kfeat_pcs_draw_item`, PolynomialCountSketch's: a function of the seed and j alone). The rows
of A that meet in one row of the answer are listed ascending first, so every entry is one sum in one order.

THE GPU. LDL: two launches per step and no host read (a matrix takes at most n steps; the ones after its last return at
once). The sketch: one launch, one thread per entry. No state."""
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _dfp, _dip, _fp, _gid, _grid, _ip
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_add, tf_sub, tf_mul, tf_fma, tf_div
from x_neighbors.kfeat_rng import kfeat_pcs_draw_item

#: (1 + sqrt 17) / 8: the growth of the two kinds of step is then the same
comptime LD_ALPHA = Float32(0.6403882032022076)

#: int32 state: the next step's column, the running step's size (0: none), its column
comptime LD_NEXT = 0
comptime LD_SIZE = 1
comptime LD_AT = 2
comptime LD_STATE = 3


@always_inline
def _sy(w: F32Ptr, n: Int, i: Int, j: Int) -> Int:
    """Where the symmetric entry (i, j) is kept: the lower triangle."""
    return i * n + j if i >= j else j * n + i


@always_inline
def ld_lead(w: F32Ptr, n: Int, pi: I32Ptr, size: I32Ptr, st: I32Ptr, c: F32Ptr):
    """One step, by one thread. w: the lower triangle of the working matrix, L's columns taking the place of the steps'
    columns; pi: the row of A at each position; size[k]: the order of the block that starts at k (0: its second row). c:
    the step's two columns before their division (n words each), then after it."""
    var k = Int(st.unsafe_load(LD_NEXT))
    if k >= n:
        st.unsafe_store(LD_SIZE, Int32(0))
        return
    var own = abs(w.unsafe_load(k * n + k))
    var most = Float32(0.0)
    var r = k
    for i in range(k + 1, n):
        var v = abs(w.unsafe_load(i * n + k))
        if v > most:
            most = v
            r = i
    var step = 1
    var pivot = k
    if own < tf_mul(LD_ALPHA, most):
        var beside = Float32(0.0)
        for j in range(k, n):
            if j != r:
                beside = max(beside, abs(w.unsafe_load(_sy(w, n, r, j))))
        # (own >= alpha most (most / beside), without the division's overflow)
        if tf_mul(own, tf_div(beside, most)) < tf_mul(LD_ALPHA, most):
            pivot = r
            if abs(w.unsafe_load(r * n + r)) < tf_mul(LD_ALPHA, beside):
                step = 2
    var kk = k + step - 1
    if pivot != kk:
        for j in range(n):
            if j == kk or j == pivot:
                continue
            # (columns before k hold L: its rows are exchanged the same way)
            var one = _sy(w, n, kk, j) if j >= k else kk * n + j
            var two = _sy(w, n, pivot, j) if j >= k else pivot * n + j
            var held = w.unsafe_load(one)
            w.unsafe_store(one, w.unsafe_load(two))
            w.unsafe_store(two, held)
        var held = w.unsafe_load(kk * n + kk)
        w.unsafe_store(kk * n + kk, w.unsafe_load(pivot * n + pivot))
        w.unsafe_store(pivot * n + pivot, held)
        var name = pi.unsafe_load(kk)
        pi.unsafe_store(kk, pi.unsafe_load(pivot))
        pi.unsafe_store(pivot, name)
    size.unsafe_store(k, Int32(step))
    if step == 2:
        size.unsafe_store(k + 1, Int32(0))
    if step == 1:
        var d = w.unsafe_load(k * n + k)
        for i in range(k + 1, n):
            var x = w.unsafe_load(i * n + k)
            var l = tf_div(x, d) if d != Float32(0.0) else Float32(0.0)
            c.unsafe_store(i, x)
            c.unsafe_store(2 * n + i, l)
            w.unsafe_store(i * n + k, l)
    else:
        # (l0, l1) = (x0, x1) [[a, b], [b, e]]^-1, scaled by b, the block's largest entry
        var b = w.unsafe_load((k + 1) * n + k)
        var a = tf_div(w.unsafe_load(k * n + k), b)
        var e = tf_div(w.unsafe_load((k + 1) * n + k + 1), b)
        var g = tf_div(tf_div(Float32(1.0), tf_fma(a, e, Float32(-1.0))), b)
        for i in range(k + 2, n):
            var x0 = w.unsafe_load(i * n + k)
            var x1 = w.unsafe_load(i * n + k + 1)
            var l0 = tf_mul(g, tf_fma(e, x0, -x1))
            var l1 = tf_mul(g, tf_fma(a, x1, -x0))
            c.unsafe_store(i, x0)
            c.unsafe_store(n + i, x1)
            c.unsafe_store(2 * n + i, l0)
            c.unsafe_store(3 * n + i, l1)
            w.unsafe_store(i * n + k, l0)
            w.unsafe_store(i * n + k + 1, l1)
    st.unsafe_store(LD_SIZE, Int32(step))
    st.unsafe_store(LD_AT, Int32(k))
    st.unsafe_store(LD_NEXT, Int32(k + step))


@always_inline
def ld_row(w: F32Ptr, n: Int, i: Int, st: I32Ptr, c: F32Ptr):
    """Row i of the trailing triangle after the step: W_ij -= l_i . x_j, j ascending to i."""
    var step = Int(st.unsafe_load(LD_SIZE))
    var first = Int(st.unsafe_load(LD_AT)) + step
    if step == 0 or i < first:
        return
    var l0 = c.unsafe_load(2 * n + i)
    var l1 = c.unsafe_load(3 * n + i)
    for j in range(first, i + 1):
        var x = tf_fma(-l0, c.unsafe_load(j), w.unsafe_load(i * n + j))
        if step == 2:
            x = tf_fma(-l1, c.unsafe_load(n + j), x)
        w.unsafe_store(i * n + j, x)


def ldk_lead_kernel(w: F32Ptr, pi: I32Ptr, size: I32Ptr, st: I32Ptr, c: F32Ptr, n: Int64):
    if _gid() == 0:
        ld_lead(w, Int(n), pi, size, st, c)


def ldk_rows_kernel(w: F32Ptr, st: I32Ptr, c: F32Ptr, n: Int64):
    var i = _gid()
    if i < Int(n):
        ld_row(w, Int(n), i, st, c)


def ld_factor[DEVICE: Bool](n: Int, mut w: List[Float32], mut pi: List[Int32], mut size: List[Int32]) raises:
    """The factorization of the lower triangle in w (n x n, changed in place); pi the identity order before."""
    var st = List[Int32](length=LD_STATE, fill=Int32(0))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var wb = ctx.enqueue_create_buffer[DType.float32](n * n)
        var pib = ctx.enqueue_create_buffer[DType.int32](n)
        var szb = ctx.enqueue_create_buffer[DType.int32](n)
        var stb = ctx.enqueue_create_buffer[DType.int32](LD_STATE)
        var cb = ctx.enqueue_create_buffer[DType.float32](4 * n)
        ctx.enqueue_copy(dst_buf=wb, src_ptr=_fp(w))
        ctx.enqueue_copy(dst_buf=pib, src_ptr=_ip(pi))
        stb.enqueue_fill(Int32(0))
        szb.enqueue_fill(Int32(0))
        cb.enqueue_fill(Float32(0.0))
        for _ in range(n):  # driver-loop: over the factorization's steps
            ctx.enqueue_function[ldk_lead_kernel](_dfp(wb), _dip(pib), _dip(szb), _dip(stb), _dfp(cb), Int64(n),
                                                  grid_dim=1, block_dim=GE_TPB)
            ctx.enqueue_function[ldk_rows_kernel](_dfp(wb), _dip(stb), _dfp(cb), Int64(n), grid_dim=_grid(n),
                                                  block_dim=GE_TPB)
        ctx.enqueue_copy(dst_ptr=_fp(w), src_buf=wb)
        ctx.enqueue_copy(dst_ptr=_ip(pi), src_buf=pib)
        ctx.enqueue_copy(dst_ptr=_ip(size), src_buf=szb)
        ctx.synchronize()
        _ = wb^  # read by the queued launches and copies above: named past the drain
        _ = pib^
        _ = szb^
        _ = stb^
        _ = cb^
    else:
        var cl = List[Float32](length=4 * n, fill=Float32(0.0))
        var wp = _fp(w)
        var sp = _ip(st)
        var c = _fp(cl)
        while Int(sp.unsafe_load(LD_NEXT)) < n:  # driver-loop: over the factorization's steps
            ld_lead(wp, n, _ip(pi), _ip(size), sp, c)

            def row(i: Int) {imm wp, imm n, imm sp, imm c}:
                ld_row(wp, n, i, sp, c)

            var left = n - Int(sp.unsafe_load(LD_NEXT))
            host_parallelize(row, n, 2 * left * left)
        _ = len(cl)  # read through its pointer above
    _ = len(st)
    _ = len(w)


# ---------------------------------------------------------------- the sketch


@always_inline
def sk_unit(t: Int, cols: Int, src: F32Ptr, first: I32Ptr, rows: I32Ptr, sign: I32Ptr, dst: F32Ptr):
    """Entry t of S A: the signed sum of its column over the rows of A listed for its row, ascending."""
    var i = t // cols
    var c = t - i * cols
    var s = Float32(0.0)
    for at in range(Int(first.unsafe_load(i)), Int(first.unsafe_load(i + 1))):
        var j = Int(rows.unsafe_load(at))
        var x = src.unsafe_load(j * cols + c)
        s = tf_add(s, x) if sign.unsafe_load(j) > Int32(0) else tf_sub(s, x)
    dst.unsafe_store(t, s)


def skk_kernel(src: F32Ptr, first: I32Ptr, rows: I32Ptr, sign: I32Ptr, dst: F32Ptr, cols: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        sk_unit(t, Int(cols), src, first, rows, sign, dst)


struct SketchTable(Movable):
    """The draws of one sketch: row j of A goes to row h_j with sign[j]; the rows of A that go to row i are
    rows[first[i] : first[i + 1]], ascending."""
    var first: List[Int32]
    var rows: List[Int32]
    var sign: List[Int32]

    def __init__(out self, size: Int, count: Int, seed: UInt32):
        self.first = List[Int32](length=size + 1, fill=Int32(0))
        self.rows = List[Int32](length=count, fill=Int32(0))
        self.sign = List[Int32](length=count, fill=Int32(0))
        var to = List[Int32](length=count, fill=Int32(0))
        var tp = _ip(to)
        var sp = _ip(self.sign)

        def draw(j: Int) {imm tp, imm sp, imm seed, imm size}:
            kfeat_pcs_draw_item(j, seed, size, tp, sp)

        host_parallelize(draw, count, 8 * count)
        for j in range(count):  # small-loop(one count per row of A: the table's build, once per call)
            self.first[Int(to[j]) + 1] += Int32(1)
        for i in range(size):  # small-loop(one offset per row of the sketch)
            self.first[i + 1] += self.first[i]
        var place = self.first.copy()
        for j in range(count):  # small-loop(one place per row of A)
            var i = Int(to[j])
            self.rows[Int(place[i])] = Int32(j)
            place[i] += Int32(1)


def sk_apply[DEVICE: Bool](table: SketchTable, src: Int, count: Int, cols: Int, dst: F32Ptr, size: Int) raises:
    """S A of the count x cols matrix at `src` into the size x cols words at dst."""
    var a = F32Ptr(unsafe_from_address=src)
    var total = size * cols
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var ab = ctx.enqueue_create_buffer[DType.float32](count * cols)
        var fb = ctx.enqueue_create_buffer[DType.int32](size + 1)
        var rb = ctx.enqueue_create_buffer[DType.int32](count)
        var sb = ctx.enqueue_create_buffer[DType.int32](count)
        var db = ctx.enqueue_create_buffer[DType.float32](total)
        ctx.enqueue_copy(dst_buf=ab, src_ptr=a)
        ctx.enqueue_copy(dst_buf=fb, src_ptr=_ip(table.first))
        ctx.enqueue_copy(dst_buf=rb, src_ptr=_ip(table.rows))
        ctx.enqueue_copy(dst_buf=sb, src_ptr=_ip(table.sign))
        ctx.enqueue_function[skk_kernel](_dfp(ab), _dip(fb), _dip(rb), _dip(sb), _dfp(db), Int64(cols), Int64(total),
                                         grid_dim=_grid(total), block_dim=GE_TPB)
        ctx.enqueue_copy(dst_ptr=dst, src_buf=db)
        ctx.synchronize()
        _ = ab^  # read by the queued launch and copies above: named past the drain
        _ = fb^
        _ = rb^
        _ = sb^
        _ = db^
    else:
        var first = _ip(table.first)
        var rows = _ip(table.rows)
        var sign = _ip(table.sign)

        def row(i: Int) {imm a, imm first, imm rows, imm sign, imm dst, imm cols}:
            for t in range(i * cols, (i + 1) * cols):  # parallel: this task's row of the sketch
                sk_unit(t, cols, a, first, rows, sign, dst)

        host_parallelize(row, size, 2 * count * cols)
