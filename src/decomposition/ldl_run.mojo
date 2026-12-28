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

THE GPU. LDL: the matrices go up as they are given; one launch reverses an upper triangle, two launches per step take the
whole stack (a matrix takes at most n steps; the ones after its last return at once; no host read), one launch lays the
factors out as the answers, which come down. The sketch: the draws, the sorted list of rows and then one launch over the
stack, one thread per entry. No state."""
from max.gpu.host import DeviceBuffer
from core.device_lent import answer_land, answer_words, device_view, lent_words
from core.fn_entry_kit import FN_F32
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _dfp, _dip, _fp, _gid, _grid, _ip
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_add, tf_sub, tf_mul, tf_fma, tf_div
from x_neighbors.kfeat_rng import kfeat_pcs_draw_item

comptime LdI64Ptr = MutPointer[Int64, MutAnyOrigin]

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
    if step == 1:
        for j in range(first, i + 1):
            w.unsafe_store(i * n + j, tf_fma(-l0, c.unsafe_load(j), w.unsafe_load(i * n + j)))
        return
    var l1 = c.unsafe_load(3 * n + i)
    for j in range(first, i + 1):
        var x = tf_fma(-l0, c.unsafe_load(j), w.unsafe_load(i * n + j))
        w.unsafe_store(i * n + j, tf_fma(-l1, c.unsafe_load(n + j), x))


@always_inline
def ld_from(t: Int, cells: Int, lower: Bool) -> Int:
    """The word of A that word t of the working matrix's lower triangle is: t itself, or (the upper triangle, its order
    reversed) the same word counted from the end."""
    return t if lower else cells - 1 - t


@always_inline
def ld_place(i: Int, n: Int, lower: Bool, pi: I32Ptr, size: I32Ptr) -> SIMD[DType.int64, 4]:
    """Where position i of the factorization is answered: its row of A, its place on D's diagonal (the upper form is the
    lower one read backwards), and 1 when it is the second row of a block of order 2."""
    var own = Int(pi.unsafe_load(i))
    var second = i > 0 and size.unsafe_load(i - 1) == Int32(2)
    return SIMD[DType.int64, 4](Int64(own if lower else n - 1 - own), Int64(i if lower else n - 1 - i),
                                Int64(1 if second else 0), Int64(0))


@always_inline
def ld_out_unit(i: Int, j: Int, n: Int, lower: Bool, to: Int, place: Int, second: Bool, w: F32Ptr, lu: F32Ptr, d: F32Ptr):
    """Word (i, j), j <= i, of the factored matrix to the word of lu or of d it is in the answer (both zeros before; no
    two words go to one place). to, place, second: `ld_place` of i."""
    var v = w.unsafe_load(i * n + j)
    var at = j if lower else n - 1 - j
    if j == i:
        lu.unsafe_store(to * n + at, Float32(1.0))
        d.unsafe_store(place * n + place, v)
    elif second and j == i - 1:
        d.unsafe_store(place * n + at, v)
        d.unsafe_store(at * n + place, v)
    else:
        lu.unsafe_store(to * n + at, v)


def ldk_start_kernel(w: F32Ptr, pi: I32Ptr, n: Int64, lower: Int32, rows: Int64, total: Int64):
    """Unit t: one exchange of the reversal of an upper triangle's matrix (none for a lower one), and one word of the
    identity order."""
    var t = _gid()
    if t < Int(rows):
        pi.unsafe_store(t, Int32(t % Int(n)))
    if lower == Int32(0) and t < Int(total):
        var cells = Int(n) * Int(n)
        var half = cells // 2
        var b = t // half
        var one = b * cells + t - b * half
        var two = b * cells + ld_from(t - b * half, cells, False)
        var held = w.unsafe_load(one)
        w.unsafe_store(one, w.unsafe_load(two))
        w.unsafe_store(two, held)


def ldk_lead_kernel(w: F32Ptr, pi: I32Ptr, size: I32Ptr, st: I32Ptr, c: F32Ptr, n: Int64, items: Int64):
    """One thread per matrix of the stack."""
    var b = _gid()
    if b < Int(items):
        var at = b * Int(n)
        ld_lead(w.unsafe_offset(at * Int(n)), Int(n), pi.unsafe_offset(at), size.unsafe_offset(at), st.unsafe_offset(b * LD_STATE), c.unsafe_offset(4 * at))


def ldk_rows_kernel(w: F32Ptr, st: I32Ptr, c: F32Ptr, n: Int64, start: Int64, total: Int64):
    """Unit t: a row of its matrix from row `start` on (the trailing triangle never starts above it)."""
    var t = _gid()
    if t < Int(total):
        var each = Int(n) - Int(start)
        var b = t // each
        ld_row(w.unsafe_offset(b * Int(n) * Int(n)), Int(n), Int(start) + t - b * each, st.unsafe_offset(b * LD_STATE), c.unsafe_offset(4 * b * Int(n)))


def ldk_out_kernel(w: F32Ptr, pi: I32Ptr, size: I32Ptr, lu: F32Ptr, d: F32Ptr, perm: LdI64Ptr, n_in: Int64, lower: Int32,
                   total: Int64):
    """Unit t: word t of the factored stack (`ld_out_unit`); a diagonal word's thread writes its place of perm too."""
    var t = _gid()
    if t < Int(total):
        var n = Int(n_in)
        var r = t // n
        var b = r // n
        var i = r - b * n
        var j = t - r * n
        if j > i:
            return
        var at = b * n * n
        var to = ld_place(i, n, lower != Int32(0), pi.unsafe_offset(b * n), size.unsafe_offset(b * n))
        if i == j:
            perm.unsafe_store(b * n + Int(to[1]), to[0])
        ld_out_unit(i, j, n, lower != Int32(0), Int(to[0]), Int(to[1]), to[2] != Int64(0), w.unsafe_offset(at), lu.unsafe_offset(at), d.unsafe_offset(at))


def _host_one(src: F32Ptr, w: F32Ptr, n: Int, lower: Bool, pi: I32Ptr, size: I32Ptr, st: I32Ptr, c: F32Ptr, lu: F32Ptr,
              d: F32Ptr, perm: LdI64Ptr):
    """One matrix on the host: its triangle taken, factored and laid out, the rows of each split over the cores."""
    var cells = n * n

    def triangle(i: Int) {imm src, imm w, imm n, imm lower, imm cells, imm pi}:
        pi.unsafe_store(i, Int32(i))
        for t in range(i * n, i * n + i + 1):  # parallel: this task's row of the lower triangle
            w.unsafe_store(t, src.unsafe_load(ld_from(t, cells, lower)))

    host_parallelize(triangle, n, cells)
    while Int(st.unsafe_load(LD_NEXT)) < n:  # driver-loop: over the factorization's steps
        ld_lead(w, n, pi, size, st, c)
        var next = Int(st.unsafe_load(LD_NEXT))
        var left = n - next

        def row(k: Int) {imm w, imm n, imm st, imm c, imm next}:
            ld_row(w, n, next + k, st, c)

        host_parallelize(row, left, 2 * left * left)

    def unpack(i: Int) {imm w, imm n, imm lower, imm pi, imm size, imm lu, imm d, imm perm}:
        var to = ld_place(i, n, lower, pi, size)
        perm.unsafe_store(Int(to[1]), to[0])
        for j in range(i + 1):  # parallel: this task's row
            ld_out_unit(i, j, n, lower, Int(to[0]), Int(to[1]), to[2] != Int64(0), w, lu, d)

    host_parallelize(unpack, n, cells)


def ld_run[DEVICE: Bool](src: Int, items: Int, n: Int, lower: Bool, lu: F32Ptr, d: F32Ptr, perm: LdI64Ptr,
                         there: Bool = False) raises:
    """linalg.ldl of the `items` n x n matrices at `src`: lu and d (items n^2 words each, zeros before) and perm (items n
    words). The triangle's layout, the factorization and the answers' layout are the column's own: on the GPU one upload,
    two launches per step for the whole stack, one download of the three answers. there (lane w924): the matrices, lu and d
    lie on the device, and only perm comes down."""
    var a = F32Ptr(unsafe_from_address=src)
    var rows = items * n
    var total = rows * n
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var wb = ctx.enqueue_create_buffer[DType.float32](total)
        var pib = ctx.enqueue_create_buffer[DType.int32](rows)
        var szb = ctx.enqueue_create_buffer[DType.int32](rows)
        var stb = ctx.enqueue_create_buffer[DType.int32](items * LD_STATE)
        var cb = ctx.enqueue_create_buffer[DType.float32](4 * rows)
        var lub = answer_words[DType.float32](ctx, Int(lu), total, there)
        var ddb = answer_words[DType.float32](ctx, Int(d), total, there)
        var pmb = ctx.enqueue_create_buffer[DType.int64](rows)
        if there:
            var theirs = device_view[DType.float32](ctx, src, total)
            ctx.enqueue_copy(dst_buf=wb, src_buf=theirs)  # (the factorization writes its words: a copy of its own)
        else:
            ctx.enqueue_copy(dst_buf=wb, src_ptr=a)
        stb.enqueue_fill(Int32(0))
        lub.enqueue_fill(Float32(0.0))
        ddb.enqueue_fill(Float32(0.0))
        var w = _dfp(wb)
        var pi = _dip(pib)
        var size = _dip(szb)
        var st = _dip(stb)
        var c = _dfp(cb)
        var pm = pmb.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var turned = 0 if lower else items * (n * n // 2)
        ctx.enqueue_function[ldk_start_kernel](w, pi, Int64(n), Int32(1 if lower else 0), Int64(rows), Int64(turned),
                                               grid_dim=_grid(max(rows, turned)), block_dim=GE_TPB)
        for s in range(n):  # driver-loop: over the factorization's steps (step s starts at column s or later)
            ctx.enqueue_function[ldk_lead_kernel](w, pi, size, st, c, Int64(n), Int64(items), grid_dim=_grid(items),
                                                  block_dim=GE_TPB)
            var owed = items * (n - s - 1)
            if owed > 0:
                ctx.enqueue_function[ldk_rows_kernel](w, st, c, Int64(n), Int64(s + 1), Int64(owed), grid_dim=_grid(owed),
                                                      block_dim=GE_TPB)
        ctx.enqueue_function[ldk_out_kernel](w, pi, size, _dfp(lub), _dfp(ddb), pm, Int64(n), Int32(1 if lower else 0),
                                             Int64(total), grid_dim=_grid(total), block_dim=GE_TPB)
        answer_land(ctx, lub, Int(lu), total, there, FN_F32)
        answer_land(ctx, ddb, Int(d), total, there, FN_F32)
        ctx.enqueue_copy(dst_ptr=perm, src_buf=pmb)
        ctx.synchronize()
        _ = wb^  # read by the queued launches and copies above: named past the drain
        _ = pib^
        _ = szb^
        _ = stb^
        _ = cb^
        _ = lub^
        _ = ddb^
        _ = pmb^
    else:
        var wl = List[Float32](unsafe_uninit_length=total)
        var pil = List[Int32](length=rows, fill=Int32(0))
        var szl = List[Int32](length=rows, fill=Int32(0))
        var stl = List[Int32](length=items * LD_STATE, fill=Int32(0))
        var cl = List[Float32](length=4 * rows, fill=Float32(0.0))
        var w = _fp(wl)
        var pi = _ip(pil)
        var size = _ip(szl)
        var st = _ip(stl)
        var c = _fp(cl)

        def matrix(b: Int) {imm a, imm w, imm n, imm lower, imm pi, imm size, imm st, imm c, imm lu, imm d, imm perm}:
            var at = b * n
            _host_one(a.unsafe_offset(at * n), w.unsafe_offset(at * n), n, lower, pi.unsafe_offset(at), size.unsafe_offset(at), st.unsafe_offset(b * LD_STATE), c.unsafe_offset(4 * at), lu.unsafe_offset(at * n),
                      d.unsafe_offset(at * n), perm.unsafe_offset(at))

        host_parallelize(matrix, items, total * n)
        _ = len(wl)  # read through their pointers by the tasks above
        _ = len(pil)
        _ = len(szl)
        _ = len(stl)
        _ = len(cl)


# ---------------------------------------------------------------- the sketch

#: what every sum of the sketch starts from
comptime SK_START = Float32(0.0)


@always_inline
def sk_unit(t: Int, cols: Int, src: F32Ptr, first: I32Ptr, rows: I32Ptr, sign: I32Ptr, dst: F32Ptr):
    """Entry t of S A: the signed sum of its column over the rows of A listed for its row, ascending."""
    var i = t // cols
    var c = t - i * cols
    var s = SK_START
    for at in range(Int(first.unsafe_load(i)), Int(first.unsafe_load(i + 1))):
        var j = Int(rows.unsafe_load(at))
        var x = src.unsafe_load(j * cols + c)
        s = tf_add(s, x) if sign.unsafe_load(j) > Int32(0) else tf_sub(s, x)
    dst.unsafe_store(t, s)


@always_inline
def sk_row(i: Int, cols: Int, src: F32Ptr, first: I32Ptr, rows: I32Ptr, sign: I32Ptr, dst: F32Ptr):
    """`sk_unit` of row i's entries together, one row of A at a time (the host's form): the same operations on every word
    in the same order, a listed row's number and sign read once and A read along its rows. dst: row i's `cols` words."""
    for c in range(cols):
        dst.unsafe_store(c, SK_START)
    for at in range(Int(first.unsafe_load(i)), Int(first.unsafe_load(i + 1))):
        var j = Int(rows.unsafe_load(at))
        var line = src.unsafe_offset(j * cols)
        if sign.unsafe_load(j) > Int32(0):
            for c in range(cols):
                dst.unsafe_store(c, tf_add(dst.unsafe_load(c), line.unsafe_load(c)))
        else:
            for c in range(cols):
                dst.unsafe_store(c, tf_sub(dst.unsafe_load(c), line.unsafe_load(c)))


def skk_kernel(src: F32Ptr, first: I32Ptr, rows: I32Ptr, sign: I32Ptr, dst: F32Ptr, cols: Int64, count: Int64,
               cells: Int64, total: Int64):
    """Unit t: an entry of its matrix's sketch (`cells` entries a matrix)."""
    var t = _gid()
    if t < Int(total):
        var b = t // Int(cells)
        sk_unit(t - b * Int(cells), Int(cols), src.unsafe_offset(b * Int(count) * Int(cols)), first, rows, sign, dst.unsafe_offset(b * Int(cells)))


@always_inline
def sk_merge_unit(t: Int, n: Int, w: Int, src: LdI64Ptr, dst: LdI64Ptr):
    """One key of a merge of sorted runs of w distinct keys in pairs: its place is its own rank in its run and the number
    of smaller keys in the other."""
    var base = t // (2 * w) * (2 * w)
    var middle = min(base + w, n)
    var key = src.unsafe_load(t)
    var own = t - base if t < middle else t - middle
    var lo = middle if t < middle else base
    var hi = min(base + 2 * w, n) if t < middle else middle
    var from_at = lo
    while lo < hi:  # the first key of the other run that is not smaller
        var at = (lo + hi) // 2
        if src.unsafe_load(at) < key:
            lo = at + 1
        else:
            hi = at
    dst.unsafe_store(base + own + lo - from_at, key)


@always_inline
def sk_first_unit(i: Int, n: Int, keys: LdI64Ptr, first: I32Ptr):
    """Where the rows of A that go to row i start among the sorted keys h_j n + j."""
    var lo = 0
    var hi = n
    var bound = Int64(i) * Int64(n)
    while lo < hi:
        var at = (lo + hi) // 2
        if keys.unsafe_load(at) < bound:
            lo = at + 1
        else:
            hi = at
    first.unsafe_store(i, Int32(lo))


def skk_draw_kernel(keys: LdI64Ptr, to: I32Ptr, sign: I32Ptr, seed: UInt32, size: Int64, count: Int64):
    var j = _gid()
    if j < Int(count):
        kfeat_pcs_draw_item(j, seed, Int(size), to, sign)
        keys.unsafe_store(j, Int64(to.unsafe_load(j)) * count + Int64(j))


def skk_merge_kernel(src: LdI64Ptr, dst: LdI64Ptr, w: Int64, count: Int64):
    var t = _gid()
    if t < Int(count):
        sk_merge_unit(t, Int(count), Int(w), src, dst)


def skk_first_kernel(keys: LdI64Ptr, first: I32Ptr, size: Int64, count: Int64):
    var i = _gid()
    if i <= Int(size):
        sk_first_unit(i, Int(count), keys, first)


def skk_rows_kernel(keys: LdI64Ptr, rows: I32Ptr, count: Int64):
    var t = _gid()
    if t < Int(count):
        rows.unsafe_store(t, Int32(keys.unsafe_load(t) % count))


@always_inline
def _dlp(buf: DeviceBuffer[DType.int64]) -> LdI64Ptr:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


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


def sk_apply[DEVICE: Bool](seed: UInt32, src: Int, items: Int, count: Int, cols: Int, dst: F32Ptr, size: Int,
                           there: Bool = False) raises:
    """S A of each of the `items` count x cols matrices at `src` into the size x cols words of its own at dst: one table
    for all (as SciPy), made on the call's column: a GPU draws it and sorts the pairs (h_j, j) by merges, which lists the
    same rows in the same order as `SketchTable`. there (lane w924): src and dst are device memory, read and written where
    they lie."""
    var a = F32Ptr(unsafe_from_address=src)
    var total = items * size * cols
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var ab = lent_words[DType.float32](ctx, src, items * count * cols, there)
        var fb = ctx.enqueue_create_buffer[DType.int32](size + 1)
        var rb = ctx.enqueue_create_buffer[DType.int32](count)
        var sb = ctx.enqueue_create_buffer[DType.int32](count)
        var db = answer_words[DType.float32](ctx, Int(dst), total, there)
        var k1 = ctx.enqueue_create_buffer[DType.int64](count)
        var k2 = ctx.enqueue_create_buffer[DType.int64](count)
        # (the draws' rows h_j lie in `rb` until the sorted list replaces them)
        ctx.enqueue_function[skk_draw_kernel](_dlp(k1), _dip(rb), _dip(sb), seed, Int64(size), Int64(count),
                                              grid_dim=_grid(count), block_dim=GE_TPB)
        var keys = _dlp(k1)
        var other = _dlp(k2)
        var w = 1
        while w < count:  # driver-loop: over the merges
            ctx.enqueue_function[skk_merge_kernel](keys, other, Int64(w), Int64(count), grid_dim=_grid(count),
                                                   block_dim=GE_TPB)
            swap(keys, other)
            w *= 2
        ctx.enqueue_function[skk_first_kernel](keys, _dip(fb), Int64(size), Int64(count), grid_dim=_grid(size + 1),
                                               block_dim=GE_TPB)
        ctx.enqueue_function[skk_rows_kernel](keys, _dip(rb), Int64(count), grid_dim=_grid(count), block_dim=GE_TPB)
        ctx.enqueue_function[skk_kernel](_dfp(ab), _dip(fb), _dip(rb), _dip(sb), _dfp(db), Int64(cols), Int64(count),
                                         Int64(size * cols), Int64(total), grid_dim=_grid(total), block_dim=GE_TPB)
        answer_land(ctx, db, Int(dst), total, there, FN_F32)
        ctx.synchronize()
        _ = ab^  # read by the queued launch and copies above: named past the drain
        _ = fb^
        _ = rb^
        _ = sb^
        _ = db^
        _ = k1^
        _ = k2^
    else:
        var table = SketchTable(size, count, seed)
        var first = _ip(table.first)
        var rows = _ip(table.rows)
        var sign = _ip(table.sign)

        def row(r: Int) {imm a, imm first, imm rows, imm sign, imm dst, imm cols, imm count, imm size}:
            var b = r // size
            sk_row(r - b * size, cols, a.unsafe_offset(b * count * cols), first, rows, sign, dst.unsafe_offset(r * cols))

        host_parallelize(row, items * size, 2 * items * count * cols)
        _ = table^  # read through its lists' pointers by the tasks above
