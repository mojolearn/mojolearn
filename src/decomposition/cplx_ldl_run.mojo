# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""linalg.ldl OF COMPLEX MATRICES (lane w797, 2026-12-23), complex64, on the host column and on this library's GPU: the steps of
decomposition/ldl_run.mojo (its module note) in complex words, HERM a compile-time choice made once per call:

  HERM True   P A P^T = L D L^H of a Hermitian A (LAPACK hetf2): D's diagonal real; a diagonal entry's imaginary part is
              not read
  HERM False  P A P^T = L D L^T of a complex symmetric A (LAPACK sytf2)

An entry's size in the choice of a pivot is |re| + |im|, LAPACK's. The upper factorization is the lower one of A with its
order reversed, and the answers' places are the real one's (`ld_place`, `ld_from`). Every unit is one function of this file,
called by the host's tasks and by the kernels alike. No state."""
from core.device_lent import answer_land, answer_words, lent_words
from core.fn_entry_kit import FN_F32
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from decomposition.cplx_cells import cx_at, cx_conj, cx_mul, cx_over, cx_put, cx_scale, cx_size
from decomposition.eig_general_cells import CF, _abs1, _ge_cdiv, _ge_mulsub
from decomposition.eig_general_run import GE_TPB, _dfp, _dip, _fp, _gid, _grid, _ip
from decomposition.ldl_run import LD_ALPHA, LD_AT, LD_NEXT, LD_SIZE, LD_STATE, LdI64Ptr, ld_from, ld_place, _sy
from decomposition.tri_wave_cells import _csub
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_div, tf_fma, tf_mul


@always_inline
def _across[HERM: Bool](z: CF) -> CF:
    """The entry (j, i) of an entry (i, j)."""
    comptime if HERM:
        return cx_conj(z)
    else:
        return z


@always_inline
def _change[HERM: Bool](w: F32Ptr, n: Int, k: Int, kk: Int, pivot: Int):
    """Rows and columns kk < pivot of the working matrix exchanged (its lower triangle; the columns before k hold L)."""
    for j in range(n):
        if j == kk or j == pivot:
            continue
        var one = _sy(w, n, kk, j) if j >= k else kk * n + j
        var two = _sy(w, n, pivot, j) if j >= k else pivot * n + j
        var x = cx_at(w, one)
        var y = cx_at(w, two)
        if j > kk and j < pivot:
            # one of the two is kept in its column, the other in its row
            x = _across[HERM](x)
            y = _across[HERM](y)
        cx_put(w, one, y)
        cx_put(w, two, x)
    var held = cx_at(w, kk * n + kk)
    cx_put(w, kk * n + kk, cx_at(w, pivot * n + pivot))
    cx_put(w, pivot * n + pivot, held)
    cx_put(w, pivot * n + kk, _across[HERM](cx_at(w, pivot * n + kk)))


@always_inline
def lc_lead[HERM: Bool](w: F32Ptr, n: Int, pi: I32Ptr, size: I32Ptr, st: I32Ptr, c: F32Ptr):
    """`ld_lead` in complex words; c: the step's two columns before their division (n pairs each), then after it."""
    var k = Int(st.unsafe_load(LD_NEXT))
    if k >= n:
        st.unsafe_store(LD_SIZE, Int32(0))
        return
    var own = _abs1(cx_at(w, k * n + k))
    var most = Float32(0.0)
    var r = k
    for i in range(k + 1, n):
        var v = _abs1(cx_at(w, i * n + k))
        if v > most:
            most = v
            r = i
    var step = 1
    var pivot = k
    if own < tf_mul(LD_ALPHA, most):
        var beside = Float32(0.0)
        for j in range(k, n):
            if j != r:
                beside = max(beside, _abs1(cx_at(w, _sy(w, n, r, j))))
        if tf_mul(own, tf_div(beside, most)) < tf_mul(LD_ALPHA, most):
            pivot = r
            if _abs1(cx_at(w, r * n + r)) < tf_mul(LD_ALPHA, beside):
                step = 2
    var kk = k + step - 1
    if pivot != kk:
        _change[HERM](w, n, k, kk, pivot)
        var name = pi.unsafe_load(kk)
        pi.unsafe_store(kk, pi.unsafe_load(pivot))
        pi.unsafe_store(pivot, name)
    size.unsafe_store(k, Int32(step))
    var zero = CF(Float32(0.0), Float32(0.0))
    if step == 2:
        size.unsafe_store(k + 1, Int32(0))
        var b = cx_at(w, (k + 1) * n + k)
        var a = cx_at(w, k * n + k)
        var e = cx_at(w, (k + 1) * n + k + 1)
        # (l0, l1) = (x0, x1) D^-1, D scaled by its off-diagonal entry's size (HERM) or by the entry
        var turn = CF(Float32(1.0), Float32(0.0))
        var back = turn
        var g: CF
        comptime if HERM:
            var d = cx_size(b)
            turn = cx_over(b, d)
            back = cx_conj(turn)
            a = cx_over(a, d)
            e = cx_over(e, d)
            g = CF(tf_div(tf_div(Float32(1.0), tf_fma(a[0], e[0], Float32(-1.0))), d), Float32(0.0))
        else:
            a = _ge_cdiv(a, b)
            e = _ge_cdiv(e, b)
            var det = cx_mul(_csub(cx_mul(a, e), turn), b)
            g = _ge_cdiv(turn, det)
        for i in range(k + 2, n):
            var x0 = cx_at(w, i * n + k)
            var x1 = cx_at(w, i * n + k + 1)
            var l0 = cx_mul(g, _ge_mulsub(cx_mul(e, x0), turn, x1))
            var l1 = cx_mul(g, _ge_mulsub(cx_mul(a, x1), back, x0))
            cx_put(c, i, x0)
            cx_put(c, n + i, x1)
            cx_put(c, 2 * n + i, l0)
            cx_put(c, 3 * n + i, l1)
            cx_put(w, i * n + k, l0)
            cx_put(w, i * n + k + 1, l1)
    else:
        var d = cx_at(w, k * n + k)
        var singular = _abs1(d) == Float32(0.0)
        for i in range(k + 1, n):
            var x = cx_at(w, i * n + k)
            var l = zero
            if not singular:
                comptime if HERM:
                    l = cx_over(x, d[0])
                else:
                    l = _ge_cdiv(x, d)
            cx_put(c, i, x)
            cx_put(c, 2 * n + i, l)
            cx_put(w, i * n + k, l)
    st.unsafe_store(LD_SIZE, Int32(step))
    st.unsafe_store(LD_AT, Int32(k))
    st.unsafe_store(LD_NEXT, Int32(k + step))


@always_inline
def lc_row[HERM: Bool](w: F32Ptr, n: Int, i: Int, st: I32Ptr, c: F32Ptr):
    """Row i of the trailing triangle after the step: W_ij -= l_i x_j^H (x_j^T), j ascending to i."""
    var step = Int(st.unsafe_load(LD_SIZE))
    var first = Int(st.unsafe_load(LD_AT)) + step
    if step == 0 or i < first:
        return
    var l0 = cx_at(c, 2 * n + i)
    var l1 = cx_at(c, 3 * n + i)
    for j in range(first, i + 1):
        var x = _ge_mulsub(cx_at(w, i * n + j), l0, _across[HERM](cx_at(c, j)))
        if step == 2:
            x = _ge_mulsub(x, l1, _across[HERM](cx_at(c, n + j)))
        comptime if HERM:
            if j == i:
                x = CF(x[0], Float32(0.0))
        cx_put(w, i * n + j, x)


@always_inline
def lc_out_unit[HERM: Bool](i: Int, j: Int, n: Int, lower: Bool, to: Int, place: Int, second: Bool, w: F32Ptr, lu: F32Ptr,
                            d: F32Ptr):
    """`ld_out_unit` in complex words."""
    var v = cx_at(w, i * n + j)
    var at = j if lower else n - 1 - j
    if j == i:
        cx_put(lu, to * n + at, CF(Float32(1.0), Float32(0.0)))
        cx_put(d, place * n + place, v)
    elif second and j == i - 1:
        cx_put(d, place * n + at, v)
        cx_put(d, at * n + place, _across[HERM](v))
    else:
        cx_put(lu, to * n + at, v)


@always_inline
def lc_take_unit[HERM: Bool](t: Int, n: Int, lower: Bool, src: F32Ptr, w: F32Ptr):
    """Word t of the working matrix (its lower triangle is what the factorization reads)."""
    var z = cx_at(src, ld_from(t, n * n, lower))
    comptime if HERM:
        if t % (n + 1) == 0:
            z = CF(z[0], Float32(0.0))
    cx_put(w, t, z)


def lck_start_kernel[HERM: Bool](src: F32Ptr, w: F32Ptr, pi: I32Ptr, n: Int64, lower: Int32, total: Int64):
    """Unit t: word t of the stack's working matrices, and a word of the identity order."""
    var t = _gid()
    if t < Int(total):
        var cells = Int(n) * Int(n)
        var b = t // cells
        if t < Int(total) // Int(n):
            pi.unsafe_store(t, Int32(t % Int(n)))
        lc_take_unit[HERM](t - b * cells, Int(n), lower != Int32(0), src.unsafe_offset(2 * b * cells), w.unsafe_offset(2 * b * cells))


def lck_lead_kernel[HERM: Bool](w: F32Ptr, pi: I32Ptr, size: I32Ptr, st: I32Ptr, c: F32Ptr, n: Int64, items: Int64):
    """One thread per matrix of the stack."""
    var b = _gid()
    if b < Int(items):
        var at = b * Int(n)
        lc_lead[HERM](w.unsafe_offset(2 * at * Int(n)), Int(n), pi.unsafe_offset(at), size.unsafe_offset(at), st.unsafe_offset(b * LD_STATE), c.unsafe_offset(8 * at))


def lck_rows_kernel[HERM: Bool](w: F32Ptr, st: I32Ptr, c: F32Ptr, n: Int64, start: Int64, total: Int64):
    """Unit t: a row of its matrix from row `start` on (the trailing triangle never starts above it)."""
    var t = _gid()
    if t < Int(total):
        var each = Int(n) - Int(start)
        var b = t // each
        lc_row[HERM](w.unsafe_offset(2 * b * Int(n) * Int(n)), Int(n), Int(start) + t - b * each, st.unsafe_offset(b * LD_STATE),
                     c.unsafe_offset(8 * b * Int(n)))


def lck_out_kernel[HERM: Bool](w: F32Ptr, pi: I32Ptr, size: I32Ptr, lu: F32Ptr, d: F32Ptr, perm: LdI64Ptr, n_in: Int64,
                               lower: Int32, total: Int64):
    """Unit t: word t of the factored stack; a diagonal word's thread writes its place of perm too."""
    var t = _gid()
    if t < Int(total):
        var n = Int(n_in)
        var r = t // n
        var b = r // n
        var i = r - b * n
        var j = t - r * n
        if j > i:
            return
        var at = 2 * b * n * n
        var to = ld_place(i, n, lower != Int32(0), pi.unsafe_offset(b * n), size.unsafe_offset(b * n))
        if i == j:
            perm.unsafe_store(b * n + Int(to[1]), to[0])
        lc_out_unit[HERM](i, j, n, lower != Int32(0), Int(to[0]), Int(to[1]), to[2] != Int64(0), w.unsafe_offset(at), lu.unsafe_offset(at), d.unsafe_offset(at))


def _host_one[HERM: Bool](src: F32Ptr, w: F32Ptr, n: Int, lower: Bool, pi: I32Ptr, size: I32Ptr, st: I32Ptr, c: F32Ptr,
                          lu: F32Ptr, d: F32Ptr, perm: LdI64Ptr):
    """One matrix on the host, the rows of each step split over the cores."""
    var cells = n * n

    def triangle(i: Int) {imm src, imm w, imm n, imm lower, imm pi}:
        pi.unsafe_store(i, Int32(i))
        for t in range(i * n, i * n + i + 1):  # parallel: this task's row of the lower triangle
            lc_take_unit[HERM](t, n, lower, src, w)

    host_parallelize(triangle, n, 2 * cells)
    while Int(st.unsafe_load(LD_NEXT)) < n:  # driver-loop: over the factorization's steps
        lc_lead[HERM](w, n, pi, size, st, c)
        var next = Int(st.unsafe_load(LD_NEXT))
        var left = n - next

        def row(k: Int) {imm w, imm n, imm st, imm c, imm next}:
            lc_row[HERM](w, n, next + k, st, c)

        host_parallelize(row, left, 8 * left * left)

    def unpack(i: Int) {imm w, imm n, imm lower, imm pi, imm size, imm lu, imm d, imm perm}:
        var to = ld_place(i, n, lower, pi, size)
        perm.unsafe_store(Int(to[1]), to[0])
        for j in range(i + 1):  # parallel: this task's row
            lc_out_unit[HERM](i, j, n, lower, Int(to[0]), Int(to[1]), to[2] != Int64(0), w, lu, d)

    host_parallelize(unpack, n, 2 * cells)


def lck_turning_kernel(src: MutPointer[UInt32, MutAnyOrigin], found: I32Ptr, n: Int64, rows: Int64):
    """Unit r, a row of the stack: found is 1 once a diagonal entry's imaginary part is not zero. By its bits but the sign's:
    a GPU's float compare may take a subnormal number for zero, the host's does not."""
    var r = _gid()
    if r < Int(rows):
        if (src.unsafe_load(2 * (r * Int(n) + r % Int(n)) + 1) << 1) != 0:
            found.unsafe_store(0, Int32(1))


def lc_turning(src: Int, items: Int, n: Int) raises -> Bool:
    """Whether a diagonal entry of the `items` >= 1 complex64 n x n matrices at device address `src` has an imaginary part: one
    launch for the stack, one word home. A GPU run's."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    var rows = items * n
    var words = lent_words[DType.uint32](ctx, src, 2 * rows * n, True)
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    flag.enqueue_fill(Int32(0))
    ctx.enqueue_function[lck_turning_kernel](words.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](),
                                             _dip(flag), Int64(n), Int64(rows), grid_dim=_grid(rows), block_dim=GE_TPB)
    var home = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flag)
    ctx.synchronize()
    _ = words^  # read by the launch and the copy the wait ended
    _ = flag^
    return home[0] != Int32(0)


def lc_run[HERM: Bool, DEVICE: Bool](src: Int, items: Int, n: Int, lower: Bool, lu: F32Ptr, d: F32Ptr,
                                     mut perms: List[Int64], there: Bool = False) raises:
    """`ld_run` of the `items` complex64 n x n matrices at `src`: lu and d (items n^2 pairs each, zeros before) and perms
    (items n words). there: the matrices, lu and d are device memory, read and written where they lie."""
    var a = F32Ptr(unsafe_from_address=src)
    var perm = perms.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var rows = items * n
    var total = rows * n
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var ab = lent_words[DType.float32](ctx, src, 2 * total, there)
        var wb = ctx.enqueue_create_buffer[DType.float32](2 * total)
        var pib = ctx.enqueue_create_buffer[DType.int32](rows)
        var szb = ctx.enqueue_create_buffer[DType.int32](rows)
        var stb = ctx.enqueue_create_buffer[DType.int32](items * LD_STATE)
        var cb = ctx.enqueue_create_buffer[DType.float32](8 * rows)
        var lub = answer_words[DType.float32](ctx, Int(lu), 2 * total, there)
        var ddb = answer_words[DType.float32](ctx, Int(d), 2 * total, there)
        var pmb = ctx.enqueue_create_buffer[DType.int64](rows)
        stb.enqueue_fill(Int32(0))
        lub.enqueue_fill(Float32(0.0))
        ddb.enqueue_fill(Float32(0.0))
        var w = _dfp(wb)
        var pi = _dip(pib)
        var size = _dip(szb)
        var st = _dip(stb)
        var c = _dfp(cb)
        var pm = pmb.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var form = Int32(1 if lower else 0)
        ctx.enqueue_function[lck_start_kernel[HERM]](_dfp(ab), w, pi, Int64(n), form, Int64(total), grid_dim=_grid(total),
                                                     block_dim=GE_TPB)
        for s in range(n):  # driver-loop: over the factorization's steps (step s starts at column s or later)
            ctx.enqueue_function[lck_lead_kernel[HERM]](w, pi, size, st, c, Int64(n), Int64(items), grid_dim=_grid(items),
                                                        block_dim=GE_TPB)
            var owed = items * (n - s - 1)
            if owed > 0:
                ctx.enqueue_function[lck_rows_kernel[HERM]](w, st, c, Int64(n), Int64(s + 1), Int64(owed),
                                                            grid_dim=_grid(owed), block_dim=GE_TPB)
        ctx.enqueue_function[lck_out_kernel[HERM]](w, pi, size, _dfp(lub), _dfp(ddb), pm, Int64(n), form, Int64(total),
                                                   grid_dim=_grid(total), block_dim=GE_TPB)
        answer_land(ctx, lub, Int(lu), 2 * total, there, FN_F32)
        answer_land(ctx, ddb, Int(d), 2 * total, there, FN_F32)
        ctx.enqueue_copy(dst_ptr=perm, src_buf=pmb)
        ctx.synchronize()
        _ = ab^  # read by the queued launches and copies above: named past the drain
        _ = wb^
        _ = pib^
        _ = szb^
        _ = stb^
        _ = cb^
        _ = lub^
        _ = ddb^
        _ = pmb^
    else:
        var wl = List[Float32](unsafe_uninit_length=2 * total)
        var pil = List[Int32](length=rows, fill=Int32(0))
        var szl = List[Int32](length=rows, fill=Int32(0))
        var stl = List[Int32](length=items * LD_STATE, fill=Int32(0))
        var cl = List[Float32](length=8 * rows, fill=Float32(0.0))
        var w = _fp(wl)
        var pi = _ip(pil)
        var size = _ip(szl)
        var st = _ip(stl)
        var c = _fp(cl)

        def matrix(b: Int) {imm a, imm w, imm n, imm lower, imm pi, imm size, imm st, imm c, imm lu, imm d, imm perm}:
            var at = b * n
            _host_one[HERM](a.unsafe_offset(2 * at * n), w.unsafe_offset(2 * at * n), n, lower, pi.unsafe_offset(at), size.unsafe_offset(at), st.unsafe_offset(b * LD_STATE), c.unsafe_offset(8 * at),
                            lu.unsafe_offset(2 * at * n), d.unsafe_offset(2 * at * n), perm.unsafe_offset(at))

        host_parallelize(matrix, items, 4 * total * n)
        _ = len(wl)  # read through their pointers by the tasks above
        _ = len(pil)
        _ = len(szl)
        _ = len(stl)
        _ = len(cl)
    _ = len(perms)  # written through its pointer above
