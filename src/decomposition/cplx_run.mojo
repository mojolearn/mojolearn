# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RUN OF THE COMPLEX FACTORIZATIONS (lane w797, 2026-12-23) on the host column and on this library's GPU: one matrix (or
one pencil) of complex64 words through the one body decomposition/cplx_cells.mojo (its module note names the steps). Every
unit is a function of that file, called by the host's tasks and by the kernels alike, so the host column and every GPU
column make the same words.

  cx_form   the Schur form A = Z T Z^H, or (PENCIL) the QZ form A = Q S Z^H, B = Q P Z^H, ordered when `sort` says so
  cx_qr     A = Q R, R's diagonal real and not negative
  cx_svd    A = U diag(s) V^H of an A with no fewer rows than columns

A GPU's runs read and leave their matrices on the device (`cx_qr_there`, `cx_svd_there`, `CxForm.there`): what comes home is
the singular values and the words that end an iteration.

THE HOST COLUMN. A step's lines, a batch's columns, a round's pairs are split over the cores. THE GPU. One launch per step's
reflector and per set of lines; the iterations as rounds, each one block for the sweep's batches and one thread per line for
what the sweep owes; a Jacobi round one thread per pair. The host reads the state words once every GE_ROUNDS_PER_READ
rounds, and one word per pair after each Jacobi sweep: how many are needed is known only by running them.

A matrix is first multiplied by the power of two that brings its largest part into [1, 2) (exact), undone on the answers.
CARE: once per matrix. No state: a second binary compiling this file holds nothing; the device context is the tridiagonal
functions' (decomposition/tridiag_fn_run.mojo TD_CTX_SLOT)."""
from max.gpu import thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import device_view
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.neural_context import process_ctx
from decomposition.cplx_cells import (
    CX_ORDER_STATE, CX_STEP, CX_SVD_SWEEPS, cx_at, cx_chase, cx_columns_steps, cx_factor_steps, cx_far_unit, cx_advance,
    cx_house, cx_house_columns, cx_house_line, cx_jacobi_unit, cx_left_chain, cx_length_unit, cx_lines,
    cx_order_advance, cx_order_far_unit, cx_put, cx_q_unit, cx_r_unit, cx_reduce_left_unit, cx_reduce_right_unit,
    cx_right_chain, cx_round, cx_rows_together, cx_svd_out_unit, cx_thresholds, cx_turn_row_unit, cx_turns_unit,
    cx_work_words,
)
from decomposition.eig_general_cells import (
    CF, GE_FAILED, GE_HOST_STEPS, GE_NONE, GE_STATE, GE_STEPS, GE_ST_DONE, GE_ST_KIND, GE_ST_TOP, GE_ST_WIN, GE_SWEEP,
    ge_fold_exponent, ge_row_max,
)
from decomposition.eig_general_run import (
    GE_ROUNDS_PER_READ, GE_TEAM, GE_TPB, gek_exponent_kernel, gek_rowmax_kernel, gek_scale_kernel, _dfp, _dip, _fp, _gid,
    _grid, _ip, _state_words,
)
from decomposition.qz_cells import gq_square_sum
from decomposition.schur_order_cells import SO_AT, SO_DONE, SO_NONE, SO_REFUSED, SO_SDIM
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_ldexp


struct CxForm(Movable):
    """The answers of `cx_form`: n x n matrices of (re, im) pairs, row major. A Schur form fills s (T) and z."""
    var n: Int
    var s: List[Float32]
    var p: List[Float32]
    var q: List[Float32]
    var z: List[Float32]
    var count: Int  # how many eigenvalues met the order's condition
    #: on a GPU, asked to stay there (lane w924a): the device words of s and z, then of a pencil's p and q; the lists are empty
    var there: List[DeviceBuffer[DType.float32]]

    def __init__(out self, n: Int, pencil: Bool, stays: Bool = False):
        var words = 0 if stays else 2 * n * n
        self.there = List[DeviceBuffer[DType.float32]]()
        self.n = n
        self.s = List[Float32](length=words, fill=Float32(0.0))
        self.z = List[Float32](length=words, fill=Float32(0.0))
        self.p = List[Float32](length=words if pencil else 1, fill=Float32(0.0))
        self.q = List[Float32](length=words if pencil else 1, fill=Float32(0.0))
        self.count = 0


def _converged(done: Int32) raises:
    if Int(done) == GE_FAILED:
        raise Error("LinAlgError: Schur form not found. Possibly ill-conditioned.")


def _ordered[PENCIL: Bool](so: List[Int32], mut form: CxForm) raises:
    if Int(so[SO_DONE]) == SO_REFUSED:
        raise Error("ValueError: Reordering of (A, B) failed because the transformed matrix pair (A, B) would be too far "
            + "from generalized Schur form; the problem is very ill-conditioned. (A, B) may have been partially reordered.")
    form.count = Int(so[SO_SDIM])


def _order_words() -> List[Int32]:
    var so = List[Int32](length=CX_ORDER_STATE, fill=Int32(0))
    so[SO_AT] = Int32(-1)
    return so^


# ---------------------------------------------------------------- the host column


def _host_shift(src: F32Ptr, dst: F32Ptr, rows: Int, width: Int, k: Int):
    """dst = src 2^k over rows x width float32 words (src may be dst)."""

    def row(r: Int) {imm src, imm dst, imm width, imm k}:
        for t in range(r * width, (r + 1) * width):  # parallel: this task's row
            dst.unsafe_store(t, tf_ldexp(src.unsafe_load(t), k))

    host_parallelize(row, rows, rows * width)


def _host_scaled(src: F32Ptr, dst: F32Ptr, rows: Int, width: Int) -> Int:
    """dst = src scaled; answers the scale's exponent."""
    var most = List[Float32](length=rows, fill=Float32(0.0))
    var mp = _fp(most)

    def largest(r: Int) {imm src, imm mp, imm width}:
        mp.unsafe_store(r, ge_row_max(src, width, r))

    host_parallelize(largest, rows, rows * width)
    var k = ge_fold_exponent(mp, rows)
    _ = len(most)  # read through its pointer above
    _host_shift(src, dst, rows, width, k)
    return k


def _host_identity(z: F32Ptr, rows: Int, cols: Int):
    """Ones on the diagonal of a rows x cols matrix of zeros."""
    for r in range(min(rows, cols)):  # small-loop(the identity's diagonal; the words are zero)
        z.unsafe_store(2 * (r * cols + r), Float32(1.0))


def _host_columns(x: F32Ptr, n: Int, v: F32Ptr, tau: Float32, rows: Int, top: Int, first: Int, sums: F32Ptr):
    """The reflector on the columns first .. n - 1 of the rows x n matrix x, a chunk of columns a task."""
    var count = n - first
    if count <= 0:
        return
    var work = 16 * count * (rows - top)
    var tasks = host_predict_task_count_work(count, work)
    var chunk = host_predict_chunk(count, tasks)

    def columns(t: Int) {imm x, imm n, imm v, imm tau, imm rows, imm top, imm first, imm chunk, imm sums}:
        var lo = first + t * chunk
        cx_house_columns(x, n, v, tau, rows, top, lo, min(lo + chunk, n), sums)

    host_parallelize(columns, tasks, work)


def _host_rows(x: F32Ptr, n: Int, v: F32Ptr, tau: Float32, top: Int):
    """The reflector on every row of the n x n matrix x."""

    def row(r: Int) {imm x, imm n, imm v, imm tau, imm top}:
        cx_house_line[True](x.unsafe_offset(2 * r * n), 1, v, tau, n, top)

    host_parallelize(row, n, 16 * n * (n - top))


def _host_reduce[PENCIL: Bool](h: F32Ptr, t: F32Ptr, z: F32Ptr, q: F32Ptr, n: Int, rf: F32Ptr):
    """The reduction before the iteration: the reflector at rf, the running sums 2 n words on, tau 6 n words on."""
    var tau_at = rf.unsafe_offset(CX_STEP * n)
    var sums = rf.unsafe_offset(2 * n)
    comptime if PENCIL:
        for k in range(n - 1):  # driver-loop: over B's factorization's steps (each reads the last one's answer)
            cx_house(t, n, n, k, k, rf, tau_at)
            var tau = tau_at.unsafe_load(0)
            if tau == Float32(0.0):
                continue
            _host_columns(h, n, rf, tau, n, k, 0, sums)
            _host_columns(t, n, rf, tau, n, k, k + 1, sums)
            _host_rows(q, n, rf, tau, k)
        for j in range(n - 2):  # driver-loop: over the reduction's columns
            cx_left_chain(h, n, j, rf)
            var work = 24 * (n - j) * 3 * n

            def left(u: Int) {imm h, imm t, imm q, imm n, imm j, imm rf}:
                cx_reduce_left_unit(u, n, j, h, t, q, rf)

            host_parallelize(left, 3 * n, work)
            cx_right_chain(t, n, j, rf)

            def right(u: Int) {imm h, imm t, imm z, imm n, imm j, imm rf}:
                cx_reduce_right_unit(u, n, j, h, t, z, rf)

            host_parallelize(right, 3 * n, work)
        var squares = List[Float32](length=2 * n, fill=Float32(0.0))
        var sp = _fp(squares)

        def square(r: Int) {imm h, imm t, imm sp, imm n}:
            sp.unsafe_store(r, gq_square_sum(h.unsafe_offset(2 * r * n), 2 * n))
            sp.unsafe_store(n + r, gq_square_sum(t.unsafe_offset(2 * r * n), 2 * n))

        host_parallelize(square, n, 4 * n * n)
        cx_thresholds(sp, sp.unsafe_offset(n), n, rf)
        _ = len(squares)  # read through its pointer above
    else:
        for k in range(n - 2):  # driver-loop: over the reduction's steps (each reflector reads the last one's answer)
            cx_house(h, n, n, k, k + 1, rf, tau_at)
            var tau = tau_at.unsafe_load(0)
            if tau == Float32(0.0):
                continue
            _host_columns(h, n, rf, tau, n, k + 1, k + 1, sums)
            _host_rows(h, n, rf, tau, k + 1)
            _host_rows(z, n, rf, tau, k + 1)


def _host_iterate[PENCIL: Bool](h: F32Ptr, t: F32Ptr, z: F32Ptr, q: F32Ptr, n: Int, st: I32Ptr, rf: F32Ptr):
    """The rounds of `cx_round`, their lines split over the cores."""
    while st.unsafe_load(GE_ST_DONE) == Int32(0):  # driver-loop: over the rounds (each starts from the last one's words)
        cx_advance[PENCIL](h, t, n, st, rf)
        var kind = Int(st.unsafe_load(GE_ST_KIND))
        if kind == GE_NONE:
            continue
        var top = Int(st.unsafe_load(GE_ST_TOP))
        var bottom = Int(st.unsafe_load(GE_ST_WIN))
        var first = 0
        var steps = 1
        if kind == GE_SWEEP:
            # the batches take the columns right of the window along
            first = n
            steps = bottom - top
            var k0 = top
            while k0 < bottom:  # driver-loop: over the sweep's batches (each reads the last one's words)
                var k1 = min(k0 + GE_HOST_STEPS, bottom)
                cx_chase[PENCIL](h, t, n, k0, k1, top, bottom, rf)
                var from_column = k1 + 1
                var columns = n - from_column
                if columns > 0:
                    var work = 24 * (k1 - k0) * columns
                    var parts = host_predict_task_count_work(columns, work)
                    var each = host_predict_chunk(columns, parts)

                    def near(u: Int) {imm h, imm t, imm n, imm k0, imm k1, imm from_column, imm each, imm rf}:
                        var lo = from_column + u * each
                        var hi = min(lo + each, n)
                        cx_rows_together(h, n, k0, k1, lo, hi, rf)
                        comptime if PENCIL:
                            cx_rows_together(t, n, k0, k1, lo, hi, rf)

                    host_parallelize(near, parts, work)
                k0 = k1
        var count = cx_lines[PENCIL](n) - first

        def line(u: Int) {imm h, imm t, imm z, imm q, imm n, imm st, imm rf, imm first}:
            cx_far_unit[PENCIL, GE_HOST_STEPS](first + u, n, h, t, z, q, st, rf)

        host_parallelize(line, count, 24 * steps * count)


def _host_form[PENCIL: Bool](a: F32Ptr, b: F32Ptr, sort: Int, mut form: CxForm) raises:
    var n = form.n
    var h = _fp(form.s)
    var t = _fp(form.p)
    var z = _fp(form.z)
    var q = _fp(form.q)
    var rfl = List[Float32](length=cx_work_words(n), fill=Float32(0.0))
    var rf = _fp(rfl)
    var stl = _state_words(1, n)
    var st = _ip(stl)
    var ea = _host_scaled(a, h, n, 2 * n)
    var eb = 0
    comptime if PENCIL:
        eb = _host_scaled(b, t, n, 2 * n)
        _host_identity(q, n, n)
    _host_identity(z, n, n)
    _host_reduce[PENCIL](h, t, z, q, n, rf)
    _host_iterate[PENCIL](h, t, z, q, n, st, rf)
    _converged(stl[GE_ST_DONE])
    if sort != SO_NONE:
        var sol = _order_words()
        var so = _ip(sol)
        while so.unsafe_load(SO_DONE) == Int32(0):  # driver-loop: over the order's rounds
            cx_order_advance[PENCIL](h, t, n, sort, eb - ea, so, rf)
            var count = cx_lines[PENCIL](n)

            def line(u: Int) {imm h, imm t, imm z, imm q, imm n, imm so, imm rf}:
                cx_order_far_unit[PENCIL](u, n, h, t, z, q, so, rf)

            host_parallelize(line, count, 24 * 16 * count)
        _ordered[PENCIL](sol, form)
    comptime if PENCIL:
        for j in range(n):  # small-loop(the diagonal: one phase per column, once per pencil)
            cx_turns_unit(j, n, t, rf)

        def turn(u: Int) {imm h, imm t, imm z, imm n, imm rf}:
            cx_turn_row_unit(u, n, h, t, z, rf)

        host_parallelize(turn, 3 * n, 18 * n * n)
        _host_shift(t, t, n, 2 * n, -eb)
    _host_shift(h, h, n, 2 * n, -ea)
    _ = len(rfl)  # read through their pointers above
    _ = len(stl)


def _host_qr(a: F32Ptr, m: Int, n: Int, q_cols: Int, mut q: List[Float32], mut r: List[Float32]):
    var kk = min(m, n)
    var steps = min(m - 1, n)
    var wl = List[Float32](unsafe_uninit_length=2 * m * n)
    var vl = List[Float32](length=2 * m * max(steps, 1), fill=Float32(0.0))
    var tl = List[Float32](length=max(steps, 1), fill=Float32(0.0))
    var sl = List[Float32](length=2 * max(n, q_cols), fill=Float32(0.0))
    var turns = List[Float32](length=2 * kk, fill=Float32(0.0))
    var w = _fp(wl)
    var v = _fp(vl)
    var tau = _fp(tl)
    var sums = _fp(sl)
    var turn = _fp(turns)
    var qp = _fp(q)
    var rp = _fp(r)
    var e = _host_scaled(a, w, m, 2 * n)
    for k in range(steps):  # driver-loop: over the factorization's steps (each reflector reads the last one's answer)
        cx_house(w, n, m, k, k, v.unsafe_offset(2 * m * k), tau.unsafe_offset(k))
        if tl[k] != Float32(0.0):
            _host_columns(w, n, v.unsafe_offset(2 * m * k), tl[k], m, k, k + 1, sums)

    def factor(i: Int) {imm w, imm n, imm turn, imm rp, imm e}:
        cx_r_unit(i, n, w, turn)
        for t in range(2 * i * n, 2 * (i + 1) * n):  # parallel: this task's row, the scale undone
            rp.unsafe_store(t, tf_ldexp(w.unsafe_load(t), -e))

    host_parallelize(factor, kk, 8 * kk * n)
    _host_identity(qp, m, q_cols)
    for k in range(steps - 1, -1, -1):  # driver-loop: over the reflectors, the last one first
        if tl[k] != Float32(0.0):
            _host_columns(qp, q_cols, v.unsafe_offset(2 * m * k), tl[k], m, k, k, sums)
    var count = min(kk, q_cols)

    def turned(i: Int) {imm qp, imm q_cols, imm count, imm turn}:
        cx_q_unit(i, q_cols, count, qp, turn)

    host_parallelize(turned, m, 6 * m * count)
    _ = len(wl)  # every list is read through its pointer above
    _ = len(vl)
    _ = len(sl)
    _ = len(turns)


def _host_svd(a: F32Ptr, m: Int, n: Int, mut u: List[Float32], mut s: List[Float32], mut vh: List[Float32]):
    var wl = List[Float32](unsafe_uninit_length=2 * m * n)
    var cl = List[Float32](unsafe_uninit_length=2 * m * n)
    var vl = List[Float32](length=2 * n * n, fill=Float32(0.0))
    var zl = List[Float32](length=n, fill=Float32(0.0))
    var side = n + n % 2
    var ml = List[Int32](length=max(side // 2, 1), fill=Int32(0))
    var c = _fp(cl)
    var w = _fp(wl)
    var v = _fp(vl)
    var size = _fp(zl)
    var moved = _ip(ml)
    var e = _host_scaled(a, c, m, 2 * n)

    def column(j: Int) {imm c, imm w, imm m, imm n}:
        for i in range(m):  # parallel: this task's column, laid out as a row
            cx_put(w, j * m + i, cx_at(c, i * n + j))

    host_parallelize(column, n, 2 * m * n)
    _host_identity(v, n, n)
    for _ in range(CX_SVD_SWEEPS if n > 1 else 0):  # driver-loop: over the sweeps (each reads the last one's columns)
        for t in range(side // 2):  # small-loop(one word a pair)
            ml[t] = Int32(0)
        for round in range(side - 1):  # driver-loop: over a sweep's rounds of pairs that share no column

            def pair(t: Int) {imm round, imm side, imm n, imm m, imm w, imm v, imm moved}:
                cx_jacobi_unit(t, round, side, n, m, w, v, moved)

            host_parallelize(pair, side // 2, 24 * (m + n) * (side // 2))
        if not _any_moved(ml):
            break
    var up = _fp(u)
    var sp = _fp(s)
    var hp = _fp(vh)

    def length(j: Int) {imm m, imm w, imm size}:
        cx_length_unit(j, m, w, size)

    host_parallelize(length, n, 2 * m * n)

    def place(j: Int) {imm n, imm m, imm w, imm v, imm size, imm up, imm sp, imm hp}:
        cx_svd_out_unit(j, n, m, w, v, size, up, sp, hp)

    host_parallelize(place, n, 2 * (m + n) * n)
    _host_shift(sp, sp, 1, n, -e)
    _ = len(wl)  # every list is read through its pointer above
    _ = len(cl)
    _ = len(vl)
    _ = len(zl)


def _any_moved(moved: List[Int32]) -> Bool:
    for t in range(len(moved)):  # small-loop(one word a pair, ends at the first that is set)
        if moved[t] != Int32(0):
            return True
    return False


# ---------------------------------------------------------------- the device column


def cxk_eye_kernel(z: F32Ptr, cols: Int64, total: Int64):
    """Word t of an identity with `cols` columns."""
    var t = _gid()
    if t < Int(total):
        var r = t // Int(cols)
        cx_put(z, t, CF(Float32(1.0) if t - r * Int(cols) == r else Float32(0.0), Float32(0.0)))


def cxk_house_kernel(x: F32Ptr, v: F32Ptr, tau: F32Ptr, n: Int64, rows: Int64, col: Int64, top: Int64):
    if _gid() == 0:
        cx_house(x, Int(n), Int(rows), Int(col), Int(top), v, tau)


def cxk_columns_kernel(x: F32Ptr, v: F32Ptr, tau: F32Ptr, n: Int64, rows: Int64, top: Int64, first: Int64, total: Int64):
    """Unit t: column first + t of x."""
    var t = _gid()
    if t < Int(total) and tau.unsafe_load(0) != Float32(0.0):
        cx_house_line[False](x.unsafe_offset(2 * (Int(first) + t)), Int(n), v, tau.unsafe_load(0), Int(rows), Int(top))


def cxk_rows_kernel(x: F32Ptr, y: F32Ptr, v: F32Ptr, tau: F32Ptr, n: Int64, top: Int64, total: Int64):
    """Unit t: row t of x, then of y (n rows each)."""
    var t = _gid()
    if t < Int(total) and tau.unsafe_load(0) != Float32(0.0):
        var line = x.unsafe_offset(2 * t * Int(n))
        if t >= Int(n):
            line = y.unsafe_offset(2 * (t - Int(n)) * Int(n))
        cx_house_line[True](line, 1, v, tau.unsafe_load(0), Int(n), Int(top))


def cxk_chain_kernel(h: F32Ptr, t: F32Ptr, rf: F32Ptr, n: Int64, j: Int64, right: Int32):
    if _gid() == 0:
        if right == Int32(0):
            cx_left_chain(h, Int(n), Int(j), rf)
        else:
            cx_right_chain(t, Int(n), Int(j), rf)


def cxk_reduce_kernel[RIGHT: Bool](h: F32Ptr, t: F32Ptr, x: F32Ptr, rf: F32Ptr, n: Int64, j: Int64):
    """x: Q for the row rotations, Z for the column rotations."""
    var u = _gid()
    if u < 3 * Int(n):
        comptime if RIGHT:
            cx_reduce_right_unit(u, Int(n), Int(j), h, t, x, rf)
        else:
            cx_reduce_left_unit(u, Int(n), Int(j), h, t, x, rf)


def cxk_squares_kernel(h: F32Ptr, t: F32Ptr, sums: F32Ptr, n: Int64):
    var r = _gid()
    if r < Int(n):
        sums.unsafe_store(r, gq_square_sum(h.unsafe_offset(2 * r * Int(n)), 2 * Int(n)))
        sums.unsafe_store(Int(n) + r, gq_square_sum(t.unsafe_offset(2 * r * Int(n)), 2 * Int(n)))


def cxk_thresholds_kernel(sums: F32Ptr, rf: F32Ptr, n: Int64):
    if _gid() == 0:
        cx_thresholds(sums, sums.unsafe_offset(Int(n)), Int(n), rf)


def cxk_round_kernel[PENCIL: Bool](h: F32Ptr, t: F32Ptr, st: I32Ptr, rf: F32Ptr, n: Int64):
    """One block: its threads share the round's columns (dev_barrier between the batches)."""
    cx_round[PENCIL](Int(thread_idx.x), GE_TEAM, h, t, Int(n), st, rf)


def cxk_far_kernel[PENCIL: Bool](h: F32Ptr, t: F32Ptr, z: F32Ptr, q: F32Ptr, st: I32Ptr, rf: F32Ptr, n: Int64):
    var u = _gid()
    if u < cx_lines[PENCIL](Int(n)):
        cx_far_unit[PENCIL, GE_STEPS](u, Int(n), h, t, z, q, st, rf)


def cxk_order_kernel[PENCIL: Bool](h: F32Ptr, t: F32Ptr, ea: I32Ptr, eb: I32Ptr, so: I32Ptr, rf: F32Ptr, n: Int64,
                                   sort: Int32):
    if _gid() == 0:
        cx_order_advance[PENCIL](h, t, Int(n), Int(sort), Int(eb.unsafe_load(0)) - Int(ea.unsafe_load(0)), so, rf)


def cxk_order_far_kernel[PENCIL: Bool](h: F32Ptr, t: F32Ptr, z: F32Ptr, q: F32Ptr, so: I32Ptr, rf: F32Ptr, n: Int64):
    var u = _gid()
    if u < cx_lines[PENCIL](Int(n)):
        cx_order_far_unit[PENCIL](u, Int(n), h, t, z, q, so, rf)


def cxk_turns_kernel(t: F32Ptr, turn: F32Ptr, n: Int64):
    var j = _gid()
    if j < Int(n):
        cx_turns_unit(j, Int(n), t, turn)


def cxk_turn_rows_kernel(h: F32Ptr, t: F32Ptr, z: F32Ptr, turn: F32Ptr, n: Int64):
    var u = _gid()
    if u < 3 * Int(n):
        cx_turn_row_unit(u, Int(n), h, t, z, turn)


def cxk_factor_kernel(w: F32Ptr, turn: F32Ptr, n: Int64, count: Int64):
    var i = _gid()
    if i < Int(count):
        cx_r_unit(i, Int(n), w, turn)


def cxk_turned_kernel(q: F32Ptr, turn: F32Ptr, width: Int64, count: Int64, rows: Int64):
    var i = _gid()
    if i < Int(rows):
        cx_q_unit(i, Int(width), Int(count), q, turn)


def cxk_layout_kernel(c: F32Ptr, w: F32Ptr, m: Int64, n: Int64, total: Int64):
    """Word t of the columns of c laid out as rows."""
    var t = _gid()
    if t < Int(total):
        var j = t // Int(m)
        cx_put(w, t, cx_at(c, (t - j * Int(m)) * Int(n) + j))


def cxk_pairs_kernel(w: F32Ptr, v: F32Ptr, moved: I32Ptr, round: Int64, side: Int64, n: Int64, m: Int64):
    var t = _gid()
    if t < Int(side) // 2:
        cx_jacobi_unit(t, Int(round), Int(side), Int(n), Int(m), w, v, moved)


def cxk_length_kernel(w: F32Ptr, size: F32Ptr, m: Int64, n: Int64):
    var j = _gid()
    if j < Int(n):
        cx_length_unit(j, Int(m), w, size)


def cxk_svd_out_kernel(w: F32Ptr, v: F32Ptr, size: F32Ptr, u: F32Ptr, s: F32Ptr, vh: F32Ptr, m: Int64, n: Int64):
    var j = _gid()
    if j < Int(n):
        cx_svd_out_unit(j, Int(n), Int(m), w, v, size, u, s, vh)


def _device_scale(ctx: DeviceContext, x: F32Ptr, most: F32Ptr, ex: I32Ptr, rows: Int, width: Int) raises:
    """x (rows x width words) times the power of two of its largest word, whose exponent goes to ex (the caller holds every
    buffer to its own wait). most: a word a row."""
    ctx.enqueue_function[gek_rowmax_kernel[DType.float32]](x, most, Int64(width), Int64(rows), grid_dim=_grid(rows), block_dim=GE_TPB)
    ctx.enqueue_function[gek_exponent_kernel[DType.float32]](most, ex, Int64(rows), Int64(1), grid_dim=1, block_dim=GE_TPB)
    _device_shift(ctx, x, ex, rows * width, 1)


def _device_shift(ctx: DeviceContext, x: F32Ptr, ex: I32Ptr, words: Int, sign: Int) raises:
    ctx.enqueue_function[gek_scale_kernel[DType.float32]](x, ex, Int32(sign), Int64(words), Int64(words), grid_dim=_grid(words),
                                           block_dim=GE_TPB)


def _device_reduce[PENCIL: Bool](ctx: DeviceContext, h: F32Ptr, t: F32Ptr, z: F32Ptr, q: F32Ptr, n: Int, rf: F32Ptr,
                                 sums: F32Ptr) raises:
    """`_host_reduce` on the GPU."""
    var tau = rf.unsafe_offset(CX_STEP * n)
    comptime if PENCIL:
        for k in range(n - 1):  # driver-loop: over B's factorization's steps
            ctx.enqueue_function[cxk_house_kernel](t, rf, tau, Int64(n), Int64(n), Int64(k), Int64(k), grid_dim=1,
                                                   block_dim=1)
            ctx.enqueue_function[cxk_columns_kernel](h, rf, tau, Int64(n), Int64(n), Int64(k), Int64(0), Int64(n),
                                                     grid_dim=_grid(n), block_dim=GE_TPB)
            ctx.enqueue_function[cxk_columns_kernel](t, rf, tau, Int64(n), Int64(n), Int64(k), Int64(k + 1),
                                                     Int64(n - k - 1), grid_dim=_grid(n - k - 1), block_dim=GE_TPB)
            ctx.enqueue_function[cxk_rows_kernel](q, z, rf, tau, Int64(n), Int64(k), Int64(n), grid_dim=_grid(n),
                                                  block_dim=GE_TPB)
        for j in range(n - 2):  # driver-loop: over the reduction's columns
            ctx.enqueue_function[cxk_chain_kernel](h, t, rf, Int64(n), Int64(j), Int32(0), grid_dim=1, block_dim=1)
            ctx.enqueue_function[cxk_reduce_kernel[False]](h, t, q, rf, Int64(n), Int64(j), grid_dim=_grid(3 * n),
                                                           block_dim=GE_TPB)
            ctx.enqueue_function[cxk_chain_kernel](h, t, rf, Int64(n), Int64(j), Int32(1), grid_dim=1, block_dim=1)
            ctx.enqueue_function[cxk_reduce_kernel[True]](h, t, z, rf, Int64(n), Int64(j), grid_dim=_grid(3 * n),
                                                          block_dim=GE_TPB)
        ctx.enqueue_function[cxk_squares_kernel](h, t, sums, Int64(n), grid_dim=_grid(n), block_dim=GE_TPB)
        ctx.enqueue_function[cxk_thresholds_kernel](sums, rf, Int64(n), grid_dim=1, block_dim=1)
    else:
        for k in range(n - 2):  # driver-loop: over the reduction's steps
            ctx.enqueue_function[cxk_house_kernel](h, rf, tau, Int64(n), Int64(n), Int64(k), Int64(k + 1), grid_dim=1,
                                                   block_dim=1)
            ctx.enqueue_function[cxk_columns_kernel](h, rf, tau, Int64(n), Int64(n), Int64(k + 1), Int64(k + 1),
                                                     Int64(n - k - 1), grid_dim=_grid(n - k - 1), block_dim=GE_TPB)
            ctx.enqueue_function[cxk_rows_kernel](h, z, rf, tau, Int64(n), Int64(k + 1), Int64(2 * n),
                                                  grid_dim=_grid(2 * n), block_dim=GE_TPB)


def cx_load(ctx: DeviceContext, dst: DeviceBuffer[DType.float32], src: F32Ptr, count: Int, there: Bool) raises:
    """The `count` float32 words at `src` into the run's buffer of as many: one upload, or (there: device memory, whose owner
    keeps it past the run) one device copy. Enqueued."""
    if there:
        var theirs = device_view[DType.float32](ctx, Int(src), count)
        ctx.enqueue_copy(dst_buf=dst, src_buf=theirs)
        _ = theirs^  # a view: it owns nothing
        return
    ctx.enqueue_copy(dst_buf=dst, src_ptr=src)


def _device_form[PENCIL: Bool](a: F32Ptr, b: F32Ptr, there: Bool, sort: Int, stays: Bool, mut form: CxForm) raises:
    """`_host_form` on this library's GPU; there: a and b are device memory; stays: the answers are left there
    (`CxForm.there`)."""
    var n = form.n
    var words = 2 * n * n
    var held = words if PENCIL else 1
    var lines = cx_lines[PENCIL](n)
    var ctx = process_ctx[TD_CTX_SLOT]()
    var hb = ctx.enqueue_create_buffer[DType.float32](words)
    var zb = ctx.enqueue_create_buffer[DType.float32](words)
    var tb = ctx.enqueue_create_buffer[DType.float32](held)
    var qb = ctx.enqueue_create_buffer[DType.float32](held)
    var rfb = ctx.enqueue_create_buffer[DType.float32](cx_work_words(n))
    var smb = ctx.enqueue_create_buffer[DType.float32](2 * n)
    var eab = ctx.enqueue_create_buffer[DType.int32](1)
    var ebb = ctx.enqueue_create_buffer[DType.int32](1)
    var stl = _state_words(1, n)
    var stb = ctx.enqueue_create_buffer[DType.int32](GE_STATE)
    var sol = _order_words()
    var sob = ctx.enqueue_create_buffer[DType.int32](CX_ORDER_STATE)
    var h = _dfp(hb)
    var z = _dfp(zb)
    var t = _dfp(tb)
    var q = _dfp(qb)
    var rf = _dfp(rfb)
    var sums = _dfp(smb)
    var ea = _dip(eab)
    var eb = _dip(ebb)
    var st = _dip(stb)
    var so = _dip(sob)
    cx_load(ctx, hb, a, words, there)
    ctx.enqueue_copy(dst_buf=stb, src_ptr=_ip(stl))
    ctx.enqueue_copy(dst_buf=sob, src_ptr=_ip(sol))
    _device_scale(ctx, h, sums, ea, n, 2 * n)
    ctx.enqueue_function[cxk_eye_kernel](z, Int64(n), Int64(n * n), grid_dim=_grid(n * n), block_dim=GE_TPB)
    comptime if PENCIL:
        cx_load(ctx, tb, b, words, there)
        _device_scale(ctx, t, sums, eb, n, 2 * n)
        ctx.enqueue_function[cxk_eye_kernel](q, Int64(n), Int64(n * n), grid_dim=_grid(n * n), block_dim=GE_TPB)
    else:
        ebb.enqueue_fill(Int32(0))
    _device_reduce[PENCIL](ctx, h, t, z, q, n, rf, sums)
    while True:  # driver-loop: over the groups of rounds (one read of the state words each)
        for _ in range(GE_ROUNDS_PER_READ):  # driver-loop: over the rounds of a group
            ctx.enqueue_function[cxk_round_kernel[PENCIL]](h, t, st, rf, Int64(n), grid_dim=1, block_dim=GE_TEAM)
            ctx.enqueue_function[cxk_far_kernel[PENCIL]](h, t, z, q, st, rf, Int64(n), grid_dim=_grid(lines),
                                                         block_dim=GE_TPB)
        ctx.enqueue_copy(dst_ptr=_ip(stl), src_buf=stb)
        ctx.synchronize()
        if stl[GE_ST_DONE] != Int32(0):
            break
    # (the loop ended on a wait: a refusal here, or after the order's, leaves no work queued)
    _converged(stl[GE_ST_DONE])
    if sort != SO_NONE:
        while True:  # driver-loop: over the groups of the order's rounds (one read of the state words each)
            for _ in range(GE_ROUNDS_PER_READ):  # driver-loop: over the rounds of a group
                ctx.enqueue_function[cxk_order_kernel[PENCIL]](h, t, ea, eb, so, rf, Int64(n), Int32(sort), grid_dim=1,
                                                               block_dim=1)
                ctx.enqueue_function[cxk_order_far_kernel[PENCIL]](h, t, z, q, so, rf, Int64(n), grid_dim=_grid(lines),
                                                                   block_dim=GE_TPB)
            ctx.enqueue_copy(dst_ptr=_ip(sol), src_buf=sob)
            ctx.synchronize()
            if sol[SO_DONE] != Int32(0):
                break
        _ordered[PENCIL](sol, form)
    comptime if PENCIL:
        ctx.enqueue_function[cxk_turns_kernel](t, rf, Int64(n), grid_dim=_grid(n), block_dim=GE_TPB)
        ctx.enqueue_function[cxk_turn_rows_kernel](h, t, z, rf, Int64(n), grid_dim=_grid(3 * n), block_dim=GE_TPB)
        _device_shift(ctx, t, eb, words, -1)
    _device_shift(ctx, h, ea, words, -1)
    if stays:
        form.there.append(hb.copy())
        form.there.append(zb.copy())
        comptime if PENCIL:
            form.there.append(tb.copy())
            form.there.append(qb.copy())
    else:
        comptime if PENCIL:
            ctx.enqueue_copy(dst_ptr=_fp(form.p), src_buf=tb)
            ctx.enqueue_copy(dst_ptr=_fp(form.q), src_buf=qb)
        ctx.enqueue_copy(dst_ptr=_fp(form.s), src_buf=hb)
        ctx.enqueue_copy(dst_ptr=_fp(form.z), src_buf=zb)
    ctx.synchronize()
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = hb^
    _ = zb^
    _ = tb^
    _ = qb^
    _ = rfb^
    _ = smb^
    _ = eab^
    _ = ebb^
    _ = stb^
    _ = sob^
    _ = len(stl)
    _ = len(sol)


def cx_qr_there(a: Int, m: Int, n: Int, q_cols: Int) raises -> List[DeviceBuffer[DType.float32]]:
    """`cx_qr` on this library's GPU, of the pairs at device address a: q and r there."""
    var kk = min(m, n)
    var steps = min(m - 1, n)
    var words = 2 * m * n
    var ctx = process_ctx[TD_CTX_SLOT]()
    var wb = ctx.enqueue_create_buffer[DType.float32](words)
    var vb = ctx.enqueue_create_buffer[DType.float32](2 * m * max(steps, 1))
    var tb = ctx.enqueue_create_buffer[DType.float32](max(steps, 1))
    var qb = ctx.enqueue_create_buffer[DType.float32](2 * m * q_cols)
    var nb = ctx.enqueue_create_buffer[DType.float32](max(2 * kk, m))
    var eb = ctx.enqueue_create_buffer[DType.int32](1)
    var w = _dfp(wb)
    var v = _dfp(vb)
    var tau = _dfp(tb)
    var qp = _dfp(qb)
    var turn = _dfp(nb)
    var e = _dip(eb)
    cx_load(ctx, wb, F32Ptr(unsafe_from_address=a), words, True)
    _device_scale(ctx, w, turn, e, m, 2 * n)
    for k in range(steps):  # driver-loop: over the factorization's steps
        ctx.enqueue_function[cxk_house_kernel](w, v.unsafe_offset(2 * m * k), tau.unsafe_offset(k), Int64(n), Int64(m), Int64(k), Int64(k),
                                               grid_dim=1, block_dim=1)
        var owed = n - k - 1
        if owed > 0:
            ctx.enqueue_function[cxk_columns_kernel](w, v.unsafe_offset(2 * m * k), tau.unsafe_offset(k), Int64(n), Int64(m), Int64(k),
                                                     Int64(k + 1), Int64(owed), grid_dim=_grid(owed), block_dim=GE_TPB)
    ctx.enqueue_function[cxk_factor_kernel](w, turn, Int64(n), Int64(kk), grid_dim=_grid(kk), block_dim=GE_TPB)
    _device_shift(ctx, w, e, words, -1)
    ctx.enqueue_function[cxk_eye_kernel](qp, Int64(q_cols), Int64(m * q_cols), grid_dim=_grid(m * q_cols),
                                         block_dim=GE_TPB)
    for k in range(steps - 1, -1, -1):  # driver-loop: over the reflectors, the last one first
        var owed = q_cols - k
        if owed > 0:
            ctx.enqueue_function[cxk_columns_kernel](qp, v.unsafe_offset(2 * m * k), tau.unsafe_offset(k), Int64(q_cols), Int64(m), Int64(k),
                                                     Int64(k), Int64(owed), grid_dim=_grid(owed), block_dim=GE_TPB)
    ctx.enqueue_function[cxk_turned_kernel](qp, turn, Int64(q_cols), Int64(min(kk, q_cols)), Int64(m), grid_dim=_grid(m),
                                            block_dim=GE_TPB)
    ctx.synchronize()
    _ = vb^  # read by the queued launches above: named past the drain
    _ = tb^
    _ = nb^
    _ = eb^
    # (r: the first rows of its m)
    var made = List[DeviceBuffer[DType.float32]]()
    made.append(qb^)
    made.append(wb^)
    return made^


def cx_svd_there(a: Int, m: Int, n: Int, mut s: List[Float32]) raises -> List[DeviceBuffer[DType.float32]]:
    """`cx_svd` on this library's GPU, of the pairs at device address a: u and vh there, and s, the values, on the host."""
    var words = 2 * m * n
    var side = n + n % 2
    var pairs = max(side // 2, 1)
    var ctx = process_ctx[TD_CTX_SLOT]()
    var cb = ctx.enqueue_create_buffer[DType.float32](words)
    var wb = ctx.enqueue_create_buffer[DType.float32](words)
    var vb = ctx.enqueue_create_buffer[DType.float32](2 * n * n)
    var zb = ctx.enqueue_create_buffer[DType.float32](max(m, n))
    var ub = ctx.enqueue_create_buffer[DType.float32](words)
    var sb = ctx.enqueue_create_buffer[DType.float32](n)
    var hb = ctx.enqueue_create_buffer[DType.float32](2 * n * n)
    var mb = ctx.enqueue_create_buffer[DType.int32](pairs)
    var eb = ctx.enqueue_create_buffer[DType.int32](1)
    var c = _dfp(cb)
    var w = _dfp(wb)
    var v = _dfp(vb)
    var size = _dfp(zb)
    var sp = _dfp(sb)
    var moved = _dip(mb)
    var e = _dip(eb)
    cx_load(ctx, cb, F32Ptr(unsafe_from_address=a), words, True)
    _device_scale(ctx, c, size, e, m, 2 * n)
    ctx.enqueue_function[cxk_layout_kernel](c, w, Int64(m), Int64(n), Int64(m * n), grid_dim=_grid(m * n),
                                            block_dim=GE_TPB)
    ctx.enqueue_function[cxk_eye_kernel](v, Int64(n), Int64(n * n), grid_dim=_grid(n * n), block_dim=GE_TPB)
    var ml = List[Int32](length=pairs, fill=Int32(0))
    for _ in range(CX_SVD_SWEEPS if n > 1 else 0):  # driver-loop: over the sweeps (one read of a word a pair each)
        mb.enqueue_fill(Int32(0))
        for round in range(side - 1):  # driver-loop: over a sweep's rounds of pairs that share no column
            ctx.enqueue_function[cxk_pairs_kernel](w, v, moved, Int64(round), Int64(side), Int64(n), Int64(m),
                                                   grid_dim=_grid(pairs), block_dim=GE_TPB)
        ctx.enqueue_copy(dst_ptr=_ip(ml), src_buf=mb)
        ctx.synchronize()
        if not _any_moved(ml):
            break
    ctx.enqueue_function[cxk_length_kernel](w, size, Int64(m), Int64(n), grid_dim=_grid(n), block_dim=GE_TPB)
    ctx.enqueue_function[cxk_svd_out_kernel](w, v, size, _dfp(ub), sp, _dfp(hb), Int64(m), Int64(n), grid_dim=_grid(n),
                                             block_dim=GE_TPB)
    _device_shift(ctx, sp, e, n, -1)
    s = List[Float32](length=n, fill=Float32(0.0))
    ctx.enqueue_copy(dst_ptr=_fp(s), src_buf=sb)
    ctx.synchronize()
    _ = cb^  # read by the queued launches and copies above: named past the drain
    _ = wb^
    _ = vb^
    _ = zb^
    _ = sb^
    _ = mb^
    _ = eb^
    _ = len(ml)
    var made = List[DeviceBuffer[DType.float32]]()
    made.append(ub^)
    made.append(hb^)
    return made^


# ---------------------------------------------------------------- both columns


def cx_form[PENCIL: Bool, DEVICE: Bool](a: Int, b: Int, n: Int, sort: Int, stays: Bool = False,
                                        there: Bool = False) raises -> CxForm:
    """The Schur form of the finite complex64 n x n matrix at address a (n >= 1), or the QZ form of the pencil (a, b), the
    eigenvalues that meet `sort` (SO_*; SO_NONE: as they come) first. stays: for the next step of a run, so a GPU leaves the
    answers on the device (`CxForm.there`); the host column answers its lists either way. there: a and b are device memory."""
    var first = F32Ptr(unsafe_from_address=a)
    var second = F32Ptr(unsafe_from_address=b if PENCIL else a)
    comptime if DEVICE:
        var form = CxForm(n, PENCIL, stays)
        _device_form[PENCIL](first, second, there, sort, stays, form)
        return form^
    else:
        var form = CxForm(n, PENCIL)
        _host_form[PENCIL](first, second, sort, form)
        return form^


def cx_qr(a: List[Float32], m: Int, n: Int, q_cols: Int, mut q: List[Float32], mut r: List[Float32]):
    """A = Q R of the m x n pairs of a on the host: q (m x q_cols pairs, min(m, n) <= q_cols <= m) and r (min(m, n) x n
    pairs), R's diagonal real and not negative."""
    q = List[Float32](length=2 * m * q_cols, fill=Float32(0.0))
    r = List[Float32](length=2 * min(m, n) * n, fill=Float32(0.0))
    _host_qr(_fp(a), m, n, q_cols, q, r)
    _ = len(a)  # read through its pointer until the run's end


def cx_svd(a: List[Float32], m: Int, n: Int, mut u: List[Float32], mut s: List[Float32], mut vh: List[Float32]):
    """A = U diag(s) V^H of the m x n pairs of a, m >= n, on the host: u (m x n pairs; a column of zeros beside a singular
    value of 0), s (descending) and vh (n x n pairs)."""
    u = List[Float32](length=2 * m * n, fill=Float32(0.0))
    s = List[Float32](length=n, fill=Float32(0.0))
    vh = List[Float32](length=2 * n * n, fill=Float32(0.0))
    _host_svd(_fp(a), m, n, u, s, vh)
    _ = len(a)  # read through its pointer until the run's end
