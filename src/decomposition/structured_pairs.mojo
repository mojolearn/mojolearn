# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""linalg's STRUCTURED SOLVES AND QR UPDATES OF COMPLEX MATRICES (lane w797, 2026-12-23). A complex number is a pair of
float64 words (core/d64_words.mojo: the same words on every vendor), a matrix rows of pairs.

  THE BANDED SOLVES have no kernel here: with every entry a + i b written as the block [[a, -b], [b, a]], a complex system of
  order n with l and u diagonals is a real one of order 2 n with 2 l + 1 and 2 u + 1, a Hermitian positive definite one is
  symmetric positive definite, and the Cholesky factor of the real matrix is the real form of the complex factor (each step's
  2 x 2 pivot is a multiple of the identity). `sp_general`, `sp_definite` and `sp_right` lay the real systems out for
  decomposition/structured_run.mojo's solves; `sp_factor` and `sp_answer` read the answers back.

  PT_LEVINSON  structured_cells.mojo `_levinson` in complex words: neither the recursion nor its sums conjugate anything
  PT_TURN      a chain of rotations of two rows of R and the same two columns of Q, step by step: each is found by the
               step's lead (from the vector w, from a row of Q, or from a column of R) and applied to R's columns and Q's
               rows, a line a unit

`PairQr` is the update itself: LAPACK's and SciPy's steps (scipy/linalg/_decomp_update.pyx) as chains of such rotations.
On the GPU a chain is one team of threads, a barrier after each phase; the products with Q are one thread a line. The
matrices are laid out for each chain on the host's cores, which a GPU library reports (`pair_layout_notice`). No state."""
from std.memory import unsafe_memcpy
from max.gpu import block_idx, thread_idx

from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, deq, dle, dmul, dneg, dsqrt, dsub, dv, dw
from core.host_parallel import host_parallelize
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.neural_context import process_ctx
from core.fn_entry_kit import FnResult
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.structured_cells import LV_LANES, StPtr, _ss_length
from decomposition.structured_run import StWords, st_wait
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import I32Ptr
from x_decomp.jacobi2 import dev_barrier

comptime PD = SIMD[DType.uint64, 2]
comptime SpF64 = MutPointer[Float64, MutUntrackedOrigin]

comptime PT_LEVINSON = 0  # a: the first columns, b: the first rows, c: the lines; st: a failed line. p0 n
comptime PT_TURN = 1  # a: Q (p0 x p1), b: R (.. x p2), c: w, d: the rotation, mp: (x, y, column) a step. p3 the source, p4 a row
comptime PT_FROM_W = 0
comptime PT_FROM_ROW = 1
comptime PT_FROM_COLUMN = 2

#: threads of a team, and the steps of one launch (structured_run.mojo's choices)
comptime PT_TEAM = 256
comptime PT_STEPS = 512


@always_inline
def pd_at(x: StPtr, i: Int) -> PD:
    return PD(x.unsafe_load(2 * i), x.unsafe_load(2 * i + 1))


@always_inline
def pd_put(x: StPtr, i: Int, z: PD):
    x.unsafe_store(2 * i, z[0])
    x.unsafe_store(2 * i + 1, z[1])


@always_inline
def pd_zero() -> PD:
    return PD(D64_ZERO, D64_ZERO)


@always_inline
def pd_add(a: PD, b: PD) -> PD:
    return PD(dadd(a[0], b[0]), dadd(a[1], b[1]))


@always_inline
def pd_sub(a: PD, b: PD) -> PD:
    return PD(dsub(a[0], b[0]), dsub(a[1], b[1]))


@always_inline
def pd_mul(a: PD, b: PD) -> PD:
    return PD(dsub(dmul(a[0], b[0]), dmul(a[1], b[1])), dadd(dmul(a[0], b[1]), dmul(a[1], b[0])))


@always_inline
def pd_scale(c: D64, a: PD) -> PD:
    return PD(dmul(c, a[0]), dmul(c, a[1]))


@always_inline
def pd_conj(a: PD) -> PD:
    return PD(a[0], dneg(a[1]))


@always_inline
def pd_neg(a: PD) -> PD:
    return PD(dneg(a[0]), dneg(a[1]))


@always_inline
def pd_size(a: PD) -> D64:
    return _ss_length(a[0], a[1])


@always_inline
def pd_over(a: PD, r: D64) -> PD:
    return PD(ddiv(a[0], r), ddiv(a[1], r))


@always_inline
def pd_div(a: PD, b: PD) -> PD:
    """a / b: a times the conjugate of b's direction, over b's length (no square of b is taken)."""
    var size = pd_size(b)
    return pd_over(pd_mul(a, pd_conj(pd_over(b, size))), size)


@always_inline
def pd_is_zero(a: PD) -> Bool:
    return deq(a[0], D64_ZERO) and deq(a[1], D64_ZERO)


# ---------------------------------------------------------------- the real forms of the banded systems


def _f64_at(words: List[Float64]) -> SpF64:
    return SpF64(unsafe_from_address=Int(words.unsafe_ptr()))


@always_inline
def _put_block(dst: SpF64, order: Int, wide: Int, d: Int, j: Int, re: Float64, im: Float64):
    """The entry (j + d, j), re + i im, of a banded matrix into the real one with `wide` diagonals above the main one: the
    real entry (I, J) lies in row wide + I - J of column J."""
    dst.unsafe_store((wide + 2 * d) * order + 2 * j, re)
    dst.unsafe_store((wide + 2 * d) * order + 2 * j + 1, re)
    dst.unsafe_store((wide + 2 * d + 1) * order + 2 * j, im)
    dst.unsafe_store((wide + 2 * d - 1) * order + 2 * j + 1, -im)


def sp_general(ab: List[Float64], systems: Int, l: Int, u: Int, n: Int) -> List[Float64]:
    """The real systems, 2 l + 2 u + 3 diagonals of 2 n words each, of the stack of (l + u + 1, n) pairs in ab."""
    var rows = l + u + 1
    var order = 2 * n
    var cells = (2 * l + 2 * u + 3) * order
    var made = List[Float64](length=systems * cells, fill=Float64(0.0))
    var src = _f64_at(ab)
    var dst = _f64_at(made)

    def column(t: Int) {imm src, imm dst, imm rows, imm order, imm cells, imm u, imm n}:
        var k = t // n
        var j = t - k * n
        for r in range(rows):  # parallel: this task's column
            var d = r - u
            if j + d < 0 or j + d >= n:
                continue
            var at = 2 * ((k * rows + r) * n + j)
            _put_block(dst + k * cells, order, 2 * u + 1, d, j, src.unsafe_load(at), src.unsafe_load(at + 1))

    host_parallelize(column, systems * n, 8 * systems * n * rows)
    _ = len(ab)  # read through its pointer by the tasks above
    return made^


def sp_definite(ab: List[Float64], systems: Int, rows: Int, n: Int, lower: Bool) -> List[Float64]:
    """The same triangle of the real symmetric forms, 2 rows diagonals of 2 n words each, of the stack of (rows, n) pairs in
    ab: Hermitian matrices, or their Cholesky factors. The diagonal's imaginary part is not read (it is 0 in both)."""
    var order = 2 * n
    var cells = 2 * rows * order
    var made = List[Float64](length=systems * cells, fill=Float64(0.0))
    var src = _f64_at(ab)
    var dst = _f64_at(made)

    def column(t: Int) {imm src, imm dst, imm rows, imm order, imm cells, imm n, imm lower}:
        var k = t // n
        var j = t - k * n
        var to = dst + k * cells
        var wide = 0 if lower else 2 * rows - 1
        for r in range(rows):  # parallel: this task's column
            var d = r if lower else r - (rows - 1)
            if j + d < 0 or j + d >= n:
                continue
            var at = 2 * ((k * rows + r) * n + j)
            if d != 0:
                _put_block(to, order, wide, d, j, src.unsafe_load(at), src.unsafe_load(at + 1))
            else:
                to.unsafe_store(wide * order + 2 * j, src.unsafe_load(at))
                to.unsafe_store(wide * order + 2 * j + 1, src.unsafe_load(at))

    host_parallelize(column, systems * n, 8 * systems * n * rows)
    _ = len(ab)  # read through its pointer by the tasks above
    return made^


def sp_right(b: List[Float64], n: Int, nrhs: Int) -> List[Float64]:
    """The right-hand sides of the real systems: the parts of row i of each n x nrhs matrix of pairs in rows 2 i, 2 i + 1."""
    var lines = len(b) // (2 * nrhs)
    var made = List[Float64](length=2 * lines * nrhs, fill=Float64(0.0))
    var src = _f64_at(b)
    var dst = _f64_at(made)

    def row(i: Int) {imm src, imm dst, imm nrhs}:
        for c in range(nrhs):  # parallel: this task's row
            dst.unsafe_store(2 * i * nrhs + c, src.unsafe_load(2 * (i * nrhs + c)))
            dst.unsafe_store((2 * i + 1) * nrhs + c, src.unsafe_load(2 * (i * nrhs + c) + 1))

    host_parallelize(row, lines, 2 * lines * nrhs)
    _ = len(b)  # read through its pointer by the tasks above
    return made^


def sp_store(words: List[Float64], count: Int, single: Bool, dst: Int):
    """The first `count` words at dst, float64 or each rounded once to float32."""
    var src = _f64_at(words)
    if not single:
        unsafe_memcpy(dest=SpF64(unsafe_from_address=dst), src=src, count=count)
        return
    var to = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
    var tasks = max(1, min(count // 65536, 64))
    var chunk = (count + tasks - 1) // tasks

    def part(t: Int) {imm src, imm to, imm count, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's words
            to.unsafe_store(i, Float32(src.unsafe_load(i)))

    host_parallelize(part, tasks, count)
    _ = len(words)  # read through its pointer by the tasks above


def sp_answer(x: List[Float64], n: Int, nrhs: Int, single: Bool, dst: Int):
    """`sp_right` undone: the solutions of the real systems as n x nrhs matrices of pairs at dst."""
    var lines = len(x) // (2 * nrhs)
    var made = List[Float64](length=len(x), fill=Float64(0.0))
    var src = _f64_at(x)
    var to = _f64_at(made)

    def row(i: Int) {imm src, imm to, imm nrhs}:
        for c in range(nrhs):  # parallel: this task's row
            to.unsafe_store(2 * (i * nrhs + c), src.unsafe_load(2 * i * nrhs + c))
            to.unsafe_store(2 * (i * nrhs + c) + 1, src.unsafe_load((2 * i + 1) * nrhs + c))

    host_parallelize(row, lines, 2 * lines * nrhs)
    _ = len(x)  # read through its pointer by the tasks above
    sp_store(made, len(made), single, dst)


def sp_factor(real: List[Float64], given: List[Float64], systems: Int, rows: Int, n: Int, lower: Bool, single: Bool,
              dst: Int):
    """The complex Cholesky factors at dst from the real ones (`sp_definite`'s layout); the places no entry has keep the
    words of `given`."""
    var order = 2 * n
    var cells = 2 * rows * order
    var made = given.copy()
    var src = _f64_at(real)
    var to = _f64_at(made)

    def column(t: Int) {imm src, imm to, imm rows, imm order, imm cells, imm n, imm lower}:
        var k = t // n
        var j = t - k * n
        var wide = 0 if lower else 2 * rows - 1
        for r in range(rows):  # parallel: this task's column
            var d = r if lower else r - (rows - 1)
            if j + d < 0 or j + d >= n:
                continue
            var at = 2 * ((k * rows + r) * n + j)
            var from_at = k * cells + (wide + 2 * d) * order + 2 * j
            to.unsafe_store(at, src.unsafe_load(from_at))
            to.unsafe_store(at + 1, src.unsafe_load(from_at + order) if d != 0 else Float64(0.0))

    host_parallelize(column, systems * n, 4 * systems * n * rows)
    _ = len(real)  # read through its pointer by the tasks above
    sp_store(made, len(made), single, dst)


# ---------------------------------------------------------------- the chains


@always_inline
def pl_words(n: Int) -> Int:
    """The pairs of a line of the recursion: the right-hand side, x, g, h (n each), the runs of the five sums, the step's
    scalars."""
    return 4 * n + 5 * LV_LANES + 4


@always_inline
def _pair_levinson[PHASE: Int](t: Int, m: Int, c: StPtr, r: StPtr, y: StPtr, st: I32Ptr, n: Int):
    """`_levinson` in complex words (its module and names)."""
    var x = y + 2 * n
    var g = x + 2 * n
    var h = g + 2 * n
    var sums = h + 2 * n
    var scalars = sums + 10 * LV_LANES
    comptime if PHASE == 0 or PHASE == 3:
        var chunk = (m + LV_LANES - 1) // LV_LANES
        var one = pd_zero()
        var two = pd_zero()
        var three = pd_zero()
        for j in range(t * chunk, min((t + 1) * chunk, m)):
            comptime if PHASE == 0:
                one = pd_add(one, pd_mul(pd_at(c, m - j), pd_at(x, j)))
                two = pd_add(two, pd_mul(pd_at(c, m - j), pd_at(g, m - j - 1)))
            else:
                one = pd_add(one, pd_mul(pd_at(r, m - j), pd_at(g, j)))
                two = pd_add(two, pd_mul(pd_at(c, m - j), pd_at(h, j)))
                three = pd_add(three, pd_mul(pd_at(r, m - j), pd_at(h, m - j - 1)))
        comptime base = 0 if PHASE == 0 else 2 * LV_LANES
        pd_put(sums, base + t, one)
        pd_put(sums, base + LV_LANES + t, two)
        comptime if PHASE == 3:
            pd_put(sums, base + 2 * LV_LANES + t, three)
    elif PHASE == 1:
        var d = pd_at(c, 0)
        if m == 0:
            if pd_is_zero(d):
                st.unsafe_store(0, Int32(1))
                return
            pd_put(x, 0, pd_div(pd_at(y, 0), d))
            if n > 1:
                pd_put(g, 0, pd_div(pd_at(r, 1), d))
                pd_put(h, 0, pd_div(pd_at(c, 1), d))
            return
        var num = pd_neg(pd_at(y, m))
        var den = pd_neg(d)
        for k in range(LV_LANES):
            num = pd_add(num, pd_at(sums, k))
            den = pd_add(den, pd_at(sums, LV_LANES + k))
        if pd_is_zero(den):
            st.unsafe_store(0, Int32(1))
            return
        var v = pd_div(num, den)
        pd_put(x, m, v)
        pd_put(scalars, 0, v)
        pd_put(scalars, 1, den)
    elif PHASE == 2:
        pd_put(x, t, pd_sub(pd_at(x, t), pd_mul(pd_at(scalars, 0), pd_at(g, m - t - 1))))
    elif PHASE == 4:
        var gn = pd_neg(pd_at(r, m + 1))
        var hn = pd_neg(pd_at(c, m + 1))
        var gd = pd_neg(pd_at(c, 0))
        for k in range(LV_LANES):
            gn = pd_add(gn, pd_at(sums, 2 * LV_LANES + k))
            hn = pd_add(hn, pd_at(sums, 3 * LV_LANES + k))
            gd = pd_add(gd, pd_at(sums, 4 * LV_LANES + k))
        if pd_is_zero(gd):
            st.unsafe_store(0, Int32(1))
            return
        var g1 = pd_div(gn, gd)
        var h1 = pd_div(hn, pd_at(scalars, 1))
        pd_put(g, m, g1)
        pd_put(h, m, h1)
        pd_put(scalars, 2, g1)
        pd_put(scalars, 3, h1)
    else:
        var k = m - 1 - t
        var first = pd_at(scalars, 2)
        var second = pd_at(scalars, 3)
        var gj = pd_at(g, t)
        var gk = pd_at(g, k)
        var hj = pd_at(h, t)
        var hk = pd_at(h, k)
        pd_put(g, t, pd_sub(gj, pd_mul(first, hk)))
        pd_put(g, k, pd_sub(gk, pd_mul(first, hj)))
        pd_put(h, t, pd_sub(hj, pd_mul(second, gk)))
        pd_put(h, k, pd_sub(hk, pd_mul(second, gj)))


@always_inline
def _pair_turned(x: StPtr, one: Int, two: Int, c: D64, s: PD):
    """The pairs a, b at places one and two of x become (c a + s b, c b - conj(s) a)."""
    var a = pd_at(x, one)
    var b = pd_at(x, two)
    pd_put(x, one, pd_add(pd_scale(c, a), pd_mul(s, b)))
    pd_put(x, two, pd_sub(pd_scale(c, b), pd_mul(pd_conj(s), a)))


@always_inline
def _pair_turn[PHASE: Int](t: Int, step: I32Ptr, q: StPtr, r: StPtr, w: StPtr, d: StPtr, qm: Int, qn: Int, rn: Int,
                           source: Int, row: Int):
    """A step of PT_TURN: rows x and y of R, columns x and y of Q; `step` its (x, y, column)."""
    var x = Int(step.unsafe_load(0))
    var y = Int(step.unsafe_load(1))
    var column = Int(step.unsafe_load(2))
    comptime if PHASE == 0:
        var f = pd_zero()
        var g = pd_zero()
        if source == PT_FROM_W:
            f = pd_at(w, x)
            g = pd_at(w, y)
        elif source == PT_FROM_ROW:
            f = pd_conj(pd_at(q, row * qn + x))
            g = pd_conj(pd_at(q, row * qn + y))
        else:
            f = pd_at(r, x * rn + column)
            g = pd_at(r, y * rn + column)
        var c = D64_ONE
        var s = pd_zero()
        if not pd_is_zero(g):
            var af = pd_size(f)
            var ag = pd_size(g)
            if deq(af, D64_ZERO):
                c = D64_ZERO
                s = pd_over(pd_conj(g), ag)
            else:
                var norm = _ss_length(af, ag)
                c = ddiv(af, norm)
                s = pd_mul(pd_over(f, af), pd_over(pd_conj(g), norm))
        d.unsafe_store(0, c)
        d.unsafe_store(1, s[0])
        d.unsafe_store(2, s[1])
        if source == PT_FROM_W:
            _pair_turned(w, x, y, c, s)
            pd_put(w, y, pd_zero())
    else:
        var c = d.unsafe_load(0)
        var s = PD(d.unsafe_load(1), d.unsafe_load(2))
        if t < rn:
            if source == PT_FROM_COLUMN and t < column:
                return  # (zeros in both rows)
            _pair_turned(r, x * rn + t, y * rn + t, c, s)
            if source == PT_FROM_COLUMN and t == column:
                pd_put(r, y * rn + t, pd_zero())
        else:
            var i = t - rn
            _pair_turned(q, i * qn + x, i * qn + y, c, pd_conj(s))
            if source == PT_FROM_ROW and i == row:
                pd_put(q, i * qn + y, pd_zero())


@always_inline
def pt_phases[OP: Int]() -> Int:
    comptime if OP == PT_LEVINSON:
        return 6
    else:
        return 2


@always_inline
def pt_count[OP: Int, PHASE: Int](s: Int, line: Int, st: I32Ptr, p0: Int, p2: Int) -> Int:
    """The units of a phase of step s (read after the phases before it are done)."""
    comptime if OP == PT_LEVINSON:
        if st.unsafe_load(line) != Int32(0):
            return 0
        if s == 0:
            return 1 if PHASE == 1 else 0
        comptime if PHASE == 0:
            return LV_LANES
        elif PHASE == 1:
            return 1
        elif PHASE == 2:
            return s
        else:
            if s == p0 - 1:
                return 0
            comptime if PHASE == 3:
                return LV_LANES
            elif PHASE == 4:
                return 1
            else:
                return (s + 1) // 2
    else:
        comptime if PHASE == 0:
            return 1
        else:
            return p2 + p0


@always_inline
def pt_unit[OP: Int, PHASE: Int](t: Int, s: Int, line: Int, a: StPtr, b: StPtr, c: StPtr, d: StPtr, st: I32Ptr,
                                 mp: I32Ptr, p0: Int, p1: Int, p2: Int, p3: Int, p4: Int):
    comptime if OP == PT_LEVINSON:
        _pair_levinson[PHASE](t, s, a + 2 * Int(mp.unsafe_load(2 * line)) * p0, b + 2 * Int(mp.unsafe_load(2 * line + 1)) * p0,
                              c + 2 * line * pl_words(p0), st + line, p0)
    else:
        _pair_turn[PHASE](t, mp + 3 * s, a, b, c, d, p0, p1, p2, p3, p4)


def ptk_kernel[OP: Int](a: StPtr, b: StPtr, c: StPtr, d: StPtr, st: I32Ptr, mp: I32Ptr, p0: Int64, p1: Int64, p2: Int64,
                        p3: Int64, p4: Int64, first: Int64, last: Int64, lines: Int64):
    """One team per line: steps first .. last - 1, a barrier that orders the device's memory after each phase."""
    var line = Int(block_idx.x)
    if line >= Int(lines):
        return
    var me = Int(thread_idx.x)
    for s in range(Int(first), Int(last)):
        comptime for PHASE in range(pt_phases[OP]()):
            var units = pt_count[OP, PHASE](s, line, st, Int(p0), Int(p2))
            var t = me
            while t < units:
                pt_unit[OP, PHASE](t, s, line, a, b, c, d, st, mp, Int(p0), Int(p1), Int(p2), Int(p3), Int(p4))
                t += PT_TEAM
            dev_barrier()


def _host_phase[OP: Int, PHASE: Int](s: Int, line: Int, a: StPtr, b: StPtr, c: StPtr, d: StPtr, st: I32Ptr, mp: I32Ptr,
                                     p0: Int, p1: Int, p2: Int, p3: Int, p4: Int):
    var units = pt_count[OP, PHASE](s, line, st, p0, p2)
    if units <= 0:
        return

    def unit(t: Int) {imm a, imm b, imm c, imm d, imm st, imm mp, imm p0, imm p1, imm p2, imm p3, imm p4, imm s, imm line}:
        pt_unit[OP, PHASE](t, s, line, a, b, c, d, st, mp, p0, p1, p2, p3, p4)

    if units == 1:
        unit(0)
        return
    host_parallelize(unit, units, 12 * s if OP == PT_LEVINSON else 24 * units)


def pt_run[OP: Int, DEVICE: Bool](lines: Int, steps: Int, a: StPtr, b: StPtr, c: StPtr, d: StPtr, st: I32Ptr, mp: I32Ptr,
                                  p0: Int, p1: Int, p2: Int, p3: Int, p4: Int) raises:
    """Every step of OP for each of `lines` independent lines (the caller holds the words to its own wait)."""
    if steps <= 0 or lines <= 0:
        return
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        for first in range(0, steps, PT_STEPS):  # driver-loop: over the launches of a long chain
            ctx.enqueue_function[ptk_kernel[OP]](a, b, c, d, st, mp, Int64(p0), Int64(p1), Int64(p2), Int64(p3), Int64(p4),
                                                 Int64(first), Int64(min(first + PT_STEPS, steps)), Int64(lines),
                                                 grid_dim=lines, block_dim=PT_TEAM)
    else:

        def line(k: Int) {imm a, imm b, imm c, imm d, imm st, imm mp, imm p0, imm p1, imm p2, imm p3, imm p4, imm steps}:
            for s in range(steps):  # (one line: a chain)
                comptime for PHASE in range(pt_phases[OP]()):
                    _host_phase[OP, PHASE](s, k, a, b, c, d, st, mp, p0, p1, p2, p3, p4)

        if lines == 1:
            line(0)  # (on the calling thread, so that a long phase can take the cores)
        else:
            host_parallelize(line, lines, 24 * lines * steps * steps)


def sp_toeplitz[DEVICE: Bool](c: List[Float64], r: List[Float64], b: List[Float64], n: Int, nrhs: Int, c_of: List[Int32],
                              r_of: List[Int32], b_of: List[Int32], single: Bool, dst: Int) raises -> Bool:
    """`st_toeplitz_solve` of pairs: the solutions of len(c_of) Toeplitz systems at dst, one recursion per right-hand side;
    False when a leading minor is exactly singular."""
    var items = len(c_of)
    var lines = items * nrhs
    var stride = 2 * pl_words(n)
    var work = List[Float64](length=lines * stride, fill=Float64(0.0))
    var pairs = List[Int32](length=2 * lines, fill=Int32(0))
    for t in range(lines):  # small-loop(two indices per right-hand side)
        pairs[2 * t] = c_of[t // nrhs]
        pairs[2 * t + 1] = r_of[t // nrhs]
    var src = _f64_at(b)
    var wp = _f64_at(work)
    var of = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(b_of.unsafe_ptr()))

    def load(t: Int) {imm src, imm wp, imm of, imm n, imm nrhs, imm stride}:
        var item = src + 2 * Int(of[t // nrhs]) * n * nrhs
        for i in range(n):  # parallel: this task's right-hand side
            wp.unsafe_store(t * stride + 2 * i, item.unsafe_load(2 * (i * nrhs + t % nrhs)))
            wp.unsafe_store(t * stride + 2 * i + 1, item.unsafe_load(2 * (i * nrhs + t % nrhs) + 1))

    host_parallelize(load, lines, 2 * lines * n)
    var cw = StWords[DType.uint64, DEVICE](len(c), Int(c.unsafe_ptr()))
    var rw = StWords[DType.uint64, DEVICE](len(r), Int(r.unsafe_ptr()))
    var y = StWords[DType.uint64, DEVICE](len(work), Int(work.unsafe_ptr()))
    var z = StWords[DType.uint64, DEVICE](1)
    var st = StWords[DType.int32, DEVICE](lines)
    var of_line = StWords[DType.int32, DEVICE](2 * lines, Int(pairs.unsafe_ptr()))
    pt_run[PT_LEVINSON, DEVICE](lines, n, cw.at(), rw.at(), y.at(), z.at(), st.at(), of_line.at(), n, 0, 0, 0, 0)
    var failed = List[Int32](length=lines, fill=Int32(0))
    st_wait[DEVICE]()  # (the words of `work` are read by the upload until here)
    y.store(Int(work.unsafe_ptr()), len(work))
    st.store(Int(failed.unsafe_ptr()), lines)
    st_wait[DEVICE]()
    cw.keep()
    rw.keep()
    y.keep()
    z.keep()
    st.keep()
    of_line.keep()
    _ = len(c)  # read through their addresses until the wait
    _ = len(r)
    _ = len(b)
    _ = len(b_of)
    _ = len(pairs)
    for t in range(lines):  # small-loop(one word per right-hand side)
        if failed[t] != Int32(0):
            return False
    var made = List[Float64](length=2 * lines * n, fill=Float64(0.0))
    var to = _f64_at(made)

    def place(i: Int) {imm wp, imm to, imm n, imm nrhs, imm stride}:
        var item = i // n
        for k in range(nrhs):  # parallel: this task's row of the answers
            var at = (item * nrhs + k) * stride + 2 * (n + i - item * n)
            to.unsafe_store(2 * (i * nrhs + k), wp.unsafe_load(at))
            to.unsafe_store(2 * (i * nrhs + k) + 1, wp.unsafe_load(at + 1))

    host_parallelize(place, items * n, 2 * lines * n)
    _ = len(work)  # read through its pointer by the tasks above
    sp_store(made, len(made), single, dst)
    return True


# ---------------------------------------------------------------- the QR updates


def pair_layout_notice(mut fields: FnResult, name: String):
    """core/host_ran.mojo's notice that a complex call's matrices are laid out on the CPU around its device steps."""
    comptime if HOST_RAN_REPORTS:
        fields.notice(1, host_ran_text("linalg." + name, String("the layout of the complex matrices between the kernels"),
                                       String("the kernels take them from host memory")))


@always_inline
def pq_dot_unit(j: Int, q: StPtr, u: StPtr, w: StPtr, qm: Int, qn: Int):
    """w_j = the sum over i of conj(Q_ij) u_i, ascending."""
    var s = pd_zero()
    for i in range(qm):
        s = pd_add(s, pd_mul(pd_conj(pd_at(q, i * qn + j)), pd_at(u, i)))
    pd_put(w, j, s)


@always_inline
def pq_less_unit(i: Int, q: StPtr, u: StPtr, w: StPtr, qn: Int):
    """u_i -= the sum over j of Q_ij w_j, ascending."""
    var s = pd_at(u, i)
    for j in range(qn):
        s = pd_sub(s, pd_mul(pd_at(q, i * qn + j), pd_at(w, j)))
    pd_put(u, i, s)


def pqk_dot_kernel(q: StPtr, u: StPtr, w: StPtr, qm: Int64, qn: Int64):
    var j = _gid()
    if j < Int(qn):
        pq_dot_unit(j, q, u, w, Int(qm), Int(qn))


def pqk_less_kernel(q: StPtr, u: StPtr, w: StPtr, qm: Int64, qn: Int64):
    var i = _gid()
    if i < Int(qm):
        pq_less_unit(i, q, u, w, Int(qn))


def pq_part[DEVICE: Bool](q: List[Float64], qm: Int, qn: Int, mut u: List[Float64], less: Bool) raises -> List[Float64]:
    """w = Q^H u, and (less) u - Q w in u's place."""
    var w = List[Float64](length=2 * qn, fill=Float64(0.0))
    var qb = StWords[DType.uint64, DEVICE](2 * qm * qn, Int(q.unsafe_ptr()))
    var ub = StWords[DType.uint64, DEVICE](2 * qm, Int(u.unsafe_ptr()))
    var wb = StWords[DType.uint64, DEVICE](2 * qn)
    var qp = qb.at()
    var up = ub.at()
    var wp = wb.at()
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        ctx.enqueue_function[pqk_dot_kernel](qp, up, wp, Int64(qm), Int64(qn), grid_dim=_grid(qn), block_dim=GE_TPB)
        if less:
            ctx.enqueue_function[pqk_less_kernel](qp, up, wp, Int64(qm), Int64(qn), grid_dim=_grid(qm), block_dim=GE_TPB)
    else:

        def dot(j: Int) {imm qp, imm up, imm wp, imm qm, imm qn}:
            pq_dot_unit(j, qp, up, wp, qm, qn)

        host_parallelize(dot, qn, 8 * qm * qn)

        def rest(i: Int) {imm qp, imm up, imm wp, imm qn}:
            pq_less_unit(i, qp, up, wp, qn)

        if less:
            host_parallelize(rest, qm, 8 * qm * qn)
    st_wait[DEVICE]()  # (the words of u are read by the upload until here)
    wb.store(Int(w.unsafe_ptr()), 2 * qn)
    ub.store(Int(u.unsafe_ptr()), 2 * qm)
    st_wait[DEVICE]()
    qb.keep()
    ub.keep()
    wb.keep()
    _ = len(q)  # read through its address until the wait
    return w^


def _length(u: List[Float64]) -> Float64:
    """The Euclidean length of a vector's words, scaled by the largest."""
    var most = Float64(0.0)
    for i in range(len(u)):  # small-loop(one vector's words)
        most = max(most, abs(u[i]))
    if most == Float64(0.0):
        return most
    var s = Float64(0.0)
    for i in range(len(u)):  # small-loop(one vector's words)
        var v = dv(ddiv(dw(u[i]), dw(most)))
        s = dv(dadd(dw(s), dmul(dw(v), dw(v))))
    return dv(dmul(dw(most), dsqrt(dw(s))))


struct PairQr[DEVICE: Bool](Movable):
    """The factors of one update: q (qm x qn pairs) and r (qn x rn pairs), row major, on the host between the chains."""
    var q: List[Float64]
    var r: List[Float64]
    var qm: Int
    var qn: Int
    var rn: Int
    var thin: Bool

    def __init__(out self, var q: List[Float64], var r: List[Float64], qm: Int, qn: Int, rn: Int):
        self.q = q^
        self.r = r^
        self.qm = qm
        self.qn = qn
        self.rn = rn
        self.thin = qm > qn

    def _cut(self, x: List[Float64], rows: Int, cols: Int, to_rows: Int, to_cols: Int, row: Int, skip_rows: Int, col: Int,
             skip_cols: Int, open: Bool) -> List[Float64]:
        """x (rows x cols pairs) as to_rows x to_cols: without skip_rows rows from `row` on and skip_cols columns from `col`
        on, or (open) with that many rows and columns of zeros there; what is past x is zeros."""
        var made = List[Float64](length=2 * to_rows * to_cols, fill=Float64(0.0))
        var src = _f64_at(x)
        var dst = _f64_at(made)

        def line(i: Int) {imm src, imm dst, imm rows, imm cols, imm to_cols, imm row, imm skip_rows, imm col, imm skip_cols,
                          imm open}:
            var from_row = i
            if i >= row:
                if open and i < row + skip_rows:
                    return
                from_row = i - skip_rows if open else i + skip_rows
            if from_row >= rows:
                return
            for j in range(to_cols):  # parallel: this task's row
                var from_col = j
                if j >= col:
                    if open and j < col + skip_cols:
                        continue
                    from_col = j - skip_cols if open else j + skip_cols
                if from_col >= cols:
                    continue
                dst.unsafe_store(2 * (i * to_cols + j), src.unsafe_load(2 * (from_row * cols + from_col)))
                dst.unsafe_store(2 * (i * to_cols + j) + 1, src.unsafe_load(2 * (from_row * cols + from_col) + 1))

        host_parallelize(line, to_rows, 2 * to_rows * to_cols)
        _ = len(x)  # read through its pointer by the tasks above
        return made^

    def _turns(mut self, source: Int, steps: List[Int32], var w: List[Float64], row: Int = 0) raises -> List[Float64]:
        """The rotations `steps` ((x, y, column) each) on R's rows and Q's columns; answers w after them."""
        var count = len(steps) // 3
        if count == 0:
            return w^
        if len(w) == 0:
            w = List[Float64](length=2, fill=Float64(0.0))
        var q_words = len(self.q)
        var r_words = len(self.r)
        var qb = StWords[DType.uint64, Self.DEVICE](q_words, Int(self.q.unsafe_ptr()))
        var rb = StWords[DType.uint64, Self.DEVICE](r_words, Int(self.r.unsafe_ptr()))
        var wb = StWords[DType.uint64, Self.DEVICE](len(w), Int(w.unsafe_ptr()))
        var turn = StWords[DType.uint64, Self.DEVICE](3)
        var st = StWords[DType.int32, Self.DEVICE](1)
        var sb = StWords[DType.int32, Self.DEVICE](len(steps), Int(steps.unsafe_ptr()))
        pt_run[PT_TURN, Self.DEVICE](1, count, qb.at(), rb.at(), wb.at(), turn.at(), st.at(), sb.at(), self.qm, self.qn,
                                     self.rn, source, row)
        st_wait[Self.DEVICE]()  # (the lists are read by the uploads until here)
        qb.store(Int(self.q.unsafe_ptr()), q_words)
        rb.store(Int(self.r.unsafe_ptr()), r_words)
        wb.store(Int(w.unsafe_ptr()), len(w))
        st_wait[Self.DEVICE]()
        qb.keep()
        rb.keep()
        wb.keep()
        turn.keep()
        st.keep()
        sb.keep()
        _ = len(steps)  # read through its address until the wait
        return w^

    def _outside(mut self, var u: List[Float64], rcond: Float64, mut inside: Bool) raises -> List[Float64]:
        """w = Q^H u; an economic Q is widened by the direction of u outside its span (taken twice: Daniel, Gragg, Kaufman
        and Stewart 1976), R by a row of zeros and w by that part's length. inside: that length is at most rcond ||u||, and
        the new column is zeros."""
        inside = False
        if not self.thin:
            return pq_part[Self.DEVICE](self.q, self.qm, self.qn, u, False)
        var whole = _length(u)
        var w = pq_part[Self.DEVICE](self.q, self.qm, self.qn, u, True)
        var more = pq_part[Self.DEVICE](self.q, self.qm, self.qn, u, True)
        for k in range(len(w)):  # small-loop(one coefficient per column of Q)
            w[k] = dv(dadd(dw(w[k]), dw(more[k])))
        var size = _length(u)
        if dle(dw(size), dmul(dw(rcond), dw(whole))):
            inside = True
            size = Float64(0.0)
        var wide = self._cut(self.q, self.qm, self.qn, self.qm, self.qn + 1, self.qm, 0, self.qn, 0, False)
        for i in range(self.qm if size > Float64(0.0) else 0):  # small-loop(one vector's words)
            for part in range(2):  # small-loop(the pair)
                wide[2 * (i * (self.qn + 1) + self.qn) + part] = dv(ddiv(dw(u[2 * i + part]), dw(size)))
        self.r = self._cut(self.r, self.qn, self.rn, self.qn + 1, self.rn, self.qn + 1, 0, self.rn, 0, False)
        self.q = wide^
        self.qn += 1
        w.append(size)
        w.append(Float64(0.0))
        return w^

    def _narrow(mut self, by: Int):
        """The last `by` columns of Q and rows of R taken off."""
        self.q = self._cut(self.q, self.qm, self.qn, self.qm, self.qn - by, self.qm, 0, self.qn, 0, False)
        self.r = self._cut(self.r, self.qn, self.rn, self.qn - by, self.rn, self.qn, 0, self.rn, 0, False)
        self.qn -= by

    def _restore(mut self, first: Int, below: Int) raises:
        """R with `below` entries under the diagonal of its columns from `first` on made upper trapezoidal."""
        var steps = List[Int32]()
        for j in range(first, min(self.qn - 1, self.rn)):  # small-loop(the chain's steps: three numbers each)
            for y in range(min(j + below, self.qn - 1), j, -1):
                steps.append(Int32(y - 1))
                steps.append(Int32(y))
                steps.append(Int32(j))
        _ = self._turns(PT_FROM_COLUMN, steps, List[Float64]())

    def _to_first(self) -> List[Int32]:
        """The steps that gather a vector of qn entries in its first one, from the bottom."""
        var steps = List[Int32]()
        for y in range(self.qn - 1, 0, -1):  # small-loop(the chain's steps: three numbers each)
            steps.append(Int32(y - 1))
            steps.append(Int32(y))
            steps.append(Int32(0))
        return steps^

    def rank_one(mut self, var u: List[Float64], v: List[Float64]) raises:
        """Q R + u v^H."""
        var inside = False
        var w = self._outside(u^, Float64(2.220446049250313e-16), inside)
        w = self._turns(PT_FROM_W, self._to_first(), w^)
        var top = PD(dw(w[0]), dw(w[1]))
        for j in range(self.rn):  # small-loop(R's first row)
            var add = pd_mul(top, pd_conj(PD(dw(v[2 * j]), dw(v[2 * j + 1]))))
            self.r[2 * j] = dv(dadd(dw(self.r[2 * j]), add[0]))
            self.r[2 * j + 1] = dv(dadd(dw(self.r[2 * j + 1]), add[1]))
        self._restore(0, 1)
        if self.thin:
            self._narrow(1)

    def add_row(mut self, k: Int, u: List[Float64]) raises:
        """Q R with the row u put before row k."""
        var last = self.qn
        self.q = self._cut(self.q, self.qm, self.qn, self.qm + 1, self.qn + 1, k, 1, self.qn, 0, True)
        self.r = self._cut(self.r, self.qn, self.rn, self.qn + 1, self.rn, self.qn + 1, 0, self.rn, 0, False)
        self.qm += 1
        self.qn += 1
        self.q[2 * (k * self.qn + last)] = Float64(1.0)
        for j in range(2 * self.rn):  # small-loop(the new row's words)
            self.r[2 * last * self.rn + j] = u[j]
        var steps = List[Int32]()
        for j in range(min(last, self.rn)):  # small-loop(the chain's steps: three numbers each)
            steps.append(Int32(j))
            steps.append(Int32(last))
            steps.append(Int32(j))
        _ = self._turns(PT_FROM_COLUMN, steps, List[Float64]())
        if self.thin:
            self._narrow(1)

    def add_column(mut self, k: Int, var u: List[Float64], rcond: Float64) raises -> Bool:
        """Q R with the column u put before column k; False when an economic Q's span holds u to rcond."""
        var inside = False
        var w = self._outside(u^, rcond, inside)
        if inside:
            return False
        self.r = self._cut(self.r, self.qn, self.rn, self.qn, self.rn + 1, self.qn, 0, k, 1, True)
        self.rn += 1
        for i in range(self.qn):  # small-loop(the new column's words)
            self.r[2 * (i * self.rn + k)] = w[2 * i]
            self.r[2 * (i * self.rn + k) + 1] = w[2 * i + 1]
        var steps = List[Int32]()
        for y in range(self.qn - 1, k, -1):  # small-loop(the chain's steps: three numbers each)
            steps.append(Int32(y - 1))
            steps.append(Int32(y))
            steps.append(Int32(k))
        _ = self._turns(PT_FROM_COLUMN, steps, List[Float64]())
        self.thin = self.qm > self.qn
        return True

    def remove_row(mut self, k: Int) raises:
        """Q R without row k."""
        var u = List[Float64](length=2 * self.qm, fill=Float64(0.0))
        u[2 * k] = Float64(1.0)
        var inside = False
        _ = self._outside(u^, Float64(2.220446049250313e-16), inside)
        _ = self._turns(PT_FROM_ROW, self._to_first(), List[Float64](), k)
        # row k of Q is now a multiple of e_1: that row and that column of Q, and R's first row, say nothing of the rest
        self.q = self._cut(self.q, self.qm, self.qn, self.qm - 1, self.qn - 1, k, 1, 0, 1, False)
        self.r = self._cut(self.r, self.qn, self.rn, self.qn - 1, self.rn, 0, 1, self.rn, 0, False)
        self.qm -= 1
        self.qn -= 1

    def remove_columns(mut self, k: Int, p: Int) raises:
        """Q R without columns k .. k + p - 1."""
        self.r = self._cut(self.r, self.qn, self.rn, self.qn, self.rn - p, self.qn, 0, k, p, False)
        self.rn -= p
        self._restore(k, p)
        if self.thin:
            self._narrow(p)

    def finish(mut self, single: Bool, q_at: Int, r_at: Int):
        """R exactly upper trapezoidal, its diagonal real and not negative (linalg.qr's rule), and the answers at q_at and
        r_at, complex64 or complex128."""
        var count = min(self.qn, self.rn)
        var turns = List[Float64](length=2 * max(self.qn, 1), fill=Float64(0.0))
        for i in range(self.qn):  # small-loop(the diagonal: one phase a row)
            turns[2 * i] = Float64(1.0)
            if i < count:
                var d = PD(dw(self.r[2 * (i * self.rn + i)]), dw(self.r[2 * (i * self.rn + i) + 1]))
                if not pd_is_zero(d):
                    var turn = pd_over(d, pd_size(d))
                    turns[2 * i] = dv(turn[0])
                    turns[2 * i + 1] = dv(turn[1])
        var tp = _f64_at(turns)
        var rp = _f64_at(self.r)
        var qp = _f64_at(self.q)
        var rn = self.rn
        var qn = self.qn

        def r_row(i: Int) {imm rp, imm tp, imm rn}:
            var by = PD(dw(tp.unsafe_load(2 * i)), dneg(dw(tp.unsafe_load(2 * i + 1))))
            for j in range(rn):  # parallel: this task's row
                var z = pd_zero()
                if j >= i:
                    z = pd_mul(by, PD(dw(rp.unsafe_load(2 * (i * rn + j))), dw(rp.unsafe_load(2 * (i * rn + j) + 1))))
                rp.unsafe_store(2 * (i * rn + j), dv(z[0]))
                rp.unsafe_store(2 * (i * rn + j) + 1, dv(z[1]) if j != i else Float64(0.0))

        host_parallelize(r_row, self.qn, 6 * self.qn * rn)

        def q_row(i: Int) {imm qp, imm tp, imm qn}:
            for j in range(qn):  # parallel: this task's row
                var by = PD(dw(tp.unsafe_load(2 * j)), dw(tp.unsafe_load(2 * j + 1)))
                var z = pd_mul(by, PD(dw(qp.unsafe_load(2 * (i * qn + j))), dw(qp.unsafe_load(2 * (i * qn + j) + 1))))
                qp.unsafe_store(2 * (i * qn + j), dv(z[0]))
                qp.unsafe_store(2 * (i * qn + j) + 1, dv(z[1]))

        host_parallelize(q_row, self.qm, 6 * self.qm * qn)
        _ = len(turns)  # read through its pointer by the tasks above
        sp_store(self.q, len(self.q), single, q_at)
        sp_store(self.r, len(self.r), single, r_at)
