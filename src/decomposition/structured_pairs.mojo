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

  PX_*         one pass over a matrix's numbers, a unit a number (or a column, or a row): the layouts of the solves, and the
               steps of an update that a real matrix's pass (structured_cells.mojo SU_*) does not serve
  PT_LEVINSON  structured_cells.mojo `_levinson` in complex words: neither the recursion nor its sums conjugate anything
  PT_TURN      a chain of rotations of two rows of R and the same two columns of Q, step by step: each is found by the
               step's lead (from the vector w, from a row of Q, or from a column of R) and applied to R's columns and Q's
               rows, a line a unit

`PairQr` is the update itself: LAPACK's and SciPy's steps (scipy/linalg/_decomp_update.pyx) as chains of such rotations, its
factors on the call's column from the first step to the last (lane w801). A matrix of pairs is a real one with twice the
columns, so copies, lengths and scalings are the real passes. On the GPU a chain is one team of threads, a barrier after each
phase, and a pass one thread a unit. No state."""
from max.gpu import block_idx, thread_idx

from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, deq, dmul, dneg, dsub
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.structured_cells import (
    LV_LANES, SU_CHUNK, SU_LENGTH, SU_OUTSIDE, SU_PUT_ROW, SU_PUT_SIZE, SU_RESIZE, SU_REST, SU_SCALE, SU_SQUARE_PART, SU_UNIT,
    StPtr, _ss_length, su_chunks,
)
from decomposition.structured_run import StNumbers, StWords, _failure, _put_out, st_wait, su_run
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import I32Ptr
from core.block_barrier import team_barrier as dev_barrier

comptime PD = SIMD[DType.uint64, 2]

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


# ---------------------------------------------------------------- one pass

comptime PX_GENERAL = 0  # b: the real band of a's stack. Unit (system x row, column); p0 n, p1 rows, p2 u
comptime PX_DEFINITE = 1  # b: the real band of a's Hermitian stack. p0 n, p1 rows, p2 lower
comptime PX_FACTOR = 2  # b: the complex factor from the real one in a (PX_DEFINITE's units)
comptime PX_RIGHT = 3  # b: the parts of row i of a in rows 2 i, 2 i + 1. p0 the right-hand sides
comptime PX_ANSWER = 4  # PX_RIGHT undone
comptime PX_LINE_IN = 5  # b: the Toeplitz solve's lines. Unit (line, i); p0 n, p1 the right-hand sides, p2 a line's words
comptime PX_LINE_OUT = 6  # b: its answers. Unit (row, right-hand side); the same parameters
comptime PX_OPEN = 7  # b = a (p0 x p1) with row p3 and column p4 of zeros opened, p2 columns
comptime PX_PUT_COLUMN = 8  # column p1 of b (p0 columns) = a
comptime PX_ADD_ROW = 9  # row 0 of b += c[0] conj(a)
comptime PX_DOT = 10  # column j of a (p0 x p1): c_j = the sum of conj(a_ij) d_i, added to b_j
comptime PX_LESS = 11  # b_i -= the sum of a_ij c_j, a's p1 columns
comptime PX_PHASE = 12  # b_i = the direction of a's diagonal entry i (p0 columns), 1 for a zero
comptime PX_FINISH_R = 13  # b = a (p1 columns), zeros below the diagonal, row i < p0 times conj(c_i)
comptime PX_FINISH_Q = 14  # b = a (p1 columns), column j < p0 times c_j


@always_inline
def _put_block(dst: StPtr, order: Int, wide: Int, d: Int, j: Int, z: PD):
    """The entry (j + d, j) of a banded matrix into the real one with `wide` diagonals above the main one: the real entry (I,
    J) lies in row wide + I - J of column J."""
    dst.unsafe_store((wide + 2 * d) * order + 2 * j, z[0])
    dst.unsafe_store((wide + 2 * d) * order + 2 * j + 1, z[0])
    dst.unsafe_store((wide + 2 * d + 1) * order + 2 * j, z[1])
    dst.unsafe_store((wide + 2 * d - 1) * order + 2 * j + 1, dneg(z[1]))


@always_inline
def px_unit[OP: Int](i: Int, j: Int, a: StPtr, b: StPtr, c: StPtr, d: StPtr, mp: I32Ptr, p0: Int, p1: Int, p2: Int, p3: Int,
                     p4: Int):
    """Unit (i, j) of a pass (the table above)."""
    comptime if OP == PX_GENERAL:
        var k = i // p1
        var off = i - k * p1 - p2
        if j + off >= 0 and j + off < p0:
            var order = 2 * p0
            _put_block(b.unsafe_offset(k * (2 * p1 + 1) * order), order, 2 * p2 + 1, off, j, pd_at(a, i * p0 + j))
    elif OP == PX_DEFINITE or OP == PX_FACTOR:
        var k = i // p1
        var off = i - k * p1 - (0 if p2 != 0 else p1 - 1)
        if j + off < 0 or j + off >= p0:
            return
        var order = 2 * p0
        var wide = 0 if p2 != 0 else 2 * p1 - 1
        var first = k * 2 * p1 * order
        var at = first + (wide + 2 * off) * order + 2 * j
        comptime if OP == PX_FACTOR:
            pd_put(b, i * p0 + j, PD(a.unsafe_load(at), a.unsafe_load(at + order) if off != 0 else D64_ZERO))
        else:
            var z = pd_at(a, i * p0 + j)
            if off != 0:
                _put_block(b.unsafe_offset(first), order, wide, off, j, z)
            else:
                # (the diagonal's imaginary part is not read: it is 0 in a Hermitian matrix and in its factor)
                b.unsafe_store(at, z[0])
                b.unsafe_store(at + 1, z[0])
    elif OP == PX_RIGHT:
        var z = pd_at(a, i * p0 + j)
        b.unsafe_store(2 * i * p0 + j, z[0])
        b.unsafe_store((2 * i + 1) * p0 + j, z[1])
    elif OP == PX_ANSWER:
        pd_put(b, i * p0 + j, PD(a.unsafe_load(2 * i * p0 + j), a.unsafe_load((2 * i + 1) * p0 + j)))
    elif OP == PX_LINE_IN:
        var item = i // p1
        pd_put(b.unsafe_offset(i * p2), j, pd_at(a, (Int(mp.unsafe_load(item)) * p0 + j) * p1 + i - item * p1))
    elif OP == PX_LINE_OUT:
        var item = i // p0
        pd_put(b, i * p1 + j, pd_at(a.unsafe_offset((item * p1 + j) * p2), p0 + i - item * p0))
    elif OP == PX_OPEN:
        var r = i if i < p3 else i - 1
        var s = j if j < p4 else j - 1
        var inside = i != p3 and j != p4 and r < p0 and s < p1
        pd_put(b, i * p2 + j, pd_at(a, r * p1 + s) if inside else pd_zero())
    elif OP == PX_PUT_COLUMN:
        pd_put(b, i * p0 + p1, pd_at(a, i))
    elif OP == PX_ADD_ROW:
        pd_put(b, i, pd_add(pd_at(b, i), pd_mul(pd_at(c, 0), pd_conj(pd_at(a, i)))))
    elif OP == PX_DOT:
        var s = pd_zero()
        for r in range(p0):
            s = pd_add(s, pd_mul(pd_conj(pd_at(a, r * p1 + i)), pd_at(d, r)))
        pd_put(c, i, s)
        pd_put(b, i, pd_add(pd_at(b, i), s))
    elif OP == PX_LESS:
        var s = pd_at(b, i)
        for k in range(p1):
            s = pd_sub(s, pd_mul(pd_at(a, i * p1 + k), pd_at(c, k)))
        pd_put(b, i, s)
    elif OP == PX_PHASE:
        var z = pd_at(a, i * p0 + i)
        pd_put(b, i, PD(D64_ONE, D64_ZERO) if pd_is_zero(z) else pd_over(z, pd_size(z)))
    elif OP == PX_FINISH_R:
        var z = pd_zero()
        if j >= i:
            z = pd_at(a, i * p1 + j)
            if i < p0:
                z = pd_mul(pd_conj(pd_at(c, i)), z)
            if j == i:
                z = PD(z[0], D64_ZERO)
        pd_put(b, i * p1 + j, z)
    else:
        var z = pd_at(a, i * p1 + j)
        if j < p0:
            z = pd_mul(pd_at(c, j), z)
        pd_put(b, i * p1 + j, z)


def pxk_kernel[OP: Int](a: StPtr, b: StPtr, c: StPtr, d: StPtr, mp: I32Ptr, p0: Int64, p1: Int64, p2: Int64, p3: Int64,
                        p4: Int64, cols: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var i = t // Int(cols)
        px_unit[OP](i, t - i * Int(cols), a, b, c, d, mp, Int(p0), Int(p1), Int(p2), Int(p3), Int(p4))


def px_run[OP: Int, DEVICE: Bool](rows: Int, cols: Int, work: Int, a: StPtr, b: StPtr, c: StPtr, d: StPtr, mp: I32Ptr,
                                  p0: Int = 0, p1: Int = 0, p2: Int = 0, p3: Int = 0, p4: Int = 0) raises:
    """The rows x cols units of one pass (a unit about `work` operations). Four buffers: never one of them twice."""
    var total = rows * cols
    if total <= 0:
        return
    comptime if DEVICE:
        process_ctx[TD_CTX_SLOT]().enqueue_function[pxk_kernel[OP]](
            a, b, c, d, mp, Int64(p0), Int64(p1), Int64(p2), Int64(p3), Int64(p4), Int64(cols), Int64(total),
            grid_dim=_grid(total), block_dim=GE_TPB)
    else:

        def row(i: Int) {imm a, imm b, imm c, imm d, imm mp, imm p0, imm p1, imm p2, imm p3, imm p4, imm cols}:
            for j in range(cols):  # parallel: this task's row
                px_unit[OP](i, j, a, b, c, d, mp, p0, p1, p2, p3, p4)

        host_parallelize(row, rows, total * work)


# ---------------------------------------------------------------- the real forms of the banded systems


def _laid[OP: Int, DEVICE: Bool](src: StNumbers[DEVICE], words: Int, rows: Int, cols: Int, p0: Int, p1: Int,
                                 p2: Int) raises -> StNumbers[DEVICE]:
    """One layout pass over src on the call's column: `words` words, zeros where the pass writes none. A GPU's stay there for
    the run that reads them next (lane w910a: they came down and went up again)."""
    var a = src.words()
    var b = StWords[DType.uint64, DEVICE](words)
    var own = _LayWords[DEVICE]()
    own.lay[OP](a, b, rows, cols, p0, p1, p2)
    st_wait[DEVICE]()
    own.keep()
    a.keep()
    src.keep()  # a host list is read through its address until the wait
    comptime if DEVICE:
        return StNumbers[DEVICE](b.held[0], words)
    else:
        var made = List[Float64](length=words, fill=Float64(0.0))
        b.store(Int(made.unsafe_ptr()), words)
        return StNumbers[DEVICE](made^)


struct _LayWords[DEVICE: Bool](Movable):
    """The words a layout pass has no use for, one for each of its buffers; named after the caller's wait."""
    var z1: StWords[DType.uint64, Self.DEVICE]
    var z2: StWords[DType.uint64, Self.DEVICE]
    var zi: StWords[DType.int32, Self.DEVICE]

    def __init__(out self) raises:
        self.z1 = StWords[DType.uint64, Self.DEVICE](1)
        self.z2 = StWords[DType.uint64, Self.DEVICE](1)
        self.zi = StWords[DType.int32, Self.DEVICE](1)

    def lay[OP: Int](self, a: StWords[DType.uint64, Self.DEVICE], b: StWords[DType.uint64, Self.DEVICE], rows: Int,
                     cols: Int, p0: Int, p1: Int, p2: Int) raises:
        """The pass OP from a to b, enqueued."""
        px_run[OP, Self.DEVICE](rows, cols, 4, a.at(), b.at(), self.z1.at(), self.z2.at(), self.zi.at(), p0, p1, p2)

    def keep(self):
        pass


def sp_general[DEVICE: Bool](ab: StNumbers[DEVICE], systems: Int, l: Int, u: Int, n: Int) raises -> StNumbers[DEVICE]:
    """The real systems, 2 l + 2 u + 3 diagonals of 2 n words each, of the stack of (l + u + 1, n) pairs in ab."""
    var rows = l + u + 1
    return _laid[PX_GENERAL, DEVICE](ab, systems * (2 * rows + 1) * 2 * n, systems * rows, n, n, rows, u)


def sp_definite[DEVICE: Bool](ab: StNumbers[DEVICE], systems: Int, rows: Int, n: Int, lower: Bool) raises \
        -> StNumbers[DEVICE]:
    """The same triangle of the real symmetric forms, 2 rows diagonals of 2 n words each, of the stack of (rows, n) pairs in
    ab: Hermitian matrices, or their Cholesky factors."""
    return _laid[PX_DEFINITE, DEVICE](ab, systems * 4 * rows * n, systems * rows, n, n, rows, 1 if lower else 0)


def sp_right[DEVICE: Bool](b: StNumbers[DEVICE], n: Int, nrhs: Int) raises -> StNumbers[DEVICE]:
    """The right-hand sides of the real systems: the parts of row i of each n x nrhs matrix of pairs in rows 2 i, 2 i + 1."""
    return _laid[PX_RIGHT, DEVICE](b, b.count, b.count // (2 * nrhs), nrhs, nrhs, 0, 0)


def sp_answer[DEVICE: Bool](x: StNumbers[DEVICE], n: Int, nrhs: Int, single: Bool, dst: Int, there: Bool) raises:
    """`sp_right` undone: the solutions of the real systems as n x nrhs matrices of pairs at dst (there, here and below: the
    answer's own device memory)."""
    var a = x.words()
    var b = StWords[DType.uint64, DEVICE](x.count)
    var own = _LayWords[DEVICE]()
    own.lay[PX_ANSWER](a, b, x.count // (2 * nrhs), nrhs, nrhs, 0, 0)
    _put_out[DEVICE](b.at(), x.count, dst, single, there)
    own.keep()
    a.keep()
    b.keep()
    x.keep()  # a host list is read through its address until the wait


def sp_factor[DEVICE: Bool](real: StNumbers[DEVICE], given: StNumbers[DEVICE], systems: Int, rows: Int, n: Int, lower: Bool,
                            single: Bool, dst: Int, there: Bool) raises:
    """The complex Cholesky factors at dst from the real ones (`sp_definite`'s layout); the places no entry has keep the
    words of `given`, which the pass writes over on a GPU."""
    var a = real.words()
    var b = given.words()
    var own = _LayWords[DEVICE]()
    own.lay[PX_FACTOR](a, b, systems * rows, n, n, rows, 1 if lower else 0)
    _put_out[DEVICE](b.at(), given.count, dst, single, there)
    own.keep()
    a.keep()
    b.keep()
    given.keep()  # host lists are read through their addresses until the wait
    real.keep()


def sp_narrow(words: List[Float64]) -> List[Float32]:
    """The words, each rounded once to float32: a caller's numbers as they are admitted."""
    var made = List[Float32](length=max(len(words), 1), fill=Float32(0.0))
    var count = len(words)
    var tasks = max(1, min(count // 65536, 64))
    var chunk = (count + tasks - 1) // tasks
    var src = words.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    var to = made.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def part(t: Int) {imm src, imm to, imm count, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's words
            to.unsafe_store(i, Float32(src.unsafe_load(i)))

    host_parallelize(part, tasks, count)
    _ = len(words)  # read through its pointer by the tasks above
    return made^


# ---------------------------------------------------------------- the chains


@always_inline
def pl_words(n: Int) -> Int:
    """The pairs of a line of the recursion: the right-hand side, x, g, h (n each), the runs of the five sums, the step's
    scalars."""
    return 4 * n + 5 * LV_LANES + 4


@always_inline
def _pair_levinson[PHASE: Int](t: Int, m: Int, c: StPtr, r: StPtr, y: StPtr, st: I32Ptr, n: Int):
    """`_levinson` in complex words (its module and names)."""
    var x = y.unsafe_offset(2 * n)
    var g = x.unsafe_offset(2 * n)
    var h = g.unsafe_offset(2 * n)
    var sums = h.unsafe_offset(2 * n)
    var scalars = sums.unsafe_offset(10 * LV_LANES)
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
        _pair_levinson[PHASE](t, s, a.unsafe_offset(2 * Int(mp.unsafe_load(2 * line)) * p0), b.unsafe_offset(2 * Int(mp.unsafe_load(2 * line + 1)) * p0),
                              c.unsafe_offset(2 * line * pl_words(p0)), st.unsafe_offset(line), p0)
    else:
        _pair_turn[PHASE](t, mp.unsafe_offset(3 * s), a, b, c, d, p0, p1, p2, p3, p4)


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


def sp_toeplitz[DEVICE: Bool](c: StNumbers[DEVICE], r: StNumbers[DEVICE], b: StNumbers[DEVICE], n: Int, nrhs: Int,
                              c_of: List[Int32], r_of: List[Int32], b_of: List[Int32], single: Bool, dst: Int,
                              there: Bool) raises -> Bool:
    """`st_toeplitz_solve` of pairs: the solutions of len(c_of) Toeplitz systems at dst, one recursion per right-hand side;
    False when a leading minor is exactly singular."""
    var items = len(c_of)
    var lines = items * nrhs
    var stride = 2 * pl_words(n)
    var words = 2 * lines * n
    var pairs = List[Int32](length=2 * lines, fill=Int32(0))
    for t in range(lines):  # small-loop(two indices per right-hand side)
        pairs[2 * t] = c_of[t // nrhs]
        pairs[2 * t + 1] = r_of[t // nrhs]
    var cw = c.words()
    var rw = r.words()
    var right = b.words()
    var y = StWords[DType.uint64, DEVICE](lines * stride)
    var made = StWords[DType.uint64, DEVICE](words)
    var z1 = StWords[DType.uint64, DEVICE](1)
    var z2 = StWords[DType.uint64, DEVICE](1)
    var st = StWords[DType.int32, DEVICE](lines)
    var of_line = StWords[DType.int32, DEVICE](2 * lines, Int(pairs.unsafe_ptr()))
    var from_b = StWords[DType.int32, DEVICE](items, Int(b_of.unsafe_ptr()))
    px_run[PX_LINE_IN, DEVICE](lines, n, 2, right.at(), y.at(), z1.at(), z2.at(), from_b.at(), n, nrhs, stride)
    pt_run[PT_LEVINSON, DEVICE](lines, n, cw.at(), rw.at(), y.at(), z1.at(), st.at(), of_line.at(), n, 0, 0, 0, 0)
    px_run[PX_LINE_OUT, DEVICE](items * n, nrhs, 2, y.at(), made.at(), z1.at(), z2.at(), from_b.at(), n, nrhs, stride)
    _put_out[DEVICE](made.at(), words, dst, single, there)
    var failed = _failure(st, lines, 1)
    cw.keep()
    rw.keep()
    right.keep()
    y.keep()
    made.keep()
    z1.keep()
    z2.keep()
    st.keep()
    of_line.keep()
    from_b.keep()
    c.keep()  # host lists are read through their addresses until the wait
    r.keep()
    b.keep()
    _ = len(b_of)
    _ = len(pairs)
    return failed == 0


# ---------------------------------------------------------------- the QR updates


struct PairQr[DEVICE: Bool](Movable):
    """structured_run.mojo's `QrWork` of complex matrices: Q (qm x qn pairs) and R (qn x rn pairs), row major, on the run's
    column, each with a second buffer that a pass which moves entries writes."""
    var q: List[StWords[DType.uint64, Self.DEVICE]]
    var r: List[StWords[DType.uint64, Self.DEVICE]]
    var q_now: Int
    var r_now: Int
    var qm: Int
    var qn: Int
    var rn: Int
    var w: StWords[DType.uint64, Self.DEVICE]  # Q^H u, then the length of the rest
    var rest: StWords[DType.uint64, Self.DEVICE]
    var parts: StWords[DType.uint64, Self.DEVICE]
    var dots: StWords[DType.uint64, Self.DEVICE]
    var sizes: StWords[DType.uint64, Self.DEVICE]
    var turn: StWords[DType.uint64, Self.DEVICE]
    var line: StWords[DType.uint64, Self.DEVICE]
    var z1: StWords[DType.uint64, Self.DEVICE]
    var z2: StWords[DType.uint64, Self.DEVICE]
    var zi: StWords[DType.int32, Self.DEVICE]
    var chains: List[StWords[DType.int32, Self.DEVICE]]  # the steps of every chain, and the lists they go up from
    var steps: List[List[Int32]]
    var rcond: List[Float64]

    def __init__(out self, q: StNumbers[Self.DEVICE], r: StNumbers[Self.DEVICE], qm: Int, qn: Int, rn: Int, more: Int,
                 rcond: Float64) raises:
        """more: how many rows or columns the update adds. q and r are read until the run's first wait."""
        var rows = qm + more + 1
        var cols = qn + more + 1
        var wide = rn + more + 1
        var q_first = StWords[DType.uint64, Self.DEVICE](2 * rows * cols)
        q.into(q_first, 2 * qm * qn)
        var r_first = StWords[DType.uint64, Self.DEVICE](2 * cols * wide)
        r.into(r_first, 2 * qn * rn)
        var q_both = List[StWords[DType.uint64, Self.DEVICE]]()
        q_both.append(q_first^)
        q_both.append(StWords[DType.uint64, Self.DEVICE](2 * rows * cols))
        var r_both = List[StWords[DType.uint64, Self.DEVICE]]()
        r_both.append(r_first^)
        r_both.append(StWords[DType.uint64, Self.DEVICE](2 * cols * wide))
        self.q = q_both^
        self.r = r_both^
        self.q_now = 0
        self.r_now = 0
        self.qm = qm
        self.qn = qn
        self.rn = rn
        self.w = StWords[DType.uint64, Self.DEVICE](2 * cols)
        self.rest = StWords[DType.uint64, Self.DEVICE](2 * rows)
        self.parts = StWords[DType.uint64, Self.DEVICE](su_chunks(2 * rows))
        self.dots = StWords[DType.uint64, Self.DEVICE](2 * cols)
        self.sizes = StWords[DType.uint64, Self.DEVICE](3)
        self.turn = StWords[DType.uint64, Self.DEVICE](3)
        self.line = StWords[DType.uint64, Self.DEVICE](2 * max(rows, wide))
        self.z1 = StWords[DType.uint64, Self.DEVICE](1)
        self.z2 = StWords[DType.uint64, Self.DEVICE](1)
        self.zi = StWords[DType.int32, Self.DEVICE](1)
        self.chains = List[StWords[DType.int32, Self.DEVICE]]()
        self.steps = List[List[Int32]]()
        self.rcond = List[Float64](length=1, fill=rcond)

    def thin(self) -> Bool:
        return self.qm > self.qn

    @always_inline
    def _q(self) -> StPtr:
        return self.q[self.q_now].at()

    @always_inline
    def _r(self) -> StPtr:
        return self.r[self.r_now].at()

    @always_inline
    def _other_q(self) -> StPtr:
        return self.q[1 - self.q_now].at()

    @always_inline
    def _other_r(self) -> StPtr:
        return self.r[1 - self.r_now].at()

    def _resize_q(mut self, rows: Int, cols: Int, skip_row: Int, skip_rows: Int, skip_col: Int, skip_cols: Int) raises:
        """Q in rows x cols, without its rows skip_row .. + skip_rows - 1 and its columns skip_col .. + skip_cols - 1; the
        lines past it are zeros."""
        su_run[SU_RESIZE, Self.DEVICE](rows, 2 * cols, 1, self._q(), self._other_q(), self.z1.at(), self.zi.at(), self.qm,
                                       2 * self.qn, 2 * cols, skip_row, skip_rows, 2 * skip_col, 2 * skip_cols)
        self.q_now = 1 - self.q_now
        self.qm = rows
        self.qn = cols

    def _resize_r(mut self, was: Int, rows: Int, cols: Int, skip_row: Int, skip_rows: Int, skip_col: Int,
                  skip_cols: Int) raises:
        """The same of R, which has `was` rows."""
        su_run[SU_RESIZE, Self.DEVICE](rows, 2 * cols, 1, self._r(), self._other_r(), self.z1.at(), self.zi.at(), was,
                                       2 * self.rn, 2 * cols, skip_row, skip_rows, 2 * skip_col, 2 * skip_cols)
        self.r_now = 1 - self.r_now
        self.rn = cols

    def _narrow(mut self, by: Int) raises:
        """The last `by` columns of Q and rows of R taken off (an economic factorization's, whose rows of R are zeros)."""
        var was = self.qn
        self._resize_q(self.qm, was - by, self.qm, 0, was, 0)
        self._resize_r(was, was - by, self.rn, was, 0, self.rn, 0)

    def _length(mut self, to: Int) raises:
        """sizes[to] = the length of rest."""
        var words = 2 * self.qm
        var chunks = su_chunks(words)
        su_run[SU_SQUARE_PART, Self.DEVICE](chunks, 1, 2 * SU_CHUNK, self.rest.at(), self.parts.at(), self.z1.at(),
                                            self.zi.at(), words)
        su_run[SU_LENGTH, Self.DEVICE](1, 1, chunks, self.parts.at(), self.sizes.at(), self.z1.at(), self.zi.at(), chunks, to)

    def _dot(mut self) raises:
        """dots = Q^H rest, added to w."""
        px_run[PX_DOT, Self.DEVICE](self.qn, 1, 8 * self.qm, self._q(), self.w.at(), self.dots.at(), self.rest.at(),
                                    self.zi.at(), self.qm, self.qn)

    def _clear_w(mut self) raises:
        su_run[SU_UNIT, Self.DEVICE](self.w.count, 1, 1, self.w.at(), self.z1.at(), self.z2.at(), self.zi.at(), -1)

    def _against(mut self) raises:
        """w = Q^H u and rest = u - Q w scaled to length 1, u in rest before, both taken twice (Daniel, Gragg, Kaufman and
        Stewart 1976); sizes[1] its length before the scaling, 0 (and rest 0) when u lies in Q's span."""
        self._clear_w()
        self._length(0)
        for _ in range(2):  # driver-loop: over the two passes
            self._dot()
            px_run[PX_LESS, Self.DEVICE](self.qm, 1, 8 * self.qn, self._q(), self.rest.at(), self.dots.at(), self.z1.at(),
                                         self.zi.at(), 0, self.qn)
        self._length(1)
        su_run[SU_REST, Self.DEVICE](1, 1, 1, self.sizes.at(), self.z1.at(), self.z2.at(), self.zi.at(), self.qm)
        su_run[SU_SCALE, Self.DEVICE](2 * self.qm, 1, 1, self.sizes.at(), self.rest.at(), self.z1.at(), self.zi.at())

    def _widen(mut self) raises:
        """Q with the column rest, R with a row of zeros, w with rest's length."""
        var was = self.qn
        su_run[SU_PUT_SIZE, Self.DEVICE](1, 1, 1, self.sizes.at(), self.w.at(), self.z1.at(), self.zi.at(), 2 * was)
        self._resize_q(self.qm, was + 1, self.qm, 0, was, 0)
        px_run[PX_PUT_COLUMN, Self.DEVICE](self.qm, 1, 1, self.rest.at(), self._q(), self.z1.at(), self.z2.at(), self.zi.at(),
                                           self.qn, was)
        self._resize_r(was, was + 1, self.rn, was + 1, 0, self.rn, 0)

    def _turns(mut self, source: Int, var steps: List[Int32], row: Int = 0) raises:
        """The rotations `steps` ((x, y, column) each) on R's rows and Q's columns (and on w, PT_FROM_W)."""
        var count = len(steps) // 3
        if count == 0:
            return
        self.steps.append(steps^)
        var last = len(self.steps) - 1
        self.chains.append(StWords[DType.int32, Self.DEVICE](3 * count, Int(self.steps[last].unsafe_ptr())))
        pt_run[PT_TURN, Self.DEVICE](1, count, self._q(), self._r(), self.w.at(), self.turn.at(), self.zi.at(),
                                     self.chains[last].at(), self.qm, self.qn, self.rn, source, row)

    def _restore(mut self, first: Int, below: Int) raises:
        """R with `below` entries under the diagonal of its columns from `first` on made upper trapezoidal."""
        var steps = List[Int32]()
        for j in range(first, min(self.qn - 1, self.rn)):  # small-loop(the chain's steps: three numbers each)
            for y in range(min(j + below, self.qn - 1), j, -1):
                steps.append(Int32(y - 1))
                steps.append(Int32(y))
                steps.append(Int32(j))
        self._turns(PT_FROM_COLUMN, steps^)

    def _gather(mut self, source: Int, first: Int, column: Int, row: Int = 0) raises:
        """The rotations that gather a vector of qn entries in its entry `first`, from the bottom."""
        var steps = List[Int32]()
        for y in range(self.qn - 1, first, -1):  # small-loop(the chain's steps: three numbers each)
            steps.append(Int32(y - 1))
            steps.append(Int32(y))
            steps.append(Int32(column))
        self._turns(source, steps^, row)

    def rank_one(mut self, u: StNumbers[Self.DEVICE], v: StNumbers[Self.DEVICE], i: Int) raises:
        """Q R + u v^H, u and v the vectors i (read until the run's wait). An economic Q is widened by u's part outside its
        span."""
        var thin = self.thin()
        u.into(self.rest, 2 * self.qm, 2 * i * self.qm)
        if thin:
            self._against()
            self._widen()
        else:
            self._clear_w()
            self._dot()
        self._gather(PT_FROM_W, 0, 0)  # (w becomes a multiple of e1, R upper Hessenberg)
        v.into(self.line, 2 * self.rn, 2 * i * self.rn)
        px_run[PX_ADD_ROW, Self.DEVICE](self.rn, 1, 8, self.line.at(), self._r(), self.w.at(), self.z1.at(), self.zi.at())
        self._restore(0, 1)
        if thin:
            self._narrow(1)

    def add_row(mut self, k: Int, u: StNumbers[Self.DEVICE], i: Int) raises:
        """Q R with the row that is vector i of u put before row k."""
        var thin = self.thin()
        var last = self.qn
        px_run[PX_OPEN, Self.DEVICE](self.qm + 1, last + 1, 2, self._q(), self._other_q(), self.z1.at(), self.z2.at(),
                                     self.zi.at(), self.qm, last, last + 1, k, last)
        self.q_now = 1 - self.q_now
        self.qm += 1
        self.qn += 1
        su_run[SU_UNIT, Self.DEVICE](2 * self.qm, 1, 1, self.rest.at(), self.z1.at(), self.z2.at(), self.zi.at(), 2 * k)
        px_run[PX_PUT_COLUMN, Self.DEVICE](self.qm, 1, 1, self.rest.at(), self._q(), self.z1.at(), self.z2.at(), self.zi.at(),
                                           self.qn, last)
        self._resize_r(last, last + 1, self.rn, last + 1, 0, self.rn, 0)
        u.into(self.line, 2 * self.rn, 2 * i * self.rn)
        su_run[SU_PUT_ROW, Self.DEVICE](2 * self.rn, 1, 1, self._r(), self.line.at(), self.z1.at(), self.zi.at(), 2 * self.rn,
                                        last)
        var steps = List[Int32]()
        for j in range(min(last, self.rn)):  # small-loop(the chain's steps: three numbers each)
            steps.append(Int32(j))
            steps.append(Int32(last))
            steps.append(Int32(j))
        self._turns(PT_FROM_COLUMN, steps^)
        if thin:
            self._narrow(1)

    def add_column(mut self, k: Int, u: StNumbers[Self.DEVICE], i: Int) raises -> Bool:
        """Q R with the column that is vector i of u put before column k; False when an economic Q's span holds it to
        rcond."""
        u.into(self.rest, 2 * self.qm, 2 * i * self.qm)
        if self.thin():
            self._against()
            self.line.load(Int(self.rcond.unsafe_ptr()), 1)
            su_run[SU_OUTSIDE, Self.DEVICE](1, 1, 4 * self.qn, self.sizes.at(), self.line.at(), self.w.at(), self.zi.at(),
                                            2 * self.qn)
            var found = List[UInt64](length=3, fill=UInt64(0))
            self.sizes.store(Int(found.unsafe_ptr()), 3)
            st_wait[Self.DEVICE]()
            if found[2] != D64_ONE:
                return False
            self._widen()
        else:
            self._clear_w()
            self._dot()
        px_run[PX_OPEN, Self.DEVICE](self.qn, self.rn + 1, 2, self._r(), self._other_r(), self.z1.at(), self.z2.at(),
                                     self.zi.at(), self.qn, self.rn, self.rn + 1, self.qn, k)
        self.r_now = 1 - self.r_now
        self.rn += 1
        px_run[PX_PUT_COLUMN, Self.DEVICE](self.qn, 1, 1, self.w.at(), self._r(), self.z1.at(), self.z2.at(), self.zi.at(),
                                           self.rn, k)
        self._gather(PT_FROM_COLUMN, k, k)
        return True

    def remove_row(mut self, k: Int) raises:
        """Q R without row k."""
        if self.thin():
            su_run[SU_UNIT, Self.DEVICE](2 * self.qm, 1, 1, self.rest.at(), self.z1.at(), self.z2.at(), self.zi.at(), 2 * k)
            self._against()
            self._widen()
        self._gather(PT_FROM_ROW, 0, 0, k)
        # row k of Q is now a multiple of e_1: that row and that column of Q, and R's first row, say nothing of the rest
        var was = self.qn
        self._resize_q(self.qm - 1, was - 1, k, 1, 0, 1)
        self._resize_r(was, was - 1, self.rn, 0, 1, self.rn, 0)

    def remove_columns(mut self, k: Int, p: Int) raises:
        """Q R without columns k .. k + p - 1."""
        var thin = self.thin()
        self._resize_r(self.qn, self.qn, self.rn - p, self.qn, 0, k, p)
        self._restore(k, p)
        if thin:
            self._narrow(p)

    def finish(mut self, single: Bool, q_at: Int, r_at: Int, there: Bool) raises:
        """R exactly upper trapezoidal, its diagonal real and not negative (linalg.qr's rule), and the answers at q_at and
        r_at, complex64 or complex128 (there: in their own device memory). Ends with the wait."""
        var count = min(self.qn, self.rn)
        px_run[PX_PHASE, Self.DEVICE](count, 1, 4, self._r(), self.dots.at(), self.z1.at(), self.z2.at(), self.zi.at(),
                                      self.rn)
        px_run[PX_FINISH_R, Self.DEVICE](self.qn, self.rn, 6, self._r(), self._other_r(), self.dots.at(), self.z1.at(),
                                         self.zi.at(), count, self.rn)
        self.r_now = 1 - self.r_now
        px_run[PX_FINISH_Q, Self.DEVICE](self.qm, self.qn, 6, self._q(), self._other_q(), self.dots.at(), self.z1.at(),
                                         self.zi.at(), count, self.qn)
        self.q_now = 1 - self.q_now
        _put_out[Self.DEVICE](self._q(), 2 * self.qm * self.qn, q_at, single, there)
        _put_out[Self.DEVICE](self._r(), 2 * self.qn * self.rn, r_at, single, there)
