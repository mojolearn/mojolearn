# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.linalg.matrix_balance (lane w804, 2026-12-23): LAPACK's gebal in float64, then SciPy's reading of its permutation.
Every column of the library makes the same words: the norms' products are pinned, their sums have one order (blocks of
BALANCE_FOLD, then blocks of those) and the scales are powers of 2, which round nothing.

BESIDE decomposition/eig_general_cells.mojo's balancing, which linalg.eig runs inside its own kernels: that one scales a
float32 stack by a fixed number of sweeps and permutes nothing, and it keeps its scales to itself; this one answers
SciPy's B, scales and permutation.

THE STEPS (lane w842, 2026-12-24; before, loops of the host): gebal goes row by row and pass by pass, each reading what the
one before it changed; that chain is the driver's. What a row costs is n words of work in every link of the chain (a search,
an exchange, four norms, a row and a column scaled), and that is a step of the library's column, an item a word or a block
(`BalanceBody`, core/step_run.mojo). A row that holds nothing but its diagonal is found from the rows' counts of other
entries, which each exchange keeps up to date. No state."""
from std.atomic import Atomic
from max.gpu.host import DeviceContext
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dge, dgt, disnan, dle, dlt, dmax, dmin, dmul, dsqrt,
    dv, dw,
)
from core.device_lent import answer_land, answer_words
from core.fn_entry_kit import FN_F32, FN_F64
from core.neural_context import process_ctx
from core.step_run import StepBody, StepInts, StepRun
from core.structured_context import STRUCTURED_CTX_SLOT
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.structured_cells import StPtr
from decomposition.structured_run import StNumbers, StWords, _published, po_run
from x_decomp.cells import I32Ptr

#: the words one item of a norm adds
comptime BALANCE_FOLD = 64
comptime B_COUNT = 0  # line t: its entries that are not 0, but for the diagonal, over a1 .. a2 (a3: 1 a row, 0 a column)
comptime B_OPEN = 1  # the word found: a0 the value that says none
comptime B_FIND = 2  # line a1 + t: found when it has none (a3: 1 the last such, 0 the first)
comptime B_SWAP_COLUMNS = 3  # row t: its entries a1 and a2
comptime B_SWAP_ROWS = 4  # column a3 + t: its entries a1 and a2
comptime B_DROP = 5  # line a3 + t: its count after lines a1 and a2 changed places and line a2 left (a4: 1 rows)
comptime B_SWEEP = 6  # the word that says a sweep changed something
comptime B_PART = 7  # a block of one of the four norms of line a1 within a2 .. a3
comptime B_NORM = 8  # a block of the blocks: a1 their place, a2 how many a norm, a3 the place written
comptime B_SCALE = 9  # line a1's power of 2 from its norms at a4 (a2 .. a3 as B_PART)
comptime B_APPLY = 10  # word t of the line's row and of its column
comptime B_UNIT = 11  # row t's scale is 1 (a matrix lent on the device; a host one brings its ones with it)

comptime _LEAST = dw(2.0041683600089728e-292)  # twice LAPACK's sfmin1 = safmin / precision
comptime _LEAST1 = dw(1.0020841800044864e-292)
comptime _MOST = dw(4.9896007738367995e291)  # half its reciprocal
comptime _MOST1 = dw(9.979201547673599e291)
comptime _ENOUGH = dw(0.95)
comptime AT_AGAIN = 0
comptime AT_FOUND = 1
comptime AT_COUNT = 2


@always_inline
def _blocks(n: Int) -> Int:
    return (n + BALANCE_FOLD - 1) // BALANCE_FOLD


@always_inline
def _power[ou: MutOrigin, //](u: MutPointer[UInt64, ou], norms: Int, scale: D64) -> D64:
    """gebal's power of 2 for a line whose column's and row's sums of squares, then greatest entries, stand at `norms`: 1
    where it would gain less than a twentieth or leave the range of float64."""
    var c = dsqrt(u[unsafe_offset=norms])
    var r = dsqrt(u[unsafe_offset=norms + 1])
    var ca = u[unsafe_offset=norms + 2]
    var ra = u[unsafe_offset=norms + 3]
    if deq(c, D64_ZERO) or deq(r, D64_ZERO) or disnan(c) or disnan(r):
        return D64_ONE
    var before = dadd(c, r)
    var f = D64_ONE
    var g = dmul(r, D64_HALF)
    while dlt(c, g) and dlt(dmax(f, dmax(c, ca)), _MOST) and dgt(dmin(r, dmin(g, ra)), _LEAST):  # powers of 2
        f = dmul(f, D64_TWO)
        c = dmul(c, D64_TWO)
        ca = dmul(ca, D64_TWO)
        r = dmul(r, D64_HALF)
        g = dmul(g, D64_HALF)
        ra = dmul(ra, D64_HALF)
    g = dmul(c, D64_HALF)
    while dge(g, r) and dlt(dmax(r, ra), _MOST) and dgt(dmin(dmin(f, c), dmin(g, ca)), _LEAST):  # powers of 2
        f = dmul(f, D64_HALF)
        c = dmul(c, D64_HALF)
        g = dmul(g, D64_HALF)
        ca = dmul(ca, D64_HALF)
        r = dmul(r, D64_TWO)
        ra = dmul(ra, D64_TWO)
    if dge(dadd(c, r), dmul(_ENOUGH, before)):
        return D64_ONE
    if dlt(f, D64_ONE) and dlt(scale, D64_ONE) and dle(dmul(f, scale), _LEAST1):
        return D64_ONE
    if dgt(f, D64_ONE) and dgt(scale, D64_ONE) and dge(scale, ddiv(_MOST1, f)):
        return D64_ONE
    return f


struct BalanceBody(StepBody):
    """The int32 words: whether a sweep changed something, the line found, the lines' counts. The 64-bit words: B (n x n),
    the scales (n), the present line's power of 2, the norms' blocks. a0 is n."""

    @staticmethod
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        var n = q.a0
        comptime if STEP == B_COUNT:
            var count = Int32(0)
            for k in range(q.a1, q.a2 + 1):
                if k != t and not deq(u[unsafe_offset=t * n + k] if q.a3 != 0 else u[unsafe_offset=k * n + t], D64_ZERO):
                    count += 1
            i[unsafe_offset=AT_COUNT + t] = count
        elif STEP == B_OPEN:
            i[unsafe_offset=AT_FOUND] = Int32(q.a0)
        elif STEP == B_FIND:
            var line = q.a1 + t
            if i[unsafe_offset=AT_COUNT + line] == 0:
                if q.a3 != 0:
                    _ = Atomic.max(i.unsafe_offset(AT_FOUND), Int32(line))
                else:
                    _ = Atomic.min(i.unsafe_offset(AT_FOUND), Int32(line))
        elif STEP == B_SWAP_COLUMNS or STEP == B_SWAP_ROWS:
            var one = t * n + q.a1
            var two = t * n + q.a2
            comptime if STEP == B_SWAP_ROWS:
                one = q.a1 * n + q.a3 + t
                two = q.a2 * n + q.a3 + t
            var v = u[unsafe_offset=one]
            u[unsafe_offset=one] = u[unsafe_offset=two]
            u[unsafe_offset=two] = v
        elif STEP == B_DROP:
            var line = q.a3 + t
            var count = i[unsafe_offset=AT_COUNT + (q.a2 if line == q.a1 else line)]
            if not deq(u[unsafe_offset=line * n + q.a2] if q.a4 != 0 else u[unsafe_offset=q.a2 * n + line], D64_ZERO):
                count -= 1
            i[unsafe_offset=AT_COUNT + line] = count
        elif STEP == B_SWEEP:
            i[unsafe_offset=AT_AGAIN] = Int32(0)
        elif STEP == B_PART:
            # the column's squares and the row's within a2 .. a3; the column's greatest down to a3, the row's from a2 on
            var parts = _blocks(n)
            var which = t // parts
            var part = t - which * parts
            var first = 0 if which == 2 else q.a2
            var last = n - 1 if which == 3 else q.a3
            var made = D64_ZERO
            for k in range(max(first, part * BALANCE_FOLD), min(last + 1, (part + 1) * BALANCE_FOLD)):
                var v = u[unsafe_offset=k * n + q.a1] if which & 1 == 0 else u[unsafe_offset=q.a1 * n + k]
                made = dadd(made, dmul(v, v)) if which < 2 else dmax(made, dabs(v))
            u[unsafe_offset=n * n + n + 1 + t] = made
        elif STEP == B_NORM:
            var made = _blocks(q.a2)
            var which = t // made
            var part = t - which * made
            var total = D64_ZERO
            for k in range(part * BALANCE_FOLD, min(q.a2, (part + 1) * BALANCE_FOLD)):
                var v = u[unsafe_offset=q.a1 + which * q.a2 + k]
                total = dadd(total, v) if which < 2 else dmax(total, v)
            u[unsafe_offset=q.a3 + t] = total
        elif STEP == B_UNIT:
            u[unsafe_offset=n * n + t] = D64_ONE
        elif STEP == B_SCALE:
            var at = n * n + q.a1
            var f = _power(u, q.a4, u[unsafe_offset=at])
            u[unsafe_offset=n * n + n] = f
            if not deq(f, D64_ONE):
                u[unsafe_offset=at] = dmul(u[unsafe_offset=at], f)
                i[unsafe_offset=AT_AGAIN] = Int32(1)
        else:
            comptime assert STEP == B_APPLY
            var f = u[unsafe_offset=n * n + n]
            if deq(f, D64_ONE) or t == q.a1:
                return
            if t >= q.a2:
                u[unsafe_offset=q.a1 * n + t] = ddiv(u[unsafe_offset=q.a1 * n + t], f)
            if t <= q.a3:
                u[unsafe_offset=t * n + q.a1] = dmul(u[unsafe_offset=t * n + q.a1], f)


struct Balanced(Movable):
    """B (n x n), the scale of each row and column, and the permutation."""
    var b: List[Float64]
    var scale: List[Float64]
    var perm: List[Int]

    def __init__(out self, n: Int):
        self.b = List[Float64](capacity=n * n)
        self.scale = List[Float64](capacity=n)
        self.perm = List[Int](capacity=n)
        for i in range(n):  # small-loop(one word per row)
            self.perm.append(i)


def _found[DEVICE: Bool](mut run: StepRun[BalanceBody, DEVICE], n: Int, first: Int, last: Int, highest: Bool) raises -> Int:
    """The highest (else the lowest) of the lines first .. last without another entry; -1 none."""
    var none = -1 if highest else n
    run.run[B_OPEN](1, 1, StepInts(none))
    run.run[B_FIND](last - first + 1, last - first + 1, StepInts(n, first, 0, 1 if highest else 0))
    var at = Int(run.ints(AT_FOUND, 1)[0])
    return -1 if at == none else at


def _scaled[DEVICE: Bool](mut run: StepRun[BalanceBody, DEVICE], n: Int, lo: Int, hi: Int) raises:
    """The scales, powers of 2, that bring each row's norm near its column's."""
    var again = True
    while again:  # driver-loop: over the sweeps
        run.run[B_SWEEP](1, 1, StepInts(n))
        for line in range(lo, hi + 1):  # driver-loop: over the rows, each after the one before it changed the matrix
            var count = _blocks(n)
            var src = n * n + n + 1
            run.run[B_PART](4 * count, 8 * n, StepInts(n, line, lo, hi))
            while count > 1:  # driver-loop: over the folds of a norm's blocks
                run.run[B_NORM](4 * _blocks(count), 4 * count, StepInts(n, src, count, src + 4 * count))
                src += 4 * count
                count = _blocks(count)
            run.run[B_SCALE](1, 64, StepInts(n, line, lo, hi, src))
            run.run[B_APPLY](n, 2 * n, StepInts(n, line, lo, hi))
        again = run.ints(AT_AGAIN, 1)[0] != 0


@always_inline
def _room(n: Int) -> Int:
    """The run's 64-bit words (the norms' blocks: a fold is a sixty-fourth of the one before it)."""
    return n * n + n + 9 + 8 * (_blocks(n) + 1)


def balanced[DEVICE: Bool](given: List[Float64], n: Int, permute: Bool, scales: Bool) raises -> Balanced:
    """gebal of the n x n matrix `given`, n at least 1."""
    var words = List[UInt64](capacity=n * n + n + 1)
    for k in range(n * n):  # small-loop(one word per entry, once per call)
        words.append(dw(given[k]))
    words.resize(n * n + n + 1, D64_ONE)
    var ctx = List[DeviceContext]()
    comptime if DEVICE:
        ctx.append(process_ctx[STRUCTURED_CTX_SLOT]())
    var run = StepRun[BalanceBody, DEVICE](ctx^, List[Int32](), AT_COUNT + n, words^, _room(n))
    var m = Balanced(n)
    _driven(run, m.perm, n, permute, scales)
    var made = run.words(0, n * n + n)
    for k in range(n * n):  # small-loop(one word per entry, once per call)
        m.b.append(dv(made[k]))
    for k in range(n):  # small-loop(one word per row)
        m.scale.append(dv(made[n * n + k]))
    return m^


def balance_transform_kernel[T: DType](scale: StPtr, perm: I32Ptr, dst: MutPointer[Scalar[T], MutAnyOrigin], n: Int64,
                                       total: Int64):
    """An entry of T a thread (`transformation`): column c holds its scale in row perm[c]."""
    var t = _gid()
    if t < Int(total):
        var r = t // Int(n)
        var c = t - r * Int(n)
        dst.unsafe_store(t, _published[T](scale.unsafe_load(c) if Int(perm.unsafe_load(c)) == r else D64_ZERO))


def balanced_there[T: DType](given: StNumbers[True], n: Int, permute: Bool, scales: Bool, b_at: Int, t_at: Int,
                             scale_at: Int, perm_at: Int) raises:
    """`balanced` of a matrix lent on the device (lane w910a), its float64 words `given`, n at least 1: B at device address
    b_at and T at t_at as float32 (T uint32) or float64 words; t_at 0: the scales (float64) and the permutation (int64)
    instead. The words found of a line cross, as in every call; nothing of the matrix does."""
    var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
    var own = List[DeviceContext]()
    own.append(ctx.copy())
    var run = StepRun[BalanceBody, True](own^, List[Int32](), AT_COUNT + n, List[UInt64](), _room(n))
    var entries = run.on_u[0].create_sub_buffer[DType.uint64](0, n * n)
    ctx.enqueue_copy(dst_buf=entries, src_buf=given.held[0])
    run.run[B_UNIT](n, n, StepInts(n))
    var perm = List[Int](capacity=n)
    for i in range(n):  # small-loop(one word per row)
        perm.append(i)
    _driven(run, perm, n, permute, scales)
    var words = run.on_u[0].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    var total = n * n
    if t_at != 0:
        var places = List[Int32](capacity=n)
        for k in range(n):  # small-loop(one word per row)
            places.append(Int32(perm[k]))
        var up = StWords[DType.int32, True](n, Int(places.unsafe_ptr()))
        var t_words = answer_words[T](ctx, t_at, total, True)
        ctx.enqueue_function[balance_transform_kernel[T]](
            words.unsafe_offset(total), up.at(), t_words.unsafe_ptr(), Int64(n), Int64(total), grid_dim=_grid(total), block_dim=GE_TPB)
        answer_land(ctx, t_words, t_at, total, True, FN_F32 if T == DType.uint32 else FN_F64)
        po_run[T, True](words, total, b_at, 1, 1, 0, 0, True)  # (waits)
        up.keep()
        _ = len(places)
        _ = t_words^
    else:
        var places = List[Int64](capacity=n)
        for k in range(n):  # small-loop(one word per row)
            places.append(Int64(perm[k]))
        var p_words = answer_words[DType.int64](ctx, perm_at, n, True)
        ctx.enqueue_copy(dst_buf=p_words, src_ptr=places.unsafe_ptr())
        po_run[DType.uint64, True](words.unsafe_offset(total), n, scale_at, 1, 1, 0, 0, True)
        po_run[T, True](words, total, b_at, 1, 1, 0, 0, True)  # (waits)
        _ = len(places)
        _ = p_words^
    _ = entries^  # views and the run's own words: read until the waits above
    given.keep()
    _ = run^


def _driven[DEVICE: Bool](mut run: StepRun[BalanceBody, DEVICE], mut perm: List[Int], n: Int, permute: Bool,
                          scales: Bool) raises:
    """gebal's chain over the run's words; `perm` (0 .. n - 1) becomes the permutation."""
    var lo = 0
    var hi = n - 1
    var swaps = List[Int](length=n, fill=0)
    for k in range(n):  # small-loop(one word per row)
        swaps[k] = k
    var over = False
    if permute:
        run.run[B_COUNT](n, n * n, StepInts(n, 0, hi, 1))
        var again = True
        while again and not over:  # driver-loop: over the passes that push a row down
            again = False
            var from_line = hi
            while from_line >= 0:  # driver-loop: over the rows found, from the last
                var line = _found(run, n, 0, from_line, True)
                if line < 0:
                    break
                swaps[hi] = line
                if line != hi:
                    run.run[B_SWAP_COLUMNS](hi + 1, hi + 1, StepInts(n, line, hi))
                    run.run[B_SWAP_ROWS](n, n, StepInts(n, line, hi, 0))
                again = True
                if hi == 0:
                    over = True
                    break
                run.run[B_DROP](hi, hi, StepInts(n, line, hi, 0, 1))
                hi -= 1
                from_line = line - 1
        again = not over
        if again:
            run.run[B_COUNT](n, n * n, StepInts(n, lo, hi, 0))
        while again:  # driver-loop: over the passes that push a column to the left
            again = False
            var from_line = lo
            while from_line <= hi:  # driver-loop: over the columns found, from the first
                var line = _found(run, n, from_line, hi, False)
                if line < 0:
                    break
                swaps[lo] = line
                if line != lo:
                    run.run[B_SWAP_COLUMNS](hi + 1, hi + 1, StepInts(n, line, lo))
                    run.run[B_SWAP_ROWS](n - lo, n, StepInts(n, line, lo, lo))
                again = True
                run.run[B_DROP](hi - lo, hi - lo, StepInts(n, line, lo, lo + 1, 0))
                lo += 1
                from_line = line + 1
    if scales and not over:
        _scaled(run, n, lo, hi)
    # LAPACK's order of the exchanges: from the last row up to hi, then from the first column to lo
    for k in range(n - 1, 0 if over else hi, -1):  # small-loop(one exchange per row)
        _turn(perm, swaps[k], k)
    for k in range(0 if over else lo):  # small-loop(one exchange per row)
        _turn(perm, swaps[k], k)


def _turn(mut perm: List[Int], i: Int, j: Int):
    var v = perm[i]
    perm[i] = perm[j]
    perm[j] = v


def transformation(m: Balanced, n: Int) -> List[Float64]:
    """T, n x n, with B = T^-1 A T: the scales on the diagonal, their rows put back where the permutation took them from."""
    var t = List[Float64](length=n * n, fill=0.0)
    for k in range(n):  # small-loop(one word per row)
        t[m.perm[k] * n + k] = m.scale[k]
    return t^
