# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CELLS OF A MULTIGRID SETUP (lane w1204, 2026-12-31), the one body of both columns over core/step_run.mojo: item t of a
step is a row, an entry's row, a block of a fold, or an aggregate, and writes words no other item of its step reads or
writes. multigrid/setup.mojo drives them.

THE STRONG GRAPH. Row i of A holds the points i depends on; the row i of A^T the points it influences. An entry of A has a
flag (`strong`), and an entry of A^T names its entry of A (`place`), so one pass over two rows visits every neighbour.

THE SPLITTING is PMIS (De Sterck, Yang and Heys, SIAM J. Matrix Anal. Appl. 27 (2006) 1019) in rounds: PM_PICK takes the
undecided points whose (count influenced, random word, index) is the greatest among their undecided neighbours, PM_SETTLE
makes every undecided point that depends on one of them fine. THE AGGREGATES grow from an independent set of distance two
(Bell, Dalton and Olson, SIAM J. Sci. Comput. 34 (2012) C123): MS_NEAR and MS_FAR carry the greatest (state, random word,
index) over two steps, MS_SETTLE decides. Every comparison is of whole numbers and ends at the index, so the choice is one on
every column, whatever ran first.

THE NUMBERS are float64 words (core/d64_words.mojo: the IEEE operation on every vendor), of float32 matrices, each sum in the
order of the row's entries; what a step leaves of a matrix is rounded once to float32, kept as its bits in an int32 word.

No launch, no allocation, no state."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dfma, dfrom_f32, dge, dgt, dle, dmax, dmul, dneg, dsqrt, dsub, dto_f32,
)
from core.step_run import StepBody, StepInts
from randstreams.stream import rs_block, rs_stream

comptime MG_FOLD = 256  # the terms an item of a fold takes

comptime MG_DIAGONAL = 0     # the diagonal; left = 1 where it is zero
comptime MG_CLASSICAL = 1    # strong: |a_ij| >= theta max |a_ik|, k not i
comptime MG_SYMMETRIC = 2    # strong: a_ij^2 >= theta^2 |a_ii a_jj|
comptime MG_INFLUENCE = 3    # count = the points that depend on t
comptime MG_DRAW = 4         # a random word a point. a2 the seed's low 32 bits, a3 its high ones, a4 the level
comptime MG_PM_OPEN = 5
comptime MG_PM_PICK = 6
comptime MG_PM_SETTLE = 7
comptime MG_MS_OPEN = 8
comptime MG_MS_NEAR = 9
comptime MG_MS_FAR = 10
comptime MG_MS_SETTLE = 11
comptime MG_CHOSEN = 12      # left = 1 where the state is 1
comptime MG_JOIN_ROOT = 13   # the aggregate of a root and of its neighbours
comptime MG_JOIN_NEAREST = 14  # of the others: that of the neighbour they are tied to most strongly
comptime MG_P_COUNT = 15     # how many entries row t of P has
comptime MG_P_CLASSICAL = 16
comptime MG_P_DIRECT = 17
comptime MG_ROW_SIZE = 18    # the sum of |a_ij| / |a_ii| of a row
comptime MG_WEIGH_JACOBI = 19
comptime MG_WEIGH_L1 = 20
comptime MG_SMOOTH = 21      # the entries of I - omega / rho D^-1 A
comptime MG_SMOOTH_TURNED = 22  # those of I - omega / rho D^-1 A^T
comptime MG_SIZES = 23       # |a_ij| of every entry of a row
comptime MG_UNLIKE = 24      # left = how many entries of row t differ from the transpose's
comptime MG_SUM = 25         # a2 the words, a3 how many, a4 where the sums go
comptime MG_PLACES = 26      # running sums: a2 the words, a3 how many, a4 where each block's start is, a5 where they go
comptime MG_PUT = 27         # word a2 = word a3
comptime MG_MOST = 28        # as MG_SUM, the greatest of float64 words
comptime MG_MEMBER = 29      # left = 1 where the point is in an aggregate
comptime MG_GATHER = 30      # the aggregates of those points one after another, in `p_idx` (`p_ptr` where each stands)
comptime MG_NODES = 31       # P with a one a row: unknown t is node t / a2's. n + 1 items
#: the transpose of a CSR matrix (`TurnAt(q.a0, q.a2, q.a1)`), about a stable sort of its columns (multigrid/setup.mojo)
comptime MG_TURN_OPEN = 32   # of row t's entries: the row, the column and the entry's number
comptime MG_TURN_PTR = 33    # where column t's entries begin among the sorted: one item more than columns
comptime MG_TURN_LINE = 34   # the row of the entry that sorted entry t is
comptime MG_TURN_VALUE = 35  # its value, where the columns were

#: the states of a point
comptime POINT_OPEN = Int32(0)
comptime POINT_CHOSEN = Int32(1)
comptime POINT_OUT = Int32(-1)
comptime POINT_ALONE = Int32(-2)

#: 1e-6: how far an entry may be from the transpose's, as a share of the two diagonal entries, for a symmetric matrix
comptime _ALIKE = UInt64(0x3EB0C6F7A0B5ED8D)


@always_inline
def mg_fold_room(n: Int) -> Int:
    """The words of all levels of a fold of n."""
    return n // (MG_FOLD - 1) + 8


struct MgAt(ImplicitlyCopyable, Movable):
    """The places of a level's arrays, of n points and e entries: int32 words, then float64 ones. The first seven are given."""
    var n: Int
    var e: Int
    var ptr: Int
    var idx: Int
    var val: Int
    var t_ptr: Int
    var t_idx: Int
    var place: Int
    var strong: Int
    var count: Int
    var draw: Int
    var state: Int
    var mark: Int
    var near: Int
    var far: Int
    var seen: Int
    var slot: Int
    var joined: Int
    var p_ptr: Int
    var p_idx: Int
    var p_val: Int
    var made: Int
    var weight: Int
    var left: Int
    var sums: Int
    var ints: Int
    # float64 words
    var theta: Int
    var omega: Int
    var rho: Int
    var diagonal: Int
    var size: Int
    var tally: Int
    var most: Int
    var words: Int

    @always_inline
    def __init__(out self, n: Int, e: Int):
        self.n = n
        self.e = e
        self.ptr = 1  # (word 0 is a zero: where the first block of a running sum begins)
        self.idx = self.ptr + n + 1
        self.val = self.idx + e
        self.t_ptr = self.val + e
        self.t_idx = self.t_ptr + n + 1
        self.place = self.t_idx + e
        self.strong = self.place + e
        self.count = self.strong + e
        self.draw = self.count + n
        self.state = self.draw + n
        self.mark = self.state + n
        self.near = self.mark + n
        self.far = self.near + n
        self.seen = self.far + n
        self.slot = self.seen + n
        self.joined = self.slot + n + 1
        self.p_ptr = self.joined + n
        self.p_idx = self.p_ptr + n + 1
        self.p_val = self.p_idx + e + n
        self.made = self.p_val + e + n
        self.weight = self.made + e
        self.left = self.weight + n
        self.sums = self.left + n
        self.ints = self.sums + mg_fold_room(n)
        self.theta = 0
        self.omega = 1
        self.rho = 2
        self.diagonal = 3
        self.size = self.diagonal + n
        self.tally = self.size + n
        self.most = self.tally + e
        self.words = self.most + mg_fold_room(n)


struct TurnAt(ImplicitlyCopyable, Movable):
    """The int32 words of a rows x cols matrix of e entries and of its transpose: the first three arrays are given. Of a square
    matrix the first six stand where `MgAt` has them, so a level's transpose is made in the level's own words; the rest is the
    sort's room, which a level writes over afterwards."""
    var ptr: Int
    var idx: Int
    var val: Int
    var t_ptr: Int
    var t_idx: Int
    var place: Int
    var line: Int
    var key: Int
    var other_key: Int
    var other: Int
    var tally: Int
    var ints: Int  # without the sort's own words from `tally` on

    @always_inline
    def __init__(out self, rows: Int, cols: Int, e: Int):
        self.ptr = 1
        self.idx = self.ptr + rows + 1
        self.val = self.idx + e
        self.t_ptr = self.val + e
        self.t_idx = self.t_ptr + cols + 1
        self.place = self.t_idx + e
        self.line = self.place + e
        self.key = self.line + e
        self.other_key = self.key + e
        self.other = self.other_key + e
        self.tally = self.other + e
        self.ints = self.tally


@always_inline
def _number[o: MutOrigin, //](i: MutPointer[Int32, o], at: Int) -> D64:
    """The float32 whose bits are word `at`, exactly."""
    return dfrom_f32(bitcast[DType.float32](i[unsafe_offset=at]))


@always_inline
def _bits(x: D64) -> Int32:
    """x rounded to float32, as its bits."""
    return bitcast[DType.int32](dto_f32(x))


@always_inline
def _first[o: MutOrigin, //](at: MgAt, i: MutPointer[Int32, o], side: Int, t: Int) -> Int:
    return Int(i[unsafe_offset=(at.ptr if side == 0 else at.t_ptr) + t])


@always_inline
def _strong_at[o: MutOrigin, //](at: MgAt, i: MutPointer[Int32, o], side: Int, e: Int) -> Int:
    """The other end of entry e of A (side 0: a point the row's depends on) or of A^T (one it influences) where it is strong,
    else -1."""
    if side == 0:
        return Int(i[unsafe_offset=at.idx + e]) if i[unsafe_offset=at.strong + e] != 0 else -1
    var own = Int(i[unsafe_offset=at.place + e])
    return Int(i[unsafe_offset=at.t_idx + e]) if i[unsafe_offset=at.strong + own] != 0 else -1


@always_inline
def _above[o: MutOrigin, //](at: MgAt, i: MutPointer[Int32, o], key: Int, a: Int, b: Int) -> Bool:
    """Whether point a comes before point b: the greater word of `key`, then the greater random word, then the greater index."""
    var ka = i[unsafe_offset=key + a]
    var kb = i[unsafe_offset=key + b]
    if ka != kb:
        return ka > kb
    var ra = i[unsafe_offset=at.draw + a]
    var rb = i[unsafe_offset=at.draw + b]
    if ra != rb:
        return ra > rb
    return a > b


@always_inline
def _found[o: MutOrigin, //](at: MgAt, i: MutPointer[Int32, o], lo: Int, hi: Int, column: Int32) -> Int:
    """The entry of row [lo, hi) in `column`, whose columns ascend; -1: none."""
    var low = lo
    var high = hi
    while low < high:
        var middle = (low + high) // 2
        if i[unsafe_offset=at.idx + middle] < column:
            low = middle + 1
        else:
            high = middle
    return low if low < hi and i[unsafe_offset=at.idx + low] == column else -1


@always_inline
def _coarse_of[o: MutOrigin, //](at: MgAt, i: MutPointer[Int32, o], lo: Int, hi: Int, column: Int32) -> Int:
    """The entry of row [lo, hi) in `column` where that is a coarse point the row depends on; -1: it is not."""
    if i[unsafe_offset=at.state + Int(column)] != POINT_CHOSEN:
        return -1
    var e = _found(at, i, lo, hi, column)
    return e if e >= 0 and i[unsafe_offset=at.strong + e] != 0 else -1


@always_inline
def _classical[oi: MutOrigin, ou: MutOrigin, //](at: MgAt, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou], t: Int, to: Int):
    """Row t, a fine point's, of the classical interpolation, the terms of one sign alone in what a fine neighbour hands on
    (the modified form of the paper above): w_ij = -(a_ij + sum_k a_ik b_kj / d_k) / (a_ii + the weak a_ik + the a_ik whose d_k is
    0), k over the strong fine neighbours, d_k the sum of b_km over i's coarse ones."""
    var lo = Int(i[unsafe_offset=at.ptr + t])
    var hi = Int(i[unsafe_offset=at.ptr + t + 1])
    var below = u[unsafe_offset=at.diagonal + t]
    for e in range(lo, hi):  # the row's entries: the weak ones to the diagonal, the coarse ones' own
        var c = Int(i[unsafe_offset=at.idx + e])
        if c == t:
            continue
        if i[unsafe_offset=at.strong + e] == 0:
            below = dadd(below, _number(i, at.val + e))
        elif i[unsafe_offset=at.state + c] == POINT_CHOSEN:
            u[unsafe_offset=at.tally + e] = _number(i, at.val + e)
    for e in range(lo, hi):  # the strong fine neighbours
        var k = Int(i[unsafe_offset=at.idx + e])
        if k == t or i[unsafe_offset=at.strong + e] == 0 or i[unsafe_offset=at.state + k] == POINT_CHOSEN:
            continue
        var tie = _number(i, at.val + e)
        var own = u[unsafe_offset=at.diagonal + k]
        var from_ = Int(i[unsafe_offset=at.ptr + k])
        var end = Int(i[unsafe_offset=at.ptr + k + 1])
        var ratio = D64_ZERO
        for turn in range(2):  # the sum d_k, then what k hands to each coarse point
            var total = D64_ZERO
            for f in range(from_, end):
                var x = _number(i, at.val + f)
                if (x ^ own) >> 63 == 0:
                    continue
                var there = _coarse_of(at, i, lo, hi, i[unsafe_offset=at.idx + f])
                if there < 0:
                    continue
                if turn == 0:
                    total = dadd(total, x)
                else:
                    u[unsafe_offset=at.tally + there] = dfma(ratio, x, u[unsafe_offset=at.tally + there])
            if turn == 0:
                if deq(total, D64_ZERO):
                    below = dadd(below, tie)
                    break
                ratio = ddiv(tie, total)
    var into = to
    var scale = D64_ZERO
    if not deq(below, D64_ZERO):
        scale = ddiv(D64_ONE, dneg(below))
    for e in range(lo, hi):
        var c = i[unsafe_offset=at.idx + e]
        if i[unsafe_offset=at.strong + e] != 0 and i[unsafe_offset=at.state + Int(c)] == POINT_CHOSEN:
            i[unsafe_offset=at.p_idx + into] = i[unsafe_offset=at.slot + Int(c)]
            i[unsafe_offset=at.p_val + into] = _bits(dmul(u[unsafe_offset=at.tally + e], scale))
            into += 1


@always_inline
def _direct[oi: MutOrigin, ou: MutOrigin, //](at: MgAt, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou], t: Int, to: Int):
    """Row t, a fine point's, of the direct interpolation (Stueben 2001): the negative entries' whole sum shared among the coarse
    ones of them, the positive likewise; those of a sign that no coarse neighbour has are put on the diagonal, so that the weights
    of a row that sums to 0 sum to 1."""
    var lo = Int(i[unsafe_offset=at.ptr + t])
    var hi = Int(i[unsafe_offset=at.ptr + t + 1])
    var under = D64_ZERO
    var over = D64_ZERO
    var under_coarse = D64_ZERO
    var over_coarse = D64_ZERO
    for e in range(lo, hi):
        var c = Int(i[unsafe_offset=at.idx + e])
        if c == t:
            continue
        var x = _number(i, at.val + e)
        var coarse = i[unsafe_offset=at.strong + e] != 0 and i[unsafe_offset=at.state + c] == POINT_CHOSEN
        if x >> 63 != 0:
            under = dadd(under, x)
            if coarse:
                under_coarse = dadd(under_coarse, x)
        else:
            over = dadd(over, x)
            if coarse:
                over_coarse = dadd(over_coarse, x)
    var below = u[unsafe_offset=at.diagonal + t]
    var of_under = D64_ZERO
    var of_over = D64_ZERO
    if not deq(under_coarse, D64_ZERO):
        of_under = ddiv(under, under_coarse)
    else:
        below = dadd(below, under)
    if not deq(over_coarse, D64_ZERO):
        of_over = ddiv(over, over_coarse)
    else:
        below = dadd(below, over)
    var scale = D64_ZERO
    if not deq(below, D64_ZERO):
        scale = ddiv(D64_ONE, dneg(below))
    var into = to
    for e in range(lo, hi):
        var c = i[unsafe_offset=at.idx + e]
        if i[unsafe_offset=at.strong + e] != 0 and i[unsafe_offset=at.state + Int(c)] == POINT_CHOSEN:
            var x = _number(i, at.val + e)
            i[unsafe_offset=at.p_idx + into] = i[unsafe_offset=at.slot + Int(c)]
            i[unsafe_offset=at.p_val + into] = _bits(dmul(dmul(of_under if x >> 63 != 0 else of_over, x), scale))
            into += 1


@always_inline
def _unlike[oi: MutOrigin, ou: MutOrigin, //](at: MgAt, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou], t: Int) -> Int32:
    """How many places of row t hold a number away from the transpose's, a place that is not stored holding 0."""
    var x = Int(i[unsafe_offset=at.ptr + t])
    var x_end = Int(i[unsafe_offset=at.ptr + t + 1])
    var y = Int(i[unsafe_offset=at.t_ptr + t])
    var y_end = Int(i[unsafe_offset=at.t_ptr + t + 1])
    var found = Int32(0)
    while x < x_end or y < y_end:
        var cx = Int(i[unsafe_offset=at.idx + x]) if x < x_end else at.n
        var cy = Int(i[unsafe_offset=at.t_idx + y]) if y < y_end else at.n
        var c = min(cx, cy)
        var off = D64_ZERO
        if cx == c:
            off = _number(i, at.val + x)
            x += 1
        if cy == c:
            off = dsub(off, _number(i, at.val + Int(i[unsafe_offset=at.place + y])))
            y += 1
        var scale = dadd(dabs(u[unsafe_offset=at.diagonal + t]), dabs(u[unsafe_offset=at.diagonal + c]))
        if dgt(dabs(off), dmul(_ALIKE, scale)):
            found += 1
    return found


struct MgBody(StepBody):
    """The steps over one level's arrays (`MgAt(q.a0, q.a1)`)."""

    @staticmethod
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        var at = MgAt(q.a0, q.a1)
        comptime if STEP == MG_SUM:
            var total = Int32(0)
            for k in range(t * MG_FOLD, min((t + 1) * MG_FOLD, q.a3)):
                total += i[unsafe_offset=q.a2 + k]
            i[unsafe_offset=q.a4 + t] = total
        elif STEP == MG_PLACES:
            var here = i[unsafe_offset=q.a4 + t]
            for k in range(t * MG_FOLD, min((t + 1) * MG_FOLD, q.a3)):
                var step = i[unsafe_offset=q.a2 + k]
                i[unsafe_offset=q.a5 + k] = here
                here += step
        elif STEP == MG_PUT:
            i[unsafe_offset=q.a2] = i[unsafe_offset=q.a3]
        elif STEP == MG_MOST:
            var top = D64_ZERO
            for k in range(t * MG_FOLD, min((t + 1) * MG_FOLD, q.a3)):
                top = dmax(top, u[unsafe_offset=q.a2 + k])
            u[unsafe_offset=q.a4 + t] = top
        elif STEP == MG_DRAW:
            var seed = (UInt64(q.a3) << 32) | UInt64(q.a2)
            var words = rs_block(rs_stream(seed, (UInt64(6) << 32) | UInt64(q.a4)), UInt64(t))  # (6: this draw's purpose)
            i[unsafe_offset=at.draw + t] = bitcast[DType.int32](words[0] >> 1)
        elif STEP == MG_PM_OPEN:
            # (a point no other depends on cannot serve one: fine from the start, as in the paper)
            i[unsafe_offset=at.state + t] = POINT_OPEN if i[unsafe_offset=at.count + t] > 0 else POINT_OUT
        elif STEP == MG_CHOSEN:
            i[unsafe_offset=at.left + t] = Int32(1) if i[unsafe_offset=at.state + t] == POINT_CHOSEN else Int32(0)
        elif STEP == MG_MEMBER:
            i[unsafe_offset=at.left + t] = Int32(1) if i[unsafe_offset=at.joined + t] >= 0 else Int32(0)
        elif STEP == MG_GATHER:
            if i[unsafe_offset=at.joined + t] >= 0:
                i[unsafe_offset=at.p_idx + Int(i[unsafe_offset=at.p_ptr + t])] = i[unsafe_offset=at.joined + t]
        elif STEP == MG_NODES:
            i[unsafe_offset=at.p_ptr + t] = Int32(t)
            if t < at.n:
                i[unsafe_offset=at.p_idx + t] = Int32(t // q.a2)
                i[unsafe_offset=at.p_val + t] = _bits(D64_ONE)
        elif STEP == MG_TURN_OPEN:
            var turn = TurnAt(q.a0, q.a2, q.a1)
            for e in range(Int(i[unsafe_offset=turn.ptr + t]), Int(i[unsafe_offset=turn.ptr + t + 1])):
                i[unsafe_offset=turn.line + e] = Int32(t)
                i[unsafe_offset=turn.key + e] = i[unsafe_offset=turn.idx + e]
                i[unsafe_offset=turn.place + e] = Int32(e)
        elif STEP == MG_TURN_PTR:
            var turn = TurnAt(q.a0, q.a2, q.a1)
            var low = 0
            var high = q.a1
            while low < high:  # the first sorted entry of column t or of a later one
                var middle = (low + high) // 2
                if Int(i[unsafe_offset=turn.key + middle]) < t:
                    low = middle + 1
                else:
                    high = middle
            i[unsafe_offset=turn.t_ptr + t] = Int32(low)
        elif STEP == MG_TURN_LINE:
            var turn = TurnAt(q.a0, q.a2, q.a1)
            i[unsafe_offset=turn.t_idx + t] = i[unsafe_offset=turn.line + Int(i[unsafe_offset=turn.place + t])]
        elif STEP == MG_TURN_VALUE:
            var turn = TurnAt(q.a0, q.a2, q.a1)
            i[unsafe_offset=turn.key + t] = i[unsafe_offset=turn.val + Int(i[unsafe_offset=turn.place + t])]
        elif STEP == MG_MS_SETTLE:
            var left = Int32(0)
            if i[unsafe_offset=at.state + t] == POINT_OPEN:
                if Int(i[unsafe_offset=at.far + t]) == t:
                    i[unsafe_offset=at.state + t] = POINT_CHOSEN
                elif i[unsafe_offset=at.seen + t] == POINT_CHOSEN:
                    i[unsafe_offset=at.state + t] = POINT_OUT
                else:
                    left = Int32(1)
            i[unsafe_offset=at.left + t] = left
        else:
            var lo = Int(i[unsafe_offset=at.ptr + t])
            var hi = Int(i[unsafe_offset=at.ptr + t + 1])
            comptime if STEP == MG_DIAGONAL:
                var own = D64_ZERO
                for e in range(lo, hi):
                    if Int(i[unsafe_offset=at.idx + e]) == t:
                        own = _number(i, at.val + e)
                u[unsafe_offset=at.diagonal + t] = own
                i[unsafe_offset=at.left + t] = Int32(1) if deq(own, D64_ZERO) else Int32(0)
            elif STEP == MG_CLASSICAL:
                var top = D64_ZERO
                for e in range(lo, hi):
                    if Int(i[unsafe_offset=at.idx + e]) != t:
                        top = dmax(top, dabs(_number(i, at.val + e)))
                var bound = dmul(u[unsafe_offset=at.theta], top)
                for e in range(lo, hi):
                    var x = dabs(_number(i, at.val + e))
                    var strong = Int(i[unsafe_offset=at.idx + e]) != t and dgt(x, D64_ZERO) and dge(x, bound)
                    i[unsafe_offset=at.strong + e] = Int32(1) if strong else Int32(0)
            elif STEP == MG_SYMMETRIC:
                var bound = dmul(dmul(u[unsafe_offset=at.theta], u[unsafe_offset=at.theta]), dabs(u[unsafe_offset=at.diagonal + t]))
                for e in range(lo, hi):
                    var c = Int(i[unsafe_offset=at.idx + e])
                    var x = _number(i, at.val + e)
                    var strong = c != t and dgt(dabs(x), D64_ZERO) and dge(
                        dmul(x, x), dmul(bound, dabs(u[unsafe_offset=at.diagonal + c])))
                    i[unsafe_offset=at.strong + e] = Int32(1) if strong else Int32(0)
            elif STEP == MG_INFLUENCE:
                var count = Int32(0)
                for e in range(_first(at, i, 1, t), _first(at, i, 1, t + 1)):
                    if _strong_at(at, i, 1, e) >= 0:
                        count += 1
                i[unsafe_offset=at.count + t] = count
            elif STEP == MG_PM_PICK:
                var taken = i[unsafe_offset=at.state + t] == POINT_OPEN
                for side in range(2):
                    if not taken:
                        break
                    for e in range(_first(at, i, side, t), _first(at, i, side, t + 1)):
                        var c = _strong_at(at, i, side, e)
                        if c >= 0 and i[unsafe_offset=at.state + c] == POINT_OPEN and _above(at, i, at.count, c, t):
                            taken = False
                            break
                i[unsafe_offset=at.mark + t] = Int32(1) if taken else Int32(0)
            elif STEP == MG_PM_SETTLE:
                var left = Int32(0)
                if i[unsafe_offset=at.state + t] == POINT_OPEN:
                    if i[unsafe_offset=at.mark + t] != 0:
                        i[unsafe_offset=at.state + t] = POINT_CHOSEN
                    else:
                        left = Int32(1)
                        for e in range(lo, hi):
                            var c = _strong_at(at, i, 0, e)
                            if c >= 0 and i[unsafe_offset=at.mark + c] != 0:
                                i[unsafe_offset=at.state + t] = POINT_OUT
                                left = Int32(0)
                                break
                i[unsafe_offset=at.left + t] = left
            elif STEP == MG_MS_OPEN:
                var state = POINT_ALONE
                for side in range(2):
                    for e in range(_first(at, i, side, t), _first(at, i, side, t + 1)):
                        if _strong_at(at, i, side, e) >= 0:
                            state = POINT_OPEN
                            break
                i[unsafe_offset=at.state + t] = state
            elif STEP == MG_MS_NEAR or STEP == MG_MS_FAR:
                var best = t
                comptime if STEP == MG_MS_FAR:
                    best = Int(i[unsafe_offset=at.near + t])
                for side in range(2):
                    for e in range(_first(at, i, side, t), _first(at, i, side, t + 1)):
                        var c = _strong_at(at, i, side, e)
                        if c < 0:
                            continue
                        comptime if STEP == MG_MS_FAR:
                            c = Int(i[unsafe_offset=at.near + c])
                        if _above(at, i, at.state, c, best):
                            best = c
                comptime if STEP == MG_MS_FAR:
                    i[unsafe_offset=at.far + t] = Int32(best)
                    i[unsafe_offset=at.seen + t] = i[unsafe_offset=at.state + best]
                else:
                    i[unsafe_offset=at.near + t] = Int32(best)
            elif STEP == MG_JOIN_ROOT:
                # (`near` from here on: the aggregate, -1 where there is none yet, -2 of a point alone)
                var mine = Int32(-1)
                if i[unsafe_offset=at.state + t] == POINT_ALONE:
                    mine = Int32(-2)
                elif i[unsafe_offset=at.state + t] == POINT_CHOSEN:
                    mine = i[unsafe_offset=at.slot + t]
                else:
                    for side in range(2):
                        for e in range(_first(at, i, side, t), _first(at, i, side, t + 1)):
                            var c = _strong_at(at, i, side, e)
                            if c >= 0 and i[unsafe_offset=at.state + c] == POINT_CHOSEN:
                                mine = i[unsafe_offset=at.slot + c]
                i[unsafe_offset=at.near + t] = mine
            elif STEP == MG_JOIN_NEAREST:
                var mine = i[unsafe_offset=at.near + t]
                if mine == Int32(-1):
                    var top = D64_ZERO
                    for side in range(2):
                        for e in range(_first(at, i, side, t), _first(at, i, side, t + 1)):
                            var c = _strong_at(at, i, side, e)
                            if c < 0 or i[unsafe_offset=at.near + c] < 0:
                                continue
                            var own = e if side == 0 else Int(i[unsafe_offset=at.place + e])
                            var x = dabs(_number(i, at.val + own))
                            # (of equal ties the first met, the lowest index of the row)
                            if mine == Int32(-1) or dgt(x, top):
                                top = x
                                mine = i[unsafe_offset=at.near + c]
                i[unsafe_offset=at.joined + t] = mine
            elif STEP == MG_P_COUNT:
                var count = Int32(0)
                if i[unsafe_offset=at.state + t] == POINT_CHOSEN:
                    count = Int32(1)
                else:
                    for e in range(lo, hi):
                        var c = _strong_at(at, i, 0, e)
                        if c >= 0 and i[unsafe_offset=at.state + c] == POINT_CHOSEN:
                            count += 1
                i[unsafe_offset=at.left + t] = count
            elif STEP == MG_P_CLASSICAL or STEP == MG_P_DIRECT:
                var to = Int(i[unsafe_offset=at.p_ptr + t])
                if i[unsafe_offset=at.state + t] == POINT_CHOSEN:
                    i[unsafe_offset=at.p_idx + to] = i[unsafe_offset=at.slot + t]
                    i[unsafe_offset=at.p_val + to] = _bits(D64_ONE)
                elif Int(i[unsafe_offset=at.p_ptr + t + 1]) > to:
                    comptime if STEP == MG_P_CLASSICAL:
                        _classical(at, i, u, t, to)
                    else:
                        _direct(at, i, u, t, to)
            elif STEP == MG_ROW_SIZE or STEP == MG_WEIGH_L1:
                var total = D64_ZERO
                for e in range(lo, hi):
                    total = dadd(total, dabs(_number(i, at.val + e)))
                var own = u[unsafe_offset=at.diagonal + t]
                var fine = not deq(own, D64_ZERO)
                comptime if STEP == MG_ROW_SIZE:
                    u[unsafe_offset=at.size + t] = ddiv(total, dabs(own)) if fine else D64_ZERO
                else:
                    # (the diagonal's sign: a matrix of negative diagonal is relaxed the same way)
                    var weight = ddiv(D64_ONE, total) if fine else D64_ZERO
                    i[unsafe_offset=at.weight + t] = _bits(dneg(weight) if own >> 63 != 0 else weight)
            elif STEP == MG_WEIGH_JACOBI:
                var own = u[unsafe_offset=at.diagonal + t]
                i[unsafe_offset=at.weight + t] = _bits(D64_ZERO if deq(own, D64_ZERO) else ddiv(D64_ONE, own))
            elif STEP == MG_SMOOTH or STEP == MG_SMOOTH_TURNED:
                var own = u[unsafe_offset=at.diagonal + t]
                var rho = u[unsafe_offset=at.rho]
                var scale = D64_ZERO
                if not (deq(own, D64_ZERO) or deq(rho, D64_ZERO)):
                    scale = ddiv(ddiv(u[unsafe_offset=at.omega], rho), own)
                var side = 0
                comptime if STEP == MG_SMOOTH_TURNED:
                    side = 1
                for e in range(_first(at, i, side, t), _first(at, i, side, t + 1)):
                    var from_ = e if side == 0 else Int(i[unsafe_offset=at.place + e])
                    var c = Int(i[unsafe_offset=(at.idx if side == 0 else at.t_idx) + e])
                    var x = dmul(scale, _number(i, at.val + from_))
                    i[unsafe_offset=at.made + e] = _bits(dsub(D64_ONE, x) if c == t else dneg(x))
            elif STEP == MG_SIZES:
                for e in range(lo, hi):
                    i[unsafe_offset=at.made + e] = i[unsafe_offset=at.val + e] & Int32(0x7FFFFFFF)
            else:
                comptime assert STEP == MG_UNLIKE, "multigrid/setup_cells.mojo: a step"
                i[unsafe_offset=at.left + t] = _unlike(at, i, u, t)


# ---------------------------------------------------------------- the tentative prolongator

comptime QR_FACTOR = 0  # item t: an aggregate's B = Q R
comptime QR_ENTRIES = 1  # item t: an unknown's row of T
comptime QR_ROWS = 2  # item t: where that row begins, k entries an unknown of an aggregate. One item more than unknowns

#: a column of B that the columns before it leave less than this share of is one of them (2^-33)
comptime _DEPENDENT = UInt64(0x3DE0000000000000)


struct QrAt(ImplicitlyCopyable, Movable):
    """Of `nodes` nodes of `block` unknowns, `m` of them in `coarse` aggregates, and k columns of B. The first four arrays are
    given."""
    var first: Int  # where each aggregate's nodes begin
    var node: Int
    var joined: Int
    var before: Int  # how many of the nodes before each are in an aggregate, and of all
    var t_ptr: Int
    var t_idx: Int
    var t_val: Int
    var ints: Int
    var b: Int
    var q: Int
    var r: Int
    var words: Int

    @always_inline
    def __init__(out self, coarse: Int, m: Int, nodes: Int, block: Int, k: Int):
        self.first = 0
        self.node = coarse + 1
        self.joined = self.node + m
        self.before = self.joined + nodes
        self.t_ptr = self.before + nodes + 1
        self.t_idx = self.t_ptr + nodes * block + 1
        self.t_val = self.t_idx + m * block * k
        self.ints = self.t_val + m * block * k
        self.b = 0
        self.q = nodes * block * k
        self.r = 2 * self.q
        self.words = self.r + coarse * k * k


struct QrBody(StepBody):
    """The steps over `QrAt(q.a0 .. q.a4)`: B by rows of k float64 words, Q beside it, R an aggregate."""

    @staticmethod
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        var at = QrAt(q.a0, q.a1, q.a2, q.a3, q.a4)
        var block = q.a3
        var k = q.a4
        comptime if STEP == QR_FACTOR:
            var lo = Int(i[unsafe_offset=at.first + t])
            var hi = Int(i[unsafe_offset=at.first + t + 1])
            var count = (hi - lo) * block
            var r = at.r + t * k * k
            for w in range(k * k):
                u[unsafe_offset=r + w] = D64_ZERO
            for c in range(k):
                var whole = D64_ZERO
                for s in range(count):  # the column as it is given
                    var row = (Int(i[unsafe_offset=at.node + lo + s // block]) * block + s % block) * k
                    var x = u[unsafe_offset=at.b + row + c]
                    u[unsafe_offset=at.q + row + c] = x
                    whole = dfma(x, x, whole)
                for p in range(2 * c):  # less its part along each column before it, twice
                    var other = p % c
                    var along = D64_ZERO
                    for s in range(count):
                        var row = (Int(i[unsafe_offset=at.node + lo + s // block]) * block + s % block) * k
                        along = dfma(u[unsafe_offset=at.q + row + other], u[unsafe_offset=at.q + row + c], along)
                    u[unsafe_offset=r + other * k + c] = dadd(u[unsafe_offset=r + other * k + c], along)
                    for s in range(count):
                        var row = (Int(i[unsafe_offset=at.node + lo + s // block]) * block + s % block) * k
                        u[unsafe_offset=at.q + row + c] = dfma(dneg(along), u[unsafe_offset=at.q + row + other],
                                                              u[unsafe_offset=at.q + row + c])
                var rest = D64_ZERO
                for s in range(count):
                    var row = (Int(i[unsafe_offset=at.node + lo + s // block]) * block + s % block) * k
                    rest = dfma(u[unsafe_offset=at.q + row + c], u[unsafe_offset=at.q + row + c], rest)
                var length = dsqrt(rest)
                var scale = D64_ZERO
                if not dle(length, dmul(_DEPENDENT, dsqrt(whole))):
                    scale = ddiv(D64_ONE, length)
                    u[unsafe_offset=r + c * k + c] = length
                for s in range(count):
                    var row = (Int(i[unsafe_offset=at.node + lo + s // block]) * block + s % block) * k
                    u[unsafe_offset=at.q + row + c] = dmul(u[unsafe_offset=at.q + row + c], scale)
        elif STEP == QR_ROWS:
            var node = t // block
            var unknowns = Int(i[unsafe_offset=at.before + node]) * block
            if node < q.a2 and i[unsafe_offset=at.joined + node] >= 0:
                unknowns += t % block
            i[unsafe_offset=at.t_ptr + t] = Int32(unknowns * k)
        else:
            comptime assert STEP == QR_ENTRIES, "multigrid/setup_cells.mojo: a step of the tentative prolongator"
            var mine = Int(i[unsafe_offset=at.joined + t // block])
            if mine >= 0:
                var to = Int(i[unsafe_offset=at.t_ptr + t])
                for c in range(k):
                    i[unsafe_offset=at.t_idx + to + c] = Int32(mine * k + c)
                    i[unsafe_offset=at.t_val + to + c] = _bits(u[unsafe_offset=at.q + t * k + c])
