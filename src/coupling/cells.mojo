# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CELLS OF A COUPLED INTEGRATION: one item each (stiff/column.mojo `StiffCell`), the one body of both columns. B members stand one behind
another; of each the reads of both participants stand together, M numbers.

THE ITERATION OF A WINDOW (docs/families/coupling.md THE ACCELERATION) keeps of each member, in 64-bit words, a block of BLOCK numbers (the G_*, C_* ..
below), and in float32 two flags: its state (0 open, 1 settled, 2 not finite) and its passes.

ARITHMETIC: vectors float32 by core/pinned_scalar.mojo; every sum float64 words in ascending order, rounded once. A dot product is cut in runs of
DOT_RUN by its length alone. No launch, no allocation, no state."""
from core.d64_words import (
    D64, D64_INF, D64_ONE, D64_ZERO, dadd, ddiv, dfrom_f32, dgt, dle, dlt, dmax, dmul, dsub, dto_f32,
)
from core.pinned_scalar import pk_a, pk_fma, pk_s
from coupling.words import ACCEL_AITKEN, ACCEL_IQN, MOST_HISTORY
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell
from usermodel.eval import um_ref

comptime DOT_RUN = 1024

comptime _H = MOST_HISTORY
comptime G_AT = 0  # the products of the kept differences, by slots, the fields weighed by this pass' sizes
comptime P_AT = _H * _H  # those of each field alone, kept from pass to pass
comptime C_AT = P_AT + 2 * _H * _H  # the coefficients, by slot
comptime FACTOR_AT = C_AT + _H  # the relaxation
comptime SECANT_AT = FACTOR_AT + 1  # 1: the next iterate is the secant's, 0: the relaxed one
comptime SOLVE_AT = SECANT_AT + 1  # room for the elimination, _H rows of _H + 1
comptime BLOCK = SOLVE_AT + _H * (_H + 1)


@always_inline
def dot_runs(n: Int) -> Int:
    return (n + DOT_RUN - 1) // DOT_RUN


# ---------------------------------------------------------------- a participant's inputs


@always_inline
def _between(start: Float32, end: Float32, f: Float32) -> Float32:
    """The line from start (f 0) to end (f 1), exact at both."""
    if f == Float32(0):
        return start
    if f == Float32(1):
        return end
    return pk_fma(f, pk_s(end, start), start)


struct LoadSubstep(StiffCell):
    """The inputs of a substep's program before args (coupling/record.mojo) into evaluation v's first words, i0 an evaluation: the time s0, the
    length s1, the state b (n numbers), what is read at the substep's two ends, i1 numbers from place i3 on of the i2 a member has: on the line
    from c to d at s2 and at s3."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var wide = 2 + g.n + 2 * g.i1
        var v = u // wide
        var i = u - v * wide
        var x: Float32
        if i == 0:
            x = g.s0
        elif i == 1:
            x = g.s1
        elif i < 2 + g.n:
            x = b[unsafe_offset=v * g.n + i - 2]
        else:
            var j = i - 2 - g.n
            var at_end = j >= g.i1
            var at = v * g.i2 + g.i3 + (j - g.i1 if at_end else j)
            x = _between(c[unsafe_offset=at], d[unsafe_offset=at], g.s3 if at_end else g.s2)
        a[unsafe_offset=v * g.i0 + i] = x


struct PartMoved[ADD: Bool](StiffCell):
    """n numbers of every member: of b, from place i3 of the i2 a member has, to place i1 of the i0 a member has in a (ADD: added to it)."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        var i = u - v * g.n
        var to = v * g.i0 + g.i1 + i
        var x = b[unsafe_offset=v * g.i2 + g.i3 + i]
        comptime if Self.ADD:
            a[unsafe_offset=to] = pk_a(a[unsafe_offset=to], x)
        else:
            a[unsafe_offset=to] = x


struct RowProduct[ADD: Bool](StiffCell):
    """A matrix of n rows (p their offsets, q the columns, c the values) times numbers i3 .. of the i2 a member has in b, to place i1 of the i0 it has
    in a (ADD: added to it)."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        var r = u - v * g.n
        var to = v * g.i0 + g.i1 + r
        var x = v * g.i2 + g.i3
        var acc = D64_ZERO
        comptime if Self.ADD:
            acc = dfrom_f32(a[unsafe_offset=to])
        for k in range(Int(p[unsafe_offset=r]), Int(p[unsafe_offset=r + 1])):
            acc = dadd(acc, dmul(dfrom_f32(c[unsafe_offset=k]), dfrom_f32(b[unsafe_offset=x + Int(q[unsafe_offset=k])])))
        a[unsafe_offset=to] = dto_f32(acc)


# ---------------------------------------------------------------- a participant backward


struct ReadsPulled(StiffCell):
    """What a pullback (b its evaluations, i0 words each; d its plan, i1 its answer) gives the n reads at a substep's two ends, numbers i4 .. and
    i4 + n .. of its answer, to the reads at the window's two ends that those were made of (`LoadSubstep`): a gains the start's, e the end's, at
    place i3 of the i2 a member has."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        var i = u - v * g.n
        var found = um_ref(d, b.unsafe_offset(v * g.i0), g.i1)
        var early = found[unsafe_offset=g.i4 + i]
        var late = found[unsafe_offset=g.i4 + g.n + i]
        var at = v * g.i2 + g.i3 + i
        var one = Float32(1)
        a[unsafe_offset=at] = pk_fma(pk_s(one, g.s2), early, pk_fma(pk_s(one, g.s3), late, a[unsafe_offset=at]))
        e[unsafe_offset=at] = pk_fma(g.s2, early, pk_fma(g.s3, late, e[unsafe_offset=at]))


struct StoredPulled(StiffCell):
    """Entry u of a transfer, in row p[u] and column q[u], gains the sum over the i4 members, ascending, of b's number in that row (place i1 of i0) times
    c's in that column (i2 a member)."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = Int(p[unsafe_offset=u])
        var at = Int(q[unsafe_offset=u])
        var acc = dfrom_f32(a[unsafe_offset=u])
        for v in range(g.i4):
            acc = dadd(acc, dmul(dfrom_f32(b[unsafe_offset=v * g.i0 + g.i1 + row]), dfrom_f32(c[unsafe_offset=v * g.i2 + at])))
        a[unsafe_offset=u] = dto_f32(acc)


struct ColumnAdded(StiffCell):
    """a gains number i1 of the i0 that each of its numbers has in b: one time of numbers whose times stand together."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = pk_a(a[unsafe_offset=u], b[unsafe_offset=u * g.i0 + g.i1])


struct MembersAdded(StiffCell):
    """Number u of a gains the sum over the i0 members, ascending, of their number u in b, n a member."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var acc = dfrom_f32(a[unsafe_offset=u])
        for v in range(g.i0):
            acc = dadd(acc, dfrom_f32(b[unsafe_offset=v * g.n + u]))
        a[unsafe_offset=u] = dto_f32(acc)


# ---------------------------------------------------------------- the iteration of a window


struct Differences(StiffCell):
    """Of unknown i = u mod n of member v (the first n of the i0 numbers it has): the residual r = f - e, f what the pass answered, e what it was
    given. With i1 the differences from the last pass' (a its residual, b its answer) go to c and d. a and b are this pass' from here on."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        var at = v * g.i0 + u - v * g.n
        var answered = f[unsafe_offset=at]
        var r = pk_s(answered, e[unsafe_offset=at])
        if g.i1 != 0:
            c[unsafe_offset=at] = pk_s(r, a[unsafe_offset=at])
            d[unsafe_offset=at] = pk_s(answered, b[unsafe_offset=at])
        a[unsafe_offset=at] = r
        b[unsafe_offset=at] = answered


struct DotPart(StiffCell):
    """One run of one dot product: of member v, field f (its unknowns 0 .. i3 - 1, or i3 .. i4 - 1) and pair k, item ((v i5 + f) P + k) n + run, P = 2 i1
    + 2, into w. Pairs, with a the kept differences of residuals, i6 numbers a slot, b the residual and c the pass' answer: k < i1, difference i2
    times difference k; then difference k - i1 times the residual; then the residual's own square, and the answer's. i0 numbers a member."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var pairs = 2 * g.i1 + 2
        var rest = u // g.n
        var part = u - rest * g.n
        var k = rest % pairs
        rest = rest // pairs
        var field = rest % g.i5
        var at = (rest // g.i5) * g.i0
        var first = (0 if field == 0 else g.i3) + part * DOT_RUN
        var last = min(first + DOT_RUN, g.i3 if field == 0 else g.i4)
        var acc = D64_ZERO
        for i in range(first, last):
            var x: Float32
            var y: Float32
            if k < g.i1:
                x = a[unsafe_offset=g.i2 * g.i6 + at + i]
                y = a[unsafe_offset=k * g.i6 + at + i]
            elif k < 2 * g.i1:
                x = a[unsafe_offset=(k - g.i1) * g.i6 + at + i]
                y = b[unsafe_offset=at + i]
            elif k == 2 * g.i1:
                x = b[unsafe_offset=at + i]
                y = x
            else:
                x = c[unsafe_offset=at + i]
                y = x
            acc = dadd(acc, dmul(dfrom_f32(x), dfrom_f32(y)))
        w[unsafe_offset=u] = acc


@always_inline
def _dot(w: DPtr, g: StiffArgs, v: Int, field: Int, k: Int) -> D64:
    """A dot product of `DotPart`, its n runs added ascending; i0 slots, i2 fields."""
    var at = ((v * g.i2 + field) * (2 * g.i0 + 2) + k) * g.n
    var acc = D64_ZERO
    for part in range(g.n):
        acc = dadd(acc, w[unsafe_offset=at + part])
    return acc


@always_inline
def _secant(block: DPtr, have: Int, newest: Int, limit: D64):
    """The coefficients of the least-squares problem of `have` kept differences, from their products (G_AT) and the right sides, which stand in
    C_AT: elimination in the order from the newest slot back; a difference whose part outside those before it is at most `limit` of its length is
    left out."""
    var least = dmul(limit, limit)  # (the products are squares)
    var room = block.unsafe_offset(SOLVE_AT)
    var wide = _H + 1
    for i in range(have):
        var si = (newest - i + have) % have  # (the slots are a ring of `have`, or the newest is the last)
        for j in range(have):
            room[unsafe_offset=i * wide + j] = block[unsafe_offset=G_AT + si * _H + (newest - j + have) % have]
        room[unsafe_offset=i * wide + _H] = block[unsafe_offset=C_AT + si]
    for j in range(have):
        var own = block[unsafe_offset=G_AT + ((newest - j + have) % have) * (_H + 1)]
        var pivot = room[unsafe_offset=j * wide + j]
        if not dgt(pivot, dmul(least, own)):
            room[unsafe_offset=j * wide + j] = D64_ZERO
            continue
        for i in range(j + 1, have):
            var l = ddiv(room[unsafe_offset=i * wide + j], pivot)
            for k in range(j + 1, have):
                room[unsafe_offset=i * wide + k] = dsub(room[unsafe_offset=i * wide + k], dmul(l, room[unsafe_offset=j * wide + k]))
            room[unsafe_offset=i * wide + _H] = dsub(room[unsafe_offset=i * wide + _H], dmul(l, room[unsafe_offset=j * wide + _H]))
    for back in range(have):
        var j = have - 1 - back
        var pivot = room[unsafe_offset=j * wide + j]
        var c = D64_ZERO
        if dgt(pivot, D64_ZERO):
            c = room[unsafe_offset=j * wide + _H]
            for k in range(j + 1, have):
                c = dsub(c, dmul(room[unsafe_offset=j * wide + k], room[unsafe_offset=k * wide + _H]))
            c = ddiv(c, pivot)
        room[unsafe_offset=j * wide + _H] = c
    for i in range(have):
        block[unsafe_offset=C_AT + (newest - i + have) % have] = room[unsafe_offset=i * wide + _H]


struct Settle(StiffCell):
    """Member u's verdict on a pass and how its next iterate is made: a its two flags, w the dot products (n runs, i0 slots kept, the newest i1, i2
    fields) and from word i3 on the members' blocks; i4 the pass, i5 the acceleration; s0 rtol, s1 atol, s2 the relaxation, s3 the secant's limit. A
    field f of residual r and answer h has settled where |r| <= max(s1, s0 |h|), and in the products it counts in units of its size NOW, the larger of
    |r| and |h|: a displacement that is 0 in a window's first pass would for ever count in its own units beside a temperature."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        if a[unsafe_offset=2 * u] != Float32(0):
            return
        a[unsafe_offset=2 * u + 1] = pk_a(a[unsafe_offset=2 * u + 1], Float32(1))
        var block = w.unsafe_offset(g.i3 + u * BLOCK)
        var have = g.i0
        var rtol = dfrom_f32(g.s0)
        var atol = dfrom_f32(g.s1)
        var settled = True
        var finite = True
        var weights = Array[UInt64, 2](fill=D64_ONE)  # (an array: a field is chosen at run time; src/sequence/README.md)
        for field in range(g.i2):
            var r = _dot(w, g, u, field, 2 * have)
            var h = _dot(w, g, u, field, 2 * have + 1)
            finite = finite and dlt(r, D64_INF) and dlt(h, D64_INF)
            settled = settled and dle(r, dmax(dmul(atol, atol), dmul(dmul(rtol, rtol), h)))
            var size = dmax(r, h)
            if dgt(size, D64_ZERO):
                weights[field] = ddiv(D64_ONE, size)
        if not finite:
            a[unsafe_offset=2 * u] = Float32(2)
            return
        if settled:
            a[unsafe_offset=2 * u] = Float32(1)
            return
        if g.i4 == 0:
            block[unsafe_offset=FACTOR_AT] = dfrom_f32(g.s2)
            block[unsafe_offset=SECANT_AT] = D64_ZERO
            return
        if have == 0:
            return
        for k in range(have):
            var right = D64_ZERO
            for field in range(g.i2):
                var own = P_AT + field * _H * _H
                var product = _dot(w, g, u, field, k)
                block[unsafe_offset=own + g.i1 * _H + k] = product
                block[unsafe_offset=own + k * _H + g.i1] = product
                right = dadd(right, dmul(weights[field], _dot(w, g, u, field, have + k)))
            block[unsafe_offset=C_AT + k] = right
        for i in range(have):
            for k in range(have):
                var product = D64_ZERO
                for field in range(g.i2):
                    product = dadd(product, dmul(weights[field], block[unsafe_offset=P_AT + (field * _H + i) * _H + k]))
                block[unsafe_offset=G_AT + i * _H + k] = product
        if g.i5 == ACCEL_AITKEN:
            var square = block[unsafe_offset=G_AT]
            if dgt(square, D64_ZERO):
                var share = ddiv(block[unsafe_offset=C_AT], square)
                block[unsafe_offset=FACTOR_AT] = dmul(block[unsafe_offset=FACTOR_AT], dsub(D64_ONE, share))
        elif g.i5 == ACCEL_IQN:
            _secant(block, have, g.i1, dfrom_f32(g.s3))
            block[unsafe_offset=SECANT_AT] = D64_ONE


struct NextIterate(StiffCell):
    """Unknown i = u mod n of member v, where the member is open (e its flags): a, the iterate, becomes b - the sum over the i1 slots of its coefficient
    times c's difference of answers, i2 numbers a slot; or a + its relaxation times the residual d. i0 numbers a member; w its block, from word i3."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        if e[unsafe_offset=2 * v] != Float32(0):
            return
        var at = v * g.i0 + u - v * g.n
        var block = w.unsafe_offset(g.i3 + v * BLOCK)
        var x: D64
        if dgt(block[unsafe_offset=SECANT_AT], D64_ZERO):
            x = dfrom_f32(b[unsafe_offset=at])
            for k in range(g.i1):
                x = dsub(x, dmul(block[unsafe_offset=C_AT + k], dfrom_f32(c[unsafe_offset=k * g.i2 + at])))
        else:
            x = dadd(dfrom_f32(a[unsafe_offset=at]), dmul(block[unsafe_offset=FACTOR_AT], dfrom_f32(d[unsafe_offset=at])))
        a[unsafe_offset=at] = dto_f32(x)


struct OpenCounted(StiffCell):
    """How many of the members DOT_RUN u .. (of n) are open: b the flags."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var found = 0
        for v in range(u * DOT_RUN, min((u + 1) * DOT_RUN, g.n)):
            if b[unsafe_offset=2 * v] == Float32(0):
                found += 1
        a[unsafe_offset=u] = Float32(found)
