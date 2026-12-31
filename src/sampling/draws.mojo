# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CALLS OVER MANY NUMBERS: each a list of sampling/body.mojo's steps on this library's column (core/step_run.mojo), the table put
there once a call, or read where it lies.

A REJECTION. Round r takes the draws that are still open, makes each one's r-th candidate, accepts what the squeeze lets through, asks the
density at the others and judges them; the refused are listed for round r + 1. The lists are made by a block sum of the states and the
sums' prefixes, so nothing but their length is read on the host, once or twice a round. A round costs what is still open.

AN ANSWER goes where the call wants it: the caller's own array, or, of a call that was lent an array on the device, device words
(core/device_lent.mojo). CARE: once per call and per range of RANGE draws. No state."""
from core.d64_words import D64_NAN, D64_ONE, D64_ZERO, dto_int
from core.device_lent import device_view
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.lent_operand import LENT_RECAST, words_up
from core.member_dtypes import MEMBER_F32
from core.step_run import StepInts
from optimize.seam_program_points import seam_engine_points
from sampling.body import DRAW_AGAIN, DRAW_ASKS
from sampling.density import ASK_CDF, ASK_PDF, ON_DEVICE, Density, Run, place_of, run_of
from sampling.kept import table_placed
from sampling.words import (
    BLOCK, RANGE, ROUNDS, RULE_POINTS, S_ALIAS, S_ALIAS_DRAW, S_BELOW, S_CANDIDATE, S_CDF, S_EXCESS, S_FLAGGED, S_GAP, S_GATHER,
    S_GUIDE, S_GUIDED, S_HAT_PPF, S_IDENTITY, S_JUDGE, S_LINE, S_LIST, S_MOVED, S_NODES, S_NUMBERS, S_PARTIAL, S_PPF, S_RUNNING, S_SHIFTED,
    S_SUM, S_TANGENTS, S_TIMES, S_UNIFORM, S_WHOLE, S_WORST, S_WORST_OF, S_WRONG, S_ZERO, T_COUNT, T_FIRST, T_GUIDE, T_HEAD, T_HIGH,
    T_KIND, T_LOW, T_MAGIC, TABLE_ALIAS, TABLE_GUIDE, TABLE_HAT, TABLE_MAGIC, T_AREA,
)
from sampling.real import Real, real, whole
from std.math import ceildiv
from std.memory import bitcast, unsafe_memcpy

comptime _WP = MutPointer[UInt64, MutUntrackedOrigin]


struct Given(Copyable, Movable):
    """An array of 64-bit words the call reads: host memory, or (`there`) device memory lent to it, whose numbers may be float32
    (`narrow`: `take` widens them there)."""
    var address: Int
    var count: Int
    var there: Bool
    var narrow: Bool

    def __init__(out self, address: Int, count: Int, dtype_word: Int = 0):
        """`dtype_word`: the array's own (core/device_write.mojo); 0 is host memory."""
        self.address = address
        self.count = count
        self.there = on_device(dtype_word)
        self.narrow = self.there and (dtype_word & ~DEVICE_ARRAY_BIT) == MEMBER_F32


struct Wanted(Copyable, Movable):
    """Where an answer goes: a host array, or (`there`) device words of the call's own."""
    var address: Int
    var there: Bool

    def __init__(out self, address: Int, there: Bool):
        self.address = address
        self.there = there


def take(mut run: Run, given: Given, first: Int, count: Int, at: Int) raises:
    """`count` words of an array, from its `first`, into the run's words at `at`."""
    if count < 1:
        return
    comptime if ON_DEVICE:
        var part = run.on_u[0].create_sub_buffer[DType.uint64](at, count)
        if given.there:
            var lent = 1 | (1 << LENT_RECAST) if given.narrow else 1
            var theirs = words_up[DType.uint64](run.ctx[0], given.address + (4 if given.narrow else 8) * first, count, lent, 0)
            run.ctx[0].enqueue_copy(dst_buf=part, src_buf=theirs)
            _ = theirs^  # (a view, or words of the queue the copy above was put on)
        else:
            run.ctx[0].enqueue_copy(dst_buf=part, src_ptr=_WP(unsafe_from_address=given.address + 8 * first))
            run.ctx[0].synchronize()  # (the caller's words are read before this returns)
        _ = part^
    else:
        unsafe_memcpy(dest=run.u.unsafe_ptr().unsafe_offset(at), src=_WP(unsafe_from_address=given.address + 8 * first), count=count)


def give(mut run: Run, at: Int, count: Int, wanted: Wanted, first: Int) raises:
    """`count` of the run's words from `at` into an answer, from its `first`; waits."""
    if count < 1:
        return
    comptime if ON_DEVICE:
        var part = run.on_u[0].create_sub_buffer[DType.uint64](at, count)
        if wanted.there:
            var theirs = device_view[DType.uint64](run.ctx[0], wanted.address + 8 * first, count)
            run.ctx[0].enqueue_copy(dst_buf=theirs, src_buf=part)
            _ = theirs^
        else:
            run.ctx[0].enqueue_copy(dst_ptr=_WP(unsafe_from_address=wanted.address + 8 * first), src_buf=part)
        run.ctx[0].synchronize()
        _ = part^
    else:
        unsafe_memcpy(dest=_WP(unsafe_from_address=wanted.address + 8 * first), src=run.u.unsafe_ptr().unsafe_offset(at), count=count)


# ---------------------------------------------------------------- sums and lists in blocks


def blocks_room(n: Int) -> Int:
    """The words of the block sums of n words, all levels (`_Levels`), a pair each at the most."""
    var room = 2
    var now = n
    while now > 1:  # small-loop(the levels: a 512th each)
        now = ceildiv(now, BLOCK)
        room += 2 * now
    return room


struct _Levels(Movable):
    """Where the block sums of each level stand: a level's blocks are the words of the next."""
    var at: List[Int]
    var count: List[Int]

    def __init__(out self, n: Int, room: Int, width: Int = 1):
        self.at = List[Int]()
        self.count = List[Int]()
        var now = n
        var place = room
        while True:  # small-loop(the levels)
            now = ceildiv(now, BLOCK)
            self.at.append(place)
            self.count.append(now)
            place += width * now
            if now <= 1:
                break


def _summed(mut run: Run, levels: _Levels) raises -> Int:
    """The levels above the first, and where the whole sum stands."""
    for k in range(1, len(levels.at)):  # driver-loop: over the levels
        run.run[S_SUM](levels.count[k], levels.count[k - 1], StepInts(a0=levels.at[k - 1], a1=levels.count[k - 1], a2=levels.at[k], a3=1))
    return levels.at[len(levels.at) - 1]


def _befores(mut run: Run, levels: _Levels) raises:
    """Each first-level sum becomes what stands before its block."""
    run.run[S_ZERO](1, 1, StepInts(a0=levels.at[len(levels.at) - 1]))
    for back in range(1, len(levels.at)):  # driver-loop: over the levels, the last first
        var k = len(levels.at) - back
        run.run[S_BELOW](levels.count[k], 2 * levels.count[k - 1], StepInts(a0=levels.at[k], a1=levels.at[k - 1], a2=levels.count[k - 1]))


def sum_at(mut run: Run, at: Int, n: Int, room: Int, stride: Int = 1) raises -> Int:
    """Where the sum of n words, `stride` apart, stands: in blocks of BLOCK in order, then the blocks' sums the same way."""
    var levels = _Levels(n, room)
    run.run[S_SUM](levels.count[0], n, StepInts(a0=at, a1=n, a2=levels.at[0], a3=stride))
    return _summed(run, levels)


def running(mut run: Run, at: Int, n: Int, dst: Int, room: Int) raises:
    """The sums of n words up to and with each."""
    var levels = _Levels(n, room)
    run.run[S_SUM](levels.count[0], n, StepInts(a0=at, a1=n, a2=levels.at[0], a3=1))
    _ = _summed(run, levels)
    _befores(run, levels)
    run.run[S_RUNNING](levels.count[0], 2 * n, StepInts(a0=levels.at[0], a1=at, a2=n, a3=dst))


def _listed(mut run: Run, states: Int, n: Int, state: Int32, dst: Int, source: Int, room: Int) raises -> Int:
    """The places (or `source`'s words at them) whose state is `state`, in order, and how many; waits."""
    var levels = _Levels(n, room)
    run.run[S_FLAGGED](levels.count[0], n, StepInts(a0=states, a1=Int(state), a2=n, a3=levels.at[0]))
    var whole_at = _summed(run, levels)
    var count = dto_int(run.words(whole_at, 1)[0])
    if count > 0:
        _befores(run, levels)
        run.run[S_LIST](levels.count[0], 2 * n, StepInts(a0=levels.at[0], a1=states, a2=Int(state), a3=n, a4=dst, a5=source))
    return count


def worst_of(mut run: Run, at: Int, n: Int, room: Int) raises -> List[UInt64]:
    """The largest of n words and their sum; waits."""
    var levels = _Levels(n, room, 2)
    run.run[S_WORST](levels.count[0], 2 * n, StepInts(a0=at, a1=n, a2=levels.at[0]))
    for k in range(1, len(levels.at)):  # driver-loop: over the levels
        run.run[S_WORST_OF](levels.count[k], 2 * levels.count[k - 1], StepInts(a0=levels.at[k - 1], a1=levels.count[k - 1], a2=levels.at[k]))
    return run.words(levels.at[len(levels.at) - 1], 2)


# ---------------------------------------------------------------- the draws


def seed_ints(seed: UInt64) -> List[Int32]:
    """The seed's two words, a run's first ints."""
    var made: List[Int32] = [bitcast[DType.int32](UInt32(seed & 0xFFFFFFFF)), bitcast[DType.int32](UInt32(seed >> 32))]
    return made^


def rejection_draws(mut f: Density, table: List[UInt64], n: Int, seed: UInt64, moved: List[UInt64], wanted: Wanted) raises:
    """`n` draws of a hat's or a ratio of uniforms' density (module note), shifted and scaled by `moved`."""
    var part = min(n, RANGE)
    var words = moved.copy()  # (loc and scale are the first words)
    f.put(words, ASK_PDF)
    var held = len(words)
    var x = held + len(table)
    var h = x + part
    var asked = h + part
    var v = asked + part
    var answers = v + part
    var room = answers + part
    var scratch = room + blocks_room(part)
    var run = run_of(seed_ints(seed), 2 + 4 * part, words^, scratch + f.scratch(ASK_PDF, part))
    table_placed(run, table, held)
    var squeezed = Real(table[T_KIND]).same(whole(TABLE_HAT))
    var states = 2 + 2 * part
    var picked = 2 + 3 * part
    var first = 0
    while first < n:  # driver-loop: over the ranges of draws (one unless they are very many)
        var count = min(part, n - first)
        var open = count
        var now = 2           # the open draws' list, and the next round's
        var next = 2 + part
        run.run[S_IDENTITY](count, count, StepInts(a0=now))
        for tried in range(ROUNDS):  # driver-loop: over the rounds
            run.run[S_CANDIDATE](open, 400 * open, StepInts(a0=held, a1=x, a2=h, a3=tried, a4=now, a5=states, a6=first, a7=answers))
            var some = open
            if squeezed:
                some = _listed(run, states, open, DRAW_ASKS, picked, -1, room)
                run.run[S_GATHER](some, some, StepInts(a0=x, a1=asked, a2=picked))
            f.ask(run, ASK_PDF, asked if squeezed else x, some, v, scratch)
            run.run[S_JUDGE](some, 4 * some, StepInts(a0=h, a1=v, a2=x, a3=answers, a4=now, a5=states, a6=picked if squeezed else -1))
            open = _listed(run, states, open, DRAW_AGAIN, next, now, room) if (some > 0 or not squeezed) else 0
            swap(now, next)
            if open == 0:
                break
        if open > 0:
            raise Error("UNURANError: " + f.where + ": " + String(open) + " draws were refused " + String(ROUNDS)
                        + " times each: the ratio of uniforms' box, or the hat, is far larger than the density's region")
        if moved[0] != D64_ZERO or moved[1] != D64_ONE:
            run.run[S_LINE](count, 2 * count, StepInts(a0=answers, a1=answers, a2=0))
        give(run, answers, count, wanted, first)
        first += count


def uniform_draws(table: List[UInt64], n: Int, seed: UInt64, moved: List[UInt64], wanted: Wanted) raises:
    """`n` draws whose table answers a probability: an inverse in pieces, a guide or an alias table. The last two are int64."""
    var part = min(n, RANGE)
    var held = len(moved)  # (loc and scale are the first words)
    var u = held + len(table)
    var answers = u + part
    var kind = dto_int(table[T_KIND])
    var run = run_of(seed_ints(seed), 2, moved.copy(), answers + part)
    table_placed(run, table, held)
    var first = 0
    while first < n:  # driver-loop: over the ranges of draws (one unless they are very many)
        var count = min(part, n - first)
        if kind == TABLE_ALIAS:
            run.run[S_ALIAS_DRAW](count, 200 * count, StepInts(a0=held, a1=answers, a2=first))
        else:
            run.run[S_UNIFORM](count, 100 * count, StepInts(a0=u, a1=first))
            if kind == TABLE_GUIDE:
                run.run[S_GUIDED](count, 20 * count, StepInts(a0=u, a1=answers, a2=held, a3=1))
            else:
                run.run[S_PPF](count, 100 * count, StepInts(a0=u, a1=answers, a2=held, a3=0, a4=-1))
        give(run, answers, count, wanted, first)
        first += count


def table_at_points(table: List[UInt64], points: Given, moved: List[UInt64], what: Int, wanted: Wanted) raises:
    """S_PPF, S_CDF, S_HAT_PPF or S_GUIDED at the caller's numbers."""
    var n = points.count
    var part = min(n, RANGE)
    var held = len(moved)  # (loc and scale are the first words)
    var x = held + len(table)
    var answers = x + part
    var run = run_of(List[Int32](), 1, moved.copy(), answers + part)
    table_placed(run, table, held)
    var first = 0
    while first < n:  # driver-loop: over the ranges of numbers (one unless they are very many)
        var count = min(part, n - first)
        take(run, points, first, count, x)
        if what == S_PPF:
            run.run[S_PPF](count, 100 * count, StepInts(a0=x, a1=answers, a2=held, a3=0, a4=-1))
        elif what == S_CDF:
            run.run[S_CDF](count, 400 * count, StepInts(a0=x, a1=answers, a2=held, a3=0))
        elif what == S_HAT_PPF:
            run.run[S_HAT_PPF](count, 100 * count, StepInts(a0=x, a1=answers, a2=held, a3=-1))
        else:
            run.run[S_GUIDED](count, 20 * count, StepInts(a0=x, a1=answers, a2=held, a3=0))
        give(run, answers, count, wanted, first)
        first += count


def quasi_draws(table: List[UInt64], n: Int, d: Int, engine: Int, seed: UInt64, moved: List[UInt64], wanted: Wanted) raises:
    """The quantiles of the next n points, d numbers each, of the stats.qmc engine `engine` (0: a scrambled Halton sequence of `seed`),
    which are made in the run's own words, on the device there. All at once: a Latin hypercube is one set of its n points."""
    var total = n * d
    var part = min(total, RANGE)
    var held = len(moved)  # (loc and scale are the first words)
    var x = held + len(table)
    var answers = x + total
    var run = run_of(List[Int32](), 1, moved.copy(), answers + part)
    table_placed(run, table, held)
    seam_engine_points(place_of(run, x), engine, n, d, seed)
    var first = 0
    while first < total:  # driver-loop: over the ranges of numbers (one unless they are very many)
        var count = min(part, total - first)
        run.run[S_PPF](count, 100 * count, StepInts(a0=x + first, a1=answers, a2=held, a3=0, a4=-1))
        give(run, answers, count, wanted, first)
        first += count


# ---------------------------------------------------------------- how far an inverse is off


def errors_of(mut f: Density, table: List[UInt64], n: Int, seed: UInt64, moved: List[UInt64], of_x: Bool) raises -> List[Float64]:
    """Over n uniform probabilities u: the largest and the mean |cdf(ppf(u)) - u|, and (`of_x`) the largest distance of loc + scale ppf(u)
    from the law's own quantile there, over its size where that is above 1; NaN when it was not asked. cdf is the one held to the
    table's domain: the caller's, or the law's, less its value at the lower end and over its rise."""
    var bottom = real(0.0)
    var held = real(1.0)
    var ends: List[Real] = [Real(table[T_LOW]), Real(table[T_HIGH])]
    for side in range(2):  # small-loop(the domain's ends)
        if ends[side].finite():
            var at: List[Real] = [ends[side]]
            var v = f.values(ASK_CDF, at)[0]
            if side == 0:
                bottom = v
            else:
                held = v
    held = held - bottom
    var words = table.copy()
    var place = len(words)
    words.append(D64_ZERO)
    words.append(D64_ONE)
    var inward = len(words)
    words.append((-(bottom / held)).w)
    words.append((real(1.0) / held).w)
    var outward = len(words)
    words.append(bottom.w)
    words.append(held.w)
    var line = len(words)
    words.extend(moved.copy())
    f.put(words, ASK_CDF)
    var u = len(words)
    var x = u + n
    var back = x + n
    var gap = back + n
    var room = gap + n
    var scratch = room + blocks_room(n)
    var run = run_of(seed_ints(seed), 2, words^, scratch + f.scratch(ASK_CDF, n))
    run.run[S_UNIFORM](n, 100 * n, StepInts(a0=u, a1=0))
    run.run[S_PPF](n, 100 * n, StepInts(a0=u, a1=x, a2=0, a3=place, a4=-1))
    f.ask(run, ASK_CDF, x, n, gap, scratch)
    run.run[S_LINE](n, 2 * n, StepInts(a0=gap, a1=back, a2=inward))
    run.run[S_GAP](n, 4 * n, StepInts(a0=back, a1=u, a2=gap, a3=0))
    var worst = worst_of(run, gap, n, room)
    var made: List[Float64] = [Real(worst[0]).value(), (Real(worst[1]) / whole(n)).value(), Real(D64_NAN).value()]
    if of_x:
        run.run[S_LINE](n, 2 * n, StepInts(a0=u, a1=gap, a2=outward))
        f.quantiles_in(run, gap, n, u)
        run.run[S_LINE](n, 2 * n, StepInts(a0=u, a1=back, a2=line))
        run.run[S_LINE](n, 2 * n, StepInts(a0=x, a1=u, a2=line))
        run.run[S_GAP](n, 4 * n, StepInts(a0=u, a1=back, a2=gap, a3=1))
        made[2] = Real(worst_of(run, gap, n, room)[0]).value()
    return made^


# ---------------------------------------------------------------- the tables of a list of probabilities


def probability_table(mut f: Density, pv: Given, low: Int, kind: Int, factor: Real) raises -> List[UInt64]:
    """DiscreteAliasUrn's or DiscreteGuideTable's table: of the caller's probabilities, or (`pv` of address 0) of the law's at the pv.count
    whole numbers from `low`."""
    var n = pv.count
    var head = List[UInt64]()
    f.put(head, ASK_PDF)
    var given = len(head)
    # the alias table: a bucket a probability or more; the guide: entries for `factor` of them, one at the least (a plain search)
    var wide = max(Int((whole(n) * factor).value()), n if kind == TABLE_ALIAS else 1)
    var bad = given + n
    var room = bad + n
    var length = T_HEAD + (2 * wide if kind == TABLE_ALIAS else n + wide)
    var table = room + 2 * blocks_room(max(n, wide))
    var loads = table + length
    var short = loads + wide
    var over = short + wide
    var short_sums = over + wide
    var over_sums = short_sums + wide
    var run = run_of(List[Int32](), 1, head^, over_sums + wide)
    if pv.address != 0:
        take(run, pv, 0, n, given)
    else:
        run.run[S_NUMBERS](n, n, StepInts(a0=bad, a1=low))
        f.ask(run, ASK_PDF, bad, n, given, 0)
    var levels = _Levels(n, room)
    run.run[S_WRONG](levels.count[0], n, StepInts(a0=given, a1=n, a2=levels.at[0]))
    var wrong = dto_int(run.words(_summed(run, levels), 1)[0])
    if wrong > 0:
        raise Error("ValueError: " + f.where + ": the probabilities must be finite and not negative; " + String(wrong) + " are not")
    var total: Int
    if kind == TABLE_ALIAS:
        total = sum_at(run, given, n, room)
    else:
        running(run, given, n, table + T_HEAD, room)
        total = table + T_HEAD + n - 1
    var sum = Real(run.words(total, 1)[0])
    if not (sum > real(0.0) and sum.finite()):
        raise Error("ValueError: " + f.where + ": the probabilities must have a sum above 0")
    if kind == TABLE_ALIAS:
        run.run[S_EXCESS](wide, 8 * wide, StepInts(a0=given, a1=n, a2=wide, a3=total, a4=short, a5=over, a6=loads))
        running(run, short, wide, short_sums, room + blocks_room(max(n, wide)))
        running(run, over, wide, over_sums, room + blocks_room(max(n, wide)))
        run.run[S_ALIAS](wide, 120 * wide, StepInts(a0=loads, a1=short_sums, a2=over_sums, a3=wide, a4=table + T_HEAD, a5=table + T_HEAD + wide))
    else:
        run.run[S_GUIDE](wide, 60 * wide, StepInts(a0=table + T_HEAD, a1=n, a2=wide, a3=total, a4=table + T_HEAD + n))
    var made = run.words(table, length)
    for k in range(T_HEAD):  # small-loop(the head)
        made[k] = UInt64(0)
    made[T_MAGIC] = whole(TABLE_MAGIC).w
    made[T_KIND] = whole(kind).w
    made[T_COUNT] = whole(wide if kind == TABLE_ALIAS else n).w
    made[T_GUIDE] = whole(0 if kind == TABLE_ALIAS else wide).w
    made[T_AREA] = sum.w
    made[T_FIRST] = whole(low).w
    return made^


# ---------------------------------------------------------------- the gradient of a quantile


struct Gradient(Movable):
    """Where the gradients go; an address of 0: not asked."""
    var u: Wanted
    var args: Wanted
    var loc: Wanted
    var scale: Wanted

    def __init__(out self, u: Wanted, args: Wanted, loc: Wanted, scale: Wanted):
        self.u = u.copy()
        self.args = args.copy()
        self.loc = loc.copy()
        self.scale = scale.copy()


def quantile_gradient(mut f: Density, table: List[UInt64], probabilities: Given, given: Given, moved: List[UInt64], shifts: List[List[UInt64]],
                      distances: List[UInt64], to: Gradient) raises:
    """The gradient of a number in u, args, loc and scale from its gradient in x = loc + scale z(u; args), z the table's quantile.

    dz / du is the derivative of the piece's polynomial (of a hat's table, the hat's area over its height). dz / da = -(dF / da) / f at z: F(z) = I(z) / I(all), so with J(z) the integral of
    df / da up to z, dF / da = (J(z) - u J(all)) / I(all): J by the table's own pieces and rule, df / da by the program's forward derivative. Of
    a law dF / da is the difference of its distribution function at the two laws of `shifts` over `distances` (two an argument)."""
    var n = probabilities.count
    var k_args = len(f.args)
    var pieces = dto_int(table[T_COUNT])
    var law = f.is_law()
    var words = table.copy()
    var place = len(words)
    words.append(D64_ZERO)
    words.append(D64_ONE)
    words.append(moved[1])
    var apart = len(words)
    words.extend(distances.copy())
    f.put(words, ASK_PDF)
    var u = len(words)
    var g = u + n
    var z = g + n
    var slope = z + n
    var by_u = slope + n
    var by_z = by_u + n
    var terms = by_z + n
    var nodes = terms + n * k_args
    var most = max(n, pieces) * RULE_POINTS if not law and k_args > 0 else 2 * n
    var tangents = nodes + most
    var wholes = tangents + (most * k_args if not law else 0)
    var room = wholes + k_args * (pieces + 1)
    var scratch = room + blocks_room(n)
    var run = run_of(List[Int32](), 1, words^, scratch + (f.scratch(ASK_PDF, most, 2) if k_args > 0 else 0))
    take(run, probabilities, 0, n, u)
    take(run, given, 0, n, g)
    if dto_int(table[T_KIND]) == TABLE_HAT:
        run.run[S_HAT_PPF](n, 100 * n, StepInts(a0=u, a1=z, a2=0, a3=slope))
    else:
        run.run[S_PPF](n, 100 * n, StepInts(a0=u, a1=z, a2=0, a3=place, a4=slope))
    run.run[S_TIMES](n, 2 * n, StepInts(a0=g, a1=slope, a2=by_u, a3=place + 2))
    if to.u.address != 0:
        give(run, by_u, n, to.u, 0)
    if to.loc.address != 0:
        give(run, sum_at(run, g, n, room), 1, to.loc, 0)
    if to.scale.address != 0:
        run.run[S_TIMES](n, 2 * n, StepInts(a0=g, a1=z, a2=by_z, a3=place + 1))
        give(run, sum_at(run, by_z, n, room), 1, to.scale, 0)
    if to.args.address == 0 or k_args == 0:
        return
    if law:
        for k in range(k_args):  # driver-loop: over the law's shape parameters
            for side in range(2):  # small-loop(above, below)
                f.law = shifts[2 * k + side].copy()
                f.replaced(run)
                f.ask(run, ASK_CDF, z, n, nodes + side * n, scratch)
            run.run[S_SHIFTED](n, 4 * n, StepInts(a0=terms + k, a1=by_u, a2=nodes, a3=nodes + n, a4=apart + k, a5=k_args))
    else:
        run.run[S_NODES](pieces * RULE_POINTS, 8 * pieces * RULE_POINTS, StepInts(a0=nodes, a1=0))
        f.tangents(run, nodes, pieces * RULE_POINTS, tangents, scratch)
        run.run[S_WHOLE](k_args, k_args * pieces * 20, StepInts(a0=tangents, a1=0, a2=k_args, a3=wholes))
        run.run[S_PARTIAL](n * RULE_POINTS, 20 * n * RULE_POINTS, StepInts(a0=nodes, a1=0, a2=z, a3=u))
        f.tangents(run, nodes, n * RULE_POINTS, tangents, scratch)
        run.run[S_MOVED](n * k_args, 40 * n * k_args, StepInts(a0=terms, a1=0, a2=z, a3=u, a4=tangents, a5=wholes, a6=k_args, a7=by_u))
    for k in range(k_args):  # driver-loop: over args' numbers
        give(run, sum_at(run, terms + k, n, room, k_args), 1, to.args, k)
