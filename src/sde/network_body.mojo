# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE PATH OF A REACTION NETWORK'S MARKOV JUMP PROCESS from ts[0] to its last time: what a device thread or a turn of a host task runs, NP_LAUNCH
turns a launch. Where a launch ends changes no word: what a path needs lies in its own words.

  direct          D. Gillespie, J. Phys. Chem. 81 (1977) 2340: the waiting time is exponential of the sum of the propensities, and a second number
                  chooses the reaction in proportion to its own.
  next_reaction   M. Gibson and J. Bruck, J. Phys. Chem. A 104 (2000) 1876, in the form of D. Anderson, J. Chem. Phys. 127 (2007) 214107: every
                  reaction has a unit Poisson process of its own and a clock that runs at its propensity; the first one to run out fires.
  tau_leaping     Y. Cao, D. Gillespie, L. Petzold, J. Chem. Phys. 124 (2006) 044109: a leap during which no propensity changes by more than about
                  epsilon of itself; the reactions within ten firings of using up what they take fire one at a time; where a leap would be
                  shorter than ten waiting times a hundred single reactions are taken instead. A leap that would make a count negative is
                  rejected whole: half the length is tried with new numbers, the critical reactions' time among them, and below ten waiting times
                  (of a given tau: after 32 halvings) single reactions are taken.

THE COUNTS are whole numbers (int32), so what the stoichiometry conserves is conserved to the last one. After a reaction only the propensities
that read what it changed are made again. THE TIMES of ts cut no waiting time: what is left of it goes on behind a time, so more times between
the same ends answer the same path, but for rounding.

THE DRAWS (randstreams/stream.mojo): one stream a path, (purpose, the path's number). The direct method's k-th reaction reads block k: word 0 the
waiting time, word 1 the choice. Next reaction: reaction r's n-th clock is exponential number n R + r. A leap's Poisson numbers are
r + R l of the leaps' stream, l the rows drawn so far.

THE SCORE, the derivative of the path's log likelihood in the rates c: with a_r the propensities,
    d log L / dc = sum over the firings of (da_mu / dc) / a_mu - the integral of sum_r da_r / dc.
Both exact methods draw from the same law, so it is one sum for both. (Each firing has the density a_mu exp(-the integral of the sum); its
logarithm's derivative is the line above. At a rate of 0 the reaction never fires and its first term is not seen: the estimate wants rates above 0.)

THE CHOICE of the direct method has 24 bits, as a float32's share of the sum: a reaction whose share is under about 1e-6 of it is chosen
at a rate that is off by 2^-24 of the sum. Next reaction draws each reaction's own clock and has no such floor.

ARITHMETIC: usermodel/arith.mojo's seams, sums in the order of the reactions. One thread; the caller's words only; no allocation."""
from checks.numerics import _nd_inf, _nd_nan
from core.width_words import ulog
from randstreams.stream import (
    RandStream, rs_block, rs_exponential_at, rs_exponential_word, rs_poisson_at, rs_poisson_consts, rs_stream_words, rs_unit,
)
from sde.network_words import (
    FIRED_ALL, FIRED_NONE, IPtr, LAW_HILL, LAW_MASS, LAW_MENTEN, NET_BAD_RATE, NET_BAD_START, NET_DONE, NET_LEAP_PURPOSE, NET_MOST_COUNT,
    NET_PURPOSE, NET_RUNNING, NET_TOO_LONG, NET_TOO_MANY, NF_EPSILON, NF_HEAD, NF_TAU, NI_AT, NI_DRAWN, NI_EXACT, NI_FIRED, NI_HEAD, NI_LEAPS,
    NI_PENDING, NI_STATE, NI_TAKEN, NP_BY_AT, NP_BY_MANY, NP_BY_PTR, NP_COPIES, NP_FIXED, NP_IN_AT, NP_IN_MANY, NP_IN_PTR, NP_LAUNCH, NP_LAW,
    NP_MOST, NP_NEXT_AT, NP_NEXT_PTR, NP_NT, NP_OF_AT, NP_OF_MANY, NP_OF_PTR, NP_ORDER, NP_P, NP_PATHS, NP_PLAN, NP_R, NP_RATES, NP_READS, NP_S,
    NP_SCORE, NP_SEED_HI, NP_SEED_LO, NP_WIDE, NetPlace, SSA_LEAP, SSA_NEXT, net_place, np,
)
from std.memory import bitcast
from usermodel.arith import UF32P, uadd, udiv, umul, upow, usub
from usermodel.eval import um_adjoints_zeroed, um_backward, um_forward, um_header, um_ref
from usermodel.words import UH_OUT

#: a reaction within this many firings of using up what it takes is critical (Cao, Gillespie and Petzold's n_c)
comptime _CRITICAL = 10
#: single reactions are taken where a leap is shorter than this many waiting times, and this many of them
comptime _SHORT = Float32(10)
comptime _SINGLES = 100
#: the largest mean of one Poisson number of a leap: half of what the sampler takes, so that the number stays a whole float32
comptime _MOST_MEAN = Float32(8388608)
#: how often a leap is halved before single reactions are taken instead
comptime _HALVINGS = 32


@always_inline
def _table(spec: IPtr, which: Int, k: Int) -> Int:
    return np(spec, np(spec, which) + k)


@always_inline
def _enough(spec: IPtr, x: IPtr, r: Int) -> Bool:
    """Whether the counts hold what reaction r takes."""
    for e in range(_table(spec, NP_IN_PTR, r), _table(spec, NP_IN_PTR, r + 1)):
        if Int(x[unsafe_offset=_table(spec, NP_IN_AT, e)]) < _table(spec, NP_IN_MANY, e):
            return False
    return True


@always_inline
def _ways(spec: IPtr, x: IPtr, r: Int) -> Float32:
    """Mass action's count: the product over the species taken of x (x - 1) .. , a factor a copy. The counts are enough."""
    var product = Float32(1)
    for e in range(_table(spec, NP_IN_PTR, r), _table(spec, NP_IN_PTR, r + 1)):
        var count = Int(x[unsafe_offset=_table(spec, NP_IN_AT, e)])
        for j in range(_table(spec, NP_IN_MANY, e)):  # small-loop(the copies taken)
            product = umul(product, Float32(Int32(count - j)))
    return product


@always_inline
def _law(spec: IPtr, prm: UF32P, x: IPtr, r: Int) -> Float32:
    """Reaction r's propensity by its law."""
    if not _enough(spec, x, r):
        return Float32(0)
    var c = np(spec, NP_RATES) + r * np(spec, NP_WIDE)
    var law = _table(spec, NP_LAW, r)
    if law == LAW_MASS:
        return umul(prm[unsafe_offset=c], _ways(spec, x, r))
    var v = Float32(x[unsafe_offset=_table(spec, NP_READS, r)])
    if v == Float32(0):
        return v
    var half = prm[unsafe_offset=c + 1]
    if law == LAW_MENTEN:
        return udiv(umul(prm[unsafe_offset=c], v), uadd(half, v))
    return udiv(prm[unsafe_offset=c], uadd(Float32(1), upow(udiv(half, v), prm[unsafe_offset=c + 2])))


@always_inline
def _slope(spec: IPtr, prm: UF32P, x: IPtr, r: Int, which: Int) -> Float32:
    """The derivative of `_law` in reaction r's number `which`. The counts are enough."""
    var c = np(spec, NP_RATES) + r * np(spec, NP_WIDE)
    var law = _table(spec, NP_LAW, r)
    if law == LAW_MASS:
        return _ways(spec, x, r) if which == 0 else Float32(0)
    var v = Float32(x[unsafe_offset=_table(spec, NP_READS, r)])
    if v == Float32(0) or (law == LAW_MENTEN and which == 2):
        return Float32(0)
    var top = prm[unsafe_offset=c]
    var half = prm[unsafe_offset=c + 1]
    if law == LAW_MENTEN:
        var under = uadd(half, v)
        var share = udiv(v, under)
        return share if which == 0 else -udiv(umul(top, share), under)
    var power = prm[unsafe_offset=c + 2]
    var q = upow(udiv(half, v), power)
    var share = udiv(Float32(1), uadd(Float32(1), q))
    if which == 0:
        return share
    if half == Float32(0):  # (q is K^n / x^n: at K = 0 its slope in K is 1 / x for n = 1, 0 above it and infinite below; in n it is 0)
        if which == 2 or power == Float32(0) or power > Float32(1):
            return Float32(0)
        return -udiv(top, v) if power == Float32(1) else -_nd_inf()
    # d/dq of V / (1 + q) is -V share^2; dq/dK = n q / K and dq/dn = q log(K / x)
    var pull = umul(umul(top, share), umul(share, q))
    if which == 1:
        return -udiv(umul(pull, power), half)
    return -umul(pull, ulog(udiv(half, v)))


@always_inline
def _evaluate[PROGRAM: Bool](spec: IPtr, prm: UF32P, ws: UF32P, x: IPtr, P: NetPlace, fired: Int) -> Bool:
    """The propensities after reaction `fired` (FIRED_ALL: every one) and their sum. False: one is below 0 or not finite."""
    var reactions = np(spec, NP_R)
    comptime if PROGRAM:
        var plan = prm.unsafe_offset(np(spec, NP_PLAN))
        var scr = ws.unsafe_offset(P.scr)
        for i in range(np(spec, NP_S)):
            scr[unsafe_offset=1 + i] = Float32(x[unsafe_offset=i])
        um_forward(plan, scr)
        var values = um_ref(plan, scr, um_header(plan, UH_OUT))
        for r in range(reactions):
            ws[unsafe_offset=P.rate + r] = values[unsafe_offset=r] if _enough(spec, x, r) else Float32(0)
    else:
        var some = fired >= 0
        var first = _table(spec, NP_NEXT_PTR, fired) if some else 0
        var last = _table(spec, NP_NEXT_PTR, fired + 1) if some else reactions
        for e in range(first, last):
            var r = _table(spec, NP_NEXT_AT, e) if some else e
            ws[unsafe_offset=P.rate + r] = _law(spec, prm, x, r)
    var total = Float32(0)
    for r in range(reactions):
        var rate = ws[unsafe_offset=P.rate + r]
        if not (rate >= Float32(0)):
            return False
        total = uadd(total, rate)
    ws[unsafe_offset=P.total] = total
    return total < _nd_inf()


@always_inline
def _add_score[PROGRAM: Bool](spec: IPtr, prm: UF32P, ws: UF32P, x: IPtr, P: NetPlace, length: Float32, fired: Int):
    """The score of a stretch of `length` without a reaction, which ends with reaction `fired` (below 0: with none)."""
    var reactions = np(spec, NP_R)
    comptime if PROGRAM:
        var plan = prm.unsafe_offset(np(spec, NP_PLAN))
        var scr = ws.unsafe_offset(P.scr)
        var answer = um_header(plan, UH_OUT)
        if answer < 0:  # (the propensities are constants of the program)
            return
        var adj = um_adjoints_zeroed(plan, scr)
        for r in range(reactions):
            if not _enough(spec, x, r):
                continue
            adj[unsafe_offset=answer + r] = -length
            if r == fired:
                adj[unsafe_offset=answer + r] = usub(udiv(Float32(1), ws[unsafe_offset=P.rate + r]), length)
        um_backward(plan, scr)
        var behind = 1 + np(spec, NP_S)
        for e in range(np(spec, NP_P)):
            ws[unsafe_offset=P.score + e] = uadd(ws[unsafe_offset=P.score + e], adj[unsafe_offset=behind + e])
    else:
        var wide = np(spec, NP_WIDE)
        for r in range(reactions):
            if not _enough(spec, x, r):
                continue
            var weight = -length
            if r == fired:
                weight = usub(udiv(Float32(1), ws[unsafe_offset=P.rate + r]), length)
            for j in range(wide):  # small-loop(a law's one or three numbers)
                var at = P.score + r * wide + j
                ws[unsafe_offset=at] = uadd(ws[unsafe_offset=at], umul(weight, _slope(spec, prm, x, r, j)))


@always_inline
def _answer(spec: IPtr, ws: UF32P, x: IPtr, P: NetPlace, ys: UF32P, scores: UF32P, path: Int, row: Int):
    """The counts, and the score, at time `row`."""
    var at = row * np(spec, NP_PATHS) + path
    var species = np(spec, NP_S)
    for i in range(species):
        ys[unsafe_offset=at * species + i] = Float32(x[unsafe_offset=i])
    if np(spec, NP_SCORE) != 0:
        var count = np(spec, NP_P)
        for e in range(count):
            scores[unsafe_offset=at * count + e] = ws[unsafe_offset=P.score + e]


@always_inline
def _weight(spec: IPtr, prm: UF32P, x: IPtr, i: Int) -> Float32:
    """g_i of Cao, Gillespie and Petzold: how much a relative change of species i changes a propensity of the highest order that reads
    it, (n / m) (m + sum_j j / (x - j)) for a reaction of order n that takes m of it."""
    var order = Float32(Int32(_table(spec, NP_ORDER, i)))
    var copies = _table(spec, NP_COPIES, i)
    var hill = copies < 0
    if hill:
        copies = -1 - copies
    var g = order
    if copies > 1:
        var count = Int(x[unsafe_offset=i])
        var sum = Float32(Int32(copies))
        for j in range(1, copies):  # small-loop(the copies taken)
            if count > j:
                sum = uadd(sum, udiv(Float32(Int32(j)), Float32(Int32(count - j))))
        g = umul(udiv(order, Float32(Int32(copies))), sum)
    if hill:  # (a Hill law of power n changes by at most n times what its species does)
        for r in range(np(spec, NP_R)):
            if _table(spec, NP_LAW, r) == LAW_HILL and _table(spec, NP_READS, r) == i:
                var power = prm[unsafe_offset=np(spec, NP_RATES) + r * np(spec, NP_WIDE) + 2]
                g = power if power > g else g
    return g


@always_inline
def _leap_length(spec: IPtr, prm: UF32P, ws: UF32P, x: IPtr, P: NetPlace) -> Float32:
    """The leap during which no propensity is expected to change by more than about epsilon of itself; the critical reactions, whose
    word of P.clock is below 0, are left out. Infinite where nothing moves."""
    var length = _nd_inf()
    for i in range(np(spec, NP_S)):
        if _table(spec, NP_ORDER, i) == 0:
            continue
        var mean = Float32(0)
        var spread = Float32(0)
        for e in range(_table(spec, NP_OF_PTR, i), _table(spec, NP_OF_PTR, i + 1)):
            var r = _table(spec, NP_OF_AT, e)
            if ws[unsafe_offset=P.clock + r] < Float32(0):
                continue
            var many = Float32(Int32(_table(spec, NP_OF_MANY, e)))
            var part = umul(ws[unsafe_offset=P.rate + r], many)
            mean = uadd(mean, part)
            spread = uadd(spread, umul(part, many))
        var bound = udiv(umul(prm[unsafe_offset=NF_EPSILON], Float32(x[unsafe_offset=i])), _weight(spec, prm, x, i))
        if not (bound > Float32(1)):
            bound = Float32(1)
        if mean != Float32(0):
            var by_mean = udiv(bound, -mean if mean < Float32(0) else mean)
            length = by_mean if by_mean < length else length
        if spread > Float32(0):
            var by_spread = udiv(umul(bound, bound), spread)
            length = by_spread if by_spread < length else length
    return length


@always_inline
def _leap(spec: IPtr, prm: UF32P, ws: UF32P, iw: IPtr, P: NetPlace, draws: RandStream, leaps: RandStream) -> Bool:
    """One leap: the counts moved and the time taken off P.left, whose 0 says that the next time of ts is reached. False: nothing was
    done, and single reactions have to be taken (or none can: nothing more will fire, and no leap is counted for it)."""
    var total = ws[unsafe_offset=P.total]
    if not (total > Float32(0)):
        return False
    var species = np(spec, NP_S)
    var reactions = np(spec, NP_R)
    var x = iw.unsafe_offset(NI_HEAD)
    var tried = x.unsafe_offset(species)
    var apart = Float32(0)     # the critical reactions' sum
    var largest = Float32(0)   # the largest of the others
    for r in range(reactions):
        var rate = ws[unsafe_offset=P.rate + r]
        var critical = False
        for e in range(_table(spec, NP_BY_PTR, r), _table(spec, NP_BY_PTR, r + 1)):
            var many = _table(spec, NP_BY_MANY, e)
            if many < 0 and Int(x[unsafe_offset=_table(spec, NP_BY_AT, e)]) < _CRITICAL * -many:
                critical = True
        if critical and rate > Float32(0):
            apart = uadd(apart, rate)
            ws[unsafe_offset=P.clock + r] = Float32(-1)
            continue
        ws[unsafe_offset=P.clock + r] = Float32(0)
        largest = rate if rate > largest else largest
    var left = ws[unsafe_offset=P.left]
    var most = prm[unsafe_offset=NF_TAU]  # (the leap without the critical reactions: the publication's tau')
    var least = Float32(0)
    if np(spec, NP_FIXED) == 0:
        most = _leap_length(spec, prm, ws, x, P)
        least = udiv(_SHORT, total)
    for _ in range(_HALVINGS):  # small-loop(the leap, then its halves)
        if most < least:
            return False
        var length = left if left < most else most
        if umul(largest, length) > _MOST_MEAN:
            length = udiv(_MOST_MEAN, largest)
        most = umul(length, Float32(0.5))  # (the next try's, where this one is rejected)
        var chosen = -1
        if apart > Float32(0):
            var w = rs_block(draws, UInt64(Int(iw[unsafe_offset=NI_DRAWN])))
            iw[unsafe_offset=NI_DRAWN] += Int32(1)
            var wait = udiv(rs_exponential_word(w[0], Float32(1)), apart)
            if wait < length:
                length = wait
                var target = umul(rs_unit(w[1]), apart)
                var sum = Float32(0)
                for r in range(reactions):
                    if ws[unsafe_offset=P.clock + r] < Float32(0) and (chosen < 0 or not (target < sum)):
                        chosen = r
                        sum = uadd(sum, ws[unsafe_offset=P.rate + r])
        var row = Int(iw[unsafe_offset=NI_LEAPS])
        iw[unsafe_offset=NI_LEAPS] = Int32(row + 1)
        for r in range(reactions):
            if ws[unsafe_offset=P.clock + r] < Float32(0):
                continue
            var mean = umul(ws[unsafe_offset=P.rate + r], length)
            ws[unsafe_offset=P.clock + r] = Float32(Int32(Int(rs_poisson_at(leaps, UInt64(row * reactions + r), mean, rs_poisson_consts(mean)))))
        var fits = True
        for i in range(species):
            var count = Int(x[unsafe_offset=i])
            for e in range(_table(spec, NP_OF_PTR, i), _table(spec, NP_OF_PTR, i + 1)):
                var r = _table(spec, NP_OF_AT, e)
                var times = Int(ws[unsafe_offset=P.clock + r])
                if times < 0:
                    times = 1 if r == chosen else 0
                count += times * _table(spec, NP_OF_MANY, e)
            if count < 0:
                fits = False
                break
            # (a count past the largest one ends the path: it is held where an int32 holds it)
            tried[unsafe_offset=i] = Int32(count if count <= NET_MOST_COUNT else NET_MOST_COUNT + 1)
        if fits:
            for i in range(species):
                x[unsafe_offset=i] = tried[unsafe_offset=i]
            ws[unsafe_offset=P.left] = usub(left, length) if length < left else Float32(0)
            return True
    return False


@always_inline
def _next[METHOD: Int](spec: IPtr, ws: UF32P, iw: IPtr, P: NetPlace, draws: RandStream) -> Float32:
    """The time to the next reaction; infinite where no propensity is above 0."""
    comptime if METHOD == SSA_NEXT:
        var soonest = _nd_inf()
        for r in range(np(spec, NP_R)):
            var rate = ws[unsafe_offset=P.rate + r]
            if rate > Float32(0):
                var wait = udiv(ws[unsafe_offset=P.clock + r], rate)
                if wait < soonest:
                    soonest = wait
                    iw[unsafe_offset=NI_EXACT] = Int32(r)  # (the word is the leaps' count in that method alone)
        return soonest
    else:
        if Int(iw[unsafe_offset=NI_PENDING]) == 0:
            var total = ws[unsafe_offset=P.total]
            if not (total > Float32(0)):
                return _nd_inf()
            var w = rs_block(draws, UInt64(Int(iw[unsafe_offset=NI_DRAWN])))
            iw[unsafe_offset=NI_DRAWN] += Int32(1)
            ws[unsafe_offset=P.wait] = udiv(rs_exponential_word(w[0], Float32(1)), total)
            ws[unsafe_offset=P.pick] = rs_unit(w[1])
            iw[unsafe_offset=NI_PENDING] = Int32(1)
        return ws[unsafe_offset=P.wait]


@always_inline
def _chosen[METHOD: Int](spec: IPtr, ws: UF32P, iw: IPtr, P: NetPlace) -> Int:
    """The reaction that fires: next reaction's own, else the first whose running sum passes the drawn share of the whole (the last one that can
    fire, where rounding leaves the share at the sum)."""
    comptime if METHOD == SSA_NEXT:
        return Int(iw[unsafe_offset=NI_EXACT])
    else:
        var target = umul(ws[unsafe_offset=P.pick], ws[unsafe_offset=P.total])
        var sum = Float32(0)
        var last = 0
        for r in range(np(spec, NP_R)):
            var rate = ws[unsafe_offset=P.rate + r]
            if rate > Float32(0):
                last = r
                sum = uadd(sum, rate)
                if target < sum:
                    break
        return last


def net_solve[METHOD: Int, PROGRAM: Bool](y0: UF32P, prm: UF32P, spec: IPtr, ws: UF32P, iw: IPtr, ys: UF32P, scores: UF32P, path: Int, start: Bool):
    """Path `path`'s next NP_LAUNCH turns: a turn is a reaction, a leap, or a time of ts reached. y0 (S), `ws` and `iw` are the path's own; ys,
    (times, paths, S), and scores, (times, paths, P), the whole answers."""
    var P = net_place(spec)
    var species = np(spec, NP_S)
    var reactions = np(spec, NP_R)
    var x = iw.unsafe_offset(NI_HEAD)
    var times = x.unsafe_offset(2 * species)  # next reaction: how often each has fired
    var scored = np(spec, NP_SCORE) != 0
    var draws = rs_stream_words(bitcast[DType.uint32](spec[unsafe_offset=NP_SEED_LO]), bitcast[DType.uint32](spec[unsafe_offset=NP_SEED_HI]),
                                UInt32(path), NET_PURPOSE)
    var nt = np(spec, NP_NT)
    var state = NET_RUNNING
    if start:
        for k in range(NI_HEAD):  # small-loop(the path's ints)
            iw[unsafe_offset=k] = Int32(0)
        iw[unsafe_offset=NI_AT] = Int32(1)
        iw[unsafe_offset=NI_FIRED] = Int32(FIRED_ALL)
        for i in range(species):
            var v = y0[unsafe_offset=i]
            var held = v >= Float32(0) and v <= Float32(NET_MOST_COUNT)
            var count = Int32(Int(v)) if held else Int32(0)
            if not held or Float32(count) != v:
                state = NET_BAD_START
            x[unsafe_offset=i] = count
        ws[unsafe_offset=P.left] = prm[unsafe_offset=NF_HEAD]
        if scored:
            for e in range(np(spec, NP_P)):
                ws[unsafe_offset=P.score + e] = Float32(0)
        comptime if PROGRAM:
            ws[unsafe_offset=P.scr] = Float32(0)  # (the time, which no propensity reads: sde/network_entry.mojo)
            for e in range(np(spec, NP_P)):
                ws[unsafe_offset=P.scr + 1 + species + e] = prm[unsafe_offset=np(spec, NP_RATES) + e]
        comptime if METHOD == SSA_NEXT:
            for r in range(reactions):
                times[unsafe_offset=r] = Int32(0)
                ws[unsafe_offset=P.clock + r] = rs_exponential_at(draws, UInt64(r), Float32(1))
        _answer(spec, ws, x, P, ys, scores, path, 0)
    elif Int(iw[unsafe_offset=NI_STATE]) != NET_RUNNING:
        return
    var at = Int(iw[unsafe_offset=NI_AT])
    for _ in range(np(spec, NP_LAUNCH)):  # driver-loop: over the turns of one launch
        if state != NET_RUNNING:
            break
        var fired = Int(iw[unsafe_offset=NI_FIRED])
        if fired != FIRED_NONE:
            if not _evaluate[PROGRAM](spec, prm, ws, x, P, fired):
                state = NET_BAD_RATE
                break
            iw[unsafe_offset=NI_FIRED] = Int32(FIRED_NONE)
        var crossed = False
        var moved = False
        var full = Int(iw[unsafe_offset=NI_TAKEN]) >= np(spec, NP_MOST)
        comptime if METHOD == SSA_LEAP:
            if full and ws[unsafe_offset=P.total] > Float32(0):
                state = NET_TOO_LONG
                break
            if Int(iw[unsafe_offset=NI_EXACT]) == 0:
                var leaps = rs_stream_words(draws.seed_lo, draws.seed_hi, draws.stream_lo, NET_LEAP_PURPOSE)
                if _leap(spec, prm, ws, iw, P, draws, leaps):
                    moved = True
                    crossed = ws[unsafe_offset=P.left] == Float32(0)
                    iw[unsafe_offset=NI_FIRED] = Int32(FIRED_ALL)
                else:
                    iw[unsafe_offset=NI_EXACT] = Int32(_SINGLES)
        if not moved:
            var left = ws[unsafe_offset=P.left]
            var wait = _next[METHOD](spec, ws, iw, P, draws)
            crossed = not (wait <= left)
            if full and not crossed:  # (one more would be over max_steps)
                state = NET_TOO_LONG
                break
            var length = left if crossed else wait
            var which = -1 if crossed else _chosen[METHOD](spec, ws, iw, P)
            comptime if METHOD != SSA_LEAP:  # (a leap has no score, and its kernel no reverse sweep)
                if scored:
                    _add_score[PROGRAM](spec, prm, ws, x, P, length, which)
            comptime if METHOD == SSA_NEXT:
                for r in range(reactions):
                    var rest = usub(ws[unsafe_offset=P.clock + r], umul(ws[unsafe_offset=P.rate + r], length))
                    ws[unsafe_offset=P.clock + r] = rest if rest > Float32(0) else Float32(0)
            else:
                ws[unsafe_offset=P.wait] = usub(wait, length) if crossed else Float32(0)
            if not crossed:
                ws[unsafe_offset=P.left] = usub(left, wait)
                for e in range(_table(spec, NP_BY_PTR, which), _table(spec, NP_BY_PTR, which + 1)):
                    x[unsafe_offset=_table(spec, NP_BY_AT, e)] += Int32(_table(spec, NP_BY_MANY, e))
                iw[unsafe_offset=NI_FIRED] = Int32(which)
                comptime if METHOD == SSA_NEXT:
                    var count = Int(times[unsafe_offset=which]) + 1
                    times[unsafe_offset=which] = Int32(count)
                    ws[unsafe_offset=P.clock + which] = rs_exponential_at(draws, UInt64(count * reactions + which), Float32(1))
                else:
                    iw[unsafe_offset=NI_PENDING] = Int32(0)
                    comptime if METHOD == SSA_LEAP:
                        iw[unsafe_offset=NI_EXACT] -= Int32(1)
                moved = True
        if moved:
            for i in range(species):
                if Int(x[unsafe_offset=i]) > NET_MOST_COUNT:
                    state = NET_TOO_MANY
            if state != NET_RUNNING:
                break
            iw[unsafe_offset=NI_TAKEN] += Int32(1)
        if crossed:
            _answer(spec, ws, x, P, ys, scores, path, at)
            at += 1
            if at == nt:
                state = NET_DONE
                break
            ws[unsafe_offset=P.left] = prm[unsafe_offset=NF_HEAD + at - 1]
    if state != NET_RUNNING and state != NET_DONE:
        for row in range(at, nt):  # driver-loop: over the times the path did not reach
            var first = row * np(spec, NP_PATHS) + path
            for i in range(species):
                ys[unsafe_offset=first * species + i] = _nd_nan()
            if scored:
                for e in range(np(spec, NP_P)):
                    scores[unsafe_offset=first * np(spec, NP_P) + e] = _nd_nan()
    iw[unsafe_offset=NI_AT] = Int32(at)
    iw[unsafe_offset=NI_STATE] = Int32(state)
