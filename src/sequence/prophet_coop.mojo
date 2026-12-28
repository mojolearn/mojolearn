# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Prophet team fit with the WHOLE block on every step (Apple FAST,
default; its `-D MOJOLEARN_PROPHET_COOP_OFF` rollback was deleted 2026-11-15; lane apple-fast-prophetspeed).

`prophet_fit_team` (sequence/fit_team.mojo) keeps op_prophet_fit's bits:
each of the P + 1 likelihood accumulators is one thread's ascending chain
over all N points (1,392 dependent steps on taxi-hourly), and every thread
runs the whole L-BFGS control serially over its own private row (P-long
dot products and updates, rows R words apart, so no load of a simdgroup
coalesces). On the M3 the 64-series fit took 358-429 ms.

Here, one block of PROPHET_COOP_TPB threads per series:

  * pass A deals the points out (as TeamFG); pass B gives every accumulator
    to the whole block: each thread folds its own strided points, a
    simdgroup butterfly (shuffle_xor) sums the 32 lanes, lane 0 stores the
    simdgroup's partial, and after one barrier the partials of the NW
    simdgroups are folded in ascending order;
  * the L-BFGS control runs in every SIMDGROUP over that simdgroup's own
    row of vectors, lane l owning coordinates l, l + 32, ...; elementwise
    updates touch only a lane's own coordinates, and every dot product is
    a butterfly, whose result is the same bits in every lane (each step
    adds a pair in both orders, and float addition commutes). The NW
    simdgroups compute the same values, so control stays uniform and every
    barrier is reached by the whole block. A lane's per-pair scalars (rho,
    alpha) live in its own slots.

Same model, priors, start, line search and stopping rules as lbfgs_steps;
the folds' orders differ, so the bits differ: FAST only, Apple only. The
fit is sliced over launches as prophet_fit_team (macOS long-launch rule)."""
from max.gpu.primitives.warp import shuffle_xor
from core.accelerator_target import TARGET_HAS_APPLE_GPU

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, ftz, identical_div, identical_exp, identical_sqrt
from sequence.fit_team import PT_DONE, TEAM_REC, SeqTeam, _ldi, _spend, _sti
from sequence.ops import FP, Args, add, fma3, ld, mul, st, sub
from sequence.prophet import COOP_NT, COOP_PW, MEM, PROPHET_CONSTANT_LOG_SIGMA, PROPHET_COOP_IDN
# the logistic and flat trends (GROW True): the point bodies prophet.mojo's host replay calls
from sequence.prophet import (
    PROPHET_FLAT, PROPHET_LOGISTIC, prophet_grown, prophet_grown_k, prophet_grown_m, prophet_growth_start, prophet_inner,
)

#: the switch: FAST on Apple by default since the M3 A/B (lane
#: apple-fast-prophetspeed 805207038, n=1: prophet synthetic 431 -> 45 ms,
#: taxi-hourly 360 -> 43 ms; forecast_rmse 1.015 -> 1.015, 32.03 -> 32.04).
#: -D MOJOLEARN_PROPHET_COOP_OFF (deleted 2026-11-15) turned it off; the old -D MOJOLEARN_PROPHET_COOP
#: is harmless. IDENTICAL and every other vendor keep prophet_fit_team.
#: lane/fam2-timeseries (2026-10-04): IDENTICAL ON EVERY VENDOR too
#: (PROPHET_COOP_IDN, sequence/prophet.mojo). The fold orders here are a
#: function of the block size and the 32-lane group alone (a thread's
#: strided chain, the shuffle_xor butterfly inside each group of 32, the
#: groups' partials ascending), so NVIDIA, AMD (a 64-lane wavefront holds two
#: groups; offsets of at most 16 stay inside one) and Apple fold the same
#: way, and the host column replays that order (`_coop_fg`, `_dot_coop`).
# TOMBSTONE: MOJOLEARN_PROPHET_COOP_OFF (old path; FAST+Apple default, EXP:537 KEPT on Apple M3 only; NVIDIA/AMD A/B owed) deleted 2026-11-15 by lane/expdel2-30-neural; code recoverable at e39daf79ad.
# Restore: git apply experiments/removed/MOJOLEARN_PROPHET_COOP_OFF.patch
comptime PROPHET_COOP = (
    (
        GLOBAL_NUMERIC_MODE == NUMERIC_FAST
        and TARGET_HAS_APPLE_GPU
    )
    or PROPHET_COOP_IDN
)
#: threads of a series' block on the cooperative path: prophet.mojo's
#: COOP_NT, the host replay's constant, imported so the two never drift
#: (lane/review-fixes)
comptime PROPHET_COOP_TPB = COOP_NT
#: simdgroup width: prophet.mojo's COOP_PW, imported likewise
comptime PW = COOP_PW


def prophet_coop_vrow(P: Int) -> Int:
    """Words of one simdgroup's vector row: th, g, d, thn, gn, q (P each),
    the MEM s / y pairs, each lane's rho and alpha slots."""
    return (6 + 2 * MEM) * P + 2 * MEM * PW


def prophet_coop_priv(P: Int, nt: Int) -> Int:
    """Words of a series' private area: nt thread records, then the NW
    simdgroups' vector rows."""
    return nt * TEAM_REC + (nt // PW) * prophet_coop_vrow(P)


def prophet_coop_shared(N: Int, P: Int, nt: Int) -> Int:
    """Words of a series' shared row: scaled y, residuals, the two weights
    (N each), then NW partial rows of P + 1."""
    return 4 * N + (nt // PW) * (P + 1)


def prophet_growth_shared(N: Int, P: Int, nt: Int) -> Int:
    """`prophet_coop_shared` and the scaled capacity (N) after it, of a logistic or flat fit."""
    return prophet_coop_shared(N, P, nt) + N


@always_inline
def _wsum(v: Float32) -> Float32:
    """The 32 lanes' sum, the same bits in every lane (butterfly)."""
    var s = v
    comptime for k in range(5):
        s = add(s, shuffle_xor(s, UInt32(16 >> k)))
    return s


@always_inline
def _wmax(v: Float32) -> Float32:
    var s = v
    comptime for k in range(5):
        var o = shuffle_xor(s, UInt32(16 >> k))
        s = o if o > s else s
    return s


@always_inline
def _cdot(a: FP, b: FP, P: Int, lane: Int) -> Float32:
    var s = Float32(0.0)
    for i in range(lane, P, PW):
        s = fma3(ld(a, i), ld(b, i), s)
    return _wsum(s)


struct CoopFG[GROW: Bool = False](ImplicitlyCopyable, Movable):
    """-log posterior and gradient over the block (module docstring). th and
    g are the calling simdgroup's vectors; on return g holds the lane's own
    coordinates."""
    var team: SeqTeam
    var lane: Int
    var wid: Int
    var nw: Int
    var t: FP
    var X: FP
    var cp: FP
    var sig: FP
    var N: Int
    var K: Int
    var S: Int
    var tau: Float32
    var mult: Bool
    var y: FP
    var rr: FP
    var wt: FP
    var wb: FP
    var part: FP
    # GROW alone: the growth word and the scaled capacity [N]
    var growth: Int
    var cap: FP

    @always_inline
    def __init__(out self, team: SeqTeam, t: FP, X: FP, cp: FP, sig: FP, N: Int, K: Int, S: Int,
                 tau: Float32, mult: Bool, y: FP, rr: FP, wt: FP, wb: FP, part: FP):
        self.team = team
        self.lane = team.tid % PW
        self.wid = team.tid // PW
        self.nw = team.nt // PW
        self.t = t
        self.X = X
        self.cp = cp
        self.sig = sig
        self.N = N
        self.K = K
        self.S = S
        self.tau = tau
        self.mult = mult
        self.y = y
        self.rr = rr
        self.wt = wt
        self.wb = wb
        self.part = part
        self.growth = 0
        self.cap = t

    @always_inline
    def fg(mut self, th: FP, g: FP) -> Float32:
        var S = self.S
        var K = self.K
        var N = self.N
        var P = 3 + S + K
        var tt = self.t
        var cp = self.cp
        var X = self.X
        var tid = self.team.tid
        var nt = self.team.nt
        # th's coordinates were stored by the simdgroup's lanes
        self.team.sync()
        var k = ld(th, 0)
        var m = ld(th, 1)
        var u = ld(th, 2 + S)
        var sigma = ftz(identical_exp(u))
        var s2 = mul(sigma, sigma)
        var bends = S
        comptime if Self.GROW:
            var line = prophet_inner(self.growth, k, m)
            k = line[0]
            m = line[1]
            if self.growth == PROPHET_FLAT:
                bends = 0
        # pass A: point i's residual and weights
        for i in range(tid, N, nt):
            var ti = ld(tt, i)
            var tr = fma3(k, ti, m)
            for j in range(bends):
                var c = ld(cp, j)
                if ti >= c:
                    tr = fma3(ld(th, 2 + j), sub(ti, c), tr)
            var slope = Float32(1.0)
            comptime if Self.GROW:
                var grown = prophet_grown(self.growth, tr, ld(self.cap, i))
                tr = grown[0]
                slope = grown[1]
            var se = Float32(0.0)
            for q in range(K):
                se = fma3(ld(X, i * K + q), ld(th, 3 + S + q), se)
            var yhat: Float32
            if self.mult:
                yhat = fma3(tr, se, tr)
            else:
                yhat = add(tr, se)
            var r = sub(ld(self.y, i), yhat)
            var w = ftz(identical_div(-r, s2))
            var wt = mul(w, add(Float32(1.0), se)) if self.mult else w
            var wb = mul(w, tr) if self.mult else w
            comptime if Self.GROW:
                wt = mul(wt, slope)
            st(self.rr, i, r)
            st(self.wt, i, wt)
            st(self.wb, i, wb)
        self.team.sync()
        # pass B: every accumulator over the whole block
        var prow = self.part.unsafe_offset(self.wid * (P + 1))
        for j in range(P + 1):
            var acc = Float32(0.0)
            if j == 0:
                for i in range(tid, N, nt):
                    acc = fma3(ld(self.wt, i), ld(tt, i), acc)
            elif j == 1:
                for i in range(tid, N, nt):
                    acc = add(acc, ld(self.wt, i))
            elif j < 2 + S:
                var c = ld(cp, j - 2)
                for i in range(tid, N, nt):
                    var ti = ld(tt, i)
                    if ti >= c:
                        acc = fma3(ld(self.wt, i), sub(ti, c), acc)
            elif j == 2 + S:
                pass
            elif j < P:
                var q = j - 3 - S
                for i in range(tid, N, nt):
                    acc = fma3(ld(self.wb, i), ld(X, i * K + q), acc)
            else:
                for i in range(tid, N, nt):
                    var r = ld(self.rr, i)
                    acc = fma3(r, r, acc)
            acc = _wsum(acc)
            if self.lane == 0:
                st(prow, j, acc)
        self.team.sync()
        var sse = Float32(0.0)
        for w in range(self.nw):
            sse = add(sse, ld(self.part, w * (P + 1) + P))
        # the lane's coordinates: likelihood gradient plus priors
        var fc = Float32(0.0)
        for i in range(self.lane, P, PW):
            var gi = Float32(0.0)
            for w in range(self.nw):
                gi = add(gi, ld(self.part, w * (P + 1) + i))
            comptime if Self.GROW:
                # the two sums over (t, 1) become the gradient of (k, m); a flat trend reads no delta
                if i == 0:
                    var sum_1 = Float32(0.0)
                    for w in range(self.nw):
                        sum_1 = add(sum_1, ld(self.part, w * (P + 1) + 1))
                    gi = prophet_grown_k(self.growth, ld(th, 1), gi, sum_1)
                elif i == 1:
                    gi = prophet_grown_m(self.growth, ld(th, 0), gi)
                elif i < 2 + S and self.growth == PROPHET_FLAT:
                    gi = Float32(0.0)
            var x = ld(th, i)
            if i == 0 or i == 1:
                fc = add(fc, ftz(identical_div(mul(x, x), Float32(50.0))))
                gi = add(gi, ftz(identical_div(x, Float32(25.0))))
            elif i < 2 + S:
                fc = add(fc, ftz(identical_div(abs(x), self.tau)))
                var sg = Float32(0.0)
                if x > Float32(0.0):
                    sg = Float32(1.0)
                elif x < Float32(0.0):
                    sg = Float32(-1.0)
                gi = add(gi, ftz(identical_div(sg, self.tau)))
            elif i == 2 + S:
                gi = sub(add(ftz(identical_div(s2, Float32(0.25))), Float32(N)),
                         ftz(identical_div(sse, s2)))
            else:
                var sq = mul(ld(self.sig, i - 3 - S), ld(self.sig, i - 3 - S))
                fc = add(fc, ftz(identical_div(mul(x, x), mul(Float32(2.0), sq))))
                gi = add(gi, ftz(identical_div(x, sq)))
            st(g, i, gi)
        var f = _wsum(fc)
        # sigma: prior N(0, 0.5), likelihood N log sigma + sse / (2 sigma^2)
        f = add(f, ftz(identical_div(s2, Float32(0.5))))
        f = fma3(Float32(N), u, f)
        f = add(f, ftz(identical_div(sse, mul(Float32(2.0), s2))))
        return f


struct CoopState(ImplicitlyCopyable, Movable):
    var f: Float32
    var npairs: Int
    var head: Int
    var small: Int
    var it: Int
    var done: Bool

    @always_inline
    def __init__(out self, f: Float32):
        self.f = f
        self.npairs = 0
        self.head = 0
        self.small = 0
        self.it = 0
        self.done = False


@always_inline
def lbfgs_coop_steps[GROW: Bool = False](mut fg: CoopFG[GROW], mut s: CoopState, P: Int, th: FP, w: FP,
                     max_iter: Int, budget: Int) -> Int:
    """lbfgs_steps (sequence/prophet.mojo) over a simdgroup's vector row:
    the same iteration, lane-owned coordinates, butterfly dot products."""
    var lane = fg.lane
    var g = w
    var dvec = g.unsafe_offset(P)
    var thn = dvec.unsafe_offset(P)
    var gn = thn.unsafe_offset(P)
    var q = gn.unsafe_offset(P)
    var sm = q.unsafe_offset(P)
    var ym = sm.unsafe_offset(MEM * P)
    var rho = ym.unsafe_offset(MEM * P)
    var al = rho.unsafe_offset(MEM * PW)
    var f = s.f
    var npairs = s.npairs
    var head = s.head
    var small = s.small
    var it = s.it
    var steps = 0
    var finished = True
    while it < max_iter:
        if budget >= 0 and steps >= budget:
            finished = False
            break
        steps += 1
        for i in range(lane, P, PW):
            st(q, i, ld(g, i))
        var idx = head
        for _ in range(npairs):
            idx = (idx - 1 + MEM) % MEM
            var aa = mul(ld(rho, idx * PW + lane), _cdot(sm.unsafe_offset(idx * P), q, P, lane))
            st(al, idx * PW + lane, aa)
            for i in range(lane, P, PW):
                st(q, i, sub(ld(q, i), mul(aa, ld(ym.unsafe_offset(idx * P), i))))
        var gamma = Float32(1.0)
        if npairs > 0:
            var last = (head - 1 + MEM) % MEM
            var yy = _cdot(ym.unsafe_offset(last * P), ym.unsafe_offset(last * P), P, lane)
            if yy > Float32(0.0):
                gamma = ftz(identical_div(_cdot(sm.unsafe_offset(last * P), ym.unsafe_offset(last * P), P, lane), yy))
        else:
            var gg = ftz(identical_sqrt(_cdot(g, g, P, lane)))
            if gg > Float32(1.0):
                gamma = ftz(identical_div(Float32(1.0), gg))
        for i in range(lane, P, PW):
            st(q, i, mul(gamma, ld(q, i)))
        idx = (head - npairs + MEM) % MEM
        for _ in range(npairs):
            var bb = mul(ld(rho, idx * PW + lane), _cdot(ym.unsafe_offset(idx * P), q, P, lane))
            var coef = sub(ld(al, idx * PW + lane), bb)
            for i in range(lane, P, PW):
                st(q, i, fma3(coef, ld(sm.unsafe_offset(idx * P), i), ld(q, i)))
            idx = (idx + 1) % MEM
        for i in range(lane, P, PW):
            st(dvec, i, -ld(q, i))
        var gd = _cdot(g, dvec, P, lane)
        if not (gd < Float32(0.0)):
            for i in range(lane, P, PW):
                st(dvec, i, -ld(g, i))
            gd = -_cdot(g, g, P, lane)
            npairs = 0
        var step = Float32(1.0)
        var fnew = Float32(0.0)
        var ok = False
        for _ in range(40):
            for i in range(lane, P, PW):
                st(thn, i, fma3(step, ld(dvec, i), ld(th, i)))
            fnew = fg.fg(thn, gn)
            if fnew <= fma3(mul(Float32(1e-4), step), gd, f):
                ok = True
                break
            step = mul(step, Float32(0.5))
        it += 1
        if not ok:
            break
        for i in range(lane, P, PW):
            st(q, i, sub(ld(thn, i), ld(th, i)))
            st(dvec, i, sub(ld(gn, i), ld(g, i)))
        var sy = _cdot(q, dvec, P, lane)
        if sy > Float32(1e-12):
            var slot = head
            for i in range(lane, P, PW):
                st(sm.unsafe_offset(slot * P), i, ld(q, i))
                st(ym.unsafe_offset(slot * P), i, ld(dvec, i))
            st(rho, slot * PW + lane, ftz(identical_div(Float32(1.0), sy)))
            head = (head + 1) % MEM
            if npairs < MEM:
                npairs += 1
        var fscale = abs(f)
        if abs(fnew) > fscale:
            fscale = abs(fnew)
        if fscale < Float32(1.0):
            fscale = Float32(1.0)
        var df = sub(f, fnew)
        var gl = Float32(0.0)
        for i in range(lane, P, PW):
            st(th, i, ld(thn, i))
            var gv = ld(gn, i)
            st(g, i, gv)
            if abs(gv) > gl:
                gl = abs(gv)
        f = fnew
        var gmax = _wmax(gl)
        if gmax < Float32(1e-5):
            break
        if df <= mul(Float32(1e-7), fscale):
            small += 1
            if small >= 3:
                break
        else:
            small = 0
    s.f = f
    s.npairs = npairs
    s.head = head
    s.small = small
    s.it = it
    s.done = finished
    return steps


@always_inline
def prophet_fit_coop[GROW: Bool = False](slot: Int, team: SeqTeam, a: Args):
    """prophet_fit_team's contract (arguments, outputs, slicing, done flags)
    on the cooperative path: p7 shared rows [G, i11]
    (prophet_coop_shared), p8 private areas [G, i10] (prophet_coop_priv,
    zero before a group's first launch). Thread record: 0 phase, 1 y scale,
    2 f, 3 npairs, 4 head, 5 small, 6 iterations. GROW: a logistic or flat
    trend, `op_prophet_growth_fit`'s arguments beside (i6 growth, p10 cap,
    p11 floor) and rows of prophet_growth_shared; the host's
    `op_prophet_growth_fit` replays it."""
    var b = a.i8 + slot
    var N = a.i0
    var K = a.i1
    var S = a.i2
    var P = 3 + S + K
    var nt = team.nt
    var lane = team.tid % PW
    var wid = team.tid // PW
    var nw = nt // PW
    var y = a.p0.unsafe_offset(b * N)
    var sh = a.p7.unsafe_offset(slot * a.i11)
    var ys = sh
    var rr = ys.unsafe_offset(N)
    var wt = rr.unsafe_offset(N)
    var wb = wt.unsafe_offset(N)
    var part = wb.unsafe_offset(N)
    var area = a.p8.unsafe_offset(slot * a.i10)
    var rec = area.unsafe_offset(team.tid * TEAM_REC)
    var th = area.unsafe_offset(nt * TEAM_REC).unsafe_offset(wid * prophet_coop_vrow(P))
    var w = th.unsafe_offset(P)
    var fg = CoopFG[GROW](team, a.p1, a.p2, a.p3, a.p4, N, K, S, a.f0, a.i3 != 0, ys, rr, wt, wb, part)
    var cap = part.unsafe_offset(nw * (P + 1))
    comptime if GROW:
        fg.growth = a.i6
        fg.cap = cap
    var phase = _ldi(rec, 0)
    var left = a.i9
    while phase < PT_DONE and left != 0:
        if phase == 0:
            var mx = Float32(0.0)
            # 1 once a point differs from the first (PROPHET_CONSTANT_LOG_SIGMA): folded with the maximum below,
            # at part[nw + wid] (part holds nw (P + 1) words, P >= 3)
            var differs = Float32(0.0)
            var y_first = ld(y, 0)
            for i in range(team.tid, N, nt):
                var yi = ld(y, i)
                if yi != y_first:
                    differs = Float32(1.0)
                comptime if GROW:
                    if a.i6 == PROPHET_LOGISTIC:
                        yi = sub(yi, ld(a.p11, i))
                        differs = Float32(1.0)  # a constant series is fitted too (Prophet's `fit`)
                var v = abs(yi)
                if v > mx:
                    mx = v
            mx = _wmax(mx)
            differs = _wmax(differs)
            if lane == 0:
                st(part, wid, mx)
                st(part, nw + wid, differs)
            team.sync()
            var scale = Float32(0.0)
            var constant = True
            for ww in range(nw):
                var v = ld(part, ww)
                if v > scale:
                    scale = v
                if ld(part, nw + ww) != Float32(0.0):
                    constant = False
            if scale == Float32(0.0):
                scale = Float32(1.0)
            var total = Float32(0.0)  # a flat trend's: the scaled values' sum (prophet.mojo `_mean_coop` replays it)
            for i in range(team.tid, N, nt):
                comptime if GROW:
                    if a.i6 == PROPHET_LOGISTIC:
                        var low = ld(a.p11, i)
                        st(ys, i, ftz(identical_div(sub(ld(y, i), low), scale)))
                        st(cap, i, ftz(identical_div(sub(ld(a.p10, i), low), scale)))
                    else:
                        var scaled = ftz(identical_div(ld(y, i), scale))
                        st(ys, i, scaled)
                        st(cap, i, Float32(0.0))
                        total = add(total, scaled)
                else:
                    st(ys, i, ftz(identical_div(ld(y, i), scale)))
            comptime if GROW:
                total = _wsum(total)
                if lane == 0:  # (words of part that no thread reads before the barrier: it holds 4 nw or more)
                    st(part, 2 * nw + wid, total)
            team.sync()
            var t0 = ld(a.p1, 0)
            var t1 = ld(a.p1, N - 1)
            var k = Float32(0.0)
            var m = Float32(0.0)
            comptime if GROW:
                var y0 = ld(ys, 0)
                if a.i6 == PROPHET_FLAT:  # the mean
                    y0 = Float32(0.0)
                    for ww in range(nw):
                        y0 = add(y0, ld(part, 2 * nw + ww))
                    y0 = ftz(identical_div(y0, Float32(N)))
                var start = prophet_growth_start(a.i6, y0, ld(ys, N - 1), ld(cap, 0), ld(cap, N - 1), sub(t1, t0))
                k = start[0]
                m = start[1]
            else:
                if t1 != t0:
                    k = ftz(identical_div(sub(ld(ys, N - 1), ld(ys, 0)), sub(t1, t0)))
                m = sub(ld(ys, 0), mul(k, t0))
            for j in range(lane, P, PW):
                var v = Float32(0.0)
                if j == 0:
                    v = k
                elif j == 1:
                    v = m
                st(th, j, v)
            var s = CoopState(fg.fg(th, w))
            rec.unsafe_store(1, scale)
            rec.unsafe_store(2, s.f)
            _sti(rec, 3, s.npairs)
            _sti(rec, 4, s.head)
            _sti(rec, 5, s.small)
            _sti(rec, 6, s.it)
            phase = 1
            if constant:
                # the start is the answer (every thread read the same words: the phase stays uniform); log sigma's
                # own lane stores it
                if lane == (2 + S) % PW:
                    st(th, 2 + S, PROPHET_CONSTANT_LOG_SIGMA)
                phase = 2
            left = _spend(left, 1)
        elif phase == 1:
            var s = CoopState(rec.unsafe_load(2))
            s.npairs = _ldi(rec, 3)
            s.head = _ldi(rec, 4)
            s.small = _ldi(rec, 5)
            s.it = _ldi(rec, 6)
            var used = lbfgs_coop_steps[GROW](fg, s, P, th, w, a.i5, left)
            rec.unsafe_store(2, s.f)
            _sti(rec, 3, s.npairs)
            _sti(rec, 4, s.head)
            _sti(rec, 5, s.small)
            _sti(rec, 6, s.it)
            left = _spend(left, used)
            if s.done:
                phase = 2
            else:
                left = 0
        else:
            # th's coordinates were stored by the lead simdgroup's lanes
            team.sync()
            if team.lead():
                for j in range(P):
                    st(a.p5, b * P + j, ld(th, j))
                var info = a.p6.unsafe_offset(b * 4)
                st(info, 0, rec.unsafe_load(1))
                st(info, 1, rec.unsafe_load(2))
                st(info, 2, Float32(_ldi(rec, 6)))
                st(info, 3, Float32(0.0))
            phase = PT_DONE
    _sti(rec, 0, phase)
    if team.lead():
        a.p9.unsafe_store(slot, Float32(1.0) if phase == PT_DONE else Float32(0.0))
