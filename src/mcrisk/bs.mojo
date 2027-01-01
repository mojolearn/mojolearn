# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Closed-form Black-Scholes(-Merton) prices, the analytical Greeks and the implied volatility (lane nf-montecarlo,
2026-12-01). These are also the family's test oracles: the Monte Carlo European price converges to `bs_value`.

ONE BODY. `bs_fixed` computes what no sigma moves (the discounted spot and strike, log(S / K), sqrt t) and `bs_core` d1
and d2 from it; the price, every Greek and every step of the implied-volatility root finder read that one core. The device kernel and the
host column call `bs_unit` / `iv_unit` (mcrisk/units.mojo), which call these bodies.

    d1 = (log(S / K) + (r - q + sigma^2 / 2) t) / (sigma sqrt t)      d2 = d1 - sigma sqrt t
    price = cp (S e^{-q t} N(cp d1) - K e^{-r t} N(cp d2))          cp = +1 call, -1 put

THE GREEKS follow py_vollib's analytical Greeks (`py_vollib.black_scholes_merton.greeks.analytical`): delta and gamma
per unit of the underlying, vega and rho per one percentage point (times 0.01), theta per calendar day (divided by
365). Every product is a pinned product, every quotient `identical_div`, so the same words come out on every column.

IMPLIED VOLATILITY (the hazard row: a root finder that can stop one step apart). A safeguarded Newton iteration on
sigma in the bracket [IV_LO, IV_HI], PINNED:
  - the bounds of a price are refused as a status, never iterated: price < intrinsic (max(cp (S e^{-qt} - K e^{-rt}),
    0)) is IV_BELOW_INTRINSIC, price >= the upper bound (S e^{-qt} for a call, K e^{-rt} for a put) is IV_ABOVE_MAX;
    both answer NaN.
  - the start is Brenner-Subrahmanyam, sqrt(2 pi / t) price / S, put into the bracket (a start outside it takes the
    bracket's midpoint).
  - each iteration: f = price(sigma) - target. f == 0 stops (converged). f > 0 moves the upper end to sigma, otherwise
    the lower end (TIE RULE: f < 0 and f == -0 both move the lower end). The Newton step sigma - f / vega is taken
    when vega > IV_MIN_VEGA and the step lands strictly inside the bracket; otherwise the bracket's midpoint
    lo + (hi - lo) / 2.
  - STOPPING TEST: |next - sigma| <= tol (the caller's tol, a float32 word; `<=` so a step of exactly tol stops).
    After maxiter iterations without stopping the answer is NaN with status IV_NO_CONVERGENCE.
Every comparison reads words the identical seams produced, so the iteration count and the answer are the same on
every column.
"""
from mcrisk.arith import (
    mc_m, mc_q, mc_a, mc_s, mc_exp, mc_log, mc_sqrt, mc_ncdf, mc_npdf, mc_pos, mc_nan, MC_SQRT_2PI,
)

comptime BS_PRICE = 0
comptime BS_DELTA = 1
comptime BS_GAMMA = 2
comptime BS_VEGA = 3
comptime BS_THETA = 4
comptime BS_RHO = 5
comptime BS_WHAT_MAX = 5

comptime IV_OK = 0
comptime IV_BELOW_INTRINSIC = 1
comptime IV_ABOVE_MAX = 2
comptime IV_NO_CONVERGENCE = 3

#: The bracket of the implied-volatility search (annualised volatility).
comptime IV_LO = Float32(1.0e-6)
comptime IV_HI = Float32(10.0)
#: Below this vega (per unit of volatility) a Newton step is not taken; the bisection step is.
comptime IV_MIN_VEGA = Float32(1.0e-12)


@fieldwise_init
struct BsFixed(Copyable, Movable):
    """The words of one option that no sigma moves: an implied volatility's iterations read them, none makes them again."""
    var cp: Float32       # +1 call, -1 put
    var t: Float32
    var sqt: Float32      # sqrt(t)
    var ratio: Float32    # log(S / K)
    var carry: Float32    # r - q
    var sf: Float32       # S e^{-q t}
    var kf: Float32       # K e^{-r t}


@always_inline
def bs_fixed(cp: Float32, s: Float32, k: Float32, t: Float32, r: Float32, q: Float32) -> BsFixed:
    var sf = mc_m(s, mc_exp(-mc_m(q, t)))
    var kf = mc_m(k, mc_exp(-mc_m(r, t)))
    return BsFixed(cp, t, mc_sqrt(t), mc_log(mc_q(s, k)), mc_s(r, q), sf, kf)


@fieldwise_init
struct BsCore(Copyable, Movable):
    """The shared words of one (cp, S, K, t, r, sigma, q). The normal words of d1 and d2 are made where they are read: a
    price needs two distribution values and no density, a vega the density alone."""
    var cp: Float32       # +1 call, -1 put
    var sqt: Float32      # sqrt(t)
    var d1: Float32
    var d2: Float32
    var sf: Float32       # S e^{-q t}
    var kf: Float32       # K e^{-r t}


@always_inline
def bs_core(f: BsFixed, sig: Float32) -> BsCore:
    var vs = mc_m(sig, f.sqt)
    var half_var = mc_m(Float32(0.5), mc_m(sig, sig))
    var drift = mc_m(mc_a(f.carry, half_var), f.t)
    var d1 = mc_q(mc_a(f.ratio, drift), vs)
    var d2 = mc_s(d1, vs)
    return BsCore(f.cp, f.sqt, d1, d2, f.sf, f.kf)


@always_inline
def bs_price_of(c: BsCore) -> Float32:
    """The price. In the money (cp (S e^{-qt} - K e^{-rt}) > 0) it is the out-of-the-money twin plus that forward
    intrinsic (put-call parity): the twin's two terms are small, its normal tails come from `mc_ncdf` (the lower tail with its own digits), and the
    forward intrinsic does not depend on sigma, so the price's sigma-dependent words keep their digits. The direct
    form subtracts two words near S whose rounding (a few ulps of S) moved the implied volatility of a deep
    in-the-money option by 3e-4 (mcrisk_bs implied row 30: S 100, K 90, t 0.1, vega 0.046)."""
    var fwd = mc_m(c.cp, mc_s(c.sf, c.kf))
    var twin = fwd > Float32(0)
    var side = -c.cp if twin else c.cp
    var o1 = mc_ncdf(mc_m(side, c.d1))
    var o2 = mc_ncdf(mc_m(side, c.d2))
    var direct = mc_m(side, mc_s(mc_m(c.sf, o1), mc_m(c.kf, o2)))
    return mc_a(direct, fwd) if twin else direct


@always_inline
def bs_vega_raw(c: BsCore) -> Float32:
    """dPrice / dsigma per unit of volatility: S e^{-qt} n(d1) sqrt(t)."""
    return mc_m(mc_m(c.sf, mc_npdf(c.d1)), c.sqt)


@always_inline
def bs_value(what: Int, cp: Float32, s: Float32, k: Float32, t: Float32, r: Float32, sig: Float32,
             q: Float32) -> Float32:
    """The price or one Greek (BS_* code) of one option."""
    var c = bs_core(bs_fixed(cp, s, k, t, r, q), sig)
    if what == BS_PRICE:
        return bs_price_of(c)
    if what == BS_VEGA:
        return mc_m(bs_vega_raw(c), Float32(0.01))
    # the normal words the other Greeks read, each where it is read at all
    var pdf1 = mc_npdf(c.d1) if what == BS_GAMMA or what == BS_THETA else Float32(0)            # n(d1)
    var nd1 = mc_ncdf(mc_m(cp, c.d1)) if what == BS_DELTA or what == BS_THETA else Float32(0)   # N(cp d1)
    var nd2 = mc_ncdf(mc_m(cp, c.d2)) if what == BS_THETA or what == BS_RHO else Float32(0)     # N(cp d2)
    if what == BS_DELTA:
        # cp e^{-qt} N(cp d1) = cp (S e^{-qt} / S) N(cp d1)
        return mc_m(cp, mc_m(mc_q(c.sf, s), nd1))
    if what == BS_GAMMA:
        return mc_q(mc_m(mc_q(c.sf, s), pdf1), mc_m(s, mc_m(sig, c.sqt)))
    if what == BS_THETA:
        var decay = -mc_q(mc_m(mc_m(c.sf, pdf1), sig), mc_m(Float32(2), c.sqt))
        var carry_r = mc_m(cp, mc_m(r, mc_m(c.kf, nd2)))
        var carry_q = mc_m(cp, mc_m(q, mc_m(c.sf, nd1)))
        return mc_q(mc_a(mc_s(decay, carry_r), carry_q), Float32(365))
    # BS_RHO
    return mc_m(mc_m(cp, mc_m(mc_m(c.kf, t), nd2)), Float32(0.01))


@always_inline
def bs_implied_vol(cp: Float32, target: Float32, s: Float32, k: Float32, t: Float32, r: Float32, q: Float32,
                   tol: Float32, maxiter: Int) -> Tuple[Float32, Int32]:
    """The volatility whose price is `target`, and its status (IV_*). See the module docstring for the pinned
    iteration."""
    var fixed = bs_fixed(cp, s, k, t, r, q)
    var intrinsic = mc_pos(mc_m(cp, mc_s(fixed.sf, fixed.kf)))
    var upper = fixed.sf if cp > Float32(0) else fixed.kf
    if not (target >= intrinsic):
        return (mc_nan(), Int32(IV_BELOW_INTRINSIC))
    if not (target < upper):
        return (mc_nan(), Int32(IV_ABOVE_MAX))
    var lo = IV_LO
    var hi = IV_HI
    var sig = mc_q(mc_m(mc_sqrt(mc_q(mc_m(MC_SQRT_2PI, MC_SQRT_2PI), t)), target), s)
    if not (sig > lo and sig < hi):
        sig = mc_a(lo, mc_m(mc_s(hi, lo), Float32(0.5)))
    for _ in range(maxiter):  # the pinned iteration: at most maxiter steps, the stopping test below
        var c = bs_core(fixed, sig)
        var f = mc_s(bs_price_of(c), target)
        if f == Float32(0):
            return (sig, Int32(IV_OK))
        if f > Float32(0):
            hi = sig
        else:
            lo = sig
        var v = bs_vega_raw(c)
        var nxt = sig
        var newton = v > IV_MIN_VEGA
        if newton:
            nxt = mc_s(sig, mc_q(f, v))
            newton = nxt > lo and nxt < hi
        if not newton:
            nxt = mc_a(lo, mc_m(mc_s(hi, lo), Float32(0.5)))
        if abs(mc_s(nxt, sig)) <= tol:
            return (nxt, Int32(IV_OK))
        sig = nxt
    return (mc_nan(), Int32(IV_NO_CONVERGENCE))
