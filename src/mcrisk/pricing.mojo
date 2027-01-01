# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Monte Carlo option pricing under geometric Brownian motion (lane nf-montecarlo, 2026-12-01): European, Asian
(arithmetic and geometric average), barrier (up / down, in / out, discretely monitored) and American by least-squares
Monte Carlo (Longstaff and Schwartz, 2001).

THE PATHS are the exact GBM scheme of mcrisk/paths.mojo under the pricing measure: S' = S exp((r - q - sigma^2 / 2) dt
+ sigma sqrt(dt) z), the draws of path unit u in step k the `mc_normal_at` layout (normal k of unit u, purpose
MC_PURPOSE_PATH). With `antithetic`, unit u prices the pair (z, -z): its payoff is (f(z) + f(-z)) / 2, and the
estimate's standard error is over the pairs.

THE MEAN (the hazard row: a mean over paths must not depend on the launch): every unit writes (y, y^2); the two
columns are folded by the fixed-order tree of mcrisk/reduce.mojo; `price_finish` turns (sum, square sum, units) into
the price and its standard error, sqrt((sum2 - n mean^2) / (n - 1) / n) (a negative variance from rounding reads 0).

PINNED PATH DECISIONS:
  - the Asian average is over the n_steps monitoring dates t_1 .. t_n (not t_0); the geometric average is
    S0 exp(mean of the cumulative log increments), the arithmetic one the mean of the S_k, each summed ascending in k.
  - a barrier is monitored at t_0 .. t_n inclusive (a spot already across the barrier has hit it); TIE RULE: S == B
    is a hit (up: S >= B, down: S <= B). An out option pays the rebate at expiry when hit; an in option pays it at
    expiry when not hit.

LEAST-SQUARES MONTE CARLO (the hazard row: an exercise decision flips on one bit). The paths are stored (n_paths,
n_steps + 1). Each path's cash flow starts as its payoff at expiry (exercise date n). At each date k = n - 1 down to
1 (a driver loop over the exercise dates):
  1. every in-the-money path (payoff at k > 0; TIE RULE: a zero payoff is out of the money) writes its basis row
     x = S_k / K: (1, x, x^2, x^3, x^4, y, x y, x^2 y), y its cash flow discounted to k (the table e^{-r dt j} built
     once per call); out-of-the-money paths write zeros;
  2. the eight sums are the fixed-order tree sum of those rows;
  3. ONE unit solves the 3 x 3 normal equations [s0 s1 s2; s1 s2 s3; s2 s3 s4] beta = (t0, t1, t2) by Gaussian
     elimination without pivoting, in the written order; fewer than 3 in-the-money paths or a pivot below
     LSM_PIVOT_MIN (relative to its diagonal's start) gives NO regression at this date: nobody exercises;
  4. every in-the-money path exercises when its payoff is STRICTLY above the fitted continuation
     beta0 + beta1 x + beta2 x^2 (TIE RULE: equal continues); an exercise sets its cash flow to the payoff and its
     exercise date to k.
The price is the mean of the cash flows discounted to 0 (per antithetic pair when asked); when the payoff of
exercising at t_0 is above that mean, the price is that payoff and the standard error 0.
"""
from mcrisk.arith import FPtr, IPtr, mc_m, mc_q, mc_a, mc_s, mc_exp, mc_sqrt, mc_pos
from mcrisk.streams import McSeed, mc_normal_pair, MC_PURPOSE_PATH

comptime PR_EUROPEAN = 0
comptime PR_ASIAN_ARITH = 1
comptime PR_ASIAN_GEO = 2
comptime PR_BARRIER = 3

comptime BAR_UP_OUT = 0
comptime BAR_UP_IN = 1
comptime BAR_DOWN_OUT = 2
comptime BAR_DOWN_IN = 3

#: The words of one least-squares basis row.
comptime LSM_COLS = 8
#: The regression's state block: beta0, beta1, beta2, ok (1 or 0).
comptime LSM_BETA_WORDS = 4
#: A pivot at or below this fraction of its diagonal's starting value refuses the date's regression.
comptime LSM_PIVOT_MIN = Float32(1.0e-6)


@fieldwise_init
struct PriceParams(Copyable, Movable):
    """The per-call words of a Monte Carlo price (computed once on the host by `price_params`)."""
    var kind: Int
    var n_steps: Int
    var antithetic: Bool
    var barrier_kind: Int
    var cp: Float32
    var s0: Float32
    var k: Float32
    var drift_x: Float32   # (r - q - sigma^2 / 2) dt
    var vol_x: Float32     # sigma sqrt(dt)
    var disc: Float32      # e^{-r T}
    var barrier: Float32
    var rebate: Float32


def price_params(kind: Int, n_steps: Int, antithetic: Bool, barrier_kind: Int, cp: Float32, s0: Float32, k: Float32,
                 t: Float32, r: Float32, sigma: Float32, q: Float32, barrier: Float32, rebate: Float32) -> PriceParams:
    var dt = mc_q(t, Float32(n_steps))
    var drift_x = mc_m(mc_s(mc_s(r, q), mc_m(Float32(0.5), mc_m(sigma, sigma))), dt)
    var vol_x = mc_m(sigma, mc_sqrt(dt))
    var disc = mc_exp(-mc_m(r, t))
    return PriceParams(kind, n_steps, antithetic, barrier_kind, cp, s0, k, drift_x, vol_x, disc, barrier, rebate)


@always_inline
def vanilla(cp: Float32, s: Float32, k: Float32) -> Float32:
    """max(cp (S - K), 0), +0 at the money."""
    return mc_pos(mc_m(cp, mc_s(s, k)))


@always_inline
def _hit(prm: PriceParams, s: Float32) -> Bool:
    if prm.barrier_kind == BAR_UP_OUT or prm.barrier_kind == BAR_UP_IN:
        return s >= prm.barrier
    return s <= prm.barrier


struct PricePath(Copyable, Movable):
    """One path under way: its price, and what its payoff reads of the dates before."""
    var s: Float32
    var acc: Float32
    var cum: Float32
    var hit: Bool

    @always_inline
    def __init__(out self, prm: PriceParams):
        self.s = prm.s0
        self.acc = Float32(0)
        self.cum = Float32(0)
        self.hit = prm.kind == PR_BARRIER and _hit(prm, prm.s0)

    @always_inline
    def step(mut self, prm: PriceParams, z: Float32):
        """The next monitoring date, by its normal z."""
        var inc = mc_a(prm.drift_x, mc_m(prm.vol_x, z))
        self.s = mc_m(self.s, mc_exp(inc))
        if prm.kind == PR_ASIAN_ARITH:
            self.acc = mc_a(self.acc, self.s)
        elif prm.kind == PR_ASIAN_GEO:
            self.cum = mc_a(self.cum, inc)
            self.acc = mc_a(self.acc, self.cum)
        elif prm.kind == PR_BARRIER:
            self.hit = self.hit or _hit(prm, self.s)

    @always_inline
    def payoff(self, prm: PriceParams) -> Float32:
        """The discounted payoff after the last date."""
        var payoff: Float32
        if prm.kind == PR_ASIAN_ARITH:
            payoff = vanilla(prm.cp, mc_q(self.acc, Float32(prm.n_steps)), prm.k)
        elif prm.kind == PR_ASIAN_GEO:
            payoff = vanilla(prm.cp, mc_m(prm.s0, mc_exp(mc_q(self.acc, Float32(prm.n_steps)))), prm.k)
        elif prm.kind == PR_BARRIER:
            var out_kind = prm.barrier_kind == BAR_UP_OUT or prm.barrier_kind == BAR_DOWN_OUT
            var live = (not self.hit) if out_kind else self.hit
            payoff = vanilla(prm.cp, self.s, prm.k) if live else prm.rebate
        else:
            payoff = vanilla(prm.cp, self.s, prm.k)
        return mc_m(prm.disc, payoff)


@always_inline
def price_unit(prm: PriceParams, seed: McSeed, y: FPtr, u: Int):
    """Unit u: its discounted payoff (the antithetic pair's mean when asked) and its square into y[u, 0:2]. The pair walks
    its dates together: their normals are made once and read with both signs."""
    var path = PricePath(prm)
    var mirror = PricePath(prm)  # (the antithetic path)
    var z1 = Float32(0)
    for k in range(prm.n_steps):  # the path's monitoring dates (a recurrence)
        var z = z1
        if (k & 1) == 0:
            var zz = mc_normal_pair(seed, MC_PURPOSE_PATH, u, k // 2)
            z = zz[0]
            z1 = zz[1]
        path.step(prm, mc_m(Float32(1), z))
        if prm.antithetic:
            mirror.step(prm, mc_m(Float32(-1), z))
    var v = path.payoff(prm)
    if prm.antithetic:
        v = mc_m(Float32(0.5), mc_a(v, mirror.payoff(prm)))
    y[unsafe_offset=2 * u] = v
    y[unsafe_offset=2 * u + 1] = mc_m(v, v)


@always_inline
def price_finish(total: Float32, total2: Float32, units: Int) -> Tuple[Float32, Float32]:
    """(price, standard error) of `units` unit payoffs from their sum and square sum (units >= 2)."""
    var n = Float32(units)
    var mean = mc_q(total, n)
    var var_ = mc_q(mc_s(total2, mc_m(n, mc_m(mean, mean))), Float32(units - 1))
    var se = mc_sqrt(mc_q(mc_pos(var_), n))
    return (mean, se)


# ---------------------------------------------------------------- least-squares Monte Carlo
@always_inline
def lsm_path_unit(prm: PriceParams, seed: McSeed, spath: FPtr, cash: FPtr, tau: IPtr, u: Int):
    """Unit u, path p = u: its n_steps + 1 prices into spath[p, :], its expiry payoff into cash[p] and its date n into tau[p].
    With antithetic paths unit u is the two paths 2u and 2u + 1, which read its normals, made once, with signs +1 and -1."""
    var both = prm.antithetic
    var p = 2 * u if both else u
    var w = prm.n_steps + 1
    var s = prm.s0
    var mirror = prm.s0  # (the antithetic path's price)
    spath[unsafe_offset=p * w] = s
    if both:
        spath[unsafe_offset=(p + 1) * w] = mirror
    var z1 = Float32(0)
    for k in range(prm.n_steps):  # the path's dates (a recurrence)
        var z = z1
        if (k & 1) == 0:
            var zz = mc_normal_pair(seed, MC_PURPOSE_PATH, u, k // 2)
            z = zz[0]
            z1 = zz[1]
        if both:
            mirror = mc_m(mirror, mc_exp(mc_a(prm.drift_x, mc_m(prm.vol_x, mc_m(Float32(-1), z)))))
            spath[unsafe_offset=(p + 1) * w + k + 1] = mirror
        s = mc_m(s, mc_exp(mc_a(prm.drift_x, mc_m(prm.vol_x, mc_m(Float32(1), z)))))
        spath[unsafe_offset=p * w + k + 1] = s
    if both:
        cash[unsafe_offset=p + 1] = vanilla(prm.cp, mirror, prm.k)
        tau[unsafe_offset=p + 1] = Int32(prm.n_steps)
    cash[unsafe_offset=p] = vanilla(prm.cp, s, prm.k)
    tau[unsafe_offset=p] = Int32(prm.n_steps)


def lsm_disc_table(r: Float32, t: Float32, n_steps: Int) -> List[Float32]:
    """e^{-r dt j} for j = 0 .. n_steps, once per call on the host (both columns read these words)."""
    var dt = mc_q(t, Float32(n_steps))
    var table = List[Float32](length=n_steps + 1, fill=Float32(1))
    for j in range(1, n_steps + 1):  # small-loop(the exercise dates: one exp each, once per call)
        table[j] = mc_exp(-mc_m(r, mc_m(dt, Float32(j))))
    return table^


@always_inline
def lsm_basis_unit(prm: PriceParams, spath: FPtr, cash: FPtr, tau: IPtr, disc: FPtr, rows: FPtr, k: Int, p: Int):
    """Path p at date k: its basis row (module docstring step 1)."""
    var w = prm.n_steps + 1
    var s = spath[unsafe_offset=p * w + k]
    var ex = vanilla(prm.cp, s, prm.k)
    var at = p * LSM_COLS
    if ex > Float32(0):
        var x = mc_q(s, prm.k)
        var x2 = mc_m(x, x)
        var y = mc_m(cash[unsafe_offset=p], disc[unsafe_offset=Int(tau[unsafe_offset=p]) - k])
        rows[unsafe_offset=at] = Float32(1)
        rows[unsafe_offset=at + 1] = x
        rows[unsafe_offset=at + 2] = x2
        rows[unsafe_offset=at + 3] = mc_m(x2, x)
        rows[unsafe_offset=at + 4] = mc_m(x2, x2)
        rows[unsafe_offset=at + 5] = y
        rows[unsafe_offset=at + 6] = mc_m(x, y)
        rows[unsafe_offset=at + 7] = mc_m(x2, y)
    else:
        for j in range(LSM_COLS):  # the row's words
            rows[unsafe_offset=at + j] = Float32(0)


@always_inline
def lsm_solve_unit(sums: FPtr, sb: Int, beta: FPtr):
    """The one regression of a date (module docstring step 3): beta[0:3] and beta[3] = 1 (ok) or 0 (none)."""
    var s0 = sums[unsafe_offset=sb]
    var s1 = sums[unsafe_offset=sb + 1]
    var s2 = sums[unsafe_offset=sb + 2]
    var s3 = sums[unsafe_offset=sb + 3]
    var s4 = sums[unsafe_offset=sb + 4]
    var t0 = sums[unsafe_offset=sb + 5]
    var t1 = sums[unsafe_offset=sb + 6]
    var t2 = sums[unsafe_offset=sb + 7]
    beta[unsafe_offset=0] = Float32(0)
    beta[unsafe_offset=1] = Float32(0)
    beta[unsafe_offset=2] = Float32(0)
    beta[unsafe_offset=3] = Float32(0)
    if s0 < Float32(3):
        return
    # elimination of column 0 (pivot s0)
    var l1 = mc_q(s1, s0)
    var l2 = mc_q(s2, s0)
    var a11 = mc_s(s2, mc_m(l1, s1))
    var a12 = mc_s(s3, mc_m(l1, s2))
    var b1 = mc_s(t1, mc_m(l1, t0))
    var a21 = mc_s(s3, mc_m(l2, s1))
    var a22 = mc_s(s4, mc_m(l2, s2))
    var b2 = mc_s(t2, mc_m(l2, t0))
    if not (a11 > mc_m(LSM_PIVOT_MIN, s2)):
        return
    # elimination of column 1 (pivot a11)
    var l21 = mc_q(a21, a11)
    var c22 = mc_s(a22, mc_m(l21, a12))
    var c2 = mc_s(b2, mc_m(l21, b1))
    if not (c22 > mc_m(LSM_PIVOT_MIN, s4)):
        return
    var x2 = mc_q(c2, c22)
    var x1 = mc_q(mc_s(b1, mc_m(a12, x2)), a11)
    var x0 = mc_q(mc_s(mc_s(t0, mc_m(s1, x1)), mc_m(s2, x2)), s0)
    beta[unsafe_offset=0] = x0
    beta[unsafe_offset=1] = x1
    beta[unsafe_offset=2] = x2
    beta[unsafe_offset=3] = Float32(1)


@always_inline
def lsm_decide_unit(prm: PriceParams, spath: FPtr, cash: FPtr, tau: IPtr, beta: FPtr, k: Int, p: Int):
    """Path p at date k: exercise when in the money and the payoff is strictly above the continuation."""
    if beta[unsafe_offset=3] == Float32(0):
        return
    var s = spath[unsafe_offset=p * (prm.n_steps + 1) + k]
    var ex = vanilla(prm.cp, s, prm.k)
    if not (ex > Float32(0)):
        return
    var x = mc_q(s, prm.k)
    var cont = mc_a(mc_a(beta[unsafe_offset=0], mc_m(beta[unsafe_offset=1], x)), mc_m(beta[unsafe_offset=2], mc_m(x, x)))
    if ex > cont:
        cash[unsafe_offset=p] = ex
        tau[unsafe_offset=p] = Int32(k)


@always_inline
def lsm_final_unit(prm: PriceParams, cash: FPtr, tau: IPtr, disc: FPtr, y: FPtr, u: Int):
    """Unit u (a path, or an antithetic pair 2u, 2u + 1): its cash flow discounted to 0 and its square into
    y[u, 0:2]."""
    var v: Float32
    if prm.antithetic:
        var a = mc_m(cash[unsafe_offset=2 * u], disc[unsafe_offset=Int(tau[unsafe_offset=2 * u])])
        var b = mc_m(cash[unsafe_offset=2 * u + 1], disc[unsafe_offset=Int(tau[unsafe_offset=2 * u + 1])])
        v = mc_m(Float32(0.5), mc_a(a, b))
    else:
        v = mc_m(cash[unsafe_offset=u], disc[unsafe_offset=Int(tau[unsafe_offset=u])])
    y[unsafe_offset=2 * u] = v
    y[unsafe_offset=2 * u + 1] = mc_m(v, v)
