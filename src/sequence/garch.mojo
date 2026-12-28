# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GARCH(p, o, q) with normal, Student-t, skewed t or generalized errors, a
power, and a zero, constant or regression mean, as the arch
package states it (`arch/univariate/volatility.py` `GARCH`: `backcast`,
`variance_bounds`, `starting_values`, `bounds`, `_analytic_forecast`;
`arch/univariate/recursions_python.py` `garch_recursion`, `bounds_check`,
`ewma_recursion`; `arch/univariate/distribution.py` `Normal.loglikelihood`):
the variance recursion with backcasting and the EWMA variance bounds, the
starting-value grid, and the Gaussian log-likelihood. Float32, one series per
element.

The optimiser is ours: arch maximises by SciPy's SLSQP under the linear
constraint sum(alpha) + sum(gamma) / 2 + sum(beta) <= 1; here statsforecast's
Nelder-Mead (`sequence/nm.mojo`) minimises -loglik inside arch's box bounds,
with the constraint's violators scored +1e30, restarted once from its optimum.
The maximum is the same point when it is interior; the path is not.

THE TWO COMPILE-TIME WORDS of a fit, chosen once a launch (`op_garch[D, G]`,
sequence/garch_spec.mojo): D the innovation density (`garch_term`), G the
general form, which adds a power (the recursion runs in |r|^power and
sigma^power) and a regression mean (lags, windows of lags, regressors). With
G False nothing of either is compiled."""
from std.memory import bitcast

from sequence.nm import Objective, nelder_mead
from sequence.ops import FP, Args, add, dummy_ptr, fma3, ld, mul, st, sub
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL, ftz, identical_div, identical_exp, identical_log, identical_log1p, identical_pow, identical_sqrt
from core.fold32 import FOLD_L, tree32
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.special_scalar import special_lgamma_pos
from sequence.garch_words import (
    GARCH_DIST_GED, GARCH_DIST_NORMAL, GARCH_DIST_SKEWT, GARCH_DIST_T, GARCH_NP_PLAIN, garch_dist_shapes,
)

#: lane/apple-fast-seq (2026-10-02). `GarchObj.eval` writes the n residuals
#: to the thread's device scratch, `garch_sigma2` writes sigma2_t and reads
#: sigma2_{t-1} and r_{t-1} back, and `garch_nll` reads both rows again, on
#: a kernel of one thread per series (64 on taxi-hourly) inside two
#: Nelder-Mead runs of up to 2000 iterations: every step is a round trip to
#: device memory with nothing to hide the latency behind. For p, o, q <= 1
#: (the board's GARCH(1, 1)) each step reads only the previous residual and
#: variance, and the likelihood is a running sum, so
#: `-D MOJOLEARN_SEQ_GARCH_REG=1` keeps the recursion in registers for the
#: optimiser's evaluations (`garch_nll_reg`): the same operations in the
#: same order, nothing stored; the final evaluation still stores sigma2
#: (the sigma output and the forecast read it). FAST only. Default on FAST +
#: Apple since the M3 A/B (lane/apple-fast-seq 8b3f1d90e, n=1, mean_llf
#: identical): garch taxi-hourly 2,770 -> 968 ms. The old
#: -D MOJOLEARN_SEQ_GARCH_REG=1 is harmless.
# TOMBSTONE: MOJOLEARN_SEQ_GARCH_REG_OFF (old path; EXP:547 KEPT on the M3 only; FAST is Apple only, no NVIDIA/AMD A/B owed) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at 7a79b3b608.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_GARCH_REG_OFF.patch
comptime GARCH_REG = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
#: lane/apple-fast-seq (2026-10-02). `op_garch`'s starting values are the
#: best of arch's 4 x 4 x 4 grid, 64 serial `garch_nll` passes over the
#: series per thread (`sequence/garch.mojo` op_garch, "starting_values")
#: before the optimiser starts: 64 threads x 64 passes on taxi-hourly.
#: `-D MOJOLEARN_SEQ_GARCH_GRID=1` runs the grid as one thread per (series,
#: candidate) (`_garch_grid_cell`, scratch-free, p, o, q <= 1) in a launch
#: of B x 64 elements before the fit, and the fit's thread takes the argmin
#: over the 64 values in candidate order with the serial loop's strict `<`
#: (the first lowest wins), so the chosen candidate and its bits are the
#: serial loop's. FAST only; IDENTICAL compiles the serial grid. Default on
#: FAST + Apple since the M3 A/B (lane/apple-fast-seq 8b3f1d90e, n=1, mean_llf
#: identical): with GARCH_REG, taxi-hourly 2,769 -> 905 ms, synthetic 1,525 ->
#: 528 ms. The old -D MOJOLEARN_SEQ_GARCH_GRID=1 is harmless.
# TOMBSTONE: MOJOLEARN_SEQ_GARCH_GRID_OFF (old path; EXP:546 KEPT on the M3 only; FAST is Apple only, no NVIDIA/AMD A/B owed) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at bc254a427e.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_GARCH_GRID_OFF.patch
comptime GARCH_GRID = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
comptime GARCH_GRID_N = 64

#: lane fix-t1-seq (audit T1, F10; from lane/hr2-kpca-seq e99030f6f
#: SEQ_WARP_FIT). IDENTICAL on every vendor. The device fit is the team
#: kernel (sequence/fit_team.mojo); there every thread folded all n
#: log-likelihood terms in one ascending chain. GARCH_FOLD32 sums them in
#: core/fold32.mojo's order (32 strided slots, then the pairwise tree):
#: the slots on up to 32 threads, the tree on every thread; `garch_nll`
#: below (the host column) replays the same slots and tree. CHANGES THE BITS
#: of every GARCH log-likelihood, on NVIDIA, AMD, Apple and the host column
#: together.
# TOMBSTONE: MOJOLEARN_IDN_GARCH_FOLD32_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at 869fa6e1fb.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GARCH_FOLD32_OFF.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path umbrella; EXP:2438 DELETED) reads deleted here 2026-11-15 by lane/expdel2-29-neural; code recoverable at 869fa6e1fb.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-29-neural.patch
comptime GARCH_FOLD32 = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
#: lane fix-t1-seq (audit T1, F10). The chunked GARCH(1, 1) likelihood of
#: Apple FAST (`GARCH_COOP`, sequence/fit_team.mojo `garch_nll_coop`: one
#: chunk of the series per thread, the chunk's affine variance map composed
#: from an unknown start, the exclusive prefix of the maps, the chunk walked
#: with its bounds; a bound or a NaN anywhere sends the point to the stored
#: recursion) under IDENTICAL on every vendor, and replayed in the host
#: column by `garch_nll_chunks` below with the same GARCH_CHUNKS chunks, the
#: same operations and the same fold of the per-chunk sums. p, o, q <= 1
#: only (the board's GARCH(1, 1)); other orders keep the stored recursion.
#: CHANGES THE BITS (the composed maps round differently from the step by
#: step recursion), on NVIDIA, AMD, Apple and the host column together.
# TOMBSTONE: MOJOLEARN_IDN_GARCH_COOP_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at 02b0c1f6db.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GARCH_COOP_OFF.patch
comptime GARCH_COOP_IDN = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
#: the chunks of garch_nll_coop: the team's threads (fit_team.mojo
#: SEQ_TEAM_TPB, asserted equal in fit_team_py.mojo garch_team_py)
comptime GARCH_CHUNKS = 64

comptime LOG_2PI: Float32 = 1.8378770664093453
@always_inline
def garch_snap_words(np_: Int) -> Int:
    """Floats at the end of each scratch row for Nelder-Mead's cycle snapshot: (k + 1) k + (k + 1) for k <= 8
    coordinates, or for k <= 16 (the general form's most)."""
    return 81 if np_ <= GARCH_NP_PLAIN else 289


@always_inline
def garch_nm_words(np_: Int, m: Int, h: Int) -> Int:
    """Nelder-Mead's scratch ((k + 1) k + (k + 1) + 4 k floats), which the forecast's three rows of m + h reuse."""
    return max(128 if np_ <= GARCH_NP_PLAIN else 384, 3 * (m + h))


# ---------------------------------------------------------------- innovations (lane new-finance, 2026-12-06)
#: The innovation density of a fit is the kernel's compile-time D (sequence/garch_words.mojo GARCH_DIST_*), the fit
#: words' tenth word (sequence/garch_spec.mojo). arch's `arch_model(..., dist='normal' | 't' | 'skewt' | 'ged')`.
#: arch's bounds: `StudentsT.bounds` [(2.05, 500.0)], `SkewStudent.bounds` [(2.05, 300.0), (-1, 1)],
#: `GeneralizedError.bounds` [(1.01, 500.0)], whose start is 1.5
comptime GARCH_NU_LO: Float32 = 2.05
comptime GARCH_NU_HI: Float32 = 500.0
comptime GARCH_ETA_HI: Float32 = 300.0
comptime GARCH_GED_LO: Float32 = 1.01
comptime GARCH_GED_START: Float32 = 1.5
comptime LOG_2: Float32 = 0.6931471805599453
comptime LOG_PI: Float32 = 1.1447298858494002
#: GarchDist(nu): from nu / 2 = 16 on, lgamma(nu/2) - lgamma((nu+1)/2) is its asymptotic series (no cancellation)
comptime GARCH_T_SERIES_HALF: Float32 = 16.0


struct GarchDist(ImplicitlyCopyable, Movable):
    """The innovation density's words of ONE objective evaluation, formed once outside the per-observation loop.
    The per-observation term of -2 loglik is `garch_term`:

        normal     log(2 pi) + log s2 + r^2 / s2                                (arch `Normal.loglikelihood`)
        Student-t  k0 + log s2 + (nu + 1) log(1 + r^2 / (s2 (nu - 2)))           (arch `StudentsT.loglikelihood`,
                   k0 = 2 (lgamma(nu / 2) - lgamma((nu + 1) / 2)) + log(pi (nu - 2))   the standardized t)

        skewed t   k0 + log s2 + (eta + 1) log(1 + u^2 / (eta - 2)),              (arch `SkewStudent.loglikelihood`,
                   u = (b z + a) / (1 + sgn(b z + a) lambda), z = r / s,         Hansen 1994)
                   c = exp(-k0_t / 2), a = 4 lambda c (eta - 2) / (eta - 1), b^2 = 1 + 3 lambda^2 - a^2,
                   k0 = k0_t - 2 log b, k0_t the Student-t's k0 at nu = eta
        ged        k0 + log s2 + |r / (c s)|^nu                                  (arch `GeneralizedError.loglikelihood`)
                   k0 = 3 lgamma(1 / nu) - lgamma(3 / nu) + 2 log 2 - 2 log nu
                   -2 log c = (2 / nu) log 2 - lgamma(1 / nu) + lgamma(3 / nu)

    so -loglik = 0.5 sum_t term_t for each: a density is a VARIANT of the one recursion and fold
    (the variance recursion, its bounds and the fold order are the normal fit's), never a copy."""
    var k0: Float32
    var c1: Float32
    var inv: Float32
    #: the skewed t's a, b and 1 / (1 + lambda), 1 / (1 - lambda); the generalized error's a is -2 log c
    var a: Float32
    var b: Float32
    var right: Float32
    var left: Float32

    @always_inline
    def __init__(out self):
        """The normal density (its words are not read by its `garch_term`)."""
        self.k0 = LOG_2PI
        self.c1 = Float32(1.0)
        self.inv = Float32(0.0)
        self.a = Float32(0.0)
        self.b = Float32(1.0)
        self.right = Float32(1.0)
        self.left = Float32(1.0)

    @always_inline
    def __init__(out self, eta: Float32, lam: Float32):
        """Hansen's standardized skewed t, eta and lambda in arch's bounds. At |lambda| = 1 the denominator is taken
        at 1 - 1e-6, as arch takes it."""
        var t = GarchDist(eta)
        var two = sub(eta, Float32(2.0))
        var c = ftz(identical_exp(mul(Float32(-0.5), t.k0)))
        self.a = mul(mul(mul(Float32(4.0), lam), c), div(two, sub(eta, Float32(1.0))))
        var b2 = sub(fma3(Float32(3.0), mul(lam, lam), Float32(1.0)), mul(self.a, self.a))
        self.b = ftz(identical_sqrt(b2))
        self.k0 = sub(t.k0, ftz(identical_log(b2)))
        self.c1 = t.c1
        self.inv = t.inv
        var side = lam
        if side >= Float32(1.0):
            side = Float32(0.999999)
        elif side <= Float32(-1.0):
            side = Float32(-0.999999)
        self.right = div(Float32(1.0), add(Float32(1.0), side))
        self.left = div(Float32(1.0), sub(Float32(1.0), side))

    @staticmethod
    @always_inline
    def ged(nu: Float32) -> GarchDist:
        """The standardized generalized error density of shape nu > 0 (nu = 1 Laplace's, nu = 2 the normal)."""
        var made = GarchDist()
        var g1 = special_lgamma_pos(div(Float32(1.0), nu))
        var g3 = special_lgamma_pos(div(Float32(3.0), nu))
        made.k0 = sub(add(sub(mul(Float32(3.0), g1), g3), mul(Float32(2.0), LOG_2)),
                      mul(Float32(2.0), ftz(identical_log(nu))))
        made.c1 = mul(Float32(0.5), nu)
        made.a = add(sub(mul(div(Float32(2.0), nu), LOG_2), g1), g3)
        return made

    @staticmethod
    @always_inline
    def of[D: Int](shapes: FP) -> GarchDist:
        """The density D at its shape parameters, the search's last coordinates."""
        comptime if D == GARCH_DIST_SKEWT:
            return GarchDist(ld(shapes, 0), ld(shapes, 1))
        elif D == GARCH_DIST_GED:
            return GarchDist.ged(ld(shapes, 0))
        elif D == GARCH_DIST_T:
            return GarchDist(ld(shapes, 0))
        else:
            return GarchDist()

    @always_inline
    def __init__(out self, nu: Float32):
        """The standardized Student-t with nu > 2 degrees of freedom (nu in arch's bounds: the optimiser's box)."""
        var half = mul(Float32(0.5), nu)
        var lg: Float32
        if half >= GARCH_T_SERIES_HALF:
            # lane native-fix (2026-12-08): lgamma(a) - lgamma(a + 1/2) by its asymptotic series
            # -1/2 ln a + 1/(8a) - 1/(192 a^3) (the next term is O(a^-5): below 2e-9 from a = 16). The float32
            # difference of two lgammas near 1131 (nu = 500) lost ~1e-4 to cancellation (the ulp there is 1.2e-4):
            # finance_garch_t test_term nu=500 was 4.7e-5 off arch's float64 term. Chosen from the cancellation, not
            # from any dataset: below a = 16 the lgammas are under 28 and their float32 difference is exact enough.
            # Same operations on every column (bits change for nu >= 32 on every column together).
            var ia = div(Float32(1.0), half)
            var ia2 = mul(ia, ia)
            var series = mul(ia, sub(Float32(0.125), mul(ia2, Float32(1.0 / 192.0))))
            lg = add(mul(Float32(-0.5), ftz(identical_log(half))), series)
        else:
            lg = sub(special_lgamma_pos(half), special_lgamma_pos(add(half, Float32(0.5))))
        self.k0 = add(mul(Float32(2.0), lg), add(LOG_PI, ftz(identical_log(sub(nu, Float32(2.0))))))
        self.c1 = add(nu, Float32(1.0))
        self.inv = div(Float32(1.0), sub(nu, Float32(2.0)))
        self.a = Float32(0.0)
        self.b = Float32(1.0)
        self.right = Float32(1.0)
        self.left = Float32(1.0)


@always_inline
def garch_term[D: Int](x: Float32, v: Float32, dist: GarchDist) -> Float32:
    """One observation's term of -2 loglik (`GarchDist`): residual x, conditional variance v, under the density D
    (sequence/garch_words.mojo GARCH_DIST_*)."""
    comptime if D == GARCH_DIST_SKEWT:
        var s = fma3(dist.b, garch_std_resid(x, ftz(identical_sqrt(v))), dist.a)
        var u = mul(s, dist.right if s >= Float32(0.0) else dist.left)
        return add(add(dist.k0, ftz(identical_log(v))), mul(dist.c1, ftz(identical_log1p(mul(mul(u, u), dist.inv)))))
    elif D == GARCH_DIST_GED:
        var w = div(mul(x, x), v)
        var tail = Float32(0.0)
        if w > Float32(0.0):
            tail = ftz(identical_exp(mul(dist.c1, add(ftz(identical_log(w)), dist.a))))
        return add(add(dist.k0, ftz(identical_log(v))), tail)
    elif D == GARCH_DIST_T:
        var z = mul(div(mul(x, x), v), dist.inv)
        return add(add(dist.k0, ftz(identical_log(v))), mul(dist.c1, ftz(identical_log1p(z))))
    else:
        return add(add(LOG_2PI, ftz(identical_log(v))), div(mul(x, x), v))


#: Simpson's intervals of `garch_skewt_lower`, whose integrand is smooth over at most one scale of the density
comptime _LOWER_STEPS = 32


@always_inline
def garch_skewt_lower(eta: Float32, lam: Float32) -> Float32:
    """E[z^2 1(z < 0)] of the standardized skewed t (arch's `SkewStudent.partial_moment(2, 0)`). With m the half-line
    first moment c (eta - 2) / (eta - 1), the part left of the density's join is (1 - lambda) ((1 - lambda)^2 / 2 +
    2 a (1 - lambda) m + a^2 / 2) / b^2; between the join and 0 lies the integral over u in [0, |a| / s] of
    s (s u - |a|)^2 g(u) / b^2, s = 1 + |lambda|, g the Student-t's density: added for lambda > 0, else taken off."""
    var d = GarchDist(eta, lam)
    var t = GarchDist(eta)
    var c = ftz(identical_exp(mul(Float32(-0.5), t.k0)))
    var m = mul(c, div(sub(eta, Float32(2.0)), sub(eta, Float32(1.0))))
    var over = div(Float32(1.0), mul(d.b, d.b))
    var left = sub(Float32(1.0), lam)
    var part = mul(Float32(0.5), fma3(left, left, mul(d.a, d.a)))
    part = fma3(mul(Float32(2.0), mul(d.a, left)), m, part)
    var base = mul(mul(left, part), over)
    var s = add(Float32(1.0), abs(lam))
    var shift = abs(d.a)
    var step = div(div(shift, s), Float32(_LOWER_STEPS))
    var total = Float32(0.0)
    for i in range(_LOWER_STEPS + 1):  # small-loop(Simpson's nodes)
        var u = mul(Float32(i), step)
        var g = ftz(identical_exp(mul(Float32(-0.5), fma3(t.c1, ftz(identical_log1p(mul(mul(u, u), t.inv))), t.k0))))
        var w = sub(mul(s, u), shift)
        var node = Float32(1.0)
        if i > 0 and i < _LOWER_STEPS:
            node = Float32(4.0) if i % 2 == 1 else Float32(2.0)
        total = fma3(mul(node, g), mul(w, w), total)
    var between = mul(mul(mul(s, div(step, Float32(3.0))), total), over)
    return add(base, between) if lam > Float32(0.0) else sub(base, between)


@always_inline
def garch_asym_weight[D: Int](shapes: FP, o: Int, h: Int) -> Float32:
    """The share of a step's variance that its negative values carry in the analytic forecast's asymmetric terms: one
    half under a symmetric density (arch's `_analytic_asym_weight`). Read past the first step alone."""
    comptime if D == GARCH_DIST_SKEWT:
        if o > 0 and h > 1:
            return garch_skewt_lower(ld(shapes, 0), ld(shapes, 1))
    return Float32(0.5)


@always_inline
def div(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(a, b))


@always_inline
def garch_resid(y: Float32, mu: Float32) -> Float32:
    """One residual of the mean model, y_t - mu (mu 0 for the 'Zero' mean): arch's `resid`. THE one body: the
    objective's residual pass (`GarchObj._eval_stored`) and GARCH's `resid_` attribute (tsa/forecast_x_member.mojo
    `_garch_resid_block`, task T17) call it."""
    return sub(y, mu)


@always_inline
def garch_std_resid(r: Float32, vol: Float32) -> Float32:
    """One standardized residual, r_t / sigma_t with sigma_t the conditional volatility (the rounded square root of
    the conditional variance, as conditional_volatility_ stores it): arch's `std_resid`. THE one body: the Student-t
    start (`garch_nu_start`) and GARCH's `std_resid_` attribute (task T17) call it."""
    return div(r, vol)


# ---------------------------------------------------------------- the general form (sequence/garch_spec.mojo)


struct GarchGen(ImplicitlyCopyable, Movable):
    """The general form's words of a series: the power d (the recursion runs in f = sigma^d, driven by |r|^d) and the
    mean's regressors X [n, kr] (row t the regressors of the fit's observation t). Never read where G is False."""
    var power: Float32
    var root: Float32
    #: 2 and 1: a square and an absolute value in place of the powers, which they equal
    var form: Int
    var kr: Int
    var X: FP

    @always_inline
    def __init__(out self):
        self.power = Float32(2.0)
        self.root = Float32(1.0)
        self.form = 2
        self.kr = 0
        self.X = dummy_ptr()

    @always_inline
    def __init__(out self, power: Float32, kr: Int, X: FP):
        self.power = power
        self.root = div(Float32(2.0), power)
        self.form = 2 if power == Float32(2.0) else (1 if power == Float32(1.0) else 0)
        self.kr = kr
        self.X = X


@always_inline
def garch_shock[G: Bool](x: Float32, ge: GarchGen) -> Float32:
    """What a residual adds to the recursion: |x|^power, the square where G is False."""
    comptime if G:
        if ge.form == 1:
            return abs(x)
        if ge.form == 0:
            return ftz(identical_pow(abs(x), ge.power))
    return mul(x, x)


@always_inline
def garch_to_variance[G: Bool](f: Float32, ge: GarchGen) -> Float32:
    """The conditional variance of the recursion's f = sigma^power."""
    comptime if G:
        if ge.form == 1:
            return mul(f, f)
        if ge.form == 0:
            return ftz(identical_pow(f, ge.root))
    return f


@always_inline
def garch_from_variance[G: Bool](v: Float32, ge: GarchGen) -> Float32:
    """The recursion's f = sigma^power of a variance."""
    comptime if G:
        if ge.form == 1:
            return ftz(identical_sqrt(v))
        if ge.form == 0:
            return ftz(identical_pow(v, mul(Float32(0.5), ge.power)))
    return v


@always_inline
def garch_regressor(y: FP, x: FP, windows: FP, nl: Int, kx: Int, t: Int, j: Int) -> Float32:
    """Regressor j of observation t of the whole series y: the mean of y[t - hi .. t - lo - 1], the latest first
    (windows [lo[nl], hi[nl]]), then x's columns."""
    if j >= nl:
        return ld(x, t * kx + j - nl)
    var lo = Int(ld(windows, j))
    var hi = Int(ld(windows, nl + j))
    var s = Float32(0.0)
    for k in range(lo, hi):  # small-loop(one lag window)
        s = add(s, ld(y, t - 1 - k))
    return div(s, Float32(hi - lo))


@always_inline
def garch_mean_at(y: FP, x: FP, windows: FP, nl: Int, kx: Int, row: FP, t: Int) -> Float32:
    """The regression mean of observation t of the whole series y under the params row (mu, the coefficients, ..):
    mu + sum_j b_j (regressor j), j ascending: `garch_fit_resid`'s mean with the regressors formed where they are read."""
    var m = ld(row, 0)
    for j in range(nl + kx):  # small-loop(the mean's regressors)
        m = fma3(ld(row, 1 + j), garch_regressor(y, x, windows, nl, kx, t, j), m)
    return m


@always_inline
def garch_fit_resid(y: Float32, mu: Float32, coef: FP, ge: GarchGen, t: Int) -> Float32:
    """One residual of a regression mean: y_t - (mu + sum_j coef_j X[t, j]), j ascending; `garch_resid` with no
    regressor."""
    var m = mu
    for j in range(ge.kr):  # small-loop(the mean's regressors)
        m = fma3(ld(coef, j), ld(ge.X, t * ge.kr + j), m)
    return garch_resid(y, m)


@always_inline
def garch_gram_entry(y: FP, ge: GarchGen, n: Int, e: Int) -> Float32:
    """Entry e = i (kr + 2) + j of the table [X' X, X' y] of the mean's regressors, the constant the first: the
    ordinary least squares that starts the search, as arch starts it."""
    var i = e // (ge.kr + 2)
    var j = e - i * (ge.kr + 2)
    var s = Float32(0.0)
    for t in range(n):
        var a = Float32(1.0) if i == 0 else ld(ge.X, t * ge.kr + i - 1)
        var b = Float32(1.0)
        if j == ge.kr + 1:
            b = ld(y, t)
        elif j > 0:
            b = ld(ge.X, t * ge.kr + j - 1)
        s = fma3(a, b, s)
    return s


@always_inline
def garch_mean_start(table: FP, kr: Int, x: FP):
    """The least squares coefficients of `garch_gram_entry`'s table into x[0 .. kr], by Gauss and Jordan's elimination
    on the diagonal (the table is positive semidefinite). A regressor that the ones before it explain (a pivot below
    1e-6 of its own diagonal) takes 0."""
    var w = kr + 2
    var used = Array[Float32, 16](fill=Float32(0.0))
    for i in range(kr + 1):  # small-loop(the mean's coefficients)
        used[i] = ld(table, i * w + i)
    for i in range(kr + 1):  # small-loop(the mean's coefficients)
        var d = ld(table, i * w + i)
        if not (d > mul(Float32(1e-6), used[i])):
            for j in range(w):  # small-loop(one row)
                st(table, i * w + j, Float32(0.0))
            continue
        var over = div(Float32(1.0), d)
        for j in range(w):  # small-loop(one row)
            st(table, i * w + j, mul(ld(table, i * w + j), over))
        for k in range(kr + 1):  # small-loop(the other rows)
            if k == i:
                continue
            var f = ld(table, k * w + i)
            for j in range(w):  # small-loop(one row)
                st(table, k * w + j, sub(ld(table, k * w + j), mul(f, ld(table, i * w + j))))
    for i in range(kr + 1):  # small-loop(the mean's coefficients)
        st(x, i, ld(table, i * w + kr + 1))


@always_inline
def garch_residual_at[G: Bool](y: FP, mu: Float32, r: FP, t: Int) -> Float32:
    """Residual t as an evaluation reads it: y_t - mu formed where it is used, or the general form's row r, which the
    evaluation wrote first."""
    comptime if G:
        return ld(r, t)
    else:
        return sub(ld(y, t), mu)


@always_inline
def _backcast[G: Bool = False](r: FP, n: Int, ge: GarchGen) -> Float32:
    """sum_{i < tau} 0.94^i |r_i|^power / sum 0.94^i, tau = min(75, n)."""
    var tau = 75 if n > 75 else n
    var w = Float32(1.0)
    var sw = Float32(0.0)
    var s = Float32(0.0)
    for i in range(tau):
        var v = ld(r, i)
        s = fma3(w, garch_shock[G](v, ge), s)
        sw = add(sw, w)
        w = mul(w, Float32(0.94))
    return div(s, sw)


@always_inline
def _var_bounds[G: Bool = False](r: FP, n: Int, vb: FP, ge: GarchGen):
    """variance_bounds: EWMA(0.94) of r^2 from its backcast,
    [v / 1e6, v * 1e6] floored at var(r) / 1e8, the upper at least
    1 + max r^2 and at most 1e7 (1 + max r^2); each to the power's half (the
    recursion's f)."""
    var s = Float32(0.0)
    var mx = Float32(0.0)
    for i in range(n):
        var v = ld(r, i)
        s = add(s, v)
        var v2 = mul(v, v)
        if v2 > mx:
            mx = v2
    var mean = div(s, Float32(n))
    var ss = Float32(0.0)
    for i in range(n):
        var d = sub(ld(r, i), mean)
        ss = fma3(d, d, ss)
    var var_ = div(ss, Float32(n))
    var lo = div(var_, Float32(1e8))
    var up_min = add(Float32(1.0), mx)
    var up_max = mul(Float32(1e7), up_min)
    var e = _backcast[False](r, n, ge)
    for t in range(n):
        if t > 0:
            var v = ld(r, t - 1)
            e = fma3(Float32(0.06), mul(v, v), mul(Float32(0.94), e))
        var b0 = div(e, Float32(1e6))
        var b1 = mul(e, Float32(1e6))
        if b0 < lo:
            b0 = lo
        if b1 < up_min:
            b1 = up_min
        if b1 > up_max:
            b1 = up_max
        st(vb, 2 * t, garch_from_variance[G](b0, ge))
        st(vb, 2 * t + 1, garch_from_variance[G](b1, ge))


@always_inline
def garch_sigma2(par: FP, r: FP, n: Int, p: Int, o: Int, q: Int, backcast: Float32, vb: FP, s2: FP):
    """garch_recursion with bounds_check, power 2."""
    garch_recursion[False](par, r, n, p, o, q, backcast, vb, s2, GarchGen())


@always_inline
def garch_recursion[G: Bool](par: FP, r: FP, n: Int, p: Int, o: Int, q: Int, backcast: Float32, vb: FP, s2: FP,
                             ge: GarchGen):
    """arch's garch_recursion with bounds_check: s2 takes f_t = sigma_t^power (the variance where G is False), its
    bounds and the backcast in the same scale."""
    for t in range(n):
        var v = ld(par, 0)
        var loc = 1
        for j in range(p):
            if t - 1 - j < 0:
                v = fma3(ld(par, loc), backcast, v)
            else:
                var x = ld(r, t - 1 - j)
                v = fma3(ld(par, loc), garch_shock[G](x, ge), v)
            loc += 1
        for j in range(o):
            if t - 1 - j < 0:
                v = fma3(ld(par, loc), mul(Float32(0.5), backcast), v)
            else:
                var x = ld(r, t - 1 - j)
                if x < Float32(0.0):
                    v = fma3(ld(par, loc), garch_shock[G](x, ge), v)
            loc += 1
        for j in range(q):
            if t - 1 - j < 0:
                v = fma3(ld(par, loc), backcast, v)
            else:
                v = fma3(ld(par, loc), ld(s2, t - 1 - j), v)
            loc += 1
        var lo = ld(vb, 2 * t)
        var hi = ld(vb, 2 * t + 1)
        if not (v == v):
            # 0 x inf from an overflowed square: the upper bound, never a
            # computed NaN (IDENTITY_PATHS Clause B)
            v = hi
        if v < lo:
            v = lo
        elif v > hi:
            v = add(hi, ftz(identical_log(div(v, hi))))
        st(s2, t, v)


@always_inline
def garch_nll[D: Int, G: Bool](par: FP, r: FP, n: Int, p: Int, o: Int, q: Int, backcast: Float32, vb: FP, s2: FP,
                               dist: GarchDist, ge: GarchGen) -> Float32:
    """-loglik of the volatility parameters `par` under the innovation density D (`garch_term`)."""
    garch_recursion[G](par, r, n, p, o, q, backcast, vb, s2, ge)
    var ll = Float32(0.0)
    comptime if GARCH_FOLD32:
        # the team's order (fit_team.mojo garch_nll_team): slot t mod 32
        # ascending, then the pairwise tree
        var sl = Array[Float32, FOLD_L](fill=Float32(0.0))
        for t in range(n):
            var v = garch_to_variance[G](ld(s2, t), ge)
            var x = ld(r, t)
            var j = t % FOLD_L
            sl[j] = add(sl[j], garch_term[D](x, v, dist))
        ll = tree32(sl)
    else:
        for t in range(n):
            var v = garch_to_variance[G](ld(s2, t), ge)
            var x = ld(r, t)
            ll = add(ll, garch_term[D](x, v, dist))
    ll = mul(Float32(0.5), ll)
    if not (ll <= Float32(3.0e38)):
        # an overflowed likelihood (inf, or inf - inf) scores as the worst
        # finite value, never a NaN
        return Float32(3.0e38)
    return ll


@always_inline
def _garch_step_reg(w: Float32, pa: Float32, pg: Float32, pb: Float32, p: Int, o: Int, q: Int,
                    t: Int, rp: Float32, sp: Float32, backcast: Float32, lo: Float32, hi: Float32) -> Float32:
    """One step of `garch_sigma2` for p, o, q <= 1 from registers: the
    previous residual rp and variance sp, the bounds lo, hi of this step."""
    return _garch_step_of[False](w, pa, pg, pb, p, o, q, t, rp, sp, backcast, lo, hi, GarchGen())


@always_inline
def _garch_step_of[G: Bool](w: Float32, pa: Float32, pg: Float32, pb: Float32, p: Int, o: Int, q: Int,
                            t: Int, rp: Float32, sp: Float32, backcast: Float32, lo: Float32, hi: Float32,
                            ge: GarchGen) -> Float32:
    """`garch_recursion`'s step for p, o, q <= 1 (`_garch_step_reg`), sp and the bounds in its scale."""
    var v = w
    if p > 0:
        if t < 1:
            v = fma3(pa, backcast, v)
        else:
            v = fma3(pa, garch_shock[G](rp, ge), v)
    if o > 0:
        if t < 1:
            v = fma3(pg, mul(Float32(0.5), backcast), v)
        elif rp < Float32(0.0):
            v = fma3(pg, garch_shock[G](rp, ge), v)
    if q > 0:
        if t < 1:
            v = fma3(pb, backcast, v)
        else:
            v = fma3(pb, sp, v)
    if not (v == v):
        v = hi
    if v < lo:
        v = lo
    elif v > hi:
        v = add(hi, ftz(identical_log(div(v, hi))))
    return v


@always_inline
def garch_nll_reg[D: Int](w: Float32, pa: Float32, pg: Float32, pb: Float32, y: FP, mu: Float32, n: Int,
                          p: Int, o: Int, q: Int, backcast: Float32, vb: FP, dist: GarchDist) -> Float32:
    """`GarchObj.eval`'s residuals + `garch_sigma2` + `garch_nll` for
    p, o, q <= 1 with nothing stored (MOJOLEARN_SEQ_GARCH_REG): r_t = y_t -
    mu is formed as it is used, r_{t-1} and sigma2_{t-1} stay in registers
    and the log-likelihood terms are summed in the same pass; the same
    operations in the same order. w, pa, pg, pb: omega, alpha, gamma, beta
    (unused ones 0)."""
    var ll = Float32(0.0)
    var rp = Float32(0.0)
    var sp = Float32(0.0)
    for t in range(n):
        var v = _garch_step_reg(w, pa, pg, pb, p, o, q, t, rp, sp, backcast, ld(vb, 2 * t), ld(vb, 2 * t + 1))
        var x = sub(ld(y, t), mu)
        ll = add(ll, garch_term[D](x, v, dist))
        rp = x
        sp = v
    ll = mul(Float32(0.5), ll)
    if not (ll <= Float32(3.0e38)):
        return Float32(3.0e38)
    return ll


@always_inline
def garch_nll_chunks[D: Int, G: Bool](w: Float32, pa: Float32, pg: Float32, pb: Float32, y: FP, mu: Float32, r: FP,
                                      n: Int, p: Int, o: Int, q: Int, backcast: Float32, vb: FP, dist: GarchDist,
                                      ge: GarchGen) -> Tuple[Float32, Bool]:
    """GARCH_COOP_IDN's host column: sequence/fit_team.mojo
    `garch_nll_coop` with its GARCH_CHUNKS threads run one after another,
    the same statements per chunk. Chunk j's start is the maps of chunks
    0 .. j - 1 folded from 0 in ascending order (the thread's exclusive
    prefix loop), carried here from chunk to chunk: the same fma3 chain.
    The per-chunk sums fold in ascending chunk order from 0. Returns
    (value, ok); ok False when a bound or a NaN fired in any chunk (the
    caller then scores the stored recursion, as the team does)."""
    comptime nt = GARCH_CHUNKS
    var L = (n + nt - 1) // nt
    var sp0 = Float32(0.0)
    var ll = Float32(0.0)
    var bad = False
    for tid in range(nt):
        var t0 = tid * L
        var t1 = t0 + L
        if t1 > n:
            t1 = n
        if t0 > n:
            t0 = n
        # pass 2 of this chunk from the prefix of the maps before it
        var sp = sp0
        var rp = Float32(0.0)
        if t0 > 0 and t0 < n:
            rp = garch_residual_at[G](y, mu, r, t0 - 1)
        var part = Float32(0.0)
        for t in range(t0, t1):
            var lo = ld(vb, 2 * t)
            var hi = ld(vb, 2 * t + 1)
            var v = w
            if p > 0:
                if t < 1:
                    v = fma3(pa, backcast, v)
                else:
                    v = fma3(pa, garch_shock[G](rp, ge), v)
            if o > 0:
                if t < 1:
                    v = fma3(pg, mul(Float32(0.5), backcast), v)
                elif rp < Float32(0.0):
                    v = fma3(pg, garch_shock[G](rp, ge), v)
            if q > 0:
                if t < 1:
                    v = fma3(pb, backcast, v)
                else:
                    v = fma3(pb, sp, v)
            if not (v >= lo and v <= hi):
                bad = True
                v = _garch_step_of[G](w, pa, pg, pb, p, o, q, t, rp, sp, backcast, lo, hi, ge)
            var x = garch_residual_at[G](y, mu, r, t)
            part = add(part, garch_term[D](x, garch_to_variance[G](v, ge), dist))
            rp = x
            sp = v
        ll = add(ll, part)
        # pass 1 of this chunk: its map (A, C), folded into the next start
        var A = Float32(1.0)
        var C = Float32(0.0)
        for t in range(t0, t1):
            if t < 1:
                var v0 = w
                if p > 0:
                    v0 = fma3(pa, backcast, v0)
                if o > 0:
                    v0 = fma3(pg, mul(Float32(0.5), backcast), v0)
                if q > 0:
                    v0 = fma3(pb, backcast, v0)
                A = Float32(0.0)
                C = v0
            else:
                var xm = garch_residual_at[G](y, mu, r, t - 1)
                var x2 = garch_shock[G](xm, ge)
                var c = fma3(pa, x2, w)
                if xm < Float32(0.0):
                    c = fma3(pg, x2, c)
                A = mul(pb, A)
                C = fma3(pb, C, c)
        sp0 = fma3(A, sp0, C)
    if bad:
        return (Float32(0.0), False)
    ll = mul(Float32(0.5), ll)
    if not (ll <= Float32(3.0e38)):
        return (Float32(3.0e38), True)
    return (ll, True)


@always_inline
def garch_vol_ok(vol: FP, p: Int, o: Int, q: Int) -> Bool:
    """The constraint of the volatility's parameters (omega first):
    sum(alpha) + sum(gamma) / 2 + sum(beta) <= 1. The one test of both
    objectives."""
    var s = Float32(0.0)
    for j in range(p):
        s = add(s, ld(vol, 1 + j))
    for j in range(o):
        s = fma3(Float32(0.5), ld(vol, 1 + p + j), s)
    for j in range(q):
        s = add(s, ld(vol, 1 + p + o + j))
    return not (s > Float32(1.0))


@always_inline
def garch_shape_start[D: Int, G: Bool](x: FP, lo: FP, hi: FP, r: FP, s2: FP, n: Int, ge: GarchGen):
    """arch's starting values and bounds of the density's shapes, the search's last coordinates x[0 ..]. s2: the
    recursion at the volatility's starting values, read by the two t densities (the skewed t's eta starts as the
    Student-t's nu, its lambda at 0); the generalized error's shape starts at 1.5."""
    comptime if D == GARCH_DIST_GED:
        st(x, 0, GARCH_GED_START)
        st(lo, 0, GARCH_GED_LO)
        st(hi, 0, GARCH_NU_HI)
    elif D == GARCH_DIST_SKEWT:
        var eta = _garch_nu_start[G](r, s2, n, ge)
        st(x, 0, eta if eta < GARCH_ETA_HI else GARCH_ETA_HI)
        st(lo, 0, GARCH_NU_LO)
        st(hi, 0, GARCH_ETA_HI)
        st(x, 1, Float32(0.0))
        st(lo, 1, Float32(-1.0))
        st(hi, 1, Float32(1.0))
    elif D == GARCH_DIST_T:
        st(x, 0, _garch_nu_start[G](r, s2, n, ge))
        st(lo, 0, GARCH_NU_LO)
        st(hi, 0, GARCH_NU_HI)


@always_inline
def garch_nu_start(r: FP, s2: FP, n: Int) -> Float32:
    """`_garch_nu_start` of residuals and their variances."""
    return _garch_nu_start[False](r, s2, n, GarchGen())


@always_inline
def _garch_nu_start[G: Bool](r: FP, s2: FP, n: Int, ge: GarchGen) -> Float32:
    """arch's `StudentsT.starting_values(std_resid)`: with k the (non-Fisher) kurtosis of the standardized residuals
    z_t = r_t / sqrt(s2_t) (scipy's `stats.kurtosis(z, fisher=False)`: m4 / m2^2 about their mean), nu0 =
    max((4 k - 6) / (k - 3) if k > 3.75 else 12, 4). r and s2 at the volatility's starting values (arch's fit
    computes std_resids there). Three ascending passes over the n observations (serial by nature: the fit's thread
    holds the series)."""
    var s = Float32(0.0)
    for t in range(n):
        s = add(s, garch_std_resid(ld(r, t), ftz(identical_sqrt(garch_to_variance[G](ld(s2, t), ge)))))
    var m = div(s, Float32(n))
    var m2 = Float32(0.0)
    var m4 = Float32(0.0)
    for t in range(n):
        var z = sub(garch_std_resid(ld(r, t), ftz(identical_sqrt(garch_to_variance[G](ld(s2, t), ge)))), m)
        var z2 = mul(z, z)
        m2 = add(m2, z2)
        m4 = add(m4, mul(z2, z2))
    m2 = div(m2, Float32(n))
    m4 = div(m4, Float32(n))
    var nu = Float32(12.0)
    if m2 > Float32(0.0):
        var k = div(m4, mul(m2, m2))
        if k > Float32(3.75):
            nu = div(sub(mul(Float32(4.0), k), Float32(6.0)), sub(k, Float32(3.0)))
    if not (nu >= Float32(4.0)):
        nu = Float32(4.0)
    if nu > GARCH_NU_HI:
        nu = GARCH_NU_HI
    return nu


struct GarchObj[D: Int, G: Bool](Objective):
    """-loglik of the search's point x = (mu with a mean, the mean's other coefficients, omega, alpha, gamma, beta, the
    density's shapes): arch's parameter order. D the density, G the general form."""
    var y: FP
    var r: FP
    var n: Int
    var p: Int
    var o: Int
    var q: Int
    var has_mean: Bool
    var backcast: Float32
    var vb: FP
    var s2: FP
    var ge: GarchGen
    #: where omega and the shapes stand in x
    var off: Int
    var shapes_at: Int

    @always_inline
    def __init__(out self, y: FP, r: FP, n: Int, p: Int, o: Int, q: Int, has_mean: Bool,
                 backcast: Float32, vb: FP, s2: FP, ge: GarchGen):
        self.y = y
        self.r = r
        self.n = n
        self.p = p
        self.o = o
        self.q = q
        self.has_mean = has_mean
        self.backcast = backcast
        self.vb = vb
        self.s2 = s2
        self.ge = ge
        self.off = (1 if has_mean else 0) + ge.kr
        self.shapes_at = self.off + 1 + p + o + q

    @always_inline
    def _residuals(self, x: FP, mu: Float32):
        """The point's residuals into r."""
        for t in range(self.n):
            comptime if Self.G:
                st(self.r, t, garch_fit_resid(ld(self.y, t), mu, x.unsafe_offset(1), self.ge, t))
            else:
                st(self.r, t, garch_resid(ld(self.y, t), mu))

    @always_inline
    def eval(mut self, x: FP) -> Float32:
        comptime if GARCH_COOP_IDN:
            # the team's chunked likelihood (fit_team.mojo GarchTeamObj.eval)
            if self.p <= 1 and self.o <= 1 and self.q <= 1:
                var vol = x.unsafe_offset(self.off)
                if not garch_vol_ok(vol, self.p, self.o, self.q):
                    return Float32(1e30)
                var mu = ld(x, 0) if self.has_mean else Float32(0.0)
                comptime if Self.G:
                    self._residuals(x, mu)
                var pa = ld(vol, 1) if self.p > 0 else Float32(0.0)
                var pg = ld(vol, 1 + self.p) if self.o > 0 else Float32(0.0)
                var pb = ld(vol, 1 + self.p + self.o) if self.q > 0 else Float32(0.0)
                var res = garch_nll_chunks[Self.D, Self.G](
                    ld(vol, 0), pa, pg, pb, self.y, mu, self.r, self.n, self.p, self.o, self.q, self.backcast, self.vb,
                    GarchDist.of[Self.D](x.unsafe_offset(self.shapes_at)), self.ge)
                if res[1]:
                    return res[0]
        comptime if GARCH_REG and not Self.G:
            if self.p <= 1 and self.o <= 1 and self.q <= 1:
                var vol = x.unsafe_offset(self.off)
                if not garch_vol_ok(vol, self.p, self.o, self.q):
                    return Float32(1e30)
                var mu = ld(x, 0) if self.has_mean else Float32(0.0)
                var pa = ld(vol, 1) if self.p > 0 else Float32(0.0)
                var pg = ld(vol, 1 + self.p) if self.o > 0 else Float32(0.0)
                var pb = ld(vol, 1 + self.p + self.o) if self.q > 0 else Float32(0.0)
                return garch_nll_reg[Self.D](ld(vol, 0), pa, pg, pb, self.y, mu, self.n, self.p, self.o, self.q,
                                             self.backcast, self.vb,
                                             GarchDist.of[Self.D](x.unsafe_offset(self.shapes_at)))
        return self.eval_stored(x)

    @always_inline
    def eval_stored(mut self, x: FP) -> Float32:
        """The objective with the residuals and the recursion left in r and s2."""
        var vol = x.unsafe_offset(self.off)
        if not garch_vol_ok(vol, self.p, self.o, self.q):
            return Float32(1e30)
        self._residuals(x, ld(x, 0) if self.has_mean else Float32(0.0))
        return garch_nll[Self.D, Self.G](vol, self.r, self.n, self.p, self.o, self.q, self.backcast, self.vb, self.s2,
                                         GarchDist.of[Self.D](x.unsafe_offset(self.shapes_at)), self.ge)


@always_inline
def _grid(i: Int) -> Float32:
    """arch's alphas = gammas = [0.01, 0.05, 0.1, 0.2]."""
    if i == 0:
        return Float32(0.01)
    if i == 1:
        return Float32(0.05)
    if i == 2:
        return Float32(0.1)
    return Float32(0.2)


@always_inline
def _pers(i: Int) -> Float32:
    """arch's persistence grid [0.5, 0.7, 0.9, 0.98]."""
    if i == 0:
        return Float32(0.5)
    if i == 1:
        return Float32(0.7)
    if i == 2:
        return Float32(0.9)
    return Float32(0.98)


@always_inline
def _garch_grid_cell(t: Int, a: Args):
    """MOJOLEARN_SEQ_GARCH_GRID: element t = b GARCH_GRID_N + c: the
    negative log-likelihood of series b's starting-value candidate
    c = 16 ia + 4 ig + ib (the serial grid's nesting order) into p6[t].
    Scratch-free: the residuals, the backcast, the variance bounds, the
    candidate and the recursion are formed from y in registers, the same
    operations in the same order as op_garch's prologue, `_backcast`,
    `_var_bounds`, the grid loop and `garch_nll_reg` (p, o, q <= 1)."""
    var n = a.i0
    var p = a.i2
    var o = a.i3
    var q = a.i4
    var has_mean = a.i5 != 0
    var b = t // GARCH_GRID_N
    var c = t - b * GARCH_GRID_N
    var ia = c // 16
    var ig = (c - ia * 16) // 4
    var ib = c - ia * 16 - ig * 4
    var y = a.p0.unsafe_offset(b * n)
    var mu0 = Float32(0.0)
    if has_mean:
        var s = Float32(0.0)
        for i in range(n):
            s = add(s, ld(y, i))
        mu0 = div(s, Float32(n))
    # _backcast over r_i = y_i - mu0
    var tau = 75 if n > 75 else n
    var w = Float32(1.0)
    var sw = Float32(0.0)
    var sb = Float32(0.0)
    for i in range(tau):
        var v = sub(ld(y, i), mu0)
        sb = fma3(w, mul(v, v), sb)
        sw = add(sw, w)
        w = mul(w, Float32(0.94))
    var backcast = div(sb, sw)
    # _var_bounds' scalars
    var s1 = Float32(0.0)
    var mx = Float32(0.0)
    for i in range(n):
        var v = sub(ld(y, i), mu0)
        s1 = add(s1, v)
        var v2 = mul(v, v)
        if v2 > mx:
            mx = v2
    var mean = div(s1, Float32(n))
    var ss = Float32(0.0)
    for i in range(n):
        var d = sub(sub(ld(y, i), mu0), mean)
        ss = fma3(d, d, ss)
    var var_ = div(ss, Float32(n))
    var lo_ = div(var_, Float32(1e8))
    var up_min = add(Float32(1.0), mx)
    var up_max = mul(Float32(1e7), up_min)
    # target
    var target = Float32(0.0)
    for i in range(n):
        var v = sub(ld(y, i), mu0)
        target = fma3(v, v, target)
    target = div(target, Float32(n))
    # the candidate: the grid loop's cand[0 .. k - 1] (omega, alpha, gamma, beta)
    var agb = _pers(ib)
    var cw = mul(sub(Float32(1.0), agb), target)
    var ca = Float32(0.0)
    var cg = Float32(0.0)
    var cb = Float32(0.0)
    if p > 0:
        ca = div(_grid(ia), Float32(p))
        agb = sub(agb, _grid(ia))
    if o > 0:
        cg = div(_grid(ig), Float32(o))
        agb = sub(agb, div(_grid(ig), Float32(2.0)))
    if q > 0:
        cb = div(agb, Float32(q))
    # garch_nll_reg with _var_bounds' EWMA bounds formed per step
    var ll = Float32(0.0)
    var rp = Float32(0.0)
    var sp = Float32(0.0)
    var e = backcast
    for tt in range(n):
        if tt > 0:
            e = fma3(Float32(0.06), mul(rp, rp), mul(Float32(0.94), e))
        var b0 = div(e, Float32(1e6))
        var b1 = mul(e, Float32(1e6))
        if b0 < lo_:
            b0 = lo_
        if b1 < up_min:
            b1 = up_min
        if b1 > up_max:
            b1 = up_max
        var v = _garch_step_reg(cw, ca, cg, cb, p, o, q, tt, rp, sp, backcast, b0, b1)
        var x = sub(ld(y, tt), mu0)
        ll = add(ll, garch_term[GARCH_DIST_NORMAL](x, v, GarchDist()))
        rp = x
        sp = v
    ll = mul(Float32(0.5), ll)
    if not (ll <= Float32(3.0e38)):
        ll = Float32(3.0e38)
    st(a.p6, t, ll)


@always_inline
def garch_level(r: FP, n: Int, ge: GarchGen) -> Float32:
    """The mean of |r|^power."""
    var s = Float32(0.0)
    for i in range(n):
        s = add(s, garch_shock[True](ld(r, i), ge))
    return div(s, Float32(n))


@always_inline
def garch_general_words(kr: Int, n: Int) -> Int:
    """The general form's words of one series: X [n, kr], then the least squares table [kr + 1, kr + 2]."""
    return n * kr + (kr + 1) * (kr + 2)


@always_inline
def garch_volatility_row(dst: FP, at: Int, f: FP, n: Int, hold: Int, tid: Int, nt: Int, ge: GarchGen):
    """The general form's conditional volatility of a whole series at dst[at ..]: no value (NaN) for the held-back
    observations, as arch gives none, then the square roots. Thread tid of nt writes its share."""
    for i in range(tid, hold, nt):
        st(dst, at + i, bitcast[DType.float32](UInt32(0x7FC00000)))
    for i in range(tid, n, nt):
        st(dst, at + hold + i, ftz(identical_sqrt(garch_to_variance[True](ld(f, i), ge))))


def op_garch[D: Int, G: Bool](t: Int, a: Args):
    """Series t. p0 y [B, n]; p1 params out [B, 1 + 1 + p + o + q + shapes]
    (mu, omega, alpha, gamma, beta, the density's shapes; mu 0 for a zero mean); p2 info [B, 4]
    out (loglik, iterations); p3 sigma [B, n] out (conditional
    volatility); p4 variance forecast [B, h] out; p5 scratch [B, stride].
    i0 n, i1 h, i2 p, i3 o, i4 q, i5 constant mean, i6 stride.
    D: the innovation density, its shapes estimated in arch's bounds from arch's starting values.
    G (the general form): f2 the power, f3 the held-back observations at the start of the series, f4 the mean's lag
    windows (p8 [lo[nl], hi[nl]]), f5 its regressors (p9 [n, kx], every series' own); their coefficients stand after
    mu in the params row.
    MOJOLEARN_SEQ_GARCH_GRID: i8 1 runs element t as a grid cell
    (`_garch_grid_cell`, p6 [B, GARCH_GRID_N] out); i8 2 takes the
    starting values from p6's argmin instead of the serial grid."""
    comptime if GARCH_GRID and D == GARCH_DIST_NORMAL and not G:
        if a.i8 == 1:
            _garch_grid_cell(t, a)
            return
    var n = a.i0
    var h = a.i1
    var p = a.i2
    var o = a.i3
    var q = a.i4
    var has_mean = a.i5 != 0
    var k = 1 + p + o + q
    var hold = 0
    var kr = 0
    comptime if G:
        hold = Int(a.f3)
        kr = Int(a.f4) + Int(a.f5)
        n -= hold
    var off = (1 if has_mean else 0) + kr
    var np_ = off + k + garch_dist_shapes(D)
    var y = a.p0.unsafe_offset(t * a.i0 + hold)
    var sc = a.p5.unsafe_offset(t * a.i6)
    var r = sc
    var s2 = r.unsafe_offset(n)
    var vb = s2.unsafe_offset(n)
    var x = vb.unsafe_offset(2 * n)
    var lo = x.unsafe_offset(16)
    var hi = lo.unsafe_offset(16)
    var cand = hi.unsafe_offset(16)
    var nm_scr = cand.unsafe_offset(16)
    var ge = GarchGen()
    # resids at the mean's starting value (arch: mean(y) or 0)
    var mu0 = Float32(0.0)
    if has_mean and kr == 0:
        var s = Float32(0.0)
        for i in range(n):
            s = add(s, ld(y, i))
        mu0 = div(s, Float32(n))
        st(x, 0, mu0)
    comptime if G:
        # the regressors and the least squares start, the words past Nelder-Mead's
        var X = nm_scr.unsafe_offset(garch_nm_words(np_, max(p, max(o, q)), h))
        ge = GarchGen(a.f2, kr, X)
        if kr > 0:
            var nl = Int(a.f4)
            var whole = a.p0.unsafe_offset(t * a.i0)
            for i in range(n * kr):
                st(X, i, garch_regressor(whole, a.p9, a.p8, nl, kr - nl, hold + i // kr, i % kr))
            var table = X.unsafe_offset(n * kr)
            for e in range((kr + 1) * (kr + 2)):
                st(table, e, garch_gram_entry(y, ge, n, e))
            garch_mean_start(table, kr, x)
            mu0 = ld(x, 0)
        for i in range(n):
            st(r, i, garch_fit_resid(ld(y, i), mu0, x.unsafe_offset(1), ge, i))
    else:
        for i in range(n):
            st(r, i, sub(ld(y, i), mu0))
    var backcast = _backcast[G](r, n, ge)
    _var_bounds[G](r, n, vb, ge)
    # starting_values: the (alpha, gamma, persistence) grid, best loglik
    var target = Float32(0.0)
    for i in range(n):
        var v = ld(r, i)
        target = fma3(v, v, target)
    target = div(target, Float32(n))
    # omega's bounds are the mean of |r|^power's; the grid starts from the variance in the recursion's scale
    var level = target
    comptime if G:
        level = garch_level(r, n, ge)
        target = garch_from_variance[True](target, ge)
    var best = Float32(3.0e38)
    var grid_done = False
    comptime if GARCH_GRID and not G:
        if a.i8 == 2:
            # the grid's values from p6, in candidate order, the serial
            # loop's strict `<`: the first lowest candidate wins
            grid_done = True
            var nl = a.p6.unsafe_offset(t * GARCH_GRID_N)
            var bc = -1
            for c in range(GARCH_GRID_N):
                var gv = ld(nl, c)
                if gv < best:
                    best = gv
                    bc = c
            if bc >= 0:
                var ia = bc // 16
                var ig = (bc - ia * 16) // 4
                var ib = bc - ia * 16 - ig * 4
                var agb = _pers(ib)
                st(cand, 0, mul(sub(Float32(1.0), agb), target))
                for j in range(k - 1):
                    st(cand, 1 + j, mul(sub(Float32(1.0), agb), target))
                if p > 0:
                    for j in range(p):
                        st(cand, 1 + j, div(_grid(ia), Float32(p)))
                    agb = sub(agb, _grid(ia))
                if o > 0:
                    for j in range(o):
                        st(cand, 1 + p + j, div(_grid(ig), Float32(o)))
                    agb = sub(agb, div(_grid(ig), Float32(2.0)))
                if q > 0:
                    for j in range(q):
                        st(cand, 1 + p + o + j, div(agb, Float32(q)))
                for j in range(k):
                    st(x, j + off, ld(cand, j))
    if not grid_done:
        for ia in range(4):
            for ig in range(4):
                for ib in range(4):
                    var agb = _pers(ib)
                    st(cand, 0, mul(sub(Float32(1.0), agb), target))
                    for j in range(k - 1):
                        st(cand, 1 + j, mul(sub(Float32(1.0), agb), target))
                    if p > 0:
                        for j in range(p):
                            st(cand, 1 + j, div(_grid(ia), Float32(p)))
                        agb = sub(agb, _grid(ia))
                    if o > 0:
                        for j in range(o):
                            st(cand, 1 + p + j, div(_grid(ig), Float32(o)))
                        agb = sub(agb, div(_grid(ig), Float32(2.0)))
                    if q > 0:
                        for j in range(q):
                            st(cand, 1 + p + o + j, div(agb, Float32(q)))
                    var nll = Float32(0.0)
                    var done = False
                    comptime if GARCH_COOP_IDN:
                        # the team's grid (fit_team.mojo garch_team phase 0)
                        if p <= 1 and o <= 1 and q <= 1:
                            # the starting values are scored by the normal likelihood whatever the fit's
                            # density (arch's GARCH.starting_values uses `_gaussian_loglikelihood`)
                            var res = garch_nll_chunks[GARCH_DIST_NORMAL, G](
                                ld(cand, 0), ld(cand, 1) if p > 0 else Float32(0.0),
                                ld(cand, 1 + p) if o > 0 else Float32(0.0),
                                ld(cand, 1 + p + o) if q > 0 else Float32(0.0),
                                y, mu0, r, n, p, o, q, backcast, vb, GarchDist(), ge)
                            if res[1]:
                                nll = res[0]
                                done = True
                    if not done:
                        nll = garch_nll[GARCH_DIST_NORMAL, G](cand, r, n, p, o, q, backcast, vb, s2, GarchDist(), ge)
                    if nll < best:
                        best = nll
                        for j in range(k):
                            st(x, j + off, ld(cand, j))
    # box bounds (arch): mu free, omega [1e-8 v, 10 v], alpha, beta [0, 1],
    # gamma [-1, 2] under a matching alpha else [0, 2]
    if has_mean:
        var mx = Float32(0.0)
        for i in range(n):
            var v = abs(ld(y, i))
            if v > mx:
                mx = v
        st(lo, 0, sub(Float32(0.0), fma3(Float32(10.0), mx, Float32(1.0))))
        st(hi, 0, fma3(Float32(10.0), mx, Float32(1.0)))
    comptime if G:
        # a regression's coefficients are free (arch's bounds are infinite)
        for j in range(off if kr > 0 else 0):
            st(lo, j, Float32(-1.0e30))
            st(hi, j, Float32(1.0e30))
    st(lo, off, mul(Float32(1e-8), level))
    st(hi, off, mul(Float32(10.0), level))
    for j in range(p):
        st(lo, off + 1 + j, Float32(0.0))
        st(hi, off + 1 + j, Float32(1.0))
    for j in range(o):
        st(lo, off + 1 + p + j, Float32(-1.0) if j < p else Float32(0.0))
        st(hi, off + 1 + p + j, Float32(2.0))
    for j in range(q):
        st(lo, off + 1 + p + o + j, Float32(0.0))
        st(hi, off + 1 + p + o + j, Float32(1.0))
    comptime if D == GARCH_DIST_T or D == GARCH_DIST_SKEWT:
        # arch's fit: the standardized residuals at the volatility's starting values give the tail's start
        garch_recursion[G](x.unsafe_offset(off), r, n, p, o, q, backcast, vb, s2, ge)
    garch_shape_start[D, G](x.unsafe_offset(off + k), lo.unsafe_offset(off + k), hi.unsafe_offset(off + k), r, s2, n,
                            ge)
    var obj = GarchObj[D, G](y, r, n, p, o, q, has_mean, backcast, vb, s2, ge)
    # the cycle watch's snapshot: the last garch_snap_words floats of the row
    var snap = a.p5.unsafe_offset(t * a.i6).unsafe_offset(a.i6 - garch_snap_words(np_))
    # one vertex more than the form's coordinates (sequence/garch_words.mojo GARCH_NP_*)
    comptime CAP = 17 if G else 9
    # i7 / f0: the FAST stall stop (sequence/nm.mojo; compiled out of IDENTICAL)
    var it = nelder_mead[GarchObj[D, G], CAP](obj, x, lo, hi, np_, nm_scr, Float32(0.05), Float32(1e-4), 2000,
                                              Float32(1e-6), snap, stall_iters=a.i7, stall_rel=a.f0)
    # one restart from the optimum (a fresh simplex around it): the
    # likelihood is flat along the persistence ridge and a single simplex
    # can stall short of the maximum
    it += nelder_mead[GarchObj[D, G], CAP](obj, x, lo, hi, np_, nm_scr, Float32(0.05), Float32(1e-4), 2000,
                                           Float32(1e-6), snap, stall_iters=a.i7, stall_rel=a.f0)
    var nll = Float32(0.0)
    comptime if GARCH_REG or GARCH_COOP_IDN:
        # (the team's final evaluation is always eval_stored)
        nll = obj.eval_stored(x)     # the sigma output and the forecast read r and s2
    else:
        nll = obj.eval(x)
    var skip = 0 if has_mean else 1  # mu's column, 0 for a zero mean
    var outp = a.p1.unsafe_offset(t * (np_ + skip))
    st(outp, 0, Float32(0.0))
    for j in range(np_):
        st(outp, skip + j, ld(x, j))
    var info = a.p2.unsafe_offset(t * 4)
    st(info, 0, -nll)
    st(info, 1, Float32(it))
    comptime if G:
        garch_volatility_row(a.p3, t * a.i0, s2, n, hold, 0, 1, ge)
    else:
        for i in range(n):
            st(a.p3, t * n + i, ftz(identical_sqrt(ld(s2, i))))
    # _analytic_forecast from the last observation (start = n - 1)
    var par = x.unsafe_offset(off)
    var m = p if p > o else o
    if q > m:
        m = q
    var rr = nm_scr          # m + h squared resids
    var ar = rr.unsafe_offset(m + h)    # m + h squared asymmetric resids
    var sg = ar.unsafe_offset(m + h)    # m + h variances
    var below = garch_asym_weight[D](x.unsafe_offset(off + k), o, h)
    for j in range(m):
        var i = n - m + j
        if i >= 0:
            var v = ld(r, i)
            var e = garch_shock[G](v, ge)
            st(rr, j, e)
            st(ar, j, e if v < Float32(0.0) else Float32(0.0))
            st(sg, j, ld(s2, i))
        else:
            st(rr, j, backcast)
            st(ar, j, mul(below, backcast))
            st(sg, j, backcast)
    # the one-step forecast is the recursion one step past the sample
    for hh in range(h):
        var v = ld(par, 0)
        var sl = hh + m - 1
        for j in range(p):
            v = fma3(ld(par, 1 + j), ld(rr, sl - j), v)
        for j in range(o):
            v = fma3(ld(par, 1 + p + j), ld(ar, sl - j), v)
        for j in range(q):
            v = fma3(ld(par, 1 + p + o + j), ld(sg, sl - j), v)
        if not (v <= Float32(3.0e38)):
            v = Float32(3.0e38)
        st(rr, hh + m, v)
        st(ar, hh + m, mul(below, v))
        st(sg, hh + m, v)
        # (with a power other than 2 the caller asks one step: arch has no analytic forecast past it)
        st(a.p4, t * h + hh, garch_to_variance[G](v, ge))
