# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MORE'S ITERATION FOR A TRUST-REGION STEP, ITS DECISIONS (audit w1006a, 2026-12-28): the damping parameter alpha with
|(A^T A + alpha I)^-1 A^T b| = delta, as scipy's `solve_lsq_trust_region` finds it (optimize/lsq_body.mojo L1). What is
here reads the vectors a solve leaves (optimize/lsq_model.mojo MH_*, n words each) and keeps a few numbers; the solves
between them are the caller's. Two callers run these same statements, so the steps are the same words:
    optimize/lsq_body.mojo `_Region.step`          the host's loop, a factorization of many launches at each trial
    optimize/lsq_small.mojo `small_step_kernel`    the whole loop in one launch, where the unknowns are few

No launch, no allocation, no state."""
from checks.numerics import _nd_div, _nd_inf, _nd_mul, _nd_sub
from optimize.linalg_body import opt_abs, opt_dot, opt_max, opt_min, opt_norm_inf, opt_sqrt
from optimize.lsq_cells import LSQ_EPS
from optimize.lsq_model import MH_DIAGONAL, MH_IMAGE, MH_STEP, MH_TURNED
from optimize.simplex_body import VF

#: the most trials of alpha a step takes (scipy's max_iter)
comptime REGION_TRIALS = 10


@always_inline
def region_norm(v: VF, n: Int) -> Float32:
    return opt_sqrt(opt_dot(v.raw(), v.raw(), n))


@always_inline
def region_finite(v: VF, n: Int) -> Bool:
    return opt_norm_inf(v.raw(), n) < _nd_inf()


@always_inline
def region_full_rank(rdiag: VF, n: Int, rows: Int) -> Bool:
    """optimize/lsq_body.mojo L2: the smallest |R_ii| above eps rows max |R_ii|."""
    return region_rank_of(rdiag, n, 1, rows)


@always_inline
def region_rank_of(r: VF, n: Int, stride: Int, rows: Int) -> Bool:
    """`region_full_rank` of the n words `stride` apart from r on: a diagonal written out (1), or read where it lies in
    its triangle (lane w1328: its leading dimension and one)."""
    var least = _nd_inf()
    var most = Float32(0)
    for k in range(n):  # small-loop(over R's diagonal)
        least = opt_min(least, opt_abs(r[k * stride]))
        most = opt_max(most, opt_abs(r[k * stride]))
    return least > _nd_mul(_nd_mul(LSQ_EPS, Float32(rows)), most)


struct RegionStart(ImplicitlyCopyable, Movable):
    """What the Gauss-Newton solve says before any trial: whether A's rank is full, |s|, |A^-T s|^2 and |J diag(d) s|^2."""

    var full: Bool
    var size: Float32
    var turned: Float32
    var bent: Float32

    @always_inline
    def __init__(out self):
        self.full = False
        self.size = Float32(0)
        self.turned = Float32(0)
        self.bent = Float32(0)

    @always_inline
    def __init__(out self, home: VF, n: Int, rows: Int):
        """From the solve's vectors; `rows` the residuals' count (L2)."""
        var turned = home.words_from(MH_TURNED * n)
        var image = home.words_from(MH_IMAGE * n)
        self.full = region_full_rank(home.words_from(MH_DIAGONAL * n), n, rows)
        self.size = region_norm(home.words_from(MH_STEP * n), n)
        self.turned = opt_dot(turned.raw(), turned.raw(), n)
        self.bent = opt_dot(image.raw(), image.raw(), n)

    @always_inline
    def inside(self, delta: Float32) -> Bool:
        """The Gauss-Newton step itself is the answer (alpha 0)."""
        return self.full and self.size <= delta


struct RegionWalk(ImplicitlyCopyable, Movable):
    """alpha and the bounds it is known to lie between."""

    var alpha: Float32
    var lower: Float32
    var upper: Float32
    var delta: Float32

    @always_inline
    def __init__(out self):
        self.alpha = Float32(0)
        self.lower = Float32(0)
        self.upper = Float32(0)
        self.delta = Float32(0)

    @always_inline
    def __init__(out self, start: RegionStart, gn: Float32, delta: Float32, alpha: Float32):
        """`gn` |A^T b|; `alpha` the last step's."""
        self.alpha = alpha
        self.lower = Float32(0)
        self.upper = _nd_div(gn, delta)
        self.delta = delta
        if start.full:
            self.lower = _nd_div(_nd_mul(_nd_sub(start.size, delta), start.size), start.turned)
        elif alpha == Float32(0):
            self.alpha = _nd_mul(Float32(0.001), self.upper)

    @always_inline
    def aim(mut self):
        """Before a trial: an alpha outside its bounds is put between them."""
        if not (self.alpha >= self.lower) or not (self.alpha <= self.upper):
            self.alpha = opt_max(_nd_mul(Float32(0.001), self.upper), opt_sqrt(_nd_mul(self.lower, self.upper)))

    @always_inline
    def judge(mut self, solved: Bool, norm: Float32, slope: Float32) -> Bool:
        """After the trial at alpha: |p| and its derivative there (`solved` False: the system was singular or overflowed).
        True when |p| is within 1 % of delta; else alpha is the next to try."""
        if not solved:
            self.lower = opt_max(self.lower, _nd_mul(Float32(0.001), self.upper))
            self.alpha = self.upper
            return False
        var phi = _nd_sub(norm, self.delta)
        if phi < Float32(0):
            self.upper = self.alpha
        var ratio = _nd_div(phi, slope)
        self.lower = opt_max(self.lower, _nd_sub(self.alpha, ratio))
        if opt_abs(phi) < _nd_mul(Float32(0.01), self.delta):
            return True
        self.alpha = _nd_sub(self.alpha, _nd_div(_nd_mul(norm, ratio), self.delta))
        return False


@always_inline
def region_damped(home: VF, n: Int, p: VF, mut norm: Float32, mut slope: Float32, mut bent: Float32) -> Bool:
    """From a damped solve's vectors: p = -s, |p|, the derivative of |p| in alpha, -|R_a^-T p|^2 / |p|, and |J diag(d) p|^2.
    False when the system is singular or overflows."""
    var s = home.words_from(MH_STEP * n)
    var turned = home.words_from(MH_TURNED * n)
    var image = home.words_from(MH_IMAGE * n)
    for k in range(n):  # small-loop(over the unknowns)
        p[k] = -s[k]
    norm = region_norm(s, n)
    slope = _nd_div(-opt_dot(turned.raw(), turned.raw(), n), norm)
    bent = opt_dot(image.raw(), image.raw(), n)
    return region_finite(s, n)


@always_inline
def region_finish(solved: Bool, norm: Float32, delta: Float32, gn: Float32, g: VF, n: Int, p: VF, mut bent: Float32):
    """After the last trial: p put on the boundary exactly, as scipy does; the steepest descent step of that length where
    no trial was solved (its image is not known: bent -1)."""
    if not solved or not (norm > Float32(0)) or not region_finite(p, n):
        for k in range(n):  # small-loop(over the unknowns)
            p[k] = _nd_mul(-_nd_div(delta, gn), g[k])
        bent = Float32(-1)
        return
    var scale = _nd_div(delta, norm)
    bent = _nd_mul(_nd_mul(scale, scale), bent)
    for k in range(n):  # small-loop(over the unknowns)
        p[k] = _nd_mul(scale, p[k])
