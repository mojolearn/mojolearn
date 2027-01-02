# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MORE'S ITERATION FOR A TRUST-REGION STEP, ITS DECISIONS (audit w1006a, 2026-12-28): the damping parameter alpha with
|(A^T A + alpha I)^-1 A^T b| = delta, as scipy's `solve_lsq_trust_region` finds it (optimize/lsq_body.mojo L1). What is
here reads the vectors a solve leaves (optimize/lsq_model.mojo MH_*, n words each) and keeps a few numbers; the solves
between them are the caller's. Two callers run these same statements, so the steps are the same words:
    optimize/lsq_drive_cells.mojo `judge_cell`     a stage a trial, between factorizations of many launches
    optimize/lsq_small.mojo `small_step_kernel`    the whole loop in one launch, where the unknowns are few

The numbers are of the solve's word W (core/width_num.mojo). No launch, no allocation, no state."""
from core.width_num import Num, NumWords, nabs as opt_abs, neps, nfix, ninf as _nd_inf, nint
from optimize.lsq_model import MH_DIAGONAL, MH_IMAGE, MH_STEP, MH_TURNED
from optimize.width_numbers import (
    ndiv as _nd_div, ndot as opt_dot, nmax as opt_max, nmin as opt_min, nmul as _nd_mul, nnorm_inf as opt_norm_inf, nsqrt as opt_sqrt,
    nsub as _nd_sub,
)

#: the most trials of alpha a step takes (scipy's max_iter)
comptime REGION_TRIALS = 10


@always_inline
def region_norm[W: DType](v: NumWords[W], n: Int) -> Num[W]:
    return opt_sqrt(opt_dot(v, v, n))


@always_inline
def region_finite[W: DType](v: NumWords[W], n: Int) -> Bool:
    return opt_norm_inf(v, n) < _nd_inf[W]()


@always_inline
def region_full_rank[W: DType](rdiag: NumWords[W], n: Int, rows: Int) -> Bool:
    """optimize/lsq_body.mojo L2: the smallest |R_ii| above eps rows max |R_ii|."""
    return region_rank_of(rdiag, n, 1, rows)


@always_inline
def region_rank_of[W: DType](r: NumWords[W], n: Int, stride: Int, rows: Int) -> Bool:
    """`region_full_rank` of the n words `stride` apart from r on: a diagonal written out (1), or read where it lies in
    its triangle (lane w1328: its leading dimension and one)."""
    var least = _nd_inf[W]()
    var most = nint[W](0)
    for k in range(n):  # small-loop(over R's diagonal)
        least = opt_min(least, opt_abs(r[k * stride]))
        most = opt_max(most, opt_abs(r[k * stride]))
    return least > _nd_mul(_nd_mul(neps[W](), nint[W](rows)), most)


struct RegionStart[W: DType](ImplicitlyCopyable, Movable):
    """What the Gauss-Newton solve says before any trial: whether A's rank is full, |s|, |A^-T s|^2 and |J diag(d) s|^2."""

    var full: Bool
    var size: Num[Self.W]
    var turned: Num[Self.W]
    var bent: Num[Self.W]

    @always_inline
    def __init__(out self):
        self.full = False
        self.size = nint[Self.W](0)
        self.turned = nint[Self.W](0)
        self.bent = nint[Self.W](0)

    @always_inline
    def __init__(out self, home: NumWords[Self.W], n: Int, rows: Int):
        """From the solve's vectors; `rows` the residuals' count (L2)."""
        var turned = home.words_from(MH_TURNED * n)
        var image = home.words_from(MH_IMAGE * n)
        self.full = region_full_rank(home.words_from(MH_DIAGONAL * n), n, rows)
        self.size = region_norm(home.words_from(MH_STEP * n), n)
        self.turned = opt_dot(turned, turned, n)
        self.bent = opt_dot(image, image, n)

    @always_inline
    def inside(self, delta: Num[Self.W]) -> Bool:
        """The Gauss-Newton step itself is the answer (alpha 0)."""
        return self.full and self.size <= delta


struct RegionWalk[W: DType](ImplicitlyCopyable, Movable):
    """alpha and the bounds it is known to lie between."""

    var alpha: Num[Self.W]
    var lower: Num[Self.W]
    var upper: Num[Self.W]
    var delta: Num[Self.W]

    @always_inline
    def __init__(out self):
        self.alpha = nint[Self.W](0)
        self.lower = nint[Self.W](0)
        self.upper = nint[Self.W](0)
        self.delta = nint[Self.W](0)

    @always_inline
    def __init__(out self, start: RegionStart[Self.W], gn: Num[Self.W], delta: Num[Self.W], alpha: Num[Self.W]):
        """`gn` |A^T b|; `alpha` the last step's."""
        self.alpha = alpha
        self.lower = nint[Self.W](0)
        self.upper = _nd_div(gn, delta)
        self.delta = delta
        if start.full:
            self.lower = _nd_div(_nd_mul(_nd_sub(start.size, delta), start.size), start.turned)
        elif alpha == nint[Self.W](0):
            self.alpha = _nd_mul(nfix[Self.W, 0.001](), self.upper)

    @always_inline
    def aim(mut self):
        """Before a trial: an alpha outside its bounds is put between them."""
        if not (self.alpha >= self.lower) or not (self.alpha <= self.upper):
            self.alpha = opt_max(_nd_mul(nfix[Self.W, 0.001](), self.upper), opt_sqrt(_nd_mul(self.lower, self.upper)))

    @always_inline
    def judge(mut self, solved: Bool, norm: Num[Self.W], slope: Num[Self.W]) -> Bool:
        """After the trial at alpha: |p| and its derivative there (`solved` False: the system was singular or overflowed).
        True when |p| is within 1 % of delta; else alpha is the next to try."""
        if not solved:
            self.lower = opt_max(self.lower, _nd_mul(nfix[Self.W, 0.001](), self.upper))
            self.alpha = self.upper
            return False
        var phi = _nd_sub(norm, self.delta)
        if phi < nint[Self.W](0):
            self.upper = self.alpha
        var ratio = _nd_div(phi, slope)
        self.lower = opt_max(self.lower, _nd_sub(self.alpha, ratio))
        if opt_abs(phi) < _nd_mul(nfix[Self.W, 0.01](), self.delta):
            return True
        self.alpha = _nd_sub(self.alpha, _nd_div(_nd_mul(norm, ratio), self.delta))
        return False


@always_inline
def region_damped[W: DType](home: NumWords[W], n: Int, p: NumWords[W], mut norm: Num[W], mut slope: Num[W], mut bent: Num[W]) -> Bool:
    """From a damped solve's vectors: p = -s, |p|, the derivative of |p| in alpha, -|R_a^-T p|^2 / |p|, and |J diag(d) p|^2.
    False when the system is singular or overflows."""
    var s = home.words_from(MH_STEP * n)
    var turned = home.words_from(MH_TURNED * n)
    var image = home.words_from(MH_IMAGE * n)
    for k in range(n):  # small-loop(over the unknowns)
        p[k] = -s[k]
    norm = region_norm(s, n)
    slope = _nd_div(-opt_dot(turned, turned, n), norm)
    bent = opt_dot(image, image, n)
    return region_finite(s, n)


@always_inline
def region_finish[W: DType](solved: Bool, norm: Num[W], delta: Num[W], gn: Num[W], g: NumWords[W], n: Int, p: NumWords[W], mut bent: Num[W]):
    """After the last trial: p put on the boundary exactly, as scipy does; the steepest descent step of that length where
    no trial was solved (its image is not known: bent -1)."""
    if not solved or not (norm > nint[W](0)) or not region_finite(p, n):
        for k in range(n):  # small-loop(over the unknowns)
            p[k] = _nd_mul(-_nd_div(delta, gn), g[k])
        bent = nint[W](-1)
        return
    var scale = _nd_div(delta, norm)
    bent = _nd_mul(_nd_mul(scale, scale), bent)
    for k in range(n):  # small-loop(over the unknowns)
        p[k] = _nd_mul(scale, p[k])
