# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CSP and SPoC's analytic checks (lane new-csp, 2026-12-06): properties that follow from the mathematics, no
reference library. Each `check_*` raises on the first failure; `run_checks()` runs them all; the TestSuite wrapper is
checks/native_tests/signal_csp_check.mojo; the device column's equality with these words is
checks/native_tests/signal_csp_device_check.mojo. The data are the fixed epochs `csp_case_*` build (also used by
the device check), so every expectation below is derived by hand.

  two classes   class A: ch0 = [2,-2,2,-2], ch1 = [1,1,-1,-1] (C_A = diag(4, 1)); class B: ch0 = [1,1,-1,-1],
                ch1 = [3,-3,3,-3] (C_B = diag(1, 9)); eigh(C_A, C_A + C_B) = {4/5 on e0 / sqrt 5, 1/10 on
                e1 / sqrt 10} (v' B v = 1); 'mutual_info' orders |lambda - 0.5| descending (e1 first); patterns_ =
                pinv(V) = [[0, sqrt 10], [sqrt 5, 0]]; band powers 1/10, 9/10 (filter 0) and 4/5, 1/5 (filter 1):
                mean_ [0.5, 0.5], std_ [0.4, 0.3]; transform = their logs; 'alternate' swaps the two filters.
  sources       four channels mixing four orthogonal Walsh sources s_i (s_i s_j' = T delta_ij) by a fixed
                invertible A: class 0 scales s_0 by 3, class 1 scales s_1 by 3, so C_k = A D_k^2 A' and every
                generalized eigenvector v satisfies v' A ∝ a unit row: the two discriminative filters (lambda 9/10 and
                1/10, the first two in the 'mutual_info' order) each see ONE of s_0, s_1 (|f a_j| / max_j |f a_j| <
                1e-3 for the other three columns a_j of A), and their patterns are parallel to the columns a_0, a_1
                (|cos| > 1 - 1e-4): the recovered filters span the known discriminative subspace.
  three classes A, B and C (ch0 = [1,1,-1,-1], ch1 = [1,-1,1,-1]: diag(1, 1)): diagonal covariances, so Pham's
                diagonalizer stays I; normalized under diag(2, 11/3); MNE's mutual information 0.068650 (ch0),
                0.073615 (ch1): filters_ = [[0, 1/sqrt(11/3)], [1/sqrt 2, 0]].
  SPoC          y = s^2 = [1, 4, 9, 16], ch0 = s [1,-1,1,-1], ch1 = [1,1,-1,-1]: C = diag(7.5, 1), Cz = diag(std y,
                0) = diag(5.678908, 0): filters_ = [[1/sqrt 7.5, 0], [0, 1]], eigenvalues_ [0.757188, 0].
  csp_space     the mean over times of the squared 'csp_space' output is the 'average_power' feature before its
                log (exp of the log transform), to 1e-5 relative.
  rank          three channels with ch2 = ch0 + ch1 (rank 2): rank None estimates 2 and gives 2 filters, each
                orthogonal to (1, 1, -1) up to rounding (the null direction of the data).
Signs of the filters are the eigensolver's: every comparison reads |value|.
"""
from std.math import sqrt, log, exp
from checks.native_tests.testsuite_cases import require
from signal.csp import (
    CspRequest, CspFitted, CspTransform, CSP_KIND_CSP, CSP_KIND_SPOC, CSP_ORDER_ALTERNATE, CSP_INTO_POWER,
    CSP_INTO_SPACE, CSP_LOG_NONE, CSP_RANK_ESTIMATE,
)
from signal.host.csp_host import csp_fit_host, csp_transform_host


struct CspCase(Movable):
    """One case's data: X (n x c x t), the class codes or the target, and the request."""
    var x: List[Float32]
    var codes: List[Int32]
    var y: List[Float32]
    var req: CspRequest

    def __init__(out self):
        self.x = List[Float32]()
        self.codes = List[Int32]()
        self.y = List[Float32]()
        self.req = CspRequest()

    def bind(mut self):
        """The request's addresses (after the lists are final)."""
        self.req.x = Int(self.x.unsafe_ptr())
        if len(self.codes) > 0:
            self.req.codes = Int(self.codes.unsafe_ptr())
        if len(self.y) > 0:
            self.req.y = Int(self.y.unsafe_ptr())


def _push(mut x: List[Float32], values: List[Float32]):
    for i in range(len(values)):  # small-loop(one channel's samples)
        x.append(values[i])


def csp_case_two(classes: Int) -> CspCase:
    """Two epochs of A, two of B (and with classes 3 one of C), 2 channels x 4 times (module note)."""
    var c = CspCase()
    var a0: List[Float32] = [2.0, -2.0, 2.0, -2.0]
    var a1: List[Float32] = [1.0, 1.0, -1.0, -1.0]
    var b0: List[Float32] = [1.0, 1.0, -1.0, -1.0]
    var b1: List[Float32] = [3.0, -3.0, 3.0, -3.0]
    var c0: List[Float32] = [1.0, 1.0, -1.0, -1.0]
    var c1: List[Float32] = [1.0, -1.0, 1.0, -1.0]
    for _e in range(2):  # small-loop(two epochs of A)
        _push(c.x, a0)
        _push(c.x, a1)
        c.codes.append(Int32(0))
    for _e in range(2):  # small-loop(two epochs of B)
        _push(c.x, b0)
        _push(c.x, b1)
        c.codes.append(Int32(1))
    if classes == 3:
        _push(c.x, c0)
        _push(c.x, c1)
        c.codes.append(Int32(2))
    c.req.kind = CSP_KIND_CSP
    c.req.n_components = 2
    c.req.n = len(c.codes)
    c.req.c = 2
    c.req.t = 4
    c.req.classes = classes
    c.bind()
    return c^


def csp_case_sources() -> CspCase:
    """Four channels mixing four orthogonal Walsh sources (module note), three epochs per class, T = 8."""
    var c = CspCase()
    var s: List[List[Float32]] = [
        [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
    ]
    var a = csp_mixing()
    for k in range(2):  # small-loop(the classes)
        for _e in range(3):  # small-loop(three epochs a class)
            for ch in range(4):  # small-loop(the channels)
                for t in range(8):  # small-loop(the times)
                    var v = Float32(0)
                    for j in range(4):  # small-loop(the sources)
                        var scale = Float32(3) if j == k else Float32(1)
                        v += a[ch * 4 + j] * scale * s[j][t]
                    c.x.append(v)
            c.codes.append(Int32(k))
    c.req.kind = CSP_KIND_CSP
    c.req.n_components = 4
    c.req.n = 6
    c.req.c = 4
    c.req.t = 8
    c.req.classes = 2
    c.bind()
    return c^


def csp_mixing() -> List[Float32]:
    """The fixed invertible mixing matrix A (4 x 4, row-major; column j is source j's field)."""
    var a: List[Float32] = [1.0, 0.5, 0.0, 0.2, 0.3, 1.0, 0.4, 0.0, 0.0, 0.2, 1.0, 0.5, 0.1, 0.0, 0.3, 1.0]
    return a^


def csp_case_spoc() -> CspCase:
    """SPoC's target y = s^2 (module note)."""
    var c = CspCase()
    var b1: List[Float32] = [1.0, 1.0, -1.0, -1.0]
    for e in range(4):  # small-loop(four epochs)
        var s = Float32(e + 1)
        var ch0: List[Float32] = [s, -s, s, -s]
        _push(c.x, ch0)
        _push(c.x, b1)
        c.y.append(s * s)
    c.req.kind = CSP_KIND_SPOC
    c.req.n_components = 2
    c.req.n = 4
    c.req.c = 2
    c.req.t = 4
    c.bind()
    return c^


def csp_case_rank() -> CspCase:
    """Three channels, ch2 = ch0 + ch1 (rank 2), two classes of three epochs, T = 8."""
    var c = CspCase()
    var s0: List[Float32] = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    var s1: List[Float32] = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0]
    for k in range(2):  # small-loop(the classes)
        for _e in range(3):  # small-loop(three epochs a class)
            var g0 = Float32(2) if k == 0 else Float32(1)
            var g1 = Float32(1) if k == 0 else Float32(2)
            for t in range(8):  # small-loop(ch0)
                c.x.append(g0 * s0[t])
            for t in range(8):  # small-loop(ch1)
                c.x.append(g1 * s1[t])
            for t in range(8):  # small-loop(ch2 = ch0 + ch1)
                c.x.append(g0 * s0[t] + g1 * s1[t])
            c.codes.append(Int32(k))
    c.req.kind = CSP_KIND_CSP
    c.req.n_components = 4
    c.req.n = 6
    c.req.c = 3
    c.req.t = 8
    c.req.classes = 2
    c.req.rank = CSP_RANK_ESTIMATE
    c.bind()
    return c^


def _near(got: Float32, want: Float64, tol: Float64) -> Bool:
    return abs(abs(Float64(got)) - abs(want)) <= tol * (1.0 + abs(want))


def check_two_classes() raises:
    var c = csp_case_two(2)
    var fit = csp_fit_host(c.req)
    var f = fit.filters.copy()
    require(fit.rank == 2 and len(f) == 4, "two classes: 2 filters of 2 channels, got rank " + String(fit.rank))
    require(abs(f[0]) <= 1e-6 and _near(f[1], 1.0 / sqrt(10.0), 1e-5) and _near(f[2], 1.0 / sqrt(5.0), 1e-5)
            and abs(f[3]) <= 1e-6, "two classes: filters_ " + String(f[0]) + " " + String(f[1]) + " " + String(f[2])
            + " " + String(f[3]))
    var p = fit.patterns.copy()
    require(abs(p[0]) <= 1e-5 and _near(p[1], sqrt(10.0), 1e-5) and _near(p[2], sqrt(5.0), 1e-5)
            and abs(p[3]) <= 1e-5, "two classes: patterns_ " + String(p[1]) + " " + String(p[2]))
    require(_near(fit.mean[0], 0.5, 1e-5) and _near(fit.mean[1], 0.5, 1e-5) and _near(fit.std[0], 0.4, 1e-5)
            and _near(fit.std[1], 0.3, 1e-5), "two classes: mean_ / std_")
    require(_near(fit.eigenvalues[0], 0.1, 1e-5) and _near(fit.eigenvalues[1], 0.8, 1e-5), "two classes: eigenvalues_")
    var out = List[Float32](length=8, fill=Float32(0))
    var tr = CspTransform()
    tr.n = 4
    tr.c = 2
    tr.t = 4
    tr.k = 2
    tr.into = CSP_INTO_POWER
    tr.log = True
    tr.dst = Int(out.unsafe_ptr())
    csp_transform_host(tr, c.req.x, fit.filters, fit.mean, fit.std)
    require(_near(out[0], log(0.1), 1e-5) and _near(out[1], log(0.8), 1e-5) and _near(out[6], log(0.9), 1e-5)
            and _near(out[7], log(0.2), 1e-5), "two classes: transform " + String(out[0]) + " " + String(out[7]))
    # 'alternate': the largest eigenvalue's filter first
    var alt = csp_case_two(2)
    alt.req.order = CSP_ORDER_ALTERNATE
    var fa = csp_fit_host(alt.req)
    require(_near(fa.filters[0], 1.0 / sqrt(5.0), 1e-5) and abs(fa.filters[1]) <= 1e-6, "alternate: filters_ row 0")
    # log=False: standardized
    tr.log = False
    csp_transform_host(tr, c.req.x, fit.filters, fit.mean, fit.std)
    require(abs(Float64(out[0]) + 1.0) <= 1e-4 and abs(Float64(out[1]) - 1.0) <= 1e-4,
            "log=False: (power - mean_) / std_ of epoch 0 = [-1, 1], got " + String(out[0]) + " " + String(out[1]))
    _ = c^
    _ = alt^


def check_sources() raises:
    var c = csp_case_sources()
    var fit = csp_fit_host(c.req)
    var a = csp_mixing()
    var hits = List[Int]()
    for row in range(2):  # the two discriminative filters
        var proj = List[Float64](length=4, fill=0.0)
        var top = 0.0
        var at = 0
        for j in range(4):  # f a_j for every source
            var s = 0.0
            for ch in range(4):
                s += Float64(fit.filters[row * 4 + ch]) * Float64(a[ch * 4 + j])
            proj[j] = abs(s)
            if proj[j] > top:
                top = proj[j]
                at = j
        require(at == 0 or at == 1, "sources: filter " + String(row) + " sees source " + String(at))
        for j in range(4):
            if j != at:
                require(proj[j] <= 1e-3 * top, "sources: filter " + String(row) + " leaks source " + String(j))
        hits.append(at)
        # its pattern is parallel to the source's field a_at
        var dot = 0.0
        var nn = 0.0
        var na = 0.0
        for ch in range(4):
            var pv = Float64(fit.patterns[row * 4 + ch])
            var av = Float64(a[ch * 4 + at])
            dot += pv * av
            nn += pv * pv
            na += av * av
        require(abs(dot) / sqrt(nn * na) > 1.0 - 1e-4, "sources: pattern " + String(row) + " is not parallel to a_"
                + String(at))
    require(hits[0] != hits[1], "sources: the two discriminative filters see the same source")
    _ = c^


def check_three_classes() raises:
    var c = csp_case_two(3)
    var fit = csp_fit_host(c.req)
    var f = fit.filters.copy()
    require(abs(f[0]) <= 1e-5 and _near(f[1], 0.522233, 1e-5) and _near(f[2], 0.707107, 1e-5) and abs(f[3]) <= 1e-5,
            "three classes: filters_ " + String(f[0]) + " " + String(f[1]) + " " + String(f[2]) + " " + String(f[3]))
    require(len(fit.eigenvalues) == 0, "three classes: no eigenvalues (the order is the mutual information's)")
    _ = c^


def check_spoc() raises:
    var c = csp_case_spoc()
    var fit = csp_fit_host(c.req)
    var f = fit.filters.copy()
    require(_near(f[0], 0.365148, 1e-5) and abs(f[1]) <= 1e-6 and abs(f[2]) <= 1e-6 and _near(f[3], 1.0, 1e-5),
            "SPoC: filters_ " + String(f[0]) + " " + String(f[3]))
    require(_near(fit.eigenvalues[0], 0.757188, 1e-5) and abs(fit.eigenvalues[1]) <= 1e-6, "SPoC: eigenvalues_")
    _ = c^


def check_csp_space() raises:
    var c = csp_case_sources()
    var fit = csp_fit_host(c.req)
    var power = List[Float32](length=6 * 2, fill=Float32(0))
    var space = List[Float32](length=6 * 2 * 8, fill=Float32(0))
    var tr = CspTransform()
    tr.n = 6
    tr.c = 4
    tr.t = 8
    tr.k = 2
    tr.into = CSP_INTO_POWER
    tr.log = True
    tr.dst = Int(power.unsafe_ptr())
    csp_transform_host(tr, c.req.x, fit.filters, fit.mean, fit.std)
    tr.into = CSP_INTO_SPACE
    tr.dst = Int(space.unsafe_ptr())
    csp_transform_host(tr, c.req.x, fit.filters, fit.mean, fit.std)
    for e in range(6):
        for j in range(2):
            var s = 0.0
            for t in range(8):
                var v = Float64(space[(e * 2 + j) * 8 + t])
                s += v * v
            var want = exp(Float64(power[e * 2 + j]))
            require(abs(s / 8.0 - want) <= 1e-5 * (1.0 + want), "csp_space power != average_power at epoch "
                    + String(e) + " filter " + String(j))
    _ = c^


def check_rank() raises:
    var c = csp_case_rank()
    var fit = csp_fit_host(c.req)
    require(fit.rank == 2, "rank None: estimated " + String(fit.rank) + ", want 2 (ch2 = ch0 + ch1)")
    require(len(fit.filters) == 2 * 3, "rank 2: two filters of three channels")
    for row in range(2):
        var dot = Float64(fit.filters[row * 3]) + Float64(fit.filters[row * 3 + 1]) - Float64(fit.filters[row * 3 + 2])
        var nn = 0.0
        for ch in range(3):
            nn += Float64(fit.filters[row * 3 + ch]) ** 2
        require(abs(dot) <= 1e-3 * sqrt(nn * 3.0), "rank 2: filter " + String(row) + " leaves the data's span")
    _ = c^


def run_checks() raises:
    check_two_classes()
    check_sources()
    check_three_classes()
    check_spoc()
    check_csp_space()
    check_rank()
