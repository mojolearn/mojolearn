# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CSP and SPoC's analytic checks (lane new-csp, 2026-12-06): properties that follow from the mathematics, no
reference library. Each `check_*` raises on the first failure; `run_checks()` runs them all; the TestSuite wrapper is
checks/native_tests/signal_csp_check.mojo; the device column's equality with these words is
checks/native_tests/signal_csp_device_check.mojo. The data are the fixed epochs `csp_case_*` build (also used by
the device check), so every expectation below is derived by hand.

  unbiasing     (AUDIT, audit-new-csp) MNE multiplies every estimate by n / (n - 1), n its sample count
                (`_compute_covariance_auto`): a class of two 4-sample epochs is 8 / 7 of its biased covariance,
                one 4-sample epoch 4 / 3. Below, UB = 7 / 8 (two classes of 8 samples each).
  two classes   class A: ch0 = [2,-2,2,-2], ch1 = [1,1,-1,-1] (biased C_A = diag(4, 1)); class B: ch0 =
                [1,1,-1,-1], ch1 = [3,-3,3,-3] (diag(1, 9)); both times 8 / 7, so eigh(C_A, C_A + C_B) = {4/5 on
                e0 sqrt(UB / 5), 1/10 on e1 sqrt(UB / 10)} (v' B v = 1); 'mutual_info' orders |lambda - 0.5|
                descending (e1 first); patterns_ = pinv(V) = [[0, sqrt(10 / UB)], [sqrt(5 / UB), 0]]; band powers
                UB (1/10, 9/10) (filter 0) and UB (4/5, 1/5) (filter 1): mean_ UB [0.5, 0.5], std_ UB [0.4, 0.3];
                transform = their logs; log=False gives [-1, 1] whatever UB; 'alternate' swaps the two filters.
  sources       four channels mixing four orthogonal Walsh sources s_i (s_i s_j' = T delta_ij) by a fixed
                invertible A: class 0 scales s_0 by 3, class 1 scales s_1 by 3, so C_k = A D_k^2 A' and every
                generalized eigenvector v satisfies v' A ∝ a unit row: the two discriminative filters (lambda 9/10 and
                1/10, the first two in the 'mutual_info' order) each see ONE of s_0, s_1 (|f a_j| / max_j |f a_j| <
                1e-3 for the other three columns a_j of A), and their patterns are parallel to the columns a_0, a_1
                (|cos| > 1 - 1e-4): the recovered filters span the known discriminative subspace.
  three classes A, B (8 samples each: 8 / 7) and C (one epoch, ch0 = [1,1,-1,-1], ch1 = [1,-1,1,-1]: diag(1, 1)
                times 4 / 3): diagonal covariances, so Pham's diagonalizer stays I; normalized under the
                channel-weighted mean (MNE's 'concat' weights: equal) diag(148/63, 268/63); MNE's mutual information
                (t_k = C_k[j, j] / m_j, aa = sum p log sqrt t, bb = sum p (t^2 - 1), -(aa + 3/16 bb^2)) 0.065815
                (ch0) < 0.075680 (ch1): filters_ = [[0, sqrt(63/268)], [sqrt(63/148), 0]] = [[0, 0.484845],
                [0.652438, 0]].
  SPoC          y = s^2 = [1, 4, 9, 16], ch0 = s [1,-1,1,-1], ch1 = [1,1,-1,-1]: every epoch 4 / 3 of its biased
                covariance, C = diag(10, 4/3), Cz = 4/3 diag(std y, 0) = 4/3 diag(5.678908, 0): filters_ =
                [[1/sqrt 10, 0], [0, sqrt(3/4)]], eigenvalues_ [0.757188, 0] (the factor cancels in lambda).
  rank64        (AUDIT) the float64 rank: three channels a, b and the float32 word -(a + b) (an average reference
                rounded to float32: the null direction holds only to rounding) have rank 2; the same with a
                genuine 1e-4 component added to the third channel (an eigenvalue ~1e-8 of the largest, which
                float32 eigenvalues cannot tell from rounding) has rank 3.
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
    CSP_INTO_SPACE, CSP_LOG_NONE, CSP_RANK_ESTIMATE, CSP_KIND_XDAWN, CSP_REG_FIXED, CSP_REG_LEDOIT_WOLF, CSP_REG_OAS, CSP_REG_SHRUNK,
)
from signal.host.csp_host import csp_fit_host, csp_transform_host, CspHost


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
    var ub = 7.0 / 8.0  # MNE's unbiasing of 8-sample estimates (module note)
    require(fit.rank == 2 and len(f) == 4, "two classes: 2 filters of 2 channels, got rank " + String(fit.rank))
    require(abs(f[0]) <= 1e-6 and _near(f[1], sqrt(ub / 10.0), 1e-5) and _near(f[2], sqrt(ub / 5.0), 1e-5)
            and abs(f[3]) <= 1e-6, "two classes: filters_ " + String(f[0]) + " " + String(f[1]) + " " + String(f[2])
            + " " + String(f[3]))
    var p = fit.patterns.copy()
    require(abs(p[0]) <= 1e-5 and _near(p[1], sqrt(10.0 / ub), 1e-5) and _near(p[2], sqrt(5.0 / ub), 1e-5)
            and abs(p[3]) <= 1e-5, "two classes: patterns_ " + String(p[1]) + " " + String(p[2]))
    require(_near(fit.mean[0], 0.5 * ub, 1e-5) and _near(fit.mean[1], 0.5 * ub, 1e-5)
            and _near(fit.std[0], 0.4 * ub, 1e-5) and _near(fit.std[1], 0.3 * ub, 1e-5), "two classes: mean_ / std_")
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
    require(_near(out[0], log(0.1 * ub), 1e-5) and _near(out[1], log(0.8 * ub), 1e-5)
            and _near(out[6], log(0.9 * ub), 1e-5) and _near(out[7], log(0.2 * ub), 1e-5),
            "two classes: transform " + String(out[0]) + " " + String(out[7]))
    # 'alternate': the largest eigenvalue's filter first
    var alt = csp_case_two(2)
    alt.req.order = CSP_ORDER_ALTERNATE
    var fa = csp_fit_host(alt.req)
    require(_near(fa.filters[0], sqrt(ub / 5.0), 1e-5) and abs(fa.filters[1]) <= 1e-6, "alternate: filters_ row 0")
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
    require(abs(f[0]) <= 1e-5 and _near(f[1], sqrt(63.0 / 268.0), 1e-5) and _near(f[2], sqrt(63.0 / 148.0), 1e-5)
            and abs(f[3]) <= 1e-5,
            "three classes: filters_ " + String(f[0]) + " " + String(f[1]) + " " + String(f[2]) + " " + String(f[3]))
    require(len(fit.eigenvalues) == 0, "three classes: no eigenvalues (the order is the mutual information's)")
    _ = c^


def check_spoc() raises:
    var c = csp_case_spoc()
    var fit = csp_fit_host(c.req)
    var f = fit.filters.copy()
    require(_near(f[0], 1.0 / sqrt(10.0), 1e-5) and abs(f[1]) <= 1e-6 and abs(f[2]) <= 1e-6
            and _near(f[3], sqrt(0.75), 1e-5),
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


def csp_case_avgref(genuine: Float32) -> CspCase:
    """Three channels a, b, fl(-(a + b)) + genuine c (module note "rank64"), two classes of three epochs, T = 16:
    a and b are sums of decimal fractions (not exact in binary), so fl(a + b) rounds."""
    var c = CspCase()
    for k in range(2):  # small-loop(the classes)
        for e in range(3):  # small-loop(three epochs a class)
            var ga = Float32(1.3) if k == 0 else Float32(0.7)
            var a = List[Float32]()
            var b = List[Float32]()
            var w = List[Float32]()
            for t in range(16):  # small-loop(the times)
                var s = Float32(t + 3 * e + 1)
                a.append(ga * (Float32(0.1) * s - Float32(0.85)))
                b.append(Float32(0.3) * Float32(((t * 7 + e) % 11)) - Float32(1.45))
                w.append(Float32(1.0) if ((t * 5 + e) % 3) == 0 else Float32(-0.5))
            for t in range(16):  # small-loop(a)
                c.x.append(a[t])
            for t in range(16):  # small-loop(b)
                c.x.append(b[t])
            for t in range(16):  # small-loop(the referenced third channel)
                c.x.append(-(a[t] + b[t]) + genuine * w[t])
            c.codes.append(Int32(k))
    c.req.kind = CSP_KIND_CSP
    c.req.n_components = 4
    c.req.n = 6
    c.req.c = 3
    c.req.t = 16
    c.req.classes = 2
    c.req.rank = CSP_RANK_ESTIMATE
    c.bind()
    return c^


def check_rank64() raises:
    """AUDIT (audit-new-csp): the float64 rank (module note)."""
    var deficient = csp_case_avgref(Float32(0))
    var fd = csp_fit_host(deficient.req)
    require(fd.rank == 2, "rank64: a float32 average reference has rank 2, estimated " + String(fd.rank))
    # w49-native (job 0104 test_rank64, the first run of this check: "The leading minor of order 3 of B is not positive
    # definite"): the genuine case's rank is read from the estimator itself (`CspHost.rank64`, the float64 pivoted
    # count the fit runs, csp.mojo:1385). Its full fit cannot answer it: with rank 3 nothing is projected and the
    # two-class decomposition factors B = C_0 + C_1 in float32, whose smallest eigenvalue here is ~1e-8 of the largest,
    # below float32's resolution of B's words (the property this case is built on, module note "rank64"), so the
    # Cholesky refuses in scipy's words, as the decomposition note says it decides. The deficient case still runs the
    # whole fit (rank 2: the decomposition in the 2-d subspace), and its estimator count is checked the same way
    var dh = CspHost(deficient.req.x, deficient.req.codes)
    var dr = dh.rank64(6, 3, 16, True)
    require(len(dr) == 1 and dr[0] == 2, "rank64: the estimator counts the float32 average reference as rank "
            + String(dr[0] if len(dr) > 0 else -1) + ", want 2")
    var genuine = csp_case_avgref(Float32(1e-4))
    var gh = CspHost(genuine.req.x, genuine.req.codes)
    var gr = gh.rank64(6, 3, 16, True)
    require(len(gr) == 1 and gr[0] == 3, "rank64: a genuine 1e-4 component is rank 3, estimated "
            + String(gr[0] if len(gr) > 0 else -1))
    # lane w50-core (w49-native's open doubt; the full fit restored): the genuine case's whole fit, which MNE (float64)
    # completes. Its float32 B cannot be factored (above), so the fit takes the float64 two-class decomposition
    # (signal/csp.mojo `csp_ged64_serial`): rank 3, three filters of three channels, each finite and normalized under B
    # (v' B v = 1 in float64, so no filter is zero), and the generalized eigenvalues in [0, 1] (C_0 and C_1 are positive
    # semi-definite, B their sum: v' C_0 v / v' B v). Fail-proof: drop the float64 path in `csp_fit_on` (the fit refuses
    # in the leading-minor words again)
    var fg = csp_fit_host(genuine.req)
    require(fg.rank == 3, "rank64: a genuine 1e-4 component is rank 3, estimated " + String(fg.rank))
    require(len(fg.filters) == 3 * 3, "rank64: three filters of three channels, got " + String(len(fg.filters)))
    for row in range(3):  # small-loop(the filters)
        var nn = 0.0
        for ch in range(3):  # small-loop(the channels)
            var v = Float64(fg.filters[row * 3 + ch])
            require(v == v and abs(v) < 1e30, "rank64: filter " + String(row) + " is not finite")
            nn += v * v
        require(nn > 0.0, "rank64: filter " + String(row) + " is zero")
    for i in range(len(fg.eigenvalues)):  # small-loop(the ordered eigenvalues)
        var lam = Float64(fg.eigenvalues[i])
        require(lam >= -1e-6 and lam <= 1.0 + 1e-6, "rank64: eigenvalue " + String(lam) + " outside [0, 1]")
    _ = deficient^
    _ = genuine^


def check_reduced_shrinkage() raises:
    """AUDIT (audit-new-csp): every reg below full rank (MNE estimates in the rank-r subspace; 'shrunk' was refused):
    the filters stay in the data's span (orthogonal to (1, 1, -1)) and are finite."""
    var regs: List[Int] = [CSP_REG_FIXED, CSP_REG_LEDOIT_WOLF, CSP_REG_OAS, CSP_REG_SHRUNK]
    for i in range(len(regs)):  # small-loop(the regularizations)
        var c = csp_case_rank()
        c.req.reg = regs[i]
        c.req.reg_value = 0.2
        var fit = csp_fit_host(c.req)
        require(fit.rank == 2, "reduced reg " + String(regs[i]) + ": rank " + String(fit.rank))
        for row in range(2):
            var dot = (Float64(fit.filters[row * 3]) + Float64(fit.filters[row * 3 + 1])
                       - Float64(fit.filters[row * 3 + 2]))
            var nn = 0.0
            for ch in range(3):
                nn += Float64(fit.filters[row * 3 + ch]) ** 2
            require(nn > 0.0 and nn < 1e30, "reduced reg " + String(regs[i]) + ": filter " + String(row) + " finite")
            require(abs(dot) <= 1e-3 * sqrt(nn * 3.0), "reduced reg " + String(regs[i]) + ": filter " + String(row)
                    + " leaves the data's span")
        _ = c^


def check_reduced_lambda() raises:
    """w43-csp: the data-driven shrinkage in a rank-deficient subspace, by hand (MNE's intent: the estimator on the
    data projected onto the r = 2 subspace coordinates, n_features 2, mu = trace / 2). `csp_case_rank`: class 0 is
    x = 2 s0 a + s1 b, class 1 x = s0 a + 2 s1 b (a = (1, 0, 1), b = (0, 1, 1); s0, s1 the +-1 Walsh rows, mean
    s0 s1 = 0), n = 24 samples each, so C_0 = 4 a a' + b b', C_1 = a a' + 4 b b' (assume_centered): trace 10,
    sum C_ab^2 = 16 |a|^4 + 8 (a.b)^2 + |b|^4 = 76, mu = 5, |x|^2 = 10 +- 4 (half each), mean |x|^4 = 116.
      Ledoit-Wolf: beta = (116 - 76) / (2 * 24) = 5/6, delta = (76 - 2 * 5 * 10 + 2 * 25) / 2 = 13: lambda = 5/78.
      OAS: alpha = 76 / 4 = 19, (19 + 25) / ((24 + 1) (19 - 25 / 2)) = 44 / 162.5 = 88/325.
      a float: lambda = 0.2; reg None: 0.
    In the basis u+- = (a +- b) / |a +- b| (|a + b|^2 = 6, |a - b|^2 = 2), C_0 = [[7.5, k0], [k0, 2.5]] and C_1 the
    same with -k0 (k0 = 3 sqrt 3 / 2), so M_k = (1 - lambda) C_k + 5 lambda I sum to diag(15 - 5 lambda, 5 + 5 lambda)
    and eigh(M_0, M_0 + M_1) = 1/2 +- (1 - lambda) 3 sqrt 3 / (10 sqrt((3 - lambda)(1 + lambda))) (MNE's n / (n - 1)
    is the same 24/23 for both classes and cancels): 0.8 / 0.2 at lambda 0. The same estimator in the 3 channels
    (n_features 3, mu = 10 / 3) gives Ledoit-Wolf lambda 0.039, and MNE 1.13.2's duplicated-column picks
    (tools/oracle/gen_signal_csp.py, "w43-csp") a basis-dependent one: both miss these eigenvalues."""
    var regs: List[Int] = [-1, CSP_REG_FIXED, CSP_REG_LEDOIT_WOLF, CSP_REG_OAS]
    var lams: List[Float64] = [0.0, 0.2, 5.0 / 78.0, 88.0 / 325.0]
    for i in range(len(regs)):  # small-loop(the regularizations)
        var c = csp_case_rank()
        if regs[i] >= 0:
            c.req.reg = regs[i]
        c.req.reg_value = 0.2
        var fit = csp_fit_host(c.req)
        require(fit.rank == 2 and len(fit.eigenvalues) == 2, "reduced lambda reg " + String(regs[i]) + ": rank "
                + String(fit.rank))
        var lam = lams[i]
        var half = (1.0 - lam) * 3.0 * sqrt(3.0) / (10.0 * sqrt((3.0 - lam) * (1.0 + lam)))
        var e0 = fit.eigenvalues[0]
        var e1 = fit.eigenvalues[1]
        var hi = e0 if e0 > e1 else e1
        var lo = e1 if e0 > e1 else e0
        require(_near(hi, 0.5 + half, 1e-5) and _near(lo, 0.5 - half, 1e-5), "reduced lambda reg " + String(regs[i])
                + ": eigenvalues " + String(hi) + " " + String(lo) + ", want " + String(0.5 + half) + " "
                + String(0.5 - half) + " (lambda " + String(lam) + ")")
        _ = c^


def check_xdawn() raises:
    """AUDIT (audit-new-csp): pyriemann's Xdawn on diagonal data, derived by hand. Class 0: two epochs ch0 =
    [2,-2,2,-2], ch1 = +-[1,1,-1,-1] (mean P_0 = (ch0, 0), scm(P_0) = diag(4, 0)); class 1: ch0 = +-[1,1,-1,-1], ch1 =
    [3,-3,3,-3] (P_1 = (0, ch1), diag(0, 9)); every cross product 0, so Cx = (2 diag(16, 4) + 2 diag(4, 36)) / 16 =
    diag(2.5, 5). eigh(C_0, Cx) has eigenvalues 1.6 (e0) and 0 (e1); eigh(C_1, Cx) 1.8 (e1) and 0 (e0); unit-norm
    filters: with nfilter = 1, filters_ = [e0', e1'] (signs the eigensolver's), patterns_ = pinv(V') = the same,
    evokeds_ = [+-[2,-2,2,-2], +-[3,-3,3,-3]]."""
    var c = CspCase()
    var a0: List[Float32] = [2.0, -2.0, 2.0, -2.0]
    var p1: List[Float32] = [1.0, 1.0, -1.0, -1.0]
    var m1: List[Float32] = [-1.0, -1.0, 1.0, 1.0]
    var b1: List[Float32] = [3.0, -3.0, 3.0, -3.0]
    _push(c.x, a0)
    _push(c.x, p1)
    c.codes.append(Int32(0))
    _push(c.x, a0)
    _push(c.x, m1)
    c.codes.append(Int32(0))
    _push(c.x, p1)
    _push(c.x, b1)
    c.codes.append(Int32(1))
    _push(c.x, m1)
    _push(c.x, b1)
    c.codes.append(Int32(1))
    c.req.kind = CSP_KIND_XDAWN
    c.req.n_components = 1
    c.req.n = 4
    c.req.c = 2
    c.req.t = 4
    c.req.classes = 2
    c.bind()
    var fit = csp_fit_host(c.req)
    var f = fit.filters.copy()
    var p = fit.patterns.copy()
    var e = fit.evokeds.copy()
    require(fit.k == 2 and len(f) == 4 and len(e) == 8, "Xdawn: 2 classes x 1 filter of 2 channels, 4 times")
    require(_near(f[0], 1.0, 1e-5) and abs(f[1]) <= 1e-6 and abs(f[2]) <= 1e-6 and _near(f[3], 1.0, 1e-5),
            "Xdawn filters_ " + String(f[0]) + " " + String(f[1]) + " " + String(f[2]) + " " + String(f[3]))
    require(_near(p[0], 1.0, 1e-5) and abs(p[1]) <= 1e-5 and abs(p[2]) <= 1e-5 and _near(p[3], 1.0, 1e-5),
            "Xdawn patterns_ " + String(p[0]) + " " + String(p[3]))
    for s in range(4):
        require(_near(e[s], Float64(a0[s]), 1e-5) and _near(e[4 + s], Float64(b1[s]), 1e-5), "Xdawn evokeds_ at "
                + String(s))
    _ = c^


def run_checks() raises:
    check_xdawn()
    check_two_classes()
    check_sources()
    check_three_classes()
    check_spoc()
    check_csp_space()
    check_rank()
    check_rank64()
    check_reduced_shrinkage()
    check_reduced_lambda()
