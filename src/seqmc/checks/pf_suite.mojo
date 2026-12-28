# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The particle filters' host column (lane nf-particle-hmm, 2026-12-01) against values derived in the test.

KALMAN. On the univariate linear Gaussian model the exact log-likelihood and filtering means are the Kalman filter's,
computed here in float64; the filter with 16384 particles must come within 0.3 of the log-likelihood over
20 steps and 0.1 of every mean, systematic and stratified, bootstrap and auxiliary.
THE PINNED SEARCH. On cdf (0.1, 0.3, 0.3, 0.6, 1.0): target 0.3 picks 3 (strict `>`), 0 picks 0, 0.299 picks 1, 1.0
is clamped to 4.
THE BLOCKED SCAN. 600 weights (three chunks) through seqmc/reduce.mojo's three bodies equal the rule written out
here (each chunk ascending from 0, offsets ascending, added after), word for word.
ESS. ESSrmin 0 never resamples; t = 0 never resamples; the log-weights are normalized (their log-sum-exp is 0).
ATAN2 AND THE WRAP. at2 within 1e-6 of the host's atan2 over a grid of the four quadrants; wrap_angle's two branches.
CHOLESKY. L L' reproduces a 3 x 3 covariance to float32 rounding; a semi-definite one gives a zero column.

Reusable bodies only: `run_checks()`; the standalone `main()` is seqmc/checks/pf_check.mojo.
"""
from std.math import atan2, exp, log
from checks.native_tests.testsuite_cases import require
from randstreams.qmc import sobol_table, sobol_word_at
from seqmc.arith import f32p, at2, wrap_angle, PI32
from seqmc.reduce import scan_chunk_body, scan_offsets_body, scan_apply_body, chunk_count, SEQ_SCAN_CHUNK
from seqmc.words import Words
from seqmc.run import run_host
from seqmc.pf import (
    search_body, SEQ_PF_DIM, OBS_LINEAR, RESAMPLE_SYSTEMATIC, RESAMPLE_STRATIFIED, RESAMPLE_QMC,
)
from seqmc.pf_qmc import hilbert_key, HILBERT_BITS
from seqmc.pf_run import RUN_PF_FILTER, PM_F, PM_COVX, PM_G, PM_COVY, PM_COV0, PM_WORDS, chol_body


struct _Run(Movable):
    """One filtering request's buffers (one filter of a univariate model)."""
    var y: List[Float32]
    var model: List[Float32]
    var loglts: List[Float32]
    var ess: List[Float32]
    var rs: List[Int32]
    var means: List[Float32]
    var vars_: List[Float32]
    var xs: List[Float32]
    var lws: List[Float32]

    def __init__(out self, y: List[Float32], n: Int):
        var t = len(y)
        self.y = y.copy()
        self.model = List[Float32](length=PM_WORDS, fill=Float32(0.0))
        self.loglts = List[Float32](length=t, fill=Float32(0.0))
        self.ess = List[Float32](length=t, fill=Float32(0.0))
        self.rs = List[Int32](length=t, fill=Int32(0))
        self.means = List[Float32](length=t, fill=Float32(0.0))
        self.vars_ = List[Float32](length=t, fill=Float32(0.0))
        self.xs = List[Float32](length=n, fill=Float32(0.0))
        self.lws = List[Float32](length=n, fill=Float32(0.0))

    def run(mut self, n: Int, scheme: Int, essmin: Float64, aux: Bool, seed: Int) raises:
        var w = Words(RUN_PF_FILTER)
        w.put(1)
        w.put(len(self.y))
        w.put(n)
        w.put(1)
        w.put(1)
        w.put(OBS_LINEAR)
        w.putb(False)
        w.putb(aux)
        w.put(scheme)
        w.putf(essmin)
        w.put(seed)
        w.put(Int(self.y.unsafe_ptr()))
        w.put(Int(self.model.unsafe_ptr()))
        w.put(Int(self.loglts.unsafe_ptr()))
        w.put(Int(self.ess.unsafe_ptr()))
        w.put(Int(self.rs.unsafe_ptr()))
        w.put(Int(self.means.unsafe_ptr()))
        w.put(Int(self.vars_.unsafe_ptr()))
        w.put(Int(self.xs.unsafe_ptr()))
        w.put(Int(self.lws.unsafe_ptr()))
        # the user-model words the door writes after the outputs (PfRequest.read): no user transition, no user
        # observation, no user weight
        w.put(0)
        w.put(0)
        w.put(0)
        w.put(0)
        w.put(0)
        w.put(0)  # task T17: store_history's ancestors (the request's last word): not kept
        run_host(w.address(), w.count())
        _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)


def _observations() -> List[Float32]:
    var y: List[Float32] = [0.3, -0.5, 1.2, 0.8, 0.1, -0.9, -1.4, -0.2, 0.6, 1.5,
                            0.9, 0.4, -0.3, -0.8, 0.2, 1.1, 0.7, -0.1, -0.6, 0.05]
    return y^


def test_kalman() raises:
    var rho = 0.9
    var sx = 1.0
    var sy = 0.5
    var y = _observations()
    # the exact filter, float64: x_0 ~ N(0, sx^2 / (1 - rho^2))
    var m = 0.0
    var p = sx * sx / (1.0 - rho * rho)
    var ll = 0.0
    var kmeans = List[Float64]()
    for t in range(len(y)):  # small-loop(the fixture's steps)
        if t > 0:
            m = rho * m
            p = rho * rho * p + sx * sx
        var s = p + sy * sy
        var r = Float64(y[t]) - m
        ll += -0.5 * (log(2.0 * 3.141592653589793 * s) + r * r / s)
        var k = p / s
        m = m + k * r
        p = (1.0 - k) * p
        kmeans.append(m)
    # small-loop(systematic, stratified, auxiliary systematic, auxiliary stratified, quasi-Monte Carlo)
    for which in range(5):
        var n = 16384
        var run = _Run(y, n)
        run.model[PM_F] = Float32(rho)
        run.model[PM_COVX] = Float32(sx * sx)
        run.model[PM_G] = 1.0
        run.model[PM_COVY] = Float32(sy * sy)
        run.model[PM_COV0] = Float32(sx * sx / (1.0 - rho * rho))
        var scheme = RESAMPLE_STRATIFIED if which % 2 == 1 else RESAMPLE_SYSTEMATIC
        if which == 4:
            scheme = RESAMPLE_QMC
        run.run(n, scheme, 0.5, which == 2 or which == 3, 11 + which)
        var got = Float64(run.loglts[len(y) - 1])
        require(abs(got - ll) < (0.03 if which == 4 else 0.3), "log-likelihood " + String(got) + " vs Kalman " + String(ll))
        for t in range(len(y)):  # small-loop(steps)
            require(abs(Float64(run.means[t]) - kmeans[t]) < 0.1, "filtering mean at step " + String(t))
        require(run.rs[0] == Int32(0), "no resampling at t = 0")
        var top = Float64(run.lws[0])
        for j in range(n):  # small-loop(particles)
            top = max(top, Float64(run.lws[j]))
        var total = 0.0
        for j in range(n):  # small-loop(particles)
            total += exp(Float64(run.lws[j]) - top)
        require(abs(top + log(total)) < 1.0e-3, "normalized log-weights")


def test_never_resample() raises:
    var y = _observations()
    var run = _Run(y, 64)
    run.model[PM_F] = 0.9
    run.model[PM_COVX] = 1.0
    run.model[PM_G] = 1.0
    run.model[PM_COVY] = 0.25
    run.model[PM_COV0] = 1.0
    run.run(64, RESAMPLE_SYSTEMATIC, 0.0, False, 3)
    for t in range(len(y)):  # small-loop(steps)
        require(run.rs[t] == Int32(0), "ESSrmin 0 never resamples")


def test_search() raises:
    var cdf: List[Float32] = [0.1, 0.3, 0.3, 0.6, 1.0]
    var p = f32p(Int(cdf.unsafe_ptr()))
    _ = cdf^
    require(search_body(p, 5, Float32(0.3)) == 3, "strict > skips equal words")
    require(search_body(p, 5, Float32(0.0)) == 0, "the first index")
    require(search_body(p, 5, Float32(0.299)) == 1, "an inner target")
    require(search_body(p, 5, Float32(1.0)) == 4, "clamped to the last index")


def test_hilbert_order() raises:
    """The 8 x 8 blocks of the plane in the order of their keys: every block once, each next to the one before it."""
    var at = List[UInt64](length=64, fill=UInt64(0))
    for v in range(64):  # small-loop(the blocks)
        var cell = Array[UInt32, 4](fill=UInt32(0))
        cell[0] = UInt32(v // 8) << UInt32(HILBERT_BITS - 3)
        cell[1] = UInt32(v % 8) << UInt32(HILBERT_BITS - 3)
        var key = hilbert_key(cell, 2)
        require(key[1] == UInt32(0), "two dimensions fill the high word only")
        at[v] = UInt64(key[0])
    var last = -1
    var before = UInt64(0)
    for step in range(64):  # small-loop(the walk)
        var next = -1
        for v in range(64):  # small-loop(the smallest key past the last one)
            if (last < 0 or at[v] > before) and (next < 0 or at[v] < at[next]):
                next = v
        require(next >= 0, "the keys of the blocks differ")
        if step > 0:
            require(abs(next // 8 - last // 8) + abs(next % 8 - last % 8) == 1, "a step of the curve is to a neighbour")
        # the quarters by hand: the first axis below, the second below then above; then the first above, the second above
        # then below (the last turn is the Gray code's: without it the curve ends above)
        var quarter = step // 16
        var second = 1 if quarter == 1 or quarter == 2 else 0
        require(next // 32 == quarter // 2 and (next % 8) // 4 == second,
                "quarter " + String(quarter) + " of the curve is in block " + String(next))
        last = next
        before = at[next]


def test_points_are_nets() raises:
    """The first 2^14 points of the filter's scrambled table of three dimensions: in every division of the unit square into
    2^(14 - t) boxes, 2^k by 2^(14 - t - k), each box holds 2^t of them, t = 0 for the first two coordinates (a step 0's
    particles) and t = 1 for the last two (a move). The error bound of the verify test
    identity.w988.particle-filter-qmc-two-states is counted from this."""
    var m = 14
    var table = sobol_table(3, True, UInt64(5))
    var words = table.at()
    var points = List[UInt32](length=3 << m, fill=UInt32(0))
    for i in range(1 << m):  # small-loop(the points)
        for d in range(3):  # small-loop(the coordinates)
            points[3 * i + d] = sobol_word_at(words, 3, d, UInt64(i))
    _ = table.size()  # read through `words` above
    for t in range(2):  # small-loop(the two pairs)
        for k in range(m - t + 1):  # small-loop(the shapes of the boxes)
            var held = List[Int](length=1 << (m - t), fill=0)
            for i in range(1 << m):  # small-loop(the points)
                var a = Int(points[3 * i + t]) >> (32 - k)
                var b = Int(points[3 * i + t + 1]) >> (32 - (m - t - k))
                held[(a << (m - t - k)) + b] += 1
            for box in range(1 << (m - t)):  # small-loop(the boxes)
                require(held[box] == 1 << t, "coordinates " + String(t) + " and " + String(t + 1) + ", 2^" + String(k)
                        + " columns: box " + String(box) + " holds " + String(held[box]))


def test_blocked_scan() raises:
    var n = 600
    var w = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):  # small-loop(weights)
        w[i] = Float32(1.0) / Float32(1 + (i * 37) % 101)
    var cdf = List[Float32](length=n, fill=Float32(0.0))
    var tot = List[Float32](length=chunk_count(n), fill=Float32(0.0))
    var wp = f32p(Int(w.unsafe_ptr()))
    var cp = f32p(Int(cdf.unsafe_ptr()))
    var tp = f32p(Int(tot.unsafe_ptr()))
    for u in range(chunk_count(n)):  # small-loop(chunks)
        scan_chunk_body(u, wp, cp, tp, 1, n)
    scan_offsets_body(0, tp, 1, n)
    for u in range(n):  # small-loop(rows)
        scan_apply_body(u, cp, tp, 1, n)
    var offset = Float32(0.0)
    for c in range(chunk_count(n)):  # small-loop(chunks)
        var run = Float32(0.0)
        for i in range(c * SEQ_SCAN_CHUNK, min((c + 1) * SEQ_SCAN_CHUNK, n)):  # small-loop(the chunk's rows)
            run = run + w[i]
            var want = run if c == 0 else run + offset
            require(cdf[i] == want, "blocked scan row " + String(i))
        offset = offset + run
    _ = len(tot)


def test_atan2_and_wrap() raises:
    for i in range(-20, 21):  # small-loop(a grid of y)
        for j in range(-20, 21):  # small-loop(a grid of x)
            var yv = Float32(i) * Float32(0.37)
            var xv = Float32(j) * Float32(0.29)
            var got = Float64(at2(yv, xv))
            var want = atan2(Float64(yv), Float64(xv))
            if i == 0 and j == 0:
                continue
            if i == 0 and j < 0:
                want = 3.141592653589793  # (+0, x < 0): the pinned branch returns +pi
            require(abs(got - want) <= 1.0e-6 * max(1.0, abs(want)), "at2 at " + String(i) + ", " + String(j))
    require(wrap_angle(Float32(4.0)) < PI32, "d > pi subtracts 2 pi")
    require(wrap_angle(Float32(-4.0)) > Float32(0.0) - PI32, "d <= -pi adds 2 pi")
    require(wrap_angle(PI32) == PI32, "pi stays")


def test_cholesky() raises:
    var a = List[Float32](length=16, fill=Float32(0.0))
    var vals: List[Float32] = [4.0, 1.0, 0.5, 1.0, 3.0, 0.25, 0.5, 0.25, 2.0]
    for i in range(3):  # small-loop(rows)
        for j in range(3):  # small-loop(columns)
            a[i * SEQ_PF_DIM + j] = vals[i * 3 + j]
    var l = List[Float32](length=16, fill=Float32(0.0))
    var scr = List[Float32](length=4, fill=Float32(0.0))
    chol_body(f32p(Int(a.unsafe_ptr())), f32p(Int(l.unsafe_ptr())), 3, False, f32p(Int(scr.unsafe_ptr())))
    _ = a^
    for i in range(3):  # small-loop(rows)
        for j in range(3):  # small-loop(columns)
            var s = 0.0
            for k in range(3):  # small-loop(inner)
                s += Float64(l[i * SEQ_PF_DIM + k]) * Float64(l[j * SEQ_PF_DIM + k])
            require(abs(s - Float64(vals[i * 3 + j])) < 1.0e-5, "L L' at " + String(i) + ", " + String(j))
    var semi = List[Float32](length=16, fill=Float32(0.0))
    semi[0] = 1.0
    semi[2 * SEQ_PF_DIM + 2] = 2.0
    chol_body(f32p(Int(semi.unsafe_ptr())), f32p(Int(l.unsafe_ptr())), 3, True, f32p(Int(scr.unsafe_ptr())))
    _ = scr^
    _ = semi^
    require(l[1 * SEQ_PF_DIM + 1] == Float32(0.0) and l[2 * SEQ_PF_DIM + 1] == Float32(0.0),
            "a zero pivot is a zero column")


def run_checks() raises:
    test_hilbert_order()
    test_points_are_nets()
    test_search()
    test_blocked_scan()
    test_atan2_and_wrap()
    test_cholesky()
    test_never_resample()
    test_kalman()
