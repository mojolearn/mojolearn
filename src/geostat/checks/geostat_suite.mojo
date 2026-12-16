# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The geostat family's native checks, as a suite (lane nf-kriging, 2026-12-01). The standalone wrapper is
geostat/checks/geostat_check.mojo. Every expected value is a closed form derived here (no external oracle):

  tree fold       sums of small integers are exact in float32, so the fold returns them exactly
  variogram       points 0..9 on a line with z = x: a pair at distance h has dz = h, so gamma(h) = h^2 / 2 exactly
                  and the bin of h = 1, 2, 3 holds 10 - h pairs; a direction along the line keeps every pair, the
                  perpendicular direction none; Cressie's estimator is 0.5 h^2 / (0.457 + 0.494/N + 0.045/N^2)
  models          spherical is the sill at and beyond the range; exponential at the range is 1 - exp(-3) of psill
  fit             semivariances generated from a spherical model are fitted back (linear loss) to 1e-3
  kriging         ordinary kriging honours a datum (exact values); simple kriging beyond the range returns the
                  mean with variance the sill; the pure nugget gives the data mean with variance sill (1 + 1/n);
                  universal kriging with a linear drift reproduces an exactly linear field; the local form with
                  k = n agrees with the global form to 1e-4
"""
from std.math import exp
from std.testing import assert_equal, assert_true
from geostat.items import (
    FP, tree_sum, tree_dot, model_gamma, MODEL_SPHERICAL, MODEL_EXPONENTIAL, MODEL_NUGGET, NU_THREE_HALVES,
)
from geostat.fit import fit_variogram, GEO_LOSS_LINEAR
from geostat.run import (
    ModelWords, RangeRequest, VarioRequest, FactorRequest, PredictRequest, LocalRequest, run_host,
)


@always_inline
def _p(values: List[Float32]) -> FP:
    return FP(unsafe_from_address=Int(values.unsafe_ptr()))


def _near(a: Float32, b: Float32, tol: Float32) -> Bool:
    var d = a - b
    if d < Float32(0.0):
        d = -d
    return d <= tol


def check_tree_fold() raises:
    var v = List[Float32](length=2000, fill=Float32(0.0))
    for i in range(2000):
        v[i] = Float32(i % 7)
    var expected = Float32(0.0)
    for i in range(2000):
        expected += Float32(i % 7)  # exact: integers below 2^24
    assert_equal(tree_sum(_p(v), 0, 1, 2000), expected)
    assert_equal(tree_dot(_p(v), 0, 1, _p(v), 0, 1, 3), Float32(5.0))
    _ = v^


def _line(n: Int) -> List[Float32]:
    var x = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):
        x[i] = Float32(i)
    return x^


def check_variogram_line() raises:
    var n = 10
    var pos = _line(n)
    var z = _line(n)
    var edges: List[Float32] = [Float32(0.5), Float32(1.5), Float32(2.5), Float32(3.5)]
    var dirs = List[Float32](length=1, fill=Float32(0.0))
    var gamma = List[Float32](length=3, fill=Float32(-1.0))
    var mean_h = List[Float32](length=3, fill=Float32(-1.0))
    var counts = List[Int64](length=3, fill=Int64(-1))
    var q = VarioRequest(n, 1, Int(pos.unsafe_ptr()), Int(z.unsafe_ptr()), 3, Int(edges.unsafe_ptr()), 1, 1,
                         Int(dirs.unsafe_ptr()), Float32(0.0), Float32(0.0), 0, 0, Int(gamma.unsafe_ptr()),
                         Int(mean_h.unsafe_ptr()), Int(counts.unsafe_ptr()))
    var w = q.write()
    run_host(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    for b in range(3):
        var h = Float32(b + 1)
        assert_equal(counts[b], Int64(10 - (b + 1)))
        assert_equal(gamma[b], Float32(0.5) * h * h)
        assert_equal(mean_h[b], h)
    # Cressie-Hawkins
    q.cressie = 1
    var wc = q.write()
    run_host(wc.address(), wc.count())
    _ = wc^  # the request words outlive the call (Mojo frees a local at its last named use)
    for b in range(3):
        var h = Float32(b + 1)
        var nn = Float32(10 - (b + 1))
        var expect = Float32(0.5) * h * h / (Float32(0.457) + Float32(0.494) / nn + Float32(0.045) / (nn * nn))
        assert_true(_near(gamma[b], expect, Float32(1e-5) * expect))
    _ = len(pos)
    _ = len(z)
    _ = len(edges)
    _ = len(dirs)
    _ = len(mean_h)  # the Cressie-Hawkins request writes these too
    _ = len(counts)


def check_variogram_directions() raises:
    # points on the x axis in two dimensions: direction (1, 0) keeps every pair, (0, 1) none
    var n = 6
    var pos = List[Float32](length=2 * n, fill=Float32(0.0))
    var z = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):
        pos[2 * i] = Float32(i)
        z[i] = Float32(i)
    var edges: List[Float32] = [Float32(0.5), Float32(1.5)]
    var dirs: List[Float32] = [Float32(1.0), Float32(0.0), Float32(0.0), Float32(1.0)]
    var gamma = List[Float32](length=2, fill=Float32(-1.0))
    var mean_h = List[Float32](length=2, fill=Float32(-1.0))
    var counts = List[Int64](length=2, fill=Int64(-1))
    var q = VarioRequest(n, 2, Int(pos.unsafe_ptr()), Int(z.unsafe_ptr()), 1, Int(edges.unsafe_ptr()), 2, 0,
                         Int(dirs.unsafe_ptr()), Float32(0.9238795), Float32(0.0), 0, 0, Int(gamma.unsafe_ptr()),
                         Int(mean_h.unsafe_ptr()), Int(counts.unsafe_ptr()))
    var w = q.write()
    run_host(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    _ = mean_h^  # read by the call above: freed only after it
    assert_equal(counts[0], Int64(n - 1))
    assert_equal(counts[1], Int64(0))
    assert_equal(gamma[0], Float32(0.5))
    assert_equal(gamma[1], Float32(0.0))
    _ = len(pos)
    _ = len(z)
    _ = len(edges)
    _ = len(dirs)


def check_pair_range() raises:
    var pos = _line(5)
    var out2 = List[Float32](length=2, fill=Float32(0.0))
    var q = RangeRequest(5, 1, Int(pos.unsafe_ptr()), Int(out2.unsafe_ptr()))
    var w = q.write()
    run_host(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    assert_equal(out2[0], Float32(1.0))
    assert_equal(out2[1], Float32(4.0))
    _ = len(pos)


def check_models() raises:
    var g = model_gamma(MODEL_SPHERICAL, 0, Float32(2.0), Float32(3.0), Float32(0.5), Float32(3.0))
    assert_equal(g, Float32(2.5))
    g = model_gamma(MODEL_SPHERICAL, 0, Float32(2.0), Float32(3.0), Float32(0.5), Float32(7.0))
    assert_equal(g, Float32(2.5))
    var e = model_gamma(MODEL_EXPONENTIAL, 0, Float32(1.0), Float32(2.0), Float32(0.0), Float32(2.0))
    assert_true(_near(e, Float32(1.0) - exp(Float32(-3.0)), Float32(1e-6)))
    assert_equal(model_gamma(MODEL_NUGGET, 0, Float32(0.0), Float32(1.0), Float32(0.25), Float32(5.0)), Float32(0.25))


def check_fit_recovers() raises:
    var nl = 12
    var lags = List[Float32](length=nl, fill=Float32(0.0))
    var sv = List[Float32](length=nl, fill=Float32(0.0))
    var w = List[Float32](length=nl, fill=Float32(1.0))
    for i in range(nl):
        lags[i] = Float32(i + 1) * Float32(0.5)
        sv[i] = model_gamma(MODEL_SPHERICAL, 0, Float32(1.5), Float32(4.0), Float32(0.2), lags[i])
    var res = fit_variogram(MODEL_SPHERICAL, NU_THREE_HALVES, lags, sv, w, GEO_LOSS_LINEAR)
    assert_true(_near(res.theta[0], Float32(1.5), Float32(1e-3)))
    assert_true(_near(res.theta[1], Float32(4.0), Float32(1e-2)))
    assert_true(_near(res.theta[2], Float32(0.2), Float32(1e-3)))


struct _Krige(Movable):
    """A global kriging system on the host column: pos (n x d), F | z, the outputs of the factor request."""
    var n: Int
    var d: Int
    var m: Int
    var pos: List[Float32]
    var gr: List[Float32]
    var l: List[Float32]
    var beta: List[Float32]
    var la: List[Float32]
    var model: ModelWords

    def __init__(out self, var pos: List[Float32], n: Int, d: Int, m: Int, fz: List[Float32], var model: ModelWords) raises:
        self.n = n
        self.d = d
        self.m = m
        self.pos = pos^
        self.gr = fz.copy()
        self.l = List[Float32](length=n * n, fill=Float32(0.0))
        self.beta = List[Float32](length=max(m, 1), fill=Float32(0.0))
        self.la = List[Float32](length=max(m * m, 1), fill=Float32(0.0))
        self.model = model^
        var info = List[Int64](length=1, fill=Int64(9))
        var q = FactorRequest(n, d, Int(self.pos.unsafe_ptr()), m, Int(self.gr.unsafe_ptr()), self.model.copy(),
                              Int(self.l.unsafe_ptr()), Int(self.beta.unsafe_ptr()), Int(self.la.unsafe_ptr()),
                              Int(info.unsafe_ptr()))
        var w = q.write()
        run_host(w.address(), w.count())
        _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
        if info[0] != 0:
            raise Error("factor failed: " + String(info[0]))

    def predict(self, tg: List[Float32], f0: List[Float32], nt: Int, exact: Int, offset: Float32,
                mut mean: List[Float32], mut var_: List[Float32]) raises:
        var q = PredictRequest(self.n, self.d, Int(self.pos.unsafe_ptr()), self.m, Int(self.l.unsafe_ptr()),
                               Int(self.gr.unsafe_ptr()), Int(self.beta.unsafe_ptr()), Int(self.la.unsafe_ptr()),
                               self.model.copy(), exact, offset, nt, Int(tg.unsafe_ptr()), Int(f0.unsafe_ptr()),
                               Int(mean.unsafe_ptr()), Int(var_.unsafe_ptr()))
        var w = q.write()
        run_host(w.address(), w.count())
        _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)


def _grid_pos() -> List[Float32]:
    # 9 points of a 3 x 3 grid with spacing 1
    var pos = List[Float32](length=18, fill=Float32(0.0))
    for i in range(9):
        pos[2 * i] = Float32(i % 3)
        pos[2 * i + 1] = Float32(i // 3)
    return pos^


def check_ordinary_exact_and_far() raises:
    var pos = _grid_pos()
    var fz = List[Float32](length=18, fill=Float32(1.0))  # [1 | z] rows
    for i in range(9):
        fz[2 * i + 1] = Float32(i * i % 5)
    var model = ModelWords(MODEL_SPHERICAL, 0, Float32(1.0), Float32(2.5), Float32(0.1))
    var k = _Krige(pos.copy(), 9, 2, 1, fz, model.copy())
    var tg: List[Float32] = [Float32(1.0), Float32(1.0), Float32(40.0), Float32(40.0)]
    var f0: List[Float32] = [Float32(1.0), Float32(1.0)]
    var mean = List[Float32](length=2, fill=Float32(0.0))
    var var_ = List[Float32](length=2, fill=Float32(0.0))
    k.predict(tg, f0, 2, 1, Float32(0.0), mean, var_)
    # point (1, 1) is datum 4 (z = 16 % 5 = 1)
    assert_true(_near(mean[0], Float32(1.0), Float32(1e-4)))
    assert_true(_near(var_[0], Float32(0.0), Float32(1e-4)))
    # beyond the range: the generalised least-squares mean, variance sill + its uncertainty (> sill)
    assert_true(var_[1] >= Float32(1.1) - Float32(1e-5))


def check_simple_far_and_nugget() raises:
    var pos = _grid_pos()
    var fz = List[Float32](length=9, fill=Float32(0.0))
    for i in range(9):
        fz[i] = Float32(i) - Float32(4.0)  # z - mean with mean 4
    var model = ModelWords(MODEL_SPHERICAL, 0, Float32(2.0), Float32(1.5), Float32(0.0))
    var k = _Krige(pos.copy(), 9, 2, 0, fz, model.copy())
    var tg: List[Float32] = [Float32(10.0), Float32(10.0)]
    var f0 = List[Float32](length=1, fill=Float32(0.0))
    var mean = List[Float32](length=1, fill=Float32(0.0))
    var var_ = List[Float32](length=1, fill=Float32(0.0))
    k.predict(tg, f0, 1, 1, Float32(4.0), mean, var_)
    assert_equal(mean[0], Float32(4.0))
    assert_equal(var_[0], Float32(2.0))
    # ordinary kriging with the pure nugget: the data mean, variance sill (1 + 1/n)
    var fz2 = List[Float32](length=18, fill=Float32(1.0))
    for i in range(9):
        fz2[2 * i + 1] = Float32(i)
    var nug = ModelWords(MODEL_NUGGET, 0, Float32(0.0), Float32(1.0), Float32(0.9))
    var k2 = _Krige(pos.copy(), 9, 2, 1, fz2, nug.copy())
    var tg2: List[Float32] = [Float32(0.5), Float32(0.5)]
    var f02 = List[Float32](length=1, fill=Float32(1.0))
    k2.predict(tg2, f02, 1, 1, Float32(0.0), mean, var_)
    assert_true(_near(mean[0], Float32(4.0), Float32(1e-5)))
    assert_true(_near(var_[0], Float32(0.9) * (Float32(1.0) + Float32(1.0) / Float32(9.0)), Float32(1e-5)))


def check_universal_linear() raises:
    var pos = _grid_pos()
    var fz = List[Float32](length=9 * 4, fill=Float32(0.0))  # [1 x y | z]
    for i in range(9):
        var x = pos[2 * i]
        var y = pos[2 * i + 1]
        fz[4 * i] = Float32(1.0)
        fz[4 * i + 1] = x
        fz[4 * i + 2] = y
        fz[4 * i + 3] = Float32(1.0) + Float32(2.0) * x + Float32(3.0) * y
    var model = ModelWords(MODEL_EXPONENTIAL, 0, Float32(0.5), Float32(2.0), Float32(0.05))
    var k = _Krige(pos.copy(), 9, 2, 3, fz, model.copy())
    var tg: List[Float32] = [Float32(0.3), Float32(1.7)]
    var f0: List[Float32] = [Float32(1.0), Float32(0.3), Float32(1.7)]
    var mean = List[Float32](length=1, fill=Float32(0.0))
    var var_ = List[Float32](length=1, fill=Float32(0.0))
    k.predict(tg, f0, 1, 1, Float32(0.0), mean, var_)
    assert_true(_near(mean[0], Float32(1.0) + Float32(0.6) + Float32(5.1), Float32(1e-3)))


def check_local_equals_global() raises:
    var pos = _grid_pos()
    var z = List[Float32](length=9, fill=Float32(0.0))
    var fz = List[Float32](length=18, fill=Float32(1.0))
    var fm = List[Float32](length=9, fill=Float32(1.0))
    for i in range(9):
        z[i] = Float32((i * 7) % 4)
        fz[2 * i + 1] = z[i]
    var model = ModelWords(MODEL_EXPONENTIAL, 0, Float32(1.0), Float32(3.0), Float32(0.1))
    var k = _Krige(pos.copy(), 9, 2, 1, fz, model.copy())
    var tg: List[Float32] = [Float32(0.4), Float32(1.3), Float32(2.2), Float32(0.1)]
    var f0: List[Float32] = [Float32(1.0), Float32(1.0)]
    var gm = List[Float32](length=2, fill=Float32(0.0))
    var gv = List[Float32](length=2, fill=Float32(0.0))
    k.predict(tg, f0, 2, 1, Float32(0.0), gm, gv)
    var lm = List[Float32](length=2, fill=Float32(0.0))
    var lv = List[Float32](length=2, fill=Float32(0.0))
    var st = List[Int32](length=2, fill=Int32(-1))
    var q = LocalRequest(9, 2, Int(pos.unsafe_ptr()), 1, Int(fm.unsafe_ptr()), Int(z.unsafe_ptr()), model.copy(), 1,
                         Float32(0.0), 9, 2, Int(tg.unsafe_ptr()), Int(f0.unsafe_ptr()), Int(lm.unsafe_ptr()),
                         Int(lv.unsafe_ptr()), Int(st.unsafe_ptr()))
    var w = q.write()
    run_host(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    _ = f0^  # read by the call above: freed only after it
    _ = tg^  # read by the call above: freed only after it
    for t in range(2):
        assert_equal(st[t], Int32(0))
        assert_true(_near(lm[t], gm[t], Float32(1e-4)))
        assert_true(_near(lv[t], gv[t], Float32(1e-4)))
    _ = len(pos)
    _ = len(z)
    _ = len(fm)


def run_checks() raises:
    check_tree_fold()
    check_variogram_line()
    check_variogram_directions()
    check_pair_range()
    check_models()
    check_fit_recovers()
    check_ordinary_exact_and_far()
    check_simple_far_and_nugget()
    check_universal_linear()
    check_local_equals_global()
    print("PASS geostat: tree fold, variogram (line, directions, Cressie), models, fit, kriging closed forms")
