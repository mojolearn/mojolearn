# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The geostatistics family against its pinned reference fixtures (lane oracle-G2, 2026-12-04).

`VariogramModel` (variogram / covariance), `vario_estimate`, and (lane oracle-G2b, 2026-12-04) `standard_bins` and
the four kriging classes, one file each under checks/oracle_fixtures/geostat/ (written once, offline, by
tools/oracle/gen_geostat.py; each file names its reference). A case writes the requests the door writes, in the
door's order (geostat/run.mojo `EvalRequest`, `VarioRequest`, `BinsRequest` with geostat/door_run.mojo `geo_bin_count`; a kriging
object's `PrepRequest` of the data, `ExpFitRequest`, `PrepRequest` of the targets, then `FactorRequest` +
`PredictRequest` or `LocalRequest`) and runs them on the host column (`run_host`). The files are independent units
across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_geostat.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from std.math import exp, sqrt
from geostat.run import (
    Words, EvalRequest, ModelWords, VarioRequest, BinsRequest, ExpFitRequest, PrepRequest, FactorRequest, PredictRequest,
    LocalRequest, run_host,
)
from geostat.fit import GEO_W_ONES, GEO_LOSS_SOFT_L1
from geostat.door_run import (
    geo_bin_count, geo_bins_points, geo_drift_m, geo_drift_width, geo_krige_uses_mean, geo_krige_needs_prep,
    geo_exec_needs_prep, geo_exec_check_local_status, geo_factor_rhs,
)

#: One file per public name of the family covered here.
comptime GEOSTAT_ORACLE_FILES = 7


def _run_words(var w: Words) raises:
    run_host(w.address(), w.count())
    _ = w^


def _gamma64(kind: Int, psill: Float64, rng: Float64, nugget: Float64, h: Float64) -> Float64:
    """PyKrige's spherical (1) and exponential (2) semivariance in float64 (the fit cases' cost)."""
    var s = h / rng
    if kind == 1:
        if s < 1.0:
            return nugget + psill * (1.5 * s - 0.5 * s * s * s)
        return nugget + psill
    return nugget + psill * (1.0 - exp(-3.0 * s))


def _bins(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var d = c.word("D", 2)
    var nb = geo_bin_count(c.word("NB", 0), n)  # the door's RUN (geostat/door_run.mojo)
    var md = Float32(c.real("MAX_DIST", -1.0)) if c.word("HAS_MAX", 0) != 0 else Float32(-1.0)
    var pos = c.ins[0].words.copy()
    var edges = List[Float32](length=nb + 1, fill=Float32(0))
    _run_words(BinsRequest(geo_bins_points(n, md), d, Int(pos.unsafe_ptr()), nb, md,
                           Int(edges.unsafe_ptr())).write())
    _ = len(pos)
    var res = List[List[Float64]]()
    res.append(widen(edges))
    return res^


def _expvario(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 1)
    var d = c.word("D", 2)
    var nlags = c.word("NLAGS", 6)
    var vk = c.word("VKIND", 1)
    var fit = c.word("FIT", 0)
    var pos = c.ins[0].words.copy()
    var z = c.ins[1].words.copy()
    var lags = List[Float32](length=nlags, fill=Float32(0))
    var sv = List[Float32](length=nlags, fill=Float32(0))
    var theta = List[Float32](length=3, fill=Float32(0))
    var stat = List[Int64](length=4, fill=Int64(0))
    _run_words(ExpFitRequest(n, d, Int(pos.unsafe_ptr()), Int(z.unsafe_ptr()), nlags, vk, c.word("NU", 1), fit,
                             GEO_W_ONES, GEO_LOSS_SOFT_L1, Int(lags.unsafe_ptr()), Int(sv.unsafe_ptr()),
                             Int(theta.unsafe_ptr()), Int(stat.unsafe_ptr())).write())
    _ = len(pos)
    _ = len(z)
    var nl = Int(stat[3])
    var res = List[List[Float64]]()
    var gl = List[Float64](length=nl, fill=0.0)
    var gs = List[Float64](length=nl, fill=0.0)
    for k in range(nl):  # driver-loop: over the lags (a widening copy)
        gl[k] = Float64(lags[k])
        gs[k] = Float64(sv[k])
    res.append(gl.copy())
    res.append(gs.copy())
    if fit != 0:
        if stat[0] != 0:
            raise Error("the kriging fit's status is " + String(stat[0]))
        var cost = 0.0
        for k in range(nl):  # driver-loop: over the lags (the float64 soft-L1 cost of the returned parameters)
            var r = _gamma64(vk, Float64(theta[0]), Float64(theta[1]), Float64(theta[2]), gl[k]) - gs[k]
            cost += sqrt(1.0 + r * r) - 1.0
        var want = c.real("COST", 0.0)
        var excess: List[Float64] = [max(0.0, cost - want) / max(want, 1e-12)]
        res.append(excess^)
    return res^


def _krige(c: OracleCase) raises -> List[List[Float64]]:
    """A kriging object's construction (variogram_parameters given) and `execute('points', ...)`, as the door runs
    them (bindings/geostat_door.mojo geo_krige_init / geo_krige_exec)."""
    var n = c.word("N", 1)
    var d = c.word("D", 2)
    var kind = c.word("KIND", 1)
    var exact = c.word("EXACT", 1)
    var aniso = c.word("ANISO", 0)
    var linear = c.word("LINEAR", 0)
    var nspec = c.word("NSPEC", 0)
    var k = c.word("K", 0)
    var nt = c.word("NT", 1)
    var model = ModelWords(c.word("VKIND", 1), c.word("NU", 1), Float32(c.real("PSILL", 1.0)),
                           Float32(c.real("RANGE", 1.0)), Float32(c.real("NUGGET", 0.0)))
    var scaling = Float32(c.real("SCALING", 1.0))
    var angle = Float32(c.real("ANGLE", 0.0))
    var offset = Float32(c.real("MEAN", 0.0)) if geo_krige_uses_mean(kind) else Float32(0.0)
    var pos = c.ins[0].words.copy()
    var z = c.ins[1].words.copy()
    var tg = c.ins[2].words.copy()
    var spec = c.ins[3].words.copy()
    var spec_t = c.ins[4].words.copy()
    var m = geo_drift_m(kind, linear != 0, nspec, d)  # the door's RUN (geostat/door_run.mojo)
    var cxy = List[Float32](length=2, fill=Float32(0))
    var fm = List[Float32](length=n * geo_drift_width(m), fill=Float32(0))
    var none_fm = List[Float32](length=1, fill=Float32(0))
    if aniso != 0:
        _run_words(PrepRequest(n, d, Int(pos.unsafe_ptr()), 1, 0, Int(cxy.unsafe_ptr()), scaling, angle, 0, 0, 0,
                               Int(spec.unsafe_ptr()), Int(none_fm.unsafe_ptr()), 0, Float32(0.0)).write())
    if geo_krige_needs_prep(m, kind):
        _run_words(PrepRequest(n, d, Int(pos.unsafe_ptr()), 0, 0, Int(cxy.unsafe_ptr()), scaling, angle, m, linear,
                               nspec, Int(spec.unsafe_ptr()), Int(fm.unsafe_ptr()),
                               Int(z.unsafe_ptr()) if geo_krige_uses_mean(kind) else 0, offset).write())
    var f0 = List[Float32](length=nt * geo_drift_width(m), fill=Float32(0))
    if geo_exec_needs_prep(aniso != 0, m):
        _run_words(PrepRequest(nt, d, Int(tg.unsafe_ptr()), aniso, 1, Int(cxy.unsafe_ptr()), scaling, angle, m,
                               linear, nspec, Int(spec_t.unsafe_ptr()), Int(f0.unsafe_ptr()), 0, Float32(0.0)).write())
    var mean = List[Float32](length=nt, fill=Float32(0))
    var var_ = List[Float32](length=nt, fill=Float32(0))
    if k > 0:
        var status = List[Int32](length=nt, fill=Int32(0))
        _run_words(LocalRequest(n, d, Int(pos.unsafe_ptr()), m, Int(fm.unsafe_ptr()), Int(z.unsafe_ptr()), model.copy(),
                                exact, offset, k, nt, Int(tg.unsafe_ptr()), Int(f0.unsafe_ptr()),
                                Int(mean.unsafe_ptr()), Int(var_.unsafe_ptr()), Int(status.unsafe_ptr())).write())
        geo_exec_check_local_status(status, nt, "oracle")
    else:
        var w1 = m + 1
        var gr = List[Float32](length=n * w1, fill=Float32(0))
        geo_factor_rhs(Int(gr.unsafe_ptr()), Int(fm.unsafe_ptr()), Int(z.unsafe_ptr()), n, m)  # the door's RUN
        var lmat = List[Float32](length=n * n, fill=Float32(0))
        var beta = List[Float32](length=geo_drift_width(m), fill=Float32(0))
        var la = List[Float32](length=max(m * m, 1), fill=Float32(0))
        var info = List[Int64](length=1, fill=Int64(0))
        _run_words(FactorRequest(n, d, Int(pos.unsafe_ptr()), m, Int(gr.unsafe_ptr()), model.copy(),
                                 Int(lmat.unsafe_ptr()), Int(beta.unsafe_ptr()), Int(la.unsafe_ptr()),
                                 Int(info.unsafe_ptr())).write())
        if info[0] != 0:
            raise Error("the kriging factor failed (info " + String(info[0]) + ")")
        _run_words(PredictRequest(n, d, Int(pos.unsafe_ptr()), m, Int(lmat.unsafe_ptr()), Int(gr.unsafe_ptr()),
                                  Int(beta.unsafe_ptr()), Int(la.unsafe_ptr()), model.copy(), exact, offset, nt,
                                  Int(tg.unsafe_ptr()), Int(f0.unsafe_ptr()), Int(mean.unsafe_ptr()),
                                  Int(var_.unsafe_ptr())).write())
        _ = len(gr)
        _ = len(lmat)
        _ = len(beta)
        _ = len(la)
    _ = len(pos)
    _ = len(z)
    _ = len(tg)
    _ = len(spec)
    _ = len(spec_t)
    _ = len(cxy)
    _ = len(fm)
    _ = len(none_fm)
    _ = len(f0)
    var res = List[List[Float64]]()
    res.append(widen(mean))
    res.append(widen(var_))
    return res^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    var res = List[List[Float64]]()
    if c.op == "GEO_EVAL":
        var h = c.ins[0].words.copy()
        var dst = List[Float32](length=max(len(h), 1), fill=Float32(0))
        var q = EvalRequest(ModelWords(c.word("KIND", 1), c.word("NU", 1), Float32(c.real("PSILL", 1.0)),
                                       Float32(c.real("RANGE", 1.0)), Float32(c.real("NUGGET", 0.0))),
                            c.word("WHICH", 0), len(h), Int(h.unsafe_ptr()), Int(dst.unsafe_ptr()))
        var w = q.write()
        run_host(w.address(), w.count())
        _ = w^
        _ = len(h)
        res.append(widen(dst))
        return res^
    if c.op == "GEO_VARIO":
        var n = c.word("N", 1)
        var d = c.word("D", 1)
        var nb = c.word("NB", 1)
        var pos = c.ins[0].words.copy()
        var z = c.ins[1].words.copy()
        var edges = c.ins[2].words.copy()
        var dirs = List[Float32](length=max(d, 1), fill=Float32(0))
        var gamma = List[Float32](length=nb, fill=Float32(0))
        var mean_h = List[Float32](length=nb, fill=Float32(0))
        var pairs = List[Int64](length=nb, fill=Int64(0))
        var q = VarioRequest(n, d, Int(pos.unsafe_ptr()), Int(z.unsafe_ptr()), nb, Int(edges.unsafe_ptr()), 1, 1,
                             Int(dirs.unsafe_ptr()), Float32(0.0), Float32(0.0), 0, c.word("CRESSIE", 0),
                             Int(gamma.unsafe_ptr()), Int(mean_h.unsafe_ptr()), Int(pairs.unsafe_ptr()))
        var w = q.write()
        run_host(w.address(), w.count())
        _ = w^
        _ = len(pos)
        _ = len(z)
        _ = len(edges)
        _ = len(dirs)
        var counts = List[Float64](length=nb, fill=0.0)
        for k in range(nb):  # driver-loop: over bins (a widening copy)
            counts[k] = Float64(Int(pairs[k]))
        res.append(widen(gamma))
        res.append(widen(mean_h))
        res.append(counts^)
        return res^
    if c.op == "GEO_BINS":
        return _bins(c)
    if c.op == "GEO_EXPVARIO":
        return _expvario(c)
    if c.op == "GEO_KRIGE":
        return _krige(c)
    raise Error("unknown geostat operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _geostat_file(unit: Int) raises:
    var paths = oracle_index("geostat")
    var fx = oracle_read(paths[unit], "geostat")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_geostat_oracle() raises:
    var n = len(oracle_index("geostat"))
    require(n == GEOSTAT_ORACLE_FILES, "src/checks/oracle_fixtures/geostat/INDEX lists " + String(n) + " files, expected "
            + String(GEOSTAT_ORACLE_FILES))
    check_cases("geostat oracle", n, _geostat_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
