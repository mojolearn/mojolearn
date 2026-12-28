# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The causal family's device column against its host column, word for word (lane cov-nf-c-gpu-causal, 2026-12-01,
the GPU-gap round). A suite module: `run_checks()` runs every case on a build with a GPU (the wrapper
checks/native_tests/causal_device_check.mojo); each case writes one device request (causal/request.mojo), runs it
through causal/device.mojo `run_device` and compares every output word with the host function's.

Fixtures are exact: scores, outcomes and covariates are small multiples of powers of two from integer formulas, so
every box builds the same input words. 300 rows (one fold chunk) and 2100 rows (three chunks: the chunk totals, the
offsets and the per-chunk searches are exercised).
"""
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from causal.common import F32P, F64P, U8P, ptr32, ptr64, inference
from causal.propensity import propensity_predict, crump_alpha, trim_mask, overlap, Overlap, clip_into
from causal.ipw import ipw, IpwResult
from causal.uplift import Curve, curve, perfect_uplift, perfect_qini, uplift_auc, qini_auc
from causal.matching import nn_match, MatchResult
from causal.bodies import IS_M, IS_M1, IS_MU1, IS_MU0, IS_TAU, IS_SE, IS_COUNT
from causal.request import (
    Words, DOP_PREDICT, DOP_TRIM, DOP_OVERLAP, DOP_IPW, DOP_CURVE, DOP_SCORE, DOP_MATCH, DOP_DR, DOP_X_IMPUTE,
    DOP_EFFECT,
)
from causal.folds import crossfit_folds, iteration_seed
from causal.dr import DrResult, dr_fold_words, dr_post, effect_rows
from causal.meta import meta_impute, meta_effect, META_S, META_T, META_X
from causal.common import to_i64
from causal.bodies import DRS_COUNT
from causal.device import run_device


@always_inline
def _w(x: Float64) -> UInt64:
    return bitcast[DType.uint64](x)


def _same(got: List[Float64], want: List[Float64], n: Int, what: String) raises:
    for i in range(n):  # small-loop(fixture words)
        require(_w(got[i]) == _w(want[i]), what + " word " + String(i) + ": device " + String(got[i]) + ", host "
                + String(want[i]))


def _scores(n: Int) -> List[Float64]:
    """Propensities in (0, 1): (1 + (37 i mod 254)) / 256, many ties."""
    var p = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture)
        p[i] = Float64(1 + (37 * i) % 254) / 256.0
    return p^


def _treatment(n: Int) -> List[Float64]:
    var t = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture)
        t[i] = 1.0 if ((7 * i + 3) % 5) < 2 else 0.0
    return t^


def _outcome(n: Int, binary: Bool) -> List[Float64]:
    var y = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture)
        y[i] = Float64((11 * i) % 2) if binary else Float64((13 * i) % 29 - 14) / 8.0
    return y^


def _x(n: Int, d: Int) -> List[Float32]:
    var x = List[Float32](length=n * d, fill=0.0)
    for i in range(n * d):  # small-loop(fixture)
        x[i] = Float32((17 * i) % 33 - 16) / 16.0
    return x^


def check_predict(n: Int) raises:
    var d = 3
    var x = _x(n, d)
    var coef: List[Float32] = [0.75, -0.5, 0.25, 0.125]
    var host = List[Float64](length=n, fill=0.0)
    propensity_predict(ptr32(x), ptr32(coef), n, d, True, 1.0e-3, 1.0 - 1.0e-3, ptr64(host))
    var dev = List[Float64](length=n, fill=0.0)
    var w = Words(DOP_PREDICT)
    w.put(Int(x.unsafe_ptr()))
    w.put(Int(coef.unsafe_ptr()))
    w.put(n)
    w.put(d)
    w.put(1)
    w.put_word(1.0e-3)
    w.put_word(1.0 - 1.0e-3)
    w.put(Int(dev.unsafe_ptr()))
    run_device(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    _ = x^  # read by the call above: freed only after it
    _ = coef^  # read by the call above: freed only after it
    _same(dev, host, n, "propensity scores")


def check_trim(n: Int, kind: Int, lower: Float64, upper: Float64) raises:
    var p = _scores(n)
    var lo = lower
    var hi = upper
    if kind == 2:
        var a = crump_alpha(ptr64(p), n)
        lo = a
        hi = 1.0 - a
    var mask = List[UInt8](length=n, fill=0)
    var kept = trim_mask(ptr64(p), n, lo, hi, U8P(unsafe_from_address=Int(mask.unsafe_ptr())))
    var dmask = List[UInt8](length=n, fill=7)
    var sc = List[Int64](length=3, fill=Int64(0))
    var w = Words(DOP_TRIM)
    w.put(Int(p.unsafe_ptr()))
    w.put(n)
    w.put(kind)
    w.put_word(lower)
    w.put_word(upper)
    w.put(Int(dmask.unsafe_ptr()))
    w.put(Int(sc.unsafe_ptr()))
    run_device(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    _ = p^  # read by the call above: freed only after it
    require(Int(sc[0]) == kept, "trim: kept " + String(Int(sc[0])) + " vs " + String(kept))
    require(bitcast[DType.uint64](sc[1]) == _w(lo) and bitcast[DType.uint64](sc[2]) == _w(hi), "trim: the band")
    for i in range(n):  # small-loop(fixture mask)
        require(dmask[i] == mask[i], "trim: row " + String(i))


def check_overlap(n: Int) raises:
    var d = 2
    var p = _scores(n)
    var t = _treatment(n)
    var x = _x(n, d)
    var o = overlap(ptr32(x), d, ptr64(t), ptr64(p), n)
    var res = List[Float64](length=11 + 2 * d, fill=0.0)
    var w = Words(DOP_OVERLAP)
    w.put(Int(x.unsafe_ptr()))
    w.put(d)
    w.put(Int(t.unsafe_ptr()))
    w.put(Int(p.unsafe_ptr()))
    w.put(n)
    w.put(Int(res.unsafe_ptr()))
    run_device(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    _ = x^  # read by the call above: freed only after it
    _ = t^  # read by the call above: freed only after it
    _ = p^  # read by the call above: freed only after it
    var want = List[Float64](length=11 + 2 * d, fill=0.0)
    for a in range(2):  # small-loop(the arms)
        want[a] = o.p_min[a]
        want[2 + a] = o.p_max[a]
        want[4 + a] = o.p_mean[a]
        want[6 + a] = o.support[a]
        want[8 + a] = o.ess[a]
    want[10] = bitcast[DType.float64](UInt64(o.outside))
    for j in range(d):  # small-loop(the covariates)
        want[11 + j] = o.smd[j]
        want[11 + d + j] = o.smd_weighted[j]
    _same(res, want, 11 + 2 * d, "overlap")


def check_ipw(n: Int, att: Bool, weighting: Int, kind: Int, lower: Float64, upper: Float64) raises:
    var p = _scores(n)
    var t = _treatment(n)
    var y = _outcome(n, False)
    var e = p.copy()
    clip_into(ptr64(e), n, 1.0e-3, 1.0 - 1.0e-3)
    var mask = List[UInt8](length=n, fill=1)
    if kind != 0:
        var lo = lower
        var hi = upper
        if kind == 2:
            var a = crump_alpha(ptr64(e), n)
            lo = a
            hi = 1.0 - a
        _ = trim_mask(ptr64(e), n, lo, hi, U8P(unsafe_from_address=Int(mask.unsafe_ptr())))
    var host = ipw(ptr64(y), ptr64(t), ptr64(e), U8P(unsafe_from_address=Int(mask.unsafe_ptr())), kind != 0, n,
                   1 if att else 0, weighting, 0.05)
    var de = List[Float64](length=n, fill=0.0)
    var dw = List[Float64](length=n, fill=0.0)
    var dmask = List[UInt8](length=n, fill=1)
    var st = List[Float64](length=IS_COUNT, fill=0.0)
    var tr = List[Int64](length=3, fill=Int64(0))
    var w = Words(DOP_IPW)
    w.put(Int(y.unsafe_ptr()))
    w.put(Int(t.unsafe_ptr()))
    w.put(n)
    w.put(1)
    w.put(Int(p.unsafe_ptr()))
    w.put(0)
    w.put(0)
    w.put(0)
    w.put(1)
    w.put_word(1.0e-3)
    w.put_word(1.0 - 1.0e-3)
    w.put(kind)
    w.put_word(lower)
    w.put_word(upper)
    w.put(1 if att else 0)
    w.put(weighting)
    w.put(Int(de.unsafe_ptr()))
    w.put(Int(dw.unsafe_ptr()))
    w.put(Int(dmask.unsafe_ptr()))
    w.put(Int(st.unsafe_ptr()))
    w.put(Int(tr.unsafe_ptr()))
    run_device(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    _ = y^  # read by the call above: freed only after it
    _ = t^  # read by the call above: freed only after it
    _ = p^  # read by the call above: freed only after it
    _ = tr^  # read by the call above: freed only after it
    _same(de, e, n, "ipw propensity")
    _same(dw, host.weights, n, "ipw weights")
    require(_w(st[IS_TAU]) == _w(host.effect.estimate), "ipw estimate")
    require(_w(st[IS_SE]) == _w(host.effect.stderr), "ipw standard error")
    require(_w(st[IS_MU1]) == _w(host.mu1) and _w(st[IS_MU0]) == _w(host.mu0), "ipw arm means")
    require(Int(st[IS_M]) == host.kept and Int(st[IS_M1]) == host.kept_treated, "ipw kept counts")
    for i in range(n):  # small-loop(fixture mask)
        require(dmask[i] == mask[i], "ipw kept row " + String(i))


def check_curve(n: Int, kind: Int, negative: Bool) raises:
    var y = _outcome(n, True)
    var t = _treatment(n)
    var u = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture uplift with ties)
        u[i] = Float64((19 * i) % 23 - 11) / 4.0
    var c = Curve(List[Float64](), List[Float64]())
    if kind == 0:
        c = curve(ptr64(y), ptr64(u), ptr64(t), n, False)
    elif kind == 1:
        c = curve(ptr64(y), ptr64(u), ptr64(t), n, True)
    elif kind == 2:
        c = perfect_uplift(ptr64(y), ptr64(t), n)
    else:
        c = perfect_qini(ptr64(y), ptr64(t), n, negative)
    var xs = List[Float64](length=n + 3, fill=0.0)
    var ys = List[Float64](length=n + 3, fill=0.0)
    var count = List[Int64](length=1, fill=Int64(0))
    var w = Words(DOP_CURVE)
    w.put(kind)
    w.put(Int(y.unsafe_ptr()))
    w.put(Int(u.unsafe_ptr()) if kind < 2 else 0)
    w.put(Int(t.unsafe_ptr()))
    w.put(n)
    w.put(1 if negative else 0)
    w.put(Int(xs.unsafe_ptr()))
    w.put(Int(ys.unsafe_ptr()))
    w.put(Int(count.unsafe_ptr()))
    run_device(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    require(Int(count[0]) == len(c.x), "curve " + String(kind) + ": points")
    _same(xs, c.x, len(c.x), "curve x")
    _same(ys, c.y, len(c.y), "curve y")
    var score = List[Float64](length=1, fill=0.0)
    var ws = Words(DOP_SCORE)
    ws.put(1 if kind == 1 else 0)
    ws.put(Int(y.unsafe_ptr()))
    ws.put(Int(u.unsafe_ptr()))
    ws.put(Int(t.unsafe_ptr()))
    ws.put(n)
    ws.put(1 if negative else 0)
    ws.put(Int(score.unsafe_ptr()))
    run_device(ws.address(), ws.count())
    _ = ws^  # the request words outlive the call (Mojo frees a local at its last named use)
    var want = qini_auc(ptr64(y), ptr64(u), ptr64(t), n, negative) if kind == 1 else uplift_auc(ptr64(y), ptr64(u),
                                                                                                 ptr64(t), n)
    _ = t^
    _ = u^
    _ = y^
    require(_w(score[0]) == _w(want), "score")


def check_match(n: Int, replace: Bool, ratio: Int, shuffle: Bool, has_caliper: Bool) raises:
    var s = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture scores in 1/64, many ties)
        s[i] = Float64((29 * i) % 61) / 64.0
    var t = _treatment(n)
    var y = _outcome(n, False)
    var host = nn_match(ptr64(s), ptr64(t), n, 0.2, has_caliper, replace, ratio, shuffle, UInt64(9), ptr64(y), True,
                        0.05)
    var n1 = 0
    for i in range(n):  # small-loop(fixture count)
        if t[i] == 1.0:
            n1 += 1
    var pt = List[Int64](length=n1 * ratio, fill=Int64(0))
    var pc = List[Int64](length=n1 * ratio, fill=Int64(0))
    var sc = List[Int64](length=6, fill=Int64(0))
    var w = Words(DOP_MATCH)
    w.put(Int(s.unsafe_ptr()))
    w.put(Int(t.unsafe_ptr()))
    w.put(n)
    w.put(n1)
    w.put(1 if has_caliper else 0)
    w.put_word(0.2)
    w.put(1 if replace else 0)
    w.put(ratio)
    w.put(1 if shuffle else 0)
    w.put(9)
    w.put(Int(y.unsafe_ptr()))
    w.put(Int(pt.unsafe_ptr()))
    w.put(Int(pc.unsafe_ptr()))
    w.put(Int(sc.unsafe_ptr()))
    run_device(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    _ = s^  # read by the call above: freed only after it
    _ = t^  # read by the call above: freed only after it
    _ = y^  # read by the call above: freed only after it
    var pairs = len(host.treated)
    require(Int(sc[0]) == pairs and Int(sc[1]) == host.n_matched, "match: counts")
    for i in range(pairs):  # small-loop(fixture pairs)
        require(Int(pt[i]) == host.treated[i] and Int(pc[i]) == host.control[i], "match: pair " + String(i))
    require(bitcast[DType.uint64](sc[2]) == _w(host.caliper), "match: caliper")
    require(bitcast[DType.uint64](sc[3]) == _w(host.att.estimate), "match: ATT")
    require(bitcast[DType.uint64](sc[4]) == _w(host.att.stderr), "match: its error")


def _coefs(rows: Int, w: Int) -> List[Float32]:
    var c = List[Float32](length=rows * w, fill=0.0)
    for i in range(rows * w):  # small-loop(fixture words)
        c[i] = Float32((7 * i) % 11 - 5) / 8.0
    return c^


def check_dr(n: Int, arms: Int, iterations: Int, median: Bool) raises:
    """Both columns' estimate of `arms` treatments over `iterations` cross-fitting iterations, from the same fitted words."""
    var d = 3
    var k = 3
    var x = _x(n, d)
    var t = _treatment(n)
    if arms > 2:
        for i in range(n):  # small-loop(fixture)
            t[i] = Float64(i % arms)
    var y = _outcome(n, False)
    var folds = List[Int]()
    for m in range(iterations):  # small-loop(the iterations)
        folds.extend(crossfit_folds(ptr64(t), n, k, iteration_seed(UInt64(5), m), arms))
    var coefs = _coefs(k * iterations, dr_fold_words(arms, d))
    var host = DrResult(n, arms)
    dr_post(ptr32(x), d, ptr64(y), ptr64(t), n, folds, k, coefs, True, 1.0e-3, host, 0, iterations, median)
    var dev = DrResult(n, arms)
    var fw = to_i64(folds)
    var w = Words(DOP_DR)
    w.put(Int(x.unsafe_ptr()))
    w.put(d)
    w.put(Int(y.unsafe_ptr()))
    w.put(Int(t.unsafe_ptr()))
    w.put(n)
    w.put(Int(fw.unsafe_ptr()))
    w.put(k)
    w.put(Int(coefs.unsafe_ptr()))
    w.put(1)
    w.put_word(1.0e-3)
    w.put_word(1.0 - 1.0e-3)
    w.put(Int(dev.e.unsafe_ptr()))
    w.put(Int(dev.mu0.unsafe_ptr()))
    w.put(Int(dev.mu1.unsafe_ptr()))
    w.put(Int(dev.phi.unsafe_ptr()))
    w.put(Int(dev.stats.unsafe_ptr()))
    w.put(0)  # no sample weights
    w.put(iterations)
    w.put(1 if median else 0)
    w.put(arms)
    w.put(Int(dev.cross.unsafe_ptr()))
    run_device(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    _ = x^  # read by the call above: freed only after it
    _ = y^  # read by the call above: freed only after it
    _ = t^  # read by the call above: freed only after it
    _ = fw^  # read by the call above: freed only after it
    _ = coefs^  # read by the call above: freed only after it
    _same(dev.e, host.e, (arms - 1) * n, "dr propensity")
    _same(dev.mu0, host.mu0, n, "dr mu0")
    _same(dev.mu1, host.mu1, (arms - 1) * n, "dr mu1")
    _same(dev.phi, host.phi, (arms - 1) * n, "dr pseudo-outcome")
    _same(dev.stats, host.stats, (arms - 1) * DRS_COUNT, "dr statistics")
    _same(dev.cross, host.cross, len(host.cross), "dr covariances")


def check_effects(n: Int) raises:
    var d = 3
    var x = _x(n, d)
    var t = _treatment(n)
    var y = _outcome(n, False)
    for kind in range(4):  # small-loop(S, T, X, the DR final model)
        var w_ = d + 2 if kind == 0 else d + 1
        var rows = 1 if (kind == 0 or kind == 3) else (2 if kind == 1 else 5)
        var c = _coefs(rows, w_)
        var host = List[Float64](length=n, fill=0.0)
        if kind == 3:
            effect_rows(ptr32(x), ptr32(c), n, d, ptr64(host))
        else:
            meta_effect(kind, ptr32(c), ptr32(x), d, n, ptr64(host))
        var dev = List[Float64](length=n, fill=0.0)
        var mean = List[Float64](length=1, fill=0.0)
        var w = Words(DOP_EFFECT)
        w.put(kind)
        w.put(Int(x.unsafe_ptr()))
        w.put(d)
        w.put(n)
        w.put(Int(c.unsafe_ptr()))
        w.put(1)
        w.put(Int(dev.unsafe_ptr()))
        w.put(Int(mean.unsafe_ptr()))
        run_device(w.address(), w.count())
        _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
        _ = c^  # read by the call above: freed only after it
        _ = mean^  # read by the call above: freed only after it
        _same(dev, host, n, "effect " + String(kind))
    var c5 = _coefs(5, d + 1)
    var hi = List[Float64](length=n, fill=0.0)
    meta_impute(ptr32(x), d, ptr64(y), ptr64(t), n, ptr32(c5), ptr64(hi))
    var di = List[Float64](length=n, fill=0.0)
    var wi = Words(DOP_X_IMPUTE)
    wi.put(Int(x.unsafe_ptr()))
    wi.put(d)
    wi.put(n)
    wi.put(Int(c5.unsafe_ptr()))
    wi.put(Int(c5.unsafe_ptr()) + 4 * (d + 1))
    wi.put(Int(y.unsafe_ptr()))
    wi.put(Int(t.unsafe_ptr()))
    wi.put(Int(di.unsafe_ptr()))
    run_device(wi.address(), wi.count())
    _ = wi^  # the request words outlive the call (Mojo frees a local at its last named use)
    _ = x^  # read by the call above: freed only after it
    _ = c5^  # read by the call above: freed only after it
    _ = y^  # read by the call above: freed only after it
    _ = t^  # read by the call above: freed only after it
    _same(di, hi, n, "imputed effects")


def run_checks() raises:
    for size in range(2):  # small-loop(one chunk, then three)
        var n = 300 if size == 0 else 2100
        check_predict(n)
        check_trim(n, 2, 0.0, 1.0)
        check_trim(n, 1, 0.125, 0.875)
        check_overlap(n)
        check_ipw(n, False, 1, 0, 0.0, 1.0)
        check_ipw(n, False, 0, 2, 0.0, 1.0)
        check_ipw(n, True, 2, 1, 0.05, 0.95)
        for kind in range(4):  # small-loop(the four curves)
            check_curve(n, kind, True)
        check_curve(n, 3, False)
        check_match(n, True, 2, False, False)
        check_match(n, False, 1, True, True)
        check_match(n, False, 2, False, False)
        check_dr(n, 2, 1, False)
        check_dr(n, 3, 1, False)
        check_dr(n, 3, 3, True)
        check_effects(n)
