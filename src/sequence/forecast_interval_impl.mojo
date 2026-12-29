# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The executor bodies of the forecasters' prediction intervals and fitted values: the x_sequence glue operations
XS_THETA_INTERVAL .. XS_CROSTON_FITTED (core/xseq_entry_table.mojo) over any executor (the host image: the elements
across the host's cores; the device image: one thread an element). The element bodies are
sequence/forecast_interval.mojo's.

  THETA_INTERVAL    addrs [y (B, n), info (B, 8), mean (B, h), z (L), lo (B, h, L) out, hi (B, h, L) out,
                    fitted (B, n) out or 0, fitted lo (B, n, L) out or 0, fitted hi (B, n, L) out or 0]; ip [B, n, h, m, L]
  ETS_INTERVAL      addrs [the nine of THETA_INTERVAL with info (B, 10), the initial seasonal states (B, m) or 0, the
                    final states (B, 2 + m)]; ip [B, n, h, m, L, error, trend, season, paths]; fp the L levels (they and
                    the paths a series are read for a multiplicative trend, whose bounds are simulated:
                    sequence/ets_paths.mojo)
  CROSTON_SCORES    addrs [y (B, n), scores (B, W, H) out]; ip [B, n, variant, W, H]
  CROSTON_CONFORMAL addrs [mean (B), scores (B, W, H), places (L, 4), lo (B, h, L) out, hi (B, h, L) out];
                    ip [B, W, H, h, L]
  CROSTON_FITTED    addrs [y (B, n), z (L), fitted (B, n) out, fitted lo (B, n, L) out or 0, fitted hi (B, n, L) out
                    or 0]; ip [B, n, variant, L]
  ARIMA_INTERVAL    addrs [point predictions (B, steps), params (B, N), lo (B, steps) out, hi (B, steps) out, and when
                    the filter's own are given variances (B, steps)];
                    ip [B, the first step, steps, n, p, d, q, P, D, Q, s, the parameters before ar]; fp [z]

One upload of each input, one download of each asked output, all outputs behind one wait."""
from core.host_predict_threads import host_list_ptr
from sequence.exec_trait import Exec
from sequence.forecast_interval import (
    OP_ARIMA_INTERVAL, OP_CROSTON_BOUNDS, OP_CROSTON_COMPACT, OP_CROSTON_CONFORMAL, OP_CROSTON_FITTED,
    OP_CROSTON_PREFIX, OP_CROSTON_SCORES, OP_ETS_INTERVAL, OP_THETA_INTERVAL, arima_interval_stride,
    ets_interval_stride, theta_interval_stride,
)
from sequence.croston import CROSTON_OPTIMIZED
from sequence.ets import ets_final_width
from sequence.ets_forms import ETS_INFO_FORM, ETS_TREND_M, OP_ETS_INTERVAL_FORMS, ets_form_trend
from sequence.ets_paths import ETS_PATHS_MAX, OP_ETS_PATH_BOUNDS, OP_ETS_PATHS, ets_path_places
from sequence.ops import Args, ld
from sequence.ops_args import fptr, ival


#: the most floats the paths of one launch's series hold (256 MiB): a launch takes as many series as fit, at least one
comptime ETS_PATHS_FLOATS = 1 << 26


def _path_bounds[E: Exec](mut ex: E, interval: Args, info_at: Int, levels: List[Float64], B: Int, m: Int, paths: Int) raises:
    """The bounds of the series whose model has a multiplicative trend (sequence/ets_paths.mojo), from `paths` paths each,
    after the interval operation left each one's error variance in its scratch: two launches a group of series, none
    waited for."""
    if len(levels) != interval.i3 or paths < 1 or paths > ETS_PATHS_MAX:
        raise Error("ets interval: requires the levels as floats and 1 to 16777216 paths")
    var info = fptr(info_at, "info")
    var rows = List[Float32](capacity=B)
    for b in range(B):  # driver-loop: over the series' models
        if ets_form_trend(Int(ld(info, b * 10 + ETS_INFO_FORM))) == ETS_TREND_M:
            rows.append(Float32(b))
    var count = len(rows)
    if count == 0:
        return
    var h = interval.i1
    var L = interval.i3
    var table = ex.alloc(count)
    ex.upload(table, host_list_ptr(rows), count)
    var places = ets_path_places(levels, paths)
    var a = Args()
    a.p0 = interval.p11
    a.p1 = interval.p1
    a.p5 = interval.p3
    a.p6 = ex.alloc(4 * L)
    ex.upload(a.p6, host_list_ptr(places), 4 * L)
    a.p7 = interval.p5
    a.p8 = interval.p6
    a.i1 = h
    a.i2 = m
    a.i3 = L
    a.i4 = paths
    a.i7 = interval.i6
    a.i8 = interval.i0
    var group = min(count, max(1, ETS_PATHS_FLOATS // (paths * (2 * h + m))))
    a.p3 = ex.alloc(group * h * paths)
    a.p4 = ex.alloc(group * paths * (h + m))
    var at = 0
    while at < count:  # driver-loop: over the groups of series whose paths fit
        var g = min(group, count - at)
        a.p2 = table.unsafe_offset(at)
        ex.launch[OP_ETS_PATHS](a, g * paths)
        ex.launch[OP_ETS_PATH_BOUNDS](a, g * h)
        at += g
    _ = len(rows)  # (an upload copies its words before it returns: the two lists end here)
    _ = len(places)


def series_interval_impl[ETS: Bool, E: Exec](
    mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64],
) raises -> Int:
    """THETA_INTERVAL, or ETS_INTERVAL with ETS (module docstring). Returns B."""
    if len(addrs) != (11 if ETS else 9) or len(ip) != (9 if ETS else 5):
        raise Error("forecast interval: requires " + String(11 if ETS else 9) + " addresses and "
                    + String(9 if ETS else 5) + " integer parameters")
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    var h = ival(ip, 2)
    var m = ival(ip, 3)
    var L = ival(ip, 4)
    if B < 1 or n < 4 or h < 1 or m < 1 or L < 0:
        raise Error("forecast interval: B, h and the season >= 1, n >= 4 and no negative count of levels")
    var info_words = 10 if ETS else 8
    var keep = addrs[6] != 0
    var a = Args()
    a.p0 = ex.alloc(B * n)
    ex.upload(a.p0, fptr(addrs[0], "y"), B * n)
    a.p1 = ex.alloc(B * info_words)
    ex.upload(a.p1, fptr(addrs[1], "info"), B * info_words)
    a.p2 = ex.alloc(B * h)
    ex.upload(a.p2, fptr(addrs[2], "mean"), B * h)
    a.p4 = ex.alloc(max(L, 1))
    if L > 0:
        ex.upload(a.p4, fptr(addrs[3], "z"), L)
    a.p5 = ex.alloc(max(B * h * L, 1))
    a.p6 = ex.alloc(max(B * h * L, 1))
    a.p7 = ex.alloc(B * n if keep else 1)
    a.p8 = ex.alloc(max(B * n * L, 1) if keep else 1)
    a.p9 = ex.alloc(max(B * n * L, 1) if keep else 1)
    a.i0 = n
    a.i1 = h
    a.i2 = m
    a.i3 = L
    a.i4 = 1 if keep else 0
    comptime if ETS:
        a.i7 = ival(ip, 5)
        a.i8 = ival(ip, 6)
        a.i9 = ival(ip, 7)
        a.p10 = ex.alloc(B * m)
        if a.i9 != 0:
            ex.upload(a.p10, fptr(addrs[9], "seasonal states"), B * m)
        var width = ets_final_width(m if a.i9 != 0 else 1)
        a.p11 = ex.alloc(B * width)
        ex.upload(a.p11, fptr(addrs[10], "final states"), B * width)
        a.i6 = ets_interval_stride(n, h, m)
        a.p3 = ex.alloc(B * a.i6)
        if a.i8 == 3:  # each series has a model of its own, in its info row
            ex.launch[OP_ETS_INTERVAL_FORMS](a, B)
            if L > 0:
                _path_bounds(ex, a, addrs[1], fp, B, m if a.i9 != 0 else 1, ival(ip, 8))
        else:
            ex.launch[OP_ETS_INTERVAL](a, B)
    else:
        a.i6 = theta_interval_stride(n, m)
        a.p3 = ex.alloc(B * a.i6)
        ex.launch[OP_THETA_INTERVAL](a, B)
    if L > 0:
        ex.download_async(fptr(addrs[4], "lower bounds"), a.p5, B * h * L)
        ex.download_async(fptr(addrs[5], "upper bounds"), a.p6, B * h * L)
    if keep:
        ex.download_async(fptr(addrs[6], "fitted values"), a.p7, B * n)
        if L > 0:
            ex.download_async(fptr(addrs[7], "fitted lower bounds"), a.p8, B * n * L)
            ex.download_async(fptr(addrs[8], "fitted upper bounds"), a.p9, B * n * L)
    ex.sync()
    return B


def arima_interval_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """ARIMA_INTERVAL (module docstring). Returns B."""
    if len(addrs) < 4 or len(addrs) > 5 or len(ip) != 12 or len(fp) != 1:
        raise Error("arima interval: requires 4 or 5 addresses, 12 integer and 1 float parameters")
    var B = ival(ip, 0)
    var steps = ival(ip, 2)
    var a = Args()
    a.i0 = ival(ip, 1)
    a.i1 = steps
    a.i2 = ival(ip, 3)
    a.i3 = ival(ip, 4)
    a.i4 = ival(ip, 5)
    a.i5 = ival(ip, 6)
    a.i6 = ival(ip, 7)
    a.i7 = ival(ip, 8)
    a.i8 = ival(ip, 9)
    a.i9 = ival(ip, 10)
    a.i10 = ival(ip, 11)
    if (B < 1 or steps < 1 or a.i0 < 0 or a.i2 < 1 or a.i3 < 0 or a.i4 < 0 or a.i5 < 0 or a.i6 < 0 or a.i7 < 0
            or a.i8 < 0 or a.i9 < 0 or a.i10 < 0 or (a.i9 < 1 and a.i6 + a.i7 + a.i8 > 0)):
        raise Error("arima interval: series, steps and observations >= 1, orders >= 0 and a period for a seasonal one")
    var width = a.i10 + a.i3 + a.i5 + a.i6 + a.i8 + 1
    a.i11 = arima_interval_stride(a.i3, a.i4, a.i5, a.i6, a.i7, a.i8, a.i9, max(a.i0 + steps - a.i2, 1))
    a.f0 = Float32(fp[0])
    a.p0 = ex.alloc(B * steps)
    ex.upload(a.p0, fptr(addrs[0], "point predictions"), B * steps)
    a.p4 = ex.alloc(B * width)
    ex.upload(a.p4, fptr(addrs[1], "params"), B * width)
    a.p1 = ex.alloc(B * steps)
    a.p2 = ex.alloc(B * steps)
    if len(addrs) == 5:
        a.f1 = 1.0
        a.p5 = ex.alloc(B * steps)
        ex.upload(a.p5, fptr(addrs[4], "variances"), B * steps)
    else:
        a.p3 = ex.alloc(B * a.i11)
    ex.launch[OP_ARIMA_INTERVAL](a, B)
    ex.download_async(fptr(addrs[2], "lower bounds"), a.p1, B * steps)
    ex.download_async(fptr(addrs[3], "upper bounds"), a.p2, B * steps)
    ex.sync()
    return B


def croston_scores_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """CROSTON_SCORES (module docstring). Returns B."""
    if len(addrs) != 2 or len(ip) != 5:
        raise Error("croston scores: requires 2 addresses and 5 integer parameters")
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    var v = ival(ip, 2)
    var W = ival(ip, 3)
    var H = ival(ip, 4)
    if B < 1 or v < 0 or v > 2 or W < 1 or H < 1 or W * H >= n:
        raise Error("croston scores: B, the windows and their steps >= 1, and an observation before the first window")
    var a = Args()
    a.p0 = ex.alloc(B * n)
    ex.upload(a.p0, fptr(addrs[0], "y"), B * n)
    a.p1 = ex.alloc(B * W)
    a.p2 = ex.alloc(B * 2 * n)
    a.i0 = n
    ex.launch[OP_CROSTON_COMPACT](a, B)
    a.i1 = v
    a.i2 = W
    a.i3 = 1
    a.i4 = W * H
    a.i5 = H
    ex.launch[OP_CROSTON_PREFIX](a, B * W)
    var c = Args()
    c.p0 = a.p0
    c.p1 = a.p1
    c.p2 = ex.alloc(B * W * H)
    c.i0 = n
    c.i1 = W
    c.i2 = H
    ex.launch[OP_CROSTON_SCORES](c, B * W * H)
    ex.download_async(fptr(addrs[1], "scores"), c.p2, B * W * H)
    ex.sync()
    return B


def croston_conformal_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """CROSTON_CONFORMAL (module docstring). Returns B."""
    if len(addrs) != 5 or len(ip) != 5:
        raise Error("croston conformal: requires 5 addresses and 5 integer parameters")
    var B = ival(ip, 0)
    var W = ival(ip, 1)
    var H = ival(ip, 2)
    var h = ival(ip, 3)
    var L = ival(ip, 4)
    if B < 1 or W < 1 or H < 1 or h < 1 or h > H or L < 1:
        raise Error("croston conformal: every size >= 1 and at most the scores' steps ahead")
    var a = Args()
    a.p0 = ex.alloc(B)
    ex.upload(a.p0, fptr(addrs[0], "mean"), B)
    a.p1 = ex.alloc(B * W * H)
    ex.upload(a.p1, fptr(addrs[1], "scores"), B * W * H)
    a.p4 = ex.alloc(4 * L)
    ex.upload(a.p4, fptr(addrs[2], "places"), 4 * L)
    a.p2 = ex.alloc(B * h * L)
    a.p3 = ex.alloc(B * h * L)
    a.i0 = W
    a.i1 = H
    a.i2 = h
    a.i3 = L
    ex.launch[OP_CROSTON_CONFORMAL](a, B * h * L)
    ex.download_async(fptr(addrs[3], "lower bounds"), a.p2, B * h * L)
    ex.download_async(fptr(addrs[4], "upper bounds"), a.p3, B * h * L)
    ex.sync()
    return B


def croston_fitted_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """CROSTON_FITTED (module docstring). Returns B."""
    if len(addrs) != 5 or len(ip) != 4:
        raise Error("croston fitted: requires 5 addresses and 4 integer parameters")
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    var v = ival(ip, 2)
    var L = ival(ip, 3)
    if B < 1 or n < 1 or v < 0 or v > 2 or L < 0:
        raise Error("croston fitted: B, n >= 1, variant 0 to 2 and no negative count of levels")
    var a = Args()
    a.p0 = ex.alloc(B * n)
    ex.upload(a.p0, fptr(addrs[0], "y"), B * n)
    a.p1 = ex.alloc(B * n)
    a.i0 = n
    if v == CROSTON_OPTIMIZED:
        a.p2 = ex.alloc(B * 2 * n)
        ex.launch[OP_CROSTON_COMPACT](a, B)
        a.i1 = v
        a.i2 = n
        ex.launch[OP_CROSTON_PREFIX](a, B * n)
    else:
        a.i1 = v
        ex.launch[OP_CROSTON_FITTED](a, B)
    ex.download_async(fptr(addrs[2], "fitted values"), a.p1, B * n)
    if L > 0:
        var c = Args()
        c.p0 = a.p0
        c.p1 = a.p1
        c.p4 = ex.alloc(L)
        ex.upload(c.p4, fptr(addrs[1], "z"), L)
        c.p2 = ex.alloc(B * n * L)
        c.p3 = ex.alloc(B * n * L)
        c.i0 = n
        c.i1 = L
        ex.launch[OP_CROSTON_BOUNDS](c, B)
        ex.download_async(fptr(addrs[3], "fitted lower bounds"), c.p2, B * n * L)
        ex.download_async(fptr(addrs[4], "fitted upper bounds"), c.p3, B * n * L)
    ex.sync()
    return B
