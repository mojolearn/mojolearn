# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE INTERVALS OF AN ETS MODEL WITH A MULTIPLICATIVE TREND, which have no closed form: as statsforecast's, a number of
paths (its 5,000 unless the caller says another, `n_paths`) of the model's own recursion from the fit's final states
(sequence/ets.mojo `ets_calc`, the one body, its observation the forecast times 1 + a normal error) and at each step the
quantiles of the paths' values (numpy's linear ones). The element bodies; sequence/forecast_interval_impl.mojo launches them.

THE DRAWS are the product's counter-based normals (randstreams/stream.mojo): the error of step i of path s of series b is
word i of the stream b 2^32 + s of seed 0, so the bounds are the same words in every call, whatever other series, launch
or column they are computed with, and more paths add paths to the ones fewer have. statsforecast fixes its generator's seed
too; its draws are another generator's, so the two libraries' bounds differ by the sampling error of the paths (of 5,000, at
95 %, about 4 % of a standard deviation).

A path whose growth falls below 0 has no next value (NaN); a step with such a path has NaN bounds, as numpy's quantile."""
from std.memory import bitcast
from checks.numerics import ftz, identical_sqrt
from core.heap_words import heap_sort_ascending
from randstreams.stream import rs_normal_at, rs_stream
from sequence.ets import ERR_M, ETS_FINAL_HEAD, SEAS_N, ets_calc, ets_final_width
from sequence.ops import FP, Args, add, fma3, ld, mul, st, sub

#: the most paths of one series: their places are float32 words
comptime ETS_PATHS_MAX = 16777216

comptime OP_ETS_PATHS = 7846
comptime OP_ETS_PATH_BOUNDS = 7847
comptime OP_ETSP_FIRST = 7846
comptime OP_ETSP_LAST = 7847


def op_ets_paths(t: Int, a: Args):
    """Path s of the launch's series g (t = g i4 + s). p0 the final states [B, ets_final_width(m)]; p1 the info rows
    [B, 10]; p2 the launch's series [G] (their rows); p3 values [G, h, i4] out; p4 scratch [G i4, h + m]; p5 the
    interval operation's scratch [B, i7], which holds a series' error variance (`ets_interval_series`). i1 h, i2 m, i4 the
    paths, i7 that scratch's stride, i8 n."""
    var paths = a.i4
    var g = t // paths
    var s = t % paths
    var b = Int(ld(a.p2, g))
    var h = a.i1
    var info = a.p1.unsafe_offset(b * 10)
    var season = (Int(ld(info, 9)) // 6) % 3  # sequence/ets_forms.mojo ets_form_season
    var m = a.i2 if season != SEAS_N else 1
    var fin = a.p0.unsafe_offset(b * ets_final_width(a.i2))
    var row = a.p4.unsafe_offset(t * (h + a.i2))
    var ring = row.unsafe_offset(h)
    for j in range(m):  # small-loop(one series' seasonal states)
        st(ring, j, ld(fin, ETS_FINAL_HEAD + j))
    var sd = ftz(identical_sqrt(ld(a.p5, b * a.i7 + m + a.i8)))
    var stream = rs_stream(UInt64(0), (UInt64(b) << 32) | UInt64(s))
    for i in range(h):
        st(row, i, mul(sd, rs_normal_at(stream, UInt64(i), Float32(0.0), Float32(1.0))))
    var gamma = ld(info, 8) if season != SEAS_N else Float32(0.0)
    _ = ets_calc[False, True, True](row, h, ERR_M, True, season, m, ring, ld(info, 0), ld(info, 1), gamma, ld(info, 2),
                                    ld(fin, 0), ld(fin, 1), row)
    for i in range(h):
        st(a.p3, (g * h + i) * paths + s, ld(row, i))


def op_ets_path_bounds(t: Int, a: Args):
    """The bounds of step i of the launch's series g (t = g h + i): its paths' values sorted in place. p2, p3 as
    `op_ets_paths`; p6 [L, 4], for each bound the place below it among the ascending values, from 0, and the share of the
    way to the next; p7 / p8 lower and upper bounds [B, h, L] out. i1 h, i3 L, i4 the paths."""
    var h = a.i1
    var levels = a.i3
    var paths = a.i4
    var b = Int(ld(a.p2, t // h))
    var v = a.p3.unsafe_offset(t * paths)
    var whole = True
    for s in range(paths):
        var x = ld(v, s)
        whole = whole and x == x
    if whole:
        heap_sort_ascending[DType.float32](v, paths)
    for k in range(2 * levels):  # small-loop(the asked levels' bounds)
        var x = bitcast[DType.float32](UInt32(0x7FC00000))
        if whole:
            var place = Int(ld(a.p6, 2 * k))
            var share = ld(a.p6, 2 * k + 1)
            x = ld(v, place)
            if share > Float32(0.0):
                x = fma3(share, sub(ld(v, place + 1), x), x)
        var at = (b * h + t % h) * levels + k // 2
        if k % 2 == 0:
            st(a.p7, at, x)
        else:
            st(a.p8, at, x)


def ets_path_places(levels: List[Float64], paths: Int) -> List[Float32]:
    """`op_ets_path_bounds`' p6: numpy's linear quantile at 1/2 -/+ level / 200 of `paths` values. Once per call."""
    var places = List[Float32](capacity=4 * len(levels))
    for k in range(len(levels)):  # small-loop(the asked levels)
        for side in range(2):
            var at = (0.5 + (levels[k] / 200.0 if side == 1 else -levels[k] / 200.0)) * Float64(paths - 1)
            var below = min(max(Int(at), 0), paths - 1)
            places.append(Float32(below))
            places.append(Float32(at - Float64(below)) if below < paths - 1 else Float32(0.0))
    return places^


@always_inline
def apply_ets_paths[OP: Int](t: Int, a: Args):
    comptime if OP == OP_ETS_PATHS:
        op_ets_paths(t, a)
    elif OP == OP_ETS_PATH_BOUNDS:
        op_ets_path_bounds(t, a)
