# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ProphetForecaster's input preparation (lane cgr4-py-compute: it was numpy
in `_x_sequence_prophet.py`): the time axis in float64 days, its checks
(NaN, ascending), span and least spacing, the scaled time, the seasonal
phase (t mod P) / P by an EXACT fmod, and the changepoints (the caller's,
sorted; or Prophet's `np.linspace(0, hist - 1, n + 1)` rows, rounded half
to even, the first dropped), scaled.

Float64 throughout and one rounding to float32 per output, so it runs in
Mojo on the host in both bindings (the Apple GPU has no float64): the same
code and the same bits on every column. O(N) per series set, in
contiguous parts across the host's cores (`prophet_days`). The Python entries
(`prophet_days_py` ...) were `providers/python/sequence_prophet_prep_pyapi.mojo`'s; their argument checks are now `sequence/xseq_glue.mojo`'s."""
from std.memory import bitcast
from std.builtin.sort import sort
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from sequence.exec_trait import Exec
from sequence.ops import Args, FP, OP_PROPHET_PREP
from sequence.prophet import (
    DAY_MARK_DAY, DAY_MARK_FALLS, DAY_MARK_NAN, DAY_MARK_WEEK, OP_PROPHET_DAY_MARKS, OP_PROPHET_MARKS_FOLD,
    PROPHET_MARK_TILE,
)
from sequence.prophet_changes import PROPHET_DAYS_FALL, PROPHET_DAYS_NAN, prophet_changepoint_rows

comptime F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime I64P = MutPointer[Int64, MutUntrackedOrigin]


def _f64p(a: Int, what: String) raises -> F64P:
    if a == 0:
        raise Error("prophet_prep: null buffer for " + what)
    return F64P(unsafe_from_address=a)


def _f32p(a: Int, what: String) raises -> F32P:
    if a == 0:
        raise Error("prophet_prep: null buffer for " + what)
    return F32P(unsafe_from_address=a)


#: One time's scalar operations in `_days_part`: its load, its conversion and store, the test of its own word, the step from
#: the time before it and that step's two compares
comptime _DAY_WORK = 6
#: `_days_part`'s mark of a part that holds no step (the series' first point alone), beside PROPHET_DAYS_NAN (1) and
#: PROPHET_DAYS_FALL (2)
comptime _PART_NO_STEP = 4


@always_inline
def _day_at[KIND: Int](src: Int, i: Int) -> Float64:
    """Time i in days: a float64 as it is, or (KIND 1) int64 nanoseconds since 1970."""
    comptime if KIND == 1:
        return Float64(I64P(unsafe_from_address=src)[unsafe_offset=i]) / 86400e9
    return F64P(unsafe_from_address=src)[unsafe_offset=i]


def _days_part[KIND: Int](src: Int, dst: F64P, lo: Int, hi: Int) -> Tuple[Int, Float64]:
    """Points lo .. hi - 1 of `prophet_days`: their days written; (what they hold, a NaN or a fall; the least of the steps
    that end in them). The step into point lo reads the caller's time before it, not the word another part writes."""
    var held = 0
    var before = _day_at[KIND](src, lo - 1) if lo > 0 else Float64(0)
    var start = lo
    if lo == 0:  # the first point ends no step
        before = _day_at[KIND](src, 0)
        dst[unsafe_offset=0] = before
        if before != before:
            held |= PROPHET_DAYS_NAN
        start = 1
        if hi == 1:
            held |= _PART_NO_STEP
    var dmin = Float64(0)
    for i in range(start, hi):  # native data loop (one part's times)
        var day = _day_at[KIND](src, i)
        dst[unsafe_offset=i] = day
        if day != day:
            held |= PROPHET_DAYS_NAN
        var g = day - before
        if not (g >= 0):  # (sequence/prophet.mojo `op_prophet_day_marks` says the same of times on the device)
            held |= PROPHET_DAYS_FALL
        if i == start or g < dmin:
            dmin = g
        before = day
    return (held, dmin)


def prophet_days(addrs: List[Int], N: Int, kind: Int) raises -> Int:
    """addrs = [src, days (N) float64 out, info (3) float64 out]; kind 0 float64 days, 1 int64 nanoseconds since 1970 (days =
    ns / 86400e9). info = [status (0 ok, 1 a NaN, 2 not ascending), span
    days[-1] - days[0], least spacing (0 for N < 2)]. Returns the status."""
    if N < 1:
        raise Error("prophet_days: N >= 1")
    var dst = _f64p(addrs[1], "days")
    var info = _f64p(addrs[2], "info")
    if kind != 0 and kind != 1:
        raise Error("prophet_days: kind must be 0 or 1")
    _ = _f64p(addrs[0], "t")
    # (lane w1180c) one pass over the times in contiguous parts across the host's cores: each part converts its times and
    # says what it found of its own points and of the step into its first one; a part's words are a function of the times
    # alone, and a least spacing over parts is the least over all: the split moves no bit
    var tasks = host_predict_task_count_work(N, N * _DAY_WORK)
    var chunk = host_predict_chunk(N, tasks)
    var said = List[Int](length=tasks, fill=0)
    var least = List[Float64](length=tasks, fill=0.0)
    var said_at = said.unsafe_ptr()
    var least_at = least.unsafe_ptr()
    var src = addrs[0]

    def task(unit: Int) {imm src, imm dst, imm kind, imm chunk, imm N, imm said_at, imm least_at}:
        var lo = unit * chunk
        var hi = min(lo + chunk, N)
        if lo >= hi:
            said_at[unsafe_offset=unit] = _PART_NO_STEP
            return
        var part = _days_part[1](src, dst, lo, hi) if kind == 1 else _days_part[0](src, dst, lo, hi)
        said_at[unsafe_offset=unit] = part[0]
        least_at[unsafe_offset=unit] = part[1]

    host_parallelize(task, tasks)
    var held = 0
    var dmin = Float64(0)
    var stepped = False
    for t in range(tasks):  # small-loop(two words a task)
        held |= said[t] & ~_PART_NO_STEP
        if (said[t] & _PART_NO_STEP) == 0 and (not stepped or least[t] < dmin):
            dmin = least[t]
            stepped = True
    var status = PROPHET_DAYS_NAN if (held & PROPHET_DAYS_NAN) != 0 else (
        PROPHET_DAYS_FALL if (held & PROPHET_DAYS_FALL) != 0 else 0)
    info[unsafe_offset=0] = Float64(status)
    info[unsafe_offset=1] = dst[unsafe_offset=N - 1] - dst[unsafe_offset=0]
    info[unsafe_offset=2] = dmin
    return status


def prophet_days_there[E: Exec](mut ex: E, addrs: List[Int], N: Int) raises -> Int:
    """`prophet_days` of N float64 days that lie in a slot of the hand-off store (lane w1180), which addrs[0] names by its
    word, below 0; they are read there and written nowhere (addrs[1] is not read). addrs[2]: info (5) float64 = [status, span,
    the least spacing's class, the first day, the last]: 0 a spacing below 1 day, 1 one below 7, 7 none, which is all that a
    fit asks of it (the weekly and the daily seasonality's rule). Two launches or three over blocks of points, five numbers
    home, one wait. Returns the status."""
    if N < 1:
        raise Error("prophet_days: N >= 1")
    var info = _f64p(addrs[2], "info")
    var d = ex.alloc_unfilled(2 * N)
    ex.take(d, FP(unsafe_from_address=addrs[0]), 2 * N)
    var count = (N + PROPHET_MARK_TILE - 1) // PROPHET_MARK_TILE
    var marks = ex.alloc_unfilled(count)
    var a = Args()
    a.p0 = d
    a.p1 = marks
    a.i0 = N
    ex.launch[OP_PROPHET_DAY_MARKS](a, count)
    while count > 1:  # driver-loop: over the fold's levels (256 words to one each)
        var groups = (count + PROPHET_MARK_TILE - 1) // PROPHET_MARK_TILE
        var folded = ex.alloc_unfilled(groups)
        var f = Args()
        f.p0 = marks
        f.p1 = folded
        f.i0 = count
        ex.launch[OP_PROPHET_MARKS_FOLD](f, groups)
        marks = folded
        count = groups
    var said = List[Float32](length=1, fill=0.0)
    var ends = List[Float64](length=2, fill=0.0)
    var at = Int(ends.unsafe_ptr())
    ex.download_async(FP(unsafe_from_address=Int(said.unsafe_ptr())), marks, 1)
    ex.download_async(FP(unsafe_from_address=at), d, 2)
    ex.download_async(FP(unsafe_from_address=at + 8), d.unsafe_offset(2 * (N - 1)), 2)
    ex.sync()
    var held = Int(said[0])
    var status = PROPHET_DAYS_NAN if (held & DAY_MARK_NAN) != 0 else (
        PROPHET_DAYS_FALL if (held & DAY_MARK_FALLS) != 0 else 0)
    info[unsafe_offset=0] = Float64(status)
    info[unsafe_offset=1] = ends[1] - ends[0]
    info[unsafe_offset=2] = 0.0 if (held & DAY_MARK_DAY) != 0 else (1.0 if (held & DAY_MARK_WEEK) != 0 else 7.0)
    info[unsafe_offset=3] = ends[0]
    info[unsafe_offset=4] = ends[1]
    return status


def prophet_features_on[E: Exec](mut ex: E, days_addr: Int, periods_addr: Int, N: Int, ns: Int, start_f: Float64,
                                 scale_f: Float64) raises -> Tuple[FP, FP]:
    """`prophet_features`' executor half: the scaled times (N) and the
    seasonal phases (N, max(ns, 1)) written into executor buffers and left
    there (lane ne1-a-decomp-tsa, N032: ProphetForecaster's predict builds its
    feature matrix from them where the predict kernel runs). The same checks,
    uploads and launch; the caller syncs."""
    if N < 1 or ns < 0:
        raise Error("prophet_features: N >= 1, ns >= 0")
    _ = _f64p(days_addr, "days")
    var start = bitcast[DType.uint64](start_f)
    var scale = bitcast[DType.uint64](scale_f)
    var cols = max(ns, 1)
    var dper = ex.alloc(2 * cols)
    if ns > 0:
        var per = _f64p(periods_addr, "periods")
        for s in range(ns):  # small-loop(ns: user seasonalities): checks each period once, no row data
            if not (per[unsafe_offset=s] > 0):
                raise Error("prophet_features: periods must be positive")
        ex.upload(dper, F32P(unsafe_from_address=periods_addr), 2 * ns)
    var ddays = ex.alloc(2 * N)
    ex.take(ddays, F32P(unsafe_from_address=days_addr), 2 * N)  # (lane w1180: or a slot of float64 words, by its word)
    var dt = ex.alloc(N)
    var df = ex.alloc(N * cols)
    var a = Args()
    a.p0 = ddays
    a.p1 = dper
    a.p2 = dt
    a.p3 = df
    a.i0 = N
    a.i1 = ns
    a.i2 = Int(start & UInt64(0xFFFF))
    a.i3 = Int((start >> 16) & UInt64(0xFFFF))
    a.i4 = Int((start >> 32) & UInt64(0xFFFF))
    a.i5 = Int((start >> 48) & UInt64(0xFFFF))
    a.i6 = Int(scale & UInt64(0xFFFF))
    a.i7 = Int((scale >> 16) & UInt64(0xFFFF))
    a.i8 = Int((scale >> 32) & UInt64(0xFFFF))
    a.i9 = Int((scale >> 48) & UInt64(0xFFFF))
    ex.launch[OP_PROPHET_PREP](a, N * (1 + cols))
    return (dt, df)


def prophet_features[E: Exec](mut ex: E, addrs: List[Int], N: Int, ns: Int, start_f: Float64,
                              scale_f: Float64) raises -> Int:
    """addrs = [days (N) float64, periods (ns) float64, t (N) float32 out,
    frac (N, max(ns, 1)) float32 out]; start_f = start, scale_f = t_scale.
    t = (days - start) / t_scale; frac[i, s] = fmod(days, P) / P, + 1 when
    negative; one rounding to float32 each. ns == 0 writes frac zeros.
    Lane cpu4-python: on the executor (`op_prophet_prep`, soft binary64 and
    the exact integer fmod: the host float64 unit's IEEE results, the same
    bits on every column), not a host loop over the rows. Returns 0."""
    if N < 1 or ns < 0:
        raise Error("prophet_features: N >= 1, ns >= 0")
    _ = _f64p(addrs[0], "days")
    var tsc = _f32p(addrs[2], "t")
    var frac = _f32p(addrs[3], "frac")
    var cols = max(ns, 1)
    var on = prophet_features_on(ex, addrs[0], addrs[1], N, ns, start_f, scale_f)
    ex.give(tsc, on[0], N)  # (lane w1180: or left in the slots the caller names)
    ex.give(frac, on[1], N * cols)
    ex.sync()
    return 0


def prophet_changepoints(addrs: List[Int], N: Int, n_user: Int, hist: Int, n_cp: Int,
                         start: Float64, scale: Float64) raises -> Int:
    """addrs = [days (N) float64, user (n_user) float64 days (sorted here in
    place), out (max(S, 1)) float32]; n_user = -1: none given; start and
    scale = t_scale. The caller's changepoints sorted, or
    days[round(linspace(0, hist - 1, n_cp + 1))][1:]; scaled like t; none
    gives Prophet's dummy [0]. Returns S (>= 1), or -1 when a caller's
    changepoint falls outside the data (or is NaN)."""
    var days = _f64p(addrs[0], "days")
    var out = _f32p(addrs[2], "changepoints")
    var cp = List[Float64]()
    if n_user >= 0:
        if n_user > 0:
            var u = _f64p(addrs[1], "user changepoints")
            for i in range(n_user):
                var v = u[unsafe_offset=i]
                if v != v:
                    return -1
                cp.append(v)
            sort(cp)
            if cp[0] < days[unsafe_offset=0] or cp[n_user - 1] > days[unsafe_offset=N - 1]:
                return -1
    elif n_cp > 0:
        if hist < 1 or hist > N:
            raise Error("prophet_changepoints: hist must be in [1, N]")
        var rows = prophet_changepoint_rows(hist, n_cp)
        for i in range(n_cp):  # small-loop(the changepoints, model structure)
            cp.append(days[unsafe_offset=Int(rows[i])])
    if len(cp) == 0:
        out[unsafe_offset=0] = 0
        return 1
    for i in range(len(cp)):
        out[unsafe_offset=i] = Float32((cp[i] - start) / scale)
    return len(cp)
