# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LEAST-SQUARES SURFACE (lane w806, 2026-12-23): the normal equations of a tensor product of B-splines through scattered
points, plain and under the conditions of a function on a sphere, and what they need. Each function is one unit of a launch
(interpolate/words.mojo IC_*), called by interpolate/cells.mojo `interp_cell` on the host and in a kernel. The driver is
interpolate/surface_run.mojo.

PATCHES. Each axis's knots cut the domain into patches; the points of patch p = gx GY + gy share the (kx + 1)(ky + 1)
products of B-splines that are not 0 there. The points are sorted by their patch, and each patch's matrix of products is
made by itself, a row a unit and in runs of the points; an entry of the normal equations is the sum over the patches both
of its coefficients reach, in one fixed order. Coefficient (ix, iy) is number ix NY + iy: a band of kx NY + ky, or (with the
jumps of the outer axis) (kx + 1) NY.

THE JUMPS. fp + lx |Jx C|^2 + ly |C Jy'|^2 is made least: Jx and Jy the jumps of the k-th derivatives at the knots of each axis.

A FUNCTION ON A SPHERE. The outer axis is the angle from the pole, the inner one the longitude, with G patches around and
coefficients that repeat after G. A pole is one point: the first (last) row of coefficients is one value. Beside it the
slope is A cos + B sin of the longitude (its gradient there), so the second row is that value + A cos_j + B sin_j with the
coefficients cos_j and sin_j of the longitude's two splines; or (kind 0) it is free; or (kind 2) the gradient is 0. So the
coefficients are T g of fewer unknowns g, with at most three words a row of T, and the equations are T' M T g = T' b.

Float64 words in one fixed order; no allocation, no state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, dcanon, dfrom_int, dgt, dle, dmul, dneg, dsub
from core.special_elem_d64 import sx_sincos
from core.spline_cells import SPLINE_WIDE, bs_basis, bs_interval
from decomposition.structured_cells import StPtr
from interpolate.words import IP_RUN, InterpArgs, PATCH_WIDE
from x_decomp.cells import I32Ptr

comptime POLE_VALUE = 0  # one value at the pole
comptime POLE_SMOOTH = 1  # and one gradient
comptime POLE_FLAT = 2   # that is 0


struct PatchGeo(ImplicitlyCopyable, Movable):
    """A surface's head, PATCH_HEAD integers (0 .. 23, in this order)."""
    var nx: Int  # the coefficients along the outer axis
    var ny: Int  # along the inner one (a ring's: G + ky + 1, so that every knot's jump has its B-splines)
    var kx: Int
    var ky: Int
    var runs: Int  # the runs a patch's points are cut into
    var runs_at: Int  # the patches' matrices
    var side_at: Int  # their right-hand sides
    var jx_at: Int
    var jy_at: Int
    var lam_at: Int  # lx, ly and what is added to the diagonal
    var counted: Int  # the columns whose outer jumps count (a ring's: G)
    var qy: Int  # the inner knots with a jump
    var gy: Int  # the inner patches
    var low: Int  # the condition at the first pole (POLE_*)
    var high: Int
    var low_value: Int  # that pole's value among the unknowns, 1 more; 0: it is given
    var low_free: Int  # the unknowns of the row beside it
    var high_value: Int
    var high_free: Int
    var middle: Int  # the unknowns of the rows between
    var ring: Int  # G
    var unknowns: Int
    var waves_at: Int  # cos_j, then sin_j, ny words each
    var half_at: Int  # M T

    def __init__(out self, w: StPtr, at: Int):
        var h = w.unsafe_offset(at)
        self.nx = Int(h[unsafe_offset=0])
        self.ny = Int(h[unsafe_offset=1])
        self.kx = Int(h[unsafe_offset=2])
        self.ky = Int(h[unsafe_offset=3])
        self.runs = Int(h[unsafe_offset=4])
        self.runs_at = Int(h[unsafe_offset=5])
        self.side_at = Int(h[unsafe_offset=6])
        self.jx_at = Int(h[unsafe_offset=7])
        self.jy_at = Int(h[unsafe_offset=8])
        self.lam_at = Int(h[unsafe_offset=9])
        self.counted = Int(h[unsafe_offset=10])
        self.qy = Int(h[unsafe_offset=11])
        self.gy = Int(h[unsafe_offset=12])
        self.low = Int(h[unsafe_offset=13])
        self.high = Int(h[unsafe_offset=14])
        self.low_value = Int(h[unsafe_offset=15])
        self.low_free = Int(h[unsafe_offset=16])
        self.high_value = Int(h[unsafe_offset=17])
        self.high_free = Int(h[unsafe_offset=18])
        self.middle = Int(h[unsafe_offset=19])
        self.ring = Int(h[unsafe_offset=20])
        self.unknowns = Int(h[unsafe_offset=21])
        self.waves_at = Int(h[unsafe_offset=22])
        self.half_at = Int(h[unsafe_offset=23])


# ---------------------------------------------------------------- the data


@always_inline
def ic_patch_table(j: Int, a: InterpArgs, w: StPtr):
    """IC_PATCH_TABLE. Datum j: the first outer and inner B-spline that is not 0 there (integers), the kx + 1 outer ones times
    its weight and the ky + 1 inner ones, kx + ky + 4 words at i5; its patch's number at i6 + j. i0 the head, i1 and i2 the
    axes' knots, i3 and i4 the coordinates, i7 the weights."""
    var geo = PatchGeo(w, a.i0)
    var dst = w.unsafe_offset(a.i5).unsafe_offset(j * (geo.kx + geo.ky + 4))
    var h = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    var x = w[unsafe_offset=a.i3 + j]
    var gx = bs_interval(w.unsafe_offset(a.i1), geo.kx, geo.nx, x) - geo.kx
    bs_basis(w.unsafe_offset(a.i1), x, geo.kx, gx + geo.kx, 0, h)
    dst[unsafe_offset=0] = UInt64(gx)
    for e in range(geo.kx + 1):
        dst[unsafe_offset=2 + e] = dmul(h[e], w[unsafe_offset=a.i7 + j])
    var y = w[unsafe_offset=a.i4 + j]
    var gy = bs_interval(w.unsafe_offset(a.i2), geo.ky, geo.gy + geo.ky, y) - geo.ky
    bs_basis(w.unsafe_offset(a.i2), y, geo.ky, gy + geo.ky, 0, h)
    dst[unsafe_offset=1] = UInt64(gy)
    for e in range(geo.ky + 1):
        dst[unsafe_offset=geo.kx + 3 + e] = h[e]
    w[unsafe_offset=a.i6 + j] = dfrom_int(gx * geo.gy + gy)


@always_inline
def _patch_from(keys: StPtr, mp: I32Ptr, m: Int, patch: Int) -> Int:
    """The first of the m sorted points whose patch is `patch` or a later one."""
    var low = -1
    var high = m
    var sought = dfrom_int(patch)
    while high - low > 1:  # the halvings
        var middle = (low + high) // 2
        if dle(sought, keys[unsafe_offset=Int(mp[unsafe_offset=middle])]):
            high = middle
        else:
            low = middle
    return high


@always_inline
def _patch_points(unit: Int, runs: Int, keys: StPtr, mp: I32Ptr, m: Int, mut first: Int, mut end: Int):
    """The sorted points of run r of patch p, unit p R + r."""
    var patch = unit // runs
    var run = unit - patch * runs
    var begin = _patch_from(keys, mp, m, patch)
    var stop = _patch_from(keys, mp, m, patch + 1)
    var chunk = (stop - begin + runs - 1) // runs
    first = begin + run * chunk
    end = min(first + chunk, stop)


@always_inline
def ic_patch_run(u: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_PATCH_RUN. Unit (p R + r) Q + e, Q = (kx + 1)(ky + 1): row e of the products of patch p over the points of its run r,
    from column e on, Q words. i0 the head, i1 the points' patches, i2 the table, i4 the m points; mp their sorted order."""
    var geo = PatchGeo(w, a.i0)
    var across = geo.ky + 1
    var wide = (geo.kx + 1) * across
    var unit = u // wide
    var e = u - unit * wide
    var first = 0
    var end = 0
    _patch_points(unit, geo.runs, w.unsafe_offset(a.i1), mp, a.i4, first, end)
    var sums = Array[UInt64, PATCH_WIDE](fill=D64_ZERO)
    var step = geo.kx + geo.ky + 4
    for i in range(first, end):  # this run's points
        var row = w.unsafe_offset(a.i2).unsafe_offset(Int(mp[unsafe_offset=i]) * step).unsafe_offset(2)
        var inner = row.unsafe_offset(geo.kx).unsafe_offset(1)
        var own = dmul(row[unsafe_offset=e // across], inner[unsafe_offset=e % across])
        for f in range(e, wide):
            sums[f] = dadd(sums[f], dmul(own, dmul(row[unsafe_offset=f // across], inner[unsafe_offset=f % across])))
    var dst = w.unsafe_offset(geo.runs_at).unsafe_offset(u * wide)
    for f in range(wide):
        dst[unsafe_offset=f] = sums[f]


@always_inline
def ic_patch_side(u: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_PATCH_SIDE. The same unit: product e of the points' B-splines times their weighted distances (i3), one word."""
    var geo = PatchGeo(w, a.i0)
    var across = geo.ky + 1
    var wide = (geo.kx + 1) * across
    var unit = u // wide
    var e = u - unit * wide
    var first = 0
    var end = 0
    _patch_points(unit, geo.runs, w.unsafe_offset(a.i1), mp, a.i4, first, end)
    var sum = D64_ZERO
    var step = geo.kx + geo.ky + 4
    for i in range(first, end):  # this run's points
        var datum = Int(mp[unsafe_offset=i])
        var row = w.unsafe_offset(a.i2).unsafe_offset(datum * step).unsafe_offset(2)
        sum = dadd(sum, dmul(dmul(row[unsafe_offset=e // across], row[unsafe_offset=geo.kx + 1 + e % across]), w[unsafe_offset=a.i3 + datum]))
    w[unsafe_offset=geo.side_at + u] = sum


@always_inline
def ic_patch_spread(u: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_PATCH_SPREAD. Unit p R + r, three words at i7: the squared distances (of i3) of the run's points added up, and the
    same times the points' outer coordinates (i5) and inner ones (i6)."""
    var geo = PatchGeo(w, a.i0)
    var first = 0
    var end = 0
    _patch_points(u, geo.runs, w.unsafe_offset(a.i1), mp, a.i4, first, end)
    var plain = D64_ZERO
    var by_x = D64_ZERO
    var by_y = D64_ZERO
    for i in range(first, end):  # this run's points
        var datum = Int(mp[unsafe_offset=i])
        var square = dmul(w[unsafe_offset=a.i3 + datum], w[unsafe_offset=a.i3 + datum])
        plain = dadd(plain, square)
        by_x = dadd(by_x, dmul(square, w[unsafe_offset=a.i5 + datum]))
        by_y = dadd(by_y, dmul(square, w[unsafe_offset=a.i6 + datum]))
    w[unsafe_offset=a.i7 + 3 * u] = plain
    w[unsafe_offset=a.i7 + 3 * u + 1] = by_x
    w[unsafe_offset=a.i7 + 3 * u + 2] = by_y


@always_inline
def ic_patch_miss(j: Int, a: InterpArgs, w: StPtr):
    """IC_PATCH_MISS. Datum j's weight times (datum - surface) at i3 + j. i0 the head, i1 the data, i2 the table, i5 the
    coefficients (nx, ny), i7 the weights."""
    var geo = PatchGeo(w, a.i0)
    var row = w.unsafe_offset(a.i2).unsafe_offset(j * (geo.kx + geo.ky + 4))
    var c = w.unsafe_offset(a.i5).unsafe_offset(Int(row[unsafe_offset=0]) * geo.ny).unsafe_offset(Int(row[unsafe_offset=1]))
    var rest = dmul(w[unsafe_offset=a.i7 + j], w[unsafe_offset=a.i1 + j])
    for e in range(geo.kx + 1):
        for f in range(geo.ky + 1):
            rest = dsub(rest, dmul(dmul(row[unsafe_offset=2 + e], row[unsafe_offset=geo.kx + 3 + f]), c[unsafe_offset=e * geo.ny + f]))
    w[unsafe_offset=a.i3 + j] = rest


# ---------------------------------------------------------------- the equations


@always_inline
def _jumps(at: StPtr, wide: Int, knots: Int, i: Int, j: Int) -> D64:
    """The product of columns i <= j of an axis's jumps: row q holds the B-splines q .. q + wide - 1."""
    var sum = D64_ZERO
    for q in range(max(j - wide + 1, 0), min(i, knots - 1) + 1):  # the knots whose jumps hold both
        sum = dadd(sum, dmul(at[unsafe_offset=q * wide + i - q], at[unsafe_offset=q * wide + j - q]))
    return sum


@always_inline
def _patch_entry(i: Int, j: Int, geo: PatchGeo, w: StPtr) -> D64:
    """Entry (i, j), i <= j, of the normal equations of the coefficients."""
    var ix = i // geo.ny
    var iy = i - ix * geo.ny
    var jx = j // geo.ny
    var jy = j - jx * geo.ny
    var low = min(iy, jy)
    var high = max(iy, jy)
    var across = geo.ky + 1
    var wide = (geo.kx + 1) * across
    var sum = D64_ZERO
    if jx - ix <= geo.kx and high - low <= geo.ky:
        for px in range(max(jx - geo.kx, 0), min(ix, geo.nx - geo.kx - 1) + 1):  # the patches both reach
            for py in range(max(high - geo.ky, 0), min(low, geo.gy - 1) + 1):
                var e = (ix - px) * across + iy - py
                var f = (jx - px) * across + jy - py
                var at = w.unsafe_offset(geo.runs_at).unsafe_offset(((px * geo.gy + py) * geo.runs * wide + e) * wide).unsafe_offset(f)
                for r in range(geo.runs):  # the runs, in order
                    sum = dadd(sum, at[unsafe_offset=r * wide * wide])
    if dgt(w[unsafe_offset=geo.lam_at], D64_ZERO):
        if iy == jy and iy < geo.counted and jx - ix <= geo.kx + 1:
            sum = dadd(sum, dmul(w[unsafe_offset=geo.lam_at], _jumps(w.unsafe_offset(geo.jx_at), geo.kx + 2, geo.nx - geo.kx - 1, ix, jx)))
        if ix == jx and high - low <= geo.ky + 1:
            sum = dadd(sum, dmul(w[unsafe_offset=geo.lam_at + 1], _jumps(w.unsafe_offset(geo.jy_at), geo.ky + 2, geo.qy, low, high)))
    return sum


@always_inline
def ic_patch_band(u: Int, a: InterpArgs, w: StPtr, s: StPtr):
    """IC_PATCH_BAND. Unit e N + i: entry (i + e, i) into the lower band s of N = nx ny unknowns. i0 the head."""
    var geo = PatchGeo(w, a.i0)
    var n = geo.nx * geo.ny
    var e = u // n
    var i = u - e * n
    if i + e >= n:
        return
    var entry = _patch_entry(i, i + e, geo, w)
    s[unsafe_offset=u] = dadd(entry, w[unsafe_offset=geo.lam_at + 2]) if e == 0 else entry


@always_inline
def ic_patch_rest(i: Int, a: InterpArgs, w: StPtr):
    """IC_PATCH_REST. Word i at i1 + i: the products of the data's distances with coefficient i's B-splines less the jumps'
    part of the equations at the coefficients i5. i0 the head."""
    var geo = PatchGeo(w, a.i0)
    var ix = i // geo.ny
    var iy = i - ix * geo.ny
    var across = geo.ky + 1
    var wide = (geo.kx + 1) * across
    var sum = D64_ZERO
    for px in range(max(ix - geo.kx, 0), min(ix, geo.nx - geo.kx - 1) + 1):  # its patches
        for py in range(max(iy - geo.ky, 0), min(iy, geo.gy - 1) + 1):
            var at = w.unsafe_offset(geo.side_at).unsafe_offset((px * geo.gy + py) * geo.runs * wide).unsafe_offset((ix - px) * across).unsafe_offset(iy).unsafe_offset(-Int(py))
            for r in range(geo.runs):  # the runs, in order
                sum = dadd(sum, at[unsafe_offset=r * wide])
    if dgt(w[unsafe_offset=geo.lam_at], D64_ZERO):
        var c = w.unsafe_offset(a.i5)
        if iy < geo.counted:
            var pull = D64_ZERO
            for q in range(max(ix - geo.kx - 1, 0), min(ix, geo.nx - geo.kx - 2) + 1):  # the outer knots
                var row = w.unsafe_offset(geo.jx_at).unsafe_offset(q * (geo.kx + 2))
                var jump = D64_ZERO
                for e in range(geo.kx + 2):
                    jump = dadd(jump, dmul(row[unsafe_offset=e], c[unsafe_offset=(q + e) * geo.ny + iy]))
                pull = dadd(pull, dmul(row[unsafe_offset=ix - q], jump))
            sum = dsub(sum, dmul(w[unsafe_offset=geo.lam_at], pull))
        var pull = D64_ZERO
        for q in range(max(iy - geo.ky - 1, 0), min(iy, geo.qy - 1) + 1):  # the inner knots
            var row = w.unsafe_offset(geo.jy_at).unsafe_offset(q * (geo.ky + 2))
            var jump = D64_ZERO
            for e in range(geo.ky + 2):
                jump = dadd(jump, dmul(row[unsafe_offset=e], c[unsafe_offset=ix * geo.ny + q + e]))
            pull = dadd(pull, dmul(row[unsafe_offset=iy - q], jump))
        sum = dsub(sum, dmul(w[unsafe_offset=geo.lam_at + 1], pull))
    w[unsafe_offset=a.i1 + i] = sum


@always_inline
def ic_patch_add(i: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_PATCH_ADD. Coefficient i at i5 with the solution's word i more."""
    w[unsafe_offset=a.i5 + i] = dcanon(dadd(w[unsafe_offset=a.i5 + i], y[unsafe_offset=i]))


# ---------------------------------------------------------------- the conditions at the poles


@always_inline
def _ball_row(r: Int, geo: PatchGeo, w: StPtr, mut columns: Array[UInt64, 3], mut words: Array[UInt64, 3]) -> Int:
    """Row r of T: its unknowns and their words; how many."""
    var t = r // geo.ny
    var p = r - t * geo.ny
    if t >= 2 and t < geo.nx - 2:
        columns[0] = UInt64(geo.middle + (t - 2) * geo.ring + p % geo.ring)
        words[0] = D64_ONE
        return 1
    var lower = t < 2
    var kind = geo.low if lower else geo.high
    var value = geo.low_value if lower else geo.high_value
    var free = geo.low_free if lower else geo.high_free
    var pole = t == 0 or t == geo.nx - 1
    var count = 0
    if value > 0 and (pole or kind != POLE_VALUE):
        columns[0] = UInt64(value - 1)
        words[0] = D64_ONE
        count = 1
    if pole:
        return count
    if kind == POLE_VALUE:
        columns[count] = UInt64(free + p % geo.ring)
        words[count] = D64_ONE
        return count + 1
    if kind == POLE_SMOOTH:
        columns[count] = UInt64(free)
        words[count] = w[unsafe_offset=geo.waves_at + p]
        columns[count + 1] = UInt64(free + 1)
        words[count + 1] = w[unsafe_offset=geo.waves_at + geo.ny + p]
        return count + 2
    return count


@always_inline
def _ball_across(t: Int, from_p: Int, by: Int, waves: Int, geo: PatchGeo, w: StPtr, src: StPtr, step: Int) -> D64:
    """The words src[r step] of row t's coefficients from_p, from_p + by, .. added up, each times the word waves + p (waves
    below 0: 1)."""
    var sum = D64_ZERO
    for p in range(from_p, geo.ny, by):
        var own = src[unsafe_offset=(t * geo.ny + p) * step]
        sum = dadd(sum, own if waves < 0 else dmul(own, w[unsafe_offset=waves + p]))
    return sum


@always_inline
def _ball_column(i: Int, geo: PatchGeo, w: StPtr, src: StPtr, step: Int) -> D64:
    """Column i of T times the words src[r step]."""
    for e in range(2):  # the two poles
        var pole = 0 if e == 0 else geo.nx - 1
        var beside = 1 if e == 0 else geo.nx - 2
        var kind = geo.low if e == 0 else geo.high
        var value = geo.low_value if e == 0 else geo.high_value
        var free = geo.low_free if e == 0 else geo.high_free
        if value > 0 and i == value - 1:
            var sum = _ball_across(pole, 0, 1, -1, geo, w, src, step)
            if kind != POLE_VALUE:
                sum = dadd(sum, _ball_across(beside, 0, 1, -1, geo, w, src, step))
            return sum
        if kind == POLE_VALUE and i >= free and i < free + geo.ring:
            return _ball_across(beside, i - free, geo.ring, -1, geo, w, src, step)
        if kind == POLE_SMOOTH and (i == free or i == free + 1):
            return _ball_across(beside, 0, 1, geo.waves_at + (i - free) * geo.ny, geo, w, src, step)
    var t = (i - geo.middle) // geo.ring
    return _ball_across(t + 2, i - geo.middle - t * geo.ring, geo.ring, -1, geo, w, src, step)


@always_inline
def ic_ball_half(r: Int, a: InterpArgs, w: StPtr):
    """IC_BALL_HALF. Row r of M T, one word an unknown. i0 the head."""
    var geo = PatchGeo(w, a.i0)
    var dst = w.unsafe_offset(geo.half_at).unsafe_offset(r * geo.unknowns)
    for i in range(geo.unknowns):
        dst[unsafe_offset=i] = D64_ZERO
    var t = r // geo.ny
    var p = r - t * geo.ny
    var columns = Array[UInt64, 3](fill=UInt64(0))
    var words = Array[UInt64, 3](fill=D64_ZERO)
    for tt in range(max(t - geo.kx - 1, 0), min(t + geo.kx + 1, geo.nx - 1) + 1):  # the coefficients that meet it
        for pp in range(max(p - geo.ky - 1, 0), min(p + geo.ky + 1, geo.ny - 1) + 1):
            var other = tt * geo.ny + pp
            var entry = _patch_entry(min(r, other), max(r, other), geo, w)
            var count = _ball_row(other, geo, w, columns, words)
            for e in range(count):
                var at = Int(columns[e])
                dst[unsafe_offset=at] = dadd(dst[unsafe_offset=at], dmul(entry, words[e]))


@always_inline
def ic_ball_band(u: Int, a: InterpArgs, w: StPtr, s: StPtr):
    """IC_BALL_BAND. Unit e N + i: entry (i + e, i) of T' M T into the lower band s, all of it. i0 the head."""
    var geo = PatchGeo(w, a.i0)
    var n = geo.unknowns
    var e = u // n
    var i = u - e * n
    if i + e >= n:
        return
    var entry = _ball_column(i + e, geo, w, w.unsafe_offset(geo.half_at).unsafe_offset(i), n)
    s[unsafe_offset=u] = dadd(entry, w[unsafe_offset=geo.lam_at + 2]) if e == 0 else entry


@always_inline
def ic_ball_side(i: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_BALL_SIDE. Word i of T' times the words at i1 (IC_PATCH_REST), into y."""
    y[unsafe_offset=i] = _ball_column(i, PatchGeo(w, a.i0), w, w.unsafe_offset(a.i1), 1)


@always_inline
def ic_ball_add(r: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_BALL_ADD. Coefficient r at i5 with row r of T times the solution more."""
    var geo = PatchGeo(w, a.i0)
    var columns = Array[UInt64, 3](fill=UInt64(0))
    var words = Array[UInt64, 3](fill=D64_ZERO)
    var count = _ball_row(r, geo, w, columns, words)
    var sum = w[unsafe_offset=a.i5 + r]
    for e in range(count):
        sum = dadd(sum, dmul(words[e], y[unsafe_offset=Int(columns[e])]))
    w[unsafe_offset=a.i5 + r] = dcanon(sum)


# ---------------------------------------------------------------- a grid


@always_inline
def mean_step(z: D64, weight: D64, mut over: D64, mut under: D64):
    """One point more in the sums of w^2 z and of w^2."""
    var square = dmul(weight, weight)
    over = dadd(over, dmul(square, z))
    under = dadd(under, square)


@always_inline
def mean_rest(z: D64, weight: D64, mean: D64) -> D64:
    """What the constant `mean` leaves of one point: (w (z - mean))^2."""
    var rest = dmul(weight, dsub(z, mean))
    return dmul(rest, rest)


@always_inline
def ic_mean_part(b: Int, a: InterpArgs, w: StPtr):
    """IC_MEAN_PART. At i2 + 2 b the two sums of `mean_step` over block b of IP_RUN of the i4 points; i0 the data, i1 the
    weights."""
    var over = D64_ZERO
    var under = D64_ZERO
    for j in range(b * IP_RUN, min((b + 1) * IP_RUN, a.i4)):
        mean_step(w[unsafe_offset=a.i0 + j], w[unsafe_offset=a.i1 + j], over, under)
    w[unsafe_offset=a.i2 + 2 * b] = over
    w[unsafe_offset=a.i2 + 2 * b + 1] = under


@always_inline
def ic_mean_rest(b: Int, a: InterpArgs, w: StPtr):
    """IC_MEAN_REST. At i2 + b the sum of `mean_rest` over block b; the mean at i3, the others as in IC_MEAN_PART."""
    var left = D64_ZERO
    for j in range(b * IP_RUN, min((b + 1) * IP_RUN, a.i4)):
        left = dadd(left, mean_rest(w[unsafe_offset=a.i0 + j], w[unsafe_offset=a.i1 + j], w[unsafe_offset=a.i3]))
    w[unsafe_offset=a.i2 + b] = left


@always_inline
def ic_wave(j: Int, a: InterpArgs, w: StPtr):
    """IC_WAVE. The cosine and the sine of place j at i1 + 2 j; the i4 places at i0 go once around, so the last has the first one's."""
    var wave = sx_sincos(w[unsafe_offset=a.i0 + (0 if j == a.i4 - 1 else j)])
    w[unsafe_offset=a.i1 + 2 * j] = wave[1]
    w[unsafe_offset=a.i1 + 2 * j + 1] = wave[0]


@always_inline
def ic_around(u: Int, a: InterpArgs, w: StPtr):
    """IC_AROUND. At i1 the first words of the i4 pairs at i0, i5 of them, the pairs read around, then as many second words."""
    var second = u // a.i5
    w[unsafe_offset=a.i1 + u] = w[unsafe_offset=a.i0 + 2 * ((u - second * a.i5) % a.i4) + second]


@always_inline
def ic_ball_grid(u: Int, a: InterpArgs, w: StPtr):
    """IC_BALL_GRID. Word (j, k) of the curves around a sphere, i5 a longitude, at i2 + u: k 1 .. i4 row k - 1 of the grid (i4, i6) at i0
    at longitude j, the first one again after the last; k 0 and i4 + 1 the poles' values, the words at i1; behind them the first
    derivatives along theta of the poles that have a gradient (i7: the first has one), whose A and B stand behind the values: A cos v
    + B sin v at the longitude (i3), less that for the second, which theta runs into."""
    var j = u // a.i5
    var k = u - j * a.i5
    var turn = j if j < a.i6 else j - a.i6
    if k >= 1 and k <= a.i4:
        w[unsafe_offset=a.i2 + u] = w[unsafe_offset=a.i0 + (k - 1) * a.i6 + turn]
    elif k <= a.i4 + 1:
        w[unsafe_offset=a.i2 + u] = w[unsafe_offset=a.i1 + (0 if k == 0 else 1)]
    else:
        var pole = 0 if k == a.i4 + 2 and a.i7 != 0 else 1
        var wave = sx_sincos(w[unsafe_offset=a.i3 + turn])
        var steep = dadd(dmul(w[unsafe_offset=a.i1 + 2 + 2 * pole], wave[1]), dmul(w[unsafe_offset=a.i1 + 3 + 2 * pole], wave[0]))
        w[unsafe_offset=a.i2 + u] = steep if pole == 0 else dneg(steep)


@always_inline
def ic_pole_mean(u: Int, a: InterpArgs, w: StPtr):
    """IC_POLE_MEAN. At i1 + u the sum of a block of IP_RUN of the grid's row nearest to a pole: the first i6 units the first row's of
    the grid (i4, i5) at i0, the others the last one's."""
    var pole = u // a.i6
    var row = a.i0 + (0 if pole == 0 else (a.i4 - 1) * a.i5)
    var b = u - pole * a.i6
    var sum = D64_ZERO
    for j in range(b * IP_RUN, min((b + 1) * IP_RUN, a.i5)):  # the block's longitudes
        sum = dadd(sum, w[unsafe_offset=row + j])
    w[unsafe_offset=a.i1 + u] = sum


@always_inline
def ic_pole_part(u: Int, a: InterpArgs, w: StPtr):
    """IC_POLE_PART. The same blocks' five sums at i1 + 5 u: of cos^2, cos sin, sin^2, and of what the row leaves of the pole's value
    (at i3) times cos and times sin; the longitudes at i2."""
    var pole = u // a.i6
    var row = a.i0 + (0 if pole == 0 else (a.i4 - 1) * a.i5)
    var b = u - pole * a.i6
    var cc = D64_ZERO
    var cs = D64_ZERO
    var ss = D64_ZERO
    var rc = D64_ZERO
    var rs = D64_ZERO
    for j in range(b * IP_RUN, min((b + 1) * IP_RUN, a.i5)):  # the block's longitudes
        var wave = sx_sincos(w[unsafe_offset=a.i2 + j])
        var rest = dsub(w[unsafe_offset=row + j], w[unsafe_offset=a.i3 + pole])
        cc = dadd(cc, dmul(wave[1], wave[1]))
        cs = dadd(cs, dmul(wave[1], wave[0]))
        ss = dadd(ss, dmul(wave[0], wave[0]))
        rc = dadd(rc, dmul(rest, wave[1]))
        rs = dadd(rs, dmul(rest, wave[0]))
    w[unsafe_offset=a.i1 + 5 * u] = cc
    w[unsafe_offset=a.i1 + 5 * u + 1] = cs
    w[unsafe_offset=a.i1 + 5 * u + 2] = ss
    w[unsafe_offset=a.i1 + 5 * u + 3] = rc
    w[unsafe_offset=a.i1 + 5 * u + 4] = rs


@always_inline
def ic_grid_point(u: Int, a: InterpArgs, w: StPtr):
    """IC_GRID_POINT. Point u of a grid, i4 a row: its place along the first axis (i0) at i2 + u, along the second (i1) at i3 + u."""
    var i = u // a.i4
    w[unsafe_offset=a.i2 + u] = w[unsafe_offset=a.i0 + i]
    w[unsafe_offset=a.i3 + u] = w[unsafe_offset=a.i1 + u - i * a.i4]


@always_inline
def ic_grid_miss(u: Int, a: InterpArgs, w: StPtr):
    """IC_GRID_MISS. Datum (i, j) of the grid i4 x i5, unit i i5 + j: (datum - surface)^2 at i3 + u. i0 the data, i1 and i2 the
    axes' tables (IC_BASIS'), i6 and i7 their degrees, i8 the coefficients, i9 how many along the second axis."""
    var i = u // a.i5
    var j = u - i * a.i5
    var over = w.unsafe_offset(a.i1).unsafe_offset(i * (a.i6 + 2))
    var across = w.unsafe_offset(a.i2).unsafe_offset(j * (a.i7 + 2))
    var c = w.unsafe_offset(a.i8).unsafe_offset(Int(over[unsafe_offset=0]) * a.i9).unsafe_offset(Int(across[unsafe_offset=0]))
    var value = D64_ZERO
    for e in range(a.i6 + 1):
        var row = D64_ZERO
        for f in range(a.i7 + 1):
            row = dadd(row, dmul(across[unsafe_offset=1 + f], c[unsafe_offset=e * a.i9 + f]))
        value = dadd(value, dmul(over[unsafe_offset=1 + e], row))
    var rest = dsub(w[unsafe_offset=a.i0 + u], value)
    w[unsafe_offset=a.i3 + u] = dmul(rest, rest)
