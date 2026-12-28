# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BOOTSTRAP FALSE-ALARM PROBABILITY of a Lomb-Scargle peak (astropy.timeseries `fap_bootstrap`): the fraction of
resampled series whose own highest peak is at least the power asked about. The units, over float64 words, that the host
cores (signal/host/ls_bootstrap_host.mojo) and every device (signal/device/ls_bootstrap_device.mojo) run.

A replicate keeps the times and draws n observations (y and its uncertainty together) with replacement; draw (r, i) is a
function of the seed and its place alone (core/resample_index_map.mojo), so the answer does not depend on how the work is
split. Its periodogram is that of signal/lombscargle.mojo with floating_mean=True, on astropy's `autofrequency` grid:
df = 1 / (5 T), T the times' span, from df / 2, 1 + round((fmax - df / 2) / df) frequencies.

THE STAGES. cos and sin of a frequency and a time are the same for every replicate: a table holds them for a block of
frequencies (`lsb_table_unit`, a unit an entry), and a unit a (replicate, frequency) folds six sums over the
observations from it (`lsb_power_unit`), without a transcendental but the last logarithm. `lsb_row_unit` draws a
replicate; `lsb_peak_unit` folds a replicate's block of powers into its highest; `lsb_count_unit` counts the replicates
below a power. The blocks bound the memory and the work of one launch; they do not enter the answer."""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dadd, dsub, dmul, ddiv, dlog, dlt, dgt, disnan, dneg, dfrom_int, dw, dv,
)
from core.d64_math import dsinpi, dcospi
from core.resample_index_map import draw_row_index, resample_key
from signal.design_words import DW
from signal.lombscargle import LS_NORM_FAP_LOG, LS_NORM_FAP_MODEL, LS_NORM_FAP_PSD, LS_EPSNEG, ls_rotation

#: the most words of a table or of a block's rows, and the most observations one launch folds
comptime _BLOCK_WORDS = 1 << 22
comptime _BLOCK_WORK = 1 << 28
#: a replicate's scalars: sum w y, sum w y^2 - that squared, the raw weights' sum
comptime LSB_SCAL = 3
comptime _KIND = 0x6C735F626F6F74  # "ls_boot": this resample's own stream of a seed


struct LsBootPlan(ImplicitlyCopyable, Movable):
    """The grid and the blocks of one call."""
    var n: Int
    var nf: Int
    var boots: Int
    var key: UInt64
    var start: D64
    var df: D64
    var tmin: D64
    var many: Int   # the replicates of a block
    var wide: Int   # and its frequencies

    def __init__(out self, n: Int, fmax: Float64, tmin: Float64, tmax: Float64, boots: Int, seed: Int) raises:
        """`fmax` in cycles."""
        var span = tmax - tmin
        if not (span > 0.0):
            raise Error("ValueError: lombscargle_false_alarm_probability: method='bootstrap' needs observations at more than one time")
        var df = 1.0 / span / 5.0
        var start = 0.5 * df
        var steps = (fmax - start) / df
        if not (steps < 2147483000.0):
            raise Error("ValueError: lombscargle_false_alarm_probability: method='bootstrap' would search " + String(steps)
                        + " frequencies up to fmax; the most is 2147483000")
        var whole = Int(steps) if steps > 0.0 else 0
        var part = steps - Float64(whole)
        if part > 0.5 or (part == 0.5 and whole % 2 == 1):  # numpy's round: a half to the even number
            whole += 1
        self.n = n
        self.nf = 1 + whole
        self.boots = boots
        self.key = resample_key(UInt64(seed), UInt64(_KIND))
        self.start = dw(start)
        self.df = dw(df)
        self.tmin = dw(tmin)
        self.many = min(boots, max(1, _BLOCK_WORDS // n))
        self.wide = min(self.nf, max(1, min(_BLOCK_WORDS // n, _BLOCK_WORK // (n * self.many))))


@always_inline
def lsb_table_unit(t: Int, first: Int, x: DW, n: Int, start: D64, df: D64, tmin: D64, table: DW):
    """t = f n + i: cos and sin of observation i's phase at frequency first + f."""
    var f = t // n
    var freq = dadd(start, dmul(df, dfrom_int(first + f)))
    var u = dmul(dmul(D64_TWO, freq), dsub(x[unsafe_offset=t - f * n], tmin))
    table[unsafe_offset=2 * t] = dcospi(u)
    table[unsafe_offset=2 * t + 1] = dsinpi(u)


def lsb_row_unit(t: Int, first: Int, key: UInt64, y: DW, dy: DW, has_dy: Bool, n: Int, rows: DW, scal: DW):
    """Replicate first + t: its weights (sum 1) at rows[2 n t ..], w (y - mean) behind them, and its LSB_SCAL scalars."""
    var w = rows.unsafe_offset(2 * n * t)
    var wy = w.unsafe_offset(n)
    var sw = D64_ZERO
    var sy = D64_ZERO
    for i in range(n):  # the replicate's observations, ascending
        var k = Int(draw_row_index(key, first + t, i, Int32(n)))
        var weight = D64_ONE
        if has_dy:
            weight = ddiv(D64_ONE, dmul(dy[unsafe_offset=k], dy[unsafe_offset=k]))
        w[unsafe_offset=i] = weight
        wy[unsafe_offset=i] = y[unsafe_offset=k]
        sw = dadd(sw, weight)
        sy = dadd(sy, dmul(weight, y[unsafe_offset=k]))
    var mean = ddiv(sy, sw)
    var big_y = D64_ZERO
    var yy = D64_ZERO
    for i in range(n):
        var wi = ddiv(w[unsafe_offset=i], sw)
        var yi = dsub(wy[unsafe_offset=i], mean)
        var wyi = dmul(wi, yi)
        w[unsafe_offset=i] = wi
        wy[unsafe_offset=i] = wyi
        big_y = dadd(big_y, wyi)
        yy = dadd(yy, dmul(wyi, yi))
    scal[unsafe_offset=LSB_SCAL * t] = big_y
    scal[unsafe_offset=LSB_SCAL * t + 1] = dsub(yy, dmul(big_y, big_y))
    scal[unsafe_offset=LSB_SCAL * t + 2] = sw


def lsb_power_unit(t: Int, wide: Int, n: Int, norm: Int, table: DW, rows: DW, scal: DW, power: DW):
    """t = r wide + f: the power of the block's replicate r at its frequency f, in the normalization asked for."""
    var r = t // wide
    var cs_at = table.unsafe_offset(2 * n * (t - r * wide))
    var w = rows.unsafe_offset(2 * n * r)
    var wy = w.unsafe_offset(n)
    var c1 = D64_ZERO
    var s1 = D64_ZERO
    var cc = D64_ZERO
    var cs = D64_ZERO
    var yc = D64_ZERO
    var ys = D64_ZERO
    for i in range(n):  # the observations, ascending
        var c = cs_at[unsafe_offset=2 * i]
        var s = cs_at[unsafe_offset=2 * i + 1]
        var wc = dmul(w[unsafe_offset=i], c)
        c1 = dadd(c1, wc)
        s1 = dadd(s1, dmul(w[unsafe_offset=i], s))
        cc = dadd(cc, dmul(wc, c))
        cs = dadd(cs, dmul(wc, s))
        yc = dadd(yc, dmul(wy[unsafe_offset=i], c))
        ys = dadd(ys, dmul(wy[unsafe_offset=i], s))
    var big_y = scal[unsafe_offset=LSB_SCAL * r]
    var yy = scal[unsafe_offset=LSB_SCAL * r + 1]
    var ss = dsub(dsub(D64_ONE, cc), dmul(s1, s1))
    cc = dsub(cc, dmul(c1, c1))
    cs = dsub(cs, dmul(c1, s1))
    yc = dsub(yc, dmul(big_y, c1))
    ys = dsub(ys, dmul(big_y, s1))
    # turned by tau, where the cosine's and the sine's sums part (signal/lombscargle.mojo `ls_fit`)
    var turn = ls_rotation(cc, ss, cs)
    var ct = turn[0]
    var st = turn[1]
    var cross = dmul(dmul(D64_TWO, cs), dmul(ct, st))
    var cc2 = dadd(dadd(dmul(cc, dmul(ct, ct)), cross), dmul(ss, dmul(st, st)))
    var ss2 = dadd(dsub(dmul(cc, dmul(st, st)), cross), dmul(ss, dmul(ct, ct)))
    if dlt(cc2, LS_EPSNEG):
        cc2 = LS_EPSNEG
    if dlt(ss2, LS_EPSNEG):
        ss2 = LS_EPSNEG
    var yc2 = dadd(dmul(yc, ct), dmul(ys, st))
    var ys2 = dsub(dmul(ys, ct), dmul(yc, st))
    var z = dadd(ddiv(dmul(yc2, yc2), cc2), ddiv(dmul(ys2, ys2), ss2))
    if norm == LS_NORM_FAP_PSD:
        z = dmul(z, dmul(D64_HALF, scal[unsafe_offset=LSB_SCAL * r + 2]))
    else:
        z = ddiv(z, yy)
        if norm == LS_NORM_FAP_MODEL:
            z = ddiv(z, dsub(D64_ONE, z))
        elif norm == LS_NORM_FAP_LOG:
            z = dneg(dlog(dsub(D64_ONE, z)))
    power[unsafe_offset=t] = z


def lsb_peak_unit(r: Int, first: Int, begins: Bool, wide: Int, power: DW, peak: DW):
    """The highest power so far of replicate first + r (a NaN stays, as numpy's max)."""
    var top = power[unsafe_offset=r * wide] if begins else peak[unsafe_offset=first + r]
    for f in range(wide):
        var z = power[unsafe_offset=r * wide + f]
        if dgt(z, top) or disnan(z):
            top = z
        if disnan(top):
            break
    peak[unsafe_offset=first + r] = top


def lsb_count_unit(i: Int, asked: DW, peak: DW, boots: Int, dst: DW):
    """1 less the fraction of the replicates' peaks below power i (a NaN peak is above every number, as numpy sorts it)."""
    var below = 0
    for r in range(boots):
        if dlt(peak[unsafe_offset=r], asked[unsafe_offset=i]):
            below += 1
    if disnan(asked[unsafe_offset=i]):  # (numpy's searchsorted places a NaN behind the numbers)
        below = 0
        for r in range(boots):
            if not disnan(peak[unsafe_offset=r]):
                below += 1
    dst[unsafe_offset=i] = dsub(D64_ONE, ddiv(dfrom_int(below), dfrom_int(boots)))
