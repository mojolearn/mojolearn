# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The executor bodies of GARCH simulation (audit-new-finance, 2026-12-06), the x_sequence glue operation
XS_GARCH_SIMULATE, and of the mean's forecast, XS_GARCH_MEAN (core/xseq_entry_table.mojo), over any executor (the host
image: elements across the host's cores; the device image: one thread per path, one a series). The element bodies and
the conventions are sequence/garch_sim.mojo's and sequence/garch_mean.mojo's.

XS_GARCH_SIMULATE
  addrs = [params (B, width) float32, y (B, n) float32 (FORECAST; 0 otherwise), sigma (B, n) float32 (FORECAST: the
           fit's conditional volatility; 0 otherwise), values out (B S, L) float32, second out (B S, L) float32
           (SIMULATE: volatility; FORECAST: variance; 0: not asked, a FORECAST's values too), mean variance out
           (B, L) float32 (FORECAST; 0 otherwise)]
  ip    = [B, S, L, p, o, q, burn (SIMULATE) / n (FORECAST), mode, dist, seed_lo32, seed_hi32]
  the general form (sequence/garch_spec.mojo) also:
  addrs   [.., regressors float32: (burn + L, kx) (SIMULATE) or (n, kx) (FORECAST); 0 without them]
  ip      [.., the power's float32 bits, hold_back, nl, kx, lo[nl], hi[nl]], dist GSIM_BOOTSTRAP + the fit's density
          for a forecast from the fitted residuals

One upload of each input, one launch over the B S paths (plus, in FORECAST, one launch over the B L (series, step)
means), one download of each output. Returns B S.

XS_GARCH_MEAN
  addrs = [y (B, n) float32, params (B, width) float32, residual variances (B, h) float32, the regressors of the
           forecast's steps (h, kx) float32 (0 without them), mean out (B, h) float32, variance out (B, h) float32; 0 for
           an output that is not asked]
  ip    = [B, n, h, nl, kx, width, lo[nl], hi[nl]]
Returns B.

XS_GARCH_SCALE (arch's `rescale=True`: sequence/garch_mean.mojo `op_garch_scale`)
  addrs = [y (B, n) float32, the mean's regressors (n, kx) float32 (0 without them), scales out (B) float32, scaled
           series out (B, n) float32]
  ip    = [B, n, constant mean, hold_back, nl, kx, lo[nl], hi[nl]]
Returns B.
"""
from std.memory import bitcast

from sequence.exec_trait import Exec
from sequence.ops import Args
from sequence.ops_impl import fptr, fptr_of, ival
from sequence.garch_sim import (
    OP_GARCH_SIM, OP_GARCH_SIM_LAW, OP_GARCH_SIM_MEAN, GSIM_BOOTSTRAP, GSIM_MODE_SIMULATE, GSIM_MODE_FORECAST,
    GSIM_MAX_LAG,
)
from sequence.garch import garch_general_words
from sequence.garch_mean import GARCH_SCALE_COEFS
from sequence.garch_spec import OP_GARCH_MEAN, OP_GARCH_SCALE, GarchWindows
from sequence.garch_words import GARCH_DIST_COUNT, GARCH_DIST_T, garch_dist_shapes

#: the words of the plain form, and the general form's before its lag windows
comptime GSIM_WORDS = 11
comptime GSIM_WORDS_GENERAL = 15


@always_inline
def _i32_word(v: Int) -> Int:
    """The low 32 bits of v as a signed 32-bit value."""
    var w = v & 0xFFFFFFFF
    return w - 4294967296 if w >= 2147483648 else w


def garch_sim_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    var general = len(ip) >= GSIM_WORDS_GENERAL
    if len(addrs) != (7 if general else 6) or (not general and len(ip) != GSIM_WORDS):
        raise Error("garch_simulate: requires 6 addresses and 11 integer parameters, or 7 and at least 15")
    var B = ival(ip, 0)
    var S = ival(ip, 1)
    var L = ival(ip, 2)
    var p = ival(ip, 3)
    var o = ival(ip, 4)
    var q = ival(ip, 5)
    var extra = ival(ip, 6)
    var mode = ival(ip, 7)
    var dist = ival(ip, 8)
    if mode != GSIM_MODE_SIMULATE and mode != GSIM_MODE_FORECAST:
        raise Error("garch_simulate: unknown mode " + String(mode))
    var bootstrap = general and mode == GSIM_MODE_FORECAST and dist >= GSIM_BOOTSTRAP
    if bootstrap:
        dist -= GSIM_BOOTSTRAP
    if dist < 0 or dist >= (GARCH_DIST_COUNT if general else GARCH_DIST_T + 1):
        raise Error("garch_simulate: unknown innovation distribution " + String(dist) + " (0 normal, 1 Student-t; in the "
                    + "general form 2 skewed t, 3 generalized error)")
    var m = max(p, max(o, q))
    if B < 1 or S < 1 or L < 1 or p < 0 or o < 0 or q < 0 or p + o + q < 1 or m >= GSIM_MAX_LAG:
        raise Error("garch_simulate: B, simulations and the length >= 1, p + o + q >= 1 and every order below "
                    + String(GSIM_MAX_LAG))
    if mode == GSIM_MODE_SIMULATE and extra < 0:
        raise Error("garch_simulate: burn must be >= 0")
    if mode == GSIM_MODE_FORECAST and extra < m:
        raise Error("garch_simulate: the fitted series is shorter than the model's longest lag")
    var a = Args()
    var nl = 0
    var kx = 0
    var longest = 0
    # the general form's lag windows, kept until the last wait (their upload reads them)
    var table = List[Float32]()
    var steps = extra + L if mode == GSIM_MODE_SIMULATE else extra
    if general:
        a.f0 = bitcast[DType.float32](UInt32(ival(ip, 11) & 0xFFFFFFFF))
        var hold = ival(ip, 12)
        nl = ival(ip, 13)
        kx = ival(ip, 14)
        var windows = GarchWindows(ip, GSIM_WORDS_GENERAL, nl, hold if mode == GSIM_MODE_FORECAST else 1 << 24)
        longest = windows.longest
        table = windows.words.copy()
        if hold < 0 or kx < 0 or not (a.f0 > Float32(0.0)):
            raise Error("garch_simulate: the general form's words do not fit each other")
        if mode == GSIM_MODE_FORECAST and extra - hold < max(m, 1):
            raise Error("garch_simulate: the fitted series is shorter than the model's longest lag")
        a.p7 = ex.alloc(len(table))
        ex.upload(a.p7, fptr_of(table), len(table))
        a.p8 = ex.alloc(max(steps * kx, 1))
        if kx > 0:
            ex.upload(a.p8, fptr(addrs[6], "regressors"), steps * kx)
        a.f1 = Float32(nl)
        a.f2 = Float32(kx)
        a.f3 = Float32(hold)
        a.f4 = Float32(longest)
    var width = 1 + nl + kx + 1 + p + o + q + garch_dist_shapes(dist)
    var paths = B * S
    var P = ex.alloc_unfilled(B * width)
    ex.take(P, fptr(addrs[0], "params"), B * width)
    var Y = ex.alloc(B * extra if mode == GSIM_MODE_FORECAST else 1)
    var Sg = ex.alloc(B * extra if mode == GSIM_MODE_FORECAST else 1)
    if mode == GSIM_MODE_FORECAST:
        ex.take(Y, fptr(addrs[1], "y"), B * extra)
        ex.take(Sg, fptr(addrs[2], "sigma"), B * extra)
    var V = ex.alloc(paths * L)
    var W = ex.alloc(paths * L)
    var R = ex.alloc(paths * (3 * GSIM_MAX_LAG + longest))
    var M = ex.alloc(B * L if mode == GSIM_MODE_FORECAST else 1)
    a.p0 = P
    a.p1 = Y
    a.p2 = Sg
    a.p3 = V
    a.p4 = W
    a.p5 = R
    a.p6 = M
    a.i0 = B
    a.i1 = S
    a.i2 = L
    a.i3 = p
    a.i4 = o
    a.i5 = q
    a.i6 = extra
    a.i7 = mode
    a.i8 = dist
    a.i9 = width
    # the seed's two 32-bit halves as SIGNED 32-bit words (the device executor packs every integer word as Int32
    # and refuses one outside its range); sequence/garch_sim.mojo `gsim_seed` reads them back bit for bit
    a.i10 = _i32_word(ival(ip, 9))
    a.i11 = _i32_word(ival(ip, 10))
    # the B S paths are independent: one launch, one element each (host: across the cores; device: one thread each)
    if general:
        var law = GSIM_BOOTSTRAP if bootstrap else dist
        comptime for LAW in range(GSIM_BOOTSTRAP + 1):
            if law == LAW:
                ex.launch[OP_GARCH_SIM_LAW + LAW](a, paths)
    else:
        ex.launch[OP_GARCH_SIM](a, paths)
    if mode == GSIM_MODE_FORECAST:
        # every (series, step) mean over its paths: one element each, the paths folded ascending
        ex.launch[OP_GARCH_SIM_MEAN](a, B * L)
    # every copy behind the one wait. A forecast whose caller reads its mean alone names no paths' buffers (0), nor a
    # simulation whose caller asks no volatility the second: those stay in the executor's memory (lane w1180: B S L words
    # of each came to the host and were dropped there)
    if mode == GSIM_MODE_SIMULATE or addrs[3] != 0:
        ex.give(fptr(addrs[3], "values"), V, paths * L)
    if addrs[4] != 0:
        ex.give(fptr(addrs[4], "volatility or variance"), W, paths * L)
    if mode == GSIM_MODE_FORECAST:
        ex.give(fptr(addrs[5], "mean variance"), M, B * L)
    ex.sync()
    _ = len(table)
    return paths


def garch_scale_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """XS_GARCH_SCALE (module note): one upload an input, one launch over the series, one download an output."""
    if len(addrs) != 4 or len(ip) < 6:
        raise Error("garch_scale: requires 4 addresses and at least 6 integer parameters")
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    var hold = ival(ip, 3)
    var nl = ival(ip, 4)
    var kx = ival(ip, 5)
    var kr = nl + kx
    if B < 1 or kx < 0 or hold < 0 or n - hold < 1 or kr >= GARCH_SCALE_COEFS:
        raise Error("garch_scale: the counts do not fit each other")
    var windows = GarchWindows(ip, 6, nl, hold)
    var stride = GARCH_SCALE_COEFS + (n - hold) + garch_general_words(kr, n - hold)
    var a = Args()
    a.p0 = ex.alloc_unfilled(B * n)
    ex.take(a.p0, fptr(addrs[0], "y"), B * n)
    a.p1 = ex.alloc(B)
    a.p3 = ex.alloc(B * n)
    a.p5 = ex.alloc(B * stride)
    a.p8 = ex.alloc(len(windows.words))
    ex.upload(a.p8, fptr_of(windows.words), len(windows.words))
    a.p9 = ex.alloc(max(n * kx, 1))
    if kx > 0:
        ex.upload(a.p9, fptr(addrs[1], "regressors"), n * kx)
    a.i0 = n
    a.i5 = ival(ip, 2)
    a.i6 = stride
    a.f3 = Float32(hold)
    a.f4 = Float32(nl)
    a.f5 = Float32(kx)
    ex.launch[OP_GARCH_SCALE](a, B)
    ex.download_async(fptr(addrs[2], "scales"), a.p1, B)
    ex.give(fptr(addrs[3], "scaled series"), a.p3, B * n)
    ex.sync()
    _ = len(windows.words)  # read by the upload through its address
    return B


def garch_mean_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """XS_GARCH_MEAN (module note): one upload an input, one launch over the series, one download an output."""
    if len(addrs) != 6 or len(ip) < 6:
        raise Error("garch_mean: requires 6 addresses and at least 6 integer parameters")
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    var h = ival(ip, 2)
    var nl = ival(ip, 3)
    var kx = ival(ip, 4)
    var width = ival(ip, 5)
    if B < 1 or h < 1 or kx < 0 or width < 1 + nl + kx:
        raise Error("garch_mean: the counts do not fit each other")
    var windows = GarchWindows(ip, 6, nl, n)
    var stride = 2 * windows.longest + 2 * h
    var a = Args()
    a.p0 = ex.alloc_unfilled(B * n)
    ex.take(a.p0, fptr(addrs[0], "y"), B * n)
    a.p1 = ex.alloc_unfilled(B * width)
    ex.take(a.p1, fptr(addrs[1], "params"), B * width)
    a.p2 = ex.alloc(B * h)
    ex.take(a.p2, fptr(addrs[2], "residual variances"), B * h)
    a.p3 = ex.alloc(B * h)
    a.p4 = ex.alloc(B * h)
    a.p5 = ex.alloc(B * stride)
    a.p8 = ex.alloc(len(windows.words))
    ex.upload(a.p8, fptr_of(windows.words), len(windows.words))
    a.p9 = ex.alloc(max(h * kx, 1))
    if kx > 0:
        ex.upload(a.p9, fptr(addrs[3], "future regressors"), h * kx)
    a.i0 = n
    a.i1 = h
    a.i2 = nl
    a.i3 = kx
    a.i4 = width
    a.i5 = stride
    a.i6 = windows.longest
    ex.launch[OP_GARCH_MEAN](a, B)
    if addrs[4] != 0:
        ex.give(fptr(addrs[4], "mean"), a.p3, B * h)
    if addrs[5] != 0:
        ex.give(fptr(addrs[5], "variance"), a.p4, B * h)
    ex.sync()
    _ = len(windows.words)  # read by the upload through its address
    return B
