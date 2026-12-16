# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The executor body of GARCH simulation (audit-new-finance, 2026-12-06): the x_sequence glue operation
XS_GARCH_SIMULATE (core/xseq_entry_table.mojo) over any executor (the host image: elements across the host's cores;
the device image: one thread per path). The element bodies and the conventions are sequence/garch_sim.mojo's.

  addrs = [params (B, width) float32, y (B, n) float32 (FORECAST; 0 otherwise), sigma (B, n) float32 (FORECAST: the
           fit's conditional volatility; 0 otherwise), values out (B S, L) float32, second out (B S, L) float32
           (SIMULATE: volatility; FORECAST: variance), mean variance out (B, L) float32 (FORECAST; 0 otherwise)]
  ip    = [B, S, L, p, o, q, burn (SIMULATE) / n (FORECAST), mode, dist, seed_lo32, seed_hi32]

One upload of each input, one launch over the B S paths (plus, in FORECAST, one launch over the B L (series, step)
means), one download of each output. Returns B S.
"""
from sequence.exec_trait import Exec
from sequence.ops import Args
from sequence.ops_impl import fptr, ival
from sequence.garch_sim import (
    OP_GARCH_SIM, OP_GARCH_SIM_MEAN, GSIM_MODE_SIMULATE, GSIM_MODE_FORECAST, GSIM_MAX_LAG,
)
from sequence.garch_words import GARCH_DIST_NORMAL, GARCH_DIST_T


@always_inline
def _i32_word(v: Int) -> Int:
    """The low 32 bits of v as a signed 32-bit value."""
    var w = v & 0xFFFFFFFF
    return w - 4294967296 if w >= 2147483648 else w


def garch_sim_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    if len(addrs) != 6 or len(ip) != 11:
        raise Error("garch_simulate: requires 6 addresses and 11 integer parameters")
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
    if dist != GARCH_DIST_NORMAL and dist != GARCH_DIST_T:
        raise Error("garch_simulate: unknown innovation distribution " + String(dist) + " (0 normal, 1 Student-t)")
    var m = max(p, max(o, q))
    if B < 1 or S < 1 or L < 1 or p < 0 or o < 0 or q < 0 or p + o + q < 1 or m >= GSIM_MAX_LAG:
        raise Error("garch_simulate: B, simulations and the length >= 1, p + o + q >= 1 and every order below "
                    + String(GSIM_MAX_LAG))
    if mode == GSIM_MODE_SIMULATE and extra < 0:
        raise Error("garch_simulate: burn must be >= 0")
    if mode == GSIM_MODE_FORECAST and extra < m:
        raise Error("garch_simulate: the fitted series is shorter than the model's longest lag")
    var width = 1 + 1 + p + o + q + (1 if dist == GARCH_DIST_T else 0)
    var paths = B * S
    var P = ex.alloc(B * width)
    ex.upload(P, fptr(addrs[0], "params"), B * width)
    var Y = ex.alloc(B * extra if mode == GSIM_MODE_FORECAST else 1)
    var Sg = ex.alloc(B * extra if mode == GSIM_MODE_FORECAST else 1)
    if mode == GSIM_MODE_FORECAST:
        ex.upload(Y, fptr(addrs[1], "y"), B * extra)
        ex.upload(Sg, fptr(addrs[2], "sigma"), B * extra)
    var V = ex.alloc(paths * L)
    var W = ex.alloc(paths * L)
    var R = ex.alloc(paths * 3 * GSIM_MAX_LAG)
    var M = ex.alloc(B * L if mode == GSIM_MODE_FORECAST else 1)
    var a = Args()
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
    ex.launch[OP_GARCH_SIM](a, paths)
    if mode == GSIM_MODE_FORECAST:
        # every (series, step) mean over its paths: one element each, the paths folded ascending
        ex.launch[OP_GARCH_SIM_MEAN](a, B * L)
    ex.sync()
    ex.download(fptr(addrs[3], "values"), V, paths * L)
    ex.download(fptr(addrs[4], "volatility or variance"), W, paths * L)
    if mode == GSIM_MODE_FORECAST:
        ex.download(fptr(addrs[5], "mean variance"), M, B * L)
    return paths
