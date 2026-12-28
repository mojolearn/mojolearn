# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Slepian tapers on the host column (lane new-signal, 2026-12-06): signal/dpss.mojo's units across the host
cores, the device kernels' bodies (signal/device/dpss_device.mojo), so every word is the device's.

  the matrix         the design's T as two arrays (one word pair per point, across the cores)
  eigenvalues        one task per taper (bisection; independent)
  tapers             one task per taper (inverse iteration; independent)
  ratios             the lags (taper x lag) across the cores, then one task per taper (the ascending dot)
  norm               the max (one pass: exact in any order), the 'subsample' terms across the cores, the
                     correction (one ascending sum), the output words across the cores
The window design (get_window(('dpss', NW), M), signal/host/design_host.mojo) and the multitaper estimators call
this. No accelerator import. No module state."""
from core.host_parallel import host_parallelize
from core.d64_words import D64, D64_ONE
from signal.design_words import DW
from signal.dpss import (
    DPSS_NORM_L2, DPSS_NORM_SUBSAMPLE, DPSS_WS_PER_POINT, dpss_extended, dpss_cosw, dpss_de_unit, dpss_eig_unit,
    dpss_vec_unit,
    dpss_lag_unit, dpss_ratio_unit, dpss_max_unit, dpss_subsample_term, dpss_correction, dpss_out_unit,
)

#: words per host task of the word-parallel stages
comptime DPSS_CHUNK = 256
# THE STAGES' WORK (the third argument of each split, core/host_predict_threads.mojo's unit: one scalar operation).
# Counted from the units' bodies: on the host a D64 word's operation is the binary64 unit's (core/d64_words.mojo; the
# integer arithmetic is an Apple kernel's), so a cell's operations are counted one each, a division eight, a sine or a
# cosine 32. The tasks are fixed chunks or tapers whatever the count says, so it moves no word.


@always_inline
def _tasks(total: Int) -> Int:
    return max((total + DPSS_CHUNK - 1) // DPSS_CHUNK, 1)


def dpss_host(length: Int, nw: D64, kmax: Int, norm: Int, sym: Bool, want_ratios: Bool, dst: DW, ratios: DW):
    """scipy.signal.windows.dpss(length, NW, Kmax, sym, norm, return_ratios) into dst (kmax x length words, taper
    k at row k) and, with `want_ratios`, ratios (kmax words). The caller admitted the arguments (signal/
    spectral_admit.mojo `dpss_admit`); length <= 1 is SciPy's `_len_guards`: ones (and ratios 1)."""
    if length <= 1:
        for i in range(kmax * length):  # the ones
            dst[unsafe_offset=i] = D64_ONE
        if want_ratios:
            for k in range(kmax):  # the ratios of a one-point taper
                ratios[unsafe_offset=k] = D64_ONE
        return
    var m = dpss_extended(length, sym)
    var cosw = dpss_cosw(nw, m)
    # the design's T as two arrays (core/tridiag64.mojo's form), the points across the cores
    var dl = List[UInt64](length=m, fill=0)
    var el = List[UInt64](length=m, fill=0)
    var dp = DW(unsafe_from_address=Int(dl.unsafe_ptr()))
    var ep = DW(unsafe_from_address=Int(el.unsafe_ptr()))

    def de_task(c: Int) {imm dp, imm ep, imm m, imm cosw}:
        for t in range(c * DPSS_CHUNK, min((c + 1) * DPSS_CHUNK, m)):  # the task's points
            dpss_de_unit(t, m, cosw, dp, ep)

    host_parallelize(de_task, _tasks(m), 16 * m)
    var lam = List[UInt64](length=kmax, fill=0)
    var lp = DW(unsafe_from_address=Int(lam.unsafe_ptr()))

    def eig_task(k: Int) {imm lp, imm m, imm dp, imm ep}:
        lp[unsafe_offset=k] = dpss_eig_unit(k, m, dp, ep)

    host_parallelize(eig_task, kmax, 768 * kmax * m)  # about 60 halvings, each a Sturm pass of 13 a point
    var tap = List[UInt64](length=kmax * m, fill=0)
    var tp = DW(unsafe_from_address=Int(tap.unsafe_ptr()))
    var ws = List[UInt64](length=kmax * m * DPSS_WS_PER_POINT, fill=0)
    var wp = DW(unsafe_from_address=Int(ws.unsafe_ptr()))

    def vec_task(k: Int) {imm lp, imm m, imm dp, imm ep, imm tp, imm wp}:
        dpss_vec_unit(k, m, dp, ep, lp[unsafe_offset=k], wp.unsafe_offset(k * m * DPSS_WS_PER_POINT), tp)

    host_parallelize(vec_task, kmax, 128 * kmax * m)  # one elimination, three solves with their norms, the sign
    if want_ratios:
        var lags = List[UInt64](length=kmax * m, fill=0)
        var gp = DW(unsafe_from_address=Int(lags.unsafe_ptr()))
        var total = kmax * m

        def lag_task(c: Int) {imm gp, imm tp, imm m, imm total}:
            for e in range(c * DPSS_CHUNK, min((c + 1) * DPSS_CHUNK, total)):  # the task's (taper, lag) words
                var k = e // m
                gp[unsafe_offset=e] = dpss_lag_unit(k, e - k * m, m, tp)

        host_parallelize(lag_task, _tasks(total), total * m)  # m / 2 terms a lag on average, two operations each

        def ratio_task(k: Int) {imm gp, imm ratios, imm m, imm nw}:
            ratios[unsafe_offset=k] = dpss_ratio_unit(k, m, nw, gp)

        host_parallelize(ratio_task, kmax, 48 * kmax * m)
        _ = len(lags)
    var gmax = D64_ONE
    var corr = D64_ONE
    if norm != DPSS_NORM_L2:
        gmax = dpss_max_unit(tp, kmax, m)
        var nterm = m // 2 + 1
        var terms = List[UInt64](length=nterm, fill=0)
        var sp = DW(unsafe_from_address=Int(terms.unsafe_ptr()))
        if norm == DPSS_NORM_SUBSAMPLE and m % 2 == 0:

            def term_task(k: Int) {imm sp, imm tp, imm m, imm gmax}:
                sp[unsafe_offset=k] = dpss_subsample_term(k, m, tp, gmax)

            host_parallelize(term_task, nterm, 64 * nterm * m)  # a term is a sum over the taper's m points
        corr = dpss_correction(norm, m, nw, sp)
        _ = len(terms)
    var words = kmax * length

    def out_task(c: Int) {imm dst, imm tp, imm length, imm m, imm norm, imm gmax, imm corr, imm words}:
        for e in range(c * DPSS_CHUNK, min((c + 1) * DPSS_CHUNK, words)):  # the task's output words
            dst[unsafe_offset=e] = dpss_out_unit(e, length, m, tp, norm, gmax, corr)

    host_parallelize(out_task, _tasks(words), 16 * words)
    _ = len(lam)  # read by the tasks above
    _ = len(tap)
    _ = len(ws)
    _ = len(dl)  # the design's T, read by the eigenvalue and taper tasks above
    _ = len(el)
