# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A spectral call's window on the host column (lane w778): signal/window_units.mojo's units over the host's cores, the
device kernels' bodies (signal/device/window_device.mojo). Once per call. No module state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dmul
from core.host_parallel import host_parallelize
from signal.design_words import DW
from signal.host.design_host import DESIGN_CHUNK, design_window_host
from signal.sig_body import SigPtr
from signal.window_units import (
    AxisAsk, WindowPtr, axis_unit, istft_norm, window_scale, window_word, wsum_runs, wsum_unit, wsum_words,
)


def _chunks(n: Int) -> Int:
    return (n + DESIGN_CHUNK - 1) // DESIGN_CHUNK


def window_points_host(rq: WindowPtr, n: Int, mut made: List[UInt64]) -> DW:
    """The n points: the caller's words, read in place, or the window by its code, written into `made` (the caller names
    `made` after its last read)."""
    if rq[].given_count != 0:
        return rq[].given.unsafe_origin_cast[MutAnyOrigin]()
    made = List[UInt64](length=n, fill=0)
    var win: DW = made.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    design_window_host(rq[].code, rq[].p0, rq[].p1, rq[].count, rq[].center_none != 0, n, rq[].sym, win)
    return win


def _sum_level[POINTS: Bool](n: Int, src: DW, dst: DW):
    """One level of the tree: the runs of `src`'s n points or pairs, one task each."""

    def task(r: Int) {imm n, imm src, imm dst}:
        wsum_unit[POINTS](r, n, src, dst)

    host_parallelize(task, wsum_runs(n), 32 * n)


def window_scale_host(rq: WindowPtr, n: Int, win: DW) -> D64:
    """The call's scale from the window's two sums."""
    var sums = List[UInt64](length=wsum_words(n), fill=0)
    var sp: DW = sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    _sum_level[True](n, win, sp)
    var runs = wsum_runs(n)
    var at = 0
    while runs > 1:  # the levels of the tree
        _sum_level[False](runs, sp.unsafe_offset(at), sp.unsafe_offset(at).unsafe_offset(2 * runs))
        at += 2 * runs
        runs = wsum_runs(runs)
    var scale = window_scale(rq[].scale, sp[unsafe_offset=at], sp[unsafe_offset=at + 1], rq[].fs)
    _ = len(sums)  # read and written through its address above
    return scale


def window_words_host(win: DW, n: Int, dst: SigPtr):
    """The window as the segment units read it: each word rounded once."""

    def task(c: Int) {imm win, imm dst, imm n}:
        for i in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, n)):  # the task's points
            dst.unsafe_store(i, window_word(win[unsafe_offset=i]))

    host_parallelize(task, _chunks(n), 8 * n)


def axes_host(rq: WindowPtr):
    """The request's axes into the caller's words (signal/window_units.mojo, THE AXES)."""
    _axis_host(rq[].axis0)
    _axis_host(rq[].axis1)


def _axis_host(ask: AxisAsk):
    var n = ask.count
    var at = ask.at
    var wrap = ask.wrap
    var period = ask.period
    var step = ask.step
    var first = ask.first
    var times = ask.times
    var over = ask.over
    var less = ask.less

    def task(c: Int) {imm at, imm n, imm wrap, imm period, imm step, imm first, imm times, imm over, imm less}:
        for i in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, n)):  # the task's points
            at[unsafe_offset=i] = axis_unit(i, wrap, period, step, first, times, over, less)

    host_parallelize(task, _chunks(n), 5 * n)


def istft_tables_host(rq: WindowPtr, nperseg: Int, nseg: Int, step: Int, crop: Int, n_out: Int, fac: SigPtr, norm: SigPtr):
    """istft's tables: the window times its scale (nperseg words), the overlap-add norm (n_out words, 1 where SciPy's
    NOLA test fails) and, in the request's `nola`, 1 when any position fails it."""
    var made = List[UInt64]()
    var win = window_points_host(rq, nperseg, made)
    var scale = window_scale_host(rq, nperseg, win)

    def factor_task(c: Int) {imm win, imm fac, imm nperseg, imm scale}:
        for i in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, nperseg)):  # the task's points
            fac.unsafe_store(i, window_word(dmul(win[unsafe_offset=i], scale)))

    host_parallelize(factor_task, _chunks(nperseg), 32 * nperseg)
    var chunks = _chunks(n_out)
    var failed = List[UInt64](length=max(chunks, 1), fill=0)
    var fp: DW = failed.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def norm_task(c: Int) {imm win, imm norm, imm fp, imm nperseg, imm nseg, imm step, imm crop, imm n_out}:
        for j in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, n_out)):  # the task's output positions
            var sum = istft_norm(j, win, nperseg, nseg, step, crop)
            if sum == D64_ZERO:
                fp[unsafe_offset=c] = 1
                sum = D64_ONE
            norm.unsafe_store(j, window_word(sum))

    host_parallelize(norm_task, chunks, 16 * n_out * (nperseg // max(step, 1) + 1))
    var flag = Int64(0)
    for c in range(chunks):  # small-loop(the tasks' flags)
        if failed[c] != 0:
            flag = 1
    rq[].nola = flag
    _ = len(made)  # read by the tasks above
