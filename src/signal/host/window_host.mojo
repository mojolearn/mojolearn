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
    WQ_CENTER_NONE, WQ_CODE, WQ_COUNT, WQ_FS, WQ_NOLA, WQ_P0, WQ_P1, WQ_SCALE, WQ_SYM, istft_norm, window_scale,
    window_word, wsum_runs, wsum_unit, wsum_words,
)

comptime WindowRequest = MutPointer[Int64, MutUntrackedOrigin]


def _chunks(n: Int) -> Int:
    return (n + DESIGN_CHUNK - 1) // DESIGN_CHUNK


def window_points_host(rq: WindowRequest, given: Int, n: Int, mut made: List[UInt64]) -> DW:
    """The n points: the caller's words at `given`, read in place, or the window by its code, written into `made` (the
    caller names `made` after its last read)."""
    if given != 0:
        return DW(unsafe_from_address=given)
    made = List[UInt64](length=n, fill=0)
    var win: DW = made.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    design_window_host(Int(rq[WQ_CODE]), UInt64(Int(rq[WQ_P0])), UInt64(Int(rq[WQ_P1])), Int(rq[WQ_COUNT]),
                       rq[WQ_CENTER_NONE] != 0, n, rq[WQ_SYM] != 0, win)
    return win


def _sum_level[POINTS: Bool](n: Int, src: DW, dst: DW):
    """One level of the tree: the runs of `src`'s n points or pairs, one task each."""

    def task(r: Int) {imm n, imm src, imm dst}:
        wsum_unit[POINTS](r, n, src, dst)

    host_parallelize(task, wsum_runs(n))


def window_scale_host(rq: WindowRequest, n: Int, win: DW) -> D64:
    """The call's scale from the window's two sums."""
    var sums = List[UInt64](length=wsum_words(n), fill=0)
    var sp: DW = sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    _sum_level[True](n, win, sp)
    var runs = wsum_runs(n)
    var at = 0
    while runs > 1:  # the levels of the tree
        _sum_level[False](runs, sp + at, sp + at + 2 * runs)
        at += 2 * runs
        runs = wsum_runs(runs)
    var scale = window_scale(Int(rq[WQ_SCALE]), sp[at], sp[at + 1], UInt64(Int(rq[WQ_FS])))
    _ = len(sums)  # read and written through its address above
    return scale


def window_words_host(win: DW, n: Int, dst: SigPtr):
    """The window as the segment units read it: each word rounded once."""

    def task(c: Int) {imm win, imm dst, imm n}:
        for i in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, n)):  # the task's points
            dst.unsafe_store(i, window_word(win[i]))

    host_parallelize(task, _chunks(n))


def istft_tables_host(rq: WindowRequest, given: Int, nperseg: Int, nseg: Int, step: Int, crop: Int, n_out: Int,
                      fac: SigPtr, norm: SigPtr):
    """istft's tables: the window times its scale (nperseg words), the overlap-add norm (n_out words, 1 where SciPy's
    NOLA test fails) and, at the request's WQ_NOLA address, 1 when any position fails it."""
    var made = List[UInt64]()
    var win = window_points_host(rq, given, nperseg, made)
    var scale = window_scale_host(rq, nperseg, win)

    def factor_task(c: Int) {imm win, imm fac, imm nperseg, imm scale}:
        for i in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, nperseg)):  # the task's points
            fac.unsafe_store(i, window_word(dmul(win[i], scale)))

    host_parallelize(factor_task, _chunks(nperseg))
    var chunks = _chunks(n_out)
    var failed = List[UInt64](length=max(chunks, 1), fill=0)
    var fp: DW = failed.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def norm_task(c: Int) {imm win, imm norm, imm fp, imm nperseg, imm nseg, imm step, imm crop, imm n_out}:
        for j in range(c * DESIGN_CHUNK, min((c + 1) * DESIGN_CHUNK, n_out)):  # the task's output positions
            var sum = istft_norm(j, win, nperseg, nseg, step, crop)
            if sum == D64_ZERO:
                fp[c] = 1
                sum = D64_ONE
            norm.unsafe_store(j, window_word(sum))

    host_parallelize(norm_task, chunks)
    var flag = Int64(0)
    for c in range(chunks):  # small-loop(the tasks' flags)
        if failed[c] != 0:
            flag = 1
    var nola = WindowRequest(unsafe_from_address=Int(rq[WQ_NOLA]))
    nola[0] = flag
    _ = len(made)  # read by the tasks above
