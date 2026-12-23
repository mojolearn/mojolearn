# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST TWIN of optimize/lsq_device.mojo (lane w749b, 2026-12-23): the data-sized passes of least_squares and
curve_fit in a CPU library, one host task a range of data points. The cells are optimize/lsq_cells.mojo's, called in
the device kernels' order, and the factorization is `host_qr_factor` (x_decomp/pca_full_oracle.mojo), whose answer is
the device `qr_factor`'s bit for bit: a CPU library and a GPU library write the same words.

  lsq_host_sum    the terms of the cost at a trial point, then THE SUM's levels (lsq_cells.mojo) down to at most
                  LSQ_SUM_BLOCK words: the device's `lsq_device_sum`.
  lsq_host_rows   [J | r] at a point, row major, or R of its QR for a problem of more points than unknowns: the
                  device's `lsq_device_rows`.
  lsq_sum_finish  the last words of THE SUM added ascending (both columns call it on the words that came home).

The points are independent: a task's range decides which task computes a point, never what it computes. Each task
has its own scratch slice (`lsq_point_scratch` words). No Python, no state.
"""
from std.math import ceildiv
from checks.numerics import _nd_add
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.lsq_cells import (
    LSQ_SUM_BLOCK, lsq_at, lsq_point_scratch, lsq_point_term, lsq_point_row, lsq_block_sum,
)
from usermodel.lower import um_plan_header
from usermodel.words import UH_SLOTS, UH_NINST


def lsq_sum_finish(words: List[Float32]) -> Float32:
    """The last level of THE SUM: at most LSQ_SUM_BLOCK words, added ascending."""
    var acc = Float32(0)
    for i in range(len(words)):  # small-loop(the sum's last words: at most LSQ_SUM_BLOCK)
        acc = _nd_add(acc, words[i])
    return acc


def _levels(var words: List[Float32]) -> List[Float32]:
    """THE SUM's levels over `words` until at most LSQ_SUM_BLOCK are left: each level's blocks across the host's
    workers, a block added ascending by one task."""
    while len(words) > LSQ_SUM_BLOCK:  # driver-loop: over the sum's levels (log of the count in base LSQ_SUM_BLOCK)
        var count = len(words)
        var blocks = ceildiv(count, LSQ_SUM_BLOCK)
        var above = List[Float32](length=blocks, fill=Float32(0))
        var src_at = Int(words.unsafe_ptr())
        var dst_at = Int(above.unsafe_ptr())
        var tasks = host_predict_task_count_work(blocks, count)
        var chunk = ceildiv(blocks, tasks)

        def level(u: Int) {imm src_at, imm dst_at, imm count, imm blocks, imm chunk}:
            for t in range(u * chunk, min(blocks, (u + 1) * chunk)):  # native data loop (one host task's blocks)
                lsq_at(dst_at)[t] = lsq_block_sum(lsq_at(src_at), t, count)

        host_parallelize(level, tasks)
        _ = len(words)  # read through its address by the tasks above
        words = above^
    return words^


def lsq_host_sum(pp: List[Float32], x_at: Int, m: Int, y_at: Int, w_at: Int, flags: Int, loss: Int,
                 f_scale: Float32) -> List[Float32]:
    """The cost's terms of the m points at the unknowns at x_at, summed down to at most LSQ_SUM_BLOCK words (module
    note). pp: the point plan; y_at, w_at: the data and the weights' addresses (read only under their flag)."""
    var per = lsq_point_scratch(um_plan_header(pp, UH_SLOTS))
    var tasks = host_predict_task_count_work(m, m * max(um_plan_header(pp, UH_NINST), 1))
    var chunk = ceildiv(m, tasks)
    var terms = List[Float32](length=m, fill=Float32(0))
    var scratch = List[Float32](length=tasks * per, fill=Float32(0))
    var pp_at = Int(pp.unsafe_ptr())
    var t_at = Int(terms.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())

    def task(u: Int) {imm pp_at, imm t_at, imm s_at, imm x_at, imm y_at, imm w_at, imm m, imm per, imm chunk, imm flags,
                      imm loss, imm f_scale}:
        for e in range(u * chunk, min(m, (u + 1) * chunk)):  # native data loop (one host task's points)
            lsq_at(t_at)[e] = lsq_point_term(lsq_at(pp_at), lsq_at(s_at) + u * per, lsq_at(x_at), e, lsq_at(y_at),
                                             lsq_at(w_at), flags, loss, f_scale)

    host_parallelize(task, tasks)
    _ = len(scratch)
    _ = len(pp)
    return _levels(terms^)


def lsq_host_rows(pp: List[Float32], x_at: Int, m: Int, n: Int, y_at: Int, w_at: Int, flags: Int, loss: Int,
                  f_scale: Float32, factor: Bool) raises -> List[Float32]:
    """[J | r] of the m points at the unknowns at x_at, m x (n + 1) row major; with `factor` (m > n) R of its QR,
    (n + 1) x (n + 1) row major (module note)."""
    var wide = n + 1
    var per = lsq_point_scratch(um_plan_header(pp, UH_SLOTS))
    var tasks = host_predict_task_count_work(m, m * wide * max(um_plan_header(pp, UH_NINST), 1))
    var chunk = ceildiv(m, tasks)
    var rows = List[Float32](length=m * wide, fill=Float32(0))
    var scratch = List[Float32](length=tasks * per, fill=Float32(0))
    var pp_at = Int(pp.unsafe_ptr())
    var r_at = Int(rows.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())

    def task(u: Int) {imm pp_at, imm r_at, imm s_at, imm x_at, imm y_at, imm w_at, imm m, imm n, imm wide, imm per,
                      imm chunk, imm flags, imm loss, imm f_scale}:
        for e in range(u * chunk, min(m, (u + 1) * chunk)):  # native data loop (one host task's points)
            lsq_point_row(lsq_at(pp_at), lsq_at(s_at) + u * per, lsq_at(x_at), e, n, lsq_at(y_at), lsq_at(w_at), flags,
                          loss, f_scale, lsq_at(r_at) + e * wide)

    host_parallelize(task, tasks)
    _ = len(scratch)
    _ = len(pp)
    if not factor:
        return rows^
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        from x_decomp.pca_full_oracle import host_qr_factor
        var r = host_qr_factor(rows, m, wide)
        return r^
    else:
        raise Error("RuntimeError: mojolearn optimize: the host factorization of a least-squares model was asked of "
                    + "a GPU library (optimize/lsq_point.mojo is the CPU library's column)")
