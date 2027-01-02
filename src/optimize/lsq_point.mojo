# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST TWIN of optimize/lsq_device.mojo (lane w749b, 2026-12-23): the data-sized passes of least_squares and
curve_fit in a CPU library, one host task a range of data points. The cells are optimize/lsq_cells.mojo's, called in
the device kernels' order, and the factorization is `host_qr_factor` (x_decomp/pca_full_oracle.mojo), whose answer is
the device `qr_factor`'s bit for bit: a CPU library and a GPU library write the same words.

  lsq_host_sum    the terms of the cost at a trial point, then THE SUM's levels (lsq_cells.mojo) down to at most
                  LSQ_SUM_BLOCK words: the device's `lsq_sum_enqueue`. The last words are added ascending by the stage
                  that judges the trial, on both columns (optimize/lsq_drive_cells.mojo `trial_cell`).
  lsq_host_rows   [J | r] at a point, row major, and `lsq_host_factor`, R of a QR: the device's
                  `lsq_rows_enqueue` and `lsq_factor_enqueue`.

The points are independent: a task's range decides which task computes a point, never what it computes. Each task
has its own scratch slice (`lsq_point_scratch` words). The terms, the scratch and the rows are the solve's
(`lsq_host_open`, once): no evaluation allocates them. No Python, no state.
"""
from std.math import ceildiv
from core.host_column import host_items
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.lsq_cells import (
    LSQ_STANDING, LSQ_SUM_BLOCK, lsq_at, lsq_point_scratch, lsq_point_term, lsq_point_row, lsq_block_sum,
)
from optimize.lsq_triangle import triangle_host
from optimize.width_vectors import word_at, wzero
from usermodel.lower import um_plan_header
from usermodel.words import UH_SLOTS, UH_NINST


def _level[W: DType, //](words: List[Scalar[W]]) -> List[Scalar[W]]:
    """One level of THE SUM over `words`: its blocks across the host's workers, a block added ascending by one task."""
    var count = len(words)
    var blocks = ceildiv(count, LSQ_SUM_BLOCK)
    var above = List[Scalar[W]](length=blocks, fill=wzero[W]())
    var src_at = Int(words.unsafe_ptr())
    var dst_at = Int(above.unsafe_ptr())
    var tasks = host_predict_task_count_work(blocks, count)
    var chunk = ceildiv(blocks, tasks)

    def level(u: Int) {imm src_at, imm dst_at, imm count, imm blocks, imm chunk}:
        for t in range(u * chunk, min(blocks, (u + 1) * chunk)):  # native data loop (one host task's blocks)
            word_at[W](dst_at)[unsafe_offset=t] = lsq_block_sum(word_at[W](src_at), t, count)

    host_parallelize(level, tasks)
    _ = len(words)  # read through its address by the tasks above
    return above^


def lsq_host_open[W: DType, //](pp: List[Scalar[W]], m: Int, n: Int, mut terms: List[Scalar[W]], mut scratch: List[Scalar[W]],
                  mut rows: List[Scalar[W]]):
    """The solve's words in a CPU library, made once (`LsqDevice`'s twin): the m terms of a trial's cost, a scratch
    slice for every task either pass below can run, and the m x (n + 1) rows of a model."""
    terms = List[Scalar[W]](length=m, fill=wzero[W]())
    scratch = List[Scalar[W]](length=_tasks(pp, m, n + 1) * lsq_point_scratch(um_plan_header(pp, UH_SLOTS)),
                            fill=wzero[W]())
    rows = List[Scalar[W]](length=m * (n + 1), fill=wzero[W]())


def _tasks[W: DType, //](pp: List[Scalar[W]], m: Int, sweeps: Int) -> Int:
    """The host tasks for m points of `sweeps` walks of the plan each (the passes below take no more of them than the
    scratch has slices)."""
    return host_predict_task_count_work(m, m * sweeps * max(um_plan_header(pp, UH_NINST), 1))


def lsq_host_sum[W: DType, //](pp: List[Scalar[W]], x_at: Int, m: Int, y_at: Int, w_at: Int, flags: Int, loss: Int, f_scale: Scalar[W],
                 mut terms: List[Scalar[W]], mut scratch: List[Scalar[W]]) -> List[Scalar[W]]:
    """The cost's terms of the m points at the unknowns at x_at, summed down to at most LSQ_SUM_BLOCK words (module
    note). pp: the point plan; y_at, w_at: the data and the weights' addresses (read only under their flag); terms,
    scratch: `lsq_host_open`'s."""
    var per = lsq_point_scratch(um_plan_header(pp, UH_SLOTS))
    var tasks = min(_tasks(pp, m, 1), len(scratch) // per)
    var chunk = ceildiv(m, tasks)
    var pp_at = Int(pp.unsafe_ptr())
    var t_at = Int(terms.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())

    def task(u: Int) {imm pp_at, imm t_at, imm s_at, imm x_at, imm y_at, imm w_at, imm m, imm per, imm chunk, imm flags,
                      imm loss, imm f_scale}:
        for e in range(u * chunk, min(m, (u + 1) * chunk)):  # native data loop (one host task's points)
            word_at[W](t_at)[unsafe_offset=e] = lsq_point_term(word_at[W](pp_at), word_at[W](s_at).unsafe_offset(u * per), word_at[W](x_at), e, word_at[W](y_at),
                                             word_at[W](w_at), flags, loss, f_scale)

    host_parallelize(task, tasks)
    _ = len(scratch)
    _ = len(pp)
    return lsq_host_levels(terms)


def lsq_host_levels[W: DType, //](terms: List[Scalar[W]]) -> List[Scalar[W]]:
    """THE SUM of the terms down to at most LSQ_SUM_BLOCK words."""
    if len(terms) <= LSQ_SUM_BLOCK:
        return terms.copy()
    var last = _level(terms)
    while len(last) > LSQ_SUM_BLOCK:  # driver-loop: over the sum's levels (log of the count in base LSQ_SUM_BLOCK)
        last = _level(last)
    return last^


def lsq_host_rows[W: DType, //](pp: List[Scalar[W]], x_at: Int, m: Int, n: Int, y_at: Int, w_at: Int, flags: Int, loss: Int,
                  f_scale: Scalar[W], mut rows: List[Scalar[W]], mut scratch: List[Scalar[W]]):
    """[J | r] of the m points at the unknowns at x_at into rows, m x (n + 1) row major (module note); rows, scratch:
    `lsq_host_open`'s."""
    var wide = n + 1
    var per = lsq_point_scratch(um_plan_header(pp, UH_SLOTS))
    var tasks = min(_tasks(pp, m, wide), len(scratch) // per)
    var chunk = ceildiv(m, tasks)
    var pp_at = Int(pp.unsafe_ptr())
    var r_at = Int(rows.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())

    def task(u: Int) {imm pp_at, imm r_at, imm s_at, imm x_at, imm y_at, imm w_at, imm m, imm n, imm wide, imm per,
                      imm chunk, imm flags, imm loss, imm f_scale}:
        for e in range(u * chunk, min(m, (u + 1) * chunk)):  # native data loop (one host task's points)
            # (a task's scratch is one point's: no point's values stand there from the cost's terms)
            lsq_point_row(word_at[W](pp_at), word_at[W](s_at).unsafe_offset(u * per), word_at[W](x_at), e, n, word_at[W](y_at), word_at[W](w_at),
                          flags & ~LSQ_STANDING, loss, f_scale, word_at[W](r_at).unsafe_offset(e * wide))

    host_parallelize(task, tasks)
    _ = len(rows)
    _ = len(scratch)
    _ = len(pp)


def lsq_host_factor[W: DType, //](mut rows: List[Scalar[W]], m: Int, wide: Int) raises -> List[Scalar[W]]:
    """R of the QR of the m x wide rows (m >= wide), wide x wide row major (module note); the rows are destroyed (the
    next `lsq_host_rows` writes every one again)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        from x_decomp.host_qr import fast_qr_finish, qr_slice, qr_slices
        var rows_at = Int(rows.unsafe_ptr())
        comptime if W == DType.uint64:  # (chosen by the word, as the device's `lsq_factor_enqueue`)
            var made = triangle_host[W](rows_at, m, wide)
            _ = len(rows)
            return made^
        else:
            # x_decomp/host_qr.mojo's slices: `host_qr_factor`'s words (x_decomp/checks/dense_check.mojo holds them to it), as x_decomp/host.mojo runs them
            var made = List[Scalar[W]](length=wide * wide, fill=wzero[W]())
            var made_at = Int(made.unsafe_ptr())
            var count = qr_slices(m, wide)
            if count == 1:
                qr_slice(lsq_at(rows_at), lsq_at(made_at), m, wide, 1, 0)
            else:
                var tiles = List[Float32](length=count * wide * wide, fill=Float32(0))
                var tiles_at = Int(tiles.unsafe_ptr())

                def one(b: Int) {imm rows_at, imm tiles_at, imm m, imm wide, imm count}:
                    qr_slice(lsq_at(rows_at), lsq_at(tiles_at), m, wide, count, b)

                host_items(one, count, 2 * m * wide * wide)
                fast_qr_finish(lsq_at(tiles_at), lsq_at(made_at), count, wide)
                _ = len(tiles)
            _ = len(rows)
            return made^
    else:
        raise Error("RuntimeError: mojolearn optimize: the host factorization of a least-squares model was asked of "
                    + "a GPU library, which factors it on the device")
