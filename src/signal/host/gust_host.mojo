# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""filtfilt(method='gust')'s tables on the host column (lane w705b): signal/gust.mojo's units, each run of independent
units split over the cores (the device twin is signal/device/gust_device.mojo). State: none."""
from core.host_parallel import host_parallelize
from signal.gust import (
    GUST_CHUNK, GustPtr, gust_chunks, gust_column_unit, gust_dot_unit, gust_fill_unit, gust_head_unit,
    gust_response_unit, gust_round_unit, gust_rows, gust_scale_unit, gust_small_unit, gust_small_words,
    gust_square_unit, gust_update_unit,
)

#: chunk units (GUST_CHUNK rows each) and one-row units per host task
comptime _CHUNK_TASK = 16
comptime _ROW_TASK = _CHUNK_TASK * GUST_CHUNK


@always_inline
def _tasks(units: Int, per: Int) -> Int:
    return max((units + per - 1) // per, 1)


@always_inline
def _at(values: List[UInt64]) -> GustPtr:
    return GustPtr(unsafe_from_address=Int(values.unsafe_ptr()))


def _reflect(v: GustPtr, vc: Int, j: Int, beta: GustPtr, rows: Int, dst: GustPtr, rs: Int, cs: Int, lo: Int,
             width: Int, part: GustPtr, scale: GustPtr) raises:
    """dst's columns lo .. lo + width - 1 times reflector j: the dots by chunk, the factors, the rows."""
    if width <= 0:
        return
    var units = gust_chunks(rows) * width

    def dots(t: Int) {imm v, imm vc, imm j, imm rows, imm dst, imm rs, imm cs, imm lo, imm width, imm part, imm units}:
        for u in range(t * _CHUNK_TASK, min(units, (t + 1) * _CHUNK_TASK)):  # the task's units
            gust_dot_unit(u, v, vc, j, rows, dst, rs, cs, lo, width, part)

    host_parallelize(dots, _tasks(units, _CHUNK_TASK), 2 * rows * width)
    for k in range(width):  # small-loop(the columns: at most twice the filter's order)
        gust_scale_unit(k, rows, width, beta, part, scale)

    def update(t: Int) {imm v, imm vc, imm j, imm rows, imm dst, imm rs, imm cs, imm lo, imm width, imm scale}:
        for r in range(max(j, t * _ROW_TASK), min(rows, (t + 1) * _ROW_TASK)):  # the task's rows
            gust_update_unit(r, v, vc, j, dst, rs, cs, lo, width, scale)

    host_parallelize(update, _tasks(rows, _ROW_TASK), 2 * rows * width)


def _round(src: List[UInt64]) raises -> List[Float32]:
    """The table's words rounded once to float32."""
    var count = len(src)
    var words = List[Float32](length=max(count, 1), fill=Float32(0))
    var sp = _at(src)
    var dp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(words.unsafe_ptr()))

    def task(t: Int) {imm sp, imm dp, imm count}:
        for i in range(t * _ROW_TASK, min(count, (t + 1) * _ROW_TASK)):  # the task's words
            gust_round_unit(i, sp, dp)

    host_parallelize(task, _tasks(count, _ROW_TASK), 4 * count)
    _ = len(src)
    return words^


def gust_tables_host(coef: GustPtr, nc: Int, n: Int, m: Int, mut p32: List[Float32], mut w32: List[Float32]) raises:
    """P (2 order x rows) and W (rows x 2 order) of the normalized filter `coef` (b then a, nc float64 words each) for
    lines of n samples, float32. Order 0 has no state: one zero word each (gust_line reads none)."""
    var o = nc - 1
    if o < 1:
        p32 = List[Float32](length=1, fill=Float32(0))
        w32 = List[Float32](length=1, fill=Float32(0))
        return
    var rows = gust_rows(n, m)
    var c = 2 * o
    var chunks = gust_chunks(rows)
    var kmax = min(rows, c)
    var obs_words = List[UInt64](length=m, fill=0)
    var s_words = List[UInt64](length=m * o, fill=0)
    var state_words = List[UInt64](length=o * o, fill=0)
    var m_words = List[UInt64](length=rows * c, fill=0)
    var w_words = List[UInt64](length=rows * c, fill=0)
    var p_words = List[UInt64](length=rows * c, fill=0)
    var part_words = List[UInt64](length=chunks * c, fill=0)
    var small_words = List[UInt64](length=3 * c + gust_small_words(c), fill=0)
    var obs = _at(obs_words)
    var s = _at(s_words)
    var states = _at(state_words)
    var mm = _at(m_words)
    var w = _at(w_words)
    var p = _at(p_words)
    var part = _at(part_words)
    var diag = _at(small_words)
    var betas = diag.unsafe_offset(c)
    var scale = diag.unsafe_offset(2 * c)
    gust_response_unit(coef, nc, m, obs, states)

    def column(k: Int) {imm coef, imm nc, imm m, imm obs, imm s, imm states}:
        gust_column_unit(k, coef, nc, m, obs, s, states)

    host_parallelize(column, o, 4 * o * m * nc)
    var whole = m == n

    def fill(t: Int) {imm obs, imm s, imm o, imm m, imm whole, imm mm, imm w, imm p}:
        for r in range(t * _ROW_TASK, min(m, (t + 1) * _ROW_TASK)):  # the task's rows
            gust_fill_unit(r, obs, s, o, m, whole, mm, w, p)

    host_parallelize(fill, _tasks(m, _ROW_TASK), m * (4 * o + 8))
    for j in range(kmax):  # driver-loop: the reflectors (each reads the columns the earlier ones left)

        def square(t: Int) {imm mm, imm rows, imm c, imm j, imm part, imm chunks}:
            for u in range(t * _CHUNK_TASK, min(chunks, (t + 1) * _CHUNK_TASK)):  # the task's chunks
                gust_square_unit(u, mm, rows, c, j, part)

        host_parallelize(square, _tasks(chunks, _CHUNK_TASK), 2 * rows)
        gust_head_unit(mm, rows, c, j, part, diag, betas)
        _reflect(mm, c, j, betas.unsafe_offset(j), rows, mm, c, 1, j + 1, c - j - 1, part, scale)
    gust_small_unit(mm, rows, c, diag, diag.unsafe_offset(3 * c), p)
    for j in range(kmax - 1, -1, -1):  # driver-loop: P^T = Q [pinv(R)^T; 0], the reflectors last first
        _reflect(mm, c, j, betas.unsafe_offset(j), rows, p, 1, rows, 0, c, part, scale)
    p32 = _round(p_words)
    w32 = _round(w_words)
    _ = len(obs_words)  # every list was read and written through its address above
    _ = len(s_words)
    _ = len(state_words)
    _ = len(m_words)
    _ = len(w_words)
    _ = len(p_words)
    _ = len(part_words)
    _ = len(small_words)
