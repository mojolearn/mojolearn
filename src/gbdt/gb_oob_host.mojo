# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""XG_GB_OOB on the host column (lane w520-s4a): gbdt/gb_oob_body.mojo's curve, the device's
(gbdt/gb_oob_device.mojo) words exactly: the same draws, the same row terms, exact sums.

PARALLEL: each stage's draws split over the host workers by seed slot (each slot a serial chain over its own rows),
its sums by rows (each task its own limbs, added limb by limb after: integer, exact in any order)."""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.hostptr import read_f32
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.soft_f64 import SF64_ONE, sf64_mul, sf64_from_f32
from xtrees.exact_oob_sum import E64_LIMBS, E64_FLAGS, e64_add, e64_round
from gbdt.gb_oob_body import (
    GB_OOB_HUBER, GB_OOB_HUBER_FIRST, gb_oob_carry, gb_oob_mean, gb_oob_place, gb_oob_residual, gb_oob_term, gb_oob_flag,
    gb_oob_seeds, gb_oob_stride,
)
from gbdt.metrics.sample_quantile import calc_sample_quantile


def _stage_draws(mut seeds: List[UInt64], mut flags: List[UInt8], n: Int, subsample: Float32):
    """One stage's subsample (gb_oob_body `gb_oob_flags_host`'s walk) with the seed slots over the host workers."""
    var stride = gb_oob_stride(n)
    var sp = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(seeds.unsafe_ptr()))
    var fp = MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(flags.unsafe_ptr()))
    var tasks = host_predict_task_count_work(stride, n)
    var chunk = host_predict_chunk(stride, tasks)

    def slots(task: Int) {imm sp, imm fp, imm stride, imm n, imm subsample, imm chunk}:
        for gid in range(task * chunk, min((task + 1) * chunk, stride)):  # driver-loop: over this task's seed slots
            var s = sp[unsafe_offset=gid]
            var i = gid
            while i < n:  # native data loop (the slot's rows, the kernel's grid stride)
                fp[unsafe_offset=i] = UInt8(1) if gb_oob_flag(subsample, s) else UInt8(0)
                i += stride
            sp[unsafe_offset=gid] = s

    host_parallelize(slots, tasks)


def _stage_mean(staged: Int, y: Int, w: Int, flags: List[UInt8], n: Int, stages: Int, dim: Int, stage: Int,
                loss: Int, alpha: UInt64, initial_step: Int) raises -> UInt64:
    """Stage `stage`'s (or, at -1, the initial prediction's) weighted mean loss over the rows `flags` leaves out."""
    var tasks = host_predict_task_count_work(n, n * dim)
    var chunk = host_predict_chunk(n, tasks)
    var part_l = List[Int64](length=max(tasks, 1) * E64_LIMBS, fill=Int64(0))
    var part_w = List[Int64](length=max(tasks, 1) * E64_LIMBS, fill=Int64(0))
    var bad = List[Int32](length=max(tasks, 1) * E64_FLAGS, fill=Int32(0))
    var plp = MutPointer[Int64, MutAnyOrigin](unsafe_from_address=Int(part_l.unsafe_ptr()))
    var pwp = MutPointer[Int64, MutAnyOrigin](unsafe_from_address=Int(part_w.unsafe_ptr()))
    var bp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))
    var fp = MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(flags.unsafe_ptr()))
    var xp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=staged)
    var yp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=y)
    var wp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=w)
    var has_w = w != 0
    var place = gb_oob_place(n, stages, stage, initial_step)
    var first = place[0]
    var step = place[1]

    def rows_task(task: Int) {imm plp, imm pwp, imm bp, imm fp, imm xp, imm yp, imm wp, imm has_w, imm n, imm first,
                              imm step, imm dim, imm loss, imm alpha, imm chunk}:
        var lo = plp.unsafe_offset(task * E64_LIMBS)
        var lw = pwp.unsafe_offset(task * E64_LIMBS)
        var fl = bp.unsafe_offset(task * E64_FLAGS)
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # native data loop (this task's rows)
            if fp[unsafe_offset=i] != UInt8(0):
                continue
            var wi = wp[unsafe_offset=i] if has_w else Float32(1.0)
            if not (wi > Float32(0.0)):
                continue
            var raw = xp.unsafe_offset((first + i * step) * dim)
            var term = gb_oob_term(loss, alpha, yp[unsafe_offset=i], raw, dim)
            var wv = sf64_from_f32(wi)
            e64_add(lo, sf64_mul(wv, term), fl)
            e64_add(lw, wv, fl)

    host_parallelize(rows_task, tasks)
    var total_l = List[Int64](length=E64_LIMBS, fill=Int64(0))
    var total_w = List[Int64](length=E64_LIMBS, fill=Int64(0))
    var flags_all = List[Int32](length=E64_FLAGS, fill=Int32(0))
    for t in range(tasks):  # small-loop(the tasks' limb rows, added limb by limb: exact)
        for k in range(E64_LIMBS):  # small-loop(the limbs)
            total_l[k] += part_l[t * E64_LIMBS + k]
            total_w[k] += part_w[t * E64_LIMBS + k]
        for k in range(E64_FLAGS):  # small-loop(the flags)
            if bad[t * E64_FLAGS + k] != 0:
                flags_all[k] = 1
    var sl = e64_round(total_l.unsafe_ptr(), flags_all.unsafe_ptr())
    var sw = e64_round(total_w.unsafe_ptr(), flags_all.unsafe_ptr())
    if flags_all[0] != 0 or flags_all[1] != 0:
        raise Error("ValueError: the out-of-bag loss is not finite")
    return gb_oob_mean(sl, sw)


def _stage_threshold(staged: Int, y: Int, weights: List[Float32], n: Int, stages: Int, stage: Int,
                     level: UInt64, initial_step: Int, mut residuals: List[Float32]) raises -> Float32:
    """(audit w1049a) A Huber fit's threshold of one stage (gbdt/gb_oob_body.mojo GB_OOB_HUBER): the residuals split
    over the host workers into `residuals` (the curve's one list of n words, written whole each stage), then the fit's
    own sample quantile. Of a Huber fit with subsample < 1 only."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var xp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=staged)
    var yp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=y)
    var rp = Pointer(to=residuals)
    var before = gb_oob_place(n, stages, stage - 1, initial_step)
    var first = before[0]
    var step = before[1]

    def rows_task(task: Int) {imm xp, imm yp, imm rp, imm n, imm first, imm step, imm chunk}:
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # native data loop (this task's rows)
            rp[][i] = gb_oob_residual(xp, yp[unsafe_offset=i], i, first, step)

    host_parallelize(rows_task, tasks)
    return Float32(calc_sample_quantile(residuals, weights, bitcast[DType.float64](level), len(weights) > 0))


def gb_oob_curve_host(staged: Int, y: Int, w: Int, n: Int, stages: Int, dim: Int, seed: UInt64, loss: Int,
                      subsample: Float32, alpha: UInt64, dst: Int, initial_step: Int) raises:
    """`out` = stages + 1 float64 words: the initial prediction's loss over stage 0's out-of-bag rows, then each
    stage's loss over its own out-of-bag rows (gbdt/gb_oob_body.mojo). `staged`: n x stages x dim raw scores, then the
    initial prediction's dim (every row's), or with `initial_step` 1 each row's own, n x dim."""
    var seeds = gb_oob_seeds(seed)
    var flags = List[UInt8](length=max(n, 1), fill=UInt8(0))
    # the row weights a Huber stage's threshold reads; empty for any other loss
    var weights = List[Float32]()
    if loss == GB_OOB_HUBER and w != 0:
        weights = read_f32(w, n)
    var residuals = List[Float32](length=n if loss == GB_OOB_HUBER else 0, fill=Float32(0.0))
    var op = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=dst)
    for s in range(stages):  # driver-loop: over the stages (each stage's draw continues the previous one's seeds)
        _stage_draws(seeds, flags, n, subsample)
        var first = alpha  # the loss's parameter for the initial prediction, and for this stage
        var own = alpha
        if loss == GB_OOB_HUBER:
            first = GB_OOB_HUBER_FIRST
            own = sf64_from_f32(_stage_threshold(staged, y, weights, n, stages, s, alpha, initial_step, residuals))
        if s == 0:
            op[unsafe_offset=0] = _stage_mean(staged, y, w, flags, n, stages, dim, -1, loss, first, initial_step)
        op[unsafe_offset=s + 1] = _stage_mean(staged, y, w, flags, n, stages, dim, s, loss, own, initial_step)
    gb_oob_carry(op, stages + 1)
    _ = len(seeds)
    _ = len(flags)
