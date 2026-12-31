# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""mojolearn.manifoldopt on the host column: the units split over the host's workers in contiguous ranges, each run by the device's own bodies in one
workspace a task. Which worker runs a unit changes no word. No state."""
from std.math import ceildiv
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from manifoldopt.call import MoCall
from manifoldopt.unit_cells import mo_advance, mo_begin, mo_publish, mo_take, mo_tape_unit
from manifoldopt.words import PI, PW
from optimize.points_asked_cells import EV_ASK, EV_PLAN
from optimize.points_asked_run import PointsHost, points_span


@always_inline
def _w(address: Int) -> PW:
    return PW(unsafe_from_address=address)


@always_inline
def _i(address: Int) -> PI:
    return PI(unsafe_from_address=address)


def _units[PULL: Bool](call: MoCall):
    """Every unit of a job whose bodies wait for nothing."""
    var units = call.units()
    var tasks = max(host_predict_task_count_work(units, units * call.work), 1)
    var chunk = ceildiv(units, tasks)
    var words = call.unit_words()
    var scratch = call.scratch
    var tape = call.is_tape()
    var spec = Int(call.spec.unsafe_ptr())
    var num = Int(call.num.unsafe_ptr())
    var i0 = call.at[0]
    var i1 = call.at[1]
    var i2 = call.at[2]
    var i3 = call.at[3]
    var i4 = call.at[4]
    var o0 = call.out_at[0]
    var o1 = call.out_at[1]
    var o2 = call.out_at[2]
    var o3 = call.out_at[3]
    var ended = call.ended
    var iterations = call.iterations
    var evaluations = call.evaluations

    def task(t: Int) {imm units, imm chunk, imm words, imm scratch, imm tape, imm spec, imm num, imm i0, imm i1, imm i2, imm i3, imm i4, imm o0,
                      imm o1, imm o2, imm o3, imm ended, imm iterations, imm evaluations}:
        var held = List[UInt64](length=words, fill=UInt64(0))
        var ws = _w(Int(held.unsafe_ptr()))
        var w = ws.unsafe_offset(scratch)
        for u in range(t * chunk, min(units, (t + 1) * chunk)):  # native data loop (one host task's units)
            if tape:
                mo_tape_unit[PULL](u, _i(spec), _w(num), _w(i0), _w(i1), _w(i2), _w(i3), _w(i4), _w(o0), _w(o1), _w(o2), _w(o3), w)
            else:
                mo_begin(u, _i(spec), _w(num), _w(i0), _w(i1), _w(i2), _w(i3), _w(i4), w)
                _ = mo_advance[EV_PLAN](u, _i(spec), _w(num), w, ws)
                mo_publish[PULL](u, _i(spec), _w(num), _w(i4), _w(o0), _w(o1), _w(o2), _w(o3), _i(ended), _i(iterations), _i(evaluations), w)
        _ = len(held)

    host_parallelize(task, tasks)
    _ = len(call.spec)
    _ = len(call.num)


def _asked_units[PULL: Bool](call: MoCall) raises:
    """The same of a cost that calls functions of the library: an evaluation a unit a round, asked, replayed and taken. The units' words are
    kept from round to round."""
    var units = call.units()
    var words = call.unit_words()
    var scratch = call.scratch
    var most = points_span(units, 1, units)
    var held = List[UInt64](length=most * words, fill=UInt64(0))
    var ws = Int(held.unsafe_ptr())
    var spec = Int(call.spec.unsafe_ptr())
    var num = Int(call.num.unsafe_ptr())
    var i0 = call.at[0]
    var i1 = call.at[1]
    var i2 = call.at[2]
    var i3 = call.at[3]
    var i4 = call.at[4]
    var o0 = call.out_at[0]
    var o1 = call.out_at[1]
    var o2 = call.out_at[2]
    var o3 = call.out_at[3]
    var ended = call.ended
    var iterations = call.iterations
    var evaluations = call.evaluations
    var replay = PointsHost(call.asked[0].copy(), call.where)
    var first = 0
    while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
        var part = min(most, units - first)
        var tasks = max(host_predict_task_count_work(part, part * 8 * words), 1)
        var chunk = ceildiv(part, tasks)
        var goes = List[Int32](length=tasks, fill=Int32(0))
        var goes_at = Int(goes.unsafe_ptr())
        var start = True
        while True:  # driver-loop: over the evaluations of a unit
            def step(t: Int) {imm ws, imm words, imm scratch, imm spec, imm num, imm i0, imm i1, imm i2, imm i3, imm i4, imm goes_at, imm first,
                              imm part, imm chunk, imm start}:
                var some = False
                for u in range(t * chunk, min(part, (t + 1) * chunk)):  # native data loop (one host task's units)
                    var scr = _w(ws).unsafe_offset(u * words)
                    var w = scr.unsafe_offset(scratch)
                    if start:
                        mo_begin(first + u, _i(spec), _w(num), _w(i0), _w(i1), _w(i2), _w(i3), _w(i4), w)
                    else:
                        mo_take(_i(spec), _w(num), w, scr)
                    some = mo_advance[EV_ASK](first + u, _i(spec), _w(num), w, scr) or some
                _i(goes_at)[unsafe_offset=t] = Int32(1) if some else Int32(0)

            host_parallelize(step, tasks)
            start = False
            var alive = False
            for t in range(tasks):  # small-loop(the tasks)
                alive = alive or goes[t] != Int32(0)
            if not alive:
                break
            replay.answer[DType.uint64](ws, part, words, True)

        def publish(t: Int) {imm ws, imm words, imm scratch, imm spec, imm num, imm i4, imm o0, imm o1, imm o2, imm o3, imm ended, imm iterations,
                             imm evaluations, imm first, imm part, imm chunk}:
            for u in range(t * chunk, min(part, (t + 1) * chunk)):  # native data loop (one host task's units)
                mo_publish[PULL](first + u, _i(spec), _w(num), _w(i4), _w(o0), _w(o1), _w(o2), _w(o3), _i(ended), _i(iterations), _i(evaluations),
                                 _w(ws).unsafe_offset(u * words + scratch))

        host_parallelize(publish, tasks)
        _ = len(goes)  # written through its address above
        first += part
    _ = len(held)  # read and written through its address above
    _ = len(call.spec)
    _ = len(call.num)


def mo_run_host(call: MoCall) raises:
    """The call (manifoldopt/words.mojo JOB_*)."""
    if len(call.asked) > 0:
        if call.pulls():
            _asked_units[True](call)
        else:
            _asked_units[False](call)
    elif call.pulls():
        _units[True](call)
    else:
        _units[False](call)
