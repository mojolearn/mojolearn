# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.optimize.elementwise's functions on the host column (lane w1235): the elements split over the host's workers in
contiguous ranges, each element run whole by the device's own bodies (optimize/elementwise_body.mojo) in its task's one
workspace. Which worker runs an element, and when, changes no word."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from optimize.elementwise_body import (
    EW_CURVE_ASKS, ew_curve, ew_publish, ew_pull, ew_pull_words, ew_run, ew_slope, ew_spread,
)
from optimize.elementwise_call import ElementCall
from optimize.elementwise_words import (
    EW_BRACKET_MINIMUM, EW_BRACKET_ROOT, EW_MINIMUM, EW_NO_FACTOR, EW_ROOT, EW_TURNS, EW_WORDS, EW_GOES, IE_LEN,
)
from optimize.points_asked_cells import EV_ASK, EV_TAKE
from optimize.points_asked_run import PointsHost, points_span


@always_inline
def _at[D: DType](address: Int) -> MutPointer[Scalar[D], MutAnyOrigin]:
    return MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=address)


def _expected(kind: Int) -> Int:
    """The evaluations an element takes on the whole, for the count of tasks: a root of a smooth function is found in about
    ten, a minimum in about twenty-five, a bracket in a handful."""
    if kind == EW_ROOT:
        return 10
    return 25 if kind == EW_MINIMUM else 6


@always_inline
def _inputs[W: DType](call: ElementCall[W], sources: Int, geometry: Int, inp: Int, element: Int):
    """An element's own words of the caller's arrays."""
    for s in range(sources):  # small-loop(the call's arrays)
        ref own = call.sources[s]
        comptime if W == DType.uint64:
            if own.wide:
                ew_spread[W, DType.uint64](_at[DType.uint64](own.address), _at[W](inp), _at[DType.int64](geometry), s,
                                           own.word, 0, element, 0)
                continue
        ew_spread[W, DType.float32](_at[DType.float32](own.address), _at[W](inp), _at[DType.int64](geometry), s, own.word, 0,
                                    element, 0)


def _search[KIND: Int, W: DType](call: ElementCall[W]) raises -> Bool:
    """Every element of a search; whether one had a factor that is not above 1."""
    var elements = call.elements
    var tasks = max(host_predict_task_count_work(elements, elements * _expected(KIND) * (call.work + 60)), 1)
    var chunk = host_predict_chunk(elements, tasks)
    var refused = List[Int32](length=tasks, fill=Int32(0))
    var flags = Int(refused.unsafe_ptr())
    var plan = Int(call.plan.unsafe_ptr())
    var settings = Int(call.settings.unsafe_ptr())
    var geometry = Int(call.geometry.unsafe_ptr())
    var sources = len(call.sources)

    def task(t: Int) {imm call, imm flags, imm plan, imm settings, imm geometry, imm sources, imm chunk, imm elements}:
        var words = List[Scalar[W]](length=call.stride + EW_WORDS + call.slots, fill=Scalar[W](0))
        var ints = List[Int32](length=IE_LEN, fill=Int32(0))
        var inp = Int(words.unsafe_ptr())
        var st = _at[W](inp).unsafe_offset(call.stride)
        var scr = st.unsafe_offset(EW_WORDS)
        var iw = _at[DType.int32](Int(ints.unsafe_ptr()))
        for e in range(t * chunk, min((t + 1) * chunk, elements)):  # native data loop (one host task's elements)
            _inputs[W](call, sources, geometry, inp, e)
            var state = ew_run[KIND, W](_at[W](plan), _at[W](settings), _at[W](inp), st, iw, scr, call.args, call.given,
                                        call.limit, EW_TURNS, True)
            while state == EW_GOES:  # driver-loop: over one element's launches
                state = ew_run[KIND, W](_at[W](plan), _at[W](settings), _at[W](inp), st, iw, scr, call.args, call.given,
                                        call.limit, EW_TURNS, False)
            if state == EW_NO_FACTOR:
                _at[DType.int32](flags)[unsafe_offset=t] = Int32(1)
                break  # (the call is refused)
            ew_publish[KIND, W](st, iw, _at[W](call.found), _at[W](call.value), _at[W](call.bracket), _at[W](call.values),
                                _at[DType.int32](call.status), _at[DType.int32](call.nit), _at[DType.int32](call.nfev),
                                _at[DType.uint8](call.success), e, elements)
        _ = words^
        _ = ints^

    host_parallelize(task, tasks)
    var bad = False
    for t in range(tasks):  # small-loop(the tasks)
        bad = bad or refused[t] != Int32(0)
    _ = len(call.plan)
    _ = len(call.settings)
    _ = len(call.geometry)
    return bad


def _search_asked[KIND: Int, W: DType](call: ElementCall[W]) raises -> Bool:
    """`_search` of a program that calls functions of the library: the device column's rounds, an evaluation an element, asked,
    replayed and taken (optimize/points_asked_run.mojo). Every element's words are kept from round to round."""
    var elements = call.elements
    var most = points_span(elements, 1, elements)
    var width = call.stride + EW_WORDS + call.slots
    var plan = Int(call.plan.unsafe_ptr())
    var settings = Int(call.settings.unsafe_ptr())
    var geometry = Int(call.geometry.unsafe_ptr())
    var sources = len(call.sources)
    var words = List[Scalar[W]](length=most * (call.stride + EW_WORDS), fill=Scalar[W](0))
    var units = List[Scalar[W]](length=most * call.slots, fill=Scalar[W](0))
    var ints = List[Int32](length=most * IE_LEN, fill=Int32(0))
    var words_at = Int(words.unsafe_ptr())
    var units_at = Int(units.unsafe_ptr())
    var ints_at = Int(ints.unsafe_ptr())
    var replay = PointsHost(call.asked[0].copy(), call.where)
    var refused = False
    var first = 0
    while first < elements and not refused:  # driver-loop: over the ranges of a call (one unless it is huge)
        var count = min(most, elements - first)
        var tasks = max(host_predict_task_count_work(count, count * (4 * width + 60)), 1)
        var chunk = host_predict_chunk(count, tasks)
        var states = List[Int32](length=2 * tasks, fill=Int32(0))  # a task: an element goes on; one's factor is refused
        var states_at = Int(states.unsafe_ptr())
        var start = True
        var goes = True
        while goes and not refused:  # driver-loop: over the evaluations
            def ask(t: Int) {imm call, imm plan, imm settings, imm geometry, imm sources, imm words_at, imm units_at, imm ints_at,
                             imm states_at, imm first, imm start, imm count, imm chunk}:
                var row = call.stride + EW_WORDS
                for e in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (one host task's elements)
                    var inp = _at[W](words_at).unsafe_offset(e * row)
                    if start:
                        _inputs[W](call, sources, geometry, Int(inp), first + e)
                    var state = ew_run[KIND, W, EV_ASK](
                        _at[W](plan), _at[W](settings), inp, inp.unsafe_offset(call.stride), _at[DType.int32](ints_at).unsafe_offset(e * IE_LEN),
                        _at[W](units_at).unsafe_offset(e * call.slots), call.args, call.given, call.limit, 1, start)
                    if state == EW_NO_FACTOR:
                        _at[DType.int32](states_at)[unsafe_offset=2 * t + 1] = Int32(1)

            host_parallelize(ask, tasks)
            for t in range(tasks):  # small-loop(the tasks)
                refused = refused or states[2 * t + 1] != Int32(0)
                states[2 * t] = Int32(0)
            if refused:
                break
            replay.answer[W](units_at, count, call.slots)
            start = False

            def take(t: Int) {imm call, imm plan, imm settings, imm words_at, imm units_at, imm ints_at, imm states_at, imm count,
                              imm chunk}:
                var row = call.stride + EW_WORDS
                for e in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (one host task's elements)
                    var inp = _at[W](words_at).unsafe_offset(e * row)
                    var state = ew_run[KIND, W, EV_TAKE](
                        _at[W](plan), _at[W](settings), inp, inp.unsafe_offset(call.stride), _at[DType.int32](ints_at).unsafe_offset(e * IE_LEN),
                        _at[W](units_at).unsafe_offset(e * call.slots), call.args, call.given, call.limit, 1, False)
                    if state == EW_GOES:
                        _at[DType.int32](states_at)[unsafe_offset=2 * t] = Int32(1)

            host_parallelize(take, tasks)
            goes = False
            for t in range(tasks):  # small-loop(the tasks)
                goes = goes or states[2 * t] != Int32(0)
        if not refused:
            def publish(t: Int) {imm call, imm words_at, imm ints_at, imm first, imm count, imm chunk, imm elements}:
                var row = call.stride + EW_WORDS
                for e in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (one host task's elements)
                    ew_publish[KIND, W](_at[W](words_at).unsafe_offset(e * row + call.stride), _at[DType.int32](ints_at).unsafe_offset(e * IE_LEN),
                                        _at[W](call.found), _at[W](call.value), _at[W](call.bracket), _at[W](call.values),
                                        _at[DType.int32](call.status), _at[DType.int32](call.nit), _at[DType.int32](call.nfev),
                                        _at[DType.uint8](call.success), first + e, elements)

            host_parallelize(publish, tasks)
        first += count
    _ = len(words)  # read and written through their addresses above
    _ = len(units)
    _ = len(ints)
    _ = len(call.plan)
    _ = len(call.settings)
    _ = len(call.geometry)
    return refused


def ew_search_host[W: DType](call: ElementCall[W]) raises -> Bool:
    """The search the call names; whether an element had a factor that is not above 1."""
    if len(call.asked) > 0:
        if call.kind == EW_ROOT:
            return _search_asked[EW_ROOT, W](call)
        if call.kind == EW_MINIMUM:
            return _search_asked[EW_MINIMUM, W](call)
        if call.kind == EW_BRACKET_ROOT:
            return _search_asked[EW_BRACKET_ROOT, W](call)
        return _search_asked[EW_BRACKET_MINIMUM, W](call)
    if call.kind == EW_ROOT:
        return _search[EW_ROOT, W](call)
    if call.kind == EW_MINIMUM:
        return _search[EW_MINIMUM, W](call)
    if call.kind == EW_BRACKET_ROOT:
        return _search[EW_BRACKET_ROOT, W](call)
    return _search[EW_BRACKET_MINIMUM, W](call)


def _pull[MINIMUM: Bool, W: DType](call: ElementCall[W]) raises:
    var elements = call.elements
    # (a reverse sweep is about three evaluations, a product with the Hessian about six more)
    var tasks = max(host_predict_task_count_work(elements, elements * (9 if MINIMUM else 4) * (call.work + 10)), 1)
    var chunk = host_predict_chunk(elements, tasks)
    var plan = Int(call.plan.unsafe_ptr())
    var geometry = Int(call.geometry.unsafe_ptr())
    var sources = len(call.sources)

    def task(t: Int) {imm call, imm plan, imm geometry, imm sources, imm chunk, imm elements}:
        var words = List[Scalar[W]](length=call.stride + ew_pull_words(call.slots, 1 + call.args), fill=Scalar[W](0))
        var inp = Int(words.unsafe_ptr())
        var ws = _at[W](inp).unsafe_offset(call.stride)
        for e in range(t * chunk, min((t + 1) * chunk, elements)):  # native data loop (one host task's elements)
            _inputs[W](call, sources, geometry, inp, e)
            ew_slope[W](_at[W](plan), _at[W](inp), ws, call.args)
            ew_pull[MINIMUM, W](_at[W](plan), _at[W](inp), ws, call.args, call.valued, _at[W](call.pulled), e, elements)
        _ = words^

    host_parallelize(task, tasks)
    _ = len(call.plan)
    _ = len(call.geometry)


def _pull_asked[MINIMUM: Bool, W: DType](call: ElementCall[W]) raises:
    """`_pull` of a program that calls functions of the library: its slopes are the replay's gradient, and a minimum's curve the
    difference of two of them (optimize/elementwise_body.mojo `ew_curve`)."""
    var elements = call.elements
    var most = points_span(elements, EW_CURVE_ASKS if MINIMUM else 1, elements)
    var words = ew_pull_words(call.slots, 1 + call.args)
    var plan = Int(call.plan.unsafe_ptr())
    var geometry = Int(call.geometry.unsafe_ptr())
    var sources = len(call.sources)
    var held = List[Scalar[W]](length=most * call.stride, fill=Scalar[W](0))
    var units = List[Scalar[W]](length=most * words, fill=Scalar[W](0))
    var held_at = Int(held.unsafe_ptr())
    var units_at = Int(units.unsafe_ptr())
    var replay = PointsHost(call.asked[0].copy(), call.where)
    var first = 0
    while first < elements:  # driver-loop: over the ranges of a call (one unless it is huge)
        var count = min(most, elements - first)
        var tasks = max(host_predict_task_count_work(count, count * 8 * (1 + call.args)), 1)
        var chunk = host_predict_chunk(count, tasks)

        def ask(t: Int) {imm call, imm plan, imm geometry, imm sources, imm held_at, imm units_at, imm words, imm first, imm count,
                         imm chunk}:
            for e in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (one host task's elements)
                var inp = _at[W](held_at).unsafe_offset(e * call.stride)
                _inputs[W](call, sources, geometry, Int(inp), first + e)
                comptime if MINIMUM:
                    ew_curve[W, EV_ASK](_at[W](plan), inp, _at[W](units_at).unsafe_offset(e * words), call.args)
                else:
                    ew_slope[W, EV_ASK](_at[W](plan), inp, _at[W](units_at).unsafe_offset(e * words), call.args)

        host_parallelize(ask, tasks)
        replay.answer[W](units_at, count, words, True)

        def take(t: Int) {imm call, imm plan, imm held_at, imm units_at, imm words, imm first, imm count, imm chunk, imm elements}:
            for e in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (one host task's elements)
                var inp = _at[W](held_at).unsafe_offset(e * call.stride)
                var ws = _at[W](units_at).unsafe_offset(e * words)
                comptime if MINIMUM:
                    ew_curve[W, EV_TAKE](_at[W](plan), inp, ws, call.args)
                else:
                    ew_slope[W, EV_TAKE](_at[W](plan), inp, ws, call.args)
                ew_pull[MINIMUM, W, True](_at[W](plan), inp, ws, call.args, call.valued, _at[W](call.pulled), first + e, elements)

        host_parallelize(take, tasks)
        first += count
    _ = len(held)  # read and written through their addresses above
    _ = len(units)
    _ = len(call.plan)
    _ = len(call.geometry)


def ew_pull_host[W: DType](call: ElementCall[W]) raises:
    """The gradient in args of the call's roots or minima."""
    if len(call.asked) > 0:
        if call.minimum:
            _pull_asked[True, W](call)
        else:
            _pull_asked[False, W](call)
    elif call.minimum:
        _pull[True, W](call)
    else:
        _pull[False, W](call)
