# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.optimize.elementwise's functions on the host column (lane w1235): the elements split over the host's workers in
contiguous ranges, each element run whole by the device's own bodies (optimize/elementwise_body.mojo) in its task's one
workspace. Which worker runs an element, and when, changes no word."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from optimize.elementwise_body import ew_publish, ew_pull, ew_pull_words, ew_run, ew_slope, ew_spread
from optimize.elementwise_call import ElementCall
from optimize.elementwise_words import (
    EW_BRACKET_MINIMUM, EW_BRACKET_ROOT, EW_MINIMUM, EW_NO_FACTOR, EW_ROOT, EW_TURNS, EW_WORDS, EW_GOES, IE_LEN,
)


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


def ew_search_host[W: DType](call: ElementCall[W]) raises -> Bool:
    """The search the call names; whether an element had a factor that is not above 1."""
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


def ew_pull_host[W: DType](call: ElementCall[W]) raises:
    """The gradient in args of the call's roots or minima."""
    if call.minimum:
        _pull[True, W](call)
    else:
        _pull[False, W](call)
