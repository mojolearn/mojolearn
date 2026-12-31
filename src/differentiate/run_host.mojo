# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The numerical derivatives on the host column: the units split over the host's workers in contiguous ranges, each run by the
device's own bodies in one workspace a task. Which worker runs a unit changes no word. No state."""
from std.math import ceildiv
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from differentiate.call import JOB_CHECK, JOB_PULL, DqCall
from differentiate.exact_body import dq_ended, dq_pulled, dq_row, dq_summed
from differentiate.ladder_body import dq_third, dq_unit
from differentiate.words import DQ_D, DQ_OUT, DQ_POINTS, DQ_RUN, DQ_SLOTS, DQ_UNITS, DQ_WORDS, PB, PF, PI, PW


@always_inline
def _w(address: Int) -> PW:
    return PW(unsafe_from_address=address)


@always_inline
def _f(address: Int) -> PF:
    return PF(unsafe_from_address=address)


@always_inline
def _i(address: Int) -> PI:
    return PI(unsafe_from_address=address)


def _ladders[HESSIAN: Bool](call: DqCall, spec: Int):
    """Every unit of derivative, jacobian or (HESSIAN) hessian."""
    var units = call.p[DQ_UNITS]
    var words = call.p[DQ_WORDS]
    var tasks = host_predict_task_count_work(units, units * call.evaluations * call.work)
    var chunk = ceildiv(units, tasks)
    var prm = Int(call.numbers.unsafe_ptr())
    var x = call.x.at
    var args = call.args.at
    var step = call.step.at
    var side = call.side.at
    var df = call.df
    var error = call.error
    var status = call.status
    var nit = call.nit
    var nfev = call.nfev
    var success = call.success
    var given_x = call.given_x

    def task(t: Int) {imm spec, imm units, imm words, imm chunk, imm prm, imm x, imm args, imm step, imm side, imm df, imm error, imm status,
                      imm nit, imm nfev, imm success, imm given_x}:
        var ws = List[UInt64](unsafe_uninit_length=words)
        var wp = _w(Int(ws.unsafe_ptr()))
        for u in range(t * chunk, min(units, (t + 1) * chunk)):  # native data loop (one host task's units)
            dq_unit[HESSIAN](u, _w(prm), _i(spec), _w(x), _w(args), _w(step), _w(side), _w(df), _w(error), _i(status), _i(nit), _i(nfev),
                             PB(unsafe_from_address=success), _w(given_x), wp)
        _ = len(ws)

    host_parallelize(task, tasks)
    _ = len(call.numbers)


def _rows(call: DqCall, spec: Int):
    """check_gradient's: every row of the program's Jacobian at every point."""
    var units = call.p[DQ_OUT] * call.p[DQ_POINTS]
    var tasks = host_predict_task_count_work(units, 3 * units * call.work)
    var chunk = ceildiv(units, tasks)
    var slots = call.p[DQ_SLOTS]
    var d = call.p[DQ_D]
    var plan = Int(call.plan.unsafe_ptr())
    var prm = Int(call.numbers.unsafe_ptr())
    var x = call.x.at
    var args = call.args.at
    var df = call.df
    var exact = call.exact
    var apart = call.apart
    var agrees = call.agrees

    def task(t: Int) {imm spec, imm units, imm chunk, imm slots, imm d, imm plan, imm prm, imm x, imm args, imm df, imm exact, imm apart, imm agrees}:
        var held = List[UInt64](unsafe_uninit_length=d)
        var ws = List[Float32](unsafe_uninit_length=2 * slots)
        var hp = _w(Int(held.unsafe_ptr()))
        var wp = _f(Int(ws.unsafe_ptr()))
        for u in range(t * chunk, min(units, (t + 1) * chunk)):  # native data loop (one host task's units)
            dq_row(u, _f(plan), _w(prm), _i(spec), _w(x), _w(args), _w(df), _w(exact), _w(apart), PB(unsafe_from_address=agrees), hp, wp)
        _ = len(held)
        _ = len(ws)

    host_parallelize(task, tasks)
    _ = len(call.plan)
    _ = len(call.numbers)


def _terms(call: DqCall, spec: Int, terms: Int):
    """The terms of a gradient: a Hessian's one a unit, the others' one an input of the program."""
    var hessian = call.hessian()
    var units = call.terms() if hessian else call.span()
    var each = 2 * call.evaluations * call.work if hessian else 6 * call.work
    var tasks = host_predict_task_count_work(units, units * each)
    var chunk = ceildiv(units, tasks)
    var words = call.p[DQ_WORDS]
    var slots = call.p[DQ_SLOTS]
    var d = call.p[DQ_D]
    var plan = Int(call.plan.unsafe_ptr())
    var prm = Int(call.numbers.unsafe_ptr())
    var x = call.x.at
    var args = call.args.at
    var step = call.step.at
    var given = call.given.at

    def task(t: Int) {imm hessian, imm spec, imm terms, imm units, imm chunk, imm words, imm slots, imm d, imm plan, imm prm, imm x, imm args,
                      imm step, imm given}:
        var held = List[UInt64](unsafe_uninit_length=words if hessian else d)
        var ws = List[Float32](unsafe_uninit_length=1 if hessian else 4 * slots)
        var hp = _w(Int(held.unsafe_ptr()))
        var wp = _f(Int(ws.unsafe_ptr()))
        for u in range(t * chunk, min(units, (t + 1) * chunk)):  # native data loop (one host task's units)
            if hessian:
                dq_third(u, _w(prm), _i(spec), _w(x), _w(args), _w(step), _f(given), _w(terms), hp)
            else:
                dq_pulled(u, _f(plan), _i(spec), _w(x), _w(args), _f(given), _w(terms), hp, wp)
        _ = len(held)
        _ = len(ws)

    host_parallelize(task, tasks)
    _ = len(call.plan)
    _ = len(call.numbers)


def _totals(call: DqCall, spec: Int, terms: Int, of_args: Bool, dst: Int):
    """The terms added up into x's or args' gradient."""
    var targets = call.targets(of_args)
    if targets < 1:
        return
    var count = call.each(of_args)
    var runs = ceildiv(count, DQ_RUN)
    var parts = List[UInt64](unsafe_uninit_length=targets * runs)
    var held = Int(parts.unsafe_ptr())
    var units = targets * runs
    var tasks = host_predict_task_count_work(units, targets * count * 20)
    var chunk = ceildiv(units, tasks)

    def task(t: Int) {imm spec, imm terms, imm of_args, imm count, imm held, imm units, imm chunk}:
        for u in range(t * chunk, min(units, (t + 1) * chunk)):  # native data loop (one host task's runs)
            dq_summed(u, _i(spec), of_args, count, _w(terms), _w(held))

    host_parallelize(task, tasks)
    var enders = host_predict_task_count_work(targets, 2 * units)
    var part = ceildiv(targets, enders)

    def end(t: Int) {imm count, imm held, imm dst, imm targets, imm part}:
        for target in range(t * part, min(targets, (t + 1) * part)):  # native data loop (one host task's numbers)
            dq_ended(target, count, _w(held), _f(dst))

    host_parallelize(end, enders)
    _ = len(parts)


def dq_run_host(call: DqCall) raises:
    """The call (differentiate/call.mojo JOB_*)."""
    var ints = call.ints()
    var spec = Int(ints.unsafe_ptr())
    if call.job == JOB_PULL:
        var terms = List[UInt64](unsafe_uninit_length=call.terms())  # (written before it is read)
        var at = Int(terms.unsafe_ptr())
        _terms(call, spec, at)
        _totals(call, spec, at, False, call.x_bar)
        _totals(call, spec, at, True, call.args_bar)
        _ = len(terms)
    else:
        if call.hessian():
            _ladders[True](call, spec)
        else:
            _ladders[False](call, spec)
        if call.job == JOB_CHECK:
            _rows(call, spec)
    _ = len(ints)
