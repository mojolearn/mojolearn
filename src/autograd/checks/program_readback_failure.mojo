# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# A program's gradient call and its fit copy their answers behind the work that writes them and land them with one wait
# (autograd/program_control_grad.mojo `control_vjp_finish`, autograd/program_runtime.mojo, the fit's end). When a call
# fails after such a copy is queued (an allocation, an upload, a launch, or the wait itself), the caller sees that failure
# in its own words, no copy is left to write a host array the call has given up, every buffer the call took is given back
# once (the executor refuses a second free, and the count of its buffers is the one before), and the session serves the
# next call. The executor is the test's FaultExec with a device's read-backs (`late`). Host work; nothing branches on the
# target.
from sequence.ops import FP, OPT_SGD
from autograd.checks.program_setup_failure import FaultExec, one, require
from autograd.ops_api import OpsSession, OPS_MATMUL, ops_session, ops_session_close, ops_session_open
from autograd.program_control_grad import (
    ControlVjpResult, control_vjp_finish, control_vjp_forward, control_vjp_prepare,
)
from autograd.program_io import ProgramInput
from autograd.program_runtime import train_program_control
from autograd.rankn import ShapeN
from core.cast_in import CastIn

#: the session table's word for this executor (autograd/ops_api.mojo OPS_DEVICE 1, OPS_HOST 2: another)
comptime _FAULT_KIND = 91
#: a call number no run reaches: the fault only counts
comptime _NEVER = 1 << 40


def _column(values: List[Float32]) raises -> ProgramInput:
    """The (n, 1) float32 array whose words `values` holds (the caller keeps them)."""
    return ProgramInput(CastIn.f32_c(Int(values.unsafe_ptr()), len(values), 1), ShapeN.of([len(values), 1]),
                        List[Float64](), List[Int64]())


def _vjp(sid: Int, pid: Int, programs: List[Int], x: List[Float32], seed: List[Float32], kind: Int, at: Int,
         ) raises -> ControlVjpResult:
    """vjp_if of the program; the fault is armed when its forward has run."""
    var plan = control_vjp_prepare[FaultExec, _FAULT_KIND](sid, pid, programs, 0)
    var inputs = List[ProgramInput]()
    inputs.append(_column(x))
    var st = control_vjp_forward[FaultExec, _FAULT_KIND](sid, plan, inputs^, List[Int](), False)
    var seeds = List[ProgramInput]()
    seeds.append(_column(seed))
    var s = ops_session[FaultExec, _FAULT_KIND](sid)
    s[].ex.arm(kind, at)
    return control_vjp_finish[FaultExec, _FAULT_KIND](sid, st^, seeds^)


def _vjp_right(sid: Int, pid: Int, programs: List[Int], x: List[Float32], seed: List[Float32], kind: Int) raises:
    """BY HAND: y = x w at x = (1, 2), w = 2 is (2, 4); with the seed (1, 1) the gradient in x is (2, 2) and in w 1 + 2."""
    var got = _vjp(sid, pid, programs, x, seed, kind, _NEVER)
    require(len(got.values) == 1 and got.values[0].data[0] == 2.0 and got.values[0].data[1] == 4.0, "the value is wrong")
    require(got.input_gradients[0].data[0] == 2.0 and got.input_gradients[0].data[1] == 2.0, "the gradient in x is wrong")
    require(len(got.parameter_gradients) == 1 and got.parameter_gradients[0].data[0] == 3.0,
            "the gradient in w is wrong")


def check_gradient_call() raises -> Int:
    """Each allocation, upload, launch and wait of `control_vjp_finish` fails once, then for good."""
    var executor = FaultExec()
    executor.late = True
    var sid = ops_session_open[FaultExec, _FAULT_KIND](executor^, True)
    var s = ops_session[FaultExec, _FAULT_KIND](sid)
    var values: List[Float32] = [1.0, 2.0]
    var weight: List[Float32] = [2.0]
    var seed: List[Float32] = [1.0, 1.0]
    var x = s[].upload_nd(CastIn.f32_c(Int(values.unsafe_ptr()), 2, 1), ShapeN.of([2, 1]), False)
    var w = s[].upload_nd(CastIn.f32_c(Int(weight.unsafe_ptr()), 1, 1), ShapeN.of([1, 1]), True)
    s[].tape.no_grad()
    var operands = one(x)
    operands.append(w)
    var output = s[].op(OPS_MATMUL, operands, List[Int](), List[Float32]())
    var pid = s[].capture(one(x), one(output))
    # the condition answers w (2, not zero): the first program runs
    var programs = one(sid)
    programs.append(s[].capture(one(x), one(w)))
    programs.append(sid)
    programs.append(s[].capture(one(x), one(output)))
    # twice: the session's storage for this call is then made, and the counts below are those of every later call
    _vjp_right(sid, pid, programs, values, seed, 0)
    _vjp_right(sid, pid, programs, values, seed, 0)
    var held = len(s[].ex.host.bufs)
    var cases = 0
    for kind in range(1, 5):  # small-loop(allocation, upload, launch, wait)
        s[].ex.stays = False
        _vjp_right(sid, pid, programs, values, seed, kind)
        var calls = s[].ex.seen
        require(calls > 0, "the gradient call makes no call of kind " + String(kind))
        for lost in range(2):  # small-loop(the call fails once; the device is lost)
            for at in range(1, calls + 1):  # small-loop(the calls of a program of one operation)
                s[].ex.stays = lost != 0
                var failed = False
                try:
                    _ = _vjp(sid, pid, programs, values, seed, kind, at)
                except error:
                    require(String(error) == "injected setup failure", "unexpected gradient error: " + String(error))
                    failed = True
                require(failed and s[].ex.hit, "the requested failure was not reached")
                s[].ex.arm(0, 0)
                require(len(s[].ex.landing) == 0, "a queued copy outlived the call that asked for it")
                require(len(s[].ex.host.bufs) == held, "a failed gradient call left or freed a buffer")
                require(not s[].tape.is_recording(), "a failed gradient call changed the session's tape")
                _vjp_right(sid, pid, programs, values, seed, 0)
                cases += 1
    ops_session_close[FaultExec, _FAULT_KIND](sid)
    _ = values^
    _ = weight^
    _ = seed^
    return cases


def _fit(mut s: OpsSession[FaultExec], pid: Int, w: Int, opt: Int, x: List[Float32], y: List[Float32],
         curve: List[Float32]) raises:
    var sources = List[CastIn]()
    sources.append(CastIn.f32_c(Int(x.unsafe_ptr()), 2, 1))
    var shapes = List[ShapeN]()
    shapes.append(ShapeN.of([2, 1]))
    _ = train_program_control(s, pid, sources, shapes, CastIn.f32_c(Int(y.unsafe_ptr()), 2, 1), 1, Float32(1.0), opt,
                              one(w), 1, 2, False, UInt64(0), FP(unsafe_from_address=Int(curve.unsafe_ptr())), 0, 0)


def check_fit_end(lost: Bool) raises:
    """The wait that lands a fit's register block and its loss curve fails."""
    var s = OpsSession[FaultExec](FaultExec(), True)
    s.ex.late = True
    var x: List[Float32] = [1.0, 2.0]
    var y: List[Float32] = [2.0, 4.0]
    var weight: List[Float32] = [2.0]
    var curve: List[Float32] = [-7.0]
    var hx = s.upload_nd(CastIn.f32_c(Int(x.unsafe_ptr()), 2, 1), ShapeN.of([2, 1]), False)
    var hw = s.upload_nd(CastIn.f32_c(Int(weight.unsafe_ptr()), 1, 1), ShapeN.of([1, 1]), True)
    s.tape.no_grad()
    var operands = one(hx)
    operands.append(hw)
    var pid = s.capture(one(hx), one(s.op(OPS_MATMUL, operands, List[Int](), List[Float32]())))
    var integers = one(OPT_SGD)
    integers.append(0)
    integers.append(0)
    integers.append(1)
    var scalars: List[Float32] = [0.125, 0.0, 0.9, 0.999, 1e-8, 0.0, 1.0]
    var opt = s.optimizer(integers, scalars)
    s.ex.arm(4, _NEVER)
    _fit(s, pid, hw, opt, x, y, curve)
    # BY HAND: the outputs are (2, 4), which are the targets: the loss is 0 and its gradient too, so w stays 2
    require(curve[0] == 0.0, "the loss curve is wrong")
    var last = s.ex.seen
    var held = len(s.ex.host.bufs)
    curve[0] = -7.0
    s.ex.stays = lost
    s.ex.arm(4, last)
    var failed = False
    try:
        _fit(s, pid, hw, opt, x, y, curve)
    except error:
        require(String(error) == "injected setup failure", "unexpected fit error: " + String(error))
        failed = True
    require(failed and s.ex.hit, "the fit's last wait was not reached")
    s.ex.arm(0, 0)
    require(len(s.ex.landing) == 0, "a queued copy outlived the fit that asked for it")
    s.ex.sync()
    require(curve[0] == -7.0, "a fit whose last wait failed wrote its loss curve")
    require(len(s.ex.host.bufs) == held, "a failed fit left or freed a buffer")
    require(not s.tape.is_recording(), "a failed fit changed the session's tape")
    _fit(s, pid, hw, opt, x, y, curve)
    require(curve[0] == 0.0, "the fit after a failed one is wrong")
    s.close()
    require(len(s.ex.host.bufs) == 0, "session close retained native buffers")
    _ = x^
    _ = y^
    _ = weight^
    _ = curve^


def run_checks() raises:
    var cases = check_gradient_call()
    check_fit_end(False)
    check_fit_end(True)
    print("PASS program read-back failures", cases + 2, "fault cases")
