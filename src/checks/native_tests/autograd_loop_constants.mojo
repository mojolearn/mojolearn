# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The constants of one loop's call (lane w1223 found them, lane w1233 keeps them in the loop's own storage:
autograd/program_control.mojo `_loop_fold`, `LoopConstants`; autograd/program_optimize.mojo `fold_constants_program`,
`fold_rest_program`; why no fold outlives a call: autograd/program_fold.mojo THE FOLD ACROSS RUNS).

The fold is the default (autograd/program_fold.mojo GRAPH_CONSTANT_FOLD; -D MOJOLEARN_GRAPH_CONSTANT_FOLD_OFF=1 ends
it). The check holds in EVERY build: what `_loop_fold` answers is a function of the two descriptions in every build,
the loop's answers are the same words with and without the fold, and the one count that differs is stated for both.
Through the typed entries the public door calls (control_prepare / control_run), as core_program_loop.mojo does.

One state x of one value; w, the table, the numbers 10, 5 and 1e9 are tensors of the session that are no input, so
they are PARAMETERS of the captured programs. The cases:

  0  A CONSTANT KEPT, AND WHAT IT COSTS. body x + 2 w, w = 1.5; condition x < 10; from x = 1, at most 10 iterations,
     the condition read at every iteration (check_every 1). BY HAND: 1, 4, 7, 10, and 10 < 10 is false: 10 after 3
     iterations, stopped. 2 w reads a parameter alone and nothing in the call writes w: `_loop_fold(body, condition)`
     keeps ONE constant; its two programs are [scale] with one output and [add] with two inputs (x, then the
     constant). The condition reads x: it keeps none. The loop is run twice; around the second run the executor
     counts: the scale's launches (OP_AG_UNARY_FWD: nothing else of this loop launches it) are 1 with the fold and 3
     without it (one a body), and in EVERY build the call allocates nothing and frees nothing (the constant lies in
     storage the session keeps: it costs no buffer, no fill and no copy).
  1  THE SAME LOOP UNDER THE CHUNK RULE (check_every None, then 4): the same answer, count and stop flag; with the
     fold the scale is launched once a call however many bodies a chunk enqueues past the stop.
  2  THE BODY WRITES A WEIGHT IN PLACE. table = (3, 4), one row; the body holds c = sum(table), then an embedding of
     row 0 with max_norm 1 (code 32 with two floats: torch.embedding_renorm_ scales a picked row whose norm is above
     max_norm to max_norm / (norm + 1e-7), IN THE TABLE), and answers x + c + 0 * sum(the embedding). The session
     runs each operation as the body is written, the embedding too, so the check writes (3, 4) into the table again
     before the loop. BY HAND: the
     norm is 5; in float32 5 + 1e-7 is 5 and the scale is 0.2: the row becomes (0.6, 0.8) at the first iteration, after
     c was read, and its norm is then not above 1: it stays. c = 7, then 1.4, then 1.4: from x = 0 the loop answers 7,
     8.4, 9.8 (the condition x < 1e9 never stops it; 3 iterations at most). c reads a parameter the body itself may
     write (autograd/program_optimize.mojo `_written_values`), so it is NO constant: `_loop_fold(body, condition)`
     keeps none. A fold that kept it answers 21. Fault arm: autograd/sabotage/w1218_fold_written_parameter.patch.
  3  THE OTHER COMPONENT WRITES IT. The same table; the body is the embedding alone (it answers x + 0 * sum(the
     embedding) = x) and the condition is 5 < sum(table). BY HAND: 5 < 7: the body runs once and scales the row;
     5 < 1.4 is false: 1 iteration, stopped, x unchanged. The condition's sum reads a parameter the BODY may write
     between two runs of the condition: `_loop_fold(condition, body)` keeps none. A fold that kept it (7 for the
     call) never stops the loop: 3 iterations, not stopped. Fault arm:
     autograd/sabotage/w1233_loop_other_component_write_missed.patch.
The fault arm of case 0: autograd/sabotage/w1223_loop_constant_not_kept.patch (the scale is launched 3 times for 1).
"""
from autograd.ops_api import OpsSession, ops_session, ops_session_open, ops_session_close, OPS_HOST, OPS_DEVICE
from autograd.ops import OP_AG_UNARY_FWD
from autograd.program_control import control_prepare, control_run, ControlResult, _loop_fold
from autograd.program_fold import GRAPH_CONSTANT_FOLD
from autograd.program_io import ProgramInput
from autograd.rankn import ShapeN
from core.cast_in import CastIn, CAST_KIND_SIGNED
from sequence.exec_trait import Exec
from checks.native_tests.ops_higher_common import tensor, op2, scale, total, same_words
from checks.native_tests.core_ops_common import dims2, opi
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, check_cases_serial, require


comptime LOOP_CONSTANTS_CASES = 4

comptime _ADD = 2
comptime _FULL = 30
comptime _EMBEDDING = 32
comptime _COMPARE = 69
comptime _LT = 2


def _full[E: Exec & Movable & Deinitable](mut s: OpsSession[E], value: Float32) raises -> Int:
    var fs: List[Float32] = [value]
    return opi(s, _FULL, List[Int](), dims2(1, 1), fs)


def _less[E: Exec & Movable & Deinitable](mut s: OpsSession[E], a: Int, b: Int) raises -> Int:
    var hs: List[Int] = [a, b]
    var kind: List[Int] = [_LT]
    return opi(s, _COMPARE, hs, kind, List[Float32]())


def _row_zero_renormed[E: Exec & Movable & Deinitable](mut s: OpsSession[E], table: Int) raises -> Int:
    """The embedding of row 0 of `table` with max_norm 1 and the 2-norm: it scales that row in the table itself."""
    var words = List[Int32](length=1, fill=0)
    var src = CastIn(Int(words.unsafe_ptr()), CAST_KIND_SIGNED, 4, 1, 1, 4, 4)
    var one_id: List[Int] = [1]
    var ids = s.upload_ids(src, ShapeN.of(one_id))
    _ = len(words)  # keep-alive past the upload
    var hs: List[Int] = [table, ids]
    var padding: List[Int] = [-1]
    var norm: List[Float32] = [1.0, 2.0]
    return opi(s, _EMBEDDING, hs, padding, norm)


def _loop[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, body: Int, condition: Int, maximum: Int, every: Int, start: Float32,
) raises -> ControlResult:
    var plan = control_prepare[E, KIND](sid, body, condition, 0, sid, sid, maximum, False, every, False)
    var first: List[Float32] = [start]
    var inputs = List[ProgramInput]()
    inputs.append(ProgramInput(CastIn.f32_c(Int(first.unsafe_ptr()), 1, 1), ShapeN.of(dims2(1, 1)), List[Float64](),
                               List[Int64]()))
    var r = control_run[E, KIND](sid, plan, inputs^)
    _ = len(first)  # keep-alive past the upload
    return r^


def _scales_in_one_call[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, body: Int, condition: Int, every: Int, label: String, storage: Bool,
) raises -> Int:
    """Case 0's loop once more, counted: its answer by hand, and how often the scale was launched in the call. With
    `storage`, the call allocated and freed nothing (the second call of the same shapes)."""
    var s = ops_session[E, KIND](sid)
    s[].ex.execution_profile_begin()
    var r = _loop[E, KIND](sid, body, condition, 10, every, Float32(1.0))
    var counted = s[].ex.execution_profile_end()
    var ten: List[Float32] = [10.0]
    require(r.iterations == 3 and r.stopped, label + ": " + String(r.iterations) + " iterations, expected 3, stopped")
    same_words(r.outputs[0].data, ten, label + ": 1 + 3 + 3 + 3")
    if storage:
        require(counted.allocations == 0 and counted.frees == 0, label + ": the call made " + String(counted.allocations)
                + " allocations and " + String(counted.frees) + " frees, expected none (a kept constant lies in the "
                + "session's own storage)")
    var scales = 0
    for k in range(len(counted.ops)):  # small-loop(the profile's operation codes)
        if counted.ops[k] == OP_AG_UNARY_FWD:
            scales = counted.calls[k]
    return scales


def run_loop_constants_case[E: Exec & Movable & Deinitable, KIND: Int](sid: Int, which: Int) raises:
    require(which >= 0 and which < LOOP_CONSTANTS_CASES, "unknown loop constants case")
    var s = ops_session[E, KIND](sid)
    var label = "loop constants case " + String(which)
    var zero: List[Float32] = [0.0]
    var x = tensor(s[], zero, dims2(1, 1))
    var ins: List[Int] = [x]
    if which < 2:
        var held: List[Float32] = [1.5]
        var w = tensor(s[], held, dims2(1, 1))
        var cond_out: List[Int] = [_less(s[], x, _full(s[], 10.0))]
        var condition = s[].capture(ins, cond_out)
        var body_out: List[Int] = [op2(s[], _ADD, x, scale(s[], w, 2.0))]
        var body = s[].capture(ins, body_out)
        # THE DECISION, in every build: the body keeps one constant, the condition none
        var found = _loop_fold(s[].program(body), s[].program(condition))
        require(found.kept == 1, label + ": the body keeps " + String(found.kept) + " constants, expected 1 (2 w)")
        require(found.consts.n_nodes() == 1 and len(found.consts.outs) == 1 and found.consts.n_in == 0,
                label + ": the constants' program holds " + String(found.consts.n_nodes()) + " nodes, expected the scale")
        require(found.rest.n_nodes() == 1 and found.rest.n_in == 2,
                label + ": the rest holds " + String(found.rest.n_nodes()) + " nodes over " + String(found.rest.n_in)
                + " inputs, expected the sum over x and the constant")
        var none = _loop_fold(s[].program(condition), s[].program(body))
        require(none.kept == 0, label + ": the condition keeps " + String(none.kept) + " constants, expected none")
        var built = " (built with the fold)" if GRAPH_CONSTANT_FOLD else " (built without the fold)"
        if which == 0:
            _ = _scales_in_one_call[E, KIND](sid, body, condition, 1, label + ", the first call", False)
            var scales = _scales_in_one_call[E, KIND](sid, body, condition, 1, label + ", the second call", True)
            var want = 1 if GRAPH_CONSTANT_FOLD else 3
            require(scales == want, label + ": the scale was launched " + String(scales) + " times in a call of three "
                    + "bodies, expected " + String(want) + built)
            return
        var everies: List[Int] = [0, 4]
        for e in range(2):
            var chunked = _scales_in_one_call[E, KIND](sid, body, condition, everies[e],
                                                       label + ", check_every " + String(everies[e]), False)
            if GRAPH_CONSTANT_FOLD:
                require(chunked == 1, label + ", check_every " + String(everies[e]) + ": the scale was launched "
                        + String(chunked) + " times, expected once a call" + built)
        return
    var row: List[Float32] = [3.0, 4.0]
    var table = tensor(s[], row, dims2(1, 2))
    if which == 2:
        var c = total(s[], table)
        var picked = _row_zero_renormed(s[], table)
        var body_out2: List[Int] = [op2(s[], _ADD, op2(s[], _ADD, x, c), scale(s[], total(s[], picked), 0.0))]
        var body2 = s[].capture(ins, body_out2)
        var cond_out2: List[Int] = [_less(s[], x, _full(s[], 1.0e9))]
        var condition2 = s[].capture(ins, cond_out2)
        var found2 = _loop_fold(s[].program(body2), s[].program(condition2))
        require(found2.kept == 0, label + ": the body keeps " + String(found2.kept) + " constants, expected none: it "
                + "writes the table its sum reads")
        # (the session ran the embedding when the body was written, and it scaled the table then: the loop starts from
        # the table as the note has it)
        s[]._overwrite(s[]._slot(table), CastIn.f32_c(Int(row.unsafe_ptr()), 1, 2), "loop constants check")
        var r2 = _loop[E, KIND](sid, body2, condition2, 3, 1, Float32(0.0))
        require(r2.iterations == 3 and not r2.stopped, label + ": " + String(r2.iterations) + " iterations, expected 3")
        var off = r2.outputs[0].data[0] - Float32(9.8)
        require(off < Float32(0.001) and off > Float32(-0.001), label + ": the loop's answer is not 7 + 1.4 + 1.4 = 9.8 "
                + "(21: the sum was kept from the first iteration; 4.2: the table was scaled before the loop began)")
        _ = len(row)
        return
    var picked3 = _row_zero_renormed(s[], table)
    var body_out3: List[Int] = [op2(s[], _ADD, x, scale(s[], total(s[], picked3), 0.0))]
    var body3 = s[].capture(ins, body_out3)
    var cond_out3: List[Int] = [_less(s[], _full(s[], 5.0), total(s[], table))]
    var condition3 = s[].capture(ins, cond_out3)
    var found3 = _loop_fold(s[].program(condition3), s[].program(body3))
    require(found3.kept == 0, label + ": the condition keeps " + String(found3.kept) + " constants, expected none: the "
            + "body writes the table its sum reads")
    s[]._overwrite(s[]._slot(table), CastIn.f32_c(Int(row.unsafe_ptr()), 1, 2), "loop constants check")  # (as case 2)
    _ = len(row)
    var r3 = _loop[E, KIND](sid, body3, condition3, 3, 1, Float32(1.0))
    require(r3.iterations == 1 and r3.stopped, label + ": " + String(r3.iterations) + " iterations"
            + (", stopped" if r3.stopped else ", not stopped") + "; expected 1, stopped (5 < 7, then 5 < 1.4)")
    var one: List[Float32] = [1.0]
    same_words(r3.outputs[0].data, one, label + ": x + 0 * 1.4")


# Serial by nature, as core_program_loop.mojo says of itself: control_prepare / control_run reach a session through the
# process-wide session table, whose open and close are unlocked. Four cases of one value, three iterations at most.
def test_loop_constants() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var sid = ops_session_open[HostExec, OPS_HOST](HostExec(), False)
            try:
                run_loop_constants_case[HostExec, OPS_HOST](sid, which)
            except error:
                ops_session_close[HostExec, OPS_HOST](sid)
                raise error
            ops_session_close[HostExec, OPS_HOST](sid)
        check_cases_serial("loop_constants", LOOP_CONSTANTS_CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var sid = ops_session_open[DeviceExec, OPS_DEVICE](DeviceExec(), False)
            try:
                run_loop_constants_case[DeviceExec, OPS_DEVICE](sid, which)
            except error:
                ops_session_close[DeviceExec, OPS_DEVICE](sid)
                raise error
            ops_session_close[DeviceExec, OPS_DEVICE](sid)
        check_cases_serial("loop_constants", LOOP_CONSTANTS_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
