# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The constants of one fit (lane w1200b; autograd/program_fold.mojo, autograd/program_optimize.mojo `fold_nodes`;
every way a constant changes: ~/mojolearn-evidence/w1200/proofs.md part G).

The fold is the default since lane w1223's judgment (autograd/program_fold.mojo GRAPH_CONSTANT_FOLD); -D
MOJOLEARN_GRAPH_CONSTANT_FOLD_OFF=1 ends it. The check holds in EVERY build:

  every build   WHICH NODES ARE CONSTANT, BY HAND (`fold_nodes` is a function of the description, the trained set and
                the schedule's parameter in every build); THE WEIGHTS after each fit, by hand, exact in float32: with
                the define the second step of a fit reads the first step's kept words, and the answer is the same

One row x = (1, 2); plain SGD, rate 0.25, two steps a fit (two epochs of one batch); the loss is the program's scalar.
The cases, each a WAY A CONSTANT CHANGES:
  0  NOTHING SURVIVES THE FIT (load_weights, set_params, a loaded state, an edit by the session between two fits: each
     overwrites a parameter between calls). y = sum((x * (2 relu(c))) * w), c = (1, -3) not trained, w = (1, 1) trained.
     Nodes: relu(c) (read by the scale alone: FOLD_INSIDE), 2 relu(c) (read by the product: FOLD_KEPT), the two
     products and the sum (FOLD_RUN). k = 2 relu(c) = (2, 0); y = 2 w0; dy/dw = x k = (2, 0) at every step:
     w = (0.5, 1), then (0, 1). THEN c is overwritten with (-1, 3): k = (0, 6), dy/dw = (0, 12): the second fit gives
     w = (0, -2), then (0, -5). A fold that outlived the first fit would give (-0.5, 1), then (-1, 1).
  1  THE FIT'S UPDATE. y = sum(x * relu(w)), w = (1, 1) trained: relu(w) reads a trained parameter: FOLD_RUN (all
     three nodes). dy/dw = x where w > 0 = (1, 2): w = (0.75, 0.5), then (0.5, 0). Kept from the first step, relu(w)
     would be a leaf in the second and w would stay (0.75, 0.5).
  2  THE FIT'S SCHEDULE. Case 0's program for a fit whose schedule writes c: every node FOLD_RUN (asked of
     `fold_nodes` alone: the fit itself folds nothing when it has a schedule).
  3  DECLARED STATE (lane w1218). Case 0's program with c declared state before the capture (a step operation writes
     state in place): relu(c) reads a parameter that is no weight: every node FOLD_RUN.
  4  AN IN-PLACE WRITE BY THE PROGRAM (lane w1218). Case 0's description with one more node, an embedding with max_norm
     (code 32 with two floats: it rescales its table in place; autograd/op_declared.mojo `op_lifetime`: undeclared)
     whose operands are the input and c: c may be written between relu(c) and the next step's relu(c), so every node
     is FOLD_RUN (six entries). Asked of `fold_nodes` alone: the description is not run.
  5  A CALL OF A LIBRARY FUNCTION (lane w1376; `fold_nodes_stamped`, A CALL). Case 0's description with a call of a
     function over c (code 310), one more output of it (311), relu of that output and the call's value times w. With
     the call stamped repeatable (3: read and repeatable) the call is FOLD_KEPT (the product with w reads it), its
     further output and the relu FOLD_INSIDE, the product FOLD_RUN. Stamped read alone (1), with no stamps, and with a
     stamp of the process's state (7), every one of the four is FOLD_RUN. With one more reader of the call's value that
     is none of the twelve float operations (a transpose) the value is not proved to hold float words: FOLD_RUN.
     Asked of `fold_nodes_stamped` alone: the description is not run (no library answers a function "f").
The fault arms of 3 and 4: autograd/sabotage/w1218_fold_state_parameter.patch, w1218_fold_written_parameter.patch; of 5:
autograd/sabotage/w1376_fold_call_unproved.patch.
"""
from autograd.ops_api import OpsSession
from autograd.optimizer_requests import OpsOptimizerRequest
from autograd.program_kept import keep_training
from autograd.program_optimize import fold_nodes, fold_nodes_stamped, step_record
from autograd.program_runtime import train_program_control
from autograd.rankn import ShapeN
from core.cast_in import CastIn
from sequence.exec_trait import Exec
from sequence.ops import FP
from checks.native_tests.ops_higher_common import tensor, op1, op2, scale, total, values, same_words
from checks.native_tests.core_ops_common import dims2
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, check_cases_serial, require


comptime CONSTANT_FOLD_CASES = 6

comptime _EMBEDDING = 32

comptime _MUL = 4
comptime _RELU = 6
comptime _TRANSPOSE = 13
# a call of a public function and one more output of it (autograd/op_declared.mojo OPC_FUNCTION, OPC_FUNCTION_OUTPUT)
comptime _FUNCTION = 310
comptime _FUNCTION_OUTPUT = 311


def _same_ints(got: List[Int], want: List[Int], what: String) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " entries, expected " + String(len(want)))
    for i in range(len(want)):
        require(got[i] == want[i], what + ": entry " + String(i) + " is " + String(got[i]) + ", expected "
                + String(want[i]))


def _fit_twice[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, data: List[Float32], parameter: Int,
) raises:
    """One fit of two steps of plain SGD at rate 0.25, `parameter` alone trained, as Program.fit's entry makes it."""
    var opt = s.optimizer(OpsOptimizerRequest(0, False, 0, 1, Float32(0.25), Float32(0.0), Float32(0.9), Float32(0.999),
                                              Float32(1e-8), Float32(0.0), Float32(0.1), Float32(0.0)))
    var parameters: List[Int] = [parameter]
    var srcs = List[CastIn]()
    srcs.append(CastIn.f32_c(Int(data.unsafe_ptr()), 1, 2))
    var shapes = List[ShapeN]()
    shapes.append(ShapeN.of(dims2(1, 2)))
    var curve = List[Float32](length=2, fill=Float32(0))
    keep_training(s, pid, parameters)
    _ = train_program_control(s, pid, srcs, shapes, CastIn.f32_c(0, 1, 1), 0, Float32(1.0), opt, parameters, 2, 1, False,
                              UInt64(0), FP(unsafe_from_address=Int(curve.unsafe_ptr())), 0, 0)
    _ = len(data)
    _ = len(curve)


def run_constant_fold_case[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int) raises:
    require(which >= 0 and which < CONSTANT_FOLD_CASES, "unknown constant fold case")
    var label = "constant fold case " + String(which)
    var data: List[Float32] = [1.0, 2.0]
    var ones: List[Float32] = [1.0, 1.0]
    var x = tensor(s, data, dims2(1, 2))
    var w = tensor(s, ones, dims2(1, 2))
    if which == 1:
        var y1 = total(s, op2(s, _MUL, x, op1(s, _RELU, w)))
        var ins1: List[Int] = [x]
        var outs1: List[Int] = [y1]
        var pid1 = s.capture(ins1, outs1)
        var p1 = s.program(pid1)
        var trained1 = List[Bool](length=len(p1.params), fill=True)
        var run1: List[Int] = [0, 0, 0]
        _same_ints(fold_nodes(p1, trained1, -1), run1, label + ": a node that reads a trained parameter is run every step")
        _fit_twice(s, pid1, data, w)
        var after1: List[Float32] = [0.5, 0.0]
        same_words(values(s, w, dims2(1, 2)), after1, label + ": w after two steps")
        return
    var held: List[Float32] = [1.0, -3.0]
    var c = tensor(s, held, dims2(1, 2))
    if which == 3:
        s.declare_state(c)  # (before the capture: the program records c as a state parameter)
    var k = scale(s, op1(s, _RELU, c), 2.0)
    var y = total(s, op2(s, _MUL, op2(s, _MUL, x, k), w))
    var ins: List[Int] = [x]
    var outs: List[Int] = [y]
    var pid = s.capture(ins, outs)
    var p = s.program(pid)
    var trainable = List[Bool](length=len(p.params), fill=False)
    var c_at = -1
    for j in range(len(p.params)):
        if p.params[j] == w:
            trainable[j] = True
        if p.params[j] == c:
            c_at = j
    require(c_at >= 0, label + ": c is no parameter of the captured program")
    if which == 2:
        var run2: List[Int] = [0, 0, 0, 0, 0]
        _same_ints(fold_nodes(p, trainable, c_at), run2, label + ": the schedule's parameter makes no constant")
        return
    if which == 3:
        var run3: List[Int] = [0, 0, 0, 0, 0]
        _same_ints(fold_nodes(p, trainable, -1), run3, label + ": a node that reads declared state is run every step")
        return
    if which == 4:
        # the description with a sixth node that may write c in place: an embedding with max_norm over (x, c)
        var q = p.copy()
        q.code.append(_EMBEDDING)
        q.args.append(0)
        q.args.append(-c_at - 1)
        q.fs.append(Float32(1.0))
        q.fs.append(Float32(2.0))
        q.end_node()
        var run4: List[Int] = [0, 0, 0, 0, 0, 0]
        _same_ints(fold_nodes(q, trainable, -1), run4, label + ": a parameter the program writes in place makes no constant")
        return
    if which == 5:
        # case 0's description with four more nodes, then a fifth; asked of `fold_nodes_stamped` alone: nothing is run
        var w_at = -1
        for j in range(len(p.params)):
            if p.params[j] == w:
                w_at = j
        require(w_at >= 0, label + ": w is no parameter of the captured program")
        var q5 = p.copy()
        var called = q5.n_in + q5.n_nodes()
        # a call: [format 1, a key of two words, the path's one byte "f", the arguments' two bytes "{}"]
        var call_words: List[Int] = [1, 0, 0, 1, 102, 2, 123, 125]
        q5.code.append(_FUNCTION)
        q5.args.append(-c_at - 1)
        for i in range(len(call_words)):
            q5.ints.append(call_words[i])
        q5.end_node()
        q5.code.append(_FUNCTION_OUTPUT)
        q5.args.append(called)
        q5.ints.append(1)
        q5.end_node()
        q5.code.append(_RELU)
        q5.args.append(called + 1)
        q5.end_node()
        q5.code.append(_MUL)
        q5.args.append(called)
        q5.args.append(-w_at - 1)
        q5.end_node()
        var record5 = step_record(q5, trainable)
        var declared: List[Int] = [0, 0, 0, 0, 0, 3, 0, 0, 0]
        var folded: List[Int] = [2, 1, 0, 0, 0, 1, 2, 2, 0]
        _same_ints(fold_nodes_stamped(q5, record5, -1, declared), folded,
                   label + ": a repeatable call of an untrained weight is constant, with its further output")
        var silent: List[Int] = [0, 0, 0, 0, 0, 1, 0, 0, 0]
        var as_before: List[Int] = [2, 1, 0, 0, 0, 0, 0, 0, 0]
        _same_ints(fold_nodes_stamped(q5, record5, -1, silent), as_before,
                   label + ": a call whose function declares nothing is run every step")
        var none = List[Int]()
        _same_ints(fold_nodes_stamped(q5, record5, -1, none), as_before, label + ": without stamps no call is constant")
        var worldly: List[Int] = [0, 0, 0, 0, 0, 7, 0, 0, 0]
        _same_ints(fold_nodes_stamped(q5, record5, -1, worldly), as_before,
                   label + ": a description with a call of the process's state keeps every call running")
        # one more reader of the call's value that is none of the twelve float operations: a transpose
        q5.code.append(_TRANSPOSE)
        q5.args.append(called)
        q5.end_node()
        var record5b = step_record(q5, trainable)
        var declared_b: List[Int] = [0, 0, 0, 0, 0, 3, 0, 0, 0, 0]
        var unproved: List[Int] = [2, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        _same_ints(fold_nodes_stamped(q5, record5b, -1, declared_b), unproved,
                   label + ": a call whose value another operation reads is not proved to hold float words")
        return
    # relu(c): inside (2); 2 relu(c): kept (1); the products and the sum: run (0)
    var kinds: List[Int] = [2, 1, 0, 0, 0]
    _same_ints(fold_nodes(p, trainable, -1), kinds, label + ": the fit's constants")
    _fit_twice(s, pid, data, w)
    var first: List[Float32] = [0.0, 1.0]
    same_words(values(s, w, dims2(1, 2)), first, label + ": w after the first fit")
    # c is overwritten between the fits (what load_weights, set_params and a loaded state do to a parameter)
    var other: List[Float32] = [-1.0, 3.0]
    s._overwrite(s._slot(c), CastIn.f32_c(Int(other.unsafe_ptr()), 1, 2), "constant fold check")
    _ = len(other)
    _fit_twice(s, pid, data, w)
    var second: List[Float32] = [0.0, -5.0]
    same_words(values(s, w, dims2(1, 2)), second, label + ": w after the second fit, c overwritten between them")


# The host column: each case on its own host session, the cases across host cores. The device column: DeviceExec shares
# sequence_ctx() and its pool, so the cases run one after another (as autograd_chain_fusion's).
def test_constant_fold() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var s = OpsSession[HostExec](HostExec(), False)
            try:
                run_constant_fold_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases("constant_fold", CONSTANT_FOLD_CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var s = OpsSession[DeviceExec](DeviceExec(), False)
            try:
                run_constant_fold_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases_serial("constant_fold", CONSTANT_FOLD_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
