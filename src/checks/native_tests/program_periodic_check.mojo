# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# oracle-invariant: mojolearn.Program.fit
"""PROGRAM.FIT ON ARRAYS WITH CHECKPOINT_EVERY (lane driver-gaps, 2026-12-08): autograd/program_runtime.mojo's
PERIODIC instance and THE ARRAY POSITION (autograd/program_training_checkpoint.mojo, record version 3), on the host
column, with expectations derived by hand (exact float32 values).

The program: pred = x @ w, one input x (4, 1), one parameter w (1, 1) = 0.5, loss mse against y, plain SGD
lr 0.0625, batch_size 1, no shuffle (each epoch's order 0, 1, 2, 3), 2 epochs. x = [1, 2, 3, 1], y = [1, 0, 2, 3];
each step w -= 0.0625 * 2 (x w - y) x, every word exact in float32:
  epoch 0: 0.5 -> 0.5625 -> 0.28125 -> 0.71484375 -> 1.00048828125;
  epoch 1: -> 1.00042724609375 -> 0.500213623046875 -> (two more steps).

  0  THE PERIODS: checkpoint_every=3 writes twice in 8 batches: after batch 2 of epoch 0 (position: epoch 0, next
     batch 3) and after batch 1 of epoch 1 (epoch 1, next batch 2).
  1  THE RESUME: the file holds the second period (w = 0.500213623046875, epoch 1, batch 2, the order's words
     4 / 1 / False / 0); a FRESH session loads it (program_training_load) and a fit with array_first = 2 and
     epochs = 1 trains batches 2 and 3 of epoch 1: the uninterrupted run's last word, bit for bit. A resume with
     another batch_size is refused in words (ProgramArrayPosition.refuse).
  2  VERSION 2'S FORM STILL LOADS: a file written without a position (program_training_save) loads with none.

FAIL-PROOF EDIT (registered fault arm, tools/identity_lanes/native_faults.checks): autograd/sabotage/
driver_gaps_array_position_lost.patch: a resumed fit restarts its epoch at batch 0 (four batches of epoch 1 from
the checkpoint's word, not two): case 1's resumed word differs from the uninterrupted one.
"""
from std.ffi import c_int, external_call
from std.testing import TestSuite
from sequence.exec import HostExec
from sequence.ops import FP, OPT_SGD
from core.hostptr import f32_ptr
from core.cast_in import CastIn
from autograd.rankn import ShapeN
from autograd.ops_api import OpsSession, ops_session, ops_session_open, ops_session_close, OPS_HOST, OPS_MATMUL
from autograd.optimizer_requests import OpsOptimizerRequest, OpsOptimizerExtras
from autograd.batch_source import ProgramTrainingSource
from autograd.program_runtime import train_program_control, ProgramFitPeriod
from autograd.program_training_checkpoint import (
    program_training_save, program_training_save_at, program_training_load, ProgramArrayPosition,
)
from checks.native_tests.ops_higher_common import tensor
from checks.native_tests.testsuite_cases import check_cases, require, CPU_COLUMN_BUILD

comptime CHECK_CASES = 3


struct _Record(Movable):
    """What the test's period writer saw: the positions, and the file it wrote."""
    var epochs: List[Int]
    var batches: List[Int]

    def __init__(out self):
        self.epochs = List[Int]()
        self.batches = List[Int]()


def _period_writer(address: Int) abi("C") -> Int:
    """The test's period writer: the product's builder (program_training_save_at) with THE ARRAY POSITION the loop
    set (the session member's writer's body), and the position recorded in the `_Record` at the period's
    `context`."""
    var per = UnsafePointer[ProgramFitPeriod, MutUntrackedOrigin](unsafe_from_address=address)
    try:
        var position = ProgramArrayPosition()
        if per[].batch > 0:
            position.present = True
            position.epoch = per[].epoch
            position.batch = per[].batch
            position.rows = per[].rows
            position.batch_size = per[].batch_size
            position.shuffle = per[].shuffle
            position.seed = per[].seed
        var none = ProgramTrainingSource()
        _ = program_training_save_at[HostExec, OPS_HOST](per[].sid, per[].pid, per[].optimizer, per[].path, none,
                                                         position)
        per[].written += 1
        var rec = UnsafePointer[_Record, MutUntrackedOrigin](unsafe_from_address=per[].context)
        rec[].epochs.append(per[].epoch)
        rec[].batches.append(per[].batch)
        return 0
    except error:
        per[].error = String(error)
        return 1


def _dir(unit: Int) raises -> String:
    var pid = Int(external_call["getpid", c_int]())
    var path = String("/tmp/mojolearn-program-periodic-") + String(pid) + "-" + String(unit)
    # The standard library's own signature (std.os.mkdir declares mkdir as (pointer, Int) -> Int32): one program holds
    # ONE declaration of a C symbol; c_int for the mode failed at lowering ("existing function with conflicting
    # signature", native checks at de88929710) once the closure also reached std.os.mkdir.
    _ = external_call["mkdir", c_int](path.as_c_string_slice().unsafe_ptr(), Int(448))
    return path


def _sgd() -> OpsOptimizerRequest:
    return OpsOptimizerRequest(OPT_SGD, False, 0, 1, Float32(0.0625), Float32(0), Float32(0.9), Float32(0.999),
                               Float32(1e-8), Float32(0), Float32(0.1), Float32(0))


def _extras() -> OpsOptimizerExtras:
    return OpsOptimizerExtras(Float32(0.99), False, Float32(0), Float32(0), Float32(0), Float32(0))


def _model(mut s: OpsSession[HostExec]) raises -> Tuple[Int, Int, Int]:
    """(program, optimizer, w): pred = x @ w."""
    var w_v: List[Float32] = [0.5]
    var w = tensor(s, w_v, [1, 1])
    var x = tensor(s, List[Float32](length=4, fill=0), [4, 1])
    var pred = s.op(OPS_MATMUL, [x, w], List[Int](), List[Float32]())
    var ins: List[Int] = [x]
    var outs: List[Int] = [pred]
    var pid = s.capture(ins, outs)
    var opt = s.optimizer_with(_sgd(), _extras())
    return (pid, opt, w)


def _fit(mut s: OpsSession[HostExec], pid: Int, opt: Int, params: List[Int], epochs: Int, period: Int,
         first: Int) raises:
    var xs: List[Float32] = [1.0, 2.0, 3.0, 1.0]
    var ys: List[Float32] = [1.0, 0.0, 2.0, 3.0]
    var srcs: List[CastIn] = [CastIn.f32_c(Int(xs.unsafe_ptr()), 4, 1)]
    var shapes: List[ShapeN] = [ShapeN.of([4, 1])]
    var curve = List[Float32](length=epochs, fill=Float32(0))
    _ = train_program_control(s, pid, srcs, shapes, CastIn.f32_c(Int(ys.unsafe_ptr()), 4, 1), 1, Float32(1.0),
                              opt, params, epochs, 1, False, 0, FP(unsafe_from_address=Int(curve.unsafe_ptr())),
                              0, 0, Float32(0), 0, 0, List[Int](), 0, False, period, first)
    _ = len(xs)
    _ = len(ys)
    _ = len(curve)


def _w(mut s: OpsSession[HostExec], h: Int) raises -> Float32:
    var out = List[Float32](length=1, fill=0)
    s.download(h, f32_ptr(Int(out.unsafe_ptr())))
    return out[0]


def run_case(which: Int) raises:
    var root = _dir(which)
    var file = root + "/train.ckpt"
    var sid = ops_session_open[HostExec, OPS_HOST](HostExec(), False)
    var record = _Record()
    var straight = Float32(0)  # the uninterrupted run's last word
    try:
        var s = ops_session[HostExec, OPS_HOST](sid)
        var m = _model(s[])
        var params: List[Int] = [m[2]]
        if which == 2:
            # a file without a position (the boundary form): it loads with no position
            _ = program_training_save[HostExec, OPS_HOST](sid, m[0], m[1], file, ProgramTrainingSource())
        else:
            var period = ProgramFitPeriod()
            period.call.append(_period_writer)
            period.every = 3
            period.sid = sid
            period.pid = m[0]
            period.optimizer = m[1]
            period.path = file
            period.rows = 4
            period.batch_size = 1
            period.shuffle = False
            period.seed = 0
            period.context = Int(UnsafePointer(to=record))
            _fit(s[], m[0], m[1], params, 2, Int(UnsafePointer(to=period)), 0)
            require(period.written == 2, "checkpoint_every=3 in 8 batches wrote " + String(period.written)
                    + " checkpoints, not 2")
            require(record.epochs == [0, 1] and record.batches == [3, 2],
                    "the periods stand at (epoch, batch) (0, 3) and (1, 2)")
            straight = _w(s[], m[2])
    except error:
        ops_session_close[HostExec, OPS_HOST](sid)
        raise error
    ops_session_close[HostExec, OPS_HOST](sid)
    if which == 0:
        return
    # the fresh side: a new session loads the file
    var fresh = ops_session_open[HostExec, OPS_HOST](HostExec(), False)
    try:
        var loaded = program_training_load[HostExec, OPS_HOST](fresh, file, ProgramTrainingSource())
        var s = ops_session[HostExec, OPS_HOST](fresh)
        if which == 2:
            require(not loaded.array.present, "a file without a position loads with none")
        else:
            require(loaded.array.present and loaded.array.epoch == 1 and loaded.array.batch == 2
                    and loaded.array.rows == 4 and loaded.array.batch_size == 1 and not loaded.array.shuffle
                    and loaded.array.seed == 0, "the loaded position is epoch 1, batch 2, rows 4, batch_size 1, "
                    + "no shuffle, seed 0")
            require(_w(s[], loaded.params[0]) == Float32(0.500213623046875), "the checkpoint holds w = "
                    + String(_w(s[], loaded.params[0])) + ", not 0.500213623046875")
            var refusal = String("")
            try:
                loaded.array.refuse(4, 2, False, 0, 1)
            except problem:
                refusal = String(problem)
            require(refusal.find("continue it with the same rows, batch_size, shuffle and seed") >= 0,
                    "another batch_size is refused in words, got '" + refusal + "'")
            _fit(s[], loaded.program, loaded.optimizer, loaded.params, 1, 0, loaded.array.batch)
            require(_w(s[], loaded.params[0]) == straight, "the resumed run ends at w = "
                    + String(_w(s[], loaded.params[0])) + ", not the uninterrupted " + String(straight))
    except error:
        ops_session_close[HostExec, OPS_HOST](fresh)
        raise error
    ops_session_close[HostExec, OPS_HOST](fresh)


def test_program_periodic() raises:
    comptime if CPU_COLUMN_BUILD:
        def task(unit: Int) raises:
            run_case(unit)

        check_cases("program_periodic_check", CHECK_CASES, task)


def main() raises:
    var suite = TestSuite()
    suite.test[test_program_periodic]()
    suite^.run()
