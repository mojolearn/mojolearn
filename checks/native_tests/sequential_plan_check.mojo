# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# oracle-invariant: mojolearn.Sequential.fit
"""SEQUENTIAL'S FIT PLAN (lane dist-train, 2026-12-07): autograd/model.mojo's PLANNED instance on the host column
(THE FIT PLAN, autograd/model_fit_plan.mojo), with expectations derived by hand (exact float32 values).

The model: one linear unit on one feature (parameters [w, b], given as 0, 0), mse, SGD.

  0  LOGICAL SHARDS (THE DEVICE-COUNT RULE): x = [1, 2, 3, 1], y = [1, 0, 2, 3], one batch of 4 rows, L = 3:
     shards rows [0,1), [1,2), [2,4) with fold weights 1/4, 1/4, 1/2 (rows / batch). Shard gradients of the mean
     squared error at w = b = 0 (residuals -1, 0, -2, -3): (dw, db) = (-2, -2), (0, 0), (mean(-12, -6),
     mean(-4, -6)) = (-9, -5); folded in order: dw = -2/4 + 0 - 9/2 = -5, db = -2/4 + 0 - 5/2 = -3 (the full
     batch's gradient, exact here); SGD lr 0.5: w = 2.5, b = 1.5.
  1  L = 1 IS THE ONE-BATCH FIT: the same data, the planned fit with one logical shard and the fit without a plan
     give the same words ([2.5, 1.5] both).
  2  THE ARRAY POSITION: 4 rows, batch 1, 2 epochs, SGD lr 0.125 momentum 0.5. A fit with a checkpoint period of
     6 batches (the test's hook snapshots the state it is handed, after step 6: epoch 1, next batch 2) resumed
     with epochs=1 ends with the uninterrupted fit's parameters and momentum buffer, word for word.

FAIL-PROOF EDITS (registered fault arms, tools/identity_lanes/native_faults.checks):
- autograd/sabotage/dist_train_mean_of_means.patch: each shard weighted 1 / S (the mean of the shard means, Andrew's
  "never an average of per-microbatch means"): case 0 reads w = 1.8333334.
- autograd/sabotage/dist_train_position_lost.patch: a resumed epoch restarts at batch 0: case 2 differs.
"""
from std.testing import TestSuite
from std.memory import unsafe_memcpy
from checks.native_tests.testsuite_cases import check_cases, require, CPU_COLUMN_BUILD
from core.cast_in import CastIn
from sequence.exec import HostExec
from sequence.ops import FP, OPT_SGD
from autograd.model import FIT_STATE_WORDS, FS_EPOCH, FS_ARRAY_BATCH, IP64, model_fit_state
from autograd.model_execution import model_counts_native, model_fit_setup
from autograd.model_fit_plan import FitPlan, FitCheckpointHook

comptime CHECK_CASES = 3


struct _Snap(Movable):
    """What the test hook copies out of the fit at its period."""
    var p: List[Float32]
    var m: List[Float32]
    var v: List[Float32]
    var st: List[Int64]
    var calls: Int

    def __init__(out self, n: Int):
        self.p = List[Float32](length=n, fill=Float32(0))
        self.m = List[Float32](length=n, fill=Float32(0))
        self.v = List[Float32](length=n, fill=Float32(0))
        self.st = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
        self.calls = 0


def _snap_hook(address: Int) abi("C") -> Int:
    """The test's checkpoint writer: copies the arrays the fit names (params, m, v, the state) into the snapshot
    whose address the hook's `classes[0]` holds (`classes[1]` the parameter count)."""
    var h = UnsafePointer[FitCheckpointHook, MutUntrackedOrigin](unsafe_from_address=address)
    var s = UnsafePointer[_Snap, MutUntrackedOrigin](unsafe_from_address=h[].classes[0])
    var n = h[].classes[1]
    unsafe_memcpy(dest=s[].p.unsafe_ptr(), src=FP(unsafe_from_address=h[].addrs[0]), count=n)
    unsafe_memcpy(dest=s[].m.unsafe_ptr(), src=FP(unsafe_from_address=h[].addrs[1]), count=n)
    unsafe_memcpy(dest=s[].v.unsafe_ptr(), src=FP(unsafe_from_address=h[].addrs[2]), count=n)
    unsafe_memcpy(dest=s[].st.unsafe_ptr(), src=IP64(unsafe_from_address=h[].addrs[3]), count=FIT_STATE_WORDS)
    s[].calls += 1
    return 0


def _prog() -> List[Int]:
    # a version-1 description: one linear layer of one unit on one feature (code 1, units 1, bias 1)
    var prog: List[Int] = [1, 1, 1, 1, 1, 1, 0]
    return prog^


def _ip(rows: Int, batch: Int, epochs: Int, init: Int, resume: Int) -> List[Int]:
    # [rows, mse, dense target, sgd, flags, constant schedule, step 1, batch, epochs, no shuffle, seed 0 0,
    #  patience 0, init, resume]
    var ip: List[Int] = [rows, 0, 0, OPT_SGD, 0, 0, 1, batch, epochs, 0, 0, 0, 0, init, resume]
    return ip^


def _fp(lr: Float64, momentum: Float64) -> List[Float64]:
    var fp: List[Float64] = [lr, momentum, 0.0, 1e-8, 0.0, 0.0, 0.0, 0.1, 1.0, 0.0]
    return fp^


def _fit(x: List[Float32], y: List[Float32], batch: Int, epochs: Int, lr: Float64, momentum: Float64,
         mut params: List[Float32], mut m: List[Float32], mut v: List[Float32], mut st: List[Int64], resume: Bool,
         plan: Int) raises:
    var rows = len(x)
    var setup = model_fit_setup(_prog(), _ip(rows, batch, epochs, 0, 1 if resume else 0), _fp(lr, momentum))
    var ex = HostExec()
    var curve = List[Float32](length=Int(st[FS_EPOCH]) + epochs + 1, fill=Float32(0))
    var prev = List[Float32](length=Int(st[FS_EPOCH]) + 1, fill=Float32(0))
    _ = model_fit_state(ex, setup.spec, setup.cfg, CastIn.f32_c(Int(x.unsafe_ptr()), rows, 1),
                        CastIn.f32_c(Int(y.unsafe_ptr()), rows, 1), rows, FP(unsafe_from_address=Int(params.unsafe_ptr())),
                        FP(unsafe_from_address=Int(curve.unsafe_ptr())), FP(unsafe_from_address=Int(m.unsafe_ptr())),
                        FP(unsafe_from_address=Int(v.unsafe_ptr())), IP64(unsafe_from_address=Int(st.unsafe_ptr())),
                        FP(unsafe_from_address=Int(prev.unsafe_ptr())), resume, plan=plan)
    _ = len(curve)
    _ = len(prev)
    _ = len(x)
    _ = len(y)


def _same(got: List[Float32], want: List[Float32], what: String) raises:
    require(len(got) == len(want), what + ": length " + String(len(got)) + ", want " + String(len(want)))
    for i in range(len(want)):  # driver-loop: over the expected words
        require(got[i] == want[i], what + "[" + String(i) + "] = " + String(got[i]) + ", want " + String(want[i]))


def _two() -> List[Float32]:
    return List[Float32](length=2, fill=Float32(0))


def _sharded(shards: Int) raises -> List[Float32]:
    var x: List[Float32] = [1.0, 2.0, 3.0, 1.0]
    var y: List[Float32] = [1.0, 0.0, 2.0, 3.0]
    var p = _two()
    var m = _two()
    var v = _two()
    var st = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
    var plan = FitPlan(shards, 0, 0)
    _fit(x, y, 4, 1, 0.5, 0.0, p, m, v, st, False, Int(UnsafePointer(to=plan)) if shards > 0 else 0)
    _ = plan.logical_shards
    return p^


def run_case(which: Int) raises:
    var n_params = model_counts_native(_prog(), [0.0])[0]
    require(n_params == 2, "the fixture model has " + String(n_params) + " parameters, not 2")
    if which == 0:
        _same(_sharded(3), [Float32(2.5), Float32(1.5)], "three logical shards")
    elif which == 1:
        _same(_sharded(1), _sharded(0), "one logical shard against the one-batch fit")
        _same(_sharded(0), [Float32(2.5), Float32(1.5)], "the one-batch fit")
    else:
        var x: List[Float32] = [1.0, 2.0, 3.0, 1.0]
        var y: List[Float32] = [1.0, 0.0, 2.0, 3.0]
        # the uninterrupted run: two epochs of four batches
        var p = _two()
        var m = _two()
        var v = _two()
        var st = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
        _fit(x, y, 1, 2, 0.125, 0.5, p, m, v, st, False, 0)
        # the same run with a period of 6 batches: the hook's snapshot is the state after step 6
        var snap = _Snap(2)
        var hook = FitCheckpointHook()
        hook.call.append(_snap_hook)
        hook.classes = [Int(UnsafePointer(to=snap)), 2]
        var p2 = _two()
        var m2 = _two()
        var v2 = _two()
        var st2 = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
        hook.addrs = [Int(p2.unsafe_ptr()), Int(m2.unsafe_ptr()), Int(v2.unsafe_ptr()), Int(st2.unsafe_ptr()), 0]
        var plan = FitPlan(0, 6, Int(UnsafePointer(to=hook)))
        _fit(x, y, 1, 2, 0.125, 0.5, p2, m2, v2, st2, False, Int(UnsafePointer(to=plan)))
        _ = plan.every
        _ = hook.written
        require(snap.calls == 1, "the period of 6 batches in 8 wrote " + String(snap.calls) + " checkpoints, not 1")
        require(snap.st[FS_EPOCH] == 1 and snap.st[FS_ARRAY_BATCH] == 2,
                "the checkpoint's position is epoch " + String(snap.st[FS_EPOCH]) + " batch "
                + String(snap.st[FS_ARRAY_BATCH]) + ", not epoch 1 batch 2")
        _same(p2, p, "the checkpointed run's parameters")
        # the resume from the snapshot: the rest of epoch 1
        _fit(x, y, 1, 1, 0.125, 0.5, snap.p, snap.m, snap.v, snap.st, True, 0)
        _same(snap.p, p, "the resumed parameters")
        _same(snap.m, m, "the resumed momentum buffer")
        require(snap.st[FS_ARRAY_BATCH] == 0 and snap.st[FS_EPOCH] == 2, "the resumed fit ends at epoch 2, batch 0")


def test_sequential_plan() raises:
    comptime if CPU_COLUMN_BUILD:
        def task(unit: Int) raises:
            run_case(unit)

        check_cases("sequential_plan_check", CHECK_CASES, task)


def main() raises:
    var suite = TestSuite()
    suite.test[test_sequential_plan]()
    suite^.run()
