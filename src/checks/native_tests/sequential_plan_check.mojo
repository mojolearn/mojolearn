# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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

Lane driver-gaps (2026-12-08), the same model and data:
  3  TRAIN_STEP WITH A PLAN (the stepped planned instance, model_step_state(plan=)): one step on the 4 rows with
     L = 3 gives case 0's words [2.5, 1.5], and its loss word is the shards' folded curve words over the 4 rows:
     (1 x 1 + 0 x 1 + 6.5 x 2) / 4 = 3.5 (the batch's mean squared error, 1, 0, 4, 9).
  4  A FIT FROM A BATCH SOURCE WITH A PLAN (the streamed planned instance, model_fit_state_source(plan=)): the 4
     records written as one shard (steps x, targets y, every record one step of one feature), batch 4, no shuffle:
     L = 3 gives [2.5, 1.5], as the source fit without a plan does (each shard's fold is exact in float32 here, so
     the row order inside the batch cannot move a word).
  (THE REFUSED KINDS, removed by audit-driver 2026-12-08 with the refusal: the fused block kinds' kernel stores
     are one entry a device context, placed per rank; a two-GPU run checks them, not this CPU check.)
  5  THE SCALER OVER A PLAN (lane w1065): case 0 under a scale of 1024 (a power of two: exact) gives its words and
     counts one step toward the growth. Two shards of one row, x = [1, 1e30], y = 0, w = 0.5, b = 0.25: the second's
     gradient 2 (0.5e30 + 0.25) 1e30 is infinite, so no parameter and no momentum moves and the scale is 512. Case 2's
     run with a scale of 4 that doubles every 7 finite steps: after 6 steps the checkpoint holds 4 and the count 6; the
     resumed fit's first step is the 7th, so it ends as the uninterrupted one: scale 8, count 1, the same words.

THE CASES RUN ONE AFTER ANOTHER (native-fix3, 2026-12-09; native checks 7ac34d9032 and 5767d8c673: rc 139 in the
allocator under List._realloc under Tape._record inside the shard waves, the five cases on the host pool at once). The
likely cause was this check's own: cases 3 and 4 (`_stepped`, `_streamed`) handed m, v and st to the fit by address
with no later named use, so Mojo could free them before the fit wrote them (AGENTS.md part 6): a write into freed
heap memory that another case's allocation then trips over; they are named after the calls now (audit native-fix3).
Serial stays: a Sequential state does not answer MOJOLEARN_GIL_FREE, so the product's rule is one such call at a time
per process (capi/mojolearn_core.h THREADS: "a kind WITHOUT it is called under ONE PROCESS-WIDE ADAPTER LOCK"; every
adapter takes that lock, the C entry takes none). This check calls the fit below the C entry and tests the plan's
words, not concurrency, so it keeps the library's rule; five cases of four rows each cost milliseconds serially.

FAIL-PROOF EDITS (registered fault arms, tools/identity_lanes/native_faults.checks):
- autograd/sabotage/dist_train_mean_of_means.patch: each shard weighted 1 / S (the mean of the shard means, Andrew's
  "never an average of per-microbatch means"): case 0 reads w = 1.8333334.
- autograd/sabotage/dist_train_position_lost.patch: a resumed epoch restarts at batch 0: case 2 differs.
- autograd/sabotage/driver_gaps_step_loss.patch: the planned step's loss word is not divided by the batch's rows:
  case 3 reads 14.
"""
from std.ffi import c_int, external_call
from std.testing import TestSuite
from std.memory import bitcast, unsafe_memcpy
from checks.native_tests.testsuite_cases import check_cases_serial, require, CPU_COLUMN_BUILD
from core.cast_in import CastIn
from training.byte_checkpoint_native_run import byte_file_write, ByteCheckpointWriteFailure
from sequence.exec import HostExec
from sequence.ops import FP, OPT_SGD
from autograd.fit_state_words import FIT_STATE_WORDS, FS_AMP, FS_EPOCH, FS_ARRAY_BATCH, IP64
from autograd.model import model_fit_state, model_step_state, model_fit_state_source, STEP_PART_STEP
from core.batch_source_spec import BatchSourceSpec
from autograd.batch_source import BS_FIELD_STEPS, BS_FIELD_TARGETS, batch_source_open
from autograd.model_execution import model_counts_native, model_fit_setup
from autograd.model_fit_plan import FitPlan, FitCheckpointHook

comptime CHECK_CASES = 6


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
    var h = Pointer[FitCheckpointHook, MutUntrackedOrigin](unsafe_from_address=address)
    var s = Pointer[_Snap, MutUntrackedOrigin](unsafe_from_address=h[].classes[0])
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
         plan: Int, scale: Float32 = 0.0, interval: Int = 1) raises:
    """`scale` > 0 (case 5): the fit runs under a gradient scaler of that initial scale and growth interval."""
    var rows = len(x)
    var setup = model_fit_setup(_prog(), _ip(rows, batch, epochs, 0, 1 if resume else 0), _fp(lr, momentum))
    if scale > Float32(0):
        setup.cfg.amp.scaler = True
        setup.cfg.amp.init_scale = scale
        setup.cfg.amp.growth_interval = interval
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
    _fit(x, y, 4, 1, 0.5, 0.0, p, m, v, st, False, Int(Pointer(to=plan)) if shards > 0 else 0)
    _ = plan.logical_shards
    return p^


def _stepped(shards: Int, mut loss: List[Float32]) raises -> List[Float32]:
    """Case 3: one train_step of the 4 rows (batch 4) on the stepped planned instance with L = `shards`."""
    var x: List[Float32] = [1.0, 2.0, 3.0, 1.0]
    var y: List[Float32] = [1.0, 0.0, 2.0, 3.0]
    var p = _two()
    var m = _two()
    var v = _two()
    var st = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
    var setup = model_fit_setup(_prog(), _ip(4, 4, 1, 0, 0), _fp(0.5, 0.0))
    var ex = HostExec()
    var plan = FitPlan(shards, 0, 0)
    _ = model_step_state(ex, setup.spec, setup.cfg, CastIn.f32_c(Int(x.unsafe_ptr()), 4, 1),
                         CastIn.f32_c(Int(y.unsafe_ptr()), 4, 1), 4, FP(unsafe_from_address=Int(p.unsafe_ptr())),
                         FP(unsafe_from_address=Int(m.unsafe_ptr())), FP(unsafe_from_address=Int(v.unsafe_ptr())),
                         IP64(unsafe_from_address=Int(st.unsafe_ptr())), False, None, None, 0, STEP_PART_STEP,
                         Int(loss.unsafe_ptr()), 0, 0, Int(Pointer(to=plan)))
    _ = plan.logical_shards
    _ = len(x)
    _ = len(y)
    # audit native-fix3 A: the step WRITES m, v and st through their addresses; their last named use was the argument
    # list, so Mojo could free them before the step wrote them (AGENTS.md part 6): a write into freed heap memory, the
    # likely cause of the crash in the allocator under Tape._record of another case
    _ = len(m)
    _ = len(v)
    _ = len(st)
    return p^


def _put(path: String, bytes: List[UInt8]) raises:
    var failure = ByteCheckpointWriteFailure()
    byte_file_write(path, Int(bytes.unsafe_ptr()), len(bytes), failure)


def _npy(descr: String, shape: String, payload_address: Int, payload_bytes: Int) -> List[UInt8]:
    """A version 1.0 .npy file as numpy.save writes it (checks/native_tests/batch_source.mojo's form)."""
    var text = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape + ", }"
    var length = text.byte_length() + 1
    while (10 + length) % 64 != 0:  # driver-loop: over header padding bytes
        length += 1
    var out = List[UInt8]()
    var magic: List[UInt8] = [0x93, 78, 85, 77, 80, 89, 1, 0]
    out.extend(magic^)
    out.append(UInt8(length & 255))
    out.append(UInt8(length >> 8))
    for b in text.as_bytes():  # driver-loop: over header bytes
        out.append(b)
    while len(out) < 10 + length - 1:  # driver-loop: over header padding bytes
        out.append(32)
    out.append(10)
    var src = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=payload_address)
    for k in range(payload_bytes):  # driver-loop: over payload bytes (a tiny fixture)
        out.append(src[k])
    return out^


def _source_root(steps: List[Float32], targets: List[Float32], tag: String) raises -> String:
    """Case 4's fixture: one shard of the 4 records (one step of one feature each) with their targets."""
    var pid = Int(external_call["getpid", c_int]())
    var root = String("/tmp/mojolearn-sequential-plan-") + String(pid) + "-" + tag
    # The standard library's own signature (std.os.mkdir declares mkdir as (pointer, Int) -> Int32): one program holds
    # ONE declaration of a C symbol; c_int for the mode failed at lowering ("existing function with conflicting
    # signature", native checks at de88929710) since the closure also reaches std.os.mkdir.
    _ = external_call["mkdir", c_int](root.as_c_string_slice().unsafe_ptr(), Int(448))
    var offsets: List[Int] = [0, 1, 2, 3, 4]
    _put(root + "/part0.steps.npy", _npy("<f4", "(4, 1)", Int(steps.unsafe_ptr()), 16))
    _put(root + "/part0.targets.npy", _npy("<f4", "(4, 1)", Int(targets.unsafe_ptr()), 16))
    _put(root + "/part0.offsets.npy", _npy("<i8", "(5,)", Int(offsets.unsafe_ptr()), 40))
    _ = len(steps)
    _ = len(targets)
    _ = len(offsets)
    var index = String("mojolearn-batch-shards v1\nshard part0\n")
    var bytes = List[UInt8]()
    for b in index.as_bytes():  # driver-loop: over the index's bytes
        bytes.append(b)
    _put(root + "/index.txt", bytes)
    return root


def _streamed(root: String, shards: Int) raises -> List[Float32]:
    """Case 4: one pass over the source (batch 4) on the streamed instance, planned with L = `shards` (0: none)."""
    var spec = BatchSourceSpec()
    spec.path = root
    spec.batch = 4
    spec.inputs = [BS_FIELD_STEPS]
    spec.target = BS_FIELD_TARGETS
    spec.shuffle = False
    spec.seed = 0
    spec.bucket = 1
    var src = batch_source_open(spec^)
    var p = _two()
    var m = _two()
    var v = _two()
    var st = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
    var curve = List[Float32](length=2, fill=Float32(0))
    var prev = List[Float32](length=1, fill=Float32(0))
    var at = List[Int64](length=2, fill=Int64(0))
    var setup = model_fit_setup(_prog(), _ip(4, 4, 1, 0, 0), _fp(0.5, 0.0))
    var ex = HostExec()
    var plan = FitPlan(shards, 0, 0)
    _ = model_fit_state_source(ex, setup.spec, setup.cfg, src, 0, FP(unsafe_from_address=Int(p.unsafe_ptr())),
                               FP(unsafe_from_address=Int(curve.unsafe_ptr())),
                               FP(unsafe_from_address=Int(m.unsafe_ptr())), FP(unsafe_from_address=Int(v.unsafe_ptr())),
                               IP64(unsafe_from_address=Int(st.unsafe_ptr())),
                               FP(unsafe_from_address=Int(prev.unsafe_ptr())), False, 0, 0, Int(at.unsafe_ptr()),
                               None, Int(Pointer(to=plan)) if shards > 0 else 0)
    _ = plan.logical_shards
    _ = len(curve)
    _ = len(prev)
    _ = len(at)
    # audit native-fix3 A: written through their addresses by the source fit (see `_stepped`)
    _ = len(m)
    _ = len(v)
    _ = len(st)
    src.close()
    return p^


def _scale_of(st: List[Int64]) -> Float32:
    """The scale a scaled fit left in its training state (autograd/model.mojo FS_AMP + 1: a float32 word)."""
    return bitcast[DType.float32](UInt32(Int(st[FS_AMP + 1]) & 0xFFFFFFFF))


def _scaled() raises:
    """Case 5 (module note)."""
    var x: List[Float32] = [1.0, 2.0, 3.0, 1.0]
    var y: List[Float32] = [1.0, 0.0, 2.0, 3.0]
    var p = _two()
    var m = _two()
    var v = _two()
    var st = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
    var plan = FitPlan(3, 0, 0)
    _fit(x, y, 4, 1, 0.5, 0.0, p, m, v, st, False, Int(Pointer(to=plan)), 1024.0, 100)
    _same(p, [Float32(2.5), Float32(1.5)], "three logical shards under a scale of 1024")
    require(_scale_of(st) == Float32(1024) and st[FS_AMP + 2] == 1, "one finite step counts 1 toward the growth")
    # two shards of one row, the second's gradient infinite
    var xi: List[Float32] = [1.0, 1.0e30]
    var yi: List[Float32] = [0.0, 0.0]
    var pi: List[Float32] = [0.5, 0.25]
    var mi = _two()
    var vi = _two()
    var sti = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
    var two = FitPlan(2, 0, 0)
    _fit(xi, yi, 2, 1, 0.5, 0.5, pi, mi, vi, sti, False, Int(Pointer(to=two)), 1024.0, 100)
    _same(pi, [Float32(0.5), Float32(0.25)], "the parameters after a step with an infinite shard")
    _same(mi, _two(), "the momentum buffer after a step with an infinite shard")
    require(_scale_of(sti) == Float32(512) and sti[FS_AMP + 2] == 0 and sti[FS_AMP + 3] == 0,
            "a skipped step halves the scale and is not a taken step")
    # the array position: eight steps, a checkpoint after six, resumed for two
    var q = _two()
    var qm = _two()
    var qv = _two()
    var qst = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
    _fit(x, y, 1, 2, 0.125, 0.5, q, qm, qv, qst, False, 0, 4.0, 7)
    require(_scale_of(qst) == Float32(8) and qst[FS_AMP + 2] == 1, "the seventh finite step doubles the scale")
    var snap = _Snap(2)
    var hook = FitCheckpointHook()
    hook.call.append(_snap_hook)
    hook.classes = [Int(Pointer(to=snap)), 2]
    var p2 = _two()
    var m2 = _two()
    var v2 = _two()
    var st2 = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
    hook.addrs = [Int(p2.unsafe_ptr()), Int(m2.unsafe_ptr()), Int(v2.unsafe_ptr()), Int(st2.unsafe_ptr()), 0]
    var six = FitPlan(0, 6, Int(Pointer(to=hook)))
    _fit(x, y, 1, 2, 0.125, 0.5, p2, m2, v2, st2, False, Int(Pointer(to=six)), 4.0, 7)
    _ = six.every
    _ = hook.written
    require(_scale_of(snap.st) == Float32(4) and snap.st[FS_AMP + 2] == 6 and snap.st[FS_AMP + 3] == 6,
            "the checkpoint holds the scale 4, six finite steps and six taken ones")
    _fit(x, y, 1, 1, 0.125, 0.5, snap.p, snap.m, snap.v, snap.st, True, 0, 4.0, 7)
    _same(snap.p, q, "the resumed scaled parameters")
    _same(snap.m, qm, "the resumed scaled momentum buffer")
    require(_scale_of(snap.st) == Float32(8) and snap.st[FS_AMP + 2] == 1, "the resumed scale grows at the seventh step")
    _ = plan.logical_shards
    _ = two.logical_shards


def run_case(which: Int) raises:
    var n_params = model_counts_native(_prog(), [0.0])[0]
    require(n_params == 2, "the fixture model has " + String(n_params) + " parameters, not 2")
    if which == 5:
        _scaled()
        return
    if which == 3:
        var loss = List[Float32](length=1, fill=Float32(0))
        _same(_stepped(3, loss), [Float32(2.5), Float32(1.5)], "train_step with three logical shards")
        require(loss[0] == Float32(3.5), "the planned step's loss word is " + String(loss[0]) + ", not 3.5")
        return
    if which == 4:
        var xs: List[Float32] = [1.0, 2.0, 3.0, 1.0]
        var ys: List[Float32] = [1.0, 0.0, 2.0, 3.0]
        var root = _source_root(xs, ys, "exact")
        _same(_streamed(root, 3), [Float32(2.5), Float32(1.5)], "a source fit with three logical shards")
        _same(_streamed(root, 0), [Float32(2.5), Float32(1.5)], "the source fit without a plan")
        # THE DEVICE-COUNT RULE across forms: on words whose folds round, the planned source fit is the planned
        # array fit of the same rows, batch and L, word for word (a source fit that ran the one-batch body would
        # fold another way)
        var xr: List[Float32] = [0.1, 0.7, 0.3, 0.9]
        var yr: List[Float32] = [0.2, 0.5, 0.9, 0.4]
        var rough = _source_root(xr, yr, "rough")
        var p = _two()
        var m = _two()
        var v = _two()
        var st = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
        var plan = FitPlan(3, 0, 0)
        _fit(xr, yr, 4, 1, 0.5, 0.0, p, m, v, st, False, Int(Pointer(to=plan)))
        _ = plan.logical_shards
        _same(_streamed(rough, 3), p, "the planned source fit against the planned array fit (L = 3)")
        return
    # (audit-driver, 2026-12-08: case 5, the fused block kinds' refusal words, went with the refusal; those kinds now
    # train with devices=, their kernels' per-context stores placed per rank: a two-GPU run, RUN OWED)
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
        hook.classes = [Int(Pointer(to=snap)), 2]
        var p2 = _two()
        var m2 = _two()
        var v2 = _two()
        var st2 = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
        hook.addrs = [Int(p2.unsafe_ptr()), Int(m2.unsafe_ptr()), Int(v2.unsafe_ptr()), Int(st2.unsafe_ptr()), 0]
        var plan = FitPlan(0, 6, Int(Pointer(to=hook)))
        _fit(x, y, 1, 2, 0.125, 0.5, p2, m2, v2, st2, False, Int(Pointer(to=plan)))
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

        check_cases_serial("sequential_plan_check", CHECK_CASES, task)


def main() raises:
    var suite = TestSuite()
    suite.test[test_sequential_plan]()
    suite^.run()
