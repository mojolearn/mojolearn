# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SEVERAL C CALLERS' OWN THREADS AT ONCE (lane fix-locks, 2026-12-10): what the first multi-threaded run of the
library did (rust/mojolearn/tests/abi10.rs: a file's tests on parallel threads of ONE process; five of them hung for
good, every thread asleep on a futex: a clone, a model file through bytes, a loaded text classifier, a refit sized by
its own X, and four threads of two families).

WHY A NEW CHECK. Every earlier thread check (process_lock_check, core10_lock_check, the lock_device_* family cases)
runs its units through `check_cases`, i.e. as TASKS of one host split: each unit's thread carries the task mark, so
every host split inside it runs inline on that thread (core/host_parallel.mojo NESTED REGIONS) and no unit ever opens
its own split on the pool, waits on a join, or meets another caller's split. An adapter's threads are FOREIGN threads:
each C call is a top-level caller, opens its own splits (on the one process pool when it takes the pool gate, else in
its own thread: core/device_work_lock.mojo `device_work_split_claim`) and blocks in the join, while other callers hold
the process lock (a load) or wait for it. `test_measured_shape` is the box's hang exactly (its note, below the units). This check starts its units on
their own pthreads (`pthread_create`), as Rust / Go / Julia / Lean / C++ callers do, and runs the five operations of
the hung tests through the same core bodies and the same lock takes as the C root (minus the C argument words).

THE UNITS (unit u runs kind u % 6, `_ROUNDS` rounds, each compared with the single-thread reference):
  0 SPLIT      a pure host split of independent items (no lock at all): the pool and the join alone;
  1 KMEANS     KMeans fit + predict (a MEMBER_GIL_FREE kind: no process lock), labels equal to the reference;
  2 REFIT      StandardScaler fit on 3 columns + transform, then fit on 5 + transform (the output sized by its own X);
  3 CLONE      KMeans fit, clone (core/member_state_ops.mojo `member_state_clone`), the clone fitted: same digest;
  4 SAVE_LOAD  KMeans fit, the model file's two-call save, a LOAD under the process lock as the C root takes it
               (`ProcessLockScope(process_lock_at())`), the loaded state predicts the same; cut bytes refused with the
               lock given back;
  5 PLOCK      the process lock held (a call of a kind without GIL_FREE) across a KMeans fit + predict: a holder whose
               host splits run on the pool while SAVE_LOAD units wait for the lock and the others split.

THE WATCHDOG. The main thread waits for every unit with a deadline (`_DEADLINE_S`); a unit still running then is a
hang: the check prints, for every unfinished unit, its kind, round and STAGE (the step it entered last), the process
lock's owner and depth words and the split budget's busy threads, and aborts. So a deadlock fails here with the step
it sits in, instead of a process asleep for good (the box run had no stacks: ptrace was refused in the container).
Reading the result: SPLIT units stuck as well = the pool and its join (the runtime's; the ask for Modular); SPLIT units
done and the others stuck = a lock of ours (the stage and the lock words name it).

Light: 2048 x 8 float32 rows for KMeans (large enough that its splits pass the grain and reach the pool), 512 rows
for the scaler; 12 threads, 3 rounds. Serial by nature: none; the point is the concurrency."""
from std.atomic import Atomic, Ordering
from std.ffi import c_int, external_call
from std.os import abort
from std.sys.info import size_of
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_I32, MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM, member_call,
)
from core.member_schema import schema_find
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT
from core.member_state_ops import (
    member_state_new_named, member_state_free, member_state_fit, member_state_clone, member_state_mint_made,
)
from core.member_state_table import member_state_find
from core.member_meta_archive import meta_model_save_into, meta_model_load
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT
from core.model_sha256 import model_sha256_hex
from core.process_lock import ProcessLockHold, ProcessLockScope, process_lock_at, process_lock_owned
from core.host_parallel import host_parallelize, host_split_busy
from core.member_work_address import member_work_address, member_work_address_on  # lane owed-core: the CPU route
from core.device_work_lock import device_work_at_host
from core.member_families import (
    MEMBER_FAMILY_NN_LAYER, MEMBER_FAMILY_SEQUENCE, MEMBER_FAMILY_LM_CAUSAL, MEMBER_FAMILY_KMEANS,
)

comptime _THREADS = 12
comptime _KINDS = 6
comptime _ROUNDS = 3
comptime _DEADLINE_S = 600
comptime _KM_ROWS = 2048
comptime _KM_COLS = 8
comptime _SC_ROWS = 512
comptime _SPLIT_ITEMS = 65536

comptime _K_SPLIT = 0
comptime _K_KMEANS = 1
comptime _K_REFIT = 2
comptime _K_CLONE = 3
comptime _K_SAVE_LOAD = 4
comptime _K_PLOCK = 5

#: a unit's words: its stage (the step it entered last), its status (0 running, 1 done, 2 failed), its round
comptime _STAGE = 0
comptime _STATUS = 1
comptime _ROUND = 2
comptime _UNIT_WORDS = 4

comptime _Words = MutPointer[Int64, MutUntrackedOrigin]
comptime _ThreadMain = def(Int) thin abi("C") -> Int


def _kind_name(kind: Int) -> String:
    if kind == _K_SPLIT:
        return "SPLIT"
    if kind == _K_KMEANS:
        return "KMEANS"
    if kind == _K_REFIT:
        return "REFIT"
    if kind == _K_CLONE:
        return "CLONE"
    if kind == _K_SAVE_LOAD:
        return "SAVE_LOAD"
    return "PLOCK"


def _stage_name(stage: Int) -> String:
    """The step a unit entered last (the watchdog's words)."""
    if stage == 1:
        return "make"
    if stage == 2:
        return "fit"
    if stage == 3:
        return "predict / transform"
    if stage == 4:
        return "clone"
    if stage == 5:
        return "save"
    if stage == 6:
        return "load (process lock)"
    if stage == 7:
        return "free"
    if stage == 8:
        return "host split"
    if stage == 9:
        return "process lock taken (PLOCK)"
    if stage == 10:
        return "refit"
    return "start"


def _rows(seed: Int, n: Int, d: Int) -> List[Float32]:
    """n x d float32 rows in [0, 4) from a fixed linear congruential generator, in three loose groups."""
    var values = List[Float32](length=n * d, fill=Float32(0.0))
    var s = UInt64(seed * 7919 + 17)
    for i in range(n * d):  # small-loop: the fixed test rows (one fixture per seed, made once)
        s = s * 6364136223846793005 + 1442695040888963407
        values[i] = Float32((i // d) % 3) + Float32(Float64(Int(s >> 40)) / 16777216.0)
    return values^


def _int_value(v: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(v), Int64(v), String(""))


def _kmeans() raises -> Int:
    return _kmeans_with(3, 0)


def _kmeans_with(clusters: Int, seed: Int) raises -> Int:
    var keys: List[String] = [String("n_clusters"), String("random_state")]
    var values = List[SchemaValue]()
    values.append(_int_value(clusters))
    values.append(_int_value(seed))
    return member_state_new_named(schema_find(String("KMeans")), keys, values)


def _smoke_x() -> List[Float32]:
    """rust/mojolearn/tests/abi10.rs `smoke_x`: 12 x 3, two groups of six rows, g * 10 + ((i + j) % 3 - 1) * 0.25
    (exact in float32)."""
    var x = List[Float32](length=36, fill=Float32(0.0))
    for g in range(2):  # small-loop: the fixture's two groups
        for i in range(6):  # small-loop: the group's rows
            for j in range(3):  # small-loop: the columns
                x[(g * 6 + i) * 3 + j] = Float32(Float64(g) * 10.0 + (Float64((i + j) % 3) - 1.0) * 0.25)
    return x^


def _scaler() raises -> Int:
    return member_state_new_named(schema_find(String("StandardScaler")), List[String](), List[SchemaValue]())


def _fit(handle: Int, x: List[Float32], n: Int, d: Int) raises:
    """A plain fit of `handle` on x (no y, no weights), through the core's fit body (the C root's mojolearn_member_fit
    after its argument checks)."""
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), n, d, MEMBER_F32)
    call.y = MemberMatrix()
    call.weights = MemberMatrix()
    call.classes = 0
    call.flags = 0
    call.fit_output = 0
    member_state_fit(entry, call, 0, n, d, List[String](), List[SchemaValue]())
    _ = len(x)  # read by the fit above


def _labels(handle: Int, x: List[Float32], n: Int, d: Int) raises -> List[Int32]:
    var entry = member_state_find(handle)
    var dst = List[Int32](length=n, fill=Int32(-7))
    var ask = MemberCall(entry[].plan.route, entry[].state)
    ask.x = MemberMatrix(Int(x.unsafe_ptr()), n, d, MEMBER_F32)
    ask.dst = MemberMatrix(Int(dst.unsafe_ptr()), n, 1, MEMBER_I32)
    _ = member_call(entry[].plan.member, MEMBER_OP_PREDICT, ask)
    _ = len(x)
    return dst^


def _transformed(handle: Int, x: List[Float32], n: Int, d: Int) raises -> List[Float32]:
    var entry = member_state_find(handle)
    var dst = List[Float32](length=n * d, fill=Float32(-7.0))
    var ask = MemberCall(entry[].plan.route, entry[].state)
    ask.x = MemberMatrix(Int(x.unsafe_ptr()), n, d, MEMBER_F32)
    ask.dst = MemberMatrix(Int(dst.unsafe_ptr()), n, d, MEMBER_F32)
    _ = member_call(entry[].plan.member, MEMBER_OP_TRANSFORM, ask)
    _ = len(x)
    return dst^


def _digest(handle: Int) raises -> String:
    var entry = member_state_find(handle)
    return model_sha256_hex(entry[].plan, entry[].record, entry[].state)


def _free(handle: Int):
    try:
        member_state_free(member_state_find(handle)[].family, handle)
    except:
        pass  # (a refused free leaves nothing for the check to compare)


def _same_i32(a: List[Int32], b: List[Int32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop: the answer's words
        if a[i] != b[i]:
            return False
    return True


def _same_f32(a: List[Float32], b: List[Float32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop: the answer's words
        if a[i].to_bits() != b[i].to_bits():
            return False
    return True


struct _Refs(Movable):
    """The single-thread references every unit is compared with (made on the main thread before any unit starts)."""
    var km_x: List[Float32]
    var km_labels: List[Int32]
    var km_digest: String
    var sc_x3: List[Float32]
    var sc_x5: List[Float32]
    var sc_t3: List[Float32]
    var sc_t5: List[Float32]
    var split_sum: Int64
    #: THE MEASURED SHAPE (abi10's threads test): smoke_x, KMeans(n_clusters=2, random_state=7) labels, scaler output
    var sm_x: List[Float32]
    var sm_labels: List[Int32]
    var sm_t: List[Float32]

    def __init__(out self):
        self.sm_x = List[Float32]()
        self.sm_labels = List[Int32]()
        self.sm_t = List[Float32]()
        self.km_x = List[Float32]()
        self.km_labels = List[Int32]()
        self.km_digest = String("")
        self.sc_x3 = List[Float32]()
        self.sc_x5 = List[Float32]()
        self.sc_t3 = List[Float32]()
        self.sc_t5 = List[Float32]()
        self.split_sum = 0


def _split_once() -> Int64:
    """One pure host split: each item writes its own word (no lock); the sum of the words is the answer."""
    var out = List[Int64](length=_SPLIT_ITEMS, fill=Int64(0))
    var at = Int(out.unsafe_ptr())

    def item(i: Int) {imm at}:
        var w = _Words(unsafe_from_address=at)
        var v = Int64(i) * 2654435761
        for _ in range(64):  # small-loop: a little work per item so the split is worth the pool
            v = (v * 6364136223846793005 + 1442695040888963407) >> 1
        w[i] = v & 1023

    host_parallelize(item, _SPLIT_ITEMS, _SPLIT_ITEMS * 64)
    var total = Int64(0)
    for i in range(_SPLIT_ITEMS):  # small-loop: the items' words, summed once
        total += out[i]
    return total


def _make_refs() raises -> _Refs:
    var r = _Refs()
    r.km_x = _rows(1, _KM_ROWS, _KM_COLS)
    var h = _kmeans()
    _fit(h, r.km_x, _KM_ROWS, _KM_COLS)
    r.km_labels = _labels(h, r.km_x, _KM_ROWS, _KM_COLS)
    r.km_digest = _digest(h)
    _free(h)
    r.sc_x3 = _rows(2, _SC_ROWS, 3)
    r.sc_x5 = _rows(3, _SC_ROWS, 5)
    var s = _scaler()
    _fit(s, r.sc_x3, _SC_ROWS, 3)
    r.sc_t3 = _transformed(s, r.sc_x3, _SC_ROWS, 3)
    _fit(s, r.sc_x5, _SC_ROWS, 5)
    r.sc_t5 = _transformed(s, r.sc_x5, _SC_ROWS, 5)
    _free(s)
    r.split_sum = _split_once()
    r.sm_x = _smoke_x()
    var sk = _kmeans_with(2, 7)
    _fit(sk, r.sm_x, 12, 3)
    r.sm_labels = _labels(sk, r.sm_x, 12, 3)
    _free(sk)
    var ss = _scaler()
    _fit(ss, r.sm_x, 12, 3)
    r.sm_t = _transformed(ss, r.sm_x, 12, 3)
    _free(ss)
    require(r.km_digest.byte_length() > 0, "the single-thread KMeans fit gave a digest")
    var wrote = False
    for i in range(len(r.km_labels)):  # small-loop: the reference labels
        if r.km_labels[i] != Int32(-7):
            wrote = True
    require(wrote, "the single-thread KMeans predict wrote its labels")
    return r^


def _stage(w: _Words, stage: Int):
    Atomic.store[ordering=Ordering.RELEASE](w + _STAGE, Int64(stage))


def _kmeans_round(r: UnsafePointer[_Refs, MutAnyOrigin], w: _Words, what: String) raises:
    _stage(w, 1)
    var h = _kmeans()
    try:
        _stage(w, 2)
        _fit(h, r[].km_x, _KM_ROWS, _KM_COLS)
        _stage(w, 3)
        var got = _labels(h, r[].km_x, _KM_ROWS, _KM_COLS)
        if not _same_i32(got, r[].km_labels):
            raise Error(what + ": the labels differ from the single-thread run")
        if _digest(h) != r[].km_digest:
            raise Error(what + ": the fitted digest differs from the single-thread run")
    except problem:
        _stage(w, 7)
        _free(h)
        raise problem^
    _stage(w, 7)
    _free(h)


def _refit_round(r: UnsafePointer[_Refs, MutAnyOrigin], w: _Words) raises:
    _stage(w, 1)
    var s = _scaler()
    try:
        _stage(w, 2)
        _fit(s, r[].sc_x3, _SC_ROWS, 3)
        _stage(w, 3)
        if not _same_f32(_transformed(s, r[].sc_x3, _SC_ROWS, 3), r[].sc_t3):
            raise Error("REFIT: the 3-column transform differs from the single-thread run")
        _stage(w, 10)
        _fit(s, r[].sc_x5, _SC_ROWS, 5)
        _stage(w, 3)
        if not _same_f32(_transformed(s, r[].sc_x5, _SC_ROWS, 5), r[].sc_t5):
            raise Error("REFIT: the 5-column transform (sized by its own X) differs from the single-thread run")
    except problem:
        _stage(w, 7)
        _free(s)
        raise problem^
    _stage(w, 7)
    _free(s)


def _clone_round(r: UnsafePointer[_Refs, MutAnyOrigin], w: _Words) raises:
    _stage(w, 1)
    var h = _kmeans()
    var twin = 0
    try:
        _stage(w, 2)
        _fit(h, r[].km_x, _KM_ROWS, _KM_COLS)
        _stage(w, 4)
        var family = 0
        twin = member_state_clone(member_state_find(h), family)
        _stage(w, 2)
        _fit(twin, r[].km_x, _KM_ROWS, _KM_COLS)
        if _digest(twin) != r[].km_digest:
            raise Error("CLONE: the fitted clone's digest differs from the single-thread run")
    except problem:
        _stage(w, 7)
        if twin != 0:
            _free(twin)
        _free(h)
        raise problem^
    _stage(w, 7)
    _free(twin)
    _free(h)


def _save_load_round(r: UnsafePointer[_Refs, MutAnyOrigin], w: _Words) raises:
    _stage(w, 1)
    var h = _kmeans()
    var back = 0
    try:
        _stage(w, 2)
        _fit(h, r[].km_x, _KM_ROWS, _KM_COLS)
        _stage(w, 5)
        # the C root's two-call protocol (mojolearn_model_save: the state's call rule; a GIL_FREE kind takes nothing)
        var entry = member_state_find(h)
        var n = meta_model_save_into(entry[].plan, entry[].record, entry[].state, 0, 0)
        var bytes = List[UInt8](length=max(n, 1), fill=UInt8(0))
        entry = member_state_find(h)
        _ = meta_model_save_into(entry[].plan, entry[].record, entry[].state, Int(bytes.unsafe_ptr()), len(bytes))
        _stage(w, 6)
        # the C root's load (mojolearn_model_load): the process lock for the whole load, always
        with ProcessLockScope(process_lock_at()):
            var made = meta_model_load(Int(bytes.unsafe_ptr()), n, MEMBER_ROUTE_DEVICE_DEFAULT)
            back = member_state_mint_made(made^)
        # cut bytes: refused in the reader's words, the process lock given back on that path
        var refused = False
        try:
            with ProcessLockScope(process_lock_at()):
                var cut = meta_model_load(Int(bytes.unsafe_ptr()), n // 2, MEMBER_ROUTE_DEVICE_DEFAULT)
                _free(member_state_mint_made(cut^))
        except:
            refused = True
        _ = len(bytes)  # read by both loads above
        if not refused:
            raise Error("SAVE_LOAD: half a model file was loaded")
        if process_lock_owned(process_lock_at()):
            raise Error("SAVE_LOAD: the refused load left the process lock held")
        _stage(w, 3)
        if not _same_i32(_labels(back, r[].km_x, _KM_ROWS, _KM_COLS), r[].km_labels):
            raise Error("SAVE_LOAD: the loaded state's labels differ from the single-thread run")
    except problem:
        _stage(w, 7)
        if back != 0:
            _free(back)
        _free(h)
        raise problem^
    _stage(w, 7)
    _free(back)
    _free(h)


def _run_unit(unit: Int, refs_at: Int, w: _Words) raises:
    var r = UnsafePointer[_Refs, MutAnyOrigin](unsafe_from_address=refs_at)
    var kind = unit % _KINDS
    for rnd in range(_ROUNDS):  # driver-loop: the rounds of one unit
        Atomic.store[ordering=Ordering.RELEASE](w + _ROUND, Int64(rnd))
        if kind == _K_SPLIT:
            _stage(w, 8)
            if _split_once() != r[].split_sum:
                raise Error("SPLIT: the split's sum differs from the single-thread run")
        elif kind == _K_KMEANS:
            _kmeans_round(r, w, "KMEANS")
        elif kind == _K_REFIT:
            _refit_round(r, w)
        elif kind == _K_CLONE:
            _clone_round(r, w)
        elif kind == _K_SAVE_LOAD:
            _save_load_round(r, w)
        else:
            # a call of a kind without GIL_FREE holds the process lock for the whole call, host splits included
            _stage(w, 9)
            var hold = ProcessLockHold(process_lock_at(), 0)
            _kmeans_round(r, w, "PLOCK")
            hold.give()


struct _Job(Movable):
    var unit: Int
    var words_at: Int
    var refs_at: Int

    def __init__(out self, unit: Int, words_at: Int, refs_at: Int):
        self.unit = unit
        self.words_at = words_at
        self.refs_at = refs_at


def _thread_main(arg: Int) abi("C") -> Int:
    """A unit's own pthread (a foreign thread, as an adapter's caller is): runs the unit, records done or failed."""
    var job = UnsafePointer[_Job, MutAnyOrigin](unsafe_from_address=arg)
    var w = _Words(unsafe_from_address=job[].words_at)
    try:
        _run_unit(job[].unit, job[].refs_at, w)
        Atomic.store[ordering=Ordering.RELEASE](w + _STATUS, Int64(1))
    except problem:
        print("lock_foreign_threads: unit", job[].unit, _kind_name(job[].unit % _KINDS), "failed:", String(problem))
        Atomic.store[ordering=Ordering.RELEASE](w + _STATUS, Int64(2))
    return 0


def _nap():
    """50 ms (nanosleep: the watchdog's wait between looks; not a lock)."""
    var request = List[Int64](length=2, fill=Int64(0))
    var remaining = List[Int64](length=2, fill=Int64(0))
    request[1] = 50000000
    _ = external_call["nanosleep", c_int](request.unsafe_ptr(), remaining.unsafe_ptr())
    _ = len(request)
    _ = len(remaining)


def _hang_report(words: List[Int64], seconds: Int) -> String:
    """What the watchdog prints for a hang: every unfinished unit's kind, round and stage, the process lock's owner
    and depth words, the split budget's busy threads."""
    var text = String("lock_foreign_threads: HANG after ") + String(seconds) + " s:"
    for u in range(_THREADS):  # small-loop: the units
        var status = words[u * _UNIT_WORDS + _STATUS]
        if status == 0:
            text += "\n  unit " + String(u) + " " + _kind_name(u % _KINDS) + " round "
            text += String(words[u * _UNIT_WORDS + _ROUND]) + " stage "
            text += _stage_name(Int(words[u * _UNIT_WORDS + _STAGE]))
    try:
        var p = _Words(unsafe_from_address=process_lock_at())
        text += "\n  process lock: owner word " + String(Atomic.load[ordering=Ordering.ACQUIRE](p)) + ", depth "
        text += String(p[1])
    except:
        text += "\n  process lock: not made"
    text += "\n  host split budget busy: " + String(host_split_busy())
    return text^


def test_foreign_threads() raises:
    """`_THREADS` pthreads, the six unit kinds (module note), each equal to the single-thread references; a hang is
    reported by the watchdog with every stuck unit's step and aborts; the process lock is free afterwards."""
    var refs = _make_refs()
    var refs_at = Int(UnsafePointer(to=refs))
    var words = List[Int64](length=_THREADS * _UNIT_WORDS, fill=Int64(0))
    var base = Int(words.unsafe_ptr())
    var jobs = List[_Job]()
    for u in range(_THREADS):  # driver-loop: the units' jobs, made before any thread starts (the list never moves after)
        jobs.append(_Job(u, base + u * _UNIT_WORDS * 8, refs_at))
    var tids = List[Int64](length=_THREADS, fill=Int64(0))
    var start: _ThreadMain = _thread_main
    var code = UnsafePointer(to=start).bitcast[Int]()[]
    _ = start
    var started = 0
    for u in range(_THREADS):  # driver-loop: one pthread per unit
        var rc = external_call["pthread_create", c_int](Int(tids.unsafe_ptr()) + u * 8, 0, code,
                                                        Int(jobs.unsafe_ptr()) + u * size_of[_Job]())
        if rc != 0:
            print("lock_foreign_threads: pthread_create failed for unit", u, "rc", Int(rc))
            Atomic.store[ordering=Ordering.RELEASE](_Words(unsafe_from_address=base + u * _UNIT_WORDS * 8) + _STATUS,
                                                    Int64(2))
        else:
            started += 1
    # THE WATCHDOG (module note): every unit done or failed before the deadline, else the hang report and an abort
    var waited_ms = 0
    while True:  # driver-loop: the watchdog's looks, 50 ms apart
        var done = 0
        for u in range(_THREADS):  # small-loop: the units' status words
            if Atomic.load[ordering=Ordering.ACQUIRE](_Words(unsafe_from_address=base + u * _UNIT_WORDS * 8)
                                                      + _STATUS) != 0:
                done += 1
        if done == _THREADS:
            break
        if waited_ms >= _DEADLINE_S * 1000:
            abort(_hang_report(words, _DEADLINE_S))
        _nap()
        waited_ms += 50
    for u in range(_THREADS):  # driver-loop: join the started threads
        if tids[u] != 0:
            _ = external_call["pthread_join", c_int](Int(tids[u]), 0)
    var failed = 0
    for u in range(_THREADS):  # small-loop: the units' status words
        if words[u * _UNIT_WORDS + _STATUS] != 1:
            failed += 1
    require(started == _THREADS, "every unit's pthread started (" + String(started) + " of " + String(_THREADS) + ")")
    require(failed == 0, String(failed) + " of " + String(_THREADS) + " units failed (their words are printed above)")
    require(not process_lock_owned(process_lock_at()), "the process lock is free after every unit")
    require(host_split_busy() == 0, "every host split gave its budget back")
    _ = len(jobs)  # read by the threads until the joins
    _ = len(words)
    _ = refs.km_digest  # read by the threads until the joins


# THE MEASURED SHAPE (lane fix-locks audit, 2026-12-10). The box hung on exactly this (split CPU library at 4ae9bdc9ee,
# rust/mojolearn/tests/abi10.rs `the_one_process_lock_lets_every_family_run_from_many_threads`): FOUR outside threads,
# each TEN times, even threads KMeans(n_clusters=2, random_state=7) fit + predict on abi10's 12 x 3 `smoke_x`, odd
# threads StandardScaler fit + transform on it; 3 runs of 3 asleep on a futex at 0% CPU by default, 3 of 3 passing at
# MOJOLEARN_CPU_THREADS=1. This test is that shape through the same core bodies (float32 X: the C root's float64 cast
# is one host loop of 36 values, outside the splits), on its own pthreads, with the box run's 60 s as the deadline. It
# FAILS (abort with each stuck thread's round and stage) on code where several outside threads enter the runtime's
# pool at once (before the pool gate, core/device_work_lock.mojo `device_work_split_claim`), and must pass after it.
comptime _M_THREADS = 4
comptime _M_ROUNDS = 10
comptime _M_DEADLINE_S = 60


def _measured_unit(t: Int, refs_at: Int, w: _Words) raises:
    var r = UnsafePointer[_Refs, MutAnyOrigin](unsafe_from_address=refs_at)
    for rnd in range(_M_ROUNDS):  # driver-loop: the ten rounds of abi10's thread
        Atomic.store[ordering=Ordering.RELEASE](w + _ROUND, Int64(rnd))
        _stage(w, 1)
        var h = _kmeans_with(2, 7) if t % 2 == 0 else _scaler()
        try:
            _stage(w, 2)
            _fit(h, r[].sm_x, 12, 3)
            _stage(w, 3)
            if t % 2 == 0:
                if not _same_i32(_labels(h, r[].sm_x, 12, 3), r[].sm_labels):
                    raise Error("MEASURED KMeans: the labels differ from the single-thread run")
            elif not _same_f32(_transformed(h, r[].sm_x, 12, 3), r[].sm_t):
                raise Error("MEASURED StandardScaler: the transform differs from the single-thread run")
        except problem:
            _stage(w, 7)
            _free(h)
            raise problem^
        _stage(w, 7)
        _free(h)


def _measured_main(arg: Int) abi("C") -> Int:
    """One of the measured shape's outside threads."""
    var job = UnsafePointer[_Job, MutAnyOrigin](unsafe_from_address=arg)
    var w = _Words(unsafe_from_address=job[].words_at)
    try:
        _measured_unit(job[].unit, job[].refs_at, w)
        Atomic.store[ordering=Ordering.RELEASE](w + _STATUS, Int64(1))
    except problem:
        print("lock_foreign_threads: measured thread", job[].unit, "failed:", String(problem))
        Atomic.store[ordering=Ordering.RELEASE](w + _STATUS, Int64(2))
    return 0


def test_measured_shape() raises:
    """abi10's threads test as measured on the box (above): four pthreads, ten rounds, KMeans / StandardScaler; every
    answer equal to the single-thread run; a thread unfinished after 60 s aborts with its round and stage."""
    var refs = _make_refs()
    var refs_at = Int(UnsafePointer(to=refs))
    var words = List[Int64](length=_M_THREADS * _UNIT_WORDS, fill=Int64(0))
    var base = Int(words.unsafe_ptr())
    var jobs = List[_Job]()
    for t in range(_M_THREADS):  # driver-loop: the threads' jobs, made before any thread starts
        jobs.append(_Job(t, base + t * _UNIT_WORDS * 8, refs_at))
    var tids = List[Int64](length=_M_THREADS, fill=Int64(0))
    var start: _ThreadMain = _measured_main
    var code = UnsafePointer(to=start).bitcast[Int]()[]
    _ = start
    var started = 0
    for t in range(_M_THREADS):  # driver-loop: one pthread per thread of the test
        var rc = external_call["pthread_create", c_int](Int(tids.unsafe_ptr()) + t * 8, 0, code,
                                                        Int(jobs.unsafe_ptr()) + t * size_of[_Job]())
        if rc != 0:
            Atomic.store[ordering=Ordering.RELEASE](_Words(unsafe_from_address=base + t * _UNIT_WORDS * 8) + _STATUS,
                                                    Int64(2))
        else:
            started += 1
    var waited_ms = 0
    while True:  # driver-loop: the watchdog's looks, 50 ms apart
        var done = 0
        for t in range(_M_THREADS):  # small-loop: the threads' status words
            if Atomic.load[ordering=Ordering.ACQUIRE](_Words(unsafe_from_address=base + t * _UNIT_WORDS * 8)
                                                      + _STATUS) != 0:
                done += 1
        if done == _M_THREADS:
            break
        if waited_ms >= _M_DEADLINE_S * 1000:
            var text = String("lock_foreign_threads: MEASURED SHAPE HANG after ") + String(_M_DEADLINE_S) + " s:"
            for t in range(_M_THREADS):  # small-loop: the threads
                if words[t * _UNIT_WORDS + _STATUS] == 0:
                    text += "\n  thread " + String(t) + (" KMeans" if t % 2 == 0 else " StandardScaler") + " round "
                    text += String(words[t * _UNIT_WORDS + _ROUND]) + " stage "
                    text += _stage_name(Int(words[t * _UNIT_WORDS + _STAGE]))
            text += "\n  pool gate held by a split of " + String(host_split_busy()) + " threads"
            abort(text)
        _nap()
        waited_ms += 50
    for t in range(_M_THREADS):  # driver-loop: join the started threads
        if tids[t] != 0:
            _ = external_call["pthread_join", c_int](Int(tids[t]), 0)
    var failed = 0
    for t in range(_M_THREADS):  # small-loop: the threads' status words
        if words[t * _UNIT_WORDS + _STATUS] != 1:
            failed += 1
    require(started == _M_THREADS, "every measured thread started")
    require(failed == 0, String(failed) + " of 4 measured threads failed (printed above)")
    require(host_split_busy() == 0, "the pool gate is free after every thread")
    _ = len(jobs)  # read by the threads until the joins
    _ = len(words)
    _ = refs.km_digest  # read by the threads until the joins


def test_cpu_route_work_address() raises:
    """A CPU route of a family whose CPU-column code runs on the shared process-lifetime CPU context (lane owed-core,
    2026-12-10; fix-locks-AUDIT open doubt) takes the CPU context's lock (core/member_work_address.mojo): the vendor
    word 0 on any library gives those families `device_work_at_host()` (nonzero), and a host-kernel family (KMeans)
    takes nothing. The address is what `DeviceWorkHold(member.work)` holds around each member call."""
    var host = device_work_at_host()
    require(host != 0, "the CPU context's work address is the device-work table (nonzero)")
    require(member_work_address(MEMBER_FAMILY_NN_LAYER, 0) == host, "an NN layer's CPU route holds the CPU context lock")
    require(member_work_address(MEMBER_FAMILY_SEQUENCE, 0) == host, "a sequence model's CPU route holds the CPU context lock")
    require(member_work_address(MEMBER_FAMILY_LM_CAUSAL, 0) == host, "a causal LM's CPU route holds the CPU context lock")
    require(member_work_address(MEMBER_FAMILY_KMEANS, 0) == 0, "KMeans's CPU route (host kernels, no context) takes nothing")
    # owed-core audit: this check is built as the CPU column (`native-check: cpu`), so the calls above take the CPU
    # column's branch, which predates the lane; the GPU library's CPU route (vendor 0, the lane's new branch) is read
    # through the body's column parameter, so a regression there fails here
    require(member_work_address_on[False](MEMBER_FAMILY_NN_LAYER, 0) == host,
            "a GPU library's CPU route of an NN layer holds the CPU context lock")
    require(member_work_address_on[False](MEMBER_FAMILY_SEQUENCE, 0) == host,
            "a GPU library's CPU route of a sequence model holds the CPU context lock")
    require(member_work_address_on[False](MEMBER_FAMILY_LM_CAUSAL, 0) == host,
            "a GPU library's CPU route of a causal LM holds the CPU context lock")
    require(member_work_address_on[False](MEMBER_FAMILY_KMEANS, 0) == 0,
            "a GPU library's CPU route of KMeans (host kernels) takes nothing")


def main() raises:
    var suite = TestSuite()
    suite.test[test_cpu_route_work_address]()
    suite.test[test_measured_shape]()
    suite.test[test_foreign_threads]()
    suite^.run()
