# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TWELVE OUTSIDE THREADS IN THE CORE AT ONCE: GENERATORS, THE CPU CONTEXT AND THE POOL GATE (lane r8-go-py-audit,
2026-12-10). Reproduces the two failures the Go suite met only with parallel member cases (split CPU library at
c1ebf4b776; ~/mojolearn-evidence/briefs-20261210/round8/go-crash-probe.txt): a SIGSEGV inside
`mojolearn_member_call_named` of a Generator (`uniform(shape=4)`, csmoke_b.p3nn2b_generator), and a HANG with 32
threads inside the core (8 of them in mojolearn_estimator_class, waiting for the process lock). Serially neither
appears.

THE SEGFAULT'S CAUSE (fixed with this check). Every Generator draw on the CPU column made two buffers, copied,
synchronized and freed them on the ONE process-lifetime CPU context "MojolearnTrainingHostRngContextV1"
(training/mojolearn_training_host_impl.mojo `neural_rng_host_into`). The Generator is MEMBER_GIL_FREE |
MEMBER_STATE_LOCKED (off the process lock); its route holds the CPU context's work address, but every other caller
of primitive operation 6 (a function plan on the CPU column has work 0) took nothing, and a context's queue and
allocator are not safe across threads (core/device_work_lock.mojo WHY). Now the host column draws into the caller's
words with no context (core/philox_neural.mojo `neural_rng_host_direct`).

THE HANG'S LEADING SUSPECT (this check decides it). Work on a CPU DeviceContext (buffers, copies, synchronize) runs
through the Mojo runtime from the CALLING thread, outside THE POOL GATE (core/device_work_lock.mojo
`device_work_split_claim`), which admits ONE outside caller's host split to the runtime's pool because several outside
threads inside it at once hung the process (fix-locks, measured). A host-context family's call (the device-work
record of the CPU context) and another caller's gated host split are then two outside threads in the runtime at once.
A thread stuck there while it holds the process lock stops every other entry (estimator_class included).

THE UNITS (unit u runs kind u % 4, `_ROUNDS` rounds; each answer compared with the single-thread reference):
  0 GEN_HELD   its own Generator through `generator_member_v2`, holding the CPU context's work address (what the member
               route gives a Generator), uniform(shape=4), bits equal to the single-thread run of its seed;
  1 GEN_FREE   the same with no work address (an unlocked caller of the same draw: a function's route);
  2 PLOCK      the process lock held (a call of a kind without GIL_FREE) across a pure host split (the pool gate);
  3 CPU_CTX    the CPU context's device-work record held (a host-context family's call) across a round of context work:
               a buffer made, a copy in, a synchronize, a copy out, freed (process_ctx on the host column).
THE WATCHDOG: every unit done before `_DEADLINE_S`, else it prints each stuck unit's kind, round and stage, the process
lock's owner and depth words, the CPU context record's owner, depth, lent and guest words and the pool gate's busy
threads, and aborts. So a deadlock fails here with the step it sits in. A crash fails as the box run did. Serial by
nature: none; the point is the concurrency."""
from std.atomic import Atomic, Ordering
from std.ffi import c_int, external_call
from std.os import abort
from std.sys.info import size_of
from std.testing import TestSuite
from checks.native_tests.kit import roundtrip_host_buffers
from checks.native_tests.testsuite_cases import require
from core.member_abi import (
    MemberCall, MemberRef, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_FAMILY_QUERY,
    MEMBER_FIT_OPTIONS, MEMBER_BLOCK_FAMILY, member_call,
)
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.device_work_lock import device_work_at_host, DeviceWorkHold
from core.process_lock import ProcessLockHold, process_lock_at, process_lock_owned
from core.host_parallel import host_parallelize, host_split_busy
from core.neural_context import process_ctx
from training.generator_member import generator_member_v2

comptime _THREADS = 12
comptime _KINDS = 4
comptime _ROUNDS = 64
comptime _DRAW = 4
comptime _SEED_BASE = 1000
comptime _DEADLINE_S = 120
comptime _SPLIT_ITEMS = 65536
comptime _CTX_WORDS = 4096

comptime _K_GEN_HELD = 0
comptime _K_GEN_FREE = 1
comptime _K_PLOCK = 2
comptime _K_CPU_CTX = 3

#: a unit's words: its stage, its status (0 running, 1 done, 2 failed), its round
comptime _STAGE = 0
comptime _STATUS = 1
comptime _ROUND = 2
comptime _UNIT_WORDS = 4

comptime _ThreadMain = def(Int) thin abi("C") -> Int
comptime _Words = MutPointer[Int64, MutUntrackedOrigin]


def _kind_name(kind: Int) -> String:
    if kind == _K_GEN_HELD:
        return "GEN_HELD"
    if kind == _K_GEN_FREE:
        return "GEN_FREE"
    if kind == _K_PLOCK:
        return "PLOCK"
    return "CPU_CTX"


def _stage_name(stage: Int) -> String:
    if stage == 1:
        return "generator new"
    if stage == 2:
        return "generator draw"
    if stage == 3:
        return "generator free"
    if stage == 4:
        return "process lock taken"
    if stage == 5:
        return "host split under the process lock"
    if stage == 6:
        return "CPU context record taken"
    if stage == 7:
        return "CPU context work (buffer, copy, synchronize)"
    return "start"


def _stage(w: _Words, stage: Int):
    Atomic.store[ordering=Ordering.RELEASE](w + _STAGE, Int64(stage))


# ---------------------------------------------------------------- the Generator units


def _member(work: Int) -> MemberRef:
    """The Generator's member entry, called directly (no state table), holding `work` (0: no lock)."""
    return MemberRef(EntryRef(generator_member_v2, 0), work)


def _new(member: MemberRef, seed: Int) raises -> Int:
    """NEW: [0] kind 0, [1] [2] the seed's low / high 32 bits (training/generator_member.mojo NEW WORDS)."""
    var words: List[Float64] = [0.0, Float64(seed), 0.0]
    var call = MemberCall(DeviceRoute(0))
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    _ = member_call(member, MEMBER_OP_NEW, call)
    _ = len(words)  # read by the NEW above
    return call.state


def _free(member: MemberRef, state: Int):
    try:
        var call = MemberCall(DeviceRoute(0), state)
        _ = member_call(member, MEMBER_OP_FREE, call)
    except:
        pass  # (a refused free leaves nothing to compare)


def _uniform(member: MemberRef, state: Int, mut into: List[Float32], at: Int) raises:
    """`uniform(low=0.0, high=1.0, shape=(4,))` (option words GEN_O_A, GEN_O_B, the shape's rank, its dimension), the
    values block exported and copied into `into[at .. at + 4]`."""
    var words: List[Float64] = [0.0, 1.0, 1.0, Float64(_DRAW)]
    var call = MemberCall(DeviceRoute(0), state)
    call.flags = MEMBER_FAMILY_QUERY | MEMBER_FIT_OPTIONS
    call.block = 0  # GEN_Q_UNIFORM
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    _ = member_call(member, MEMBER_OP_TRANSFORM, call)
    _ = len(words)  # read by the call above
    var ex = MemberCall(DeviceRoute(0), state)
    ex.block = MEMBER_BLOCK_FAMILY  # GEN_BLOCK_VALUES
    _ = member_call(member, MEMBER_OP_EXPORT, ex)
    if ex.dst.data == 0 or ex.dst.rows * ex.dst.cols != _DRAW:
        raise Error("the values block of uniform(shape=4) is not 4 float32 words")
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=ex.dst.data)
    for k in range(_DRAW):  # small-loop: one draw's four words
        into[at + k] = src[k]


def _draws(member: MemberRef, seed: Int, w: _Words) raises -> List[Float32]:
    """One Generator of `seed`, `_ROUNDS` draws of four, freed."""
    var values = List[Float32](length=_ROUNDS * _DRAW, fill=Float32(-7.0))
    _stage(w, 1)
    var state = _new(member, seed)
    try:
        for r in range(_ROUNDS):  # driver-loop: the draws of one unit
            Atomic.store[ordering=Ordering.RELEASE](w + _ROUND, Int64(r))
            _stage(w, 2)
            _uniform(member, state, values, r * _DRAW)
    except problem:
        _stage(w, 3)
        _free(member, state)
        raise problem^
    _stage(w, 3)
    _free(member, state)
    return values^


# ---------------------------------------------------------------- the lock units


def _split_once() -> Int64:
    """One pure host split: each item writes its own word; the sum of the words is the answer."""
    var out = List[Int64](length=_SPLIT_ITEMS, fill=Int64(0))
    var at = Int(out.unsafe_ptr())

    def item(i: Int) {imm at}:
        var words = _Words(unsafe_from_address=at)
        var v = Int64(i) * 2654435761
        for _ in range(64):  # small-loop: a little work per item so the split is worth the pool
            v = (v * 6364136223846793005 + 1442695040888963407) >> 1
        words[i] = v & 1023

    host_parallelize(item, _SPLIT_ITEMS, _SPLIT_ITEMS * 64)
    var total = Int64(0)
    for i in range(_SPLIT_ITEMS):  # small-loop: the items' words, summed once
        total += out[i]
    return total


def _ctx_round(seed: Int) raises -> Bool:
    """One round of CPU context work on the shared process context (a host-context family's kind of work): a buffer
    made, the words copied in and back, the queue drained, the buffers freed; True when the words agree."""
    var ctx = process_ctx["MojolearnGeneratorThreadsCheckContextV1"]()
    var src = ctx.enqueue_create_host_buffer[DType.float32](_CTX_WORDS)
    var back = ctx.enqueue_create_host_buffer[DType.float32](_CTX_WORDS)
    var buf = ctx.enqueue_create_buffer[DType.float32](_CTX_WORDS)
    ctx.synchronize()
    var words = src.unsafe_ptr()
    var received = back.unsafe_ptr()
    for i in range(_CTX_WORDS):  # small-loop: the round's words
        words[i] = Float32(seed * 7 + i)
        received[i] = Float32(-1.0)
    roundtrip_host_buffers(ctx, buf, src, back)
    _ = buf^
    var same = True
    for i in range(_CTX_WORDS):  # small-loop: the round's words, compared once
        if received[i].to_bits() != words[i].to_bits():
            same = False
    _ = src^
    _ = back^
    return same


struct _Refs(Movable):
    var draws: List[List[Float32]]
    var split_sum: Int64

    def __init__(out self):
        self.draws = List[List[Float32]]()
        self.split_sum = 0


def _run_unit(unit: Int, refs_at: Int, w: _Words) raises:
    var refs = UnsafePointer[_Refs, MutAnyOrigin](unsafe_from_address=refs_at)
    var kind = unit % _KINDS
    if kind == _K_GEN_HELD or kind == _K_GEN_FREE:
        var work = device_work_at_host() if kind == _K_GEN_HELD else 0
        var got = _draws(_member(work), _SEED_BASE + unit, w)
        for i in range(len(got)):  # small-loop: the unit's draws, compared once
            if got[i].to_bits() != refs[].draws[unit][i].to_bits():
                raise Error("draw word " + String(i) + " differs from the single-thread run")
        return
    for r in range(_ROUNDS // 8):  # driver-loop: the rounds of a lock unit
        Atomic.store[ordering=Ordering.RELEASE](w + _ROUND, Int64(r))
        if kind == _K_PLOCK:
            _stage(w, 4)
            var hold = ProcessLockHold(process_lock_at(), 0)
            _stage(w, 5)
            var total = _split_once()
            hold.give()
            if total != refs[].split_sum:
                raise Error("PLOCK: the split's sum differs from the single-thread run")
        else:
            _stage(w, 6)
            var device = DeviceWorkHold(device_work_at_host())
            _stage(w, 7)
            var same = _ctx_round(unit * 100 + r)
            device.give()
            if not same:
                raise Error("CPU_CTX: the context's words came back different")


struct _Job(Movable):
    var unit: Int
    var words_at: Int
    var refs_at: Int

    def __init__(out self, unit: Int, words_at: Int, refs_at: Int):
        self.unit = unit
        self.words_at = words_at
        self.refs_at = refs_at


def _thread_main(arg: Int) abi("C") -> Int:
    """A unit's own pthread (a foreign thread, as a Go caller's): runs the unit, records done or failed."""
    var job = UnsafePointer[_Job, MutAnyOrigin](unsafe_from_address=arg)
    var w = _Words(unsafe_from_address=job[].words_at)
    try:
        _run_unit(job[].unit, job[].refs_at, w)
        Atomic.store[ordering=Ordering.RELEASE](w + _STATUS, Int64(1))
    except problem:
        print("generator_threads: unit", job[].unit, _kind_name(job[].unit % _KINDS), "failed:", String(problem))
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


def _hang_report(words: List[Int64]) -> String:
    """Every unfinished unit's kind, round and stage; the process lock's and the CPU context record's words; the pool
    gate's busy threads."""
    var text = String("generator_threads: HANG after ") + String(_DEADLINE_S) + " s:"
    for u in range(_THREADS):  # small-loop: the units
        if words[u * _UNIT_WORDS + _STATUS] == 0:
            text += "\n  unit " + String(u) + " " + _kind_name(u % _KINDS) + " round "
            text += String(words[u * _UNIT_WORDS + _ROUND]) + " stage "
            text += _stage_name(Int(words[u * _UNIT_WORDS + _STAGE]))
    try:
        var p = _Words(unsafe_from_address=process_lock_at())
        text += "\n  process lock: owner " + String(Atomic.load[ordering=Ordering.ACQUIRE](p)) + ", depth " + String(p[1])
        var d = _Words(unsafe_from_address=device_work_at_host())
        text += "\n  CPU context record (device 0): owner " + String(Atomic.load[ordering=Ordering.ACQUIRE](d))
        text += ", depth " + String(d[1]) + ", lent " + String(d[2]) + ", guest " + String(d[3])
    except:
        text += "\n  the lock tables could not be read"
    text += "\n  pool gate busy: " + String(host_split_busy())
    return text^


def test_twelve_outside_threads() raises:
    """Twelve pthreads, the four unit kinds (module note), every answer equal to the single-thread run; a hang is
    reported by the watchdog with each stuck unit's step and aborts; the locks and the gate are free afterwards."""
    var refs = _Refs()
    var none = List[Int64](length=_UNIT_WORDS, fill=Int64(0))
    for u in range(_THREADS):  # driver-loop: the single-thread references, before any unit starts
        refs.draws.append(_draws(_member(0), _SEED_BASE + u, _Words(unsafe_from_address=Int(none.unsafe_ptr()))))
    refs.split_sum = _split_once()
    require(_ctx_round(1), "the single-thread CPU context round gave its words back")
    require(refs.draws[0][0].to_bits() != Float32(-7.0).to_bits(), "the single-thread draw wrote its words")
    require(refs.draws[0][0].to_bits() != refs.draws[1][0].to_bits(), "two seeds draw different words")
    var refs_at = Int(UnsafePointer(to=refs))
    var words = List[Int64](length=_THREADS * _UNIT_WORDS, fill=Int64(0))
    var base = Int(words.unsafe_ptr())
    var jobs = List[_Job]()
    for u in range(_THREADS):  # driver-loop: the units' jobs, made before any thread starts (the list never moves)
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
            Atomic.store[ordering=Ordering.RELEASE](_Words(unsafe_from_address=base + u * _UNIT_WORDS * 8) + _STATUS,
                                                    Int64(2))
        else:
            started += 1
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
            abort(_hang_report(words))
        _nap()
        waited_ms += 50
    for u in range(_THREADS):  # driver-loop: join the started threads
        if tids[u] != 0:
            _ = external_call["pthread_join", c_int](Int(tids[u]), 0)
    var failed = 0
    for u in range(_THREADS):  # small-loop: the units' status words
        if words[u * _UNIT_WORDS + _STATUS] != 1:
            failed += 1
    require(started == _THREADS, "every unit's pthread started (" + String(started) + " of 12)")
    require(failed == 0, String(failed) + " of 12 units failed (printed above)")
    require(not process_lock_owned(process_lock_at()), "the process lock is free after every unit")
    require(host_split_busy() == 0, "every host split gave the pool gate back")
    _ = len(jobs)  # read by the threads until the joins
    _ = len(words)
    _ = len(none)
    _ = refs.split_sum  # read by the threads until the joins


def main() raises:
    var suite = TestSuite()
    suite.test[test_twelve_outside_threads]()
    suite^.run()
