# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""TWELVE OUTSIDE THREADS, EACH ITS OWN GENERATOR, `uniform(shape=4)` IN A LOOP (lane r8-go-py-audit, 2026-12-10).

THE DEFECT IT GUARDS. Round 8 (split CPU library at c1ebf4b776): the Go suite runs member cases on parallel goroutines
(several OS threads); it died with SIGSEGV inside `mojolearn_member_call_named` of a Generator (family 68, query 0:
csmoke_b.p3nn2b_generator `uniform(shape=4)`), while other goroutines were inside the core too. C and Python run the
cases one at a time and passed. Every draw of a Generator on the CPU column went through
training/mojolearn_training_host_impl.mojo `neural_rng_host_into`, which made two buffers, copied, synchronized and
freed them on the ONE process-lifetime CPU context of the slot "MojolearnTrainingHostRngContextV1". The Generator is
MEMBER_GIL_FREE | MEMBER_STATE_LOCKED (off the process lock); its member route carries the CPU-context work address
(core/member_work_address.mojo), but any other caller of the same primitive operation 6 (a function or a family
without that address) took nothing, and the context's queue and allocator are not safe across threads
(core/device_work_lock.mojo WHY). The fix: the host column draws into the caller's words with no context
(core/philox_neural.mojo `neural_rng_host_direct`): two draws share nothing.

THE CHECK. Each unit runs on its own pthread (a foreign thread, as a Go, Rust or Julia caller's), makes its own
Generator through the family's member entry (training/generator_member.mojo `generator_member_v2`), draws
`uniform(low=0, high=1, shape=(4,))` `_ROUNDS` times and compares every draw's bits with the single-thread reference of
its seed (made on the main thread before any unit starts), then frees it. Even units hold the CPU context's work
address (`device_work_at_host`, what the member route gives a Generator), odd units hold none (an unlocked caller of
the same draw): on the old code they met on the one context at once. It FAILS on a draw that differs, a refused call,
a unit that did not finish, or (as on the box) by crashing. Serial by nature: none; the point is the concurrency."""
from std.atomic import Atomic, Ordering
from std.ffi import c_int, external_call
from std.sys.info import size_of
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_abi import (
    MemberCall, MemberRef, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_FAMILY_QUERY,
    MEMBER_FIT_OPTIONS, MEMBER_BLOCK_FAMILY, member_call,
)
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.device_work_lock import device_work_at_host
from training.generator_member import generator_member_v2

comptime _THREADS = 12
comptime _ROUNDS = 64
comptime _DRAW = 4
comptime _SEED_BASE = 1000

comptime _ThreadMain = def(Int) thin abi("C") -> Int
comptime _Words = MutPointer[Int64, MutUntrackedOrigin]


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


def _draws(member: MemberRef, seed: Int) raises -> List[Float32]:
    """One Generator of `seed`, `_ROUNDS` draws of four, freed."""
    var values = List[Float32](length=_ROUNDS * _DRAW, fill=Float32(-7.0))
    var state = _new(member, seed)
    try:
        for r in range(_ROUNDS):  # driver-loop: the draws of one unit
            _uniform(member, state, values, r * _DRAW)
    except problem:
        _free(member, state)
        raise problem^
    _free(member, state)
    return values^


struct _Job(Movable):
    var unit: Int
    var status_at: Int
    var refs_at: Int

    def __init__(out self, unit: Int, status_at: Int, refs_at: Int):
        self.unit = unit
        self.status_at = status_at
        self.refs_at = refs_at


def _thread_main(arg: Int) abi("C") -> Int:
    """A unit's own pthread: its Generator's draws against the reference of its seed; status 1 done, 2 failed."""
    var job = UnsafePointer[_Job, MutAnyOrigin](unsafe_from_address=arg)
    var status = _Words(unsafe_from_address=job[].status_at)
    var refs = UnsafePointer[List[List[Float32]], MutAnyOrigin](unsafe_from_address=job[].refs_at)
    var u = job[].unit
    try:
        var work = device_work_at_host() if u % 2 == 0 else 0
        var got = _draws(_member(work), _SEED_BASE + u)
        for i in range(len(got)):  # small-loop: the unit's draws, compared once
            if got[i].to_bits() != refs[][u][i].to_bits():
                raise Error("draw word " + String(i) + " differs from the single-thread run")
        Atomic.store[ordering=Ordering.RELEASE](status, Int64(1))
    except problem:
        print("generator_threads: unit", u, "failed:", String(problem))
        Atomic.store[ordering=Ordering.RELEASE](status, Int64(2))
    return 0


def test_generators_on_twelve_threads() raises:
    """Twelve pthreads, each its own Generator, `uniform(shape=4)` 64 times: every draw equal to the single-thread
    run of its seed (module note)."""
    var refs = List[List[Float32]]()
    for u in range(_THREADS):  # driver-loop: the single-thread references, before any unit starts
        refs.append(_draws(_member(0), _SEED_BASE + u))
    require(refs[0][0].to_bits() != Float32(-7.0).to_bits(), "the single-thread draw wrote its words")
    require(refs[0][0].to_bits() != refs[1][0].to_bits(), "two seeds draw different words")
    var status = List[Int64](length=_THREADS, fill=Int64(0))
    var jobs = List[_Job]()
    for u in range(_THREADS):  # driver-loop: the units' jobs, made before any thread starts (the list never moves)
        jobs.append(_Job(u, Int(status.unsafe_ptr()) + u * 8, Int(UnsafePointer(to=refs))))
    var tids = List[Int64](length=_THREADS, fill=Int64(0))
    var start: _ThreadMain = _thread_main
    var code = UnsafePointer(to=start).bitcast[Int]()[]
    _ = start
    var started = 0
    for u in range(_THREADS):  # driver-loop: one pthread per unit
        var rc = external_call["pthread_create", c_int](Int(tids.unsafe_ptr()) + u * 8, 0, code,
                                                        Int(jobs.unsafe_ptr()) + u * size_of[_Job]())
        if rc == 0:
            started += 1
    for u in range(_THREADS):  # driver-loop: join the started threads
        if tids[u] != 0:
            _ = external_call["pthread_join", c_int](Int(tids[u]), 0)
    var done = 0
    for u in range(_THREADS):  # small-loop: the units' status words
        if Atomic.load[ordering=Ordering.ACQUIRE](_Words(unsafe_from_address=Int(status.unsafe_ptr()) + u * 8)) == 1:
            done += 1
    require(started == _THREADS, "every unit's pthread started (" + String(started) + " of 12)")
    require(done == _THREADS, String(_THREADS - done) + " of 12 units failed (printed above)")
    _ = len(jobs)  # read by the threads until the joins
    _ = len(status)
    _ = len(refs)


def main() raises:
    var suite = TestSuite()
    suite.test[test_generators_on_twelve_threads]()
