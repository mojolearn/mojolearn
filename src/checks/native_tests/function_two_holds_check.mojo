# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TWO HOLDS OF A FUNCTION CALL, ON THREADS OF THEIR OWN (audit w1389 of lane w1382; core/function_call.mojo
`function_plan_make` THE TWO HOLDS, `_call_body_admitted`; core/process_lock.mojo).

A function that can be given no state holds the process lock across its ENTRY alone (`FunctionPlan.entry_lock`). What
that must still give, each judged here on bayes.rhat (its params: an enum, an ignored name list, the device), called
through `function_run`'s call body over its own rows file (checks/native_tests/function_plan_kit.mojo `plan_run`):

  the entry waits      two pthreads call the function while the main thread holds the process lock as a call of a kind
                       without MEMBER_GIL_FREE does (a Session's operation): neither call ends while the lock is held
                       (its entry waits for it), both end once it is given back, each with the words of the call made
                       alone, and neither thread owns the lock when its call has returned. The fault arm
                       core/sabotage/w1389_entry_hold_dropped.patch (the entry takes nothing) lets both calls end under
                       the holder: FAILS here.
  a nested call        the function called by the thread that HOLDS the lock (a function node of a Session's operation,
                       a program evaluated inside a solver's loop): its entry's take is one more level of that hold, and
                       the holder still owns the lock, at its own level, after the call (core/process_lock.mojo `_take`:
                       the odd token).
  a refused call       a call refused at admission took nothing and leaves nothing held.

THE WATCHDOG is checks/native_tests/lock_foreign_threads_check.mojo's: the main thread looks every 50 ms; a call still
running at the deadline is a hang, reported with each thread's stage, and the check aborts.
Light: 2 x 8 x 2 x 3 float64 draws (96 words), three calls and one refusal. Serial by nature: none; the point is two
callers at once."""
from std.atomic import Atomic, Ordering
from std.ffi import c_int, external_call
from std.os import abort
from std.sys.info import size_of
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.native_tests.function_plan_kit import routed_plan, function_table, plan_run
from bayes.function_rows_f6b import fn_f6b_route
from core.function_call import FunctionView, FunctionPlan
from core.member_dtypes import MEMBER_F64
from core.member_schema_types import SchemaValue
from core.process_lock import ProcessLockHold, process_lock_at, process_lock_owned, process_lock_depth
from core.result_store import result_at, result_release

comptime _THREADS = 2
comptime _DEADLINE_S = 60
#: how long the two calls are watched under the holder, in looks of 50 ms (a call of 96 words ends in far less)
comptime _HELD_LOOKS = 10

#: a thread's words: its stage (0 not started, 1 its call begun), its status (0 running, 1 done, 2 failed)
comptime _STAGE = 0
comptime _STATUS = 1
comptime _UNIT_WORDS = 2

comptime _Words = MutPointer[Int64, MutUntrackedOrigin]
comptime _Bits = MutPointer[UInt64, MutUntrackedOrigin]
comptime _ThreadMain = def(Int) thin abi("C") -> Int


def _draws(n: Int) -> List[Float64]:
    """n fixed draws (no generator: a pattern of 101 values; checks/native_tests/thin5_core_check.mojo's)."""
    var values = List[Float64](capacity=n)
    for i in range(n):  # small-loop(the fixture's values)
        values.append(Float64((i * 7919) % 101) / 10.0 + Float64(i % 3))
    return values^


def _rhat(plan_at: Int, data_at: Int, shape_at: Int, rank: Int) raises -> List[UInt64]:
    """bayes.rhat of the float64 draws at `data_at`, whose `rank` extents are the int64 words at `shape_at`, through
    `function_run`'s call body over the plan at `plan_at`: the float64 words of its answer, as bits."""
    var plan = Pointer[FunctionPlan, MutAnyOrigin](unsafe_from_address=plan_at)
    var no_keys = List[String]()
    var no_values = List[SchemaValue]()
    var no_dsts = List[FunctionView]()
    var akeys: List[String] = [String("data")]
    var arrays = List[FunctionView]()
    arrays.append(FunctionView.ranked(data_at, rank, shape_at, MEMBER_F64))
    var handle = plan_run(plan[], no_keys, no_values, akeys, arrays, no_dsts)
    var bits = List[UInt64]()
    try:
        var kept = result_at(handle)
        for f in range(len(kept[].arrays)):  # small-loop(the answer's fields)
            if kept[].arrays[f].name == "rhat":
                var at = _Bits(unsafe_from_address=Int(kept[].arrays[f].data.unsafe_ptr()))
                for i in range(kept[].arrays[f].count()):  # small-loop(the answer's six words)
                    bits.append(at[unsafe_offset=i])
    except problem:
        result_release(handle)
        raise problem^
    result_release(handle)
    return bits^


struct _Job(Movable):
    var plan_at: Int
    var data_at: Int
    var shape_at: Int
    #: the words of the call made alone, and their count
    var alone_at: Int
    var alone_n: Int
    var words_at: Int
    var lock_at: Int

    def __init__(out self, plan_at: Int, data_at: Int, shape_at: Int, alone_at: Int, alone_n: Int, words_at: Int,
                 lock_at: Int):
        self.plan_at = plan_at
        self.data_at = data_at
        self.shape_at = shape_at
        self.alone_at = alone_at
        self.alone_n = alone_n
        self.words_at = words_at
        self.lock_at = lock_at


def _thread_main(arg: Int) abi("C") -> Int:
    """One caller's own pthread (a foreign thread, as an adapter's caller is): the function called once, its answer
    compared with the call made alone; done or failed into its status word."""
    var job = Pointer[_Job, MutAnyOrigin](unsafe_from_address=arg)
    var w = _Words(unsafe_from_address=job[].words_at)
    try:
        Atomic.store[ordering=Ordering.RELEASE](w + _STAGE, Int64(1))
        var got = _rhat(job[].plan_at, job[].data_at, job[].shape_at, 4)
        var alone = _Bits(unsafe_from_address=job[].alone_at)
        if len(got) != job[].alone_n:
            raise Error("the answer holds " + String(len(got)) + " words; the call made alone gave "
                        + String(job[].alone_n))
        for i in range(len(got)):  # small-loop(the answer's six words)
            if got[i] != alone[unsafe_offset=i]:
                raise Error("word " + String(i) + " of the answer differs from the call made alone")
        if process_lock_owned(job[].lock_at):
            raise Error("the thread owns the process lock after its call returned")
        Atomic.store[ordering=Ordering.RELEASE](w + _STATUS, Int64(1))
    except problem:
        print("function_two_holds: a calling thread failed:", String(problem))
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


def _count(base: Int, which: Int, least: Int) -> Int:
    """How many of the threads' words `which` are at least `least`."""
    var n = 0
    for t in range(_THREADS):  # small-loop(the two threads' words)
        if Atomic.load[ordering=Ordering.ACQUIRE](_Words(unsafe_from_address=base + t * _UNIT_WORDS * 8)
                                                  + which) >= Int64(least):
            n += 1
    return n


def _rhat_plan() raises -> FunctionPlan:
    """bayes.rhat's plan, routed by its table's rows file (bayes/function_rows_f6b.mojo)."""
    var path = String("bayes.rhat")
    return routed_plan(path, fn_f6b_route(function_table(path)))


def test_the_entry_waits_for_a_holder() raises:
    var plan = _rhat_plan()
    var lock_at = process_lock_at()
    require(plan.entry_lock == lock_at and plan.process_lock == 0,
            "bayes.rhat can be given no state: its entry alone holds the process lock")
    var plan_at = Int(Pointer(to=plan))
    var data = _draws(2 * 8 * 6)
    var shape: List[Int64] = [2, 8, 2, 3]
    var data_at = Int(data.unsafe_ptr())
    var shape_at = Int(shape.unsafe_ptr())
    var alone = _rhat(plan_at, data_at, shape_at, 4)
    require(len(alone) == 6, "bayes.rhat of (2, 8, 2, 3) draws answers six words, got " + String(len(alone)))
    require(not process_lock_owned(lock_at), "a call made alone leaves the process lock free")
    var words = List[Int64](length=_THREADS * _UNIT_WORDS, fill=Int64(0))
    var base = Int(words.unsafe_ptr())
    var jobs = List[_Job]()
    for t in range(_THREADS):  # driver-loop: the threads' jobs, made before any thread starts (the list never moves after)
        jobs.append(_Job(plan_at, data_at, shape_at, Int(alone.unsafe_ptr()), len(alone), base + t * _UNIT_WORDS * 8,
                         lock_at))
    var tids = List[Int64](length=_THREADS, fill=Int64(0))
    var start: _ThreadMain = _thread_main
    var code = Pointer(to=start).unsafe_bitcast[Int]()[]
    _ = start
    # THE HOLDER: the process lock as a call of a kind without MEMBER_GIL_FREE takes it (mask 0: taken), held across the
    # two threads' calls
    var hold = ProcessLockHold(lock_at, 0)
    var started = 0
    for t in range(_THREADS):  # driver-loop: one pthread per caller
        var rc = external_call["pthread_create", c_int](Int(tids.unsafe_ptr()) + t * 8, 0, code,
                                                        Int(jobs.unsafe_ptr()) + t * size_of[_Job]())
        if rc != 0:
            Atomic.store[ordering=Ordering.RELEASE](_Words(unsafe_from_address=base + t * _UNIT_WORDS * 8) + _STATUS,
                                                    Int64(2))
            Atomic.store[ordering=Ordering.RELEASE](_Words(unsafe_from_address=base + t * _UNIT_WORDS * 8) + _STAGE,
                                                    Int64(1))
        else:
            started += 1
    # every thread has begun its call (or the deadline: a thread that never ran is reported below as not done)
    var waited_ms = 0
    while _count(base, _STAGE, 1) < _THREADS and waited_ms < _DEADLINE_S * 1000:  # driver-loop: the looks, 50 ms apart
        _nap()
        waited_ms += 50
    # under the holder: the calls admit their arrays and then wait at their entries; none may END
    for _ in range(_HELD_LOOKS):  # driver-loop: ten looks of 50 ms
        _nap()
    var ended_under_the_holder = _count(base, _STATUS, 1)
    var owned_while_held = process_lock_owned(lock_at)
    var depth_while_held = process_lock_depth(lock_at)
    hold.give()
    # the lock is free: both calls run their entries, one at a time, and end
    waited_ms = 0
    while _count(base, _STATUS, 1) < _THREADS:  # driver-loop: the watchdog's looks, 50 ms apart
        if waited_ms >= _DEADLINE_S * 1000:
            var text = String("function_two_holds: HANG after ") + String(_DEADLINE_S) + " s:"
            for t in range(_THREADS):  # small-loop(the two threads)
                if words[t * _UNIT_WORDS + _STATUS] == 0:
                    text += "\n  thread " + String(t) + " stage " + String(words[t * _UNIT_WORDS + _STAGE])
                    text += " (1: inside its call of bayes.rhat)"
            abort(text)
        _nap()
        waited_ms += 50
    for t in range(_THREADS):  # driver-loop: join the started threads
        if tids[t] != 0:
            _ = external_call["pthread_join", c_int](Int(tids[t]), 0)
    var failed = 0
    for t in range(_THREADS):  # small-loop(the two threads' status words)
        if words[t * _UNIT_WORDS + _STATUS] != 1:
            failed += 1
    require(started == _THREADS, "both callers' pthreads started (" + String(started) + " of 2)")
    require(ended_under_the_holder == 0, String(ended_under_the_holder) + " of 2 calls of bayes.rhat ended while another "
            + "thread held the process lock: the function's entry ran under no process lock")
    require(owned_while_held and depth_while_held == 0, "the holder kept the process lock, at its own level, while the "
            + "two calls waited")
    require(failed == 0, String(failed) + " of 2 callers failed (their words are printed above)")
    require(not process_lock_owned(lock_at), "the process lock is free after both calls")
    _ = len(jobs)  # read by the threads until the joins
    _ = len(words)
    _ = len(alone)
    _ = len(data)
    _ = len(shape)
    _ = plan.layout.table.byte_length()  # read through `plan_at` by the threads until the joins (AGENTS.md part 6)


def test_a_nested_call_is_one_more_level() raises:
    var plan = _rhat_plan()
    var lock_at = process_lock_at()
    var plan_at = Int(Pointer(to=plan))
    var data = _draws(2 * 8 * 6)
    var shape: List[Int64] = [2, 8, 2, 3]
    var alone = _rhat(plan_at, Int(data.unsafe_ptr()), Int(shape.unsafe_ptr()), 4)
    # the caller holds the lock across its whole call, as a Session's operation does; the function node inside it
    var hold = ProcessLockHold(lock_at, 0)
    var inside = _rhat(plan_at, Int(data.unsafe_ptr()), Int(shape.unsafe_ptr()), 4)
    var owned = process_lock_owned(lock_at)
    var depth = process_lock_depth(lock_at)
    hold.give()
    require(owned, "the holder still owns the process lock after a function it called returned: the entry's take was "
            + "one more level of the hold, not the hold itself")
    require(depth == 0, "the entry gave back exactly the level it took (depth " + String(depth) + ")")
    require(not process_lock_owned(lock_at), "the holder's own give frees the lock")
    var same = len(inside) == len(alone)
    for i in range(min(len(inside), len(alone))):  # small-loop(the answer's six words)
        same = same and inside[i] == alone[i]
    require(same, "a call under a holder answers the words of the call made alone")
    _ = len(data)
    _ = len(shape)
    _ = plan.layout.table.byte_length()  # read through `plan_at` (AGENTS.md part 6)


def test_a_refused_call_holds_nothing() raises:
    var plan = _rhat_plan()
    var lock_at = process_lock_at()
    var plan_at = Int(Pointer(to=plan))
    var data = _draws(6)
    var line: List[Int64] = [6]
    var refused = False
    try:
        _ = _rhat(plan_at, Int(data.unsafe_ptr()), Int(line.unsafe_ptr()), 1)
    except:
        refused = True
    require(refused, "bayes.rhat of one axis is refused (its data has a chain and a draw axis)")
    require(not process_lock_owned(lock_at) and process_lock_depth(lock_at) == 0,
            "a refused call leaves the process lock free")
    _ = len(data)
    _ = len(line)
    _ = plan.layout.table.byte_length()  # read through `plan_at` (AGENTS.md part 6)


def main() raises:
    var suite = TestSuite()
    suite.test[test_a_refused_call_holds_nothing]()
    suite.test[test_a_nested_call_is_one_more_level]()
    suite.test[test_the_entry_waits_for_a_holder]()
    suite^.run()
