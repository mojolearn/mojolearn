# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The process lock (core/process_lock.mojo, lane lock-core 2026-12-09): the one process-wide lock the core takes at
its public entries for kinds without MOJOLEARN_GIL_FREE, every function call, loads, META constructions and the
verify. The lock object needs no GPU. Checked: several host threads taking it never hold it at once (the
serialization the untraced kinds rely on, now for every adapter of the process); a waiter blocks and then enters (every
take is entered); a nested take on the holding thread is one more level, not a wait (NESTING IS ALLOWED: the verify's
function lanes run `function_run` on the thread that holds it, and an exported entry may run another entry's body);
a META call's nested member calls are below the take sites, so they take nothing (a state call of a GIL_FREE mask
answers token 0); a GIL_FREE kind and address 0 take nothing; the mirrored GIL_FREE bit is the core's; the lock is free
again after a balanced hold (depth 0, not owned)."""
from std.testing import TestSuite
from std.atomic import Atomic, Ordering
from checks.native_tests.testsuite_cases import check_cases, require
from core.abi.abi_core import MEMBER_GIL_FREE
from core.process_lock import (
    PROCESS_LOCK_GIL_FREE, ProcessLockHold, ProcessLockScope, process_lock_at, process_lock_for, process_lock_if,
    process_lock_take, process_lock_state, process_lock_give, process_lock_owned, process_lock_depth,
)

comptime _ROUNDS = 2000
comptime _THREADS = 4


def _overlap_rounds(at: Int, mask: Int, inside: Int, peak: Int, entered: Int) raises:
    """`_ROUNDS` holds of the process lock at `at` for a state call of capability `mask`: inside each, the shared
    `inside` count must stay 1 (no other thread inside), recorded in `peak`; `entered` counts the holds. Each hold also
    nests one level, as the verify's function lanes do under its own hold."""
    var inside_w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=inside)
    var peak_w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=peak)
    var entered_w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=entered)
    for _ in range(_ROUNDS):  # driver-loop: the rounds of one thread
        var hold = ProcessLockHold(at, mask)
        var now = Atomic[Int64].fetch_add(inside_w, Int64(1)) + 1
        if now > Atomic.load[ordering=Ordering.ACQUIRE](peak_w):
            Atomic.store[ordering=Ordering.RELEASE](peak_w, now)
        var nested = ProcessLockHold(at)  # a nested public body on the holder's thread: a level, no wait
        _ = Atomic[Int64].fetch_add(entered_w, Int64(1))
        nested.give()
        _ = Atomic[Int64].fetch_add(inside_w, Int64(-1))
        hold.give()


def test_threads_serialized() raises:
    """Four host threads holding the lock for a state call of a kind WITHOUT GIL_FREE: never two inside at once, every
    hold entered (each waiter blocked, then entered), and the lock free afterwards."""
    var at = process_lock_at()
    require(at != 0, "process_lock_at answers the record")
    require(process_lock_at() == at, "the record is one per process (the same address on every lookup)")
    var words = List[Int64](length=3, fill=Int64(0))
    var base = Int(words.unsafe_ptr())

    def body(unit: Int) raises {imm at, imm base}:
        _overlap_rounds(at, 0, base, base + 8, base + 16)

    check_cases("process_lock threads", _THREADS, body)
    require(words[1] == 1, "two threads held the process lock at once (peak " + String(words[1]) + ")")
    require(words[2] == _THREADS * _ROUNDS, "holds entered: " + String(words[2]))
    require(not process_lock_owned(at), "the lock is free after every thread gave it back")
    _ = words


def test_reentrant_levels() raises:
    """The re-entrant case: a hold for a state call (a META fit: its nested member calls run below the take sites and
    take nothing), then a nested public body on the same thread (the verify's function lane) takes it again as one
    level: an odd token one past the record, the depth one, no wait; the last give frees it."""
    var at = process_lock_at()
    var outer = process_lock_state(at, 0)
    require(outer == at, "the outermost take answers the record")
    require(process_lock_owned(at), "the holder owns the lock")
    require(process_lock_depth(at) == 0, "one holder level: depth 0")
    # a META call's nested member calls (core/member_abi.mojo member_call) reach no take site; a nested GIL_FREE kind's
    # state call answers nothing even under the hold
    require(process_lock_state(at, MEMBER_GIL_FREE) == 0, "a GIL_FREE kind's call takes nothing, also under a hold")
    var inner = process_lock_take(at)
    require(inner == at + 1, "a nested take is a level (an odd token one past the record)")
    require(process_lock_depth(at) == 1, "one nested level")
    var deeper = process_lock_take(at)
    require(deeper == at + 1 and process_lock_depth(at) == 2, "a second nested level")
    process_lock_give(deeper)
    process_lock_give(inner)
    require(process_lock_depth(at) == 0 and process_lock_owned(at), "the nested gives leave the outer hold")
    process_lock_give(outer)
    require(not process_lock_owned(at), "the last give frees the lock")
    # freed: two other threads take it at once (no level was left behind)
    var words = List[Int64](length=3, fill=Int64(0))
    var base = Int(words.unsafe_ptr())

    def one(unit: Int) raises {imm at, imm base}:
        _overlap_rounds(at, 0, base, base + 8, base + 16)

    check_cases("process_lock after release", 2, one)
    require(words[2] == 2 * _ROUNDS, "the freed lock was taken by both threads")
    _ = words


def test_nothing_taken() raises:
    """What takes nothing: address 0 (a GIL_FREE function plan, a construction that is not a META's), a state of a
    GIL_FREE kind, `process_lock_if(False)`; the mirrored bit is the core's MEMBER_GIL_FREE; `process_lock_for` keeps 0
    for a GIL_FREE mask and the record otherwise."""
    require(PROCESS_LOCK_GIL_FREE == MEMBER_GIL_FREE, "process_lock's GIL_FREE bit mirrors core/member_abi.mojo")
    var at = process_lock_at()
    require(process_lock_take(0) == 0, "address 0 takes nothing")
    require(process_lock_state(0, 0) == 0, "a state with no address takes nothing")
    require(process_lock_state(at, MEMBER_GIL_FREE | 7) == 0, "a GIL_FREE kind takes nothing")
    require(process_lock_for(MEMBER_GIL_FREE) == 0, "a GIL_FREE function plan keeps 0")
    require(process_lock_for(0) == at, "any other plan keeps the record")
    require(process_lock_if(False) == 0, "a construction that needs no lock looks nothing up")
    require(process_lock_if(True) == at, "a META construction's address is the record")
    var empty = ProcessLockHold(0)
    require(empty.token == 0 and not process_lock_owned(at), "a hold of address 0 holds nothing")
    empty.give()
    process_lock_give(0)  # giving nothing is one compare
    require(not process_lock_owned(at), "nothing was left held")

    # GIL_FREE state calls on several threads: none of them takes the lock (they may all be inside at once)
    var words = List[Int64](length=3, fill=Int64(0))
    var base = Int(words.unsafe_ptr())

    def free_kind(unit: Int) raises {imm at, imm base}:
        var entered_w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=base + 16)
        for _ in range(_ROUNDS):  # driver-loop: the rounds of one thread
            var hold = ProcessLockHold(at, MEMBER_GIL_FREE)
            if hold.token != 0:
                raise Error("a GIL_FREE kind's hold took the process lock")
            _ = Atomic[Int64].fetch_add(entered_w, Int64(1))
            hold.give()

    check_cases("process_lock gil_free", _THREADS, free_kind)
    require(words[2] == _THREADS * _ROUNDS, "GIL_FREE holds entered: " + String(words[2]))
    _ = words


def test_hold_released_on_raise() raises:
    """A hold whose call raises is given back by its destructor (the C entries' refusal paths): the lock is free after
    the raise and another thread takes it."""
    var at = process_lock_at()

    def refused() raises {imm at}:
        var hold = ProcessLockHold(at, 0)
        if process_lock_owned(at):
            raise Error("refused in words")
        hold.give()

    var raised = False
    try:
        refused()
    except:
        raised = True
    require(raised, "the refusal was raised")
    require(not process_lock_owned(at) and process_lock_depth(at) == 0, "the raising hold was given back")
    var words = List[Int64](length=3, fill=Int64(0))
    var base = Int(words.unsafe_ptr())

    def again(unit: Int) raises {imm at, imm base}:
        _overlap_rounds(at, 0, base, base + 8, base + 16)

    check_cases("process_lock after a raise", 2, again)
    require(words[2] == 2 * _ROUNDS, "the lock was taken after the raise")
    _ = words


def _scoped(at: Int, early: Bool, fail: Bool) raises -> Int:
    """An entry body in the C root's form: the rest of the body inside `with ProcessLockScope(...)`, a return in the
    middle of it, a raise from it, or the end of it. Answers 1 when the lock was held inside."""
    var result = -1  # a suppressed error must fail the caller's assertion
    with ProcessLockScope(at, 0):
        var held = 1 if process_lock_owned(at) else 0
        if early:
            return held
        if fail:
            raise Error("refused in words")
        result = held + 10
    return result


def test_scope_every_exit() raises:
    """`ProcessLockScope` (the form the C root's state entries use): the lock is held inside the block and given back
    on an early return, on a raise and at the end; a GIL_FREE scope takes nothing."""
    var at = process_lock_at()
    require(_scoped(at, True, False) == 1, "held inside the scope (early return)")
    require(not process_lock_owned(at), "given back on the early return")
    require(_scoped(at, False, False) == 11, "held inside the scope (end of block)")
    require(not process_lock_owned(at), "given back at the end of the block")
    var raised = False
    try:
        _ = _scoped(at, False, True)
    except:
        raised = True
    require(raised and not process_lock_owned(at) and process_lock_depth(at) == 0, "given back on a raise")
    with ProcessLockScope(at, MEMBER_GIL_FREE):
        require(not process_lock_owned(at), "a GIL_FREE kind's scope takes nothing")


def main() raises:
    var suite = TestSuite()
    suite.test[test_scope_every_exit]()
    suite.test[test_threads_serialized]()
    suite.test[test_reentrant_levels]()
    suite.test[test_nothing_taken]()
    suite.test[test_hold_released_on_raise]()
    suite^.run()
