# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""TWO-STATE CALLS OFF THE PROCESS LOCK (lane core10, wave 6 item 5; core/process_lock.mojo "TWO-STATE CALLS"):

  * the kinds the design frees (Generator, Sequential) carry MEMBER_GIL_FREE | MEMBER_STATE_LOCKED, and their states
    get their own core lock at mint (MemberStateEntry.state_lock);
  * a one-state hold of such a state takes ITS lock, not the process lock; 8 units across the host cores each hold
    their own state's lock at once (none waits for another: the process lock is never taken);
  * a two-state hold takes the process lock first, then both states' locks (ascending), and gives all back.

The member-level two-thread runs of the freed kinds' own work (two Sequential fits, two Generator draws at once, each
equal to its single-thread run) are the lock_device_threads.mojo harness's form; RUN OWED with a Sequential case
(its layers made through `add`) when the harness takes a method query (see core10-RESULT.md "Item 5").
Light: no fit, no device: a few states made and freed.
"""
from std.testing import TestSuite
from std.atomic import Atomic, Ordering
from checks.native_tests.testsuite_cases import check_cases, require
from core.member_abi import MEMBER_GIL_FREE, MEMBER_STATE_LOCKED
from core.member_schema import schema_find
from core.member_schema_types import SchemaValue
from core.member_state_ops import member_state_new_named, member_state_free
from core.member_state_table import member_state_find
from core.process_lock import (ProcessLockHold, process_lock_at, process_lock_owned, PROCESS_LOCK_STATE_LOCKED,
                               PROCESS_LOCK_GIL_FREE)


def _made(name: String) raises -> Int:
    return member_state_new_named(schema_find(name), List[String](), List[SchemaValue]())


def test_the_bits_mirror() raises:
    require(PROCESS_LOCK_STATE_LOCKED == MEMBER_STATE_LOCKED, "process_lock's mirror of MEMBER_STATE_LOCKED")
    require(PROCESS_LOCK_GIL_FREE == MEMBER_GIL_FREE, "process_lock's mirror of MEMBER_GIL_FREE")


def test_freed_kinds_carry_the_bits() raises:
    var names: List[String] = ["Generator", "Sequential"]
    for k in range(len(names)):  # small-loop(the freed kinds)
        var h = _made(names[k])
        var entry = member_state_find(h)
        var mask = entry[].record.mask
        var lock_at = entry[].state_lock
        var family = entry[].family
        member_state_free(family, h)
        require((mask & MEMBER_GIL_FREE) != 0 and (mask & MEMBER_STATE_LOCKED) != 0,
                names[k] + " carries MEMBER_GIL_FREE | MEMBER_STATE_LOCKED")
        require(lock_at != 0, names[k] + "'s state has its own lock")


def test_one_state_holds_run_at_once() raises:
    # 8 units, each its own Generator: each holds its state's lock (never the process lock) while the others hold theirs
    var plock = process_lock_at()
    var bad = List[Int64](length=1, fill=Int64(0))
    var bad_at = Int(bad.unsafe_ptr())

    def body(unit: Int) raises {imm plock, imm bad_at}:
        var h = _made(String("Generator"))
        var entry = member_state_find(h)
        var hold = ProcessLockHold(entry[].process_lock, entry[].record.mask, entry[].state_lock)
        var took_process = process_lock_owned(plock)
        var took_own = process_lock_owned(entry[].state_lock)
        hold.give()
        var family = entry[].family
        member_state_free(family, h)
        if took_process or not took_own:
            _ = Atomic[Int64].fetch_add(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=bad_at), Int64(1))
            raise Error("unit " + String(unit) + ": a one-state hold took the process lock or not its own")

    check_cases("one-state holds", 8, body)
    require(Atomic.load[ordering=Ordering.ACQUIRE](MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=bad_at)) == 0,
            "every one-state hold took its own lock only")
    _ = len(bad)


def test_two_state_hold_takes_the_process_lock_first() raises:
    var a = _made(String("Sequential"))
    var b = _made(String("Sequential"))
    var ea = member_state_find(a)
    var eb = member_state_find(b)
    var plock = process_lock_at()
    var hold = ProcessLockHold(plock, 0)
    hold.add_state(ea[].state_lock if a < b else eb[].state_lock)
    hold.add_state(eb[].state_lock if a < b else ea[].state_lock)
    var all_held = process_lock_owned(plock) and process_lock_owned(ea[].state_lock) and process_lock_owned(
        eb[].state_lock)
    hold.give()
    var none_held = not process_lock_owned(plock) and not process_lock_owned(ea[].state_lock) and not process_lock_owned(
        eb[].state_lock)
    var fa = ea[].family
    member_state_free(fa, a)
    member_state_free(fa, b)
    require(all_held, "a two-state hold holds the process lock and both states' locks")
    require(none_held, "give() gives every lock back")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
