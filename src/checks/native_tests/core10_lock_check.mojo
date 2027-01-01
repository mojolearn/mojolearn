# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TWO-STATE CALLS OFF THE PROCESS LOCK (lane core10, wave 6 item 5; core/process_lock.mojo "TWO-STATE CALLS"):

  * the kinds the design frees (Generator, Sequential) carry MEMBER_GIL_FREE | MEMBER_STATE_LOCKED, and their states
    get their own core lock at mint (MemberStateEntry.state_lock);
  * a one-state hold of such a state takes ITS lock, not the process lock; 8 units across the host cores each hold
    their own state's lock at once (none waits for another: the process lock is never taken);
  * a two-state hold takes the process lock first, then both states' locks (ascending), and gives all back;
  * (lane core-audit2) two threads on ONE state's lock never hold it at once; a call naming three states takes their
    locks in ascending handle order however it named them (`member_state_locks_add`, the C root's body), a state named
    twice once.

The member-level two-thread runs of the freed kinds' own work (two Sequential fits, two Generator draws at once, each
equal to its single-thread run) are the lock_device_threads.mojo harness's form; RUN OWED with a Sequential case
(its layers made through `add`) when the harness takes a method query (see core10-RESULT.md "Item 5").
Light: no fit, no device: a few states minted and released.

THE STATES HERE (lane w40-heavy-import, 2026-12-12): table entries minted with the freed kinds' mask
(MEMBER_GIL_FREE | MEMBER_STATE_LOCKED) and no member state (core/member_state_table.mojo `member_state_mint` /
`member_state_release`, the table's own steps; every hold and lock below reads the entry's mask and its lock words,
nothing of the member). Was: Generator and Sequential made by name (core/member_state_ops.mojo
`member_state_new_named`), which made this program compile the whole member route (job 0101: core10_lock_check 2,960 s
and 21.7 GB alone, for a check of the lock table). That the two kinds DO carry both bits is read from the kinds
themselves by the linked tests/native/core10_lock_kinds_check.mojo (their capability mask through the C entry); that a
minted state has its own lock is asserted here (`test_minted_state_has_its_own_lock`: the slot's lock is made at mint
for every state, whatever its kind).
"""
from std.testing import TestSuite
from std.atomic import Atomic, Ordering
from checks.native_tests.testsuite_cases import check_cases, require
from core.abi.abi_core import MEMBER_GIL_FREE, MEMBER_STATE_LOCKED, MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.member_state_table import member_state_find, member_state_locks_add, member_state_mint, member_state_release
from core.process_lock import (ProcessLockHold, process_lock_at, process_lock_owned, PROCESS_LOCK_STATE_LOCKED,
                               PROCESS_LOCK_GIL_FREE)


def _made(name: String) raises -> Int:
    """A table state with the mask of the freed kind `name` (Generator and Sequential both carry MEMBER_GIL_FREE |
    MEMBER_STATE_LOCKED: tests/native/core10_lock_kinds_check.mojo), minted with no member state (module note)."""
    var record = MemberSchemaRecord()
    record.name = name.copy()
    record.mask = MEMBER_GIL_FREE | MEMBER_STATE_LOCKED
    return member_state_mint(MemberPlan(), 0, record^)


def member_state_free(_family: Int, handle: Int):
    """The minted entry released (`member_state_release`: no member state to free). `_family` keeps the call sites'
    form (the in-place check freed through core/member_state_ops.mojo)."""
    member_state_release(handle)


def test_the_bits_mirror() raises:
    require(PROCESS_LOCK_STATE_LOCKED == MEMBER_STATE_LOCKED, "process_lock's mirror of MEMBER_STATE_LOCKED")
    require(PROCESS_LOCK_GIL_FREE == MEMBER_GIL_FREE, "process_lock's mirror of MEMBER_GIL_FREE")


def test_minted_state_has_its_own_lock() raises:
    var names: List[String] = ["Generator", "Sequential"]
    for k in range(len(names)):  # small-loop(the freed kinds' masks)
        var h = _made(names[k])
        var entry = member_state_find(h)
        var lock_at = entry[].state_lock
        var family = entry[].family
        member_state_free(family, h)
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


def test_two_threads_on_one_state_lock() raises:
    # lane core-audit2: two units take ONE Generator state's own lock at once: never both inside (an atomic count of
    # the holders inside, read on entry, must be 0), each many times, and every take is given back
    var h = _made(String("Generator"))
    var entry = member_state_find(h)
    var at = entry[].process_lock
    var mask = entry[].record.mask
    var own = entry[].state_lock
    var inside = List[Int64](length=2, fill=Int64(0))  # [holders inside now, overlaps seen]
    var inside_at = Int(inside.unsafe_ptr())

    def body(unit: Int) raises {imm at, imm mask, imm own, imm inside_at}:
        var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=inside_at)
        for _ in range(2000):  # small-loop(the takes of one unit: enough to overlap on any host)
            var hold = ProcessLockHold(at, mask, own)
            if Atomic[Int64].fetch_add(words, Int64(1)) != 0:
                _ = Atomic[Int64].fetch_add(words + 1, Int64(1))
            _ = Atomic[Int64].fetch_add(words, Int64(-1))
            hold.give()

    check_cases("one state, two threads", 2, body)
    var overlaps = Atomic.load[ordering=Ordering.ACQUIRE](MutPointer[Int64, MutUntrackedOrigin](
        unsafe_from_address=inside_at) + 1)
    var free_after = not process_lock_owned(own)
    _ = len(inside)
    var family = entry[].family
    member_state_free(family, h)
    require(overlaps == 0, "two threads never held one state's lock at once (overlaps: " + String(overlaps) + ")")
    require(free_after, "every take of the state's lock was given back")


def _three_state_order(first: Int, second: Int, third: Int, a: Int, b: Int, c: Int) raises -> Bool:
    """`member_state_locks_add` over three handles named in the given order: the hold's state locks come out in
    ASCENDING handle order (a < b < c), whatever the order named, and every lock is given back."""
    var ea = member_state_find(a)
    var eb = member_state_find(b)
    var ec = member_state_find(c)
    var hold = ProcessLockHold(process_lock_at(), 0)
    var named: List[Int] = [first, second, third]
    member_state_locks_add(named^, hold)
    var ascending = (len(hold.extra) == 3 and hold.extra[0] == ea[].state_lock and hold.extra[1] == eb[].state_lock
                     and hold.extra[2] == ec[].state_lock)
    hold.give()
    var none_held = (not process_lock_owned(ea[].state_lock) and not process_lock_owned(eb[].state_lock)
                     and not process_lock_owned(ec[].state_lock))
    return ascending and none_held


def test_three_state_call_in_both_orders() raises:
    # lane core-audit2: a call naming three Sequential states takes their locks in ascending handle order whether the
    # caller named them ascending or descending (or mixed): one order for every caller, the deadlock-free rule
    var hs: List[Int] = [_made(String("Sequential")), _made(String("Sequential")), _made(String("Sequential"))]
    for i in range(1, 3):  # small-loop(three handles sorted)
        var v = hs[i]
        var j = i - 1
        while j >= 0 and hs[j] > v:
            hs[j + 1] = hs[j]
            j -= 1
        hs[j + 1] = v
    var a = hs[0]
    var b = hs[1]
    var c = hs[2]
    var up = _three_state_order(a, b, c, a, b, c)
    var down = _three_state_order(c, b, a, a, b, c)
    var mixed = _three_state_order(b, c, a, a, b, c)
    var twice = ProcessLockHold(process_lock_at(), 0)
    var repeated: List[Int] = [b, b, a]
    member_state_locks_add(repeated^, twice)
    var once_each = len(twice.extra) == 2
    twice.give()
    var family = member_state_find(a)[].family
    member_state_free(family, a)
    member_state_free(family, b)
    member_state_free(family, c)
    require(up, "named ascending: taken ascending, all given back")
    require(down, "named descending: taken ascending, all given back")
    require(mixed, "named mixed: taken ascending, all given back")
    require(once_each, "a state named twice is taken once")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
