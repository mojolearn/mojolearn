# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device-work lock (core/device_work_lock.mojo, lane device-lock 2026-12-06) on the CPU column: the lock object
and its rules need no GPU. Checked: two host threads that take one device's lock never hold it at once (the
serialization every GPU entry relies on); a nested take on the holding thread is one more level, not a wait (the
re-entrancy a META fit's member calls rely on); a holder's host split lends the lock, so its workers' takes run one at
a time and the split finishes (no deadlock: the holder waits on the workers); a CPU route (address 0) takes nothing.
"""
from std.testing import TestSuite
from std.atomic import Atomic, Ordering
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, require
from core.host_parallel import host_parallelize
from core.resident_upload_count import handoff_crossing_note, handoff_crossings
from core.step_words import StepWords
from core.device_work_lock import (
    DeviceWorkHold, device_work_at, device_work_take, device_work_give, device_work_plan_bind, device_work_plan_unbind,
)

comptime _ROUNDS = 2000
comptime _THREADS = 4


def _overlap_rounds(at: Int, inside: Int, peak: Int, entered: Int) raises:
    """`_ROUNDS` takes of the lock at `at`: inside each, the shared `inside` count must be 1 (no other thread inside),
    recorded in `peak`; `entered` counts the takes."""
    var inside_w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=inside)
    var peak_w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=peak)
    var entered_w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=entered)
    for _ in range(_ROUNDS):  # driver-loop: the rounds of one thread
        var hold = DeviceWorkHold(at)
        var now = Atomic[Int64].fetch_add(inside_w, Int64(1)) + 1
        if now > Atomic.load[ordering=Ordering.ACQUIRE](peak_w):
            Atomic.store[ordering=Ordering.RELEASE](peak_w, now)
        _ = Atomic[Int64].fetch_add(entered_w, Int64(1))
        _ = Atomic[Int64].fetch_add(inside_w, Int64(-1))
        hold.give()


def test_threads_serialized() raises:
    """Four host threads taking one device's lock: never two inside at once, every take entered."""
    comptime if CPU_COLUMN_BUILD:
        var at = device_work_at(1)
        require(at != 0, "device_work_at(1) answers the table")
        var words = List[Int64](length=3, fill=Int64(0))
        var base = Int(words.unsafe_ptr())

        def body(unit: Int) raises {imm at, imm base}:
            _overlap_rounds(at, base, base + 8, base + 16)

        check_cases("device_work_lock threads", _THREADS, body)
        require(words[1] == 1, "two threads held the device lock at once (peak " + String(words[1]) + ")")
        require(words[2] == _THREADS * _ROUNDS, "takes entered: " + String(words[2]))
        _ = words


def test_reentrant_and_cpu() raises:
    """A nested take on the holding thread is a level (same record, no wait); the last give frees it; address 0 (a CPU
    route) takes nothing."""
    comptime if CPU_COLUMN_BUILD:
        var at = device_work_at(1)
        var outer = device_work_take(at)
        var inner = device_work_take(at)
        require(outer != 0 and inner == outer, "a nested take answers the same record")
        device_work_give(inner)
        device_work_give(outer)
        require(device_work_take(0) == 0, "a CPU route takes nothing")
        require(device_work_at(0) == 0, "vendor 0 has no work address")
        # freed: another thread takes it at once (a split of two tasks, the caller holding nothing)
        var words = List[Int64](length=3, fill=Int64(0))
        var base = Int(words.unsafe_ptr())

        def one(unit: Int) raises {imm at, imm base}:
            _overlap_rounds(at, base, base + 8, base + 16)

        check_cases("device_work_lock after release", 2, one)
        require(words[2] == 2 * _ROUNDS, "the freed lock was taken by both threads")
        _ = words


def test_lend_to_split() raises:
    """The holder opens a host split whose tasks each take the lock: lent, they run one at a time and the split
    joins (without the lend the workers would wait on the holder, which waits on them)."""
    comptime if CPU_COLUMN_BUILD:
        var at = device_work_at(1)
        var hold = DeviceWorkHold(at)
        var words = List[Int64](length=3, fill=Int64(0))
        var base = Int(words.unsafe_ptr())

        def task(unit: Int) {imm at, imm base}:
            try:
                _overlap_rounds(at, base, base + 8, base + 16)
            except:
                pass

        host_parallelize(task, _THREADS)
        require(words[1] == 1, "two guests held the lent lock at once (peak " + String(words[1]) + ")")
        require(words[2] == _THREADS * _ROUNDS, "guest takes entered: " + String(words[2]))
        # after the split the holder's own nested take is a level again
        var nested = device_work_take(at)
        require(nested != 0 and (nested & 1) == 0, "the holder's take after the lend is an owner level")
        device_work_give(nested)
        hold.give()
        _ = words


def test_rank_with_own_plan_owns_its_device() raises:
    """audit-device-lock: a task of a lending split that binds its own device plan (a rank of a multi-GPU driver on
    another GPU) takes that device's lock as an OWNER (an even token, a record other than the holder's), so ranks on
    different GPUs are never serialized on the holder's lock; a task with no plan is a guest of the holder's record (an
    odd token one past it)."""
    comptime if CPU_COLUMN_BUILD:
        var at = device_work_at(1)
        var outer = device_work_take(at)
        var tokens = List[Int](length=_THREADS, fill=0)
        var tp = tokens.unsafe_ptr()

        def task(unit: Int) {imm at, imm tp}:
            if unit % 2 == 1:
                device_work_plan_bind(unit)
            var token = device_work_take(at)
            tp[unsafe_offset=unit] = token
            device_work_give(token)
            if unit % 2 == 1:
                device_work_plan_unbind()

        host_parallelize(task, _THREADS)
        for unit in range(_THREADS):  # driver-loop: over the tasks' answers
            if unit % 2 == 1:
                require((tokens[unit] & 1) == 0 and tokens[unit] != outer,
                    "a rank with its own plan owns its device's record (task " + String(unit) + ")")
            else:
                require(tokens[unit] == outer + 1, "a task with no plan is a guest of the holder (task " + String(unit) + ")")
        device_work_give(outer)
        _ = tokens


def test_counts_are_the_holders() raises:
    """Lane w1073: what `execution_` reads. The holder of device 0's record notes two crossings and its two tasks with no
    plan one each: 4 between its two reads. The two tasks with a plan on another device (as a fit there) note one each
    too, which that device's count shows and the holder's does not. (One count for the process answered 6.)"""
    comptime if CPU_COLUMN_BUILD:
        var at = device_work_at(1)
        var outer = device_work_take(at)
        var before = handoff_crossings()
        handoff_crossing_note()
        handoff_crossing_note()
        var seen = List[Int64](length=_THREADS, fill=Int64(-1))
        var words = StepWords[DType.int64](seen.unsafe_ptr())

        def task(unit: Int) {imm words}:
            try:
                if unit % 2 == 1:
                    device_work_plan_bind(unit)
                    var other = handoff_crossings()
                    handoff_crossing_note()
                    words.store(unit, Int64(handoff_crossings() - other))
                    device_work_plan_unbind()
                else:
                    handoff_crossing_note()
            except:
                pass

        host_parallelize(task, _THREADS)
        var counted = handoff_crossings() - before
        device_work_give(outer)
        require(counted == 4, "the holder's crossings: " + String(counted) + ", not 4")
        for unit in range(1, _THREADS, 2):  # small-loop(the tasks with a plan)
            require(seen[unit] == 1, "the crossing of device " + String(unit) + "'s task is counted there")


def main() raises:
    var suite = TestSuite()
    comptime if CPU_COLUMN_BUILD:
        suite.test[test_threads_serialized]()
        suite.test[test_reentrant_and_cpu]()
        suite.test[test_lend_to_split]()
        suite.test[test_rank_with_own_plan_owns_its_device]()
        suite.test[test_counts_are_the_holders]()
    suite^.run()
