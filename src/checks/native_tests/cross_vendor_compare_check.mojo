# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE-TIME CROSS-VENDOR TEST'S COMPARE, its refusals (lane w604, 2026-12-21). The verdict the compare role of
core/multi_gpu_evidence.mojo applies (core/multi_gpu_verdict.mojo `xv_verdict`; the compare runs inside the library's
internal C function `mojolearn_verify_multi_gpu`) held on role records built here, no GPU, no socket, no file: a run
whose two workers report one vendor is REFUSED with cross=vendors and accepted in a rehearsal; a run whose workers did
not overlap in time (one machine after the other) is REFUSED in words; a run missing a round of a worker is REFUSED; a
digest moved by the compare's own tamper (`xv_tampered`, its `tamper=yes`) is DIFFER at the end, and one per-step
digest moved is DIFFER at that step; a reference of another vendor that differs is DIFFER; a rehearsal on a CPU library
whose transformer case did not run is NOT_ON_COLUMN and does not fail, and the same record outside a rehearsal is
REFUSED.

    pixi run mojo run -I src src/checks/native_tests/cross_vendor_compare_check.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.multi_gpu_verdict import (
    XvRole, XvCoordinator, XvVerdict, xv_verdict, xv_failing, xv_tampered,
    XV_MATCH, XV_DIFFER, XV_REFUSED, XV_NOT_ON_COLUMN, XV_CROSS_NONE, XV_CROSS_VENDORS, XV_CROSS_REHEARSAL,
)

comptime _STEPS = 6
comptime _T0 = 1_766_300_000_000  # a unix time in milliseconds (2025-12-21): every span below is after it


def _digest(step: Int) -> String:
    """A 64-hex-digit stand-in for the state hash after `step` (0: the final one)."""
    var text = String("")
    for _ in range(8):  # small-loop(eight words of a digest)
        text += String("0123456") + String(step % 10)
    return text^


def _role(label: String, vendor: String, start: Int, end: Int) -> XvRole:
    """A role that ran on a GPU of `vendor` from `start` to `end` ms after _T0, every digest the one-process run's."""
    var got = XvRole(label.copy(), _digest(_STEPS), String(""))
    for s in range(_STEPS):  # small-loop(the case's steps)
        got.steps.append(_digest(s + 1))
    got.vendor = vendor.copy()
    got.column = String("gpu")
    got.device = 0
    got.start_ms = _T0 + start
    got.end_ms = _T0 + end
    return got^


def _coordinator(start: Int, end: Int, vendors: List[String]) -> XvCoordinator:
    var got = XvCoordinator(String(""))
    got.start_ms = _T0 + start
    got.end_ms = _T0 + end
    got.rounds = _STEPS
    got.names = [String("cross-vendor-0"), String("cross-vendor-1")]
    got.vendors = vendors.copy()
    return got^


struct _Run(Movable):
    """One cross-vendor record as the compare reads it: two workers, each machine's reference, the Coordinator."""
    var workers: List[XvRole]
    var references: List[XvRole]
    var coordinator: XvCoordinator

    def __init__(out self, first: String, second: String):
        """Worker 0 and reference 0 on `first`, worker 1 and reference 1 on `second`, the two workers overlapping
        in time (0 .. 600 000 ms and 5 000 .. 610 000 ms) inside the Coordinator's span."""
        self.workers = List[XvRole]()
        self.workers.append(_role(String("worker 0"), first, 0, 600_000))
        self.workers.append(_role(String("worker 1"), second, 5_000, 610_000))
        self.references = List[XvRole]()
        self.references.append(_role(String("reference 0"), first, 620_000, 640_000))
        self.references.append(_role(String("reference 1"), second, 615_000, 650_000))
        var vendors: List[String] = [first.copy(), second.copy()]
        self.coordinator = _coordinator(-1_000, 611_000, vendors)

    def verdict(self, cross: Int) -> XvVerdict:
        return xv_verdict(self.references[0], String(""), self.workers, self.references, self.coordinator, cross,
                          _STEPS)


def _expect(got: XvVerdict, verdict: String, words: String, what: String) raises:
    require(got.verdict == verdict, what + ": the compare said " + got.verdict + " (" + got.why + "), expected "
            + verdict)
    require(got.why.find(words) >= 0, what + ": the compare's words '" + got.why + "' do not say '" + words + "'")


def test_nvidia_and_amd_at_the_same_time_match() raises:
    var run = _Run(String("nvidia"), String("amd"))
    var got = run.verdict(XV_CROSS_VENDORS)
    require(got.verdict == XV_MATCH, "a cross-vendor run with four equal digests: " + got.verdict + " " + got.why)
    require(not xv_failing(got.verdict), "MATCH fails")


def test_two_workers_of_one_vendor_are_refused() raises:
    var run = _Run(String("nvidia"), String("nvidia"))
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("both ran on nvidia"), String("two NVIDIA workers"))
    # the rehearsal (one machine) accepts equal vendors
    var rehearsed = run.verdict(XV_CROSS_REHEARSAL)
    require(rehearsed.verdict == XV_MATCH, "a rehearsal of one vendor: " + rehearsed.verdict + " " + rehearsed.why)


def test_a_coordinator_that_saw_one_vendor_twice_is_refused() raises:
    var run = _Run(String("nvidia"), String("amd"))
    run.coordinator.vendors = [String("nvidia"), String("nvidia")]
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("admitted two workers that declared nvidia"),
            String("the Coordinator's own vendor record"))


def test_a_cpu_worker_is_refused() raises:
    var run = _Run(String("nvidia"), String("amd"))
    run.workers[1].column = String("cpu")
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("not a GPU"), String("a worker on the CPU column"))


def test_a_missing_reference_of_a_vendor_is_refused() raises:
    var run = _Run(String("nvidia"), String("amd"))
    run.references[1].vendor = String("nvidia")
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("no one-process reference ran on amd"),
            String("no AMD reference"))


def test_one_machine_after_the_other_is_refused() raises:
    var run = _Run(String("nvidia"), String("amd"))
    # worker 1 started after worker 0 ended: one after the other, never at the same time
    run.workers[1].start_ms = _T0 + 600_001
    run.workers[1].end_ms = _T0 + 1_200_000
    run.coordinator.end_ms = _T0 + 1_210_000
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("did not train at the same time"),
            String("one machine after the other"))
    # a rehearsal checks it too: the overlap is the test's, not the vendors'
    _expect(run.verdict(XV_CROSS_REHEARSAL), XV_REFUSED, String("did not train at the same time"),
            String("a rehearsal one after the other"))


def test_a_worker_outside_the_coordinator_is_refused() raises:
    var run = _Run(String("nvidia"), String("amd"))
    run.coordinator.start_ms = _T0 + 700_000
    run.coordinator.end_ms = _T0 + 800_000
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("was not joined while the Coordinator ran"),
            String("a Coordinator that ran later"))


def test_a_role_without_a_span_is_refused() raises:
    var run = _Run(String("nvidia"), String("amd"))
    run.workers[0].start_ms = 0
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("recorded no start and end time"),
            String("a worker with no span"))


def test_a_missing_round_is_refused() raises:
    var run = _Run(String("nvidia"), String("amd"))
    run.coordinator.rounds = _STEPS - 1
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("rounds of the case's"), String("a round missing"))
    var uneven = _Run(String("nvidia"), String("amd"))
    uneven.coordinator.uneven = 1
    _expect(uneven.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("one state per worker"),
            String("a round without one worker's state"))


def test_the_compare_tamper_is_seen() raises:
    var run = _Run(String("nvidia"), String("amd"))
    var moved = xv_tampered(run.workers[1].digest)
    require(moved != run.workers[1].digest and moved.byte_length() == 64, "the tamper moved nothing: " + moved)
    run.workers[1].digest = moved^
    _expect(run.verdict(XV_CROSS_VENDORS), XV_DIFFER, String("worker 1 (amd) ended at"),
            String("worker 1's final digest tampered"))
    require(xv_failing(XV_DIFFER), "DIFFER does not fail")
    require(xv_tampered(String("")) == "", "the tamper made a digest out of none")
    require(xv_tampered(String("ab9")) == "aba" and xv_tampered(String("abf")) == "ab0", "the tamper's digit rule")


def test_a_step_that_differs_is_named() raises:
    var run = _Run(String("nvidia"), String("amd"))
    run.workers[0].steps[3] = xv_tampered(run.workers[0].steps[3])
    _expect(run.verdict(XV_CROSS_VENDORS), XV_DIFFER, String("worker 0 (nvidia) after step 4"),
            String("worker 0's fourth step"))
    var other = _Run(String("nvidia"), String("amd"))
    other.references[1].steps[0] = xv_tampered(other.references[1].steps[0])
    _expect(other.verdict(XV_CROSS_VENDORS), XV_DIFFER, String("reference 1 (amd) after step 1"),
            String("the AMD reference's first step"))
    var short = _Run(String("nvidia"), String("amd"))
    _ = short.workers[1].steps.pop()
    _expect(short.verdict(XV_CROSS_VENDORS), XV_DIFFER, String("recorded 5 step digests"),
            String("a worker one step short"))


def test_a_refused_worker_is_reported_first() raises:
    var run = _Run(String("nvidia"), String("nvidia"))
    run.workers[1].error = String("RuntimeError: the join timed out")
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("worker 1: RuntimeError: the join timed out"),
            String("a worker that refused"))


def test_a_cpu_rehearsal_is_not_on_column() raises:
    var run = _Run(String("cpu"), String("cpu"))
    var words = String("this CPU library has none")
    run.references[0].skipped = words.copy()
    run.references[0].digest = String("")
    var rehearsed = run.verdict(XV_CROSS_REHEARSAL)
    require(rehearsed.verdict == XV_NOT_ON_COLUMN, "a CPU rehearsal: " + rehearsed.verdict + " " + rehearsed.why)
    require(not xv_failing(rehearsed.verdict), "NOT_ON_COLUMN fails a rehearsal")
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, words, String("not on the column outside a rehearsal"))
    _expect(run.verdict(XV_CROSS_NONE), XV_REFUSED, words, String("not on the column, os processes"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
