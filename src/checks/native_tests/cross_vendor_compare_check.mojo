# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# ============================================================================================================
# This file is the small CPU check of the VERDICT RULES of THE JOINT AMD + NVIDIA TEST (two vendors required, both
# workers in every round, four equal digests, a tampered digest fails). This check runs with the other native checks.
# THE JOINT AMD + NVIDIA TEST ITSELF (tools/ops/cross_vendor_once.sh) is ONE TIME, AD HOC, NEVER PART OF CI / CD, OF
# VERIFY, OF A RELEASE OR OF ANY TIER: it is run once, by hand, when Andrew asks for it.
# ============================================================================================================
"""THE ONE-TIME CROSS-VENDOR TEST'S COMPARE, its refusals (lane w604, 2026-12-21; audit w604a). The verdict the compare
role of core/multi_gpu_evidence.mojo applies (core/multi_gpu_verdict.mojo `xv_verdict`; the compare runs inside the
library's internal C function `mojolearn_verify_multi_gpu`) held on role records built here, no GPU, no socket, no
file. Each rule has its case: two workers of one vendor (two NVIDIA) are REFUSED with cross=vendors and accepted in a
rehearsal; a worker whose library is neither NVIDIA nor AMD, a worker on the CPU column, a worker whose vendor the
Coordinator recorded otherwise and a vendor without its own reference are REFUSED; a run in which the Coordinator did
not receive every worker's commit inside every round (one machine after the other) is REFUSED in words, in a rehearsal
too, and a run whose two machines' clocks are minutes apart but whose Coordinator received both workers in every round
is a MATCH; a run missing a round, a row without one worker's state or a worker the Coordinator did not admit is
REFUSED; a digest moved by the compare's own tamper (`xv_tampered`, its `tamper=yes`) is DIFFER at the end, one per-step
digest moved is DIFFER at that step, a worker's step digest that is not the state the Coordinator received from it is
DIFFER; a rehearsal on a CPU library whose transformer case did not run is NOT_ON_COLUMN and does not fail, and the
same record outside a rehearsal is REFUSED.

    pixi run mojo run -I src src/checks/native_tests/cross_vendor_compare_check.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.multi_gpu_verdict import (
    XvRole, XvCoordinator, XvVerdict, xv_verdict, xv_failing, xv_tampered,
    XV_MATCH, XV_DIFFER, XV_REFUSED, XV_NOT_ON_COLUMN, XV_CROSS_NONE, XV_CROSS_VENDORS, XV_CROSS_REHEARSAL,
    XV_VENDOR_NVIDIA, XV_VENDOR_AMD,
)

comptime _STEPS = 6
comptime _T0 = 1_766_300_000_000  # a unix time in milliseconds (2025-12-21): every span below is after it


def _digest(step: Int) -> String:
    """A 64-hex-digit stand-in for the state hash after `step` (0: the final one)."""
    var text = String("")
    for _ in range(8):  # small-loop(eight words of a digest)
        text += String("0123456") + String(step % 10)
    return text^


def _role(label: String, joined_as: String, vendor: String, start: Int, end: Int) -> XvRole:
    """A role that ran on a GPU of `vendor` from `start` to `end` ms after _T0 of its own machine's clock, every
    digest the one-process run's; a worker joined the Coordinator as `joined_as` ("" for a reference)."""
    var got = XvRole(label.copy(), _digest(_STEPS), String(""))
    for s in range(_STEPS):  # small-loop(the case's steps)
        got.steps.append(_digest(s + 1))
    got.joined_as = joined_as.copy()
    got.vendor = vendor.copy()
    got.column = String("gpu")
    got.device = 0
    got.start_ms = _T0 + start
    got.end_ms = _T0 + end
    return got^


def _coordinator(start: Int, end: Int, vendors: List[String]) -> XvCoordinator:
    """A Coordinator that admitted cross-vendor-0 and cross-vendor-1 (declaring `vendors`), drove the case's rounds,
    received both workers' commits inside every round on its clock, and recorded the one-process run's state of each."""
    var got = XvCoordinator(String(""))
    got.start_ms = _T0 + start
    got.end_ms = _T0 + end
    got.rounds = _STEPS
    got.names = [String("cross-vendor-0"), String("cross-vendor-1")]
    got.vendors = vendors.copy()
    for s in range(_STEPS):  # small-loop(the case's steps)
        got.states.append(_digest(s + 1))
        got.states.append(_digest(s + 1))
    got.receipts = 2 * _STEPS
    return got^


struct _Run(Movable):
    """One cross-vendor record as the compare reads it: two workers, each machine's reference, the Coordinator."""
    var workers: List[XvRole]
    var references: List[XvRole]
    var coordinator: XvCoordinator

    def __init__(out self, first: String, second: String):
        """Worker 0 and reference 0 on `first`, worker 1 and reference 1 on `second`, the two workers overlapping
        in time on one clock (0 .. 600 000 ms and 5 000 .. 610 000 ms) inside the Coordinator's span."""
        self.workers = List[XvRole]()
        self.workers.append(_role(String("worker 0"), String("cross-vendor-0"), first, 0, 600_000))
        self.workers.append(_role(String("worker 1"), String("cross-vendor-1"), second, 5_000, 610_000))
        self.references = List[XvRole]()
        self.references.append(_role(String("reference 0"), String(""), first, 620_000, 640_000))
        self.references.append(_role(String("reference 1"), String(""), second, 615_000, 650_000))
        var vendors: List[String] = [first.copy(), second.copy()]
        self.coordinator = _coordinator(-1_000, 611_000, vendors)

    def verdict(self, cross: Int) -> XvVerdict:
        return xv_verdict(self.references[0], String(""), self.workers, self.references, self.coordinator, cross,
                          _STEPS)


def _nvidia_amd() -> _Run:
    return _Run(String(XV_VENDOR_NVIDIA), String(XV_VENDOR_AMD))


def _expect(got: XvVerdict, verdict: String, words: String, what: String) raises:
    require(got.verdict == verdict, what + ": the compare said " + got.verdict + " (" + got.why + "), expected "
            + verdict)
    require(got.why.find(words) >= 0, what + ": the compare's words '" + got.why + "' do not say '" + words + "'")


def test_nvidia_and_amd_at_the_same_time_match() raises:
    var run = _nvidia_amd()
    var got = run.verdict(XV_CROSS_VENDORS)
    require(got.verdict == XV_MATCH, "a cross-vendor run with four equal digests: " + got.verdict + " " + got.why)
    require(not xv_failing(got.verdict), "MATCH fails")


def test_two_workers_of_one_vendor_are_refused() raises:
    var run = _Run(String(XV_VENDOR_NVIDIA), String(XV_VENDOR_NVIDIA))
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("both ran on NVIDIA"), String("two NVIDIA workers"))
    var amd = _Run(String(XV_VENDOR_AMD), String(XV_VENDOR_AMD))
    _expect(amd.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("never two of one vendor"), String("two AMD workers"))
    # the rehearsal (one machine) accepts equal vendors
    var rehearsed = run.verdict(XV_CROSS_REHEARSAL)
    require(rehearsed.verdict == XV_MATCH, "a rehearsal of one vendor: " + rehearsed.verdict + " " + rehearsed.why)


def test_a_vendor_other_than_nvidia_and_amd_is_refused() raises:
    var run = _Run(String(XV_VENDOR_NVIDIA), String("metal"))
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("joins an NVIDIA GPU and an AMD GPU"),
            String("an Apple worker in the real run"))


def test_the_vendor_is_the_library_word_not_the_callers() raises:
    # the caller's gpu= / driver= words are descriptive: an NVIDIA library that says "AMD Instinct MI300X" is still
    # NVIDIA, so two NVIDIA workers stay refused
    var run = _Run(String(XV_VENDOR_NVIDIA), String(XV_VENDOR_NVIDIA))
    run.workers[1].gpu = String("AMD_Instinct_MI300X")
    run.workers[1].driver = String("rocm-6.2")
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("both ran on NVIDIA"),
            String("a wrong caller word on an NVIDIA worker"))


def test_a_coordinator_that_saw_another_vendor_is_refused() raises:
    var run = _nvidia_amd()
    run.coordinator.vendors = [String(XV_VENDOR_NVIDIA), String(XV_VENDOR_NVIDIA)]
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("the Coordinator recorded its hello as NVIDIA"),
            String("the Coordinator's own vendor record"))


def test_a_cpu_worker_is_refused() raises:
    var run = _nvidia_amd()
    run.workers[1].column = String("cpu")
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("not a GPU"), String("a worker on the CPU column"))


def test_a_missing_reference_of_a_vendor_is_refused() raises:
    var run = _nvidia_amd()
    run.references[1].vendor = String(XV_VENDOR_NVIDIA)
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("no one-process reference ran on AMD"),
            String("no AMD reference"))


def test_one_machine_after_the_other_is_refused() raises:
    var run = _nvidia_amd()
    # worker 1 trained after worker 0: in no round did the Coordinator receive both commits (it received worker 0's
    # rounds, then worker 1's), whatever the machines' clocks say
    run.coordinator.receipts = _STEPS
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("did not train at the same time"),
            String("one machine after the other"))
    # a rehearsal checks it too: the same time is the test's, not the vendors'
    _expect(run.verdict(XV_CROSS_REHEARSAL), XV_REFUSED, String("did not train at the same time"),
            String("a rehearsal one after the other"))
    # and two wall clocks that agree do not save it
    run.workers[1].start_ms = run.workers[0].start_ms
    run.workers[1].end_ms = run.workers[0].end_ms
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("did not train at the same time"),
            String("one after the other with spans that agree"))


def test_machines_whose_clocks_differ_by_minutes_still_match() raises:
    var run = _nvidia_amd()
    # the AMD machine's clock runs 20 minutes behind: its worker's span ends before the NVIDIA worker's starts and
    # outside the Coordinator's span, yet the Coordinator received both workers in every round
    run.workers[1].start_ms = _T0 - 1_200_000 + 5_000
    run.workers[1].end_ms = _T0 - 1_200_000 + 610_000
    run.references[1].start_ms = _T0 - 1_200_000 + 615_000
    run.references[1].end_ms = _T0 - 1_200_000 + 650_000
    var got = run.verdict(XV_CROSS_VENDORS)
    require(got.verdict == XV_MATCH, "a simultaneous run with a 20-minute clock skew: " + got.verdict + " " + got.why)
    # and 20 minutes ahead
    run.workers[1].start_ms = _T0 + 1_200_000 + 5_000
    run.workers[1].end_ms = _T0 + 1_200_000 + 610_000
    var ahead = run.verdict(XV_CROSS_VENDORS)
    require(ahead.verdict == XV_MATCH, "a simultaneous run 20 minutes ahead: " + ahead.verdict + " " + ahead.why)


def test_a_role_without_a_span_is_refused() raises:
    var run = _nvidia_amd()
    run.workers[0].start_ms = 0
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("recorded no start and end time"),
            String("a worker with no span"))
    var coordinator = _nvidia_amd()
    coordinator.coordinator.end_ms = coordinator.coordinator.start_ms - 1
    _expect(coordinator.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("the Coordinator recorded no start and end"),
            String("a Coordinator whose end is before its start"))


def test_a_missing_round_is_refused() raises:
    var run = _nvidia_amd()
    run.coordinator.rounds = _STEPS - 1
    _expect(run.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("rounds of the case's"), String("a round missing"))
    var uneven = _nvidia_amd()
    uneven.coordinator.uneven = 1
    _expect(uneven.verdict(XV_CROSS_VENDORS), XV_REFUSED, String("one state per worker"),
            String("a round without one worker's state"))
    var stranger = _nvidia_amd()
    stranger.coordinator.names = [String("cross-vendor-0"), String("someone-else")]
    _expect(stranger.verdict(XV_CROSS_REHEARSAL), XV_REFUSED, String("admitted no worker named 'cross-vendor-1'"),
            String("a worker the Coordinator did not admit"))


def test_the_compare_tamper_is_seen() raises:
    var run = _nvidia_amd()
    var moved = xv_tampered(run.workers[1].digest)
    require(moved != run.workers[1].digest and moved.byte_length() == 64, "the tamper moved nothing: " + moved)
    run.workers[1].digest = moved^
    _expect(run.verdict(XV_CROSS_VENDORS), XV_DIFFER, String("worker 1 (hip) ended at"),
            String("worker 1's final digest tampered"))
    require(xv_failing(XV_DIFFER), "DIFFER does not fail")
    require(xv_tampered(String("")) == "", "the tamper made a digest out of none")
    require(xv_tampered(String("ab9")) == "aba" and xv_tampered(String("abf")) == "ab0", "the tamper's digit rule")


def test_a_step_that_differs_is_named() raises:
    var run = _nvidia_amd()
    run.workers[0].steps[3] = xv_tampered(run.workers[0].steps[3])
    _expect(run.verdict(XV_CROSS_VENDORS), XV_DIFFER, String("worker 0 (cuda) after step 4"),
            String("worker 0's fourth step"))
    var other = _nvidia_amd()
    other.references[1].steps[0] = xv_tampered(other.references[1].steps[0])
    _expect(other.verdict(XV_CROSS_VENDORS), XV_DIFFER, String("reference 1 (hip) after step 1"),
            String("the AMD reference's first step"))
    var short = _nvidia_amd()
    _ = short.workers[1].steps.pop()
    _expect(short.verdict(XV_CROSS_VENDORS), XV_DIFFER, String("recorded 5 step digests"),
            String("a worker one step short"))


def test_a_worker_digest_the_coordinator_never_received_is_differ() raises:
    var run = _nvidia_amd()
    # the Coordinator received another state from worker 1 after step 2 than worker 1's own document says
    run.coordinator.states[2 * 1 + 1] = xv_tampered(run.coordinator.states[2 * 1 + 1])
    _expect(run.verdict(XV_CROSS_VENDORS), XV_DIFFER, String("the Coordinator received"),
            String("a worker document that is not the Coordinator's run"))


def test_a_refused_worker_is_reported_first() raises:
    var run = _Run(String(XV_VENDOR_NVIDIA), String(XV_VENDOR_NVIDIA))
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
