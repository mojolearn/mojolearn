# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Seam 5540: the LR schedules' ONE rounding (sequence/lr_exact.mojo), against pinned exact words.

StepLR, ExponentialLR and OneCycleLR (linear and cos) are closed forms of the step, evaluated exactly and rounded
ONCE to float32 (ties to even). `src/sequence/checks/sched_seam_5540.tsv` pins, per step, the exactly rounded word and
the alternative word (the float64 closed form rounded to float32, torch's spelling); it is written by the oracle
`tools/oracle/sequence_sched_seam.py --write` (Decimal at 70 digits, pi by Machin, cos by its Taylor series), which
imports no Mojolearn code. This check builds each schedule through the public constructors' admission
(training/optimizer_schedule_plan.mojo, the words the C library's schedule members store) and requires

1. the fixture SEPARATES the pinned spelling from the alternative on some step, else VACUOUS;
2. every `lr_at(t)` word (sequence/lr_table.mojo `lr_spec_value`) == the exactly rounded word.

The sabotage arm (sequence/checks/sabotage/seam_5540_sched_exact_round.patch) evaluates StepLR and ExponentialLR in
float64 first; this check must FAIL under it (tools/identity_lanes/sequence.checks). The CPU and device columns share
these host-side values (the optimizers take lr as a host scalar), so there is one column. The rows are independent and
run across the host cores.

(Lane src-no-python, 2026-12-09: this replaces src/sequence/checks/sched_check.py, which ran the same comparison from
Python through the adapter.)
"""
from std.memory import bitcast
from std.testing import TestSuite

from checks.native_tests.testsuite_cases import check_cases, require
from sequence.lr_table import LrSpec, lr_spec_value
from training.optimizer_schedule_plan import optimizer_cycle_schedule, optimizer_decay_schedule

comptime FIXTURE = "src/sequence/checks/sched_seam_5540.tsv"
comptime REGENERATE = "python3 -I tools/oracle/sequence_sched_seam.py --write"
# kind a c f0 f1 f2 f3 t want alt, then the case name
comptime WORDS = 10
comptime KIND_POW = 20
comptime KIND_ONECYCLE = 10


def _word(s: String) raises -> UInt64:
    """Decimal digits into a UInt64 (a float64 bit pattern may pass 2^63 in general, so not `Int(String)`)."""
    var v: UInt64 = 0
    var digits = 0
    for cp in s.codepoints():  # small-loop(the digits of one fixture word)
        var c = Int(cp)
        if c < 48 or c > 57:
            raise Error("sched_seam_5540.tsv: not a decimal word: '" + s + "'")
        v = v * 10 + UInt64(c - 48)
        digits += 1
    if digits == 0:
        raise Error("sched_seam_5540.tsv: empty word")
    return v


def _read_rows(mut words: List[UInt64], mut names: List[String]) raises:
    var text = String("")
    try:
        with open(FIXTURE, "r") as fh:
            text = fh.read()
    except problem:
        raise Error("seam 5540: cannot read " + String(FIXTURE) + " (" + String(problem) + "); write it with `"
                    + String(REGENERATE) + "`")
    var lines = text.split("\n")
    for li in range(len(lines)):  # small-loop(the lines of the fixture, parsed once before the parallel rows)
        var line = String(lines[li])
        if line == "" or line.startswith("#"):
            continue
        var cols = line.split("\t")
        if len(cols) != WORDS + 1:
            raise Error("sched_seam_5540.tsv: bad line " + line)
        for w in range(WORDS):  # small-loop(the words of one row)
            words.append(_word(String(cols[w])))
        names.append(String(cols[WORDS]))


def _schedule(kind: Int, a: Int, c: Int, f0: Float64, f1: Float64, f2: Float64, f3: Float64) raises -> LrSpec:
    """The constructors' admission, as the C library's schedule members build the spec."""
    if kind == KIND_POW:
        return optimizer_decay_schedule(kind, f0, a, f1, String("seam 5540: "))
    if kind == KIND_ONECYCLE:
        var anneal = String("linear") if a != 0 else String("cos")
        return optimizer_cycle_schedule(f0, c, f3, anneal, f1, f2)
    raise Error("sched_seam_5540.tsv: unknown schedule kind " + String(kind))


def test_seam_5540_exact_rounding() raises:
    var words = List[UInt64]()
    var names = List[String]()
    _read_rows(words, names)
    var n = len(names)
    require(n > 0, "seam 5540: the fixture has no rows; write it with `" + String(REGENERATE) + "`")
    var separates = List[Int](length=n, fill=0)
    var wp = words.unsafe_ptr()
    var np = names.unsafe_ptr()
    var sp = separates.unsafe_ptr()

    def row(r: Int) raises {imm wp, imm np, imm sp}:
        var base = r * WORDS
        var want = UInt32(wp[base + 8])
        if wp[base + 8] != wp[base + 9]:
            sp.unsafe_store(r, 1)
        var spec = _schedule(Int(wp[base]), Int(wp[base + 1]), Int(wp[base + 2]),
                             bitcast[DType.float64](wp[base + 3]), bitcast[DType.float64](wp[base + 4]),
                             bitcast[DType.float64](wp[base + 5]), bitcast[DType.float64](wp[base + 6]))
        var t = Int(wp[base + 7])
        var got = lr_spec_value(spec, t)
        require(got.status == 0, np[r] + " step " + String(t) + ": lr_at refused, status " + String(got.status))
        var bits = bitcast[DType.uint32](got.value)
        require(bits == want, np[r] + " step " + String(t) + ": lr_at word " + String(bits)
                + ", the exactly rounded word " + String(want) + " (alternative " + String(wp[base + 9]) + ")")

    check_cases("seam_5540_rows", n, row)
    var separated = 0
    for r in range(n):  # small-loop(one flag per row, summed after the parallel rows)
        separated += separates[r]
    require(separated > 0,
            "VACUOUS 5540_sched_exact_round: the fixture does not separate the pinned spelling from the alternative")
    _ = len(words)
    _ = len(names)
    print("PASS 5540_sched_exact_round (" + String(separated) + " separating steps of " + String(n) + ")")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
