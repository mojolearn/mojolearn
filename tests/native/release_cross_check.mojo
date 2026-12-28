# SPDX-License-Identifier: Apache-2.0
# native-check: gpu release
"""VERIFICATION.CROSS_CHECK CALLED BY ITS PUBLIC NAME ON A GPU LIBRARY, against the CPU column's library beside it, which
the job stages for device='cpu' (tools/ops/native_testsuite.sh "THE CPU COLUMN'S LIBRARY BESIDE A DEVICE LIBRARY"). No
verify test can run the verify it is part of, and the CPU library has nothing to compare
(verify_commands_public_check.mojo test_env_report_identity). A release check: the publish gate requires it on each GPU
column (tools/ops/verdict_table.py `release_device_gate`).

  test_cross_check
    cross_check(lanes) of two verify tests: a row each, whose GPU digest is the one verification.lanes
    gives on this library and whose CPU digest is 64 hex digits read from the other library's document; each row says MATCH,
    the last line counts two compared, none mismatched, none missing, and the exit is 0. A fast library makes no promise
    about bits: its answer is no match
  test_cross_check_refusals
    a scope that is none of the three is the usage exit, 2, and a library that is no Mojolearn core is refused by its path

Light: two verify tests of the shared fixture, run once on each library. One call at a time per process: nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw
from native.parity_a_public import has, linked_identical
from native.parity_a_files import scratch_dir, drop_dir, write_text
from native.verify_answer_kit import _answer, _exit, _head, _is_hex, _value

comptime LANE = "identity.standard-scaler-no-mean"
comptime LANE2 = "identity.minmax-scaler-clip"


def _asked(key: String, value: String) -> Kw:
    var kw = Kw()
    kw.put_text(key, value)
    return kw^


def test_cross_check() raises:
    var both = String(LANE) + "," + LANE2
    var said = _answer(String("verification.cross_check"), _asked(String("lanes"), both))
    if not linked_identical():
        require(_exit(said) != 0, "a fast library's cross-check verified: " + _head(said))
        return
    require(_exit(said) == 0 and has(said, "CROSS-CHECK: 2 lanes, 0 mismatched, 0 missing"),
            "verification.cross_check: " + _head(said))
    var here = _answer(String("verification.lanes"), _asked(String("lanes"), both))
    var lanes: List[String] = [String(LANE), String(LANE2)]
    for k in range(2):  # small-loop(the two verify tests)
        var named = String('"lane": "') + lanes[k] + '"'
        var row = said.find(named)
        require(row >= 0, "the comparison has no row of " + lanes[k] + ": " + _head(said))
        var gpu = _value(said, String("gpu"), row)
        var cpu = _value(said, String("cpu"), row)
        require(_is_hex(gpu, 64) and _is_hex(cpu, 64) and gpu == cpu, lanes[k] + ": gpu " + gpu + ", cpu " + cpu)
        require(_value(said, String("verdict"), row) == "MATCH", lanes[k] + " is said " + _value(said, String("verdict"), row))
        var cell = here.find(named)
        require(cell >= 0 and _value(here, String("digest"), cell) == gpu,
                lanes[k] + ": verification.lanes gives another digest on this library than the comparison's GPU side")


def test_cross_check_refusals() raises:
    var half = _answer(String("verification.cross_check"), _asked(String("scope"), String("half")))
    require(_exit(half) == 2 and has(half, "scope is quick, default or all, got 'half'"), "a fourth scope: " + _head(half))
    if not linked_identical():
        return
    var d = scratch_dir(String("verify-cross-check"))
    try:
        var other = d + "/no-library.so"
        write_text(other, String("no library"))
        var kw = _asked(String("lanes"), String(LANE))
        kw.put_text("library", other)
        var said = String("")
        try:
            said = _answer(String("verification.cross_check"), kw)
        except error:
            said = String(error)
        require(not has(said, "MATCH") and has(said, "no-library.so"), "a file that is no library: " + _head(said))
    finally:
        drop_dir(d)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
