# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_cholesky_suite.mojo and its wrapper
# parity_b_cholesky_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""CHOLESKY AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): the old test_cholesky_cpu_inference.py rows with no
successor check (parity-audit-E chunk 5, ids 1-4 of checks-b-work/missing.tsv), driven by name
(checks/native_tests/parity_b_common.mojo). The old tests ran on the CPU host binding; the core serves the library's
column, so the same behaviours are asked of it there.

  check_failed_factor     Cholesky(jitter=0.0).fit(-I_8): info_ != 0 (LAPACK: the first pivot is negative), and both
                          solve and logdet_ refused in words naming the failure ("FAILED" or "info"), also after a
                          save and load (old test_a_failed_factor_refuses_to_solve_on_the_host and the info=2 half of
                          test_save_load_round_trips_every_field_without_a_binary)
  check_loaded_solves     A = the 4 x 4 tridiagonal (4 on the diagonal, 1 beside it; SPD by diagonal dominance), B a
                          fixed 4 x 3: a loaded factor solves B to the same bytes and keeps logdet_; the solve of B's
                          column 1 given alone (4 x 1) equals column 1 of the matrix solve, bit for bit (old
                          test_a_loaded_factor_solves_bit_for_bit); A X == B to 1e-5 as the definition of a solve
  check_load_refusals     junk bytes and a truncated model file are refused in words (old
                          test_load_refuses_a_wrong_format_and_a_cast: the npz meta cast and 'mojolearn-linear-2' were
                          the old file format, GONE; the refusal of a file it cannot read is public)
  check_round_trip        save / load keeps n_ 4, info_ 0, nb_, jitter_, logdet_ and L_'s bytes, the jitter parameter
                          (0.0, and None when not given) and numeric_mode (old
                          test_save_load_round_trips_every_field_without_a_binary, on a real fit: the old test wrote
                          the fields by hand into a Python object, GONE)

Light: a 4 x 4 and an 8 x 8 matrix; serial.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_NONE
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit, pb_call, pb_call_refusal, pb_attr, pb_attr_refusal, pb_save,
    pb_load, pb_load_refusal, pb_param, f64s, same_values, all_close, has_words, shown,
)


def _a4() -> List[Float32]:
    var a: List[Float32] = [4.0, 1.0, 0.0, 0.0, 1.0, 4.0, 1.0, 0.0, 0.0, 1.0, 4.0, 1.0, 0.0, 0.0, 1.0, 4.0]
    return a^


def _b43() -> List[Float32]:
    var b: List[Float32] = [1.0, 0.5, -2.0, 2.0, -1.0, 0.25, 3.0, 0.0, 1.5, -4.0, 2.0, -0.75]
    return b^


def _neg_eye8() -> List[Float32]:
    var a = List[Float32](length=64, fill=Float32(0.0))
    for i in range(8):  # small-loop(eight diagonal entries)
        a[i * 9] = -1.0
    return a^


def _zero_jitter() -> Kw:
    var kw = Kw()
    kw.put_float(String("jitter"), 0.0)
    return kw^


def _failed_words(said: String) -> Bool:
    return has_words(said, "FAILED") or has_words(said, "info")


def check_failed_factor() raises:
    var h = pb_new(String("Cholesky"), _zero_jitter())
    var loaded = 0
    try:
        pb_fit(h, _neg_eye8(), 8, 8, List[Float32]())
        require(pb_attr(h, String("info_"))[0] != 0.0, "info_ is 0 for the factor of -I")
        var ones = List[Float32](length=8, fill=Float32(1.0))
        var said = pb_call_refusal(h, String("solve"), ones, 8, 1)
        require(_failed_words(said), "solve of a failed factor: '" + said + "'")
        var said_logdet = pb_attr_refusal(h, String("logdet_"))
        require(_failed_words(said_logdet), "logdet_ of a failed factor: '" + said_logdet + "'")
        loaded = pb_load(pb_save(h))
        require(pb_attr(loaded, String("info_"))[0] == pb_attr(h, String("info_"))[0], "info_ changed by save / load")
        var said_loaded = pb_call_refusal(loaded, String("solve"), ones, 8, 1)
        require(_failed_words(said_loaded), "solve of a loaded failed factor: '" + said_loaded + "'")
        var said_loaded_logdet = pb_attr_refusal(loaded, String("logdet_"))
        require(_failed_words(said_loaded_logdet), "logdet_ of a loaded failed factor: '" + said_loaded_logdet + "'")
    finally:
        pb_free(h)
        if loaded != 0:
            pb_free(loaded)


def check_loaded_solves() raises:
    var h = pb_new0(String("Cholesky"))
    var loaded = 0
    try:
        var a = _a4()
        pb_fit(h, a, 4, 4, List[Float32]())
        require(pb_attr(h, String("info_"))[0] == 0.0, "info_ of an SPD factor is not 0")
        var x = f64s(pb_call(h, String("solve"), _b43(), 4, 3)[0])
        require(len(x) == 12, "solve answered " + String(len(x)) + " values, want 4 x 3")
        # the definition of a solve: A X == B
        var b = _b43()
        for i in range(4):  # small-loop(four rows)
            for j in range(3):  # small-loop(three columns)
                var s = 0.0
                for k in range(4):  # small-loop(four terms)
                    s += Float64(a[i * 4 + k]) * x[k * 3 + j]
                require(abs(s - Float64(b[i * 3 + j])) <= 1e-5, "A X != B at (" + String(i) + ", " + String(j) + ")")
        loaded = pb_load(pb_save(h))
        var xl = f64s(pb_call(loaded, String("solve"), _b43(), 4, 3)[0])
        require(same_values(xl, x), "the loaded factor solves " + shown(xl) + ", fitted " + shown(x))
        require(pb_attr(loaded, String("logdet_"))[0] == pb_attr(h, String("logdet_"))[0], "logdet_ changed by load")
        var col: List[Float32] = [b[1], b[4], b[7], b[10]]
        var xc = f64s(pb_call(h, String("solve"), col, 4, 1)[0])
        var want: List[Float64] = [x[1], x[4], x[7], x[10]]
        require(same_values(xc, want), "the column solve " + shown(xc) + " is not column 1 " + shown(want))
    finally:
        pb_free(h)
        if loaded != 0:
            pb_free(loaded)


def check_load_refusals() raises:
    var junk: List[UInt8] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    var said = pb_load_refusal(junk)
    require(said.byte_length() > 0, "junk bytes loaded as a model")
    var h = pb_new0(String("Cholesky"))
    try:
        pb_fit(h, _a4(), 4, 4, List[Float32]())
        var bytes = pb_save(h)
        require(len(bytes) > 16, "the model file holds " + String(len(bytes)) + " bytes")
        var cut = List[UInt8](capacity=len(bytes) // 2)
        for i in range(len(bytes) // 2):  # small-loop(half a small model file)
            cut.append(bytes[i])
        var said_cut = pb_load_refusal(cut)
        require(said_cut.byte_length() > 0, "half a model file loaded")
    finally:
        pb_free(h)


def check_round_trip() raises:
    var h = pb_new(String("Cholesky"), _zero_jitter())
    var d = pb_new0(String("Cholesky"))
    var l1 = 0
    var l2 = 0
    try:
        pb_fit(h, _a4(), 4, 4, List[Float32]())
        l1 = pb_load(pb_save(h))
        var names: List[String] = ["n_", "info_", "nb_", "jitter_", "logdet_", "L_"]
        for i in range(len(names)):  # small-loop(six fields)
            var before = pb_attr(h, names[i])
            var after = pb_attr(l1, names[i])
            require(same_values(after, before), names[i] + " " + shown(after) + " after load, " + shown(before))
        require(pb_attr(l1, String("n_"))[0] == 4.0, "n_ is not 4")
        var jitter = pb_param(l1, String("jitter"))
        require(jitter.kind != SCHEMA_VALUE_NONE and jitter.number == 0.0, "jitter=0.0 not kept by load")
        require(pb_param(l1, String("numeric_mode")).text == pb_param(h, String("numeric_mode")).text,
                "numeric_mode changed by load")
        pb_fit(d, _a4(), 4, 4, List[Float32]())
        l2 = pb_load(pb_save(d))
        require(pb_param(l2, String("jitter")).kind == SCHEMA_VALUE_NONE, "jitter=None not kept by load")
    finally:
        pb_free(h)
        pb_free(d)
        if l1 != 0:
            pb_free(l1)
        if l2 != 0:
            pb_free(l2)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 4
    try:
        check_failed_factor()
    except error:
        failures.note(String("failed_factor"), error)
    try:
        check_loaded_solves()
    except error:
        failures.note(String("loaded_solves"), error)
    try:
        check_load_refusals()
    except error:
        failures.note(String("load_refusals"), error)
    try:
        check_round_trip()
    except error:
        failures.note(String("round_trip"), error)
    failures.raise_if_any(String("parity_b cholesky"))


def test_failed_factor() raises:
    check_failed_factor()


def test_loaded_solves() raises:
    check_loaded_solves()


def test_load_refusals() raises:
    check_load_refusals()


def test_round_trip() raises:
    check_round_trip()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
