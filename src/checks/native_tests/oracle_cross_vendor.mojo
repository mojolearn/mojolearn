# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# oracle-invariant: mojolearn.cross_vendor.PROTOCOL
"""`cross_vendor.state_hash` against its pinned reference fixture (lane oracle-G1, 2026-12-04), and the PROTOCOL
constant.

checks/oracle_fixtures/cross_vendor/state_hash.oracle (tools/oracle/gen_cross_vendor.py, Python's hashlib) gives the
parameters, m, v and flags of a state and the 32 bytes of SHA-256 over them in that order; this check runs
bindings/cross_vendor_native_run.mojo `cross_state_hash` (the RUN of the public call) and compares the bytes of its
hex digest. The protocol word the coordinator and the workers exchange must be the public constant
`mojolearn.cross-vendor.v1` (python/mojolearn/cross_vendor.py PROTOCOL).

    pixi run mojo run -I . checks/native_tests/oracle_cross_vendor.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from training.cross_vendor_native_run import cross_state_hash, CROSS_PROTOCOL


def _nibble(c: Int) raises -> Int:
    if c >= 48 and c <= 57:
        return c - 48
    if c >= 97 and c <= 102:
        return c - 87
    raise Error("not a lower-case hex digit: " + String(c))


def _run_case(c: OracleCase) raises:
    var n = c.word("N", 0)
    var nt = c.word("NT", 0)
    var p = c.ins[0].words.copy()
    var m = c.ins[1].words.copy()
    var v = c.ins[2].words.copy()
    var flags = List[Int32](length=max(nt, 1), fill=Int32(0))
    for i in range(nt):  # small-loop(the state's flags)
        flags[i] = Int32(Int(c.ins[3].words[i]))
    var addresses: List[Int] = [Int(p.unsafe_ptr()), Int(m.unsafe_ptr()), Int(v.unsafe_ptr()),
                                Int(flags.unsafe_ptr())]
    var hexd = cross_state_hash(addresses, n, nt)
    oracle_answered(c)
    var raw = hexd.as_bytes()
    require(len(raw) == 64, c.label() + ": the digest has " + String(len(raw)) + " hex digits")
    var got = List[Float64](length=32, fill=0.0)
    for i in range(32):  # small-loop(32 digest bytes)
        got[i] = Float64(_nibble(Int(raw[2 * i])) * 16 + _nibble(Int(raw[2 * i + 1])))
    oracle_check_out(c, 0, got)
    _ = len(p)
    _ = len(m)
    _ = len(v)
    _ = len(flags)


def _file(unit: Int) raises:
    var paths = oracle_index("cross_vendor")
    var fx = oracle_read(paths[unit], "cross_vendor")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_cross_vendor_oracle() raises:
    var n = len(oracle_index("cross_vendor"))
    require(n == 1, "src/checks/oracle_fixtures/cross_vendor/INDEX lists " + String(n) + " files, expected 1")
    check_cases("cross_vendor oracle", n, _file)


def test_protocol_constant() raises:
    require(String(CROSS_PROTOCOL) == "mojolearn.cross-vendor.v1", "the coordinator's protocol word is "
            + String(CROSS_PROTOCOL) + ", the public PROTOCOL is mojolearn.cross-vendor.v1")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
