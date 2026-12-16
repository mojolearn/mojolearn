# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The random streams against their pinned reference fixtures (lane oracle-G2, 2026-12-04).

`Sobol`, `Halton` and `RandomStream`, one file each under checks/oracle_fixtures/randstreams/ (written once, offline,
by tools/oracle/gen_randstreams.py; each file names its reference). A case builds the sequence's table as the door
does at construction (randstreams/qmc.mojo `sobol_table` / `halton_table`) and runs one request on the host column
(randstreams/run.mojo `rs_run_host`, RS_RUN_QMC or RS_RUN_DRAW), or reads one Philox block of a stream
(randstreams/stream.mojo `rs_block`). A QMC_STRATA case counts the points of every stratum of the generated points
(the invariant the scrambling keeps; the counting is this check's, never the product's). The files are independent
units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_randstreams.mojo
"""
from std.math import floor
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from randstreams.qmc import QMC_SOBOL, sobol_table, halton_table
from randstreams.run import RsRequest, RS_RUN_QMC, RS_RUN_DRAW, RS_REQUEST_WORDS, rs_run_host
from randstreams.stream import rs_block, rs_stream
from randstreams.fill import RS_UNIFORM

#: One file per public name of the family.
comptime RANDSTREAMS_ORACLE_FILES = 3


def _points(kind: Int, d: Int, scramble: Bool, seed: UInt64, first: UInt64, n: Int) raises -> List[Float32]:
    """The door's table, then one QMC request on the host column: points first .. first + n - 1, row-major."""
    var table = sobol_table(d, scramble, seed) if kind == QMC_SOBOL else halton_table(d, scramble, seed)
    var out = List[Float32](length=max(n * d, 1), fill=Float32(0))
    var q = RsRequest(RS_RUN_QMC)
    q.n = n
    q.first = first
    q.kind = table.kind
    q.d = d
    q.out = Int(out.unsafe_ptr())
    q.table = Int(table.words.unsafe_ptr())
    q.table_words = len(table.words)
    q.limit = table.limit
    var words = q.write()
    rs_run_host(Int(words.unsafe_ptr()), RS_REQUEST_WORDS)
    _ = len(words)
    _ = len(table.words)
    return out^


def _strata(c: OracleCase) raises -> List[Float64]:
    """Point counts per stratum of the first N points (module note)."""
    var kind = c.word("KIND", 1)
    var d = c.word("D", 1)
    var n = c.word("N", 1)
    var pts = _points(kind, d, c.word("SCRAMBLE", 1) != 0, UInt64(c.word("SEED", 0)), 0, n)
    var counts = List[Float64]()
    if c.word("NET", 0) != 0:
        # the elementary boxes 2^a x 2^(m - a) of dimensions 0 and 1, a = 0 .. m
        var m = 0
        while (1 << (m + 1)) <= n:  # small-loop(m = log2 N)
            m += 1
        for a in range(m + 1):  # small-loop(box shapes)
            var box = List[Float64](length=n, fill=0.0)
            var cols = 1 << a
            var rows = 1 << (m - a)
            for r in range(n):  # driver-loop: over the points (a counting pass of the check)
                var u = Int(floor(Float64(pts[r * d]) * Float64(cols)))
                var v = Int(floor(Float64(pts[r * d + 1]) * Float64(rows)))
                box[u * rows + v] += 1.0
            counts.extend(box^)
        return counts^
    var first_dim = c.word("DIM", -1)
    var lo = 0 if first_dim < 0 else first_dim
    var hi = d if first_dim < 0 else first_dim + 1
    for j in range(lo, hi):  # small-loop(dimensions counted)
        var cell = List[Float64](length=n, fill=0.0)
        for r in range(n):  # driver-loop: over the points (a counting pass of the check)
            var k = Int(floor(Float64(pts[r * d + j]) * Float64(n)))
            cell[min(k, n - 1)] += 1.0
        counts.extend(cell^)
    return counts^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    var res = List[List[Float64]]()
    if c.op == "QMC_POINTS":
        res.append(widen(_points(c.word("KIND", 1), c.word("D", 1), c.word("SCRAMBLE", 0) != 0,
                                 UInt64(c.word("SEED", 0)), UInt64(c.word("FIRST", 0)), c.items)))
    elif c.op == "QMC_STRATA":
        res.append(_strata(c))
    elif c.op == "RS_BLOCK":
        var w = rs_block(rs_stream(UInt64(c.word("SEED", 0)), UInt64(c.word("STREAM", 0))),
                         UInt64(c.word("BLOCK", 0)))
        var words: List[Float64] = [Float64(Int(w[0])), Float64(Int(w[1])), Float64(Int(w[2])), Float64(Int(w[3]))]
        res.append(words^)
    elif c.op == "RS_UNIFORM":
        var n = c.items
        var out = List[Float32](length=max(n, 1), fill=Float32(0))
        var q = RsRequest(RS_RUN_DRAW)
        q.n = n
        q.first = UInt64(c.word("FIRST", 0))
        q.seed = UInt64(c.word("SEED", 0))
        q.stream = UInt64(c.word("STREAM", 0))
        q.a = Float32(0.0)
        q.b = Float32(1.0)
        q.kind = RS_UNIFORM
        q.out = Int(out.unsafe_ptr())
        var words = q.write()
        rs_run_host(Int(words.unsafe_ptr()), RS_REQUEST_WORDS)
        _ = len(words)
        res.append(widen(out))
    else:
        raise Error("unknown random-stream operation " + c.op)
    return res^


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _randstreams_file(unit: Int) raises:
    var paths = oracle_index("randstreams")
    var fx = oracle_read(paths[unit], "randstreams")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_randstreams_oracle() raises:
    var n = len(oracle_index("randstreams"))
    require(n == RANDSTREAMS_ORACLE_FILES, "src/checks/oracle_fixtures/randstreams/INDEX lists " + String(n)
            + " files, expected " + String(RANDSTREAMS_ORACLE_FILES) + " (one per public name)")
    check_cases("randstreams oracle", n, _randstreams_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
