# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`mojolearn.lowbit` against its pinned reference fixtures (lane oracle-G2, 2026-12-04).

`pack_one`, `widen_bf16` and `materialize_one`, one file each under checks/oracle_fixtures/lowbit/ (written once,
offline, by tools/oracle/gen_lowbit.py; each file names its reference). The door runs these through the linalg
provider's operations LIN_OP_TO_BF16, LIN_OP_FROM_BF16, LIN_OP_QUANTIZE_INT8 and LIN_OP_DEQUANTIZE_INT8; a case
calls the host provider's entries (gemm/host/linalg_native.mojo). The files are independent units across the host
cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_lowbit.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from gemm.host.linalg_native import to_bf16_native, from_bf16_native, quantize_int8_native, dequantize_int8_native

#: One file per public name covered here.
comptime LOWBIT_ORACLE_FILES = 3


def _run(c: OracleCase) raises -> List[List[Float64]]:
    var res = List[List[Float64]]()
    if c.op == "LOW_TO_BF16":
        var x = c.ins[0].words.copy()
        var bits = List[UInt16](length=len(x), fill=UInt16(0))
        _ = to_bf16_native(Int(bits.unsafe_ptr()), Int(x.unsafe_ptr()), [len(x)])
        _ = len(x)
        var out = List[Float64](length=len(bits), fill=0.0)
        for i in range(len(bits)):  # driver-loop: over the words (a widening copy for the comparison)
            out[i] = Float64(Int(bits[i]))
        res.append(out^)
    elif c.op == "LOW_FROM_BF16":
        var src = c.ins[0].words.copy()
        var bits = List[UInt16](length=len(src), fill=UInt16(0))
        for i in range(len(src)):  # driver-loop: over the fixture's integer words (a conversion copy)
            bits[i] = UInt16(Int(src[i]))
        var y = List[Float32](length=len(src), fill=Float32(0))
        _ = from_bf16_native(Int(y.unsafe_ptr()), Int(bits.unsafe_ptr()), [len(src)])
        _ = len(bits)
        res.append(widen(y))
    elif c.op == "LOW_QUANT_INT8":
        var rows = c.word("ROWS", 1)
        var cols = c.word("COLS", 1)
        var x = c.ins[0].words.copy()
        var q = List[Int8](length=rows * cols, fill=Int8(0))
        var e = List[Int32](length=rows, fill=Int32(0))
        _ = quantize_int8_native(Int(q.unsafe_ptr()), Int(e.unsafe_ptr()), Int(x.unsafe_ptr()), [rows, cols])
        _ = len(x)
        var codes = List[Float64](length=rows * cols, fill=0.0)
        for i in range(rows * cols):  # driver-loop: over the codes (a widening copy)
            codes[i] = Float64(Int(q[i]))
        var exps = List[Float64](length=rows, fill=0.0)
        for r in range(rows):  # driver-loop: over the rows (a widening copy)
            exps[r] = Float64(Int(e[r]))
        res.append(codes^)
        res.append(exps^)
    elif c.op == "LOW_DEQUANT_INT8":
        var rows = c.word("ROWS", 1)
        var cols = c.word("COLS", 1)
        var q = List[Int8](length=rows * cols, fill=Int8(0))
        for i in range(rows * cols):  # driver-loop: over the fixture's codes (a conversion copy)
            q[i] = Int8(Int(c.ins[0].words[i]))
        var e = List[Int32](length=rows, fill=Int32(0))
        for r in range(rows):  # driver-loop: over the fixture's exponents (a conversion copy)
            e[r] = Int32(Int(c.ins[1].words[r]))
        var y = List[Float32](length=rows * cols, fill=Float32(0))
        _ = dequantize_int8_native(Int(y.unsafe_ptr()), Int(q.unsafe_ptr()), Int(e.unsafe_ptr()), [rows, cols])
        _ = len(q)
        _ = len(e)
        res.append(widen(y))
    else:
        raise Error("unknown lowbit operation " + c.op)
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


def _lowbit_file(unit: Int) raises:
    var paths = oracle_index("lowbit")
    var fx = oracle_read(paths[unit], "lowbit")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_lowbit_oracle() raises:
    var n = len(oracle_index("lowbit"))
    require(n == LOWBIT_ORACLE_FILES, "src/checks/oracle_fixtures/lowbit/INDEX lists " + String(n) + " files, expected "
            + String(LOWBIT_ORACLE_FILES))
    check_cases("lowbit oracle", n, _lowbit_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
