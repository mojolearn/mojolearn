# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The linalg products and low-bit conversions against their pinned fixtures (lane oracle-G3, 2026-12-04).

`matmul`, `linalg.matmul_bf16`, `linalg.to_bf16`, `linalg.from_bf16`, `linalg.quantize_int8`,
`linalg.dequantize_int8`, `linalg.matmul_int8`, `linalg.quantize_int15`, `linalg.dequantize_int15` and
`linalg.matmul_int15` each have one file under checks/oracle_fixtures/linalg/ (written once, offline, by
tools/oracle/gen_linalg.py: numpy's float64 products, torch's bfloat16 conversions, and for the int8 / int15 profiles,
which no library implements, the contract's formulas in exact arithmetic; each file names its reference). A case gives
the operands' words and the native entry's params (M, N, K, OP, ...); this check calls the CPU RUN the door's
`lin_call` reaches (gemm/host/linalg_native.mojo: `gemm_native`, `gemm_bf16_native`, `to_bf16_native`,
`from_bf16_native`, `quantize_int8_native`, `dequantize_int8_native`, `gemm_int8_native`, `quantize_int15_native`,
`dequantize_int15_native`, `gemm_int15_native`), a float32 operand of an integer product quantized first as the door
does (`_lin_int8_operand`, `_lin_int15_operand`), and compares with the case's tolerance and reason. Integer arrays
travel as float32 words of their exact values. The files are independent units across the host cores.

    pixi run mojo run -I . checks/native_tests/oracle_linalg.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from gemm.host.linalg_native import (
    gemm_native, gemm_bf16_native, to_bf16_native, from_bf16_native, quantize_int8_native, dequantize_int8_native,
    gemm_int8_native, quantize_int15_native, dequantize_int15_native, gemm_int15_native,
)

#: One file per public function of this part of the family.
comptime LINALG_ORACLE_FILES = 10


def _i8(values: List[Float32]) -> List[Int8]:
    var out = List[Int8](length=max(len(values), 1), fill=Int8(0))
    for i in range(len(values)):  # driver-loop: over one operand's integer words (a conversion copy)
        out[i] = Int8(Int(values[i]))
    return out^


def _i32(values: List[Float32]) -> List[Int32]:
    var out = List[Int32](length=max(len(values), 1), fill=Int32(0))
    for i in range(len(values)):  # driver-loop: over one operand's integer words (a conversion copy)
        out[i] = Int32(Int(values[i]))
    return out^


def _u16(values: List[Float32]) -> List[UInt16]:
    var out = List[UInt16](length=max(len(values), 1), fill=UInt16(0))
    for i in range(len(values)):  # driver-loop: over one operand's integer words (a conversion copy)
        out[i] = UInt16(Int(values[i]))
    return out^


def _wide_i8(values: List[Int8], count: Int) -> List[Float64]:
    var out = List[Float64](length=count, fill=0.0)
    for i in range(count):  # driver-loop: over one output's integer cells (a widening copy)
        out[i] = Float64(Int(values[i]))
    return out^


def _wide_i32(values: List[Int32], count: Int) -> List[Float64]:
    var out = List[Float64](length=count, fill=0.0)
    for i in range(count):  # driver-loop: over one output's integer cells (a widening copy)
        out[i] = Float64(Int(values[i]))
    return out^


def _wide_u16(values: List[UInt16], count: Int) -> List[Float64]:
    var out = List[Float64](length=count, fill=0.0)
    for i in range(count):  # driver-loop: over one output's integer cells (a widening copy)
        out[i] = Float64(Int(values[i]))
    return out^


struct _Int8Operand(Movable):
    """An int8 operand: its codes and one exponent per row."""
    var q: List[Int8]
    var e: List[Int32]

    def __init__(out self, var q: List[Int8], var e: List[Int32]):
        self.q = q^
        self.e = e^


def _int8_operand(c: OracleCase, slot: Int, is_float: Bool, rows: Int, k: Int) raises -> _Int8Operand:
    """Slots `slot` (values or codes) and `slot + 1` (exponents); a float32 operand quantized first."""
    if not is_float:
        return _Int8Operand(_i8(c.ins[slot].words), _i32(c.ins[slot + 1].words))
    var q = List[Int8](length=max(rows * k, 1), fill=Int8(0))
    var e = List[Int32](length=max(rows, 1), fill=Int32(0))
    var x = c.ins[slot].words.copy()
    _ = quantize_int8_native(Int(q.unsafe_ptr()), Int(e.unsafe_ptr()), Int(x.unsafe_ptr()), [rows, k])
    _ = len(x)
    return _Int8Operand(q^, e^)


struct _Int15Operand(Movable):
    var hi: List[Int8]
    var lo: List[Int8]
    var e: List[Int32]

    def __init__(out self, var hi: List[Int8], var lo: List[Int8], var e: List[Int32]):
        self.hi = hi^
        self.lo = lo^
        self.e = e^


def _int15_operand(c: OracleCase, slot: Int, is_float: Bool, rows: Int, k: Int) raises -> _Int15Operand:
    """Slots `slot` (values or hi), `slot + 1` (lo), `slot + 2` (exponents); a float32 operand quantized first."""
    if not is_float:
        return _Int15Operand(_i8(c.ins[slot].words), _i8(c.ins[slot + 1].words), _i32(c.ins[slot + 2].words))
    var hi = List[Int8](length=max(rows * k, 1), fill=Int8(0))
    var lo = List[Int8](length=max(rows * k, 1), fill=Int8(0))
    var e = List[Int32](length=max(rows, 1), fill=Int32(0))
    var x = c.ins[slot].words.copy()
    var addrs: List[Int] = [Int(hi.unsafe_ptr()), Int(lo.unsafe_ptr()), Int(e.unsafe_ptr()),
                            Int(x.unsafe_ptr())]
    _ = quantize_int15_native(addrs, [rows, k])
    _ = len(x)
    return _Int15Operand(hi^, lo^, e^)


def _run(c: OracleCase) raises -> List[List[Float64]]:
    var out = List[List[Float64]]()
    var m = c.word("M", 0)
    var n = c.word("N", 0)
    var k = c.word("K", 0)
    if c.op == "LIN_GEMM" or c.op == "LIN_GEMM_BF16":
        var res = List[Float32](length=max(m * n, 1), fill=Float32(-7))
        var a = c.ins[0].words.copy()
        var b = _u16(c.ins[1].words)
        if c.op == "LIN_GEMM":
            var bf = c.ins[1].words.copy()
            _ = gemm_native(Int(res.unsafe_ptr()), Int(a.unsafe_ptr()), Int(bf.unsafe_ptr()),
                            [m, n, k, c.word("OP", 0)])
            _ = len(bf)
        else:
            var a_bits = c.word("A_BF16", 0) != 0
            var ab = _u16(a)
            var a_addr = Int(ab.unsafe_ptr()) if a_bits else Int(a.unsafe_ptr())
            _ = gemm_bf16_native(Int(res.unsafe_ptr()), a_addr, Int(b.unsafe_ptr()),
                                 [m, n, k, c.word("OP", 0), 1 if a_bits else 0])
            _ = len(ab)
        _ = len(a)
        _ = len(b)
        out.append(widen(res))
        return out^
    if c.op == "LIN_TO_BF16":
        var count = c.word("COUNT", 0)
        var x = c.ins[0].words.copy()
        var bits = List[UInt16](length=max(count, 1), fill=UInt16(0))
        _ = to_bf16_native(Int(bits.unsafe_ptr()), Int(x.unsafe_ptr()), [count])
        _ = len(x)
        out.append(_wide_u16(bits, count))
        return out^
    if c.op == "LIN_FROM_BF16":
        var count = c.word("COUNT", 0)
        var bits = _u16(c.ins[0].words)
        var y = List[Float32](length=max(count, 1), fill=Float32(-7))
        _ = from_bf16_native(Int(y.unsafe_ptr()), Int(bits.unsafe_ptr()), [count])
        _ = len(bits)
        out.append(widen(y))
        return out^
    var rows = c.word("ROWS", 0)
    var cols = c.word("COLS", 0)
    if c.op == "LIN_QUANTIZE_INT8":
        var op = _int8_operand(c, 0, True, rows, cols)
        out.append(_wide_i8(op.q, rows * cols))
        out.append(_wide_i32(op.e, rows))
        return out^
    if c.op == "LIN_DEQUANTIZE_INT8":
        var q = _i8(c.ins[0].words)
        var e = _i32(c.ins[1].words)
        var y = List[Float32](length=max(rows * cols, 1), fill=Float32(-7))
        _ = dequantize_int8_native(Int(y.unsafe_ptr()), Int(q.unsafe_ptr()), Int(e.unsafe_ptr()), [rows, cols])
        _ = len(q)
        _ = len(e)
        out.append(widen(y))
        return out^
    if c.op == "LIN_GEMM_INT8":
        var a = _int8_operand(c, 0, c.word("A_FLOAT", 0) != 0, m, k)
        var b = _int8_operand(c, 2, c.word("B_FLOAT", 0) != 0, n, k)
        var res = List[Float32](length=max(m * n, 1), fill=Float32(-7))
        _ = gemm_int8_native(Int(res.unsafe_ptr()), Int(a.q.unsafe_ptr()), Int(a.e.unsafe_ptr()),
                             Int(b.q.unsafe_ptr()), Int(b.e.unsafe_ptr()), [m, n, k])
        _ = len(a.q)
        _ = len(b.q)
        out.append(widen(res))
        return out^
    if c.op == "LIN_QUANTIZE_INT15":
        var op = _int15_operand(c, 0, True, rows, cols)
        out.append(_wide_i8(op.hi, rows * cols))
        out.append(_wide_i8(op.lo, rows * cols))
        out.append(_wide_i32(op.e, rows))
        return out^
    if c.op == "LIN_DEQUANTIZE_INT15":
        var hi = _i8(c.ins[0].words)
        var lo = _i8(c.ins[1].words)
        var e = _i32(c.ins[2].words)
        var y = List[Float32](length=max(rows * cols, 1), fill=Float32(-7))
        var addrs: List[Int] = [Int(y.unsafe_ptr()), Int(hi.unsafe_ptr()), Int(lo.unsafe_ptr()),
                                Int(e.unsafe_ptr())]
        _ = dequantize_int15_native(addrs, [rows, cols])
        _ = len(hi)
        _ = len(lo)
        _ = len(e)
        out.append(widen(y))
        return out^
    if c.op == "LIN_GEMM_INT15":
        var a = _int15_operand(c, 0, c.word("A_FLOAT", 0) != 0, m, k)
        var b = _int15_operand(c, 3, c.word("B_FLOAT", 0) != 0, n, k)
        var res = List[Float32](length=max(m * n, 1), fill=Float32(-7))
        var addrs: List[Int] = [Int(res.unsafe_ptr()), Int(a.hi.unsafe_ptr()), Int(a.lo.unsafe_ptr()),
                                Int(a.e.unsafe_ptr()), Int(b.hi.unsafe_ptr()), Int(b.lo.unsafe_ptr()),
                                Int(b.e.unsafe_ptr())]
        _ = gemm_int15_native(addrs, [m, n, k])
        _ = len(a.hi)
        _ = len(b.hi)
        out.append(widen(res))
        return out^
    raise Error("unknown linalg operation " + c.op)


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


def _linalg_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("linalg")
    var fx = oracle_read(paths[unit], "linalg")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each a native call over its cells)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_linalg_oracle() raises:
    var n = len(oracle_index("linalg"))
    require(n == LINALG_ORACLE_FILES, "src/checks/oracle_fixtures/linalg/INDEX lists " + String(n) + " files, expected "
            + String(LINALG_ORACLE_FILES) + " (one per public function)")
    check_cases("linalg oracle", n, _linalg_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
