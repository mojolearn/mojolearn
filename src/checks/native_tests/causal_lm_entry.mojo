# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column's entries a CausalLM calls, one case per operation.

Primitives: embedding, RMS norm, linear; linalg: bf16, int8 and int15 round
trips and the int15 gemm; block and Mamba state: their arity refusals, which
prove the entry is the CPU column's dispatch. Each case has literal expected
values or the entry's own refusal text.

The cases are independent units: on the host column they run across the
native host worker pool; on a device column one after another.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from std.math import sqrt
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN
from core.entry_table import EntryRef, entry_ref_call
from transformer.causal_lm_entry_table import (
    CAUSAL_LIN_TO_BF16, CAUSAL_LIN_FROM_BF16, CAUSAL_LIN_QUANTIZE_INT8,
    CAUSAL_LIN_DEQUANTIZE_INT8, CAUSAL_LIN_QUANTIZE_INT15, CAUSAL_LIN_GEMM_INT15, CAUSAL_PRIM_EMBED_FORWARD,
    CAUSAL_PRIM_NORM_FORWARD, CAUSAL_PRIM_LINEAR_FORWARD, CAUSAL_BLOCK_HOST_FORWARD,
    CAUSAL_BLOCK_HOST_FORWARD_INT15, CAUSAL_MAMBA2_DECODE,
)
from gemm.host.linalg_dispatch import linalg_native_v1
from training.neural_host_dispatch import neural_host_dispatch
from transformer.host.native_block_dispatch import transformer_host_block_v1
from mamba.host.native_block_dispatch import mamba_host_state_v1
from core.state_registry import StateHandle
from transformer.causal_lm_entry_table_sessions import causal_session_handle_word, causal_session_handle_of

comptime CAUSAL_ENTRY_CASES = 9


def _f32(mut l: List[Float32]) -> Int:
    return Int(l.unsafe_ptr())


def _i32(mut l: List[Int32]) -> Int:
    return Int(l.unsafe_ptr())


def _i8(mut l: List[Int8]) -> Int:
    return Int(l.unsafe_ptr())


def _u16(mut l: List[UInt16]) -> Int:
    return Int(l.unsafe_ptr())


def _refuses(problem: Error, text: String) raises:
    require(text in String(problem), "unexpected refusal: " + String(problem))


def _close(got: Float32, want: Float64, tolerance: Float64) -> Bool:
    return abs(Float64(got) - want) <= tolerance


def run_case(unit: Int) raises:
    var no_floats = List[Float64]()
    if unit == 0:
        # primitives op 0: y[n, width] = w[ids[n], :]
        var y: List[Float32] = [9.0, 9.0, 9.0, 9.0]
        var w: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        var ids: List[Int32] = [2, 0]
        var n = entry_ref_call(EntryRef(neural_host_dispatch[0], 0),CAUSAL_PRIM_EMBED_FORWARD,
            [_f32(y), _f32(w), _i32(ids)], [2, 3, 2], no_floats)
        require(n == 4 and y[0] == 4.0 and y[1] == 5.0 and y[2] == 0.0 and y[3] == 1.0, "embedding forward")
        _ = w
        _ = ids
    elif unit == 1:
        # primitives op 2: y = x * w / sqrt(mean(x^2) + eps)
        var y: List[Float32] = [0.0, 0.0]
        var x: List[Float32] = [3.0, 4.0]
        var w: List[Float32] = [1.0, 2.0]
        var eps: List[Float64] = [1.0e-6]
        _ = entry_ref_call(EntryRef(neural_host_dispatch[0], 0),CAUSAL_PRIM_NORM_FORWARD,
            [_f32(y), _f32(x), _f32(w)], [1, 2], eps)
        var r = sqrt(12.5 + 1.0e-6)
        require(_close(y[0], 3.0 / r, 1.0e-5) and _close(y[1], 8.0 / r, 1.0e-5), "rms norm forward")
        _ = x
        _ = w
    elif unit == 2:
        # primitives op 4: C[m, n] = A[m, k] . W[n, k]^T
        var c: List[Float32] = [0.0, 0.0]
        var a: List[Float32] = [1.0, 2.0]
        var w: List[Float32] = [3.0, 4.0, 5.0, 6.0]
        _ = entry_ref_call(EntryRef(neural_host_dispatch[0], 0),CAUSAL_PRIM_LINEAR_FORWARD,
            [_f32(c), _f32(a), _f32(w)], [1, 2, 2], no_floats)
        require(c[0] == 11.0 and c[1] == 17.0, "linear forward")
        _ = a
        _ = w
    elif unit == 3:
        # linalg ops 8 and 9: float32 -> bf16 bits -> float32, exact here
        var x: List[Float32] = [1.0, -2.5]
        var bits: List[UInt16] = [0, 0]
        var back: List[Float32] = [0.0, 0.0]
        _ = entry_ref_call(EntryRef(linalg_native_v1, 0),CAUSAL_LIN_TO_BF16, [_u16(bits), _f32(x)], [2], no_floats)
        require(bits[0] == 0x3F80 and bits[1] == 0xC020, "to_bf16 bits")
        _ = entry_ref_call(EntryRef(linalg_native_v1, 0),CAUSAL_LIN_FROM_BF16, [_f32(back), _u16(bits)], [2], no_floats)
        require(back[0] == 1.0 and back[1] == -2.5, "from_bf16")
        # Keep every list whose address an entry reads alive past the call:
        # Mojo frees a local at its last named use, which for `bits` was the
        # `_u16(bits)` argument, before from_bf16 read it.
        _ = x
        _ = bits
    elif unit == 4:
        # linalg ops 3 and 4: small integers survive the int8 row codes
        var x: List[Float32] = [1.0, 2.0, 3.0, 4.0]
        var codes: List[Int8] = [0, 0, 0, 0]
        var exponents: List[Int32] = [0]
        var back: List[Float32] = [0.0, 0.0, 0.0, 0.0]
        _ = entry_ref_call(EntryRef(linalg_native_v1, 0),CAUSAL_LIN_QUANTIZE_INT8,
            [_i8(codes), _i32(exponents), _f32(x)], [1, 4], no_floats)
        _ = entry_ref_call(EntryRef(linalg_native_v1, 0),CAUSAL_LIN_DEQUANTIZE_INT8,
            [_f32(back), _i8(codes), _i32(exponents)], [1, 4], no_floats)
        for i in range(4):  # small-loop(four fixture values)
            require(back[i] == x[i], "int8 round trip at " + String(i))
        _ = codes
        _ = exponents
    elif unit == 5:
        # linalg ops 6 and 5: [1, 2] . [3, 4] = 11 under int15
        var a: List[Float32] = [1.0, 2.0]
        var b: List[Float32] = [3.0, 4.0]
        var ahi: List[Int8] = [0, 0]
        var alo: List[Int8] = [0, 0]
        var aex: List[Int32] = [0]
        var bhi: List[Int8] = [0, 0]
        var blo: List[Int8] = [0, 0]
        var bex: List[Int32] = [0]
        var c: List[Float32] = [0.0]
        _ = entry_ref_call(EntryRef(linalg_native_v1, 0),CAUSAL_LIN_QUANTIZE_INT15,
            [_i8(ahi), _i8(alo), _i32(aex), _f32(a)], [1, 2], no_floats)
        _ = entry_ref_call(EntryRef(linalg_native_v1, 0),CAUSAL_LIN_QUANTIZE_INT15,
            [_i8(bhi), _i8(blo), _i32(bex), _f32(b)], [1, 2], no_floats)
        _ = entry_ref_call(EntryRef(linalg_native_v1, 0),CAUSAL_LIN_GEMM_INT15,
            [_f32(c), _i8(ahi), _i8(alo), _i32(aex), _i8(bhi), _i8(blo), _i32(bex)], [1, 1, 2], no_floats)
        require(c[0] == 11.0, "int15 gemm")
        _ = a
        _ = b
        _ = ahi
        _ = alo
        _ = aex
        _ = bhi
        _ = blo
        _ = bex
    elif unit == 6:
        # block op 33 reaches the CPU column's Transformer dispatch
        var none = List[Int]()
        try:
            _ = entry_ref_call(EntryRef(transformer_host_block_v1, 0), CAUSAL_BLOCK_HOST_FORWARD, none, none, no_floats)
            raise Error("block forward accepted an empty descriptor")
        except problem:
            _refuses(problem, "transformer_forward: invalid descriptor arity")
    elif unit == 7:
        # block op 34 (fixed15_v1) requires both option tails and the parts
        # mask (lane fixed15-parts-native)
        var none = List[Int]()
        try:
            _ = entry_ref_call(EntryRef(neural_host_dispatch[2], 0), CAUSAL_BLOCK_HOST_FORWARD_INT15, none, none,
                no_floats)
            raise Error("fixed15 block forward accepted an empty descriptor")
        except problem:
            _refuses(problem, "CPU fixed15 Transformer: both option tails and the parts mask are required")
    else:
        # Mamba state op 3 reaches the CPU column's Mamba dispatch
        var none = List[Int]()
        try:
            _ = entry_ref_call(EntryRef(mamba_host_state_v1, 0), CAUSAL_MAMBA2_DECODE, none, none, no_floats)
            raise Error("Mamba-2 decode accepted an empty descriptor")
        except problem:
            _refuses(problem, "Mamba host state: invalid descriptor arity")


def test_session_handle_word() raises:
    # The handle word round trip (transformer/causal_lm_entry_table_sessions.mojo). The per-operation cases of the
    # session entries are a GPU column's: checks/native_tests/causal_lm_session.mojo.
    var word = causal_session_handle_word(StateHandle(5, UInt64(3)))
    var back = causal_session_handle_of(word)
    require(word > 0 and back.index == 5 and back.generation == 3, "session handle word round trip")
    try:
        _ = causal_session_handle_of(0)
    except problem:
        _refuses(problem, "no session handle")
        return
    raise Error("a zero handle word was admitted")


def test_entry_cases() raises:
    comptime if TARGET_COLUMN == COLUMN_CPU:
        check_cases("causal_lm_entry", CAUSAL_ENTRY_CASES, run_case)
    else:
        var failed = String("")
        for unit in range(CAUSAL_ENTRY_CASES):  # driver-loop: device cases share one device context
            try:
                run_case(unit)
            except problem:
                failed += "\n      causal_lm_entry row " + String(unit) + ": " + String(problem)
        if failed.byte_length() > 0:
            raise Error("causal_lm_entry: device cases failed" + failed)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
