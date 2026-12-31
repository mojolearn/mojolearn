# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into the CPU host bindings that serve a low-bit weight
# format (bindings/mojolearn/host_surface.py names which); product, not only
# a check.
"""THE NORMATIVE ANSWERS of the two low-bit profiles, on the host.

    mojolearn.identical.gemm.bf16f32.v1   bf16 operands, fp32.v1 arithmetic
    mojolearn.identical.gemm.int8i32.v1   int8 operands, int32 accumulation,
                                          power-of-two dequantization

Contract: `gemm/IDENTICAL_LOWBIT_CONTRACT.md`. Lane
lane/identical-lowbit-inference, 2026-09-17, DEVIATIONS 2900 to 2909.

WHAT THE bf16 PROFILE IS, IN ONE SENTENCE. A bf16 is the top half of a
float32, so widening it is a shift that cannot round; the profile is
therefore `mojolearn.identical.gemm.fp32.v1` applied to the exactly widened
operands, and this file does not re-spell one line of that arithmetic: it
widens and calls `gemm_oracle`. That is what makes the bf16 profile inherit
the fp32 profile's certificate at every clause the widening does not touch.

WHAT THE int8 PROFILE IS, IN ONE SENTENCE. `q_a . q_b` is an integer sum of
integer products, exact and therefore order-free, so contract sections 4
through 7 of the fp32 profile become vacuous; what is NOT vacuous is the
scale, and the profile pins it to a power of two per row so that the
dequantization is a single exact multiply (L-5, L-6). The int8 profile
covers OP_NT only: the activation rows and the weight rows are each
quantized along `k`, which is the only orientation in which a per-row
exponent is a per-row exponent on both sides.
"""

from checks.numerics import (
    bf16_bits_to_f32,
    f32_to_bf16_bits_rne,
    int8_row_exponent,
)
from gemm.int8_seams import dequant_int8_pinned, quantize_int8_value, row_exponent_or_nan, row_magnitude
from gemm.host.gemm_oracle import (
    OP_NN,
    OP_NT,
    OP_TN,
    gemm_oracle,
)

#: The largest `k` the int8 profile accepts (`127 * 127 * k < 2^31` holds
#: up to 133,152; the profile stops at the power of two below it, contract
#: L-7) and the profile version: in gemm/contract.mojo, which the device
#: kernels import instead of this oracle.
from gemm.contract import INT8_MAX_K, LOWBIT_PROFILE_VERSION


# ===========================================================================
# bf16f32.v1
# ===========================================================================


def widen_bf16(bits: List[UInt16]) -> List[Float32]:
    """Contract L-1: every element exactly widened."""
    var out = List[Float32]()
    for i in range(len(bits)):
        var v = bf16_bits_to_f32(bits[i])
        out.append(v)
    return out^


def narrow_bf16(x: List[Float32]) -> List[UInt16]:
    """Contract L-2: every element rounded to nearest even, subnormals kept (checks/numerics.mojo
    `f32_to_bf16_bits_rne`, the one narrowing)."""
    var out = List[UInt16]()
    for i in range(len(x)):
        var b = f32_to_bf16_bits_rne(x[i])
        out.append(b)
    return out^


def gemm_bf16_oracle(
    a: List[Float32],
    b_bits: List[UInt16],
    op: Int,
    m: Int,
    n: Int,
    k: Int,
) -> List[Float32]:
    """**THE NORMATIVE ANSWER of `mojolearn.identical.gemm.bf16f32.v1`**
    with a float32 left operand and a bf16 right operand, the shape of every
    projection in the library (activations times `[out, in]` weights).
    `gemm_oracle` on the widened right operand, nothing else."""
    var b = widen_bf16(b_bits)
    return gemm_oracle(a, b, op, m, n, k)


def gemm_bf16_both_oracle(
    a_bits: List[UInt16],
    b_bits: List[UInt16],
    op: Int,
    m: Int,
    n: Int,
    k: Int,
) -> List[Float32]:
    """The same profile with both operands bf16."""
    var a = widen_bf16(a_bits)
    var b = widen_bf16(b_bits)
    return gemm_oracle(a, b, op, m, n, k)


# ===========================================================================
# int8i32.v1
# ===========================================================================


struct Int8Rows(Movable):
    """A row-major matrix quantized row by row: `q` holds the int8 codes and
    `e` one exponent per row, so row `r` is `q[r, :] * 2^e[r]`."""

    var q: List[Int8]
    var e: List[Int32]
    var rows: Int
    var cols: Int

    def __init__(out self, var q: List[Int8], var e: List[Int32], rows: Int, cols: Int):
        self.q = q^
        self.e = e^
        self.rows = rows
        self.cols = cols


def row_absmax(x: List[Float32], row: Int, cols: Int) -> Float32:
    """The largest magnitude in a row, a NaN for a row that holds one
    (gemm/int8_seams.mojo `row_magnitude`). A maximum is exact
    and order-free, so no fold rule is needed here (contract L-3)."""
    var best = Float32(0.0)
    for c in range(cols):
        best = row_magnitude(best, x[row * cols + c])
    return best


def quantize_rows_int8(x: List[Float32], rows: Int, cols: Int) -> Int8Rows:
    """Contract L-3 and L-4: per row, the power-of-two exponent from the
    row's absmax, then every value scaled, rounded to nearest even and
    clamped. A row that holds a NaN: INTEGER_ROW_NAN and the codes 0."""
    var q = List[Int8]()
    var e = List[Int32]()
    for r in range(rows):
        var best = row_absmax(x, r, cols)
        var ex = row_exponent_or_nan(best, int8_row_exponent(best))
        e.append(Int32(ex))
        for c in range(cols):
            var code = quantize_int8_value(x[r * cols + c], ex)
            q.append(code)
    return Int8Rows(q^, e^, rows, cols)


def dequantize_rows_int8(qr: Int8Rows) -> List[Float32]:
    """`q * 2^e`, exact, the float32 matrix an int8 store stands for. This
    is what a block that takes int8 WEIGHTS and keeps fp32 arithmetic
    computes with (the `int8w` formats of the inference classes)."""
    var out = List[Float32]()
    for r in range(qr.rows):
        for c in range(qr.cols):
            var v = dequant_int8_pinned(
                Int32(qr.q[r * qr.cols + c]), Int(qr.e[r])
            )
            out.append(v)
    return out^


def int8_dot_cell(
    qa: List[Int8], qb: List[Int8], i: Int, j: Int, k: Int
) -> Int32:
    """The exact integer sum of products for cell `(i, j)` at OP_NT, `p`
    ascending. Order cannot move a bit here; ascending is kept so the
    device kernel and this loop are one spelling (contract L-7)."""
    var acc = Int32(0)
    for p in range(k):
        acc += Int32(qa[i * k + p]) * Int32(qb[j * k + p])
    return acc


def gemm_int8_oracle(
    qa: List[Int8],
    ea: List[Int32],
    qb: List[Int8],
    eb: List[Int32],
    m: Int,
    n: Int,
    k: Int,
) -> List[Float32]:
    """**THE NORMATIVE ANSWER of `mojolearn.identical.gemm.int8i32.v1`** at
    OP_NT: `C[i, j] = ftz( f32(q_a[i] . q_b[j]) * 2^(ea[i] + eb[j]) )`.
    Row-major `m x n`. `ea` has `m` entries and `eb` has `n`."""
    var c = List[Float32]()
    for i in range(m):
        for j in range(n):
            var acc = int8_dot_cell(qa, qb, i, j, k)
            var v = dequant_int8_pinned(acc, Int(ea[i]) + Int(eb[j]))
            c.append(v)
    return c^

