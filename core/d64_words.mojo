# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Float64 arithmetic as UInt64 words, one spelling for the host loop and every GPU kernel (lane cov-nf-c,
2026-12-01, the GPU-gap round).

WHY. The causal, conformal and bayes-diagnostic bodies are float64 (the estimates their reference libraries report),
and the Apple GPU has no float64 type at all. A body written over these words compiles into the host loop AND into a
kernel on every vendor (AGENTS.md "One body per operation"): on the host each operation is the native IEEE double
operation on the bitcast word (no cost: a bitcast is free), in a kernel it is `core/soft_f64.mojo`'s correctly
rounded integer arithmetic (Berkeley SoftFloat's construction). IEEE-754 fixes the result of add, sub, mul, div and
sqrt in round-to-nearest-even, so the two spellings give the same word: the host column keeps its bits, the device
columns equal it.

THE PINS.
- `dmul` is never fused into a neighbouring add: on the host it is `identical_mul64` (checks/numerics.mojo, the
  pinned product), on the device `sf64_mul` (an integer product, nothing to contract).
- `dexp` / `dlog` are `portable_exp64` / `portable_log64` on the host (through `identical_exp64` / `identical_log64`,
  the `identical` tier) and `sf64_exp` / `sf64_log` on the device, which are those functions statement for statement.
- Comparisons treat +0 and -0 as equal and are false for a NaN operand, as the host's `<` is.
- NaN: a device result NaN is the canonical quiet word `SF64_NAN`; a host NaN may carry another sign or payload.
  A body canonicalizes (`dcanon`) every word it publishes, so a NaN output is one word on every column.

No module state. Nothing here allocates, launches or reads Python.
"""
from std.math import sqrt
from std.memory import bitcast
from std.sys.info import is_gpu
from core.soft_f64 import (
    SF64_NAN, SF64_SIGN, SF64_ZERO, SF64_ONE, sf64_add, sf64_sub, sf64_mul, sf64_div, sf64_sqrt, sf64_exp, sf64_log,
    sf64_lt, sf64_is_nan, sf64_from_int, sf64_to_int, sf64_floor, sf64_from_f32, sf64_to_f32,
)
from checks.numerics import identical_mul64, identical_exp64, identical_log64

comptime D64 = UInt64
comptime D64_ZERO = SF64_ZERO
comptime D64_ONE = SF64_ONE
comptime D64_NAN = SF64_NAN
comptime D64_HALF = UInt64(0x3FE0000000000000)
comptime D64_TWO = UInt64(0x4000000000000000)
comptime D64_INF = UInt64(0x7FF0000000000000)
comptime D64_NEG_INF = UInt64(0xFFF0000000000000)


@always_inline
def dw(x: Float64) -> D64:
    """The word of a host double (host code and constants only: a kernel never holds a Float64)."""
    return bitcast[DType.uint64](x)


@always_inline
def dv(w: D64) -> Float64:
    """The host double of a word (host code only)."""
    return bitcast[DType.float64](w)


@always_inline
def dadd(a: D64, b: D64) -> D64:
    comptime if is_gpu():
        return sf64_add(a, b)
    else:
        return dw(dv(a) + dv(b))


@always_inline
def dsub(a: D64, b: D64) -> D64:
    comptime if is_gpu():
        return sf64_sub(a, b)
    else:
        return dw(dv(a) - dv(b))


@always_inline
def dmul(a: D64, b: D64) -> D64:
    comptime if is_gpu():
        return sf64_mul(a, b)
    else:
        return dw(identical_mul64(dv(a), dv(b)))


@always_inline
def ddiv(a: D64, b: D64) -> D64:
    comptime if is_gpu():
        return sf64_div(a, b)
    else:
        return dw(dv(a) / dv(b))


@always_inline
def dsqrt(a: D64) -> D64:
    comptime if is_gpu():
        return sf64_sqrt(a)
    else:
        return dw(sqrt(dv(a)))


@always_inline
def dexp(a: D64) -> D64:
    comptime if is_gpu():
        return sf64_exp(a)
    else:
        return dw(identical_exp64(dv(a)))


@always_inline
def dlog(a: D64) -> D64:
    comptime if is_gpu():
        return sf64_log(a)
    else:
        return dw(identical_log64(dv(a)))


@always_inline
def disnan(a: D64) -> Bool:
    return sf64_is_nan(a)


@always_inline
def dlt(a: D64, b: D64) -> Bool:
    """`a < b`; False when either is NaN (+0 == -0)."""
    if sf64_is_nan(a) or sf64_is_nan(b):
        return False
    return sf64_lt(a, b)


@always_inline
def dle(a: D64, b: D64) -> Bool:
    """`a <= b`; False when either is NaN."""
    if sf64_is_nan(a) or sf64_is_nan(b):
        return False
    return not sf64_lt(b, a)


@always_inline
def dgt(a: D64, b: D64) -> Bool:
    return dlt(b, a)


@always_inline
def dge(a: D64, b: D64) -> Bool:
    return dle(b, a)


@always_inline
def deq(a: D64, b: D64) -> Bool:
    """`a == b`: the same word, or both zeros; False for a NaN."""
    if sf64_is_nan(a) or sf64_is_nan(b):
        return False
    return a == b or ((a | b) & ~SF64_SIGN) == 0


@always_inline
def dneg(a: D64) -> D64:
    return a ^ SF64_SIGN


@always_inline
def dabs(a: D64) -> D64:
    return a & ~SF64_SIGN


@always_inline
def dmin(a: D64, b: D64) -> D64:
    """The smaller; `a` on a tie (the left operand is kept: a fixed rule)."""
    return b if dlt(b, a) else a


@always_inline
def dmax(a: D64, b: D64) -> D64:
    """The larger; `a` on a tie."""
    return b if dlt(a, b) else a


@always_inline
def dcanon(a: D64) -> D64:
    """The canonical quiet NaN for every NaN, the word itself otherwise."""
    return SF64_NAN if sf64_is_nan(a) else a


@always_inline
def dcanon0(a: D64) -> D64:
    """`dcanon`, and -0 as +0 (a sort key or a published zero is one word)."""
    if sf64_is_nan(a):
        return SF64_NAN
    if (a & ~SF64_SIGN) == 0:
        return SF64_ZERO
    return a


@always_inline
def dfrom_int(i: Int) -> D64:
    """Exact for |i| < 2^53."""
    return sf64_from_int(i)


@always_inline
def dto_int(a: D64) -> Int:
    """Truncation toward zero of a finite |a| < 2^62."""
    return sf64_to_int(a)


@always_inline
def dfloor(a: D64) -> D64:
    return sf64_floor(a)


@always_inline
def dceil_int(a: D64) -> Int:
    """The ceiling of a finite word as an Int (|a| < 2^62)."""
    var f = sf64_floor(a)
    var i = sf64_to_int(f)
    return i if deq(f, a) else i + 1


@always_inline
def dfrom_f32(x: Float32) -> D64:
    """The exact widening of a float32."""
    return sf64_from_f32(x)


@always_inline
def dto_f32(a: D64) -> Float32:
    """The correctly rounded narrowing to float32."""
    return sf64_to_f32(a)
