# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survival family's one arithmetic: IEEE binary64 on UInt64 words (lane survival-3, 2026-11-29).

WHY WORDS. The Cox model and the survival metrics are float64 on the host column (their Newton steps, standard
errors and p-values are compared against lifelines and scikit-survival, which are float64). The device route must
give the host's words in `identical`, and the Apple GPU has no float64 unit. So every body of the family that runs
on both columns (survival/bodies.mojo) is written once over UInt64 words holding binary64 bit patterns, through the
operations below:

  * host, NVIDIA and AMD: the binary64 unit (bitcast in, the operation, bitcast out). Add, subtract and divide are
    the IEEE correctly rounded operations (PTX `add.rn.f64` / `div.rn.f64`, the AMDGPU correctly rounded f64
    sequences, the host's SSE2 / NEON double unit); every product is `pinned_mul_f64` (never fused into a
    neighbour, checks/numerics.mojo); exp and log are `portable_exp64` / `portable_log64`, one arithmetic of
    explicit fused multiply-adds, IEEE divisions and bit work (the host's `identical_exp64` / `identical_log64`).
  * Apple GPU: checks/soft_f64.mojo, Berkeley SoftFloat's correctly rounded add, sub, mul, div and sqrt on the
    integer encoding, and `sf64_exp` / `sf64_log`, which are `portable_exp64` / `portable_log64` statement for
    statement over those operations.
Every result is the IEEE round-to-nearest-even word, so the host, NVIDIA, AMD and Apple columns hold the same words.
Square roots run through `sf64_sqrt` on every device (it is called only on p-sized data) and the IEEE `sqrt` on the
host. No module state; no GPU import, so the host column compiles this file unchanged.

This replaces neither the float32 identity arithmetic nor its seams: it is the survival family's binary64 word form,
which the float32 contract does not cover (the GBDT link of gbdt/grid_creator/border_types_cells.mojo `_dp_add` is
the same construction for its dynamic programme).
"""
from std.math import sqrt
from std.memory import bitcast
from std.sys.info import is_apple_gpu, is_gpu
from checks.numerics import pinned_mul_f64, portable_exp64, portable_log64
from checks.soft_f64 import (
    sf64_add, sf64_sub, sf64_mul, sf64_div, sf64_exp, sf64_log, sf64_lt, sf64_neg, sf64_sqrt, sf64_from_int,
)

comptime WP64 = MutPointer[UInt64, MutAnyOrigin]
comptime IP32 = MutPointer[Int32, MutAnyOrigin]
comptime BP8 = MutPointer[Int8, MutAnyOrigin]

#: binary64 constants as words
comptime W_ZERO = UInt64(0)
comptime W_HALF = UInt64(0x3FE0000000000000)
comptime W_ONE = UInt64(0x3FF0000000000000)
comptime W_TWO = UInt64(0x4000000000000000)
comptime W_SIGN = UInt64(0x8000000000000000)


@always_inline
def f2w(x: Float64) -> UInt64:
    """The word of a host float64 (host and NVIDIA / AMD code only)."""
    return bitcast[DType.uint64](x)


@always_inline
def w2f(x: UInt64) -> Float64:
    """The float64 of a word (host and NVIDIA / AMD code only)."""
    return bitcast[DType.float64](x)


@always_inline
def wp(addr: Int) -> WP64:
    """A word pointer at a host or device address (a float64 buffer read as its words)."""
    return MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def ip(addr: Int) -> IP32:
    return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def bp(addr: Int) -> BP8:
    return MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def wadd(a: UInt64, b: UInt64) -> UInt64:
    comptime if is_apple_gpu():
        return sf64_add(a, b)
    else:
        return f2w(w2f(a) + w2f(b))


@always_inline
def wsub(a: UInt64, b: UInt64) -> UInt64:
    comptime if is_apple_gpu():
        return sf64_sub(a, b)
    else:
        return f2w(w2f(a) - w2f(b))


@always_inline
def wmul(a: UInt64, b: UInt64) -> UInt64:
    comptime if is_apple_gpu():
        return sf64_mul(a, b)
    else:
        return f2w(pinned_mul_f64(w2f(a), w2f(b)))


@always_inline
def wdiv(a: UInt64, b: UInt64) -> UInt64:
    comptime if is_apple_gpu():
        return sf64_div(a, b)
    else:
        return f2w(w2f(a) / w2f(b))


@always_inline
def wneg(a: UInt64) -> UInt64:
    """-a (the sign bit; exact on every column)."""
    return a ^ W_SIGN


@always_inline
def wexp(a: UInt64) -> UInt64:
    comptime if is_apple_gpu():
        return sf64_exp(a)
    else:
        return f2w(portable_exp64(w2f(a)))


@always_inline
def wlog(a: UInt64) -> UInt64:
    comptime if is_apple_gpu():
        return sf64_log(a)
    else:
        return f2w(portable_log64(w2f(a)))


@always_inline
def wsqrt(a: UInt64) -> UInt64:
    comptime if is_gpu():
        return sf64_sqrt(a)
    else:
        return f2w(sqrt(w2f(a)))


@always_inline
def wlt(a: UInt64, b: UInt64) -> Bool:
    """a < b for non-NaN words (+0 == -0)."""
    comptime if is_apple_gpu():
        return sf64_lt(a, b)
    else:
        return w2f(a) < w2f(b)


@always_inline
def wle(a: UInt64, b: UInt64) -> Bool:
    return not wlt(b, a)


@always_inline
def wgt(a: UInt64, b: UInt64) -> Bool:
    return wlt(b, a)


@always_inline
def weq(a: UInt64, b: UInt64) -> Bool:
    """a == b for non-NaN words (+0 == -0)."""
    return a == b or ((a | b) & ~W_SIGN) == 0


@always_inline
def wabs(a: UInt64) -> UInt64:
    return a & ~W_SIGN


@always_inline
def wint(i: Int) -> UInt64:
    """The word of an integer count (exact below 2^53)."""
    comptime if is_apple_gpu():
        return sf64_from_int(i)
    else:
        return f2w(Float64(i))


comptime W_INF = UInt64(0x7FF0000000000000)


@always_inline
def w_last_at_or_before(times: WP64, count: Int, t: UInt64) -> Int:
    """The largest index j with times[j] <= t over ascending word `times`, or -1 when t is before the first
    (survival/common.mojo `last_at_or_before` over words)."""
    var lo = 0
    var hi = count
    while lo < hi:  # small-loop(log2 count: a binary search)
        var mid = (lo + hi) // 2
        if wle(times[mid], t):
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


@always_inline
def wkey(a: UInt64) -> UInt64:
    """The ascending sort key of a non-NaN word: unsigned order of the result is the numeric order of the words,
    with -0 and +0 one key (a tie, broken by the row index as every survival order is)."""
    var v = a
    if (v & ~W_SIGN) == 0:
        v = W_ZERO
    if (v & W_SIGN) != 0:
        return ~v
    return v | W_SIGN
