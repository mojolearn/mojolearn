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
    explicit fused multiply-adds, IEEE divisions and bit work (the host's `identical_exp64` / `identical_log64`),
    on NVIDIA and AMD as `_dev_exp64` / `_dev_log64` below (the same statements, every product pinned).
  * Apple GPU: core/soft_f64.mojo, Berkeley SoftFloat's correctly rounded add, sub, mul, div and sqrt on the
    integer encoding, and `sf64_exp` / `sf64_log`, which are `portable_exp64` / `portable_log64` statement for
    statement over those operations.
Every result is the IEEE round-to-nearest-even word, so the host, NVIDIA, AMD and Apple columns hold the same words.
Square roots run through `sf64_sqrt` on every device (it is called only on p-sized data) and the IEEE `sqrt` on the
host. No module state; no GPU import, so the host column compiles this file unchanged.

This replaces neither the float32 identity arithmetic nor its seams: it is the survival family's binary64 word form,
which the float32 contract does not cover (the GBDT link of gbdt/grid_creator/border_types_cells.mojo `_dp_add` is
the same construction for its dynamic programme).
"""
from std.math import sqrt, floor, fma
from std.memory import bitcast
from std.sys.info import is_apple_gpu, is_gpu
from checks.numerics import pinned_mul_f64, portable_exp64, portable_log64, portable_pow64
from core.soft_f64 import (
    sf64_add, sf64_sub, sf64_mul, sf64_div, sf64_exp, sf64_log, sf64_lt, sf64_neg, sf64_sqrt, sf64_from_int,
    sf64_pow,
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
    elif is_gpu():
        return f2w(_dev_exp64(w2f(a)))
    else:
        return f2w(portable_exp64(w2f(a)))


@always_inline
def wlog(a: UInt64) -> UInt64:
    comptime if is_apple_gpu():
        return sf64_log(a)
    elif is_gpu():
        return f2w(_dev_log64(w2f(a)))
    else:
        return f2w(portable_log64(w2f(a)))


# THE DEVICE EXP AND LOG (lane diverge-survival-1, 2026-12-01). CoxPHFitter's NVIDIA column differed from the x86,
# arm64 and Apple columns (fn-survival-cox big_tie / breslow / efron / strata, generic-attrs-other's CoxPHFitter;
# sides-diverge-1 cause 3). `portable_exp64` / `portable_log64` (checks/numerics.mojo) write some products as a bare
# `a * b` that more than one operation reads: `px * r` (the subtraction `qx - px` and the division), `xm * xm` (`z + c`
# and `z * r`). The host builds fuse a product into its add only when the add is its one use, so they round those
# products on their own, as `sf64_exp` / `sf64_log` (the Apple column) do; the NVPTX and AMDGPU backends fuse
# aggressively (a product with several uses still folds into the add it feeds), so the NVIDIA column formed
# `qx - px * r` and `xm * xm + c` with one rounding: other words. These two are those functions statement for statement
# with every product `pinned_mul_f64` (never fused on any device), so the device words are the host's. The host column
# keeps `portable_exp64` / `portable_log64` unchanged (its words do not move). They live here, not in the shared
# checks/numerics.mojo, so the change rebuilds the survival bindings only; the other device callers of
# `portable_exp64` / `portable_log64` carry the same hazard (lane report, doubts).


@always_inline
def _dev_exp64(x: Float64) -> Float64:
    """`portable_exp64` on an NVIDIA or AMD device, every product pinned (see above)."""
    if x != x:
        return x
    if x > 709.782712893384:
        return bitcast[DType.float64](W_INF)
    if x < -708.3964185322641:
        return Float64(0.0)
    var k = floor(fma(x, 1.4426950408889634, 0.5))
    var r = fma(k, -6.93145751953125e-1, x)
    r = fma(k, -1.42860682030941723212e-6, r)
    var xx = pinned_mul_f64(r, r)
    var px = fma(1.26177193074810590878e-4, xx, 3.02994407707441961300e-2)
    px = fma(px, xx, 9.99999999999999999910e-1)
    px = pinned_mul_f64(px, r)
    var qx = fma(3.00198505138664455042e-6, xx, 2.52448340349684104192e-3)
    qx = fma(qx, xx, 2.27265548208155028766e-1)
    qx = fma(qx, xx, 2.00000000000000000009e0)
    var y = px / (qx - px)
    y = fma(2.0, y, 1.0)
    var ki = Int(k)
    var k1 = ki >> 1
    var k2 = ki - k1
    y = pinned_mul_f64(y, bitcast[DType.float64](UInt64(k1 + 1023) << 52))
    y = pinned_mul_f64(y, bitcast[DType.float64](UInt64(k2 + 1023) << 52))
    return y


@always_inline
def _dev_log64(x_in: Float64) -> Float64:
    """`portable_log64` on an NVIDIA or AMD device, every product pinned (see above)."""
    var x = x_in
    if x != x:
        return x
    if x == Float64(0.0):
        return bitcast[DType.float64](UInt64(0xFFF0000000000000))  # -inf
    if x < Float64(0.0):
        return bitcast[DType.float64](UInt64(0x7FF8000000000000))  # nan
    var bits = bitcast[DType.uint64](x)
    if bits == W_INF:
        return x  # +inf
    var e = 0
    if (bits >> 52) == UInt64(0):
        x = pinned_mul_f64(x, 18014398509481984.0)
        bits = bitcast[DType.uint64](x)
        e = -54
    e += Int((bits >> 52) & UInt64(0x7FF)) - 1022
    var m = bitcast[DType.float64]((bits & UInt64(0x000FFFFFFFFFFFFF)) | UInt64(0x3FE0000000000000))
    comptime SQRTH = 0.70710678118654752440
    var z: Float64
    var y: Float64
    var xm: Float64
    if e > 2 or e < -2:
        if m < SQRTH:
            e -= 1
            z = m - 0.5
            y = fma(0.5, z, 0.5)
        else:
            z = m - 0.5
            z = z - 0.5
            y = fma(0.5, m, 0.5)
        xm = z / y
        z = pinned_mul_f64(xm, xm)
        var r = fma(-7.89580278884799154124e-1, z, 1.63866645699558079767e1)
        r = fma(r, z, -6.41409952958715622951e1)
        var sq = z + -3.56722798256324312549e1
        sq = fma(sq, z, 3.12093766372244180303e2)
        sq = fma(sq, z, -7.69691943550460008604e2)
        z = pinned_mul_f64(xm, pinned_mul_f64(z, r) / sq)
        var ye = Float64(e)
        z = fma(ye, -2.121944400546905827679e-4, z)
        z = z + xm
        z = fma(ye, 0.693359375, z)
        return z
    if m < SQRTH:
        e -= 1
        xm = fma(2.0, m, -1.0)
    else:
        xm = m - 1.0
    z = pinned_mul_f64(xm, xm)
    var pp = fma(1.01875663804580931796e-4, xm, 4.97494994976747001425e-1)
    pp = fma(pp, xm, 4.70579119878881725854e0)
    pp = fma(pp, xm, 1.44989225341610930846e1)
    pp = fma(pp, xm, 1.79368678507819816313e1)
    pp = fma(pp, xm, 7.70838733755885391666e0)
    var qq = xm + 1.12873587189167450590e1
    qq = fma(qq, xm, 4.52279145837532221105e1)
    qq = fma(qq, xm, 8.29875266912776603211e1)
    qq = fma(qq, xm, 7.11544750618563894466e1)
    qq = fma(qq, xm, 2.31251620126765340583e1)
    y = pinned_mul_f64(xm, pinned_mul_f64(z, pp) / qq)
    var ye2 = Float64(e)
    y = fma(ye2, -2.121944400546905827679e-4, y)
    y = fma(z, -0.5, y)
    z = xm + y
    z = fma(ye2, 0.693359375, z)
    return z


@always_inline
def wpow(a: UInt64, p: UInt64) -> UInt64:
    """a^p: `portable_pow64` on the host, `sf64_pow` (that function statement for statement over the integer
    operations) in every kernel (lane cov-audit-all, 2026-12-01: the Fleming-Harrington weights of the log-rank test
    on the device)."""
    comptime if is_gpu():
        return sf64_pow(a, p)
    else:
        return f2w(portable_pow64(w2f(a), w2f(p)))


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
