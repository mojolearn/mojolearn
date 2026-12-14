# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Float64 arithmetic as UInt64 words, one spelling for the host loop and every GPU kernel (lane cov-nf-c,
2026-12-01, the GPU-gap round).

WHY. The causal, conformal, bayes-diagnostic, mixed-model and survival bodies are float64 (the estimates their
reference libraries report), and the Apple GPU has no float64 type at all. A body written over these words compiles
into the host loop AND into a kernel on every vendor (AGENTS.md "One body per operation"). This is the ONE software
double of the tree (lane one-body, 2026-12-02: survival/w64.mojo, the survival family's own copy, now forwards here):

  * host, NVIDIA and AMD: the binary64 unit on the bitcast word (no cost: a bitcast is free). Add, subtract and
    divide are the IEEE correctly rounded operations (PTX `add.rn.f64` / `div.rn.f64`, the AMDGPU correctly rounded
    f64 sequences, the host's SSE2 / NEON double unit).
  * Apple GPU: `core/soft_f64.mojo`'s correctly rounded integer arithmetic (Berkeley SoftFloat's construction).
IEEE-754 fixes the result of add, sub, mul, div and sqrt in round-to-nearest-even, so every spelling gives the same
word: the host column keeps its bits, the device columns equal it. Until 2026-12-02 NVIDIA and AMD kernels took the
integer arithmetic too (the same words, many times the instructions); they now take the double unit, as survival's
copy already did (bits do not change, the device is faster).

THE PINS.
- `dmul` is never fused into a neighbouring add: `pinned_mul_f64` (checks/numerics.mojo) on the host (through
  `identical_mul64`'s rule: a contract-free `fast` build may fuse) and on NVIDIA / AMD, `sf64_mul` on Apple. On
  NVIDIA that is PTX `mul.rn.f64` as inline assembly (lane w73-signal, 2026-12-14): the earlier
  `fma.rn.d(a, b, -0.0)` spelling was folded by LLVM to a plain multiply and fused with the next `dadd` /
  `dsub`, so a sum of two products rounded once on the device and twice on the host. `dadd` / `dsub` stay
  plain: with every product pinned there is no multiply left for them to fuse with.
- `dexp` / `dlog` are `portable_exp64` / `portable_log64` on the host (through `identical_exp64` / `identical_log64`,
  the `identical` tier), `_dev_exp64` / `_dev_log64` below on NVIDIA / AMD (those functions statement for statement,
  every product pinned) and `sf64_exp` / `sf64_log` on Apple, which are those functions over the integer operations.
- `dsqrt` and `dpow` take the integer spelling in every kernel (`sf64_sqrt`, `sf64_pow`), IEEE `sqrt` and
  `portable_pow64` on the host.
- Comparisons treat +0 and -0 as equal and are false for a NaN operand, as the host's `<` is.
- NaN: an Apple result NaN is the canonical quiet word `SF64_NAN`; a host NaN may carry another sign or payload.
  A body canonicalizes (`dcanon`) every word it publishes, so a NaN output is one word on every column.

No module state. Nothing here allocates, launches or reads Python.
"""
from std.math import sqrt, floor, fma
from std.memory import bitcast
from std.sys.info import is_apple_gpu, is_gpu
from core.soft_f64 import (
    SF64_NAN,
    SF64_SIGN,
    SF64_ZERO,
    SF64_ONE,
    sf64_add,
    sf64_sub,
    sf64_mul,
    sf64_div,
    sf64_sqrt,
    sf64_exp,
    sf64_log,
    sf64_lt,
    sf64_is_nan,
    sf64_from_int,
    sf64_to_int,
    sf64_floor,
    sf64_from_f32,
    sf64_pow,
)
from checks.mode_policy import ROW_CONTRACT_FREE
from checks.numerics import pinned_mul_f64, identical_exp64, identical_log64, portable_pow64
from core.d64_words_fast import CF_D64_DEVICE_NATIVE, d64f_mul, d64f_exp, d64f_log, d64f_sqrt, d64f_pow

comptime D64 = UInt64
comptime D64_ZERO = SF64_ZERO
comptime D64_ONE = SF64_ONE
comptime D64_NAN = SF64_NAN
comptime D64_HALF = UInt64(0x3FE0000000000000)
comptime D64_TWO = UInt64(0x4000000000000000)
comptime D64_INF = UInt64(0x7FF0000000000000)
comptime D64_NEG_INF = UInt64(0xFFF0000000000000)
comptime D64_SIGN = SF64_SIGN


@always_inline
def dw(x: Float64) -> D64:
    """The word of a double (host, NVIDIA and AMD code and constants: an Apple kernel never holds a Float64)."""
    return bitcast[DType.uint64](x)


@always_inline
def dv(w: D64) -> Float64:
    """The double of a word (host, NVIDIA and AMD code only)."""
    return bitcast[DType.float64](w)


@always_inline
def dadd(a: D64, b: D64) -> D64:
    comptime if is_apple_gpu():
        return sf64_add(a, b)
    else:
        return dw(dv(a) + dv(b))


@always_inline
def dsub(a: D64, b: D64) -> D64:
    comptime if is_apple_gpu():
        return sf64_sub(a, b)
    else:
        return dw(dv(a) - dv(b))


@always_inline
def dmul(a: D64, b: D64) -> D64:
    comptime if is_apple_gpu():
        return sf64_mul(a, b)
    elif CF_D64_DEVICE_NATIVE and is_gpu():
        return d64f_mul(a, b)
    elif is_gpu():
        return dw(pinned_mul_f64(dv(a), dv(b)))
    else:
        comptime if ROW_CONTRACT_FREE:
            return dw(dv(a) * dv(b))
        else:
            return dw(pinned_mul_f64(dv(a), dv(b)))


@always_inline
def ddiv(a: D64, b: D64) -> D64:
    comptime if is_apple_gpu():
        return sf64_div(a, b)
    else:
        return dw(dv(a) / dv(b))


@always_inline
def dsqrt(a: D64) -> D64:
    comptime if CF_D64_DEVICE_NATIVE and is_gpu():
        return d64f_sqrt(a)
    elif is_gpu():
        return sf64_sqrt(a)
    else:
        return dw(sqrt(dv(a)))


@always_inline
def dsqrt64(x: Float64) -> Float64:
    """`dsqrt` on a double: the owned float64 square root for `identical` code that holds a Float64 (lane mathlint,
    2026-12-09; tools/identity_math_lint.py). IEEE `sqrt` on the host (the same word as before), `sf64_sqrt` in every
    kernel (correctly rounded integer work, the same word), so a host body that is later launched keeps its bits.
    Host, NVIDIA and AMD code only: an Apple kernel never holds a Float64. Two bitcasts around `dsqrt` (free)."""
    return dv(dsqrt(dw(x)))


@always_inline
def dpow(a: D64, p: D64) -> D64:
    """a^p: `portable_pow64` on the host, `sf64_pow` (that function statement for statement over the integer
    operations) in every kernel."""
    comptime if CF_D64_DEVICE_NATIVE and is_gpu():
        return d64f_pow(a, p)
    elif is_gpu():
        return sf64_pow(a, p)
    else:
        return dw(portable_pow64(dv(a), dv(p)))


@always_inline
def dexp(a: D64) -> D64:
    comptime if is_apple_gpu():
        return sf64_exp(a)
    elif CF_D64_DEVICE_NATIVE and is_gpu():
        return d64f_exp(a)
    elif is_gpu():
        return dw(_dev_exp64(dv(a)))
    else:
        return dw(identical_exp64(dv(a)))


@always_inline
def dlog(a: D64) -> D64:
    comptime if is_apple_gpu():
        return sf64_log(a)
    elif CF_D64_DEVICE_NATIVE and is_gpu():
        return d64f_log(a)
    elif is_gpu():
        return dw(_dev_log64(dv(a)))
    else:
        return dw(identical_log64(dv(a)))


@always_inline
def disnan(a: D64) -> Bool:
    return sf64_is_nan(a)


@always_inline
def dlt(a: D64, b: D64) -> Bool:
    """`a < b`; False when either is NaN (+0 == -0)."""
    comptime if is_apple_gpu():
        if sf64_is_nan(a) or sf64_is_nan(b):
            return False
        return sf64_lt(a, b)
    else:
        return dv(a) < dv(b)


@always_inline
def dle(a: D64, b: D64) -> Bool:
    """`a <= b`; False when either is NaN."""
    comptime if is_apple_gpu():
        if sf64_is_nan(a) or sf64_is_nan(b):
            return False
        return not sf64_lt(b, a)
    else:
        return dv(a) <= dv(b)


@always_inline
def dgt(a: D64, b: D64) -> Bool:
    return dlt(b, a)


@always_inline
def dge(a: D64, b: D64) -> Bool:
    return dle(b, a)


@always_inline
def deq(a: D64, b: D64) -> Bool:
    """`a == b`: the same word, or both zeros; False for a NaN."""
    comptime if is_apple_gpu():
        if sf64_is_nan(a) or sf64_is_nan(b):
            return False
        return a == b or ((a | b) & ~SF64_SIGN) == 0
    else:
        return dv(a) == dv(b)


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
    comptime if is_apple_gpu():
        return sf64_from_int(i)
    else:
        return dw(Float64(i))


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


# THE DEVICE EXP AND LOG (lane diverge-survival-1, 2026-12-01). CoxPHFitter's NVIDIA column differed from the x86,
# arm64 and Apple columns (fn-survival-cox big_tie / breslow / efron / strata, generic-attrs-other's CoxPHFitter;
# sides-diverge-1 cause 3). `portable_exp64` / `portable_log64` (checks/numerics.mojo) write some products as a bare
# `a * b` that more than one operation reads: `px * r` (the subtraction `qx - px` and the division), `xm * xm` (`z + c`
# and `z * r`). The host builds fuse a product into its add only when the add is its one use, so they round those
# products on their own, as `sf64_exp` / `sf64_log` (the Apple column) do; the NVPTX and AMDGPU backends fuse
# aggressively (a product with several uses still folds into the add it feeds), so the NVIDIA column formed
# `qx - px * r` and `xm * xm + c` with one rounding: other words. These two are those functions statement for statement
# with every product `pinned_mul_f64` (never fused on any device), so the device words are the host's. The host column
# keeps `portable_exp64` / `portable_log64` unchanged (its words do not move). They moved here from survival/w64.mojo
# (lane one-body, 2026-12-02) with the rest of the double; the other device callers of
# `portable_exp64` / `portable_log64` carry the same hazard (lane report, doubts).


@always_inline
def _dev_exp64(x: Float64) -> Float64:
    """`portable_exp64` on an NVIDIA or AMD device, every product pinned (see above)."""
    if x != x:
        return x
    if x > 709.782712893384:
        return bitcast[DType.float64](D64_INF)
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
    if bits == D64_INF:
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
