# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
  the `identical` tier), `_dev_exp64` / `_dev_log64` below on NVIDIA / AMD (forwards to those same functions, every
  product pinned, one body since 2026-12-14) and `sf64_exp` / `sf64_log` on Apple, which are those functions over the integer operations.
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
    sf64_fma,
    sf64_sqrt,
    sf64_exp_looped,
    sf64_log_looped,
    sf64_lt,
    sf64_is_nan,
    sf64_from_int,
    sf64_to_int,
    sf64_floor,
    sf64_from_f32,
    sf64_to_f32,
    sf64_pow,
    sf64_pow_inlined,
)
from checks.mode_policy import ROW_CONTRACT_FREE
from checks.numerics import (
    pinned_mul_f64,
    identical_exp64,
    identical_log64,
    portable_exp64,
    portable_log64,
    portable_pow64,
)
# The fast forms (core/d64_words_fast.mojo, fast-only) are imported inside the `CF_D64_DEVICE_NATIVE` branch of each
# operation below; the gate itself is in the table every build reads.
from core.classical_fast_nvamd import CF_D64_DEVICE_NATIVE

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
        from core.d64_words_fast import d64f_mul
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
def dfma(a: D64, b: D64, c: D64) -> D64:
    """a * b + c in ONE rounding (IEEE fusedMultiplyAdd), asked for by name: never the silent contraction the pins
    above forbid (lane w530-t6: the float64 substitution step, cholesky/trsm_cell.mojo `trsm_term_d64`). The binary64
    unit's fused multiply-add on the host, NVIDIA and AMD; `sf64_fma` (correctly rounded integer arithmetic) on Apple:
    IEEE-754 fixes the result, so the same word on every column."""
    comptime if is_apple_gpu():
        return sf64_fma(a, b, c)
    else:
        return dw(fma(dv(a), dv(b), dv(c)))


@always_inline
def dsqrt(a: D64) -> D64:
    comptime if CF_D64_DEVICE_NATIVE and is_gpu():
        from core.d64_words_fast import d64f_sqrt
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
        from core.d64_words_fast import d64f_pow
        return d64f_pow(a, p)
    elif is_gpu():
        return sf64_pow(a, p)
    else:
        return dw(portable_pow64(dv(a), dv(p)))


@always_inline
def dpow_inlined(a: D64, p: D64) -> D64:
    """`dpow` with the body inlined in an Apple kernel, for a loop's turns there (`sf64_pow_inlined`'s note); `dpow` elsewhere."""
    comptime if is_apple_gpu() and not CF_D64_DEVICE_NATIVE:
        return sf64_pow_inlined(a, p)
    else:
        return dpow(a, p)


@always_inline
def dexp(a: D64) -> D64:
    comptime if is_apple_gpu():
        # (lane w953: the steps of `sf64_exp` in a loop, the same word: every call of an Apple kernel is inlined, and the
        # straight form stood whole at every `dexp`; core/soft_f64.mojo, exp and log as steps)
        return sf64_exp_looped(a)
    elif CF_D64_DEVICE_NATIVE and is_gpu():
        from core.d64_words_fast import d64f_exp
        return d64f_exp(a)
    elif is_gpu():
        return dw(_dev_exp64(dv(a)))
    else:
        return dw(identical_exp64(dv(a)))


@always_inline
def dlog(a: D64) -> D64:
    comptime if is_apple_gpu():
        return sf64_log_looped(a)  # (lane w953: as `dexp`)
    elif CF_D64_DEVICE_NATIVE and is_gpu():
        from core.d64_words_fast import d64f_log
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


@always_inline
def dto_f32(a: D64) -> Float32:
    """The float32 nearest the word (round to nearest even, subnormals kept: IEEE's conversion). The host, NVIDIA and
    AMD convert with the double unit (`cvt.rn.f32.f64` and its twins, correctly rounded); Apple with soft_f64's
    `sf64_to_f32` (Berkeley SoftFloat's `f64_to_f32`, the same word). A caller that publishes float32 words flushes
    the result as its own float32 arithmetic does (lane w530-t1: the special functions' float32 results computed by
    the float64 bodies, core/special_d64.mojo)."""
    comptime if is_apple_gpu():
        return sf64_to_f32(a)
    else:
        return Float32(dv(a))


# THE DEVICE EXP AND LOG (lane diverge-survival-1, 2026-12-01). CoxPHFitter's NVIDIA column differed from the x86,
# arm64 and Apple columns (fn-survival-cox big_tie / breslow / efron / strata, generic-attrs-other's CoxPHFitter;
# sides-diverge-1 cause 3). `portable_exp64` / `portable_log64` (checks/numerics.mojo) write some products as a bare
# `a * b` that more than one operation reads: `px * r` (the subtraction `qx - px` and the division), `xm * xm` (`z + c`
# and `z * r`). The host builds fuse a product into its add only when the add is its one use, so they round those
# products on their own, as `sf64_exp` / `sf64_log` (the Apple column) do; the NVPTX and AMDGPU backends fuse
# aggressively (a product with several uses still folds into the add it feeds), so the NVIDIA column formed
# `qx - px * r` and `xm * xm + c` with one rounding: other words. These two were those functions statement for statement
# with every product `pinned_mul_f64` (never fused on any device). They moved here from survival/w64.mojo
# (lane one-body, 2026-12-02) with the rest of the double.
# ONE BODY (lane w96-numerics, 2026-12-14, the contraction census, box job cpc1-0018): the host column was NOT safe
# either: the host build does fuse a one-use product (`xm * (z*r / sq)` into the fma-then-add tail of log, the final
# power-of-two scaling of exp into a caller's `exp(..) + c`), so host and device words could differ by one unit in the
# last place (host sites glmm_eval, nlme_free_chain / _phi, cox_penalize, cox_fit_host, AftSteps.sums,
# PlattHost.value, the seq_wide float64 closures). `portable_exp64` / `portable_log64` now pin every product
# themselves, so they ARE these twins operation for operation and the twins forward to them: one body on the host,
# NVIDIA and AMD (Apple: `sf64_exp` / `sf64_log`, the same function over the integer operations). Bits change on
# the host column only, onto the device columns' words.


@always_inline
def _dev_exp64(x: Float64) -> Float64:
    """`portable_exp64` on an NVIDIA or AMD device: that one body (see above)."""
    return portable_exp64(x)


@always_inline
def _dev_log64(x_in: Float64) -> Float64:
    """`portable_log64` on an NVIDIA or AMD device: that one body (see above)."""
    return portable_log64(x_in)
