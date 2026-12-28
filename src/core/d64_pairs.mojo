# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DOUBLE-LENGTH WORDS (lane w982, 2026-12-28): a number carried as two binary64 words, top + low, the low one what the top one
lacks, over `core/d64_words.mojo`'s operations; one spelling for the host loop and every GPU kernel.

WHY. A far tail of the gamma and beta laws is the exponential of a logarithm (core/tails_d64.mojo: a log x - x - log Gamma(a),
a log x + b log y - log B(a, b)). One float64 word of a logarithm of -690 is 1.1e-13 from the next, so a tail of 1e-300 formed
from it held 2^-52 |log q| of itself, 1.5e-13, whatever the series or the fraction beside it held. Carried in two words the
logarithm holds its digits, and the exponential is taken once of the top word with the low one given back.

  pair_sum(a, b)           a + b in two words, any a and b (Knuth, TAOCP vol. 2, 4.2.2 Theorem B; Moller 1965): six sums
  pair_sum_ordered(a, b)   the same in three sums where a's exponent is not below b's, or a is 0 (Dekker 1971, `fast two-sum`)
  pair_product(a, b)       a b in two words: the rounded product and, by one fused multiply-add, what it lacks (exact)
  pair_log(x)              log x in two words, 0 < x finite
  pair_log_split(x), pair_log_core(k, off, off_low, less)
                           its two halves, for a caller whose argument is in two words, or is 1 + off with off itself at hand:
                           x = 2^k m, and k log 2 + log(1 + off + off_low), or for `less` log(1 + off + off_low) - (off + off_low)

THE LOGARITHM. x = 2^k m with m in [sqrt(1/2), sqrt 2); with off = m - 1 (exact: Sterbenz) log m = 2 atanh(s) = 2 s + 2 s^3 / 3 +
2 s^5 / 5 + .., s = off / (2 + off) (NIST DLMF 4.6.4 at z = s, doubled). 2 + off is two words (the ordered sum) and the quotient
is formed in two words (the quotient and, from its exact remainder, the next one); 2 s is then exact in two words, and the rest
of the series, at most 3.8e-3, is one Horner chain of one-word operations (twelve coefficients: |s| <= 0.1765, so the first
term left out, 2 s^27 / 27, is below 4e-22). k log 2 is k times log 2's leading 32 bits, exact, and k times the rest of it (the
two words of fdlibm's e_log.c, `ln2_hi` and `ln2_lo`).

ITS ERROR, in u = 2^-53 = 1.1e-16. The rest of the series R, |R| <= 2 |s|^3 / 3 (1.02), carries at most 3 u from s, u from s^2, 2 u from
the two products and 1.1 u from the chain: 7.1 u |R|. The two sums that take R in round at R's size: 2 u |R|. All else (the second
quotient word, k times log 2's low word) is below 2^-104 of the logarithm or of 1. So the error is at most 9.1 u |R|:
  4e-18 at the ends of the range of m, wherever x is; 1e-15 (|off|^3 / 12) beside x = 1; relative 2^-104 as off goes to 0.
The range of x is every positive float64: a subnormal one is raised 54 octaves, exactly, first (|k| <= 1074 < 2^11, so k times the
32 bits is exact), and the largest gives k = 1024. x = 0, an infinity, a negative number and a NaN have no exponent field that means
their size, so their two words mean nothing: every caller holds a one-word logarithm beside this one, which is an infinity or a
NaN there, and reads these words only as a correction to it below 1 (core/tails_d64.mojo `_d_part_far`).

WHAT KEEPS THE TRANSFORMATIONS WHOLE. IEEE-754 fixes the sum, the difference, the quotient and the fused multiply-add (`dfma`: the
double unit's own on the host, NVIDIA and AMD, core/soft_f64.mojo's correctly rounded one on Apple), and no build lets the compiler
reassociate a sum. What a build may do is contract a product into the sum it feeds, and then the word a transformation takes for
the rounded product is not that word. So the product of `pair_product` is PINNED IN EVERY BUILD (`_pinned`), where `dmul` is
pinned in an `identical` one only; every other product here is exact, or enters one sum as a value and not as a word read twice.

Every result is the sum of its two words; the low one is not always below the top one's last place (a caller adds low words
together and joins them once).

No module state. Nothing here allocates, launches or reads Python."""
from std.memory import bitcast
from std.sys.info import is_apple_gpu
from checks.numerics import pinned_mul_f64
from core.d64_math import d_horner
from core.d64_words import D64, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, dfma, dfrom_int, dmul, dneg, dsub, dv, dw

comptime _FRAC = UInt64(0x000FFFFFFFFFFFFF)
comptime _ONE_BITS = UInt64(0x3FF0000000000000)
comptime _HIDDEN = UInt64(0x0010000000000000)
comptime _ROOT_TWO = UInt64(0x3FF6A09E667F3BCD)   # sqrt 2 (core/special_d64.mojo's `_SQRT2`)
comptime _TWO54 = UInt64(0x4350000000000000)      # 2^54
#: log 2 in two words, the first of 32 bits: k times it is exact for |k| below 2^11 (fdlibm e_log.c `ln2_hi`, `ln2_lo`)
comptime _LN2_TOP = UInt64(0x3FE62E42FEE00000)    # 6.93147180369123816490e-01
comptime _LN2_LOW = UInt64(0x3DEA39EF35793C76)    # 1.90821492927058770002e-10
#: 2 / 3, 2 / 5, .., 2 / 25: the series' coefficients after its first term, the words of the quotients written to twenty
#: digits (a quotient by an odd number up to 25 is at least a fiftieth of a last place from the middle of two words, so the
#: twenty digits round as the quotient does; checks/native_tests/law_round_trips.mojo divides each again and compares)
comptime _A3 = bitcast[DType.uint64](Float64(0.66666666666666666667))
comptime _A5 = bitcast[DType.uint64](Float64(0.4))
comptime _A7 = bitcast[DType.uint64](Float64(0.28571428571428571429))
comptime _A9 = bitcast[DType.uint64](Float64(0.22222222222222222222))
comptime _A11 = bitcast[DType.uint64](Float64(0.18181818181818181818))
comptime _A13 = bitcast[DType.uint64](Float64(0.15384615384615384615))
comptime _A15 = bitcast[DType.uint64](Float64(0.13333333333333333333))
comptime _A17 = bitcast[DType.uint64](Float64(0.11764705882352941176))
comptime _A19 = bitcast[DType.uint64](Float64(0.10526315789473684211))
comptime _A21 = bitcast[DType.uint64](Float64(0.095238095238095238095))
comptime _A23 = bitcast[DType.uint64](Float64(0.086956521739130434783))
comptime _A25 = bitcast[DType.uint64](Float64(0.08))


@always_inline
def pair_log_coefficient(i: Int) -> D64:
    """The i-th coefficient of `pair_log`'s series after its first term, 2 / (2 i + 3) for i = 0 .. 11: for the check that divides
    each again (no product code reads this)."""
    if i == 0:
        return _A3
    if i == 1:
        return _A5
    if i == 2:
        return _A7
    if i == 3:
        return _A9
    if i == 4:
        return _A11
    if i == 5:
        return _A13
    if i == 6:
        return _A15
    if i == 7:
        return _A17
    if i == 8:
        return _A19
    if i == 9:
        return _A21
    if i == 10:
        return _A23
    return _A25


@always_inline
def pair_sum(a: D64, b: D64, mut low: D64) -> D64:
    """a + b rounded, and into `low` what that word lacks of a + b, exactly (any finite a and b whose sum does not overflow)."""
    var s = dadd(a, b)
    var bb = dsub(s, a)
    low = dadd(dsub(a, dsub(s, bb)), dsub(b, bb))
    return s


@always_inline
def pair_sum_ordered(a: D64, b: D64, mut low: D64) -> D64:
    """`pair_sum` in three sums, for a whose exponent is not below b's, or a = 0."""
    var s = dadd(a, b)
    low = dsub(b, dsub(s, a))
    return s


@always_inline
def _pinned(a: D64, b: D64) -> D64:
    """a b rounded, never contracted into a sum, in a `fast` build too (the module note)."""
    comptime if is_apple_gpu():
        return dmul(a, b)  # (integer arithmetic: nothing to contract)
    else:
        return dw(pinned_mul_f64(dv(a), dv(b)))


@always_inline
def pair_product(a: D64, b: D64, mut low: D64) -> D64:
    """a b rounded, and into `low` what that word lacks of a b, exactly (no underflow: |a b| above 2^-969, or 0)."""
    var p = _pinned(a, b)
    low = dfma(a, b, dneg(p))
    return p


@always_inline
def pair_log_split(x: D64, mut m: D64) -> Int:
    """k, and into `m` the float64 in [sqrt(1/2), sqrt 2) with x = 2^k m, exactly, 0 < x finite (the module note)."""
    var bits = x
    var k = 0
    if (bits >> 52) == UInt64(0):  # a subnormal number: 54 octaves up, exactly
        bits = dmul(x, _TWO54)
        k = -54
    k += Int(bits >> 52) - 1023
    m = (bits & _FRAC) | _ONE_BITS  # in [1, 2)
    if m > _ROOT_TWO:  # (positive words are in the order of their numbers)
        m -= _HIDDEN   # halved, exactly: in [sqrt(1/2), 1)
        k += 1
    return k


@always_inline
def pair_log_core(k: Int, off: D64, off_low: D64, less: Bool, mut low: D64) -> D64:
    """k log 2 + log(1 + off + off_low) in two words, off in [-3/10, sqrt 2 - 1) and off_low a last place of it or less; or for `less`
    (k is not read) log(1 + off + off_low) - (off + off_low), which is -off^2 / 2 + .., with its own digits however small off is: with
    s = off / (2 + off) it is 2 s - off + R = R - off s, no difference of near numbers. (A large shape times it is the whole
    logarithm of a tail beside the mean: from log(1 + off), whose two words hold 2^-104 of off, nothing of it is left at off = 2^-60.)
    Its error is R's: 1.5 u |off| of it, u = 2^-53."""
    var den_low = D64_ZERO
    var den = pair_sum_ordered(D64_TWO, off, den_low)  # (2's exponent is not below off's)
    var s = ddiv(off, den)
    # the quotient's remainder off - s den is a float64 (a correctly rounded quotient's is), so the fused step forms it whole
    var s_low = ddiv(dsub(dadd(dfma(dneg(s), den, off), off_low), dmul(s, dadd(den_low, off_low))), den)
    var z = dmul(s, s)
    var rest = dmul(dmul(s, z), d_horner[12, False](z, _A25, _A23, _A21, _A19, _A17, _A15, _A13, _A11, _A9, _A7, _A5, _A3))
    var top: D64
    var under: D64
    if less:
        var cross_low = D64_ZERO
        top = dneg(pair_product(off, s, cross_low))
        under = dsub(rest, dadd(cross_low, dadd(dmul(off, s_low), dmul(off_low, s))))
    else:
        var kf = dfrom_int(k)
        var head = dmul(kf, _LN2_TOP)             # exact: 32 bits by at most 11
        var twice = dadd(s, s)
        var top_low = D64_ZERO
        top = pair_sum_ordered(head, twice, top_low)  # ordered: |head| is 0 or at least 0.69, |twice| at most 0.36
        under = dadd(dadd(top_low, dmul(kf, _LN2_LOW)), dadd(dadd(s_low, s_low), rest))
    return pair_sum_ordered(top, under, low)  # (|under| is below |top|: R is at most a tenth of it)


@always_inline
def pair_log(x: D64, mut low: D64) -> D64:
    """log x in two words, 0 < x finite (the module note, its error and what an argument outside that gives)."""
    var m = D64_ONE
    var k = pair_log_split(x, m)
    return pair_log_core(k, dsub(m, D64_ONE), D64_ZERO, False, low)
