# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DOUBLE-LENGTH WORDS (lane w982, 2026-12-28): a number carried as two binary64 words, top + low, the low one what the top one
lacks, over `core/d64_words.mojo`'s operations; one spelling for the host loop and every GPU kernel.

WHY. A far tail of the gamma and beta laws is the exponential of a logarithm (core/tails_d64.mojo: a log x - x - log Gamma(a),
a log x + b log y - log B(a, b)). One float64 word of a logarithm of -690 is 1.1e-13 from the next, so a tail of 1e-300 formed
from it held 2^-52 |log q| of itself, 1.5e-13, whatever the series or the fraction beside it held. Carried in two words the
logarithm's leading term holds its digits, and the exponential is taken once of the top word with the low one given back.

  pair_sum(a, b)           a + b in two words, any a and b (Knuth, TAOCP vol. 2, 4.2.2 Theorem B; Moller 1965): six sums
  pair_sum_ordered(a, b)   the same in three sums where a's exponent is not below b's, or a is 0 (Dekker 1971, `fast two-sum`)
  pair_product(a, b)       a b in two words: the rounded product and, by one fused multiply-add, what it lacks (exact)
  pair_log(x)              log x in two words, 0 < x finite: about 1e-18 of absolute error, and for x next to 1 some 3e-16 of the
                           cube of x - 1 over twelve
  pair_log_of(h, l)        log(h + l), l a last place of h: `pair_log(h)` and l / h

THE LOGARITHM. x = 2^k m with m in [sqrt(1/2), sqrt 2); log m = 2 atanh(s) = 2 s + 2 s^3 / 3 + 2 s^5 / 5 + .., s = (m - 1) /
(m + 1) (NIST DLMF 4.6.4 at z = s, doubled). m - 1 is exact (Sterbenz), 1 + m is two words (the ordered sum), and their quotient
is formed in two words (the quotient and, from its exact remainder, the next one); 2 s is then exact in two words, and the rest
of the series, at most 3.4e-3, is one Horner chain of one-word operations (twelve coefficients: |s| <= 0.1716, s^2 <= 0.0295,
0.0295^12 is 4e-19 of the first). k log 2 is k times log 2's leading 32 bits, exact, and k times the rest of it (the two words
of fdlibm's e_log.c, `ln2_hi` and `ln2_lo`).

Every result is the sum of its two words; the low one is not always below the top one's last place (a caller adds low words
together and joins them once). IEEE-754 fixes each operation, so the same two words on every column. A `fast` build may fuse a
product into a neighbouring sum (`dmul`'s row): each identity here holds with it fused or not, since a fused product is the
exact product rounded once where the unfused one is rounded twice, and no step takes a rounding error of a product it did not
name through `dfma`.

No module state. Nothing here allocates, launches or reads Python."""
from std.memory import bitcast
from core.d64_math import d_horner
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, dfma, dfrom_int, dmul, dneg, dsub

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
def pair_product(a: D64, b: D64, mut low: D64) -> D64:
    """a b rounded, and into `low` what that word lacks of a b, exactly (no underflow)."""
    var p = dmul(a, b)
    low = dfma(a, b, dneg(p))
    return p


@always_inline
def pair_log(x: D64, mut low: D64) -> D64:
    """log x in two words, 0 < x finite (the module note); not for 0, a negative number, an infinity or a NaN, whose words a
    caller keeps out."""
    var bits = x
    var k = 0
    if (bits >> 52) == UInt64(0):  # a subnormal number: 54 octaves up, exactly
        bits = dmul(x, _TWO54)
        k = -54
    k += Int(bits >> 52) - 1023
    var m = (bits & _FRAC) | _ONE_BITS  # in [1, 2)
    if m > _ROOT_TWO:  # (positive words are in the order of their numbers)
        m -= _HIDDEN   # halved, exactly: in [sqrt(1/2), 1)
        k += 1
    var num = dsub(m, D64_ONE)                # exact
    var den = dadd(D64_ONE, m)                # 1 + m in two words (1's exponent is not below m's)
    var den_low = dsub(m, dsub(den, D64_ONE))
    var s = ddiv(num, den)
    # the quotient's remainder num - s den is a float64 (a correctly rounded quotient's is), so the fused step forms it whole
    var s_low = ddiv(dsub(dfma(dneg(s), den, num), dmul(s, den_low)), den)
    var z = dmul(s, s)
    var rest = dmul(dmul(s, z), d_horner[12, False](z, _A25, _A23, _A21, _A19, _A17, _A15, _A13, _A11, _A9, _A7, _A5, _A3))
    var kf = dfrom_int(k)
    var head = dmul(kf, _LN2_TOP)             # exact: 32 bits by at most 11
    var twice = dadd(s, s)
    var top = dadd(head, twice)               # ordered: |head| is 0 or at least 0.69, |twice| at most 0.35
    var top_low = dsub(twice, dsub(top, head))
    var under = dadd(dadd(top_low, dmul(kf, _LN2_LOW)), dadd(dadd(s_low, s_low), rest))
    var joined = dadd(top, under)
    low = dsub(under, dsub(joined, top))
    return joined


@always_inline
def pair_log_of(h: D64, l: D64, mut low: D64) -> D64:
    """log(h + l) in two words, h > 0 finite and |l| a last place of h or less: log h + l / h (the next term is l^2 / (2 h^2),
    below 2^-106)."""
    var top = pair_log(h, low)
    low = dadd(low, ddiv(l, h))
    return top
