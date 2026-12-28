# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survival family's binary64 words: its spelling of core/d64_words.mojo, the tree's ONE software double.

The Cox model and the survival metrics are float64 on the host column (their Newton steps, standard errors and
p-values are compared against lifelines and scikit-survival, which are float64). The device route must give the
host's words in `identical`, and the Apple GPU has no float64 unit, so every body of the family that runs on both
columns is written once over UInt64 words holding binary64 bit patterns.

Until 2026-12-02 (lane one-body) this file carried its own copy of that arithmetic beside core/d64_words.mojo: the
same IEEE words by the same construction (double unit on the host, NVIDIA and AMD with pinned products and the
device exp / log; SoftFloat on Apple). Every operation below now forwards to the one in core/d64_words.mojo
(`@always_inline`, so the forward costs nothing). The family keeps its names (`wadd`, `wmul`, ...) and the pointer
and search helpers that are its own. Bits do not change in `identical`; NaN operands of `wle` / `weq` now compare
false (core/d64_words.mojo's rule; the family's words are never NaN where it compares).
"""
from core.d64_words import (
    D64_ZERO,
    D64_HALF,
    D64_ONE,
    D64_TWO,
    D64_INF,
    D64_SIGN,
    dw,
    dv,
    dadd,
    dsub,
    dmul,
    ddiv,
    dneg,
    dexp,
    dlog,
    dpow,
    dsqrt,
    dlt,
    dle,
    deq,
    dfrom_int,
)

comptime WP64 = MutPointer[UInt64, MutAnyOrigin]
comptime IP32 = MutPointer[Int32, MutAnyOrigin]
comptime BP8 = MutPointer[Int8, MutAnyOrigin]

#: binary64 constants as words
comptime W_ZERO = D64_ZERO
comptime W_HALF = D64_HALF
comptime W_ONE = D64_ONE
comptime W_TWO = D64_TWO
comptime W_SIGN = D64_SIGN
comptime W_INF = D64_INF


@always_inline
def f2w(x: Float64) -> UInt64:
    """The word of a float64 (host and NVIDIA / AMD code only)."""
    return dw(x)


@always_inline
def w2f(x: UInt64) -> Float64:
    """The float64 of a word (host and NVIDIA / AMD code only)."""
    return dv(x)


@always_inline
def wp(addr: Int) -> WP64:
    """A word pointer at a host or device address (a float64 buffer read as its words)."""
    return MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def ip(addr: Int) -> IP32:
    return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


# A host list's own storage, for the bodies that both columns run and for the parallel loops: the one place each form of
# address is taken. The pointer does not keep the list: name the list again after the last use through it
# (tools/pointer_lifetime_lint.py, ADDRESS_HELPERS).


@always_inline
def words_of(values: List[Float64]) -> WP64:
    """A float64 list as its words."""
    return wp(Int(values.unsafe_ptr()))


@always_inline
def ids_of(values: List[Int32]) -> IP32:
    return ip(Int(values.unsafe_ptr()))


@always_inline
def floats_of(values: List[Float64]) -> MutPointer[Float64, MutUntrackedOrigin]:
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr()))


@always_inline
def places_of(values: List[Int]) -> MutPointer[Int, MutUntrackedOrigin]:
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr()))


@always_inline
def bp(addr: Int) -> BP8:
    return MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def wadd(a: UInt64, b: UInt64) -> UInt64:
    return dadd(a, b)


@always_inline
def wsub(a: UInt64, b: UInt64) -> UInt64:
    return dsub(a, b)


@always_inline
def wmul(a: UInt64, b: UInt64) -> UInt64:
    return dmul(a, b)


@always_inline
def wdiv(a: UInt64, b: UInt64) -> UInt64:
    return ddiv(a, b)


@always_inline
def wneg(a: UInt64) -> UInt64:
    """-a (the sign bit; exact on every column)."""
    return dneg(a)


@always_inline
def wexp(a: UInt64) -> UInt64:
    return dexp(a)


@always_inline
def wlog(a: UInt64) -> UInt64:
    return dlog(a)


@always_inline
def wpow(a: UInt64, p: UInt64) -> UInt64:
    """a^p (the Fleming-Harrington weights of the log-rank test)."""
    return dpow(a, p)


@always_inline
def wsqrt(a: UInt64) -> UInt64:
    return dsqrt(a)


@always_inline
def wlt(a: UInt64, b: UInt64) -> Bool:
    """a < b (+0 == -0; false for a NaN)."""
    return dlt(a, b)


@always_inline
def wle(a: UInt64, b: UInt64) -> Bool:
    return dle(a, b)


@always_inline
def wgt(a: UInt64, b: UInt64) -> Bool:
    return dlt(b, a)


@always_inline
def weq(a: UInt64, b: UInt64) -> Bool:
    """a == b (+0 == -0; false for a NaN)."""
    return deq(a, b)


@always_inline
def wint(i: Int) -> UInt64:
    """The word of an integer count (exact below 2^53)."""
    return dfrom_int(i)


@always_inline
def w_last_at_or_before(times: WP64, count: Int, t: UInt64) -> Int:
    """The largest index j with times[j] <= t over ascending word `times`, or -1 when t is before the first
    (survival/common.mojo `last_at_or_before` over words)."""
    var lo = 0
    var hi = count
    while lo < hi:  # small-loop(log2 count: a binary search)
        var mid = (lo + hi) // 2
        if wle(times[unsafe_offset=mid], t):
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


@always_inline
def w_between(times: WP64, curve: WP64, count: Int, at: Int, x: UInt64) -> UInt64:
    """A fitted curve at x >= times[at] (`at` from `w_last_at_or_before`), linear between the two times around x and
    the last value past the last (KaplanMeierFitter's and AalenJohansenFitter's interpolate=True)."""
    var value = curve[unsafe_offset=at]
    if at + 1 < count and wgt(x, times[unsafe_offset=at]):
        var span = wsub(times[unsafe_offset=at + 1], times[unsafe_offset=at])
        var frac = wdiv(wsub(x, times[unsafe_offset=at]), span)
        value = wadd(value, wmul(frac, wsub(curve[unsafe_offset=at + 1], value)))
    return value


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
