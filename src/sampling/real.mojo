# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A NUMBER OF A SAMPLER'S SETUP: a float64 word whose operators are core/d64_words.mojo's, one rounding each and never a fused
multiply-add, so the tables a setup makes are the same words on every host. Host code only; the kernels take the words themselves.
A leaf; no state."""
from core.d64_words import (
    D64, D64_INF, dabs, dadd, ddiv, deq, dfrom_int, dle, dlt, dmul, dneg, dsqrt, dsub, dv, dw,
)


struct Real(ImplicitlyCopyable, Movable):
    var w: D64

    @always_inline
    def __init__(out self, w: D64):
        self.w = w

    @always_inline
    def __add__(self, o: Real) -> Real:
        return Real(dadd(self.w, o.w))

    @always_inline
    def __sub__(self, o: Real) -> Real:
        return Real(dsub(self.w, o.w))

    @always_inline
    def __mul__(self, o: Real) -> Real:
        return Real(dmul(self.w, o.w))

    @always_inline
    def __truediv__(self, o: Real) -> Real:
        return Real(ddiv(self.w, o.w))

    @always_inline
    def __neg__(self) -> Real:
        return Real(dneg(self.w))

    @always_inline
    def __lt__(self, o: Real) -> Bool:
        return dlt(self.w, o.w)

    @always_inline
    def __le__(self, o: Real) -> Bool:
        return dle(self.w, o.w)

    @always_inline
    def __gt__(self, o: Real) -> Bool:
        return dlt(o.w, self.w)

    @always_inline
    def __ge__(self, o: Real) -> Bool:
        return dle(o.w, self.w)

    @always_inline
    def same(self, o: Real) -> Bool:
        return deq(self.w, o.w)

    @always_inline
    def finite(self) -> Bool:
        """Neither infinite nor NaN."""
        return dlt(dabs(self.w), D64_INF)

    @always_inline
    def size(self) -> Real:
        """|self|."""
        return Real(dabs(self.w))

    @always_inline
    def root(self) -> Real:
        return Real(dsqrt(self.w))

    @always_inline
    def value(self) -> Float64:
        """For a comparison with a count, or a text; never for arithmetic."""
        return dv(self.w)


@always_inline
def real(x: Float64) -> Real:
    return Real(dw(x))


@always_inline
def whole(i: Int) -> Real:
    return Real(dfrom_int(i))


@always_inline
def smaller(a: Real, b: Real) -> Real:
    return b if b < a else a


@always_inline
def larger(a: Real, b: Real) -> Real:
    return b if a < b else a
