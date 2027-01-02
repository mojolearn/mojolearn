# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NUMBER WITH DERIVATIVES (lane S15): a formula written once over `Dual[W, K]` is its value at K = 0 and its value and K partial derivatives
above it, so the transpose of a flux, a limiter or a collision reads the very formula that the step does. A leaf: arithmetic alone.

The arithmetic is pkpd/width_steps.mojo's over the word W, float32 or float64 in 64 bits, the same words on every column. At K = 0 no derivative is computed. At a
kink (the larger of two equal numbers, a limiter at an extreme) the derivative is the one of the branch taken. CARE: K is a handful, its loops are unrolled.
State: none."""
from core.width_words import uge, ugt, ule, uneg, unum
from pkpd.width_steps import oa, ofma, om, oq, os, osqrt


struct Dual[W: DType, K: Int](ImplicitlyCopyable, Movable):
    var v: Scalar[Self.W]
    var d: SIMD[Self.W, 8]  # the first K lanes, at most 8

    @always_inline
    def __init__(out self, v: Scalar[Self.W]):
        """A constant."""
        self.v = v
        self.d = SIMD[Self.W, 8](unum[Self.W, 0.0]())

    @always_inline
    def seeded(self, lane: Int, slope: Scalar[Self.W]) -> Self:
        """The same number, whose derivative `lane` is `slope`; a lane out of 0 .. K - 1 seeds none."""
        var made = self
        comptime for k in range(Self.K):
            if k == lane:
                made.d[k] = slope
        return made

    @always_inline
    def plus(self, o: Self) -> Self:
        var made = Self(oa(self.v, o.v))
        comptime for k in range(Self.K):
            made.d[k] = oa(self.d[k], o.d[k])
        return made

    @always_inline
    def less(self, o: Self) -> Self:
        var made = Self(os(self.v, o.v))
        comptime for k in range(Self.K):
            made.d[k] = os(self.d[k], o.d[k])
        return made

    @always_inline
    def times(self, o: Self) -> Self:
        var made = Self(om(self.v, o.v))
        comptime for k in range(Self.K):
            made.d[k] = ofma(self.v, o.d[k], om(o.v, self.d[k]))
        return made

    @always_inline
    def over(self, o: Self) -> Self:
        var made = Self(oq(self.v, o.v))
        comptime for k in range(Self.K):
            made.d[k] = oq(ofma(uneg(made.v), o.d[k], self.d[k]), o.v)
        return made

    @always_inline
    def scaled(self, x: Scalar[Self.W]) -> Self:
        var made = Self(om(x, self.v))
        comptime for k in range(Self.K):
            made.d[k] = om(x, self.d[k])
        return made

    @always_inline
    def shifted(self, x: Scalar[Self.W]) -> Self:
        var made = self
        made.v = oa(self.v, x)
        return made

    @always_inline
    def root(self) -> Self:
        """The square root of a number >= 0; at 0 the derivative is given as 0."""
        var made = Self(osqrt(self.v))
        comptime for k in range(Self.K):
            made.d[k] = oq(om(unum[Self.W, 0.5](), self.d[k]), made.v) if ugt(made.v, unum[Self.W, 0.0]()) else unum[Self.W, 0.0]()
        return made

    @always_inline
    def size(self) -> Self:
        return self if uge(self.v, unum[Self.W, 0.0]()) else self.scaled(unum[Self.W, -1.0]())

    @always_inline
    def larger(self, o: Self) -> Self:
        return self if uge(self.v, o.v) else o

    @always_inline
    def smaller(self, o: Self) -> Self:
        return self if ule(self.v, o.v) else o
