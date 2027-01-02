# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NUMBER WITH DERIVATIVES (lane S15): a formula written once over `Dual[W]` is its value at W = 0 and its value and W partial derivatives
above it, so the transpose of a flux, a limiter or a collision reads the very formula that the step does. A leaf: arithmetic alone.

The arithmetic is core/pinned_scalar.mojo's, the same words on every column. At W = 0 no derivative is computed. At a kink (the larger of two equal
numbers, a limiter at an extreme) the derivative is the one of the branch taken. CARE: W is a handful, its loops are unrolled. State: none."""
from core.pinned_scalar import pk_a, pk_fma, pk_m, pk_q, pk_s, pk_sqrt


struct Dual[W: Int](ImplicitlyCopyable, Movable):
    var v: Float32
    var d: SIMD[DType.float32, 8]  # the first W lanes, at most 8

    @always_inline
    def __init__(out self, v: Float32):
        """A constant."""
        self.v = v
        self.d = SIMD[DType.float32, 8](0.0)

    @always_inline
    def seeded(self, lane: Int, slope: Float32) -> Self:
        """The same number, whose derivative `lane` is `slope`; a lane out of 0 .. W - 1 seeds none."""
        var made = self
        comptime for k in range(Self.W):
            if k == lane:
                made.d[k] = slope
        return made

    @always_inline
    def plus(self, o: Self) -> Self:
        var made = Self(pk_a(self.v, o.v))
        comptime for k in range(Self.W):
            made.d[k] = pk_a(self.d[k], o.d[k])
        return made

    @always_inline
    def less(self, o: Self) -> Self:
        var made = Self(pk_s(self.v, o.v))
        comptime for k in range(Self.W):
            made.d[k] = pk_s(self.d[k], o.d[k])
        return made

    @always_inline
    def times(self, o: Self) -> Self:
        var made = Self(pk_m(self.v, o.v))
        comptime for k in range(Self.W):
            made.d[k] = pk_fma(self.v, o.d[k], pk_m(o.v, self.d[k]))
        return made

    @always_inline
    def over(self, o: Self) -> Self:
        var made = Self(pk_q(self.v, o.v))
        comptime for k in range(Self.W):
            made.d[k] = pk_q(pk_fma(-made.v, o.d[k], self.d[k]), o.v)
        return made

    @always_inline
    def scaled(self, x: Float32) -> Self:
        var made = Self(pk_m(x, self.v))
        comptime for k in range(Self.W):
            made.d[k] = pk_m(x, self.d[k])
        return made

    @always_inline
    def shifted(self, x: Float32) -> Self:
        var made = self
        made.v = pk_a(self.v, x)
        return made

    @always_inline
    def root(self) -> Self:
        """The square root of a number >= 0; at 0 the derivative is given as 0."""
        var made = Self(pk_sqrt(self.v))
        comptime for k in range(Self.W):
            made.d[k] = pk_q(pk_m(Float32(0.5), self.d[k]), made.v) if made.v > Float32(0) else Float32(0)
        return made

    @always_inline
    def size(self) -> Self:
        return self if self.v >= Float32(0) else self.scaled(Float32(-1))

    @always_inline
    def larger(self, o: Self) -> Self:
        return self if self.v >= o.v else o

    @always_inline
    def smaller(self, o: Self) -> Self:
        return self if self.v <= o.v else o
