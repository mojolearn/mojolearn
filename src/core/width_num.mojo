# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NUMBER OVER THE WORD W, WITH ITS COMPARISONS (lane S10e, 2027-01-02): W is DType.float32, or DType.uint64, a binary64 number in 64 bits. A `<`, a `==`
or a minus sign between two binary64 words held as integers compiles and is wrong; `Num` holds the word and its operators are core/width_words.mojo's, so a
body of many comparisons reads over W as it read over float32 (sampling/real.mojo does the same for a sampler's setup). For float32 each operator is that
of the two float32 numbers, and nothing else.

THE ARITHMETIC IS BY NAME. Here: x_decomp/eigh_tridiag_cells.mojo's `tf_*` over W (one operation, a float32's result flushed), for the eigenvalue and
Krylov cells. optimize/width_numbers.mojo has the same over the flushed operands that the least-squares methods take.

`@always_inline` bodies of values: no launch, no allocation, no state; a second binary that compiles this file holds nothing.

UNSAFE MEMORY OPERATIONS: `NumWords`, one pointer its caller owns; it replaces the pointers that the cells had."""
from std.memory import bitcast
from checks.numerics import identical_mul_add, identical_sqrt, ftz
from core.d64_words import dfma, dfrom_int, dmax, dmin, dmul, dsqrt, dto_int
from core.rk_tableau import rk_number
from core.width_words import uabs, ueq, uge, ugt, ule, ult, uminus, uneg, uover, upos_inf, uplus, utimes


struct Num[W: DType](ImplicitlyCopyable, Movable):
    var w: Scalar[Self.W]

    @always_inline
    @implicit
    def __init__(out self, w: Scalar[Self.W]):
        self.w = w

    @always_inline
    def __neg__(self) -> Self:
        return Self(uneg(self.w))

    @always_inline
    def __lt__(self, o: Self) -> Bool:
        return ult(self.w, o.w)

    @always_inline
    def __le__(self, o: Self) -> Bool:
        return ule(self.w, o.w)

    @always_inline
    def __gt__(self, o: Self) -> Bool:
        return ugt(self.w, o.w)

    @always_inline
    def __ge__(self, o: Self) -> Bool:
        return uge(self.w, o.w)

    @always_inline
    def __eq__(self, o: Self) -> Bool:
        return ueq(self.w, o.w)

    @always_inline
    def __ne__(self, o: Self) -> Bool:
        """True beside a NaN."""
        return not ueq(self.w, o.w)

    @always_inline
    def count(self) -> Int:
        """The whole number it holds."""
        comptime if Self.W == DType.uint64:
            return dto_int(rebind[UInt64](self.w))
        else:
            return Int(rebind[Float32](self.w))


struct Num2[W: DType](ImplicitlyCopyable, Movable):
    """Two numbers in one vector (a complex number: re, im)."""

    var v: SIMD[Self.W, 2]

    @always_inline
    def __init__(out self, a: Num[Self.W], b: Num[Self.W]):
        self.v = SIMD[Self.W, 2](a.w, b.w)

    @always_inline
    def __getitem__(self, k: Int) -> Num[Self.W]:
        return Num[Self.W](self.v[k])


struct Num4[W: DType](ImplicitlyCopyable, Movable):
    """Four numbers in one vector."""

    var v: SIMD[Self.W, 4]

    @always_inline
    def __init__(out self, a: Num[Self.W], b: Num[Self.W], c: Num[Self.W], d: Num[Self.W]):
        self.v = SIMD[Self.W, 4](a.w, b.w, c.w, d.w)

    @always_inline
    def __getitem__(self, k: Int) -> Num[Self.W]:
        return Num[Self.W](self.v[k])


struct NumWords[W: DType](ImplicitlyCopyable, Movable):
    """A block of words W, read and written as numbers. Cost: none (one pointer, no check, every method inlined)."""

    var at: MutPointer[Scalar[Self.W], MutUntrackedOrigin]

    @always_inline
    @implicit
    def __init__(out self, at: MutPointer[Scalar[Self.W], MutAnyOrigin]):
        self.at = at.unsafe_origin_cast[MutUntrackedOrigin]()

    @always_inline
    def __getitem__(self, k: Int) -> Num[Self.W]:
        return Num[Self.W](self.at[unsafe_offset=k])

    @always_inline
    def __setitem__(self, k: Int, v: Num[Self.W]):
        self.at[unsafe_offset=k] = v.w

    @always_inline
    def load(self, k: Int) -> Num[Self.W]:
        return Num[Self.W](self.at[unsafe_offset=k])

    @always_inline
    def store(self, k: Int, v: Num[Self.W]):
        self.at[unsafe_offset=k] = v.w

    @always_inline
    def words_from(self, k: Int) -> Self:
        """The same block from its word k on."""
        var rest = self
        rest.at = self.at.unsafe_offset(k)
        return rest

    @always_inline
    def raw(self) -> MutPointer[Scalar[Self.W], MutAnyOrigin]:
        """The pointer a kernel's argument is."""
        return self.at.unsafe_origin_cast[MutAnyOrigin]()


# ---------------------------------------------------------------- the numbers a body writes


@always_inline
def nint[W: DType](i: Int) -> Num[W]:
    """A whole number: a count, a code, a flag."""
    comptime if W == DType.uint64:
        return Num[W](rebind[Scalar[W]](dfrom_int(i)))
    else:
        return Num[W](rebind[Scalar[W]](Float32(i)))


@always_inline
def nfix[W: DType, X: Float64]() -> Num[W]:
    """The number X, rounded to the word when it is compiled."""
    return Num[W](rk_number[W, X]())


@always_inline
def ninf[W: DType]() -> Num[W]:
    return Num[W](upos_inf[W]())


@always_inline
def neps[W: DType]() -> Num[W]:
    """The word's epsilon: 2^-23 or 2^-52."""
    comptime if W == DType.uint64:
        return nfix[W, 2.220446049250313e-16]()
    else:
        return nfix[W, 1.1920928955078125e-07]()


@always_inline
def nhuge[W: DType]() -> Num[W]:
    """The word's largest finite number."""
    comptime if W == DType.uint64:
        return Num[W](rebind[Scalar[W]](UInt64(0x7FEFFFFFFFFFFFFF)))
    else:
        return Num[W](rebind[Scalar[W]](bitcast[DType.float32](UInt32(0x7F7FFFFF))))


# ---------------------------------------------------------------- without rounding


@always_inline
def nabs[W: DType](a: Num[W]) -> Num[W]:
    return Num[W](uabs(a.w))


@always_inline
def nlarger[W: DType](a: Num[W], b: Num[W]) -> Num[W]:
    """float32: the language's own `max` of the two; binary64: core/d64_words.mojo `dmax`."""
    comptime if W == DType.uint64:
        return Num[W](rebind[Scalar[W]](dmax(rebind[UInt64](a.w), rebind[UInt64](b.w))))
    else:
        return Num[W](rebind[Scalar[W]](max(rebind[Float32](a.w), rebind[Float32](b.w))))


@always_inline
def nsmaller[W: DType](a: Num[W], b: Num[W]) -> Num[W]:
    comptime if W == DType.uint64:
        return Num[W](rebind[Scalar[W]](dmin(rebind[UInt64](a.w), rebind[UInt64](b.w))))
    else:
        return Num[W](rebind[Scalar[W]](min(rebind[Float32](a.w), rebind[Float32](b.w))))


@always_inline
def nflush[W: DType](a: Num[W]) -> Num[W]:
    """A float32 that is subnormal as a zero; a binary64 as it is."""
    comptime if W == DType.uint64:
        return a
    else:
        return Num[W](rebind[Scalar[W]](ftz(rebind[Float32](a.w))))


# ---------------------------------------------------------------- one operation, a float32's result flushed (`tf_*`)


@always_inline
def tn_add[W: DType](a: Num[W], b: Num[W]) -> Num[W]:
    return Num[W](uplus(a.w, b.w))


@always_inline
def tn_sub[W: DType](a: Num[W], b: Num[W]) -> Num[W]:
    return Num[W](uminus(a.w, b.w))


@always_inline
def tn_mul[W: DType](a: Num[W], b: Num[W]) -> Num[W]:
    return Num[W](utimes(a.w, b.w))


@always_inline
def tn_div[W: DType](a: Num[W], b: Num[W]) -> Num[W]:
    return Num[W](uover(a.w, b.w))


@always_inline
def tn_fma[W: DType](a: Num[W], b: Num[W], c: Num[W]) -> Num[W]:
    """a b + c, one rounding."""
    comptime if W == DType.uint64:
        return Num[W](rebind[Scalar[W]](dfma(rebind[UInt64](a.w), rebind[UInt64](b.w), rebind[UInt64](c.w))))
    else:
        return Num[W](rebind[Scalar[W]](ftz(identical_mul_add(rebind[Float32](a.w), rebind[Float32](b.w), rebind[Float32](c.w)))))


@always_inline
def tn_sqrt[W: DType](a: Num[W]) -> Num[W]:
    comptime if W == DType.uint64:
        return Num[W](rebind[Scalar[W]](dsqrt(rebind[UInt64](a.w))))
    else:
        return Num[W](rebind[Scalar[W]](ftz(identical_sqrt(rebind[Float32](a.w)))))


# ---------------------------------------------------------------- powers of two
# (the float32 two were x_decomp/eigh_tridiag_cells.mojo's, which still hands them on by name; lane w1479)


@always_inline
def tf_ldexp(x: Float32, k: Int) -> Float32:
    """x 2^k through the exponent field: exact for a normal result; a signed zero where the result would be subnormal
    (the route's flush, as `tf_mul` by the power of two gives); an infinity past the largest float32. Zero, an
    infinity and NaN are returned as they are (the inputs are flushed before, so a zero exponent field is a zero)."""
    var bits = bitcast[DType.uint32](x)
    var ex = Int((bits >> 23) & UInt32(0xFF))
    if ex == 0:
        return ftz(x)
    if ex == 255:
        return x
    var e2 = ex + k
    var sign = bits & UInt32(0x80000000)
    if e2 <= 0:
        return bitcast[DType.float32](sign)
    if e2 >= 255:
        return bitcast[DType.float32](sign | UInt32(0x7F800000))
    return bitcast[DType.float32]((bits & UInt32(0x807FFFFF)) | (UInt32(e2) << 23))


@always_inline
def td_pow2_exponent(m: Float32) -> Int:
    """k with m 2^k in [1, 2) for a positive normal m (so `td_scale_kern` of the scaled T answers 1: the scale the
    items would take, applied before them, exactly; any finite T is then in their range); 0 for m == 0."""
    if not (m > Float32(0.0)):
        return 0
    var ex = Int((bitcast[DType.uint32](m) >> 23) & UInt32(0xFF))
    return 127 - ex


@always_inline
def _lifted(x: UInt64) -> UInt64:
    """A subnormal binary64 times 2^54 (exact, and normal unless x is 0)."""
    return dmul(x, UInt64(0x4350000000000000))


@always_inline
def d64_ldexp(x: UInt64, k: Int) -> UInt64:
    """`tf_ldexp` of a binary64: x 2^k, exact for a normal result, a signed zero below the normal numbers, an infinity
    past the largest. A zero, an infinity and a NaN are returned as they are."""
    var bits = x
    var by = k
    if Int((bits >> 52) & UInt64(0x7FF)) == 0:
        bits = _lifted(x)
        by = k - 54
    var ex = Int((bits >> 52) & UInt64(0x7FF))
    if ex == 0 or ex == 2047:
        return x
    var e2 = ex + by
    var sign = bits & UInt64(0x8000000000000000)
    if e2 <= 0:
        return sign
    if e2 >= 2047:
        return sign | UInt64(0x7FF0000000000000)
    return (bits & UInt64(0x800FFFFFFFFFFFFF)) | (UInt64(e2) << 52)


@always_inline
def d64_pow2_exponent(m: UInt64) -> Int:
    """`td_pow2_exponent` of a binary64: k with m 2^k in [1, 2) for m > 0; 0 for m == 0."""
    if not ugt[DType.uint64](m, UInt64(0)):
        return 0
    var ex = Int((m >> 52) & UInt64(0x7FF))
    if ex == 0:
        return 1023 + 54 - Int((_lifted(m) >> 52) & UInt64(0x7FF))
    return 1023 - ex
