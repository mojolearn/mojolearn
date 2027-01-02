# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SMALL VECTORS OF A SOLVE OVER THE WORD W (lane S10e, 2027-01-02): what optimize/linalg_body.mojo's `opt_*` are, written once for float32 and for
a binary64 in 64 bits (core/width_words.mojo). That file's float32 names call these; least squares (optimize/lsq_*.mojo) is written over them.

The scalar operations are pkpd/width_steps.mojo's (`oa`, `os`, `om`, `oq`, `osqrt`), which for float32 are the seams `_nd_add` .. `_nd_div` and
`opt_sqrt` statement for statement: both flush their operands and their result. A comparison is a function of core/width_words.mojo, never an operator:
words of binary64 are not compared as integers.

`@always_inline` bodies of values: no launch, no allocation, no state; a second binary that compiles this file holds nothing."""
from cholesky.trsm_cell import trsm_pivot, trsm_pivot_d64, trsm_term, trsm_term_d64
from core.pinned_scalar import pk_is_nan
from core.width_words import uabs, ueq, ugt, uisnan, ult, unan, unum
from pkpd.width_steps import WPtr, oa, om


# ---------------------------------------------------------------- numbers


@always_inline
def wzero[W: DType]() -> Scalar[W]:
    return unum[W, Float32(0)]()


@always_inline
def wone[W: DType]() -> Scalar[W]:
    return unum[W, Float32(1)]()


@always_inline
def is_zero[W: DType](x: Scalar[W]) -> Bool:
    """x == 0 (either zero; false for a NaN)."""
    return ueq(x, wzero[W]())


@always_inline
def is_pos[W: DType](x: Scalar[W]) -> Bool:
    """x > 0."""
    return ugt(x, wzero[W]())


@always_inline
def is_neg[W: DType](x: Scalar[W]) -> Bool:
    """x < 0."""
    return ult(x, wzero[W]())


@always_inline
def wflag[W: DType](v: Bool) -> Scalar[W]:
    """1 or 0."""
    return wone[W]() if v else wzero[W]()


@always_inline
def wbytes[W: DType]() -> Int:
    """The bytes of a word."""
    comptime if W == DType.uint64:
        return 8
    else:
        return 4


@always_inline
def word_at[W: DType](address: Int) -> WPtr[W]:
    """The words at the address of a list its owner keeps for the whole solve."""
    return WPtr[W](unsafe_from_address=address)


# ---------------------------------------------------------------- two words


@always_inline
def wmax[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    """The larger of two words; a tie keeps `a` (the same word either way); a NaN in `b` is not taken."""
    return b if ugt(b, a) else a


@always_inline
def wmin[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    return b if ult(b, a) else a


@always_inline
def wisnan[W: DType](x: Scalar[W]) -> Bool:
    """Whether x is a NaN, by its bits: a float32's comparison could be compiled away under fast math."""
    comptime if W == DType.uint64:
        return uisnan(x)
    else:
        return pk_is_nan(rebind[Float32](x))


@always_inline
def wterm[W: DType](l: Scalar[W], x: Scalar[W], acc: Scalar[W]) -> Scalar[W]:
    """acc - l x in one rounding, a substitution's step (cholesky/trsm_cell.mojo's cell of the word)."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](trsm_term_d64(rebind[UInt64](l), rebind[UInt64](x), rebind[UInt64](acc)))
    else:
        return rebind[Scalar[W]](trsm_term(rebind[Float32](l), rebind[Float32](x), rebind[Float32](acc)))


@always_inline
def wpivot[W: DType](acc: Scalar[W], d: Scalar[W]) -> Scalar[W]:
    """acc / d, a substitution's pivot."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](trsm_pivot_d64(rebind[UInt64](acc), rebind[UInt64](d)))
    else:
        return rebind[Scalar[W]](trsm_pivot(rebind[Float32](acc), rebind[Float32](d)))


# ---------------------------------------------------------------- vectors


@always_inline
def wnorm_inf[W: DType, //](v: WPtr[W], n: Int) -> Scalar[W]:
    """max |v_i| over n words; NaN when any word is a NaN (optimize/linalg_body.mojo's max-norm rule)."""
    var r = wzero[W]()
    for i in range(n):  # small-loop(over the words of one small vector)
        var a = uabs(v[unsafe_offset=i])
        if wisnan(a):
            return unan[W]()
        if ugt(a, r):
            r = a
    return r


@always_inline
def wdot[W: DType, //](a: WPtr[W], b: WPtr[W], n: Int) -> Scalar[W]:
    """sum_i a_i b_i, ascending."""
    var acc = wzero[W]()
    for i in range(n):  # small-loop(over the words of one small vector)
        acc = oa(acc, om(a[unsafe_offset=i], b[unsafe_offset=i]))
    return acc
