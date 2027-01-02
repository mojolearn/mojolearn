# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARITHMETIC OF THE LEAST-SQUARES METHODS OVER THE NUMBERS OF core/width_num.mojo (lane S10e, 2027-01-02): optimize/lsq_drive_cells.mojo,
lsq_steps.mojo, lsq_region.mojo, lsq_lsmr_body.mojo and lsq_products.mojo are some hundred comparisons and call these by the names their float32 statements
had. The operations are pkpd/width_steps.mojo's, which flush a float32's operands and result: checks/numerics.mojo's `_nd_*`, word for word.

`@always_inline` bodies of values: no launch, no allocation, no state; a second binary that compiles this file holds nothing."""
from std.memory import bitcast
from core.width_num import Num, NumWords, nint
from optimize.width_vectors import wdot, wnorm_inf
from pkpd.width_steps import oa, om, oq, os, osqrt


@always_inline
def nadd[W: DType](a: Num[W], b: Num[W]) -> Num[W]:
    return Num[W](oa(a.w, b.w))


@always_inline
def nsub[W: DType](a: Num[W], b: Num[W]) -> Num[W]:
    return Num[W](os(a.w, b.w))


@always_inline
def nmul[W: DType](a: Num[W], b: Num[W]) -> Num[W]:
    return Num[W](om(a.w, b.w))


@always_inline
def ndiv[W: DType](a: Num[W], b: Num[W]) -> Num[W]:
    return Num[W](oq(a.w, b.w))


@always_inline
def nsqrt[W: DType](a: Num[W]) -> Num[W]:
    return Num[W](osqrt(a.w))


@always_inline
def nmax[W: DType](a: Num[W], b: Num[W]) -> Num[W]:
    """optimize/linalg_body.mojo `opt_max`: a tie keeps `a`, a NaN in `b` is not taken."""
    return b if b > a else a


@always_inline
def nmin[W: DType](a: Num[W], b: Num[W]) -> Num[W]:
    return b if b < a else a


@always_inline
def ndot[W: DType](a: NumWords[W], b: NumWords[W], n: Int) -> Num[W]:
    """sum_i a_i b_i, ascending."""
    return Num[W](wdot(a.raw(), b.raw(), n))


@always_inline
def nnorm_inf[W: DType](v: NumWords[W], n: Int) -> Num[W]:
    """The largest |v_i|; NaN when any word is a NaN."""
    return Num[W](wnorm_inf(v.raw(), n))


@always_inline
def nnext[W: DType](x: Num[W], up: Bool) -> Num[W]:
    """The neighbouring number of a finite x, upward or downward (numpy's nextafter; from 0 the word's smallest normal number: a smaller float32 is
    flushed, and a smaller binary64 is no distance from a bound that a method could use)."""
    comptime if W == DType.uint64:
        if x == nint[W](0):
            return Num[W](rebind[Scalar[W]](UInt64(0x0010000000000000) if up else UInt64(0x8010000000000000)))
        var bits = rebind[UInt64](x.w)
        var away = (x > nint[W](0)) == up
        return Num[W](rebind[Scalar[W]](bits + UInt64(1) if away else bits - UInt64(1)))
    else:
        var v = rebind[Float32](x.w)
        if v == Float32(0):
            return Num[W](rebind[Scalar[W]](Float32(1.1754943508222875e-38) if up else Float32(-1.1754943508222875e-38)))
        var bits = bitcast[DType.uint32](v)
        var away = (v > Float32(0)) == up
        return Num[W](rebind[Scalar[W]](bitcast[DType.float32](bits + UInt32(1) if away else bits - UInt32(1))))
