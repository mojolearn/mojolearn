# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FOREST'S SPLIT GAINS, one body each over counts already read (lane w1078, 2026-12-28; row B39): the device's
objectives (ensemble/decisiontree/batched_levelalgo/objectives.mojo, `objectives.cuh`) and the CPU column
(ensemble/host/rf_oracle.mojo) read their own histograms, a bin's struct or a list of planes, and call these. Every
function is @always_inline and takes values only: no pointer, no launch, no state, no device import.

`W` is the weight's type: Int64 for a count, Float32 for a weighted bin. `D` is the gain's (Float32 in every forest).
DEVIATIONS 405 and 406 (objectives.mojo) say why each stored word goes through `ftz_seam`, each accumulation through
`mul_add_seam` and each logarithm through `tree_log`: nothing here contracts or flushes otherwise."""
from checks.numerics import ftz, identical_mul_add
from xtrees.common.tree_math import tree_log


@always_inline
def ftz_seam[dt: DType, //](x: Scalar[dt]) -> Scalar[dt]:
    """`numerics.ftz` for a generic-dtype seam. RF instantiates
    `dtype = float32` everywhere; any other float width passes through
    untouched (there is no float64 on the device and no ftz model
    measured for it)."""
    comptime if dt == DType.float32:
        return ftz(x.cast[DType.float32]()).cast[dt]()
    return x


@always_inline
def mul_add_seam[
    dt: DType, //
](a: Scalar[dt], b: Scalar[dt], c: Scalar[dt]) -> Scalar[dt]:
    """`numerics.identical_mul_add` for a generic-dtype seam; the naive
    chain in the same operand order for any non-float32 width."""
    comptime if dt == DType.float32:
        return identical_mul_add(
            a.cast[DType.float32](),
            b.cast[DType.float32](),
            c.cast[DType.float32](),
        ).cast[dt]()
    return a * b + c


@always_inline
def machine_epsilon[dtype: DType]() -> Scalar[dtype]:
    """`std::numeric_limits<T>::epsilon()`: 2^-(mantissa bits), IEEE-754.

    Device-legal, unlike `nextafter` -- see the note on
    `RegressionObjectiveFunction.eps_`. Every literal is an exact power of
    two, so each is exactly representable in its own type and the value is
    identical to what `nextafter(1, 2) - 1` returns on the host.
    """
    comptime if dtype == DType.float32:
        return Scalar[dtype](1.1920928955078125e-07)  # 2^-23
    elif dtype == DType.float64:
        return Scalar[dtype](2.220446049250313e-16)  # 2^-52
    elif dtype == DType.float16:
        return Scalar[dtype](0.0009765625)  # 2^-10
    else:
        comptime assert False, (
            "machine_epsilon: no mantissa width recorded for this dtype;"
            " add it rather than guessing"
        )
        return Scalar[dtype](0)


@always_inline
def dequantize_wide(raw: Int64, scale: Float32) -> Float32:
    """`dequantize` for a value that has already been SUBTRACTED at
    storage width. `Int32 - Int32` can leave the type (labels may be
    negative, so the two operands can straddle zero), hence Int64 in and
    exactly one rounding out."""
    return Float32(Int(raw)) / scale


@always_inline
def dequantize(raw: Int32, scale: Float32) -> Float32:
    """Fixed-point back to a real. The division is EXACT: `choose_scale`
    snaps the scale down to a power of two, so only the `Int32 -> Float32`
    conversion rounds, and only above 2^24."""
    return Float32(Int(raw)) / scale


@always_inline
def gain_side_empty[W: DType, //](whole: Scalar[W], left: Scalar[W], right: Scalar[W]) -> Bool:
    """No candidate here: the node or one of its sides weighs nothing. The caller answers the gain's sentinel (minus the
    largest finite word) before it reads a label."""
    return whole <= 0 or left <= 0 or right <= 0


@always_inline
def gain_inverse[W: DType, //, D: DType](weight: Scalar[W]) -> Scalar[D]:
    """1 / weight, stored through the seam."""
    return ftz_seam(Scalar[D](1.0) / weight.cast[D]())


# ---------------------------------------------------------------- the classification gains, one class a call


@always_inline
def gini_gain_class[D: DType, W: DType, //](
    before: Scalar[D], left: Scalar[W], whole: Scalar[W], inv_len: Scalar[D], inv_left: Scalar[D], inv_right: Scalar[D]
) -> Scalar[D]:
    """`objectives.cuh:60-75`: the Gini gain after one more class, `left` and `whole` its weights in the left side and in
    the node."""
    var gain = before
    var val_i = Scalar[W](0)
    var lval = ftz_seam(left.cast[D]())
    # `gain += lval * invLeft * lval * invLen`
    var l1 = ftz_seam(lval * inv_left)
    var l2 = ftz_seam(l1 * lval)
    gain = mul_add_seam(l2, inv_len, gain)
    val_i += left
    var right = whole - left
    var rval = ftz_seam(right.cast[D]())
    # `gain += rval * invRight * rval * invLen`
    var r1 = ftz_seam(rval * inv_right)
    var r2 = ftz_seam(r1 * rval)
    gain = mul_add_seam(r2, inv_len, gain)
    val_i += right
    var val = ftz_seam(val_i.cast[D]() * inv_len)
    # `gain -= val * val` -- the negation is a sign flip, exact.
    return mul_add_seam(-val, val, gain)


@always_inline
def entropy_gain_class[D: DType, W: DType, //](
    before: Scalar[D], left: Scalar[W], whole: Scalar[W], inv_len: Scalar[D], inv_left: Scalar[D], inv_right: Scalar[D]
) -> Scalar[D] where D.is_floating_point():
    """`objectives.cuh:94-115`: the entropy gain after one more class. `raft::log(DataT(2))` stays recomputed per term,
    where they compute it."""
    var gain = before
    var val_i = Scalar[W](0)
    if left != 0:
        var lval = ftz_seam(left.cast[D]())
        # `gain += log(lval * invLeft) / log(2) * lval * invLen`
        var larg = ftz_seam(lval * inv_left)
        var l1 = ftz_seam(tree_log(larg) / tree_log(Scalar[D](2)))
        var l2 = ftz_seam(l1 * lval)
        gain = mul_add_seam(l2, inv_len, gain)
    val_i += left
    var right = whole - left
    if right != 0:
        var rval = ftz_seam(right.cast[D]())
        # `gain += log(rval * invRight) / log(2) * rval * invLen`
        var rarg = ftz_seam(rval * inv_right)
        var r1 = ftz_seam(tree_log(rarg) / tree_log(Scalar[D](2)))
        var r2 = ftz_seam(r1 * rval)
        gain = mul_add_seam(r2, inv_len, gain)
    val_i += right
    if val_i != 0:
        var val = ftz_seam(val_i.cast[D]() * inv_len)
        # `gain -= val * log(val) / log(2)`
        var v1 = ftz_seam(val * tree_log(val))
        var v2 = ftz_seam(v1 / tree_log(Scalar[D](2)))
        gain = ftz_seam(gain - v2)
    return gain


# ---------------------------------------------------------------- the regression gains
# The weights are the caller's, none of them empty (`gain_side_empty`); a label sum is the bin's, stored through the
# seam. The right label sum of the three deviances is subtracted at STORAGE width by the caller (`LabelSumMinus`); the
# squared error's is the difference of the two narrowed sums, as theirs is (`objectives.cuh:228`).


@always_inline
def mse_gain_words[D: DType, W: DType, //](
    whole: Scalar[W], left: Scalar[W], right: Scalar[W], label_sum: Scalar[D], left_label_sum: Scalar[D]
) -> Scalar[D]:
    """`objectives.cuh:223-231`."""
    var inv_len: Scalar[D] = gain_inverse[D](whole)
    # `parent_obj = -label_sum * label_sum * invLen`
    var p1 = ftz_seam(-label_sum * label_sum)
    var parent_obj = ftz_seam(p1 * inv_len)
    # `left_obj = -(l*l) / left_weight`
    var lsq = ftz_seam(left_label_sum * left_label_sum)
    var left_obj = ftz_seam((-lsq) / left.cast[D]())
    var right_label_sum = ftz_seam(label_sum - left_label_sum)
    var rsq = ftz_seam(right_label_sum * right_label_sum)
    var right_obj = ftz_seam((-rsq) / right.cast[D]())
    var lr = ftz_seam(left_obj + right_obj)
    var gain = ftz_seam(parent_obj - lr)
    # `gain *= 0.5 * invLen`
    var half_inv = ftz_seam(Scalar[D](0.5) * inv_len)
    return ftz_seam(gain * half_inv)


@always_inline
def deviance_label_refused[D: DType, //](label_sum: Scalar[D], left_label_sum: Scalar[D], right_label_sum: Scalar[D]) -> Bool:
    """A deviance's label sum cannot be non-positive (`objectives.cuh:251-253`, `eps_` = 10 machine epsilons)."""
    comptime eps = Scalar[D](10) * machine_epsilon[D]()
    return label_sum <= eps or left_label_sum <= eps or right_label_sum <= eps


@always_inline
def poisson_gain_words[D: DType, W: DType, //](
    whole: Scalar[W], left: Scalar[W], right: Scalar[W], label_sum: Scalar[D], left_label_sum: Scalar[D],
    right_label_sum: Scalar[D],
) -> Scalar[D] where D.is_floating_point():
    """`objectives.cuh:246-262`."""
    if deviance_label_refused(label_sum, left_label_sum, right_label_sum):
        return -Scalar[D].MAX_FINITE
    var inv_len: Scalar[D] = gain_inverse[D](whole)
    var parg = ftz_seam(label_sum * inv_len)
    var parent_obj = ftz_seam(-label_sum * tree_log(parg))
    var larg = ftz_seam(left_label_sum / left.cast[D]())
    var left_obj = ftz_seam(-left_label_sum * tree_log(larg))
    var rarg = ftz_seam(right_label_sum / right.cast[D]())
    var right_obj = ftz_seam(-right_label_sum * tree_log(rarg))
    var lr = ftz_seam(left_obj + right_obj)
    var gain = ftz_seam(parent_obj - lr)
    return ftz_seam(gain * inv_len)


@always_inline
def gamma_gain_words[D: DType, W: DType, //](
    whole: Scalar[W], left: Scalar[W], right: Scalar[W], label_sum: Scalar[D], left_label_sum: Scalar[D],
    right_label_sum: Scalar[D],
) -> Scalar[D] where D.is_floating_point():
    """`objectives.cuh:274-290`: the Poisson gain's shape with the weights as the logarithms' factors."""
    if deviance_label_refused(label_sum, left_label_sum, right_label_sum):
        return -Scalar[D].MAX_FINITE
    var inv_len: Scalar[D] = gain_inverse[D](whole)
    var parg = ftz_seam(label_sum * inv_len)
    var parent_obj = ftz_seam(whole.cast[D]() * tree_log(parg))
    var larg = ftz_seam(left_label_sum / left.cast[D]())
    var left_obj = ftz_seam(left.cast[D]() * tree_log(larg))
    var rarg = ftz_seam(right_label_sum / right.cast[D]())
    var right_obj = ftz_seam(right.cast[D]() * tree_log(rarg))
    var lr = ftz_seam(left_obj + right_obj)
    var gain = ftz_seam(parent_obj - lr)
    return ftz_seam(gain * inv_len)


@always_inline
def inverse_gaussian_gain_words[D: DType, W: DType, //](
    whole: Scalar[W], left: Scalar[W], right: Scalar[W], label_sum: Scalar[D], left_label_sum: Scalar[D],
    right_label_sum: Scalar[D],
) -> Scalar[D] where D.is_floating_point():
    """`objectives.cuh:302-317`. No transcendental."""
    if deviance_label_refused(label_sum, left_label_sum, right_label_sum):
        return -Scalar[D].MAX_FINITE
    var pw = whole.cast[D]()
    var lw = left.cast[D]()
    var rw = right.cast[D]()
    # `parent_obj = -pw * pw / label_sum`
    var psq = ftz_seam(-pw * pw)
    var parent_obj = ftz_seam(psq / label_sum)
    var lsq = ftz_seam(-lw * lw)
    var left_obj = ftz_seam(lsq / left_label_sum)
    var rsq = ftz_seam(-rw * rw)
    var right_obj = ftz_seam(rsq / right_label_sum)
    var lr = ftz_seam(left_obj + right_obj)
    var gain = ftz_seam(parent_obj - lr)
    # `gain = gain / (2 * pw)`
    var denom = ftz_seam(Scalar[D](2) * pw)
    return ftz_seam(gain / denom)
