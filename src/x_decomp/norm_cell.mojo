# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NORM REDUCTION'S ONE CELL MATH (lane w530-t13, 2026-12-20; AGENTS.md "One body per operation" and "What we
compute and is useful, we expose"). `linalg.norm` (every vector and matrix order but the singular-value ones) and
`linalg.cond` (its matrix norms) reduce through the x_decomp table's XD_NORM, whose host executor
(x_decomp/host.mojo `norm_reduce_host_run`) and device executor (x_decomp/device.mojo `DevExec.norm_reduce`, its two kernels) call
these functions for every element, every partial and every output. Nothing here launches, allocates or reads a
device context: each caller inlines it.

ONE OUTPUT. The values reduced into output t = o * inner + i are x[(o * length + k) * inner + i], k = 0 .. length - 1
(the array seen as (outer, length, inner): the reduced axis is the middle one). The fold is the identical GEMM
profile's (gemm/IDENTICAL_FP32_CONTRACT.md sections 6 and 7, the leaf partition of core/gemm_contract_leaf.mojo):

    L = contract_leaf_size(length), P = ceil(length / L)
    partial j = norm_step over k in [j L, min((j + 1) L, length)), ASCENDING, from norm_identity
    output    = norm_finish(the balanced tree of the P partials, pairs ascending, an odd tail carried bit for bit)

so the answer is a pure function of the values and of `length`: the same bits on the CPU column and on every GPU
vendor, whatever the launch shape or the number of outputs reduced beside it. For the sum of squares at unit scale
the partials and the tree are character for character the profile's dot of x with itself (`linalg.matmul(x, x)`):
the same leaf chain ftz(fma(ftz(x), ftz(x), acc)) and the same tree nodes ftz(ftz(a) + ftz(b)).

THE KINDS (the ord of numpy's `norm` each serves):
  NORM_SUMSQ   2-norm / Frobenius: sqrt(sum x^2), the values first scaled by the power of two 2^-e that brings the
               output's largest |x| into [0.5, 1) (e from its float32 exponent, clamped to [-120, 120]), the root
               scaled back by 2^e. A power-of-two scale is exact, so it only keeps the squares from overflowing or
               flushing (LAPACK nrm2's purpose; numpy's dot does not scale); a second pass (NORM_MAXABS) finds the
               largest |x| first.
  NORM_SUMABS  1-norm: sum |x| (the profile's dot with ones: fma(|x|, 1, acc) is |x| + acc exactly).
  NORM_MAXABS  inf-norm: max |x|, a NaN sticky (numpy's max propagates it); 0 for an empty reduction (numpy's
               initial=0).
  NORM_MINABS  -inf-norm: min |x|, a NaN sticky; an empty reduction is refused by the caller (numpy's words).
  NORM_NONZERO 0-"norm": the count of nonzero values (a NaN counts, as x != 0 is True for it).
  NORM_POWP    any other p: (sum |x|^p)^(1/p) through identical_pow, scaled as NORM_SUMSQ when p > 0 (|x / 2^e|^p
               does not overflow); unscaled when p < 0. p and 1/p are float32 values (numpy's `absx **= ord` and
               `reciprocal(ord, dtype)` in the float32 result type).

THE FLUSH MODEL. Every loaded value, every product and every sum goes through `ftz` (IDENTITY_PATHS row 10): a
subnormal is zero on every column, as the Apple GPU computes it.
"""
from std.memory import bitcast
from checks.numerics import ftz, identical_mul, identical_mul_add, identical_sqrt, identical_pow, identical_div

comptime NormF32P = MutPointer[Float32, MutAnyOrigin]

comptime NORM_SUMSQ = 0
comptime NORM_SUMABS = 1
comptime NORM_MAXABS = 2
comptime NORM_MINABS = 3
comptime NORM_NONZERO = 4
comptime NORM_POWP = 5
comptime NORM_KIND_COUNT = 6

#: The clamp of the scale exponent, so 2^e and 2^-e are both normal float32 values. It binds only for an output whose
#: largest |x| sits within 2^7 of either end of the float32 range: its scaled values then lie in [2^-8, 2^8) or in
#: [2^-7, 1), still far from overflow and flush, and the root still comes back exactly.
comptime NORM_SCALE_EXP_MAX = 120


@always_inline
def norm_scaled[kind: Int](p: Float32) -> Bool:
    """Whether the kind takes the power-of-two prescale (and so a NORM_MAXABS pass first)."""
    comptime if kind == NORM_SUMSQ:
        return True
    elif kind == NORM_POWP:
        return p > Float32(0)
    else:
        return False


@always_inline
def norm_scale_exp(m: Float32) -> Int:
    """e with m = f 2^e, 0.5 <= f < 1, for a positive finite normal m (math.frexp's exponent), clamped to
    [-NORM_SCALE_EXP_MAX, NORM_SCALE_EXP_MAX]; 0 for zero, a subnormal (flushed), an infinity or a NaN."""
    var bits = bitcast[DType.uint32](m)
    var biased = Int((bits >> 23) & UInt32(0xFF))
    if biased == 0 or biased == 0xFF or (bits >> 31) != UInt32(0):
        return 0
    var e = biased - 126
    if e > NORM_SCALE_EXP_MAX:
        return NORM_SCALE_EXP_MAX
    if e < -NORM_SCALE_EXP_MAX:
        return -NORM_SCALE_EXP_MAX
    return e


@always_inline
def norm_pow2(e: Int) -> Float32:
    """2^e as a float32 for e in [-126, 127] (exact)."""
    return bitcast[DType.float32](UInt32(127 + e) << 23)


@always_inline
def norm_identity[kind: Int]() -> Float32:
    comptime if kind == NORM_MINABS:
        return bitcast[DType.float32](UInt32(0x7F800000))  # +inf
    else:
        return Float32(0)


@always_inline
def _nan(v: Float32) -> Bool:
    return v != v


@always_inline
def norm_max_sticky(a: Float32, b: Float32) -> Float32:
    """max(a, b) with a NaN winning (either side): order-free, so every column and every partition agree."""
    if _nan(a):
        return a
    if _nan(b):
        return b
    return b if b > a else a


@always_inline
def norm_min_sticky(a: Float32, b: Float32) -> Float32:
    if _nan(a):
        return a
    if _nan(b):
        return b
    return b if b < a else a


@always_inline
def norm_pow_value(v: Float32, p: Float32) -> Float32:
    """|v|^p for v >= 0 (the caller passes |x|, flushed and scaled): numpy's power at the ends (0^p is 0 for p > 0
    and inf for p < 0; inf^p the other way round), else identical_pow (exp(p log v), the row-12 functions)."""
    if _nan(v):
        return v
    if v == Float32(0):
        return Float32(0) if p > Float32(0) else bitcast[DType.float32](UInt32(0x7F800000))
    if v == bitcast[DType.float32](UInt32(0x7F800000)):
        return v if p > Float32(0) else Float32(0)
    return ftz(identical_pow(v, p))


@always_inline
def norm_step[kind: Int](acc: Float32, x: Float32, scale: Float32, p: Float32) -> Float32:
    """One value folded into a leaf's running partial."""
    var v = ftz(x)
    comptime if kind == NORM_SUMSQ:
        var s = ftz(identical_mul(v, scale))
        return ftz(identical_mul_add(s, s, acc))
    elif kind == NORM_SUMABS:
        return ftz(ftz(abs(v)) + acc)
    elif kind == NORM_MAXABS:
        return norm_max_sticky(acc, abs(v))
    elif kind == NORM_MINABS:
        return norm_min_sticky(acc, abs(v))
    elif kind == NORM_NONZERO:
        return ftz(acc + (Float32(0) if v == Float32(0) else Float32(1)))
    else:
        var s = ftz(identical_mul(abs(v), scale))
        return ftz(norm_pow_value(s, p) + acc)


@always_inline
def norm_combine[kind: Int](a: Float32, b: Float32) -> Float32:
    """One node of the balanced tree (the profile's ftz(ftz(a) + ftz(b)) for the sums)."""
    comptime if kind == NORM_MAXABS:
        return norm_max_sticky(a, b)
    elif kind == NORM_MINABS:
        return norm_min_sticky(a, b)
    else:
        return ftz(ftz(a) + ftz(b))


@always_inline
def norm_finish[kind: Int](acc: Float32, e: Int, p: Float32) -> Float32:
    """The output seam: the root of the scaled sum of squares scaled back, the 1/p power, or the value itself."""
    comptime if kind == NORM_SUMSQ:
        return ftz(identical_mul(identical_sqrt(ftz(acc)), norm_pow2(e)))
    elif kind == NORM_POWP:
        var inv = ftz(identical_div(Float32(1), p))
        var r = norm_pow_value(ftz(acc), inv)
        if p > Float32(0):
            return ftz(identical_mul(r, norm_pow2(e)))
        return r
    else:
        return ftz(acc)


@always_inline
def norm_leaf[kind: Int](
    x: NormF32P, base: Int, stride: Int, k0: Int, k1: Int, scale: Float32, p: Float32
) -> Float32:
    """The partial of one leaf: values k0 .. k1 - 1 of one output (at base + k * stride), ascending."""
    var acc = norm_identity[kind]()
    for k in range(k0, k1):
        acc = norm_step[kind](acc, x.unsafe_load(base + k * stride), scale, p)
    return acc


@always_inline
def norm_tree[kind: Int](part: NormF32P, t: Int, nparts: Int, stride: Int) -> Float32:
    """The balanced tree of output t's partials (partial j at t + j * stride), folded IN PLACE level by level: node
    q of a level is the combine of nodes 2q and 2q + 1 of the level below, or node 2q copied bit for bit when it is
    the odd tail (contract section 7). Writing node q never overwrites a node not yet read (q <= 2q). Returns the
    root (the identity for no partial)."""
    if nparts <= 0:
        return norm_identity[kind]()
    var w = nparts
    while w > 1:
        var half = (w + 1) // 2
        for q in range(half):
            var left = part.unsafe_load(t + (2 * q) * stride)
            if 2 * q + 1 < w:
                part.unsafe_store(t + q * stride, norm_combine[kind](left, part.unsafe_load(t + (2 * q + 1) * stride)))
            else:
                part.unsafe_store(t + q * stride, left)
        w = half
    return part.unsafe_load(t)


@always_inline
def norm_out_scale[kind: Int](m: Float32, p: Float32) -> Int:
    """The scale exponent e of an output whose largest |x| is m (0 for an unscaled kind)."""
    if norm_scaled[kind](p):
        return norm_scale_exp(m)
    return 0
