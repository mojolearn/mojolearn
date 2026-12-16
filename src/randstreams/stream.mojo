# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The stream layout and the ONE body of every draw (lane nf-randstreams, 2026-12-01; contract:
randstreams/INTERFACE.md).

    key     = (seed_lo, seed_hi)
    counter = (block_lo, block_hi, stream_lo, stream_hi)

over `core/philox.mojo` `philox4x32_10`, the generator the forests, the bootstrap and `mojolearn.Generator` use (no
second generator: that function already gives draw i of stream s as a pure function of (seed, s, i)). With
`stream_hi = 0` a block is `core/philox_neural.mojo` `neural_block`, and the unit maps and the Box-Muller normal are
that file's bodies, called here, not copied.

Every function is `@always_inline` and takes values only (no reference to a struct, no pointer), so it inlines into a
device kernel, a host loop or another family's fused kernel and is the same statements on every column (AGENTS.md
"One body per operation"; the NVIDIA rule on struct fields read through a reference in a `@no_inline` callee does
not arise). Every product goes through `identical_mul` or `identical_mul_add` (never contracted by the compiler),
every transcendental through the `identical_*` seams of checks/numerics.mojo (portable, fixed order, in an
`identical` build), and every float result through `ftz`.

THE DECISIONS (the family's rows of the paper's hazards table):
  * gamma accept / reject: `log(u) < 0.5 z^2 + d ((1 - v) + log v)`, in that order, strict: equality rejects;
    `1 + c z <= 0` rejects; at most 256 attempts, then the pinned value `d * scale`.
  * integers: Lemire's rejection `low64 < (2^64 - range) mod range` on integer words; two tries, then the second
    try's value.
  * permutation: cycle walking `while y >= n`, integer words only.
No other draw makes a decision.
No module state.
"""
from std.bit import count_leading_zeros
from std.memory import bitcast
from core.philox import philox4x32_10
from core.philox_neural import neural_unit, neural_unit_open, neural_normal_words
from checks.numerics import (
    ftz,
    identical_div,
    identical_exp,
    identical_log,
    identical_mul,
    identical_mul_add,
    identical_sqrt,
)

#: draws per Philox block, by kind (the fill's grouping; a draw's block is its index divided by this)
comptime RS_PER_BLOCK_WORD = 4
comptime RS_PER_BLOCK_NORMAL = 2
#: blocks reserved per gamma draw (one per attempt) and the attempt cap
comptime RS_GAMMA_ATTEMPTS = 256
comptime RS_GAMMA_SHIFT: UInt64 = 8
#: gamma draw indices are below 2^56 so that `i * 256 + a` is a 64-bit block index
comptime RS_GAMMA_MAX_INDEX: UInt64 = UInt64(1) << 56
#: integers: the widest range (2^32) and the largest permutation length
comptime RS_MAX_RANGE: UInt64 = UInt64(1) << 32
comptime RS_MAX_PERMUTATION: UInt64 = UInt64(1) << 32
#: float32 1/3, correctly rounded (0x3EAAAAAB)
comptime RS_ONE_THIRD_BITS: UInt32 = 0x3EAAAAAB


@fieldwise_init
struct RandStream(ImplicitlyCopyable, Movable):
    """One stream: the 64-bit seed (the Philox key) and the 64-bit stream id (the counter's high half)."""
    var seed_lo: UInt32
    var seed_hi: UInt32
    var stream_lo: UInt32
    var stream_hi: UInt32


@always_inline
def rs_stream(seed: UInt64, stream: UInt64) -> RandStream:
    return RandStream(
        UInt32(seed & 0xFFFFFFFF),
        UInt32((seed >> 32) & 0xFFFFFFFF),
        UInt32(stream & 0xFFFFFFFF),
        UInt32((stream >> 32) & 0xFFFFFFFF),
    )


@always_inline
def rs_stream_words(seed_lo: UInt32, seed_hi: UInt32, stream_lo: UInt32, stream_hi: UInt32) -> RandStream:
    """The stream from its four words (a kernel receives them as four scalars)."""
    return RandStream(seed_lo, seed_hi, stream_lo, stream_hi)


@always_inline
def rs_block(s: RandStream, block: UInt64) -> SIMD[DType.uint32, 4]:
    """The four words of block `block` of stream `s`."""
    var ctr = SIMD[DType.uint32, 4](
        UInt32(block & 0xFFFFFFFF),
        UInt32((block >> 32) & 0xFFFFFFFF),
        s.stream_lo,
        s.stream_hi,
    )
    var key = SIMD[DType.uint32, 2](s.seed_lo, s.seed_hi)
    return philox4x32_10(ctr, key)


@always_inline
def rs_word(w: SIMD[DType.uint32, 4], q: Int) -> UInt32:
    """Word `q` (0..3) of a block, by a chain of compares (no dynamic vector index on the device)."""
    if q == 1:
        return w[1]
    if q == 2:
        return w[2]
    if q == 3:
        return w[3]
    return w[0]


@always_inline
def rs_unit(w: UInt32) -> Float32:
    """`(w >> 8) * 2^-24` in [0, 1), exact (`neural_unit`)."""
    return neural_unit(w)


@always_inline
def rs_unit_open(w: UInt32) -> Float32:
    """`((w >> 8) + 1) * 2^-24` in (0, 1], exact (`neural_unit_open`)."""
    return neural_unit_open(w)


@always_inline
def rs_normal_words(w0: UInt32, w1: UInt32) -> Float32:
    """The standard normal of two words: Box-Muller's cosine branch, `neural_normal_words` (the one body)."""
    return neural_normal_words(w0, w1)


# ---------------------------------------------------------------- the word transforms (one draw from its words)


@always_inline
def rs_uniform_word(w: UInt32, low: Float32, span: Float32) -> Float32:
    """`fma(unit(w), span, low)`: one rounding, the form `neural_uniform_at` uses."""
    return ftz(identical_mul_add(rs_unit(w), ftz(span), ftz(low)))


@always_inline
def rs_normal_value(z: Float32, loc: Float32, scale: Float32) -> Float32:
    """`fma(scale, z, loc)`: the form `neural_normal_at` uses."""
    return ftz(identical_mul_add(ftz(scale), z, ftz(loc)))


@always_inline
def rs_exponential_word(w: UInt32, scale: Float32) -> Float32:
    """`(0 - log(unit_open(w))) * scale`. `0 - x` (not `-x`) so that `u = 1` gives +0, never -0."""
    var l = identical_log(rs_unit_open(w))
    var e = ftz(Float32(0.0) - l)
    return ftz(identical_mul(e, ftz(scale)))


# ---------------------------------------------------------------- one draw at its index


@always_inline
def rs_u32_at(s: RandStream, i: UInt64) -> UInt32:
    return rs_word(rs_block(s, i >> 2), Int(i & 3))


@always_inline
def rs_uniform_at(s: RandStream, i: UInt64, low: Float32, span: Float32) -> Float32:
    return rs_uniform_word(rs_u32_at(s, i), low, span)


@always_inline
def rs_normal_at(s: RandStream, i: UInt64, loc: Float32, scale: Float32) -> Float32:
    var w = rs_block(s, i >> 1)
    var z: Float32
    if (i & 1) == 1:
        z = rs_normal_words(w[2], w[3])
    else:
        z = rs_normal_words(w[0], w[1])
    return rs_normal_value(z, loc, scale)


@always_inline
def rs_exponential_at(s: RandStream, i: UInt64, scale: Float32) -> Float32:
    return rs_exponential_word(rs_u32_at(s, i), scale)


# ---------------------------------------------------------------- gamma (Marsaglia and Tsang 2000)


@always_inline
def rs_gamma_consts(shape: Float32) -> SIMD[DType.float32, 2]:
    """(d, c) of a gamma call, computed ONCE per call on the host and handed to every draw (so both columns read
    the same two words): k = shape, or shape + 1 below one (the boost); d = k - 1/3; c = 1 / sqrt(9 d)."""
    var k = shape
    if shape < Float32(1.0):
        k = ftz(shape + Float32(1.0))
    var third = bitcast[DType.float32](RS_ONE_THIRD_BITS)
    var d = ftz(k - third)
    var nine_d = ftz(identical_mul(Float32(9.0), d))
    var c = ftz(identical_div(Float32(1.0), ftz(identical_sqrt(nine_d))))
    return SIMD[DType.float32, 2](d, c)


@always_inline
def rs_gamma_at(s: RandStream, i: UInt64, shape: Float32, scale: Float32, d: Float32, c: Float32) -> Float32:
    """Gamma(shape, scale) draw `i` (i < 2^56). Attempt `a` reads block `i * 256 + a`: words 0 and 1 the normal z,
    word 2 the acceptance uniform, word 3 the boost uniform (shape < 1). DECISION: accept iff
    `log(u) < 0.5 z^2 + d ((1 - v) + log v)` (strict: equality rejects), after `1 + c z > 0`. The loop is bounded
    by RS_GAMMA_ATTEMPTS; past it the pinned value `d * scale` (probability below 0.05^256)."""
    if shape == Float32(0.0):
        return Float32(0.0)  # numpy's gamma(0) is 0
    var boosted = shape < Float32(1.0)
    var base = i << RS_GAMMA_SHIFT
    var result = ftz(identical_mul(d, ftz(scale)))
    var a = 0
    while a < RS_GAMMA_ATTEMPTS:  # bounded: at most 256 blocks, the first acceptance ends it
        var w = rs_block(s, base + UInt64(a))
        var z = rs_normal_words(w[0], w[1])
        var t = ftz(Float32(1.0) + ftz(identical_mul(c, z)))
        if t > Float32(0.0):
            var v = ftz(identical_mul(ftz(identical_mul(t, t)), t))
            var lu = identical_log(rs_unit_open(w[2]))
            var lv = identical_log(v)
            var half_zz = ftz(identical_mul(Float32(0.5), ftz(identical_mul(z, z))))
            var inner = ftz(ftz(Float32(1.0) - v) + lv)
            var rhs = ftz(half_zz + ftz(identical_mul(d, inner)))
            if lu < rhs:
                var x = ftz(identical_mul(ftz(identical_mul(d, v)), ftz(scale)))
                if boosted:
                    var lb = identical_log(rs_unit_open(w[3]))
                    var e = ftz(identical_exp(ftz(identical_div(lb, shape))))
                    x = ftz(identical_mul(x, e))
                result = x
                break
        a += 1
    return result


# ---------------------------------------------------------------- integers (Lemire 2019, 64-bit words)


@always_inline
def rs_lemire(x: UInt64, r: UInt64) -> Tuple[UInt64, UInt64]:
    """`(x * r) >> 64` and `(x * r) mod 2^64` for r <= 2^32, from two exact 64-bit products (no 128-bit type):
    hi = (x >> 32) * r <= (2^32 - 1) 2^32 and lo = (x & 0xFFFFFFFF) * r < 2^64; mid = hi + (lo >> 32) < 2^64."""
    var lo = (x & 0xFFFFFFFF) * r
    var hi = (x >> 32) * r
    var mid = hi + (lo >> 32)
    return (mid >> 32, (mid << 32) | (lo & 0xFFFFFFFF))


@always_inline
def rs_integer_threshold(r: UInt64) -> UInt64:
    """`(2^64 - r) mod r`, once per call (the fill hoists it)."""
    return (UInt64(0) - r) % r


@always_inline
def rs_integer_words(w: SIMD[DType.uint32, 4], low: Int64, r: UInt64, threshold: UInt64) -> Int64:
    """One integer in [low, low + r) from one block. DECISION: try (w0, w1) and accept iff its low word is
    >= threshold; else (w2, w3), whose value is returned either way (a second rejection has probability <= 2^-64)."""
    var x0 = w[0].cast[DType.uint64]() | (w[1].cast[DType.uint64]() << 32)
    var m0 = rs_lemire(x0, r)
    if m0[1] >= threshold:
        return low + m0[0].cast[DType.int64]()
    var x1 = w[2].cast[DType.uint64]() | (w[3].cast[DType.uint64]() << 32)
    var m1 = rs_lemire(x1, r)
    return low + m1[0].cast[DType.int64]()


@always_inline
def rs_integer_at(s: RandStream, i: UInt64, low: Int64, r: UInt64) -> Int64:
    """Integer draw `i` in [low, low + r), 1 <= r <= 2^32: block i."""
    return rs_integer_words(rs_block(s, i), low, r, rs_integer_threshold(r))


# ---------------------------------------------------------------- permutation (Feistel bijection, cycle walking)


@always_inline
def rs_permutation_half(n: UInt64) -> Int:
    """h: the half width of the Feistel domain 4^h, the smallest with 4^h >= n (at least 1). Once per call."""
    if n <= 1:
        return 1
    var bits = 64 - Int(count_leading_zeros(n - 1))
    var h = (bits + 1) // 2
    return h if h > 0 else 1


@always_inline
def rs_feistel(s: RandStream, x: UInt64, h: Int) -> UInt64:
    """One application of the 4-round balanced Feistel network on 2h bits (h <= 16). Round r's function is word 0
    of the block at counter (right, r, stream_lo, stream_hi), masked to h bits."""
    var mask = (UInt64(1) << UInt64(h)) - 1
    var left = x >> UInt64(h)
    var right = x & mask
    var key = SIMD[DType.uint32, 2](s.seed_lo, s.seed_hi)
    for r in range(4):
        var ctr = SIMD[DType.uint32, 4](UInt32(right & 0xFFFFFFFF), UInt32(r), s.stream_lo, s.stream_hi)
        var f = philox4x32_10(ctr, key)[0].cast[DType.uint64]()
        var next_right = (left ^ f) & mask
        left = right
        right = next_right
    return (left << UInt64(h)) | right


@always_inline
def rs_permutation_walk(s: RandStream, n: UInt64, h: Int, j: UInt64) -> UInt64:
    """Element j (< n) of the permutation of [0, n). DECISION: re-apply the network while the value is >= n
    (cycle walking; it ends because the cycle through j holds j < n)."""
    var y = rs_feistel(s, j, h)
    while y >= n:  # bounded by the cycle through j; at most 4 steps expected
        y = rs_feistel(s, y, h)
    return y


@always_inline
def rs_permutation_at(s: RandStream, n: UInt64, j: UInt64) -> UInt64:
    return rs_permutation_walk(s, n, rs_permutation_half(n), j)
