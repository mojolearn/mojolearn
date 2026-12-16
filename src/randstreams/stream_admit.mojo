# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RANDOM-STREAMS FAMILY'S ADMISSION AS TYPED MOJO (lane N-RAND, pass 3, 2026-12-06; docs/plans/
C_LIBRARY_PASS3_SPEC.md 5.1 RANDSTREAM): every value check and refusal text the Python door
bindings/randstreams_door.mojo makes after it has read its arguments, as functions of typed values, so the C library
(randstreams/stream_member.mojo) and the door run ONE body. The door still holds its own copy of these expressions
today (the Python package is not edited before the Python pass, C_LIBRARY_PASS3_SPEC.md 7.4); the Python pass
switches `rs_draw`, `rs_integers`, `rs_permutation`, `_stream_state`, `rs_load_state`, `_qmc_draw`, `rs_qmc_base2`
and `rs_qmc_forward` to the functions below and deletes its copies (one line each; the texts are the door's).

The kind refusals (a str where an int is read, None where a float is read) are the schema's
(core/schema/randstream.json kind_texts, Python's own words); what is here is what the door checks on the values.
No Python object, no module state, no allocation but the returned values. Cost: a handful of compares per public
call; nothing per draw.
"""
from std.math import isfinite
from std.memory import bitcast
from randstreams.fill import RS_UNIFORM, RS_NORMAL, RS_EXPONENTIAL, RS_GAMMA
# the 2**32 bound and load_state_dict's last check live in the schema's light hook file (the one body)
from randstreams.stream_schema import RS_TWO_POW_32, rs_load_state_check
#: NumPy's refusal of an array whose element count does not fit the address space (an output `size` whose product
#: is past 2**53 elements here: no buffer of that size exists).
comptime RS_TOO_BIG_TEXT = "ValueError: array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size."
comptime _MAX_ELEMENTS = 9007199254740992  # 2**53


def rs_draw_who(kind: Int) raises -> String:
    """The door's `who` of a draw kind (bindings/randstreams_door.mojo `rs_draw`: random() and standard_* use the
    general method's name, as the door does)."""
    if kind == RS_UNIFORM:
        return String("RandomStream.uniform")
    if kind == RS_NORMAL:
        return String("RandomStream.normal")
    if kind == RS_EXPONENTIAL:
        return String("RandomStream.exponential")
    if kind == RS_GAMMA:
        return String("RandomStream.gamma")
    raise Error("RuntimeError: randstreams: unknown draw kind " + String(kind))


def rs_check_stream_state(stream: UInt64, counter: UInt64, who: String) raises:
    """`_stream_state` (bindings/randstreams_door.mojo:178-188): the stream id below 2**32 and fewer than 2**32 calls
    made on it."""
    if stream >= UInt64(RS_TWO_POW_32):
        raise Error("ValueError: " + who + ": stream must be in [0, 2**32)")
    if counter >= UInt64(RS_TWO_POW_32):
        raise Error("ValueError: " + who + ": this stream has made 2**32 calls; make a RandomStream with another "
                    + "stream id")


def rs_f32_param(v: Float64, who: String, name: String) raises -> Float32:
    """`_f32` (bindings/randstreams_door.mojo:83-89): a real parameter as float32, refused when it is not finite as a
    float64 or after the rounding to float32."""
    var f = Float32(v)
    if not isfinite(v) or not isfinite(f):
        raise Error("ValueError: " + who + ": " + name + " must be finite in float32")
    return f


@fieldwise_init
struct RsDrawParams(ImplicitlyCopyable, Movable):
    """The two float32 words of a draw request (randstreams/run.mojo `RsRequest.a` / `.b`)."""
    var a: Float32
    var b: Float32


def rs_draw_params(kind: Int, a: Float64, b: Float64, who: String) raises -> RsDrawParams:
    """`rs_draw`'s parameter checks (bindings/randstreams_door.mojo:235-259), in its order: uniform (low, high) ->
    (low, high - low: the span once per call), normal (loc, scale >= 0), exponential (scale >= 0), gamma
    (shape >= 0, scale >= 0)."""
    if kind == RS_UNIFORM:
        var low = rs_f32_param(a, who, "low")
        var high = rs_f32_param(b, who, "high")
        var span = high - low
        if not isfinite(span):
            raise Error("ValueError: " + who + ": high - low must be finite in float32")
        return RsDrawParams(low, span)
    if kind == RS_NORMAL:
        var loc = rs_f32_param(a, who, "loc")
        var scale = rs_f32_param(b, who, "scale")
        if scale < Float32(0.0):
            raise Error("ValueError: " + who + ": scale < 0")
        return RsDrawParams(loc, scale)
    if kind == RS_EXPONENTIAL:
        var scale = rs_f32_param(a, who, "scale")
        if scale < Float32(0.0):
            raise Error("ValueError: " + who + ": scale < 0")
        return RsDrawParams(scale, Float32(0.0))
    if kind == RS_GAMMA:
        var shape = rs_f32_param(a, who, "shape")
        var scale = rs_f32_param(b, who, "scale")
        if shape < Float32(0.0):
            raise Error("ValueError: " + who + ": shape < 0")
        if scale < Float32(0.0):
            raise Error("ValueError: " + who + ": scale < 0")
        return RsDrawParams(shape, scale)
    raise Error("RuntimeError: randstreams: unknown draw kind " + String(kind))


def rs_shape_count(dims: List[Int], who: String) raises -> Int:
    """`_shape` and `_count` (bindings/randstreams_door.mojo:92-114): every dimension non-negative, then the element
    count (an empty shape is one element: `size=None`'s scalar is the caller's, one element here too). A count past
    2**53 is refused in NumPy's words (no buffer holds it)."""
    for k in range(len(dims)):  # driver-loop: over the shape's rank
        if dims[k] < 0:
            raise Error("ValueError: " + who + ": negative dimensions are not allowed")
    var count = 1
    for k in range(len(dims)):  # driver-loop: over the shape's rank
        if dims[k] == 0:
            return 0
    for k in range(len(dims)):  # driver-loop: over the shape's rank
        if count > _MAX_ELEMENTS // dims[k]:
            raise Error(RS_TOO_BIG_TEXT)
        count *= dims[k]
    return count


@fieldwise_init
struct RsIntRange(ImplicitlyCopyable, Movable):
    """`integers`' request words: the lowest value and the width (randstreams/run.mojo `RsRequest.low` / `.width`)."""
    var low: Int64
    var width: UInt64


def rs_integers_range(low_in: Int64, high_in: Int64, high_given: Bool, endpoint: Bool, who: String) raises -> RsIntRange:
    """`rs_integers`' range (bindings/randstreams_door.mojo:307-324), in its order: high None -> [0, low); endpoint
    adds one to high; width < 1 -> "low >= high"; width > 2**32; low and high within int64 (a C value is an int64,
    so only high + 1 = 2**63 can reach that bound, which the door allows). Exact in 64-bit words: the width is
    high - low as an unsigned difference (high >= low), so no int64 overflow."""
    var low = low_in
    var high = high_in
    if not high_given:
        high = low_in
        low = 0
    # width = high - low + (1 if endpoint): < 1 when high < low, or high == low without endpoint
    if high < low or (high == low and not endpoint):
        raise Error("ValueError: " + who + ": low >= high")
    # the exact high - low (high >= low): the two's-complement words' difference mod 2**64 is the true difference
    var diff = bitcast[DType.uint64](high) - bitcast[DType.uint64](low)
    var extra = UInt64(1) if endpoint else UInt64(0)
    if diff > UInt64(RS_TWO_POW_32) - extra:
        raise Error("ValueError: " + who + ": high - low must be at most 2**32")
    return RsIntRange(low, diff + extra)


def rs_permutation_count(n: Int64, who: String) raises -> Int:
    """`rs_permutation`'s range (bindings/randstreams_door.mojo:365-367)."""
    if n < 0 or n > Int64(RS_TWO_POW_32):
        raise Error("ValueError: " + who + ": n must be in [0, 2**32]")
    return Int(n)


def rs_qmc_take(first: Int, n: Int, limit: Int, who: String) raises:
    """`_qmc_draw`'s checks (bindings/randstreams_door.mojo:472-476): n >= 0 and the points left in the sequence."""
    if n < 0:
        raise Error("ValueError: " + who + ": n must be >= 0")
    if first + n > limit:
        raise Error("ValueError: " + who + ": the sequence has " + String(limit) + " points; " + String(first)
                    + " were generated and " + String(n) + " more were asked for")


def rs_qmc_base2_count(first: Int, m: Int, who: String) raises -> Int:
    """`rs_qmc_base2` (bindings/randstreams_door.mojo:515-525): m in [0, 32], then scipy's balance rule (the total
    drawn stays a power of two). Answers 2**m."""
    if m < 0 or m > 32:
        raise Error("ValueError: " + who + ": m must be in [0, 32]")
    var n = 1 << m
    var total = first + n
    if (total & (total - 1)) != 0:
        raise Error("ValueError: The balance properties of Sobol' points require n to be a power of 2. "
                    + String(first) + " points have been previously generated, then: n=" + String(first) + "+2**"
                    + String(m) + "=" + String(total) + ". If you still want to do this, the function "
                    + "'Sobol.random()' can be used.")
    return n


def rs_qmc_forward_check(first: Int, n: Int, limit: Int) raises:
    """`rs_qmc_forward` (bindings/randstreams_door.mojo:542-548)."""
    if n < 0:
        raise Error("ValueError: fast_forward: n must be >= 0")
    if first + n > limit:
        raise Error("ValueError: fast_forward: the sequence has " + String(limit) + " points")
