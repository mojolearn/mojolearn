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
    """`rs_qmc_base2` (bindings/randstreams_door.mojo:515-525): m in [0, 53], the longest sequence's (it was
    32, before `bits` went past 32: audit w789), then scipy's balance rule (the total drawn stays a power of two).
    Answers 2**m; more points than the engine's own 2**bits are the draw's to refuse, in scipy's words."""
    if m < 0 or m > 53:
        raise Error("ValueError: " + who + ": m must be in [0, 53]")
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


# ---------------------------------------------------------------- the parameterised draws (lane w530-t18, task T18)
# NumPy Generator's checks and refusal texts (numpy/random/_common.pyx `check_constraint` / `check_array_constraint`,
# _generator.pyx), in NumPy's order, as functions of typed values. A parameter is a scalar, a vector or a matrix
# (the schema's union of a number and an array of at most two dimensions).

#: NumPy's POISSON_LAM_MAX (numpy/random/_common.pyx): max int64 - 10 sqrt(max int64)
comptime RS_POISSON_LAM_MAX = 9.223372006484771e18
#: this family's own bound on lam and on n (randstreams/stream.mojo RS_COUNT_MAX: the counts are exact float32 integers)
comptime RS_COUNT_LIMIT = 16777216.0


@fieldwise_init
struct RsArg(Copyable, Movable):
    """One array-like parameter as the call gave it: its float64 values (row-major), its rank (0 a scalar, 1 a
    vector, 2 a matrix, 3 .. 8 an array of more dimensions: lane w560-array-params, the C value's true shape), its rows
    and cols (a vector is 1 x n, a scalar 1 x 1; an array of rank 3 or more its leading extents' product x its last
    extent) and its extents (NumPy's shape, empty for a scalar)."""
    var values: List[Float64]
    var rank: Int
    var rows: Int
    var cols: Int
    var extents: List[Int]

    def count(self) -> Int:
        return len(self.values)

    def dims(self) -> List[Int]:
        """NumPy's shape of the parameter: (), (n,), (rows, cols) or its extents."""
        return self.extents.copy()

    def scalar(self) -> Bool:
        return self.rank == 0


def rs_scalar_arg(v: Float64) -> RsArg:
    var values: List[Float64] = [v]
    return RsArg(values^, 0, 1, 1, List[Int]())


def rs_shaped_arg(var values: List[Float64], var extents: List[Int], who: String, name: String) raises -> RsArg:
    """An array parameter of NumPy's shape `extents` (rank 1 .. 8; lane w560-array-params): its rows and cols as the
    draws read them. Refused in words when the extents do not hold its element count (a call that bypassed the packer)."""
    var rank = len(extents)
    var total = 1
    for k in range(rank):  # driver-loop: over the parameter's rank (at most eight)
        if extents[k] < 0:
            raise Error("ValueError: " + who + ": " + name + " has a negative extent")
        total *= extents[k]
    if rank < 1 or total != len(values):
        raise Error("mojolearn: internal error (please report it): a RANDSTREAM call's " + name + " holds " + String(len(values))
                    + " values for its shape " + rs_shape_text(extents))
    var cols = extents[rank - 1]
    var rows = 1 if rank == 1 else (total // cols if cols > 0 else 0)
    if rank >= 2 and cols == 0:
        rows = 1
        for k in range(rank - 1):  # driver-loop: over the leading axes of an empty parameter
            rows *= extents[k]
    return RsArg(values^, rank, rows, cols, extents^)


def rs_shape_text(dims: List[Int]) -> String:
    """Python's repr of a shape tuple: (), (3,), (2, 3)."""
    if len(dims) == 0:
        return String("()")
    var t = String("(")
    for k in range(len(dims)):  # driver-loop: over the shape's rank
        if k > 0:
            t += ", "
        t += String(dims[k])
    if len(dims) == 1:
        t += ","
    return t + ")"


def rs_broadcast(shapes: List[List[Int]]) raises -> List[Int]:
    """NumPy's broadcast of `shapes` (numpy.broadcast / PyArray_MultiIterNew): aligned from the last axis, every axis
    equal or 1. A conflict is refused in NumPy's words, naming the arg that set the axis and the arg that conflicts."""
    var rank = 0
    for a in range(len(shapes)):  # driver-loop: over the call's array arguments
        rank = max(rank, len(shapes[a]))
    var out = List[Int](length=rank, fill=1)
    var setter = List[Int](length=rank, fill=-1)
    for a in range(len(shapes)):  # driver-loop: over the call's array arguments
        var r = len(shapes[a])
        for k in range(r):  # driver-loop: over the argument's rank
            var axis = rank - r + k
            var d = shapes[a][k]
            if d == 1:
                continue
            if out[axis] == 1:
                out[axis] = d
                setter[axis] = a
            elif out[axis] != d:
                var j = setter[axis]
                raise Error("ValueError: shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is "
                            + "between arg " + String(j) + " with shape " + rs_shape_text(shapes[j]) + " and arg "
                            + String(a) + " with shape " + rs_shape_text(shapes[a]) + ".")
    return out^


def rs_draw_shape(sized: Bool, size: List[Int], params: List[List[Int]]) raises -> List[Int]:
    """The output shape of a draw with array parameters (numpy/random/_common.pyx `cont` / `disc`): size None, the
    parameters' broadcast; a size, the broadcast of (the output, the parameters) must be the size itself
    (`validate_output_shape`'s words). All parameters scalars: the size, or () (NumPy's scalar path checks nothing)."""
    var any_array = False
    for a in range(len(params)):  # driver-loop: over the call's parameters
        if len(params[a]) > 0:
            any_array = True
    if not any_array:
        return size.copy() if sized else List[Int]()
    if not sized:
        return rs_broadcast(params)
    var shaped = List[List[Int]]()
    shaped.append(size.copy())
    for a in range(len(params)):  # driver-loop: over the call's parameters
        shaped.append(params[a].copy())
    var got = rs_broadcast(shaped)
    var same = len(got) == len(size)
    if same:
        for k in range(len(got)):  # driver-loop: over the output's rank
            if got[k] != size[k]:
                same = False
    if not same:
        raise Error("ValueError: Output size " + rs_shape_text(size) + " is not compatible with broadcast dimensions "
                    + "of inputs " + rs_shape_text(got) + ".")
    return got^


def rs_count_of(dims: List[Int], who: String) raises -> Int:
    """The element count of an output shape (`rs_shape_count`'s refusals)."""
    return rs_shape_count(dims, who)


def rs_arg_finite32(arg: RsArg, who: String, name: String) raises -> List[Float32]:
    """The parameter's values as float32 (this family's draws are float32), each finite as a float64 and after the
    rounding (`rs_f32_param`'s words: NumPy draws a NaN or infinite parameter as NaN; here it is refused)."""
    var out = List[Float32](capacity=arg.count())
    for k in range(arg.count()):  # driver-loop: over one parameter's elements, once per call
        out.append(rs_f32_param(arg.values[k], who, name))
    return out^


def rs_check_positive(arg: RsArg, name: String) raises:
    """CONS_POSITIVE: `<name> <= 0` (scalar and array alike)."""
    for k in range(arg.count()):  # driver-loop: over one parameter's elements, once per call
        if arg.values[k] <= 0.0:
            raise Error("ValueError: " + name + " <= 0")


def rs_check_non_negative(arg: RsArg, name: String) raises:
    """CONS_NON_NEGATIVE: `<name> < 0` (a negative zero too, as NumPy's signbit test)."""
    for k in range(arg.count()):  # driver-loop: over one parameter's elements, once per call
        var v = arg.values[k]
        if v < 0.0 or (v == 0.0 and (bitcast[DType.uint64](v) >> 63) == 1):
            raise Error("ValueError: " + name + " < 0")


def rs_check_unit_interval(arg: RsArg, name: String, scalar_call: Bool) raises:
    """CONS_BOUNDED_0_1: `p < 0, p > 1 or p is NaN` on NumPy's scalar path / `... contains NaNs` on its array path.
    `scalar_call`: every parameter of the call is a scalar (NumPy's `is_scalar` of the whole call: binomial(n=[3, 4],
    p=1.5) takes the array path and its words, audit w530-t18a)."""
    for k in range(arg.count()):  # driver-loop: over one parameter's elements, once per call
        var v = arg.values[k]
        if not (v >= 0.0) or not (v <= 1.0):
            var tail = String(" is NaN") if scalar_call else String(" contains NaNs")
            raise Error("ValueError: " + name + " < 0, " + name + " > 1 or " + name + tail)


def rs_check_lam(arg: RsArg, who: String) raises:
    """CONS_POISSON in NumPy's order (scalar: the sign first; array: the bound over EVERY element first, then the sign
    over every element, as NumPy's np.all tests: lam=[-1, 1e19] is 'value too large', audit w530-t18a), then this
    family's bound."""
    if arg.scalar():
        var v = arg.values[0]
        if not (v >= 0.0):
            raise Error("ValueError: lam < 0 or lam is NaN")
        if not (v <= RS_POISSON_LAM_MAX):
            raise Error("ValueError: lam value too large")
    else:
        for k in range(arg.count()):  # driver-loop: over one parameter's elements, once per call
            if not (arg.values[k] <= RS_POISSON_LAM_MAX):
                raise Error("ValueError: lam value too large")
        for k in range(arg.count()):  # driver-loop: over one parameter's elements, once per call
            if not (arg.values[k] >= 0.0):
                raise Error("ValueError: lam < 0 or lam contains NaNs")
    for k in range(arg.count()):  # driver-loop: over one parameter's elements, once per call
        if arg.values[k] > RS_COUNT_LIMIT:
            raise Error("ValueError: " + who + ": lam must be at most 2**24 here (the counts are drawn as exact "
                        + "float32 integers)")


def rs_check_binomial_n(arg: RsArg, who: String) raises -> List[Float32]:
    """n: truncated to an integer (NumPy's int64 conversion), CONS_NON_NEGATIVE `n < 0`, then this family's bound;
    the values as exact float32 integers."""
    var out = List[Float32](capacity=arg.count())
    for k in range(arg.count()):  # driver-loop: over one parameter's elements, once per call
        var v = arg.values[k]
        if not isfinite(v):
            raise Error("ValueError: " + who + ": n must be finite")
        if v <= -1.0:
            raise Error("ValueError: n < 0")
        if v >= RS_COUNT_LIMIT + 1.0:
            raise Error("ValueError: " + who + ": n must be at most 2**24 here (the counts are drawn as exact "
                        + "float32 integers)")
        var t = Float64(Int(v))  # truncated toward zero, as NumPy's int64 conversion (-0.5 is 0)
        if t > RS_COUNT_LIMIT:
            raise Error("ValueError: " + who + ": n must be at most 2**24 here (the counts are drawn as exact "
                        + "float32 integers)")
        out.append(Float32(t))
    return out^


def rs_check_dirichlet_alpha(arg: RsArg, who: String) raises -> List[Float32]:
    """dirichlet's alpha: one dimension (NumPy's PyArray_FROMANY words), `alpha < 0`, finite, not all zero."""
    if arg.rank == 0:
        raise Error("ValueError: object of too small depth for desired array")
    if arg.rank > 1:
        raise Error("ValueError: object too deep for desired array")
    for k in range(arg.count()):  # driver-loop: over alpha's elements, once per call
        if arg.values[k] < 0.0:
            raise Error("ValueError: alpha < 0")
    var out = rs_arg_finite32(arg, who, "alpha")
    var any_positive = arg.count() == 0
    for k in range(len(out)):  # driver-loop: over alpha's elements, once per call
        if out[k] > Float32(0.0):
            any_positive = True
    if not any_positive:
        raise Error("ValueError: " + who + ": alpha must hold a value above zero (every component of an all-zero "
                    + "alpha is 0 / 0)")
    return out^
