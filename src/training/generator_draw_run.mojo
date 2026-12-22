# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of the training Generator: typed words only, no Python.

The door (`bindings/generator_draw_native_door.mojo`) turns one public draw
into a `GeneratorDrawRequest` at UNPACK and wraps the written Array at PACK.
The draw itself is ONE call of neural primitive operation 6 through the
training image's entry of the Samba table (`core/samba_entry_table.mojo`,
SAMBA_TABLE_TRAINING): `training/native_primitive_dispatch.mojo` on a device
image and `training/host/native_primitive_dispatch.mojo` on the host image.
Both run `neural_rng_host` over the same six integer and two float words the
former `neural_rng` Python entry of the same image unpacked from two lists,
in the same neural context, so the stream is the same function of
(seed, stream, element index) it was.

The initializer scalars (mojolearn.nn.init's gain, fans and bounds, lane
w682) are IEEE binary64 with +, *, / and the hardware square root (correctly
rounded, as `packaging/portable_math` `mojolearn_sqrt` is on both wheel
baselines). The one product that feeds an add is pinned so no build
contracts it: the bound is the value the binary64 sequence gives.

Nothing here loops over values: a draw is one launch whose kernel is parallel
over elements (`core/philox_neural.mojo`), so there is nothing to split.
"""
from std.math import sqrt
from checks.numerics import pinned_mul_f64
from core.entry_table import EntryRef, entry_ref_call
from training.samba_entry_table import SAMBA_PRIM_NEURAL_RNG

comptime GENERATOR_UNIFORM = 0
comptime GENERATOR_NORMAL = 1
comptime GENERATOR_DROPOUT = 2
comptime GENERATOR_DROPOUT_BACKWARD = 3
# One past the last stream id: the counter value that records exhaustion.
comptime GENERATOR_STREAMS = 4294967296


struct GeneratorDrawRequest(Copyable, Movable):
    """One draw: the resolved entry, the written and the read buffer, and the
    eight words of primitive operation 6."""

    var entry: EntryRef
    var target: Int
    var source: Int
    var count: Int
    var offset: Int
    var seed_low: Int
    var seed_high: Int
    var stream: Int
    var kind: Int
    var a: Float64
    var b: Float64

    def __init__(out self, entry: EntryRef, target: Int, source: Int, count: Int, offset: Int,
                 seed_low: Int, seed_high: Int, stream: Int, kind: Int, a: Float64, b: Float64):
        self.entry = entry
        self.target = target
        self.source = source
        self.count = count
        self.offset = offset
        self.seed_low = seed_low
        self.seed_high = seed_high
        self.stream = stream
        self.kind = kind
        self.a = a
        self.b = b


def generator_draw_run(request: GeneratorDrawRequest) raises -> Int:
    """The draw. The caller keeps both buffers alive past the call."""
    generator_index_check(request.offset, request.count)
    var addresses: Array[Int, 2] = [request.target, request.source]
    var ints: Array[Int, 6] = [request.count, request.offset, request.seed_low, request.seed_high,
                               request.stream, request.kind]
    var floats: Array[Float64, 2] = [request.a, request.b]
    return entry_ref_call(request.entry, SAMBA_PRIM_NEURAL_RNG, addresses, ints, floats)


def generator_index_check(offset: Int, count: Int) raises:
    """The draw kernels (core/philox_neural.mojo) carry n and the element index offset + i as Int32 words; an
    offset past them wrapped to a negative index and drew other elements of the stream without a word (lane
    oracle-G2b, 2026-12-04). Refused here, before the draw, on every image."""
    if offset + count > 2147483647:
        raise Error("mojolearn neural rng: offset + n must be at most 2^31 - 1, got " + String(offset + count))


def generator_stream_next(counter: Int) raises -> Int:
    """The stream id a draw consumes at `counter`; the caller stores
    `counter + 1`."""
    if counter >= GENERATOR_STREAMS:
        raise Error("RuntimeError: Generator: the stream counter is exhausted")
    if counter < 0:
        raise Error("Generator: counter must be nonnegative")
    return counter


def generator_sqrt(x: Float64) raises -> Float64:
    if x < 0:
        raise Error("Generator initializer: math domain error")
    return sqrt(x)


def generator_div(numerator: Float64, denominator: Float64) raises -> Float64:
    if denominator == 0:
        raise Error("ZeroDivisionError: float division by zero")
    return numerator / denominator


# THE INITIALIZER SCALARS OF mojolearn.nn.init (lane w682, 2026-12-22; docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md task
# I): torch 2.14.1 torch/nn/init.py (read, never run) `calculate_gain`, `_calculate_fan_in_and_fan_out`,
# `_calculate_correct_fan`, and the std / bound of `xavier_*_` and `kaiming_*_`, in torch's order of operations, in
# binary64. Each is computed ONCE per nn.init call, before its one draw (training/nn_init_run.mojo); nothing here loops
# over values. Lane w682 (finding 2): the Generator's own initializer methods (kaiming_uniform with a=None meaning
# sqrt(5), xavier_uniform, kaiming_normal, xavier_normal) were second public names of these draws and are deleted
# (docs/TOMBSTONES.md W682_GENERATOR_INITIALIZER_METHODS); their None defaults (a = sqrt 5, gain = sqrt 2) are gone
# from these bodies, which now take the gain as torch's functions compute it. BITS CHANGE for the xavier scale (sqrt(3)
# times the deviation, torch's order, was gain * sqrt(6 / fan)) on every column together.

#: `calculate_gain`'s nonlinearity codes (core/schema/functions/nn_init.json "nonlinearity" spellings, in torch's
#: list order): the linear and convolution functions and 'sigmoid' have gain 1.
comptime GENERATOR_NL_LINEAR = 0
comptime GENERATOR_NL_CONV1D = 1
comptime GENERATOR_NL_CONV2D = 2
comptime GENERATOR_NL_CONV3D = 3
comptime GENERATOR_NL_CONV_TRANSPOSE1D = 4
comptime GENERATOR_NL_CONV_TRANSPOSE2D = 5
comptime GENERATOR_NL_CONV_TRANSPOSE3D = 6
comptime GENERATOR_NL_SIGMOID = 7
comptime GENERATOR_NL_TANH = 8
comptime GENERATOR_NL_RELU = 9
comptime GENERATOR_NL_LEAKY_RELU = 10
comptime GENERATOR_NL_SELU = 11
#: `_calculate_correct_fan`'s modes (the schema's "mode" spellings, folded to lower case as torch's mode.lower())
comptime GENERATOR_FAN_IN = 0
comptime GENERATOR_FAN_OUT = 1


def generator_gain(nonlinearity: Int, has_param: Bool, param: Float64) raises -> Float64:
    """torch.nn.init.calculate_gain(nonlinearity, param): 1 for the linear and convolution functions and 'sigmoid',
    5 / 3 for 'tanh', sqrt(2) for 'relu', sqrt(2 / (1 + negative_slope^2)) for 'leaky_relu' (negative_slope = param,
    0.01 when no param is given), 3 / 4 for 'selu'. `param` is read by 'leaky_relu' only, as torch reads it (the schema
    refused a value that is no number in torch's words). Once per call."""
    if nonlinearity >= GENERATOR_NL_LINEAR and nonlinearity <= GENERATOR_NL_SIGMOID:
        return 1.0
    if nonlinearity == GENERATOR_NL_TANH:
        return generator_div(5.0, 3.0)
    if nonlinearity == GENERATOR_NL_RELU:
        return generator_sqrt(2.0)
    if nonlinearity == GENERATOR_NL_LEAKY_RELU:
        var slope = param if has_param else 0.01
        var square = pinned_mul_f64(slope, slope)
        return generator_sqrt(generator_div(2.0, Float64(1.0) + square))
    if nonlinearity == GENERATOR_NL_SELU:
        return generator_div(3.0, 4.0)
    raise Error("ValueError: Unsupported nonlinearity code " + String(nonlinearity))


def generator_fans(dims: List[Int], mut fan_in: Int, mut fan_out: Int) raises:
    """torch's `_calculate_fan_in_and_fan_out`: fan_in = size(1) times the receptive field (the product of the sizes
    past the second), fan_out = size(0) times it; refused for fewer than two dimensions in torch's words."""
    if len(dims) < 2:
        raise Error("ValueError: Fan in and fan out can not be computed for tensor with fewer than 2 dimensions")
    var receptive = 1
    for k in range(2, len(dims)):  # small-loop(the tensor's axes past the second: at most 6)
        receptive *= dims[k]
    fan_in = dims[1] * receptive
    fan_out = dims[0] * receptive


def generator_correct_fan(dims: List[Int], mode: Int) raises -> Int:
    """torch's `_calculate_correct_fan`: fan_in for 'fan_in', fan_out for 'fan_out' (any other spelling was refused by
    the schema in torch's words, "Mode ... not supported, please use one of ['fan_in', 'fan_out']")."""
    var fan_in = 0
    var fan_out = 0
    generator_fans(dims, fan_in, fan_out)
    return fan_in if mode == GENERATOR_FAN_IN else fan_out


def generator_kaiming_normal_std(gain: Float64, fan: Float64) raises -> Float64:
    """kaiming's deviation, torch's `std = gain / math.sqrt(fan)` (kaiming_normal_ draws N(0, std))."""
    return generator_div(gain, generator_sqrt(fan))


def generator_kaiming_uniform_bound(gain: Float64, fan: Float64) raises -> Float64:
    """kaiming_uniform_'s bound, torch's `bound = math.sqrt(3.0) * std` with std = gain / sqrt(fan)."""
    return generator_sqrt(3.0) * generator_kaiming_normal_std(gain, fan)


def generator_xavier_scale(uniform: Bool, gain: Float64, fan: Float64) raises -> Float64:
    """xavier's deviation, torch's `std = gain * math.sqrt(2.0 / float(fan_in + fan_out))` (xavier_normal_), and
    for the uniform bound `math.sqrt(3.0) * std` (xavier_uniform_); fan is fan_in + fan_out."""
    var deviation = gain * generator_sqrt(generator_div(2.0, fan))
    if uniform:
        return generator_sqrt(3.0) * deviation
    return deviation


def generator_uniform_span(low: Float32, high: Float32) raises -> Float32:
    var span = Float32(Float64(high) - Float64(low))
    if not (span >= 0):
        raise Error("Generator.uniform: high must be >= low")
    return span


def generator_dropout_scale(probability: Float32) raises -> Float32:
    if not (probability >= 0 and probability < 1):
        raise Error("Generator.dropout: p must be in [0, 1)")
    return Float32(Float64(1) / (Float64(1) - Float64(probability)))
