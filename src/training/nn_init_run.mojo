# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MOJOLEARN.NN.INIT, THE BODIES (lane w682, 2026-12-22; docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md task I, T7 and
finding 2): torch.nn.init's functions (torch 2.14.1 torch/nn/init.py, read, never run) with torch's argument order and
defaults (core/schema/functions/nn_init.json), on the training Generator's stream.

THE TABLE. Operations 19 .. 33 of mojolearn.training.functions.v1 (training/fn_entry_nn2b.mojo dispatches them here,
`nn_init_call`; the route row training/function_rows_nn2b.mojo lends the column's primitive table at address 4):
  19 uniform_  20 normal_  21 trunc_normal_  22 constant_  23 ones_  24 zeros_  25 eye_  26 dirac_
  27 xavier_uniform_  28 xavier_normal_  29 kaiming_uniform_  30 kaiming_normal_  31 orthogonal_  32 sparse_
  33 calculate_gain
THE REQUEST (the table's descriptor words): address 0 the tensor (float32: a float64 or column-major tensor is lent a
float32 buffer by the core, not converted in, and written back after the call: the schema's "inplace" "overwrite"),
ints 0 .. 8 its rank and extents, int 9 the Generator's C handle (0: generator=None), 10 mode (0 'fan_in', 1
'fan_out'), 11 nonlinearity (training/generator_draw_run.mojo GENERATOR_NL_*), 12 dirac_'s groups, 13 calculate_gain's
param / kaiming_*_'s a given (not None); floats 0 .. 3 the function's numbers in its signature order (uniform_ a, b;
normal_ mean, std; trunc_normal_ mean, std, a, b; constant_ val; xavier_* gain; kaiming_* a; orthogonal_ gain; sparse_
sparsity, std; calculate_gain param).

IN PLACE. Each function writes the caller's tensor, as torch's do (the trailing underscore), through the generic in-place
array of the function call (core/function_call.mojo `inplace`, the form clip_grad_norm_ uses), declared `overwrite`
(lane w682a): every element is written and none read, so a float64 tensor is NOT cast in (only its shape and dtype are
read: no conversion of values about to be overwritten, and no refusal of an uninitialised np.empty / torch.empty
buffer whose garbage words overflow float32); the float32 values are written back once. The values are also answered
as the RESULT field "result" (torch returns the tensor). That one copy per call is KEPT, not a duplicate: R, MATLAB
and Lean hold values, not writable buffers (copy on modify), so the returned array is the only answer those languages
see, and verify digests it (the function verify runner digests the RESULT, not the caller's arrays).

A DEVICE TENSOR (lane w701a; torch.nn.init on a CUDA tensor). int 14 the tensor's dtype word: with the device bit
(core/function_call.mojo `_device_views`: a contiguous float32 tensor on this library's device 0) address 0 is device
memory. The kernels run as for a host tensor, their words are copied device to device into the tensor (`_land`, or the
draw's own launch, `_draw`), and the RESULT's field is a copy of them in device memory of its own (lane w923), brought to
the host only when it is read there. The values are the host tensor's, bit for bit. The CPU library never sees one (the core refuses it).

THE STREAM. A draw consumes the next stream of the Generator given as `generator` (`generator_take_streams`: as one of
its own uniform / normal calls would; sparse_ two, its values and its zero rows), from element 0. generator=None is
the process's default generator (core/default_stream.mojo; lane w710a): the model group's fixed seed of
core/seed_none.mojo and a stream number that moves on by the call's draws, as torch's default generator moves on, so
two layers of one shape differ and a program draws the same on every run (Andrew, 2026-12-22: defaults are
deterministic). Its order is the order of the calls, whatever thread each is on. The
VALUES are this library's Philox stream's
(core/philox_neural.mojo), not torch's bits; the distributions, bounds, fans and gains are torch's, the
same bits on every column for one Generator.

ONE BODY. uniform_ / normal_ and the xavier / kaiming forms draw through `generator_draw_run` (the Generator's own RUN on
the column's primitive table, the call Generator.uniform makes); trunc_normal_, orthogonal_ and sparse_ launch the same
stream cells (`neural_uniform_at`, `neural_normal_at`, `neural_unit_at`) in their own one-pass kernels, so the draw and
the step after it stay on the column's device: on a GPU column nothing is read back between them. orthogonal_'s QR is the
library's one QR (x_decomp/qr_sliced_host.mojo / qr_sliced_device.mojo, LAPACK's geqrf / orgqr in the pinned sliced
order, the same bits on every column) with torch's sign rule (Q times the sign of R's diagonal). trunc_normal_ is
torch's inverse-CDF method with the library's one normal CDF and quantile (checks/numerics.mojo `identical_ndtr`,
`identical_ndtri`: torch writes the quantile as erfinv(2p - 1) * sqrt(2); there is one quantile body here, so no second
erfinv). constant_ / ones_ / zeros_ / eye_ / dirac_ draw nothing: one parallel pass of the pattern's cell, a host pass on
the CPU column and one kernel on a GPU column (lane w682a: was a host pass on every column, a host step inside a GPU
call).

CARE. Per call: the scalars (gain, fan, bound, the CDF ends, the zero count) once, one draw or one launch sequence, one
copy into the RESULT; no per-element call, lookup or allocation; every element loop is a parallel cell (host_launch on
the CPU column, one kernel on a GPU column). sparse_'s zero rows are each element's rank among its column's keys
(rows compares per element, parallel over the elements: the same on every column, no sort).
"""
from std.math import isfinite
from std.memory import unsafe_memcpy
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import ftz, identical_mul, identical_mul_add, identical_ndtr, identical_ndtri, pinned_mul_f64
from core.default_stream import default_stream_take
from core.device_lent import LentAnswers, device_words_copy
from core.device_write import device_write, on_device
from core.entry_table import EntryRef
from core.fn_entry_kit import FnIntPtr, FnF64Ptr, FnResult, fn_array
from core.host_ran import HOST_RAN_REPORTS
from core.result_array import result_ran_on_cpu
from core.host_column import host_launch, launch_count
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_text import schema_float_repr
from core.native_descriptor_abi import NativeDescriptorCall
from core.philox_neural import (
    neural_rng_admit, neural_rng_kernel, neural_uniform_at, neural_normal_at, neural_unit_at, NRNG_TPB, NRNG_UNIFORM,
    NRNG_NORMAL,
)
from core.seed_none import seed_of_none, SEED_NONE_MODEL
from training.generator_draw_run import (
    GeneratorDrawRequest, generator_draw_run, generator_index_check, generator_uniform_span, generator_div,
    generator_sqrt, generator_gain, generator_fans, generator_correct_fan, generator_kaiming_normal_std,
    generator_kaiming_uniform_bound, generator_xavier_scale, generator_stream_next, GENERATOR_UNIFORM, GENERATOR_NORMAL,
)
from training.generator_streams import generator_take_streams
from core.session_context import sequence_ctx
from x_decomp.qr_sliced_host import qs_geqrf_host, qs_orgqr_host
from x_decomp.qr_sliced_device import qs_geqrf_device, qs_geqrf_words, qs_orgqr_device, qs_orgqr_words

# ---- the functions, in the table's order (operation = NN_INIT_FIRST_OPERATION + index; training/fn_entry_nn2b.mojo)
comptime NN_INIT_UNIFORM = 0
comptime NN_INIT_NORMAL = 1
comptime NN_INIT_TRUNC_NORMAL = 2
comptime NN_INIT_CONSTANT = 3
comptime NN_INIT_ONES = 4
comptime NN_INIT_ZEROS = 5
comptime NN_INIT_EYE = 6
comptime NN_INIT_DIRAC = 7
comptime NN_INIT_XAVIER_UNIFORM = 8
comptime NN_INIT_XAVIER_NORMAL = 9
comptime NN_INIT_KAIMING_UNIFORM = 10
comptime NN_INIT_KAIMING_NORMAL = 11
comptime NN_INIT_ORTHOGONAL = 12
comptime NN_INIT_SPARSE = 13
comptime NN_INIT_CALCULATE_GAIN = 14
comptime NN_INIT_FUNCTIONS = 15

# ---- the request's words (module note)
comptime _A_TENSOR = 0
comptime _A_PRIM = 4
comptime _Q_RANK = 0
comptime _Q_GENERATOR = 9
comptime _Q_MODE = 10
comptime _Q_NONLINEARITY = 11
comptime _Q_GROUPS = 12
comptime _Q_PARAM_GIVEN = 13
comptime _Q_DTYPE = 14  # the tensor's dtype word (core/device_write.mojo `on_device`: address 0 is device memory)

# ---- the host pattern fills (`_pattern_cell`)
comptime _FILL_CONSTANT = 0
comptime _FILL_EYE = 1
comptime _FILL_DIRAC = 2

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _DevP = MutPointer[Float32, MutAnyOrigin]


@fieldwise_init
struct NnInitStream(Copyable, Movable):
    """Where one nn.init call draws from (module note, THE STREAM): `handle` the caller's Generator (0: None); a
    `fixed` stream is the native check's own (seed, first) and takes nothing. `take` runs once per call, just before
    its draw, so a refused call consumes no stream."""
    var handle: Int
    var fixed: Bool
    var seed: UInt64
    var first: Int

    def take(mut self, count: Int) raises:
        if self.fixed:
            return
        if self.handle == 0:
            # generator=None: the process's default sequence (core/default_stream.mojo), consumed as a caller's
            # Generator(0) is, so two layers of one shape differ and every run draws the same
            self.seed = seed_of_none(SEED_NONE_MODEL, String("mojolearn.nn.init"))
            self.first = default_stream_take(count)
            _ = generator_stream_next(self.first + count - 1)  # (the call's last stream exists, or it is refused)
            return
        var seed = UInt64(0)
        var first = 0
        generator_take_streams(self.handle, count, seed, first)
        self.seed = seed
        self.first = first

    def seed_low(self) -> Int:
        return Int(self.seed & UInt64(0xFFFFFFFF))

    def seed_high(self) -> Int:
        return Int((self.seed >> 32) & UInt64(0xFFFFFFFF))


struct NnInitTarget(ImplicitlyCopyable, Movable):
    """Where one nn.init call's values go: `device` 0, a host tensor: `host` is its n float32 words. Else `device` is the
    address of the caller's tensor in device memory, and `host` that of the RESULT's own n words, in DEVICE memory too (lane
    w923; module note, A DEVICE TENSOR): no body writes it from the host."""
    var host: Int
    var device: Int

    @implicit
    def __init__(out self, host: Int):
        self.host = host
        self.device = 0

    def __init__(out self, host: Int, device: Int):
        self.host = host
        self.device = device


def _count(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(the tensor's axes: at most 8)
        n *= dims[k]
    return n


def _blocks(n: Int) -> Int:
    return (n + NRNG_TPB - 1) // NRNG_TPB


def _land(ctx: DeviceContext, mut dev: DeviceBuffer[DType.float32], dst: NnInitTarget, n: Int) raises:
    """The n words a GPU column's kernels left in `dev` handed over, once per call: into the caller's DEVICE tensor when
    one is given (module note, A DEVICE TENSOR: one device-to-device copy after the publishing pass, NaN words only, in
    `identical`) and into the RESULT's own device words (lane w923: were downloaded into its host words), else into the
    host words; one synchronize at the end. The caller names `dev` after this call."""
    if dst.device != 0:
        device_write[DType.float32](ctx, dev, dst.device, n, MEMBER_F32)
        device_words_copy(ctx, dst.host, dst.device, n)  # (waits)
        return
    ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=dst.host), src_buf=dev)
    ctx.synchronize()


def _draw_launch(ctx: DeviceContext, mut dev: DeviceBuffer[DType.float32], mut unread: DeviceBuffer[DType.float32],
                 n: Int, kind: Int, a: Float32, b: Float32, rng: NnInitStream) raises:
    """The Generator's draw itself (core/philox_neural.mojo `neural_rng_kernel`, the kernel the column's primitive
    launches for Generator.uniform / normal) into `dev` on `ctx`, from element 0 of stream rng.first, so the step after
    it reads the draw on the device. `unread`: the kernel's dropout input, which these kinds do not read."""
    ctx.enqueue_function[neural_rng_kernel](
        dev.unsafe_ptr(), unread.unsafe_ptr(), Int32(n), Int32(0), UInt32(rng.seed_low()).cast[DType.int32](),
        UInt32(rng.seed_high()).cast[DType.int32](), UInt32(rng.first).cast[DType.int32](), Int32(kind), a, b,
        grid_dim=(_blocks(n), 1, 1), block_dim=(NRNG_TPB, 1, 1),
    )


def _draw(prim: EntryRef, dst: NnInitTarget, n: Int, kind: Int, a: Float64, b: Float64, rng: NnInitStream) raises:
    """One draw of the Generator's RUN (`generator_draw_run`, the request Generator.uniform / normal builds) into the n
    float32 words at `dst.host`, from element 0 of stream rng.first; for a caller's device tensor the same kernel on this
    module's context (`_draw_launch`), its words landed there too."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if dst.device != 0:
            generator_index_check(0, n)
            _ = neural_rng_admit(n, 0, rng.seed_low(), rng.seed_high(), rng.first,
                                 NRNG_UNIFORM if kind == GENERATOR_UNIFORM else NRNG_NORMAL, Float32(a), Float32(b))
            var ctx = sequence_ctx()
            var dev = ctx.enqueue_create_buffer[DType.float32](n)
            var unread = ctx.enqueue_create_buffer[DType.float32](1)
            _draw_launch(ctx, dev, unread, n, NRNG_UNIFORM if kind == GENERATOR_UNIFORM else NRNG_NORMAL, Float32(a),
                         Float32(b), rng)
            _land(ctx, dev, dst, n)
            _ = dev^  # named after the launch and the copies that read them (AGENTS.md part 6)
            _ = unread^
            return
    var scratch = List[Float32](length=1, fill=Float32(0))
    var request = GeneratorDrawRequest(prim, dst.host, Int(scratch.unsafe_ptr()), n, 0, rng.seed_low(),
                                       rng.seed_high(), rng.first, kind, a, b)
    _ = generator_draw_run(request)
    _ = len(scratch)  # read through its address above


# ---------------------------------------------------------------- uniform_, normal_


def nn_init_uniform(prim: EntryRef, dst: NnInitTarget, n: Int, low: Float64, high: Float64,
                    mut rng: NnInitStream) raises:
    """uniform_(tensor, a=0.0, b=1.0, generator=None): U(a, b), torch's range refusal first."""
    if not (low <= high):
        raise Error("RuntimeError: uniform_ expects to return a [from, to) range, but found from="
                    + schema_float_repr(low) + " > to=" + schema_float_repr(high))
    var lo = Float32(low)
    var span = generator_uniform_span(lo, Float32(high))
    if not isfinite(span):
        # lane w682a: torch's uniform_ refuses a range wider than its dtype (aten's check of to - from against
        # std::numeric_limits<float>::max()); the float32 span was +inf here and every draw infinite
        raise Error("RuntimeError: uniform_ expects to-from <= std::numeric_limits<float>::max(), but found to="
                    + schema_float_repr(high) + " and from=" + schema_float_repr(low)
                    + " which result in to-from to exceed the limit")
    if n == 0:
        return
    rng.take(1)
    _draw(prim, dst, n, GENERATOR_UNIFORM, Float64(lo), Float64(span), rng)


def nn_init_normal(prim: EntryRef, dst: NnInitTarget, n: Int, mean: Float64, std: Float64,
                   mut rng: NnInitStream) raises:
    """normal_(tensor, mean=0.0, std=1.0, generator=None): N(mean, std^2), torch's refusal of a negative std."""
    if not (std >= 0.0):
        raise Error("RuntimeError: normal expects std >= 0.0, but found std " + schema_float_repr(std))
    if n == 0:
        return
    rng.take(1)
    _draw(prim, dst, n, GENERATOR_NORMAL, Float64(Float32(mean)), Float64(Float32(std)), rng)


# ---------------------------------------------------------------- trunc_normal_


@always_inline
def nn_init_trunc_cell(dst: _DevP, i: Int, n: Int, seed_lo: UInt32, seed_hi: UInt32, stream: UInt32, lo: Float32,
                       span: Float32, sd: Float32, mean: Float32, a: Float32, b: Float32):
    """Element i of trunc_normal_: p uniform in [Phi(a'), Phi(b')) (the stream's uniform word, `neural_uniform_at`),
    the normal quantile of p, times std plus mean (one multiply-add), clamped to [a, b] (a NaN stays NaN, as clamp_)."""
    if i >= n:
        return
    var p = neural_uniform_at(seed_lo, seed_hi, stream, i, lo, span)
    var v = ftz(identical_mul_add(sd, ftz(identical_ndtri(p)), mean))
    if v < a:
        v = a
    if v > b:
        v = b
    dst.unsafe_store(i, v)


def nn_init_trunc_kernel(dst: _DevP, n_in: Int32, seed_lo_in: Int32, seed_hi_in: Int32, stream_in: Int32, lo: Float32,
                         span: Float32, sd: Float32, mean: Float32, a: Float32, b: Float32):
    nn_init_trunc_cell(dst, Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), Int(n_in),
                       seed_lo_in.cast[DType.uint32](), seed_hi_in.cast[DType.uint32](),
                       stream_in.cast[DType.uint32](), lo, span, sd, mean, a, b)


def nn_init_trunc_far(mean: Float64, std: Float64, a: Float64, b: Float64) -> Bool:
    """torch's warning test in `_no_grad_trunc_normal_`: `(mean < a - 2 * std) or (mean > b + 2 * std)`, in binary64
    (the product pinned: it feeds a subtraction). Once per call."""
    var two_std = pinned_mul_f64(2.0, std)
    return mean < a - two_std or mean > b + two_std


def nn_init_trunc_normal(dst: NnInitTarget, n: Int, mean: Float64, std: Float64, a: Float64, b: Float64,
                         mut rng: NnInitStream) raises:
    """trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0, generator=None), torch's method: l = Phi((a - mean) /
    std), u = Phi((b - mean) / std) (Python's float division refuses std 0 in its words), the uniform draw on
    [l, u) (torch: [2l - 1, 2u - 1), its range refusal when a > b), the quantile, std, mean and the clamp."""
    var za = generator_div(a - mean, std)
    var zb = generator_div(b - mean, std)
    var l = identical_ndtr(Float32(za))
    var u = identical_ndtr(Float32(zb))
    if not (l <= u):
        raise Error("RuntimeError: uniform_ expects to return a [from, to) range, but found from="
                    + schema_float_repr(2.0 * Float64(l) - 1.0) + " > to=" + schema_float_repr(2.0 * Float64(u) - 1.0))
    var span = generator_uniform_span(l, u)
    if n == 0:
        return
    rng.take(1)
    generator_index_check(0, n)
    _ = neural_rng_admit(n, 0, rng.seed_low(), rng.seed_high(), rng.first, NRNG_UNIFORM, l, span)
    var sd = Float32(std)
    var mu = Float32(mean)
    var fa = Float32(a)
    var fb = Float32(b)
    var lo32 = UInt32(rng.seed_low())
    var hi32 = UInt32(rng.seed_high())
    var s32 = UInt32(rng.first)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var out_at = _DevP(unsafe_from_address=dst.host)

        def _cell(gid_: Int) {imm out_at, imm n, imm lo32, imm hi32, imm s32, imm l, imm span, imm sd, imm mu, imm fa,
                              imm fb}:
            nn_init_trunc_cell(out_at, gid_, n, lo32, hi32, s32, l, span, sd, mu, fa, fb)

        # (lane w944a: the launches of this file stated 0 to host_launch; one element's scalar operations: a counter
        # generator's block is some hundred, the truncated normal's inverse as many again)
        host_launch(_cell, launch_count((_blocks(n), 1, 1), (NRNG_TPB, 1, 1)), 256)
    else:
        var ctx = sequence_ctx()
        var dev = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_function[nn_init_trunc_kernel](
            dev.unsafe_ptr(), Int32(n), lo32.cast[DType.int32](), hi32.cast[DType.int32](), s32.cast[DType.int32](),
            l, span, sd, mu, fa, fb, grid_dim=(_blocks(n), 1, 1), block_dim=(NRNG_TPB, 1, 1),
        )
        _land(ctx, dev, dst, n)
        _ = dev^  # named after the copy that reads it (AGENTS.md part 6)


# ---------------------------------------------------------------- constant_, ones_, zeros_, eye_, dirac_


@always_inline
def _pattern_cell[kind: Int](dst: _DevP, i: Int, n: Int, value: Float32, cols: Int, spatial: Int, center: Int,
                             channels: Int, per_group: Int, min_dim: Int):
    """Element i of a known pattern: the constant; eye_'s 1 where row == column; dirac_'s 1 at
    tensor[g * per_group + d, d, center] for d < min_dim (torch's loops, as one test per element). `kind` is a
    compile-time choice (one kernel per pattern: AGENTS.md part 6, no run-time choice of formula inside a kernel)."""
    if i >= n:
        return
    var v = value
    comptime if kind == _FILL_EYE:
        var r = i // cols
        v = Float32(1.0) if r == i - r * cols else Float32(0.0)
    elif kind == _FILL_DIRAC:
        v = Float32(0.0)
        if per_group > 0:
            var o = i // (channels * spatial)
            var rest = i - o * channels * spatial
            var ch = rest // spatial
            var d = o - (o // per_group) * per_group
            if rest - ch * spatial == center and ch == d and d < min_dim:
                v = Float32(1.0)
    dst.unsafe_store(i, v)


def _pattern_kernel[kind: Int](dst: _DevP, n_in: Int32, value: Float32, cols_in: Int32, spatial_in: Int32,
                               center_in: Int32, channels_in: Int32, per_group_in: Int32, min_dim_in: Int32):
    _pattern_cell[kind](dst, Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), Int(n_in), value, Int(cols_in),
                        Int(spatial_in), Int(center_in), Int(channels_in), Int(per_group_in), Int(min_dim_in))


def _pattern[kind: Int](dst: NnInitTarget, n: Int, value: Float32, cols: Int, spatial: Int, center: Int,
                        channels: Int, per_group: Int, min_dim: Int) raises:
    """`_pattern_cell` over the caller's n words, nothing drawn: one parallel host pass on the CPU column; on a GPU
    column one kernel and one copy of the answer into the caller's words (lane w682a: was a host pass on every
    column, a host step inside a GPU call: AGENTS.md "The GPU path")."""
    if n == 0:
        return
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var out_at = _DevP(unsafe_from_address=dst.host)

        def _cell(gid_: Int) {imm out_at, imm n, imm value, imm cols, imm spatial, imm center, imm channels,
                              imm per_group, imm min_dim}:
            _pattern_cell[kind](out_at, gid_, n, value, cols, spatial, center, channels, per_group, min_dim)

        host_launch(_cell, launch_count((_blocks(n), 1, 1), (NRNG_TPB, 1, 1)), 16)
    else:
        var ctx = sequence_ctx()
        var dev = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_function[_pattern_kernel[kind]](
            dev.unsafe_ptr(), Int32(n), value, Int32(cols), Int32(spatial), Int32(center), Int32(channels),
            Int32(per_group), Int32(min_dim), grid_dim=(_blocks(n), 1, 1), block_dim=(NRNG_TPB, 1, 1),
        )
        _land(ctx, dev, dst, n)
        _ = dev^  # named after the copy that reads it (AGENTS.md part 6)


def nn_init_fill(dst: NnInitTarget, n: Int, value: Float32) raises:
    """constant_(tensor, val), ones_(tensor), zeros_(tensor)."""
    _pattern[_FILL_CONSTANT](dst, n, value, 1, 1, 0, 1, 0, 0)


def nn_init_eye(dst: NnInitTarget, dims: List[Int]) raises:
    """eye_(tensor): the identity of a 2-D tensor (torch.eye(*shape)), torch's refusal of another rank."""
    if len(dims) != 2:
        raise Error("ValueError: Only tensors with 2 dimensions are supported")
    _pattern[_FILL_EYE](dst, dims[0] * dims[1], Float32(0.0), max(dims[1], 1), 1, 0, 1, 0, 0)


def nn_init_dirac(dst: NnInitTarget, dims: List[Int], groups: Int) raises:
    """dirac_(tensor, groups=1): a 3-, 4- or 5-D tensor zeroed, then tensor[g * per_group + d, d, center] = 1 for
    every group g and d < min(per_group, size(1)), per_group = size(0) // groups; torch's refusals (Python's modulo:
    groups 0, and a size(0) that groups does not divide; a negative groups that divides it leaves zeros, as torch's
    empty range(groups))."""
    var rank = len(dims)
    if rank < 3 or rank > 5:
        raise Error("ValueError: Only tensors with 3, 4, or 5 dimensions are supported")
    if groups == 0:
        raise Error("ZeroDivisionError: integer modulo by zero")
    var magnitude = groups if groups > 0 else -groups
    if dims[0] - (dims[0] // magnitude) * magnitude != 0:
        raise Error("ValueError: dim 0 must be divisible by groups")
    var per_group = dims[0] // magnitude if groups > 0 else 0
    var spatial = 1
    var center = 0
    for k in range(2, rank):  # small-loop(the spatial axes: at most 3)
        center = center * dims[k] + dims[k] // 2
        spatial *= dims[k]
    var n = _count(dims)
    _pattern[_FILL_DIRAC](dst, n, Float32(0.0), 1, max(spatial, 1), center, max(dims[1], 1), per_group,
                          min(per_group, dims[1]))


# ---------------------------------------------------------------- xavier_*, kaiming_*


def nn_init_xavier(prim: EntryRef, dst: NnInitTarget, dims: List[Int], gain: Float64, uniform: Bool,
                   mut rng: NnInitStream) raises:
    """xavier_uniform_(tensor, gain=1.0, generator=None) U(-a, a), a = sqrt(3) gain sqrt(2 / (fan_in + fan_out));
    xavier_normal_ N(0, std^2), std = gain sqrt(2 / (fan_in + fan_out)) (`generator_xavier_scale`)."""
    var fan_in = 0
    var fan_out = 0
    generator_fans(dims, fan_in, fan_out)
    var scale = generator_xavier_scale(uniform, gain, Float64(fan_in + fan_out))
    var n = _count(dims)
    if uniform:
        nn_init_uniform(prim, dst, n, Float64(-Float32(scale)), Float64(Float32(scale)), rng)
    else:
        nn_init_normal(prim, dst, n, 0.0, scale, rng)


def nn_init_kaiming(prim: EntryRef, dst: NnInitTarget, dims: List[Int], has_a: Bool, a: Float64, mode: Int,
                    nonlinearity: Int, uniform: Bool, mut rng: NnInitStream) raises:
    """kaiming_uniform_(tensor, a=0, mode='fan_in', nonlinearity='leaky_relu', generator=None) U(-bound, bound),
    bound = sqrt(3) gain / sqrt(fan); kaiming_normal_ N(0, std^2), std = gain / sqrt(fan); gain = calculate_gain(
    nonlinearity, a), fan the mode's (`generator_correct_fan`). A tensor with a zero extent is left as it is (torch's
    early return, before the fan's refusal of fewer than two dimensions). `has_a` False is torch's a=None, which
    calculate_gain reads as its param None (the slope 0.01; lane w682a: was refused)."""
    var n = _count(dims)
    if n == 0:
        return
    var fan = generator_correct_fan(dims, mode)
    var gain = generator_gain(nonlinearity, has_a, a)
    if uniform:
        var bound = generator_kaiming_uniform_bound(gain, Float64(fan))
        nn_init_uniform(prim, dst, n, Float64(-Float32(bound)), Float64(Float32(bound)), rng)
    else:
        nn_init_normal(prim, dst, n, 0.0, generator_kaiming_normal_std(gain, Float64(fan)), rng)


# ---------------------------------------------------------------- orthogonal_


@always_inline
def nn_init_orth_draw_cell(t: _DevP, i: Int, n: Int, rows: Int, cols: Int, seed_lo: UInt32, seed_hi: UInt32,
                           stream: UInt32):
    """Element i of the tall matrix T that orthogonal_ factors: the flattened (rows, cols) N(0, 1) draws (the stream's
    element r * cols + c), transposed when rows < cols (torch's flattened.t_()), so T is max(rows, cols) x
    min(rows, cols) row-major."""
    if i >= n:
        return
    var index = i
    if rows < cols:
        var c = i // rows
        index = (i - c * rows) * cols + c
    t.unsafe_store(i, neural_normal_at(seed_lo, seed_hi, stream, index, Float32(0.0), Float32(1.0)))


@always_inline
def nn_init_orth_place_cell(dst: _DevP, q: _DevP, h: _DevP, o: Int, n: Int, rows: Int, cols: Int, gain: Float32):
    """Element o = (r, c) of the result: torch's q *= sign(diag(R)) (sign 0 for a zero diagonal), q transposed back
    when rows < cols, then times gain. Q is T's (m x k, k = min(rows, cols)); R's diagonal is geqrf's h[j, j]."""
    if o >= n:
        return
    var r = o // cols
    var c = o - r * cols
    var qv: Float32
    var d: Float32
    if rows >= cols:
        qv = q.unsafe_load(r * cols + c)
        d = h.unsafe_load(c * cols + c)
    else:
        qv = q.unsafe_load(c * rows + r)
        d = h.unsafe_load(r * rows + r)
    var signed = qv if d > Float32(0.0) else (-qv if d < Float32(0.0) else Float32(0.0) * qv)
    dst.unsafe_store(o, ftz(identical_mul(signed, gain)))


def nn_init_orth_draw_kernel(t: _DevP, n_in: Int32, rows_in: Int32, cols_in: Int32, seed_lo_in: Int32,
                             seed_hi_in: Int32, stream_in: Int32):
    nn_init_orth_draw_cell(t, Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), Int(n_in), Int(rows_in),
                           Int(cols_in), seed_lo_in.cast[DType.uint32](), seed_hi_in.cast[DType.uint32](),
                           stream_in.cast[DType.uint32]())


def nn_init_orth_place_kernel(dst: _DevP, q: _DevP, h: _DevP, n_in: Int32, rows_in: Int32, cols_in: Int32,
                              gain: Float32):
    nn_init_orth_place_cell(dst, q, h, Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), Int(n_in),
                            Int(rows_in), Int(cols_in), gain)


def nn_init_orthogonal(dst: NnInitTarget, dims: List[Int], gain: Float64, mut rng: NnInitStream) raises:
    """orthogonal_(tensor, gain=1, generator=None): rows = size(0), cols = numel // rows; the QR of the N(0, 1)
    (rows, cols) matrix (of its transpose when rows < cols), Q times the sign of R's diagonal, times gain; torch's
    refusal of fewer than two dimensions; an empty tensor is left as it is."""
    if len(dims) < 2:
        raise Error("ValueError: Only tensors with 2 or more dimensions are supported")
    var n = _count(dims)
    if n == 0:
        return
    var rows = dims[0]
    var cols = n // rows
    var m = max(rows, cols)
    var k = min(rows, cols)
    rng.take(1)
    generator_index_check(0, n)
    _ = neural_rng_admit(n, 0, rng.seed_low(), rng.seed_high(), rng.first, NRNG_NORMAL, Float32(0.0), Float32(1.0))
    var lo32 = UInt32(rng.seed_low())
    var hi32 = UInt32(rng.seed_high())
    var s32 = UInt32(rng.first)
    var g = Float32(gain)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var t = List[Float32](unsafe_uninit_length=n)
        var tau = List[Float32](length=k, fill=Float32(0.0))
        var qm = List[Float32](unsafe_uninit_length=m * k)
        var tp = _DevP(unsafe_from_address=Int(t.unsafe_ptr()))
        var taup = _DevP(unsafe_from_address=Int(tau.unsafe_ptr()))
        var qp = _DevP(unsafe_from_address=Int(qm.unsafe_ptr()))
        var out_at = _DevP(unsafe_from_address=dst.host)

        def _draw_cell(gid_: Int) {imm tp, imm n, imm rows, imm cols, imm lo32, imm hi32, imm s32}:
            nn_init_orth_draw_cell(tp, gid_, n, rows, cols, lo32, hi32, s32)

        host_launch(_draw_cell, launch_count((_blocks(n), 1, 1), (NRNG_TPB, 1, 1)), 160)
        qs_geqrf_host(tp, taup, m, k)
        qs_orgqr_host(tp, taup, qp, m, k, k, k)

        def _place_cell(gid_: Int) {imm out_at, imm qp, imm tp, imm n, imm rows, imm cols, imm g}:
            nn_init_orth_place_cell(out_at, qp, tp, gid_, n, rows, cols, g)

        host_launch(_place_cell, launch_count((_blocks(n), 1, 1), (NRNG_TPB, 1, 1)), 16)
        _ = len(t)  # read through tp, taup and qp above
        _ = len(tau)
        _ = len(qm)
    else:
        var ctx = sequence_ctx()
        var dt = ctx.enqueue_create_buffer[DType.float32](n)
        var dtau = ctx.enqueue_create_buffer[DType.float32](k)
        var dq = ctx.enqueue_create_buffer[DType.float32](m * k)
        var dout = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_function[nn_init_orth_draw_kernel](
            dt.unsafe_ptr(), Int32(n), Int32(rows), Int32(cols), lo32.cast[DType.int32](), hi32.cast[DType.int32](),
            s32.cast[DType.int32](), grid_dim=(_blocks(n), 1, 1), block_dim=(NRNG_TPB, 1, 1),
        )
        # one scratch for the two: their launches run in queue order, and `_land` waits for both
        var dscr = ctx.enqueue_create_buffer[DType.float32](max(qs_geqrf_words(m, k), qs_orgqr_words(m, k)))
        qs_geqrf_device(ctx, dt, dtau, m, k, dscr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        qs_orgqr_device(ctx, dt, dtau, dq, m, k, k, k, dscr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        ctx.enqueue_function[nn_init_orth_place_kernel](
            dout.unsafe_ptr(), dq.unsafe_ptr(), dt.unsafe_ptr(), Int32(n), Int32(rows), Int32(cols), g,
            grid_dim=(_blocks(n), 1, 1), block_dim=(NRNG_TPB, 1, 1),
        )
        _land(ctx, dout, dst, n)
        _ = dscr^
        _ = dt^  # every buffer named after the last launch and the copy that read them (AGENTS.md part 6)
        _ = dtau^
        _ = dq^
        _ = dout^


# ---------------------------------------------------------------- sparse_


def nn_init_zero_count(sparsity: Float64, rows: Int) raises -> Int:
    """torch's `num_zeros = math.ceil(sparsity * rows)` and the slice `row_indices[:num_zeros]` it cuts: Python's
    words for a NaN or infinite product, a negative count counted from the end, a count past rows all of them."""
    var t = pinned_mul_f64(sparsity, Float64(rows))
    if t != t:
        raise Error("ValueError: cannot convert float NaN to integer")
    if not isfinite(t):
        raise Error("OverflowError: cannot convert float infinity to integer")
    if t >= Float64(rows):
        return rows
    if t <= -Float64(rows):
        return 0
    var count = Int(t)  # toward zero: the ceiling of a negative product
    if Float64(count) < t:
        count += 1
    if count < 0:
        count = max(rows + count, 0)
    return count


@always_inline
def nn_init_key_cell(keys: _DevP, i: Int, n: Int, seed_lo: UInt32, seed_hi: UInt32, stream: UInt32):
    """Element i's key: the uniform word of element i of sparse_'s second stream (`neural_unit_at`)."""
    if i >= n:
        return
    keys.unsafe_store(i, neural_unit_at(seed_lo, seed_hi, stream, i))


@always_inline
def nn_init_sparse_cell(dst: _DevP, keys: _DevP, i: Int, n: Int, rows: Int, cols: Int, zeros: Int):
    """Element (r, c) is zeroed when its key ranks among the `zeros` smallest of column c (ties by row: a strict total
    order, so exactly `zeros` rows of every column), torch's randperm(rows)[:num_zeros] as a rank."""
    if i >= n:
        return
    var r = i // cols
    var c = i - r * cols
    var key = keys.unsafe_load(i)
    var rank = 0
    for s in range(rows):  # the rank: rows compares of this element (the operation itself, in its parallel cell)
        var other = keys.unsafe_load(s * cols + c)
        if other < key or (other == key and s < r):
            rank += 1
    if rank < zeros:
        dst.unsafe_store(i, Float32(0.0))


def nn_init_key_kernel(keys: _DevP, n_in: Int32, seed_lo_in: Int32, seed_hi_in: Int32, stream_in: Int32):
    nn_init_key_cell(keys, Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), Int(n_in),
                     seed_lo_in.cast[DType.uint32](), seed_hi_in.cast[DType.uint32](), stream_in.cast[DType.uint32]())


def nn_init_sparse_kernel(dst: _DevP, keys: _DevP, n_in: Int32, rows_in: Int32, cols_in: Int32, zeros_in: Int32):
    nn_init_sparse_cell(dst, keys, Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), Int(n_in), Int(rows_in),
                        Int(cols_in), Int(zeros_in))


def nn_init_sparse(prim: EntryRef, dst: NnInitTarget, dims: List[Int], sparsity: Float64, std: Float64,
                   mut rng: NnInitStream) raises:
    """sparse_(tensor, sparsity, std=0.01, generator=None): a 2-D tensor drawn N(0, std^2) (the Generator's first
    stream), then ceil(sparsity * rows) rows of every column set to zero, chosen by the keys of its second stream;
    torch's refusals (another rank; normal_'s negative std)."""
    if len(dims) != 2:
        raise Error("ValueError: Only tensors with 2 dimensions are supported")
    if not (std >= 0.0):
        raise Error("RuntimeError: normal expects std >= 0.0, but found std " + schema_float_repr(std))
    var rows = dims[0]
    var cols = dims[1]
    var zeros = nn_init_zero_count(sparsity, rows)
    var n = rows * cols
    if n == 0:
        return
    rng.take(2)
    var sd = Float32(std)
    generator_index_check(0, n)
    _ = neural_rng_admit(n, 0, rng.seed_low(), rng.seed_high(), rng.first, NRNG_NORMAL, Float32(0.0), sd)
    var lo32 = UInt32(rng.seed_low())
    var hi32 = UInt32(rng.seed_high())
    var keys32 = UInt32(rng.first + 1)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _draw(prim, dst, n, GENERATOR_NORMAL, 0.0, Float64(sd), rng)
        if zeros == 0:
            return
        var keys = List[Float32](unsafe_uninit_length=n)
        var kp = _DevP(unsafe_from_address=Int(keys.unsafe_ptr()))
        var out_at = _DevP(unsafe_from_address=dst.host)

        def _key_cell(gid_: Int) {imm kp, imm n, imm lo32, imm hi32, imm keys32}:
            nn_init_key_cell(kp, gid_, n, lo32, hi32, keys32)

        host_launch(_key_cell, launch_count((_blocks(n), 1, 1), (NRNG_TPB, 1, 1)), 128)

        def _zero_cell(gid_: Int) {imm out_at, imm kp, imm n, imm rows, imm cols, imm zeros}:
            nn_init_sparse_cell(out_at, kp, gid_, n, rows, cols, zeros)

        host_launch(_zero_cell, launch_count((_blocks(n), 1, 1), (NRNG_TPB, 1, 1)), 4 * rows + 16)
        _ = len(keys)  # read through kp above
    else:
        var ctx = sequence_ctx()
        var dvalues = ctx.enqueue_create_buffer[DType.float32](n)
        var dkeys = ctx.enqueue_create_buffer[DType.float32](n)
        # the values: the Generator's normal draw itself, on this context so the zeroing reads it on the device
        _draw_launch(ctx, dvalues, dkeys, n, NRNG_NORMAL, Float32(0.0), sd, rng)
        if zeros > 0:
            ctx.enqueue_function[nn_init_key_kernel](
                dkeys.unsafe_ptr(), Int32(n), lo32.cast[DType.int32](), hi32.cast[DType.int32](),
                keys32.cast[DType.int32](), grid_dim=(_blocks(n), 1, 1), block_dim=(NRNG_TPB, 1, 1),
            )
            ctx.enqueue_function[nn_init_sparse_kernel](
                dvalues.unsafe_ptr(), dkeys.unsafe_ptr(), Int32(n), Int32(rows), Int32(cols), Int32(zeros),
                grid_dim=(_blocks(n), 1, 1), block_dim=(NRNG_TPB, 1, 1),
            )
        _land(ctx, dvalues, dst, n)
        _ = dvalues^  # named after the launches and the copy that read them (AGENTS.md part 6)
        _ = dkeys^


# ---------------------------------------------------------------- the entry's dispatch


def _primitive(a: FnIntPtr) raises -> EntryRef:
    """The column's primitive table the route row lends at address 4 (the table Generator's draws call)."""
    if a[unsafe_offset=_A_PRIM] == 0:
        raise Error("RuntimeError: mojolearn core: the nn.init entry's request lends no primitive table")
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_PRIM])[unsafe_offset=0]
    return EntryRef(call, 0)


def nn_init_call(which: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut r: FnResult) raises:
    """Function `which` (NN_INIT_*) of one call (module note: THE REQUEST): the tensor written in place, its values the
    RESULT's field 0; calculate_gain's gain, Python's float, field 0."""
    if which == NN_INIT_CALCULATE_GAIN:
        var at = r.alloc(0, List[Int]())
        _F64P(unsafe_from_address=at)[] = generator_gain(q[unsafe_offset=_Q_NONLINEARITY], q[unsafe_offset=_Q_PARAM_GIVEN] != 0, f[unsafe_offset=0])
        comptime if HOST_RAN_REPORTS:
            result_ran_on_cpu(r.fields, "the answer is one number of a name")
        return
    if which < 0 or which >= NN_INIT_FUNCTIONS:
        raise Error("RuntimeError: unknown nn.init function " + String(which))
    var t = fn_array(a, q, _A_TENSOR, _Q_RANK, -1)
    var dims = t.dims.copy()
    var n = t.count()
    var dst = NnInitTarget(t.address)
    var y = 0
    var answers = LentAnswers(on_device(q[unsafe_offset=_Q_DTYPE]))
    if answers.there:
        # lane w701a (module note, A DEVICE TENSOR): address 0 is the tensor's device memory, and the RESULT's words are
        # device words too (lane w923: were host words, one download a call)
        y = answers.alloc(r, 0, dims)
        dst = NnInitTarget(y, t.address)
    var rng = NnInitStream(q[unsafe_offset=_Q_GENERATOR], False, UInt64(0), 0)
    if which == NN_INIT_UNIFORM:
        nn_init_uniform(_primitive(a), dst, n, f[unsafe_offset=0], f[unsafe_offset=1], rng)
    elif which == NN_INIT_NORMAL:
        nn_init_normal(_primitive(a), dst, n, f[unsafe_offset=0], f[unsafe_offset=1], rng)
    elif which == NN_INIT_TRUNC_NORMAL:
        if nn_init_trunc_far(f[unsafe_offset=0], f[unsafe_offset=1], f[unsafe_offset=2], f[unsafe_offset=3]):
            # torch's warnings.warn (a UserWarning), before its draw (lane w682a: was not given)
            r.notice(1, String("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. The distribution of "
                               + "values may be incorrect."))
        nn_init_trunc_normal(dst, n, f[unsafe_offset=0], f[unsafe_offset=1], f[unsafe_offset=2], f[unsafe_offset=3], rng)
    elif which == NN_INIT_CONSTANT:
        nn_init_fill(dst, n, Float32(f[unsafe_offset=0]))
    elif which == NN_INIT_ONES:
        nn_init_fill(dst, n, Float32(1.0))
    elif which == NN_INIT_ZEROS:
        nn_init_fill(dst, n, Float32(0.0))
    elif which == NN_INIT_EYE:
        nn_init_eye(dst, dims)
    elif which == NN_INIT_DIRAC:
        nn_init_dirac(dst, dims, q[unsafe_offset=_Q_GROUPS])
    elif which == NN_INIT_XAVIER_UNIFORM or which == NN_INIT_XAVIER_NORMAL:
        nn_init_xavier(_primitive(a), dst, dims, f[unsafe_offset=0], which == NN_INIT_XAVIER_UNIFORM, rng)
    elif which == NN_INIT_KAIMING_UNIFORM or which == NN_INIT_KAIMING_NORMAL:
        if n == 0:
            # torch's `if 0 in tensor.shape: warnings.warn(...)`, the tensor returned as it is (lane w682a: was silent)
            r.notice(1, String("Initializing zero-element tensors is a no-op"))
        nn_init_kaiming(_primitive(a), dst, dims, q[unsafe_offset=_Q_PARAM_GIVEN] != 0, f[unsafe_offset=0], q[unsafe_offset=_Q_MODE], q[unsafe_offset=_Q_NONLINEARITY],
                        which == NN_INIT_KAIMING_UNIFORM, rng)
    elif which == NN_INIT_ORTHOGONAL:
        nn_init_orthogonal(dst, dims, f[unsafe_offset=0], rng)
    else:
        nn_init_sparse(_primitive(a), dst, dims, f[unsafe_offset=0], f[unsafe_offset=1], rng)
    # torch returns the tensor: its values as the RESULT's field (one copy per call; a device tensor's stays on the device)
    answers.give(r)
    if dst.device == 0:
        y = r.alloc(0, dims)
        if n > 0:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=y), src=_F32P(unsafe_from_address=dst.host), count=n)
