# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARRAYS OF ONE CALL OF THE IMAGE FAMILIES, HOST OR DEVICE, IN THE WORDS A RUN READS (lane w912, 2026-12-25;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2): what image/fn_entry.mojo, image/ndi_*entry.mojo and medimg/fn_entry.mojo do
with an array their schema marks "device_read", between the request and the run. The lending itself is core/device_lent.mojo's
and core/session_queue.mojo's; here is only what these families have beside it: arrays of labels and masks, which one
function answers as int32, int64 or bytes and the next reads as numbers.

  image_arg32  a call's array as float32 words: a host array as `fn_as_f32` takes it (borrowed, or cast once over the cores);
               a lent one where it lies, or, held in another dtype, by one launch into words of the call's own
  image_arg64  the same as float64 words
  ImageFields  the call's RESULT fields, host or device: the device ones where an array was lent and no `output` was given

A lent integer becomes the number the host's cast makes it: rounded to nearest even as float32 (core/cast_in.mojo
`int_to_f32_bits`), exact as float64 below 2^53. No launch, copy or allocation for a host array beyond its cast; one bit test.
State: none."""
from std.memory import bitcast

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.cast_in import f32_to_f64_bits, int_to_f32_bits
from core.d64_words import dfrom_int, dto_f32
from core.device_lent import LentAnswers, device_answer_end, device_view, on_device_array
from core.fn_entry_kit import (
    FN_F32, FN_F64, FN_I32, FN_I64, FN_U8, FnArray, FnF32, FnResult, fn_as_f32,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.session_queue import IMAGE_CTX_SLOT
from image.ndi_output import ndi_wide

comptime _TPB = 256


def image_recast_kernel[S: DType, W: DType](src: MutPointer[Scalar[S], MutAnyOrigin],
                                            dst: MutPointer[Scalar[W], MutAnyOrigin], n: Int64):
    """One number a thread: float32 or whole numbers as float64 words (W uint64), or whole numbers as float32."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n):
        return
    comptime if S == DType.float32:
        dst[unsafe_offset=t] = f32_to_f64_bits(UInt64(bitcast[DType.uint32](src[unsafe_offset=t].cast[DType.float32]()))).cast[W]()
    elif W == DType.uint64:
        dst[unsafe_offset=t] = dfrom_int(Int(src[unsafe_offset=t])).cast[W]()
    else:
        var v = Int(src[unsafe_offset=t])
        dst[unsafe_offset=t] = bitcast[DType.float32](int_to_f32_bits(v < 0, UInt64(-v) if v < 0 else UInt64(v))).cast[W]()


def _recast[S: DType, W: DType](ctx: DeviceContext, address: Int, mut dst: DeviceBuffer[W], n: Int) raises:
    var lent = device_view[S](ctx, address, n)
    ctx.enqueue_function[image_recast_kernel[S, W]](
        lent.unsafe_ptr(), dst.unsafe_ptr(), Int64(n), grid_dim=(n + _TPB - 1) // _TPB, block_dim=_TPB)
    _ = lent^  # a view: the caller holds the words


def _recast_whole[W: DType](ctx: DeviceContext, x: FnArray, mut dst: DeviceBuffer[W], n: Int) raises:
    """The launch of a lent array of whole numbers, by its dtype."""
    if x.dtype == FN_I32:
        _recast[DType.int32, W](ctx, x.address, dst, n)
    elif x.dtype == FN_I64:
        _recast[DType.int64, W](ctx, x.address, dst, n)
    elif x.dtype == FN_U8:
        _recast[DType.uint8, W](ctx, x.address, dst, n)
    else:
        raise Error("RuntimeError: mojolearn core: an array of dtype code " + String(x.dtype)
            + " was lent to a function that does not read it on the device")


struct ImageArg(Movable):
    """One array of a call: the `address` of its words, in device memory (`there`) or host memory, and what holds them where
    the call made them. The caller names it (`keep`) after the last run that reads the address."""
    var address: Int
    var there: Bool
    var _cast: FnF32
    var _wide: List[Float64]
    var _made32: List[DeviceBuffer[DType.float32]]
    var _made64: List[DeviceBuffer[DType.uint64]]

    def __init__(out self, address: Int, there: Bool):
        self.address = address
        self.there = there
        self._cast = FnF32(0, List[Float32]())
        self._wide = List[Float64]()
        self._made32 = List[DeviceBuffer[DType.float32]]()
        self._made64 = List[DeviceBuffer[DType.uint64]]()

    def __init__(out self, var cast: FnF32):
        """A host array as float32 words."""
        self.address = cast.address
        self.there = False
        self._cast = cast^
        self._wide = List[Float64]()
        self._made32 = List[DeviceBuffer[DType.float32]]()
        self._made64 = List[DeviceBuffer[DType.uint64]]()

    def bit(self, k: Int) -> Int:
        """The mark of address k of a family table's operation (image/image_plan.mojo IMG_LENT_SHIFT)."""
        return 1 << k if self.there else 0

    def keep(self):
        """Named after the last run that reads the address."""
        pass


def image_arg32(mut x: FnArray) raises -> ImageArg:
    """`x` as float32 words (module note); its dtype is the plain one from here on."""
    if not on_device_array(x):
        return ImageArg(fn_as_f32(x))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var n = x.count()
        if x.dtype == FN_F32 or n == 0:
            return ImageArg(x.address, True)
        var ctx = process_ctx[IMAGE_CTX_SLOT]()
        var made = ctx.enqueue_create_buffer[DType.float32](n)
        _recast_whole[DType.float32](ctx, x, made, n)
        var arg = ImageArg(Int(made.unsafe_ptr()), True)
        arg._made32.append(made^)
        return arg^


def image_arg64(mut x: FnArray) raises -> ImageArg:
    """`x` as float64 words (module note); its dtype is the plain one from here on. One not given stays at address 0."""
    if not on_device_array(x):
        if x.dtype == FN_F64 or not x.given():
            return ImageArg(x.address, False)
        var wide = ndi_wide(x)
        var arg = ImageArg(Int(wide.unsafe_ptr()), False)
        arg._wide = wide^  # (the words do not move with the list)
        return arg^
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var n = x.count()
        if x.dtype == FN_F64 or n == 0:
            return ImageArg(x.address, True)
        var ctx = process_ctx[IMAGE_CTX_SLOT]()
        var made = ctx.enqueue_create_buffer[DType.uint64](n)
        if x.dtype == FN_F32:
            _recast[DType.float32, DType.uint64](ctx, x.address, made, n)
        else:
            _recast_whole[DType.uint64](ctx, x, made, n)
        var arg = ImageArg(Int(made.unsafe_ptr()), True)
        arg._made64.append(made^)
        return arg^


def image_narrow_kernel(src: MutPointer[UInt64, MutAnyOrigin], dst: MutPointer[Float32, MutAnyOrigin], n: Int64):
    """One number a thread: a float64 word as float32, to nearest even (the host's cast, image/ndi_output.mojo)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(n):
        dst[unsafe_offset=t] = dto_f32(src[unsafe_offset=t])


def image_land64(words: DeviceBuffer[DType.uint64], dst: Int, n: Int, dtype: Int) raises:
    """`n` >= 1 float64 words on the device into an answer's own device words at `dst`, of dtype float64 or float32; waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: an answer on a device in the CPU library")
    else:
        var ctx = words.context()
        var source = words.create_sub_buffer[DType.uint64](0, n)
        if dtype == FN_F64:
            var wide = device_view[DType.uint64](ctx, dst, n)
            ctx.enqueue_copy(dst_buf=wide, src_buf=source)
            device_answer_end(ctx, dst, n, dtype)
            _ = wide^  # views: named after the wait
        else:
            var narrow = device_view[DType.float32](ctx, dst, n)
            ctx.enqueue_function[image_narrow_kernel](source.unsafe_ptr(), narrow.unsafe_ptr(), Int64(n),
                                                      grid_dim=(n + _TPB - 1) // _TPB, block_dim=_TPB)
            device_answer_end(ctx, dst, n, dtype)
            _ = narrow^
        _ = source^


def image_words64(x: ImageArg, n: Int) raises -> DeviceBuffer[DType.uint64]:
    """The view of the `n` >= 1 float64 words of a lent `image_arg64`, on the family's context. `x` outlives it."""
    return device_view[DType.uint64](process_ctx[IMAGE_CTX_SLOT](), x.address, n)


struct ImageFields(Movable):
    """The RESULT fields of one call (module note). `there`: the answers stay on the device."""
    var fields: FnResult
    var kept: LentAnswers

    def __init__(out self, var fields: FnResult, there: Bool):
        self.fields = fields^
        self.kept = LentAnswers(there)

    def there(self) -> Bool:
        return self.kept.there

    def alloc(mut self, which: Int, shape: List[Int]) raises -> Int:
        """Field `which` where the call's answers live: its address."""
        return self.kept.alloc(self.fields, which, shape)

    def here(mut self, which: Int, shape: List[Int]) raises -> Int:
        """Field `which` in host memory: a number, a count, or numbers the run finishes on the host."""
        return self.fields.alloc(which, shape)

    def mint(mut self) raises -> Int:
        """The RESULT of the fields; the run has published the device ones and waited."""
        self.kept.give(self.fields)
        return self.fields.mint()
