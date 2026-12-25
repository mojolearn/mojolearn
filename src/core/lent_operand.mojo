# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OPERANDS OF THE SPECIAL FUNCTIONS AND OF THE DISTRIBUTIONS READ WHERE THEY LIE ON THE DEVICE, AND THEIR ANSWERS
MADE THERE (lane w889, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2, group 2): the one path of the five
device runs (core/special_elem_entry.mojo, core/special_group_run.mojo, core/special_tails_device.mojo,
core/stats_dist_device.mojo, core/special_fn_entry.mojo), of core/lse_fn_run.mojo and of core/dist_law_device.mojo.

THE LENT WORD of a call, made once at admission: bit k says that operand slot k is device memory (the array's dtype word
carried core/device_write.mojo DEVICE_ARRAY_BIT: a Session's tensor, autograd/function_lend.mojo, or a CUDA / ROCm tensor);
bit LENT_RECAST + k that it is moreover read in the other width: ONE float64 number which a float32 call reads as float32
(NumPy 2 casts a Python number to the arrays' dtype before the loop; a host number's word is rounded at admission, a lent
one's by one small launch), or a float32 array of a run whose operands are all float64 (`words_up`; a host array is widened at
admission). 0, every call of host arrays: nothing here differs from the upload it replaced.

THE QUEUE. A call with a lent operand runs on the context every session runs on (core/session_context.mojo `sequence_ctx`),
behind the work that writes the words; any other on the process's own. A lent operand is a view: never written, never freed.

THE ANSWER of such a call is made in device memory too (`DeviceAnswers`): the run hands its finished words over with
core/device_write.mojo `land_words`, device to device and published, and waits once. A call given an `out` writes that, on
either side. An answer of no element stays a host field.

CARE: once per operand per call, one bit test for a host array. No state: a second binary compiling this file holds
nothing. Only a GPU column's code launches, uploads or allocates here."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.core_devctx_slot import CORE_DEVCTX_SLOT
from core.device_result import device_result_alloc, device_result_field, device_result_free
from core.device_write import on_device
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.result_array import ResultArray, result_shaped
from core.session_context import sequence_ctx
from core.special_tails_eval import TailsP
from core.tails_request import _bytes_up

#: the first of the lent word's recast bits (a table has at most eight slots)
comptime LENT_RECAST = 16

comptime _TPB = 256
#: the grid's block bound (the kernel strides over the rest)
comptime _MAX_BLOCKS = 65535


@always_inline
def lent_bit(dtype_word: Int, slot: Int) -> Int:
    """The lent word's bit of operand slot `slot` whose array has this dtype word: 0 for a host array."""
    return 1 << slot if on_device(dtype_word) else 0


def lent_ctx(lent: Int) raises -> DeviceContext:
    """The context a run with this lent word takes (module note, THE QUEUE)."""
    if lent != 0:
        return sequence_ctx()
    return process_ctx[CORE_DEVCTX_SLOT]()


def k_lent_recast[WIDE: Bool](src: TailsP, dst: TailsP, n: Int64):
    """One number a thread, grid-stride: float32 words as float64 ones, exactly (WIDE), or float64 words rounded to float32,
    to nearest even: the integer statements the host's casts are."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        comptime if WIDE:
            dst[i] = f32_to_f64_bits(UInt64(src.bitcast[UInt32]()[i]))
        else:
            dst.bitcast[UInt32]()[i] = f64_to_f32_bits(src[i])
        i += stride


def _launch_recast[WIDE: Bool](ctx: DeviceContext, address: Int, dst: TailsP, count: Int) raises:
    """The one launch of `k_lent_recast` over the `count` lent numbers at device `address`, enqueued on `ctx`."""
    ctx.enqueue_function[k_lent_recast[WIDE]](
        TailsP(unsafe_from_address=address), dst, Int64(count),
        grid_dim=max(1, min(_MAX_BLOCKS, (count + _TPB - 1) // _TPB)), block_dim=_TPB,
    )


def _lent_view[D: DType](ctx: DeviceContext, address: Int, count: Int) -> DeviceBuffer[D]:
    """The `count` lent elements at device `address` as a buffer of the run that owns nothing."""
    return DeviceBuffer[D](ctx, MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=address), count, owning=False)


def operand_up(ctx: DeviceContext, address: Int, nbytes: Int, lent: Int, slot: Int) raises -> DeviceBuffer[DType.uint8]:
    """Operand slot `slot` of a tail table's request on the device: its lent words where they lie (or the one number a
    float32 call rounds, in a word of the run's own), else the one upload. The caller holds the buffer to its wait."""
    if (lent >> slot) & 1 == 0 or nbytes <= 0:
        return _bytes_up(ctx, address, nbytes)
    if (lent >> (LENT_RECAST + slot)) & 1 != 0:
        var one = ctx.enqueue_create_buffer[DType.uint8](8)
        _launch_recast[False](ctx, address, one.unsafe_ptr().bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](), 1)
        return one^
    return _lent_view[DType.uint8](ctx, address, nbytes)


def words_up[W: DType](ctx: DeviceContext, address: Int, count: Int, lent: Int, slot: Int) raises -> DeviceBuffer[W]:
    """`operand_up` of a run whose operands are all in one width W (core/special_fn_entry.mojo, core/lse_fn_run.mojo: float32,
    or uint64 for a float64's words): `count` elements uploaded, viewed where they lie, or, with the operand's recast bit,
    in W by one launch from the other width."""
    if (lent >> slot) & 1 == 0 or count <= 0:
        var up = ctx.enqueue_create_buffer[W](max(count, 1))
        if count > 0:
            ctx.enqueue_copy(dst_buf=up, src_ptr=MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=address))
        return up^
    if (lent >> (LENT_RECAST + slot)) & 1 != 0:
        var made = ctx.enqueue_create_buffer[W](count)
        _launch_recast[W == DType.uint64](
            ctx, address, made.unsafe_ptr().bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](), count)
        return made^
    return _lent_view[W](ctx, address, count)


struct DeviceAnswers(Movable):
    """The device words of the answers of one call with a lent operand, as many as it has (core/device_result.mojo
    `DeviceAnswer` is one): made on the session's context, filled by the run, handed to the RESULT by `field`. An entry
    that raises before that frees them by dropping this value, after the queue that may still write them drained. Made empty:
    nothing is asked or allocated before the first `alloc`, which the CPU library, lent nothing on a device, never reaches."""
    var _ctx: Optional[DeviceContext]
    var _addresses: List[Int]
    var _owners: List[Int]

    def __init__(out self):
        self._ctx = Optional[DeviceContext]()
        self._addresses = List[Int]()
        self._owners = List[Int]()

    def alloc(mut self, nbytes: Int) raises -> Int:
        """One more answer of `nbytes`, in whole 64-bit words: its device address."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: an answer on a device in the CPU library")
        else:
            if not self._ctx:
                self._ctx = sequence_ctx()
            var ctx = self._ctx.value().copy()
            var address = device_result_alloc(ctx, ((nbytes + 7) // 8) * 8, self._owners)
            self._addresses.append(address)
            return address

    def field(mut self, k: Int, var name: String, dtype: Int, shape: List[Int]) -> ResultArray:
        """Answer k (in the order of `alloc`) as the RESULT field that owns its words from here on. The queue has drained
        and the words are published (`land_words`)."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return result_shaped(name^, dtype, shape, List[UInt8]())  # (never reached: `alloc` raised)
        else:
            var owner = self._owners[k]
            self._owners[k] = 0
            return device_result_field(name^, dtype, shape, self._addresses[k], owner)

    def release(mut self):
        """The words freed now, for a run that only passed them on: its queue has drained."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            for k in range(len(self._owners)):  # small-loop(the call's answers)
                device_result_free(self._owners[k])
                self._owners[k] = 0

    def __deinit__(deinit self):
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var held = False
            for k in range(len(self._owners)):  # small-loop(the call's answers: at most four)
                held = held or self._owners[k] != 0
            if held:
                try:
                    self._ctx.value().synchronize()
                except:
                    pass
                for k in range(len(self._owners)):  # small-loop(the call's answers)
                    device_result_free(self._owners[k])
