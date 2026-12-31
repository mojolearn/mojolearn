# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OPERANDS OF THE SPECIAL FUNCTIONS AND OF THE DISTRIBUTIONS READ WHERE THEY LIE ON THE DEVICE, IN THE CALL'S WIDTH
(lane w889, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2, group 2): the one path of the five device runs
(core/special_elem_entry.mojo, core/special_group_run.mojo, core/special_tails_device.mojo, core/stats_dist_device.mojo,
core/special_fn_entry.mojo), of core/lse_fn_run.mojo and of core/dist_law_device.mojo.

NO LENDING MECHANISM OF ITS OWN (lane w898, 2026-12-25: the integration). Which queue a call runs on, the view of a lent
array and the answers a call makes on the device are core/session_queue.mojo and core/device_lent.mojo, for every family.
Deleted from here with their call sites moved: `lent_ctx` (the choice of a context at each run: these families' slots are
the session's queue), `_lent_view` (device_lent's `device_view`) and `DeviceAnswers` (device_lent's `LentAnswers`). What
is left is what only these families have: an operand given in ANOTHER WIDTH than the call computes in.

THE LENT WORD of a call, made once at admission: bit k says that operand slot k is device memory (the array's dtype word
carried core/device_write.mojo DEVICE_ARRAY_BIT: a Session's tensor, autograd/function_lend.mojo, or a CUDA / ROCm tensor);
bit LENT_RECAST + k that it is moreover read in the other width: ONE float64 number which a float32 call reads as float32
(NumPy 2 casts a Python number to the arrays' dtype before the loop; a host number's word is rounded at admission, a lent
one's by one small launch), or a float32 array of a run whose operands are all float64 (`words_up`; a host array is widened at
admission). 0, every call of host arrays: nothing here differs from the upload it replaced.

A lent operand is a view: never written, never freed.

CARE: once per operand per call, one bit test for a host array. No state: a second binary compiling this file holds
nothing. Only a GPU column's code launches, uploads or allocates here."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.device_lent import device_view, lent_words
from core.device_write import on_device
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.words_up import TailsP, _bytes_up  # (the leaf: not the distributions' evaluation, which held them)

#: the first of the lent word's recast bits (a table has at most eight slots)
comptime LENT_RECAST = 16
#: (lane w1279) the slot of the numbers that stand after a distribution's plan (core/tails_plan.mojo TP_BEYOND: a fourth shape
#: parameter, poisson_binom's probabilities; core/tails_plan_up.mojo puts them there): one past the plan's own seven
comptime LENT_BEYOND = 7

comptime _TPB = 256
#: the grid's block bound (the kernel strides over the rest)
comptime _MAX_BLOCKS = 65535


@always_inline
def lent_bit(dtype_word: Int, slot: Int) -> Int:
    """The lent word's bit of operand slot `slot` whose array has this dtype word: 0 for a host array."""
    return 1 << slot if on_device(dtype_word) else 0


def k_lent_recast[WIDE: Bool](src: TailsP, dst: TailsP, n: Int64):
    """One number a thread, grid-stride: float32 words as float64 ones, exactly (WIDE), or float64 words rounded to float32,
    to nearest even: the integer statements the host's casts are."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        comptime if WIDE:
            dst[unsafe_offset=i] = f32_to_f64_bits(UInt64(src.unsafe_bitcast[UInt32]()[unsafe_offset=i]))
        else:
            dst.unsafe_bitcast[UInt32]()[unsafe_offset=i] = f64_to_f32_bits(src[unsafe_offset=i])
        i += stride


def _launch_recast[WIDE: Bool](ctx: DeviceContext, address: Int, dst: TailsP, count: Int) raises:
    """The one launch of `k_lent_recast` over the `count` lent numbers at device `address`, enqueued on `ctx`."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:  # (no launch is compiled in a CPU library)
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        ctx.enqueue_function[k_lent_recast[WIDE]](
            TailsP(unsafe_from_address=address), dst, Int64(count),
            grid_dim=max(1, min(_MAX_BLOCKS, (count + _TPB - 1) // _TPB)), block_dim=_TPB,
        )


def operand_up(ctx: DeviceContext, address: Int, nbytes: Int, lent: Int, slot: Int) raises -> DeviceBuffer[DType.uint8]:
    """Operand slot `slot` of a tail table's request on the device: its lent words where they lie (or the one number a
    float32 call rounds, in a word of the run's own), else the one upload. The caller holds the buffer to its wait."""
    if (lent >> slot) & 1 == 0 or nbytes <= 0:
        return _bytes_up(ctx, address, nbytes)
    if (lent >> (LENT_RECAST + slot)) & 1 != 0:
        var one = ctx.enqueue_create_buffer[DType.uint8](8)
        _launch_recast[False](ctx, address, one.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](), 1)
        return one^
    return device_view[DType.uint8](ctx, address, nbytes)


def words_up[W: DType](ctx: DeviceContext, address: Int, count: Int, lent: Int, slot: Int) raises -> DeviceBuffer[W]:
    """`operand_up` of a run whose operands are all in one width W (core/special_fn_entry.mojo, core/lse_fn_run.mojo: float32,
    or uint64 for a float64's words): `count` elements uploaded, viewed where they lie, or, with the operand's recast bit,
    in W by one launch from the other width."""
    if (lent >> slot) & 1 == 0 or count <= 0:
        return lent_words[W](ctx, address, count, False)  # (lane w905: the one upload, not a copy of it)
    if (lent >> (LENT_RECAST + slot)) & 1 != 0:
        var made = ctx.enqueue_create_buffer[W](count)
        _launch_recast[W == DType.uint64](
            ctx, address, made.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](), count)
        return made^
    return device_view[W](ctx, address, count)
