# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONVERSIONS: temperatures between scales, wavelengths and frequencies, over binary64 words (core/d64_words.mojo), one body
of the host's loop and of the kernel.

A TEMPERATURE goes through kelvins, in SciPy's order of operations: t = (x - a) b / c + d of the old scale, then
y = (t - a) b / c + d of the new one. A scale is four numbers each way (`scale_to_kelvin`, `scale_from_kelvin`); where SciPy
has no such step the number is 0 or 1, which changes no value.

A WAVELENGTH OR A FREQUENCY becomes the speed of light over it.

LIFETIMES. The points are the caller's words, read where they lie (a view on the device where a session has them, else one
upload); the answer is written where it stays, or downloaded once. The call waits once, at its end. The context is the special
functions' (core/session_queue.mojo SPECIAL_TABLES_CTX_SLOT), the session's own queue. No state."""
from core.d64_words import D64, dadd, ddiv, dmul, dsub, dw
from core.device_lent import answer_land, answer_words, lent_words
from core.fn_entry_kit import fn_lent
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_dtypes import MEMBER_F64
from core.neural_context import process_ctx
from core.session_queue import SPECIAL_TABLES_CTX_SLOT, on_session_queue
from core.words_up import TailsP
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

comptime CONVERT_TEMPERATURE = 0
comptime CONVERT_LIGHT = 1

comptime SCALE_CELSIUS = 0
comptime SCALE_KELVIN = 1
comptime SCALE_FAHRENHEIT = 2
comptime SCALE_RANKINE = 3

comptime _TPB = 128
comptime _MAX_BLOCKS = 65535
#: about the operations of one element, for the host's tasks
comptime _WORK = 16


struct Conversion(TrivialRegisterPassable):
    """The numbers of one call: two scales, or the speed of light in `a0`."""
    var a0: D64
    var b0: D64
    var c0: D64
    var d0: D64
    var a1: D64
    var b1: D64
    var c1: D64
    var d1: D64

    @always_inline
    def __init__(out self, first: SIMD[DType.uint64, 4], second: SIMD[DType.uint64, 4]):
        self.a0 = first[0]
        self.b0 = first[1]
        self.c0 = first[2]
        self.d0 = first[3]
        self.a1 = second[0]
        self.b1 = second[1]
        self.c1 = second[2]
        self.d1 = second[3]


def _four(a: Float64, b: Float64, c: Float64, d: Float64) -> SIMD[DType.uint64, 4]:
    return SIMD[DType.uint64, 4](dw(a), dw(b), dw(c), dw(d))


def scale_to_kelvin(scale: Int) -> SIMD[DType.uint64, 4]:
    if scale == SCALE_CELSIUS:
        return _four(0.0, 1.0, 1.0, 273.15)
    if scale == SCALE_FAHRENHEIT:
        return _four(32.0, 5.0, 9.0, 273.15)
    if scale == SCALE_RANKINE:
        return _four(0.0, 5.0, 9.0, 0.0)
    return _four(0.0, 1.0, 1.0, 0.0)


def scale_from_kelvin(scale: Int) -> SIMD[DType.uint64, 4]:
    if scale == SCALE_CELSIUS:
        return _four(273.15, 1.0, 1.0, 0.0)
    if scale == SCALE_FAHRENHEIT:
        return _four(273.15, 9.0, 5.0, 32.0)
    if scale == SCALE_RANKINE:
        return _four(0.0, 9.0, 5.0, 0.0)
    return _four(0.0, 1.0, 1.0, 0.0)


@always_inline
def converted[KIND: Int](x: D64, by: Conversion) -> D64:
    """One value converted."""
    comptime if KIND == CONVERT_TEMPERATURE:
        var kelvin = dadd(ddiv(dmul(dsub(x, by.a0), by.b0), by.c0), by.d0)
        return dadd(ddiv(dmul(dsub(kelvin, by.a1), by.b1), by.c1), by.d1)
    else:
        return ddiv(by.a0, x)


def k_convert[KIND: Int](x: TailsP, y: TailsP, a0: D64, b0: D64, c0: D64, d0: D64, a1: D64, b1: D64, c1: D64, d1: D64, n: Int64):
    """An element a thread, grid-stride."""
    var by = Conversion(SIMD[DType.uint64, 4](a0, b0, c0, d0), SIMD[DType.uint64, 4](a1, b1, c1, d1))
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        y[unsafe_offset=i] = converted[KIND](x[unsafe_offset=i], by)
        i += stride


def convert_values[DEVICE: Bool, KIND: Int](x: Int, x_there: Bool, y: Int, y_there: Bool, n: Int, by: Conversion) raises:
    """The n float64 values at `x` converted into `y`; `_there`: the address is device memory."""
    if n == 0:
        return
    comptime if DEVICE:
        comptime assert on_session_queue(SPECIAL_TABLES_CTX_SLOT), "a lent array is read on the session's queue"
        var ctx = process_ctx[SPECIAL_TABLES_CTX_SLOT]()
        var points = lent_words[DType.uint64](ctx, x, n, x_there)
        var answer = answer_words[DType.uint64](ctx, y, n, y_there)
        var from_ = points.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var to = answer.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[k_convert[KIND]](
            from_, to, by.a0, by.b0, by.c0, by.d0, by.a1, by.b1, by.c1, by.d1, Int64(n), grid_dim=max(1, min(_MAX_BLOCKS, (n + _TPB - 1) // _TPB)), block_dim=_TPB,
        )
        answer_land(ctx, answer, y, n, y_there, MEMBER_F64)
        ctx.synchronize()
        _ = points^  # read by the launch above
        _ = answer^
    else:
        var source = fn_lent[DType.uint64](x, n)
        var target = fn_lent[DType.uint64](y, n)
        var tasks = max(host_predict_task_count_work(n, _WORK * n), 1)
        var chunk = host_predict_chunk(n, tasks)

        def task(t: Int) {imm source, imm target, imm by, imm n, imm chunk}:
            for i in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's elements
                target[i] = converted[KIND](source[i], by)

        host_parallelize(task, tasks, _WORK * n)
