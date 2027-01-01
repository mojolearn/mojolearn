# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Shared native linalg transport. Extracted numerical bodies keep their original
# launch, synchronization and release order; both ABI doors call these owners.
from core.hostptr import f32_ptr, u16_ptr
from std.os import abort
from std.sys import is_defined
from std.time import perf_counter_ns

from checks.vendor import COMPILED_VENDOR

from max.gpu.host import DeviceContext
from core.neural_context import process_ctx
from core.ctx_key import ctx_cache_key
from core.device_lent import answer_land, answer_words, lent_words
from core.member_dtypes import MEMBER_F32, MEMBER_I8, MEMBER_I32, MEMBER_U16
from core.session_queue import XDECOMP_CTX_SLOT

#: This binding's ONE process-lifetime DeviceContext (core/neural_context.mojo,
#: lane/devctx-lifetime): a context per call exhausts Metal command queues.
#: Lane w910: the decompositions' slot, which is the session's queue (core/session_queue.mojo): the linear algebra has
#: one context, and a product reads a lent matrix with nothing chosen at the call (was "MojolearnLinalgContext*V3").
comptime _DEVCTX_SLOT = XDECOMP_CTX_SLOT


from x_decomp.cells import F32Ptr
from x_decomp.device import DevExec
from x_decomp.linalg_public_device import (
    device_qr_r,
    device_svdvals,
)
from gemm.host_entry import identical_gemm_host
from gemm.gemm_stack_device import gemm_stack_device_run
from gemm.host_transport import (
    GemmHostLease,
    ROLE_A,
    ROLE_B,
    ROLE_WS,
    ROLE_X,
    gemm_down_f32,
    gemm_operand_f32,
    gemm_operand_i32,
    gemm_operand_i8,
    gemm_operand_u16,
    gemm_product_f32,
)
from gemm.checks.gemm_lowbit import (
    LowbitWorkspace,
    bf16_narrow,
    bf16_widen,
    dequantize_rows_int8_device,
    identical_gemm_bf16w_into,
    identical_gemm_int8_into,
    quantize_rows_int8_device,
)
from gemm.checks.gemm_identical import identical_gemm_into, identical_gemm_workspace_max_floats
from gemm.contract import BF16_BOTH, BF16_LEFT, INT8_MAX_K, LOWBIT_PROFILE_VERSION
from gemm.contract import GEMM_NUMERICAL_PROFILE, GEMM_NUMERICAL_PROFILE_VERSION
from gemm.afn_apple_gate import AFN_GEMM_BF16_MMA
from gemm.afn_apple_entries import afn_gemm_bf16_bits_into
from x_decomp.linalg_door_impl import from_f16_device, qr_r_device_into, svdvals_device_into
from max.gpu import block_dim, block_idx, thread_idx
from gemm.checks.gemm_int15 import (
    Int15QuantWorkspace,
    dequantize_planes_int15_device,
    identical_gemm_int15_planes_into,
    quantize_planes_int15_parallel_device,
)
from gemm.contract import INT15_MAX_K, INT15_PROFILE_VERSION, OP_NN, OP_NT, OP_TN
from max.gpu.host import DeviceBuffer
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.shared_slot import SharedSlot



def _f32_ptr(addr: Int) raises -> MutPointer[Float32, MutUntrackedOrigin]:
    return f32_ptr(addr)

# WHERE THE WORDS OF A CALL LIE (lane w910, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2). Every entry
# below takes `there`: bit k says address k of the call (in the entry's own order, the outputs first) is device memory on
# this family's queue, which is the session's: an input is then read where it lies and an output is written where it
# stays (core/device_lent.mojo). 0, every call given host arrays: the uploads and downloads as they were. One bit test an
# array a call. Folded into these: the four per-dtype uploads `_dev_f32`, `_dev_u16`, `_dev_i8`, `_dev_i32`.


def _words_in[D: DType](ctx: DeviceContext, addr: Int, count: Int, lent: Bool) raises -> DeviceBuffer[D]:
    """`count` >= 1 words of an input: where they lie, or the one upload."""
    if addr == 0:
        raise Error("mojolearn: null buffer address")
    return lent_words[D](ctx, addr, count, lent)


def _words_out[D: DType](ctx: DeviceContext, buf: DeviceBuffer[D], addr: Int, count: Int, stays: Bool,
                         dtype: Int) raises:
    """An output of member dtype `dtype` at the end of its launches, enqueued: published where it stays, or its one
    download (`answer_land`)."""
    if addr == 0:
        raise Error("mojolearn: null buffer address")
    answer_land[D](ctx, buf, addr, count, stays, dtype)

def _refuse_lowbit_shape(m: Int, n: Int, k: Int, op: Int, who: String) raises:
    if m <= 0 or n <= 0 or k <= 0:
        raise Error(
            who + ": m, n and k must all be positive, got m=" + String(m)
            + " n=" + String(n) + " k=" + String(k)
        )
    if op != OP_NN and op != OP_NT and op != OP_TN:
        raise Error(who + ": op must be 0 (OP_NN), 1 (OP_NT) or 2 (OP_TN), got " + String(op))

struct _LowbitSlot(Defaultable, Movable):
    var work: Optional[LowbitWorkspace]
    #: the context `work` was made on (core/ctx_key.mojo; lane lock-fix2)
    var key: Int

    def __init__(out self):
        self.work = Optional[LowbitWorkspace]()
        self.key = 0

# KEYED BY CONTEXT (lane lock-fix2, 2026-12-10): only the GEMM lease holder touches the slot, but the lessee's context
# is its thread's device-plan root, so a workspace made on device 0 was handed to a call on device 1. A call on another
# context now makes its own workspace (gemm/host_transport.mojo KEYED BY CONTEXT). V2: `key` added.
comptime _LOWBIT_POOL = SharedSlot[_LowbitSlot, "MojolearnGemmLowbitPoolV2", 2]

def _lowbit_run(
    ctx: DeviceContext,
    lease: GemmHostLease,
    mut dc: DeviceBuffer[DType.float32],
    mut da: DeviceBuffer[DType.float32],
    mut db: DeviceBuffer[DType.uint16],
    m: Int, n: Int, k: Int, op: Int,
) raises:
    """`identical_gemm_bf16w_into` then a wait, on the pooled workspace when
    the lease holds the pool (only the lease holder touches the slot)."""
    if lease.held:
        var slot = _LOWBIT_POOL.get_or_create_ptr()
        var key = ctx_cache_key(ctx)
        if not slot[].work or slot[].key != key:
            slot[].work = Optional[LowbitWorkspace]()
            slot[].work = LowbitWorkspace(ctx)
            slot[].key = key
        identical_gemm_bf16w_into(ctx, dc, da, db, slot[].work.value(), m, n, k, op)
        ctx.synchronize()
        return
    var work = LowbitWorkspace(ctx)
    identical_gemm_bf16w_into(ctx, dc, da, db, work, m, n, k, op)
    ctx.synchronize()
    _ = work^

#: `-D MOJOLEARN_LOWBIT_TIMING`: per-phase timing lines for gemm_int8. Before
#: 2026-11-15 an environment read per gemm_int8 call; now a build define, so
#: the default build carries no read, no synchronize and no print.
comptime LOWBIT_TIMING = is_defined["MOJOLEARN_LOWBIT_TIMING"]()


@always_inline
def _lowbit_tick(ctx: DeviceContext, mut t: Int, name: StaticString) raises:
    """-D MOJOLEARN_LOWBIT_TIMING: synchronize, print `timing int8.<name> <ms>
    ms`, advance `t`. Compiled out when the define is absent."""
    comptime if not LOWBIT_TIMING:
        return
    ctx.synchronize()
    var now = Int(perf_counter_ns())
    print(String("timing int8.") + String(name) + " " + String(Float64(now - t) / 1000000.0) + " ms")
    t = now

def gemm_native(
    c_addr: Int,
    a_addr: Int,
    b_addr: Int,
    params: List[Int],
    there: Int = 0,
) raises -> Int:
    if len(params) != 4:
        raise Error(
            "gemm: params must contain 4 values (m, n, k, op), got "
            + String(len(params))
        )
    var cp = _f32_ptr(c_addr)
    var ap = _f32_ptr(a_addr)
    var bp = _f32_ptr(b_addr)
    var m = params[0]
    var n = params[1]
    var k = params[2]
    var op = params[3]
    var ctx = process_ctx[_DEVCTX_SLOT]()
    identical_gemm_host(ctx, cp, ap, bp, m, n, k, op, there)
    # DEVIATION 3010: the buffers above are gone; DRAIN the frees they
    # enqueued before this block's end destroys the context. Without it
    # the MAX runtime allocator's lock is left held and the NEXT
    # enqueue_create_buffer in the process blocks for ever (DEVIATION
    # 2520's mechanism; the native backtrace of the `transformer-bf16w`
    # hang blames exactly this library). Host-side drain, no arithmetic.
    ctx.synchronize()
    return m * n


def gemm_stack_native(c_addr: Int, a_addr: Int, b_addr: Int, m: Int, n: Int, k: Int, op: Int,
                      axes: List[Int], there: Int = 0) raises -> Int:
    """The stack of products (lane w705b; gemm/gemm_stack_device.mojo) on host addresses, or those `there` names on the
    device, on this library's one context; returns 0."""
    var ctx = process_ctx[_DEVCTX_SLOT]()
    gemm_stack_device_run(ctx, _f32_ptr(c_addr), _f32_ptr(a_addr), _f32_ptr(b_addr), m, n, k, op, axes, there)
    ctx.synchronize()  # `gemm_native`'s drain of the frees a fresh (unpooled) lease enqueued
    return 0


def gemm_bf16_native(
    c_addr: Int,
    a_addr: Int,
    b_addr: Int,
    params: List[Int],
    there: Int = 0,
) raises -> Int:
    if len(params) != 5:
        raise Error("gemm_bf16: params must contain 5 values (m, n, k, op, form), got " + String(len(params)))
    var c_address = c_addr
    var a_address = a_addr
    var b_address = b_addr
    var m = params[0]
    var n = params[1]
    var k = params[2]
    var op = params[3]
    # the form (gemm/contract.mojo): the bits are b's, both operands' or a's, the other operand float32 numbers
    var a_bf16 = params[4] == BF16_BOTH
    _refuse_lowbit_shape(m, n, k, op, String("gemm_bf16"))
    var ctx = process_ctx[_DEVCTX_SLOT]()
    if params[4] == BF16_LEFT:
        # the profile IS the float32 product of the widened operands (contract section 0): one widening launch, then that
        # product, every plan of it
        var held = GemmHostLease(there & 1 != 0)
        var bits = gemm_operand_u16(ctx, held, ROLE_A, a_address, m * k, there & 2 != 0)
        var wide = held.f32(ctx, ROLE_X, m * k)
        bf16_widen(ctx, wide, bits, m * k)
        var right = gemm_operand_f32(ctx, held, ROLE_B, f32_ptr(b_address), n * k, there & 4 != 0)
        var ws = held.f32(ctx, ROLE_WS, identical_gemm_workspace_max_floats(m, n, k))
        var made = gemm_product_f32(ctx, held, f32_ptr(c_address), m * n)
        identical_gemm_into[False](ctx, made, wide, right, ws, m, n, k, op)
        gemm_down_f32(ctx, held, made, f32_ptr(c_address), m * n)
        held.release()
        _ = bits^
        _ = wide^
        _ = right^
        _ = ws^
        _ = made^
        # DEVIATION 3010: drain the frees the buffers above enqueued.
        ctx.synchronize()
        return m * n
    # lane/gap-neural-models (2026-10-02): pooled buffers and workspace,
    # staged download (gemm/host_transport.mojo). Copies only, the same
    # kernels.
    var lease = GemmHostLease(there & 1 != 0)
    var db = gemm_operand_u16(ctx, lease, ROLE_B, b_address, n * k, there & 4 != 0)
    var dc = gemm_product_f32(ctx, lease, f32_ptr(c_address), m * n)
    if a_bf16:
        var da = lease.f32(ctx, ROLE_X, m * k)
        var da_bits = gemm_operand_u16(ctx, lease, ROLE_A, a_address, m * k, there & 2 != 0)
        # lane/apple-fast-neural-gemm (2026-10-03): under FAST on Apple
        # with MOJOLEARN_AFN_GEMM_BF16_MMA both operands' bits go straight
        # to the simdgroup kernel (no widen launch, no float32 image of
        # A); otherwise, and under IDENTICAL, the lines below unchanged.
        var served = False
        comptime if AFN_GEMM_BF16_MMA:
            served = afn_gemm_bf16_bits_into(ctx, dc, da_bits, db, m, n, k, op)
            if served:
                ctx.synchronize()
        if not served:
            bf16_widen(ctx, da, da_bits, m * k)
            _lowbit_run(ctx, lease, dc, da, db, m, n, k, op)
        _ = da_bits
        _ = da  # (every path above waited)
    else:
        var da = gemm_operand_f32(ctx, lease, ROLE_X, f32_ptr(a_address), m * k, there & 2 != 0)
        _lowbit_run(ctx, lease, dc, da, db, m, n, k, op)
        _ = da
    gemm_down_f32(ctx, lease, dc, f32_ptr(c_address), m * n)
    lease.release()
    _ = db^
    _ = dc^
    # DEVIATION 3010: the buffers above are gone; DRAIN the frees they
    # enqueued before this block's end destroys the context. Without it
    # the MAX runtime allocator's lock is left held and the NEXT
    # enqueue_create_buffer in the process blocks for ever (DEVIATION
    # 2520's mechanism; the native backtrace of the `transformer-bf16w`
    # hang blames exactly this library). Host-side drain, no arithmetic.
    ctx.synchronize()
    return m * n

def gemm_int8_native(
    c_addr: Int,
    qa_addr: Int,
    ea_addr: Int,
    qb_addr: Int,
    eb_addr: Int,
    params: List[Int],
    there: Int = 0,
) raises -> Int:
    if len(params) != 3:
        raise Error("gemm_int8: params must contain 3 values (m, n, k), got " + String(len(params)))
    var c_address = c_addr
    var qa_address = qa_addr
    var ea_address = ea_addr
    var qb_address = qb_addr
    var eb_address = eb_addr
    var m = params[0]
    var n = params[1]
    var k = params[2]
    _refuse_lowbit_shape(m, n, k, OP_NT, String("gemm_int8"))
    if k > INT8_MAX_K:
        raise Error("gemm_int8: k must be at most " + String(INT8_MAX_K) + " (contract L-7), got " + String(k))
    # lane/neural-net-experiment (2026-09-30): -D MOJOLEARN_LOWBIT_TIMING
    # prints one line per phase of this call (`timing int8.<phase> <ms>
    # ms`), a synchronize around each, so the board's gemm-int8 cell can be
    # read as context + uploads + kernel + download + drains. Measurement
    # only: the phases and their order are unchanged when it is off.
    var tk = Int(perf_counter_ns())
    var ctx = process_ctx[_DEVCTX_SLOT]()
    _lowbit_tick(ctx, tk, "context")
    # Pooled buffers (gemm/host_transport.mojo GemmHostLease, as the f32 and
    # bf16 surfaces; a busy pool gives fresh ones) and the staged
    # download, whose own wait retires the kernel: the bare synchronize()
    # between the kernel and the download read nothing and is gone (audit
    # row 26, lane a3). Copies and waits only; the same kernel.
    var lease = GemmHostLease(there & 1 != 0)
    var dqa = gemm_operand_i8(ctx, lease, ROLE_A, qa_address, m * k, there & 2 != 0)
    var dqb = gemm_operand_i8(ctx, lease, ROLE_B, qb_address, n * k, there & 8 != 0)
    var dea = gemm_operand_i32(ctx, lease, ROLE_A, ea_address, m, there & 4 != 0)
    var deb = gemm_operand_i32(ctx, lease, ROLE_B, eb_address, n, there & 16 != 0)
    var dc = gemm_product_f32(ctx, lease, f32_ptr(c_address), m * n)
    _lowbit_tick(ctx, tk, "uploads_and_alloc")
    identical_gemm_int8_into(ctx, dc, dqa, dea, dqb, deb, m, n, k)
    _lowbit_tick(ctx, tk, "kernel")
    gemm_down_f32(ctx, lease, dc, f32_ptr(c_address), m * n)
    _lowbit_tick(ctx, tk, "download")
    lease.release()
    _ = dqa^
    _ = dea^
    _ = dqb^
    _ = deb^
    _ = dc^
    # DEVIATION 3010: the buffers above are gone; DRAIN the frees they
    # enqueued before this block's end destroys the context. Without it
    # the MAX runtime allocator's lock is left held and the NEXT
    # enqueue_create_buffer in the process blocks for ever (DEVIATION
    # 2520's mechanism; the native backtrace of the `transformer-bf16w`
    # hang blames exactly this library). Host-side drain, no arithmetic.
    ctx.synchronize()
    _lowbit_tick(ctx, tk, "free_and_drain")
    return m * n

def quantize_int8_native(
    q_addr: Int,
    e_addr: Int,
    x_addr: Int,
    params: List[Int],
    there: Int = 0,
) raises -> Int:
    if len(params) != 2:
        raise Error("quantize_int8: params must contain 2 values (rows, cols), got " + String(len(params)))
    var q_address = q_addr
    var e_address = e_addr
    var x_address = x_addr
    var rows = params[0]
    var cols = params[1]
    if rows <= 0 or cols <= 0:
        raise Error("quantize_int8: rows and cols must be positive, got " + String(rows) + " x " + String(cols))
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var dx = _words_in[DType.float32](ctx, x_address, rows * cols, there & 4 != 0)
    var dq = answer_words[DType.int8](ctx, q_address, rows * cols, there & 1 != 0)
    var de = answer_words[DType.int32](ctx, e_address, rows, there & 2 != 0)
    quantize_rows_int8_device(ctx, dq, de, dx, rows, cols)
    _words_out[DType.int8](ctx, dq, q_address, rows * cols, there & 1 != 0, MEMBER_I8)
    _words_out[DType.int32](ctx, de, e_address, rows, there & 2 != 0, MEMBER_I32)
    ctx.synchronize()
    _ = dx^
    _ = dq^
    _ = de^
    # DEVIATION 3010: the buffers above are gone; DRAIN the frees they
    # enqueued before this block's end destroys the context. Without it
    # the MAX runtime allocator's lock is left held and the NEXT
    # enqueue_create_buffer in the process blocks for ever (DEVIATION
    # 2520's mechanism; the native backtrace of the `transformer-bf16w`
    # hang blames exactly this library). Host-side drain, no arithmetic.
    ctx.synchronize()
    return rows * cols

def dequantize_int8_native(
    y_addr: Int,
    q_addr: Int,
    e_addr: Int,
    params: List[Int],
    there: Int = 0,
) raises -> Int:
    if len(params) != 2:
        raise Error("dequantize_int8: params must contain 2 values (rows, cols), got " + String(len(params)))
    var y_address = y_addr
    var q_address = q_addr
    var e_address = e_addr
    var rows = params[0]
    var cols = params[1]
    if rows <= 0 or cols <= 0:
        raise Error("dequantize_int8: rows and cols must be positive, got " + String(rows) + " x " + String(cols))
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var dq = _words_in[DType.int8](ctx, q_address, rows * cols, there & 2 != 0)
    var de = _words_in[DType.int32](ctx, e_address, rows, there & 4 != 0)
    var dy = answer_words[DType.float32](ctx, y_address, rows * cols, there & 1 != 0)
    dequantize_rows_int8_device(ctx, dy, dq, de, rows, cols)
    # The copy is ordered after the kernel on the same queue; the wait below
    # retires both (a bare synchronize() between them read nothing; lane a3).
    _words_out[DType.float32](ctx, dy, y_address, rows * cols, there & 1 != 0, MEMBER_F32)
    ctx.synchronize()
    _ = dq^
    _ = de^
    _ = dy^
    # DEVIATION 3010: the buffers above are gone; DRAIN the frees they
    # enqueued before this block's end destroys the context. Without it
    # the MAX runtime allocator's lock is left held and the NEXT
    # enqueue_create_buffer in the process blocks for ever (DEVIATION
    # 2520's mechanism; the native backtrace of the `transformer-bf16w`
    # hang blames exactly this library). Host-side drain, no arithmetic.
    ctx.synchronize()
    return rows * cols

def gemm_int15_native(addrs: List[Int], params: List[Int], there: Int = 0) raises -> Int:
    if len(addrs) != 7:
        raise Error("gemm_int15: addrs must contain 7 addresses (c, a hi, a lo, a exponents, b hi, b lo, b exponents), got " + String(len(addrs)))
    if len(params) != 3:
        raise Error("gemm_int15: params must contain 3 values (m, n, k), got " + String(len(params)))
    var c_address = addrs[0]
    var ah_address = addrs[1]
    var al_address = addrs[2]
    var ea_address = addrs[3]
    var bh_address = addrs[4]
    var bl_address = addrs[5]
    var eb_address = addrs[6]
    var m = params[0]
    var n = params[1]
    var k = params[2]
    _refuse_lowbit_shape(m, n, k, OP_NT, String("gemm_int15"))
    if k > INT15_MAX_K:
        raise Error("gemm_int15: k must be at most " + String(INT15_MAX_K) + " (contract W-4), got " + String(k))
    var ctx = process_ctx[_DEVCTX_SLOT]()
    # Pooled buffers and the staged download, as gemm_int8 (lane a3); the
    # download's wait retires the kernel, so no bare synchronize() before it.
    var lease = GemmHostLease(there & 1 != 0)
    var dah = gemm_operand_i8(ctx, lease, ROLE_A, ah_address, m * k, there & 2 != 0)
    var dal = gemm_operand_i8(ctx, lease, ROLE_X, al_address, m * k, there & 4 != 0)
    var dbh = gemm_operand_i8(ctx, lease, ROLE_B, bh_address, n * k, there & 16 != 0)
    var dbl = gemm_operand_i8(ctx, lease, ROLE_WS, bl_address, n * k, there & 32 != 0)
    var dea = gemm_operand_i32(ctx, lease, ROLE_A, ea_address, m, there & 8 != 0)
    var deb = gemm_operand_i32(ctx, lease, ROLE_B, eb_address, n, there & 64 != 0)
    var dc = gemm_product_f32(ctx, lease, f32_ptr(c_address), m * n)
    identical_gemm_int15_planes_into(ctx, dc, dah, dal, dea, dbh, dbl, deb, m, n, k)
    gemm_down_f32(ctx, lease, dc, f32_ptr(c_address), m * n)
    lease.release()
    _ = dah^
    _ = dal^
    _ = dea^
    _ = dbh^
    _ = dbl^
    _ = deb^
    _ = dc^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()
    return m * n

def quantize_int15_native(addrs: List[Int], params: List[Int], there: Int = 0) raises -> Int:
    if len(addrs) != 4:
        raise Error("quantize_int15: addrs must contain 4 addresses (hi, lo, exponents, x), got " + String(len(addrs)))
    if len(params) != 2:
        raise Error("quantize_int15: params must contain 2 values (rows, cols), got " + String(len(params)))
    var h_address = addrs[0]
    var l_address = addrs[1]
    var e_address = addrs[2]
    var x_address = addrs[3]
    var rows = params[0]
    var cols = params[1]
    if rows <= 0 or cols <= 0:
        raise Error("quantize_int15: rows and cols must be positive, got " + String(rows) + " x " + String(cols))
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var dx = _words_in[DType.float32](ctx, x_address, rows * cols, there & 8 != 0)
    var dh = answer_words[DType.int8](ctx, h_address, rows * cols, there & 1 != 0)
    var dl = answer_words[DType.int8](ctx, l_address, rows * cols, there & 2 != 0)
    var de = answer_words[DType.int32](ctx, e_address, rows, there & 4 != 0)
    var quant = Int15QuantWorkspace(ctx)
    quantize_planes_int15_parallel_device(ctx, dh, dl, de, dx, quant, rows, cols, False)
    _words_out[DType.int8](ctx, dh, h_address, rows * cols, there & 1 != 0, MEMBER_I8)
    _words_out[DType.int8](ctx, dl, l_address, rows * cols, there & 2 != 0, MEMBER_I8)
    _words_out[DType.int32](ctx, de, e_address, rows, there & 4 != 0, MEMBER_I32)
    ctx.synchronize()
    _ = dx^
    _ = dh^
    _ = dl^
    _ = de^
    _ = quant^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()
    return rows * cols

def dequantize_int15_native(addrs: List[Int], params: List[Int], there: Int = 0) raises -> Int:
    if len(addrs) != 4:
        raise Error("dequantize_int15: addrs must contain 4 addresses (y, hi, lo, exponents), got " + String(len(addrs)))
    if len(params) != 2:
        raise Error("dequantize_int15: params must contain 2 values (rows, cols), got " + String(len(params)))
    var y_address = addrs[0]
    var h_address = addrs[1]
    var l_address = addrs[2]
    var e_address = addrs[3]
    var rows = params[0]
    var cols = params[1]
    if rows <= 0 or cols <= 0:
        raise Error("dequantize_int15: rows and cols must be positive, got " + String(rows) + " x " + String(cols))
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var dh = _words_in[DType.int8](ctx, h_address, rows * cols, there & 2 != 0)
    var dl = _words_in[DType.int8](ctx, l_address, rows * cols, there & 4 != 0)
    var de = _words_in[DType.int32](ctx, e_address, rows, there & 8 != 0)
    var dy = answer_words[DType.float32](ctx, y_address, rows * cols, there & 1 != 0)
    dequantize_planes_int15_device(ctx, dy, dh, dl, de, rows, cols)
    _words_out[DType.float32](ctx, dy, y_address, rows * cols, there & 1 != 0, MEMBER_F32)
    ctx.synchronize()
    _ = dh^
    _ = dl^
    _ = de^
    _ = dy^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()
    return rows * cols

def to_bf16_native(
    dst_addr: Int, src_addr: Int, params: List[Int], there: Int = 0
) raises -> Int:
    if len(params) != 1:
        raise Error("to_bf16: params must contain 1 value (count)")
    var dst_address = dst_addr
    var src_address = src_addr
    var count = params[0]
    if count <= 0:
        raise Error("to_bf16: count must be positive, got " + String(count))
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var dsrc = _words_in[DType.float32](ctx, src_address, count, there & 2 != 0)
    var ddst = answer_words[DType.uint16](ctx, dst_address, count, there & 1 != 0)
    bf16_narrow(ctx, ddst, dsrc, count)
    _words_out[DType.uint16](ctx, ddst, dst_address, count, there & 1 != 0, MEMBER_U16)
    ctx.synchronize()
    _ = dsrc^
    _ = ddst^
    # DEVIATION 3010: the buffers above are gone; DRAIN the frees they
    # enqueued before this block's end destroys the context. Without it
    # the MAX runtime allocator's lock is left held and the NEXT
    # enqueue_create_buffer in the process blocks for ever (DEVIATION
    # 2520's mechanism; the native backtrace of the `transformer-bf16w`
    # hang blames exactly this library). Host-side drain, no arithmetic.
    ctx.synchronize()
    return count

def from_bf16_native(
    dst_addr: Int, src_addr: Int, params: List[Int], there: Int = 0
) raises -> Int:
    if len(params) != 1:
        raise Error("from_bf16: params must contain 1 value (count)")
    var dst_address = dst_addr
    var src_address = src_addr
    var count = params[0]
    if count <= 0:
        raise Error("from_bf16: count must be positive, got " + String(count))
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var dsrc = _words_in[DType.uint16](ctx, src_address, count, there & 2 != 0)
    var ddst = answer_words[DType.float32](ctx, dst_address, count, there & 1 != 0)
    bf16_widen(ctx, ddst, dsrc, count)
    _words_out[DType.float32](ctx, ddst, dst_address, count, there & 1 != 0, MEMBER_F32)
    ctx.synchronize()
    _ = dsrc^
    _ = ddst^
    # DEVIATION 3010: the buffers above are gone; DRAIN the frees they
    # enqueued before this block's end destroys the context. Without it
    # the MAX runtime allocator's lock is left held and the NEXT
    # enqueue_create_buffer in the process blocks for ever (DEVIATION
    # 2520's mechanism; the native backtrace of the `transformer-bf16w`
    # hang blames exactly this library). Host-side drain, no arithmetic.
    ctx.synchronize()
    return count

def from_f16_native(
    dst_addr: Int, src_addr: Int, params: List[Int], there: Int = 0
) raises -> Int:
    if len(params) != 1:
        raise Error("from_f16: params must contain 1 value (count)")
    var dst_address = dst_addr
    var src_address = src_addr
    var count = params[0]
    if count <= 0:
        raise Error("from_f16: count must be positive, got " + String(count))
    var ctx = process_ctx[_DEVCTX_SLOT]()
    from_f16_device(ctx, f32_ptr(dst_address), u16_ptr(src_address), count, there)
    return count

