# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GPU column of the pharmacometrics numerics (lane pk-ode-1): the inputs are uploaded once, ONE launch runs
every unit (one thread per matrix, (matrix, time) pair or subject; pkpd/kernels.mojo), the results come back in one
synchronize. No host step between upload and download."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.shared_slot import shared_slot_published, shared_slot_publish, SHARED_SLOT_PUBLISHED
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_lent import answer_land, answer_words, lent_words
from core.member_dtypes import MEMBER_F32
from core.neural_context import device_slot_ctx
from core.session_queue import PKPD_EXPM_CTX_SLOT  # (lane w905a: linalg.expm's own name on the session's queue)
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import (
    PK_MMAX, PK_METHOD_ANALYTIC3, PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_STAT_WORDS, PK_TERMS_MAX, PK_TERM_WORDS,
    PK_METHOD_RK45_TANGENT, PK_METHOD_BDF_TANGENT, PK_METHOD_EXPM_TANGENT, PK_TANGENT_PIV,
)
from pkpd.records_device import pk_records_device
from pkpd.expm_bodies import pk_expm_ws_words
from pkpd.engine import pk_engine_words
from pkpd.kernels import pk_expm_kernel, pk_expm_affine_kernel, pk_sim_kernel
from pkpd.pkpd_dispatch import pk_word, pk_real, pk_fptr, pk_iptr, pkpd_affine_words

#: Threads per block. A subject's thread carries the engine's scalars and its solver's loop state in registers; a
#: small block keeps occupancy from collapsing on the register-heavy integrators (cost reasoning, every vendor).
comptime _TPB = 64


def _grid(units: Int) -> Int:
    return (units + _TPB - 1) // _TPB if units > 0 else 1


struct _PkpdContext(Defaultable, Movable):
    """ONE process-lifetime DeviceContext for every pkpd entry (the x_cluster `_ClusterContext` pattern: a context
    per call tore down while buffers lived; on Metal it exhausts the command queues). One slot per numeric tier."""
    var ctx: Optional[DeviceContext]
    var ctx_lock: List[Int64]

    def __init__(out self):
        self.ctx = Optional[DeviceContext]()
        # word 1: the published word (core/shared_slot.mojo THE PUBLISHED WORD; a layout extension, lane concurrency)
        self.ctx_lock = List[Int64](length=SHARED_SLOT_PUBLISHED + 1, fill=Int64(0))


comptime _CTX_NAME = "MojolearnPkpdContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnPkpdContextFastV1"
comptime PKPD_CONTEXT = SharedSlot[_PkpdContext, _CTX_NAME, 1]


def pkpd_ctx() raises -> DeviceContext:
    var slot = PKPD_CONTEXT.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].ctx_lock.unsafe_ptr())
    # lane concurrency: lock-free after the first creation (was the slot's spin lock on every call)
    if shared_slot_published(word, len(slot[].ctx_lock)):
        return slot[].ctx.value().copy()
    shared_slot_lock(word)
    try:
        if not slot[].ctx:
            slot[].ctx = DeviceContext()
        shared_slot_publish(word, len(slot[].ctx_lock))
        return slot[].ctx.value().copy()
    finally:
        shared_slot_unlock(word)


def _up_f(ctx: DeviceContext, address: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    var buf = ctx.enqueue_create_buffer[DType.float32](count if count > 0 else 1)
    if count > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=pk_fptr(address))
    return buf^


def _up_i(ctx: DeviceContext, address: Int, count: Int) raises -> DeviceBuffer[DType.int32]:
    var buf = ctx.enqueue_create_buffer[DType.int32](count if count > 0 else 1)
    if count > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=pk_iptr(address))
    return buf^


def pkpd_expm_device(aa: Int, pp: Int) raises:
    """On the session's queue (core/session_queue.mojo PKPD_EXPM_CTX_SLOT): A is read and dst left on the device where the
    request's third word says they lie there."""
    var b = pk_word(pp, 0)
    var n = pk_word(pp, 1)
    var there = pk_word(pp, 2)
    var cells = b * n * n
    var words = pk_expm_ws_words(n)
    var ctx = device_slot_ctx[PKPD_EXPM_CTX_SLOT](0)  # (as `pkpd_ctx`: device 0, one published read and one copy)
    var d_a = lent_words[DType.float32](ctx, pk_word(aa, 0), cells, there & 1 != 0)
    var d_dst = answer_words[DType.float32](ctx, pk_word(aa, 1), cells, there & 2 != 0)
    var d_st = ctx.enqueue_create_buffer[DType.int32](b)
    var d_ws = ctx.enqueue_create_buffer[DType.float32](b * words)
    # lane w641: n pivot words per matrix (pkpd/units.mojo `pk_expm_unit`; was PK_MMAX, the 17 x 17 bound)
    var d_piv = ctx.enqueue_create_buffer[DType.int32](b * n)
    ctx.enqueue_function[pk_expm_kernel](
        d_a.unsafe_ptr(), d_dst.unsafe_ptr(), d_st.unsafe_ptr(), d_ws.unsafe_ptr(), d_piv.unsafe_ptr(), Int32(b),
        Int32(n), Int32(words), grid_dim=_grid(b), block_dim=_TPB,
    )
    answer_land[DType.float32](ctx, d_dst, pk_word(aa, 1), cells, there & 2 != 0, MEMBER_F32)
    ctx.enqueue_copy(dst_ptr=pk_iptr(pk_word(aa, 2)), src_buf=d_st)
    ctx.synchronize()
    _ = d_a^
    _ = d_dst^
    _ = d_st^
    _ = d_ws^
    _ = d_piv^


def pkpd_expm_affine_device(aa: Int, pp: Int) raises:
    """On the session's queue, as `pkpd_expm_device`: A, x0 and u are read and dst left on the device where the request's
    fourth word says they lie there."""
    var b = pk_word(pp, 0)
    var n = pk_word(pp, 1)
    var m = pk_word(pp, 2)
    var there = pk_word(pp, 3)
    var units = b * m
    var words = pkpd_affine_words(n)
    var ctx = device_slot_ctx[PKPD_EXPM_CTX_SLOT](0)
    var d_a = lent_words[DType.float32](ctx, pk_word(aa, 0), b * n * n, there & 1 != 0)
    var d_x0 = lent_words[DType.float32](ctx, pk_word(aa, 1), b * n, there & 2 != 0)
    var d_u = lent_words[DType.float32](ctx, pk_word(aa, 2), b * n, there & 4 != 0)
    var d_t = _up_f(ctx, pk_word(aa, 3), m)
    var d_dst = answer_words[DType.float32](ctx, pk_word(aa, 4), units * n, there & 8 != 0)
    var d_st = ctx.enqueue_create_buffer[DType.int32](units)
    var d_ws = ctx.enqueue_create_buffer[DType.float32](units * words)
    var d_piv = ctx.enqueue_create_buffer[DType.int32](units * PK_MMAX)
    ctx.enqueue_function[pk_expm_affine_kernel](
        d_a.unsafe_ptr(), d_x0.unsafe_ptr(), d_u.unsafe_ptr(), d_t.unsafe_ptr(), d_dst.unsafe_ptr(),
        d_st.unsafe_ptr(), d_ws.unsafe_ptr(), d_piv.unsafe_ptr(), Int32(units), Int32(n), Int32(m), Int32(words),
        grid_dim=_grid(units), block_dim=_TPB,
    )
    answer_land[DType.float32](ctx, d_dst, pk_word(aa, 4), units * n, there & 8 != 0, MEMBER_F32)
    ctx.enqueue_copy(dst_ptr=pk_iptr(pk_word(aa, 5)), src_buf=d_st)
    ctx.synchronize()
    _ = d_a^
    _ = d_x0^
    _ = d_u^
    _ = d_t^
    _ = d_dst^
    _ = d_st^
    _ = d_ws^
    _ = d_piv^


def _sim_device[METHOD: Int](aa: Int, pp: Int, ff: Int) raises:
    var route = pk_word(pp, 1)
    var n = pk_word(pp, 2)
    var subjects = pk_word(pp, 3)
    var rows = pk_word(pp, 4)
    var nparams = pk_word(pp, 5)
    var words = pk_engine_words(METHOD, route, n)
    var pivots = PK_MMAX
    comptime if METHOD == PK_METHOD_EXPM_TANGENT:
        words = pk_engine_words(PK_METHOD_EXPM, route, n)  # lane w1116: the linear propagator's words
    comptime if (METHOD == PK_METHOD_RK45_TANGENT or METHOD == PK_METHOD_BDF_TANGENT
                 or METHOD == PK_METHOD_EXPM_TANGENT):
        pivots = PK_TANGENT_PIV  # a tangent unit's pivot words (pkpd/units.mojo `pk_sim_unit`)
    var ctx = pkpd_ctx()
    var records = pk_records_device(ctx, pk_word(aa, 0), pk_word(aa, 1), rows)
    var d_off = _up_i(ctx, pk_word(aa, 2), subjects + 1)
    var d_prm = _up_f(ctx, pk_word(aa, 3), subjects * nparams)
    var d_dmod = _up_f(ctx, pk_word(aa, 4), subjects * 4 * n)
    var d_x0 = _up_f(ctx, pk_word(aa, 5), subjects * n)
    var d_spec = _up_i(ctx, pk_word(aa, 6), 1 + PK_TERM_WORDS * PK_TERMS_MAX)
    var d_out = ctx.enqueue_create_buffer[DType.float32](rows * n)
    var d_stat = ctx.enqueue_create_buffer[DType.int32](subjects * PK_STAT_WORDS)
    var d_ws = ctx.enqueue_create_buffer[DType.float32](subjects * words)
    var d_piv = ctx.enqueue_create_buffer[DType.int32](subjects * pivots)
    ctx.enqueue_function[pk_sim_kernel[METHOD]](
        records.rf.unsafe_ptr(), records.ri.unsafe_ptr(), d_off.unsafe_ptr(), d_prm.unsafe_ptr(), d_dmod.unsafe_ptr(),
        d_x0.unsafe_ptr(), d_spec.unsafe_ptr(), d_out.unsafe_ptr(), d_stat.unsafe_ptr(), d_ws.unsafe_ptr(),
        d_piv.unsafe_ptr(), Int32(subjects), Int32(rows), Int32(route), Int32(n), Int32(nparams),
        Int32(pk_word(pp, 6)), Int32(pk_word(pp, 7)), Int32(pk_word(pp, 8)), Float32(pk_real(ff, 0)),
        Float32(pk_real(ff, 1)), Float32(pk_real(ff, 2)), Float32(pk_real(ff, 3)), Float32(pk_real(ff, 4)),
        Float32(pk_real(ff, 5)), Int32(words), grid_dim=_grid(subjects), block_dim=_TPB,
    )
    ctx.enqueue_copy(dst_ptr=pk_fptr(pk_word(aa, 7)), src_buf=d_out)
    ctx.enqueue_copy(dst_ptr=pk_iptr(pk_word(aa, 8)), src_buf=d_stat)
    ctx.synchronize()
    _ = records^
    _ = d_off^
    _ = d_prm^
    _ = d_dmod^
    _ = d_x0^
    _ = d_spec^
    _ = d_out^
    _ = d_stat^
    _ = d_ws^
    _ = d_piv^


def pkpd_sim_device(aa: Int, pp: Int, ff: Int) raises:
    var method = pk_word(pp, 0)
    if method == PK_METHOD_ANALYTIC3:
        _sim_device[PK_METHOD_ANALYTIC3](aa, pp, ff)
    elif method == PK_METHOD_EXPM:
        _sim_device[PK_METHOD_EXPM](aa, pp, ff)
    elif method == PK_METHOD_RK45:
        _sim_device[PK_METHOD_RK45](aa, pp, ff)
    elif method == PK_METHOD_BDF:
        _sim_device[PK_METHOD_BDF](aa, pp, ff)
    # lane w1116: the tangent units of a caller who asked for sensitivities (once per call, after the four plain methods)
    elif method == PK_METHOD_RK45_TANGENT:
        _sim_device[PK_METHOD_RK45_TANGENT](aa, pp, ff)
    elif method == PK_METHOD_BDF_TANGENT:
        _sim_device[PK_METHOD_BDF_TANGENT](aa, pp, ff)
    else:
        _sim_device[PK_METHOD_EXPM_TANGENT](aa, pp, ff)
