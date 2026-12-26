# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GPU column of the drug-development family (lane nf-pharmadev, 2026-12-01): the inputs are uploaded once, ONE
launch runs every unit (one thread per subject; pharmadev/kernels.mojo), the results come back in one synchronize.
No host step between upload and download."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.lent_io import is_lent_word, lent_in, lent_out, lent_land, lent_wide  # lane w923
from core.session_context import sequence_ctx
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.shared_slot import shared_slot_published, shared_slot_publish, SHARED_SLOT_PUBLISHED
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from pkpd.bodies import FPtr, IPtr
from pkpd.pkpd_dispatch import pk_word, pk_real, pk_fptr, pk_iptr
from pharmadev.codes import PD_NCA_WORDS, PD_NCA_INTS, PD_DRC_STATS, PD_DRC_INTS
from pharmadev.kernels import pd_nca_kernel, pd_drc_kernel, pd_pbpk_kernel, pd_be_kernel
from pharmadev.be_bodies import PD_BE_WORDS, pd_be_ws_words
from core.d64_words import dw
from pharmadev.codes import PB_N, PB_PRM, PB_PHYS, PB_CONC
from pkpd.codes import (
    PK_MMAX, PK_ROUTE_IV, PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_STAT_WORDS, PK_REC_F, PK_REC_I,
    PK_TERMS_MAX, PK_TERM_WORDS,
)
from pkpd.engine import pk_engine_words
from pharmadev.drc_bodies import pd_drc_ws_words

#: Threads per block. A unit's thread carries its scalars and loop state in registers; a small block keeps occupancy
#: from collapsing on the register-heavy units (cost reasoning, every vendor; pkpd's choice).
comptime _TPB = 64


def _grid(units: Int) -> Int:
    return (units + _TPB - 1) // _TPB if units > 0 else 1


struct _PharmadevContext(Defaultable, Movable):
    """ONE process-lifetime DeviceContext for every pharmadev entry (the pkpd `_PkpdContext` pattern: a context per
    call tore down while buffers lived; on Metal it exhausts the command queues). One slot per numeric tier."""
    var ctx: Optional[DeviceContext]
    var ctx_lock: List[Int64]

    def __init__(out self):
        self.ctx = Optional[DeviceContext]()
        # word 1: the published word (core/shared_slot.mojo THE PUBLISHED WORD; a layout extension, lane concurrency)
        self.ctx_lock = List[Int64](length=SHARED_SLOT_PUBLISHED + 1, fill=Int64(0))


comptime _CTX_NAME = "MojolearnPharmadevContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnPharmadevContextFastV1"
comptime PHARMADEV_CONTEXT = SharedSlot[_PharmadevContext, _CTX_NAME, 1]


def pharmadev_ctx() raises -> DeviceContext:
    var slot = PHARMADEV_CONTEXT.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].ctx_lock.unsafe_ptr())
    # lane concurrency: lock-free after the first creation (was the slot's spin lock on every call)
    if shared_slot_published(word, len(slot[].ctx_lock)):
        return slot[].ctx.value().copy()
    shared_slot_lock(word)
    try:
        if not slot[].ctx:
            slot[].ctx = sequence_ctx()  # a copy of the session's one context: its tensors are read on their queue
        shared_slot_publish(word, len(slot[].ctx_lock))
        return slot[].ctx.value().copy()
    finally:
        shared_slot_unlock(word)


def _up_f(ctx: DeviceContext, address: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """An input of `count` words: uploaded, or a lent array's own (core/lent_io.mojo; lane w923)."""
    if count > 0:
        return lent_in(ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address), count)
    return ctx.enqueue_create_buffer[DType.float32](1)


def _up_i(ctx: DeviceContext, address: Int, count: Int) raises -> DeviceBuffer[DType.int32]:
    var buf = ctx.enqueue_create_buffer[DType.int32](count if count > 0 else 1)
    if count > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=pk_iptr(address))
    return buf^


def pd_nca_device(aa: Int, pp: Int, ff: Int) raises:
    var subjects = pk_word(pp, 0)
    var rows = pk_word(pp, 1)
    var ctx = pharmadev_ctx()
    var d_t = _up_f(ctx, pk_word(aa, 0), rows)
    var d_c = _up_f(ctx, pk_word(aa, 1), rows)
    var d_off = _up_i(ctx, pk_word(aa, 2), subjects + 1)
    var d_dose = _up_f(ctx, pk_word(aa, 3), subjects)
    var d_dur = _up_f(ctx, pk_word(aa, 4), subjects)
    var d_ws = ctx.enqueue_create_buffer[DType.float32](2 * rows)
    var d_out = ctx.enqueue_create_buffer[DType.float32](PD_NCA_WORDS * subjects)
    var d_ist = ctx.enqueue_create_buffer[DType.int32](PD_NCA_INTS * subjects)
    ctx.enqueue_function[pd_nca_kernel](
        d_t.unsafe_ptr(), d_c.unsafe_ptr(), d_off.unsafe_ptr(), d_dose.unsafe_ptr(), d_dur.unsafe_ptr(),
        d_ws.unsafe_ptr(), d_out.unsafe_ptr(), d_ist.unsafe_ptr(), Int32(subjects), Int32(rows),
        Int32(pk_word(pp, 2)), Int32(pk_word(pp, 3)), Int32(pk_word(pp, 4)), Int32(pk_word(pp, 5)),
        Int32(pk_word(pp, 6)), Float32(pk_real(ff, 0)), grid_dim=_grid(subjects), block_dim=_TPB,
    )
    ctx.enqueue_copy(dst_ptr=pk_fptr(pk_word(aa, 5)), src_buf=d_out)
    ctx.enqueue_copy(dst_ptr=pk_iptr(pk_word(aa, 6)), src_buf=d_ist)
    ctx.synchronize()
    _ = d_t^
    _ = d_c^
    _ = d_off^
    _ = d_dose^
    _ = d_dur^
    _ = d_ws^
    _ = d_out^
    _ = d_ist^


def pd_drc_device(aa: Int, pp: Int, ff: Int) raises:
    var model = pk_word(pp, 0)
    var curves = pk_word(pp, 1)
    var rows = pk_word(pp, 2)
    var p = pk_word(pp, 3)
    var has_w = pk_word(pp, 5) != 0
    var has_start = pk_word(pp, 6) != 0
    var ctx = pharmadev_ctx()
    var d_dose = _up_f(ctx, pk_word(aa, 0), rows)
    var d_resp = _up_f(ctx, pk_word(aa, 1), rows)
    var d_w = _up_f(ctx, pk_word(aa, 2), rows if has_w else 0)
    var d_off = _up_i(ctx, pk_word(aa, 3), curves + 1)
    var d_start = _up_f(ctx, pk_word(aa, 4), curves * p if has_start else 0)
    var d_ws = ctx.enqueue_create_buffer[DType.float32](pd_drc_ws_words(rows, curves, p))
    var params_at = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=pk_word(aa, 5))
    var se_at = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=pk_word(aa, 6))
    var d_params = lent_out(ctx, params_at, curves * p)
    var d_se = lent_out(ctx, se_at, curves * p)
    var d_stats = ctx.enqueue_create_buffer[DType.float32](PD_DRC_STATS * curves)
    var d_ist = ctx.enqueue_create_buffer[DType.int32](PD_DRC_INTS * curves)
    ctx.enqueue_function[pd_drc_kernel](
        d_dose.unsafe_ptr(), d_resp.unsafe_ptr(), d_w.unsafe_ptr(), d_start.unsafe_ptr(), d_off.unsafe_ptr(),
        d_ws.unsafe_ptr(), d_params.unsafe_ptr(), d_se.unsafe_ptr(), d_stats.unsafe_ptr(), d_ist.unsafe_ptr(),
        Int32(curves), Int32(model), Int32(p), Int32(pk_word(pp, 4)), Int32(1 if has_w else 0),
        Int32(1 if has_start else 0), Float32(pk_real(ff, 0)), grid_dim=_grid(curves), block_dim=_TPB,
    )
    lent_land(ctx, params_at, d_params)
    lent_land(ctx, se_at, d_se)
    ctx.enqueue_copy(dst_ptr=pk_fptr(pk_word(aa, 7)), src_buf=d_stats)
    ctx.enqueue_copy(dst_ptr=pk_iptr(pk_word(aa, 8)), src_buf=d_ist)
    ctx.synchronize()
    _ = d_dose^
    _ = d_resp^
    _ = d_w^
    _ = d_off^
    _ = d_start^
    _ = d_ws^
    _ = d_params^
    _ = d_se^
    _ = d_stats^
    _ = d_ist^


def _pbpk_device[METHOD: Int](aa: Int, pp: Int, ff: Int) raises:
    var subjects = pk_word(pp, 1)
    var rows = pk_word(pp, 2)
    var words = PB_PRM + pk_engine_words(METHOD, PK_ROUTE_IV, PB_N)
    var ctx = pharmadev_ctx()
    var d_rf = _up_f(ctx, pk_word(aa, 0), rows * PK_REC_F)
    var d_ri = _up_i(ctx, pk_word(aa, 1), rows * PK_REC_I)
    var d_off = _up_i(ctx, pk_word(aa, 2), subjects + 1)
    var d_phys = _up_f(ctx, pk_word(aa, 3), subjects * PB_PHYS)
    var d_dmod = _up_f(ctx, pk_word(aa, 4), subjects * 4 * PB_N)
    var d_x0 = _up_f(ctx, pk_word(aa, 5), subjects * PB_N)
    var d_spec = _up_i(ctx, pk_word(aa, 6), 1 + PK_TERM_WORDS * PK_TERMS_MAX)
    var d_out = ctx.enqueue_create_buffer[DType.float32](rows * PB_N)
    var d_conc = ctx.enqueue_create_buffer[DType.float32](rows * PB_CONC)
    var d_stat = ctx.enqueue_create_buffer[DType.int32](subjects * PK_STAT_WORDS)
    var d_ws = ctx.enqueue_create_buffer[DType.float32](subjects * words)
    var d_piv = ctx.enqueue_create_buffer[DType.int32](subjects * PK_MMAX)
    ctx.enqueue_function[pd_pbpk_kernel[METHOD]](
        d_rf.unsafe_ptr(), d_ri.unsafe_ptr(), d_off.unsafe_ptr(), d_phys.unsafe_ptr(), d_dmod.unsafe_ptr(),
        d_x0.unsafe_ptr(), d_spec.unsafe_ptr(), d_out.unsafe_ptr(), d_conc.unsafe_ptr(), d_stat.unsafe_ptr(),
        d_ws.unsafe_ptr(), d_piv.unsafe_ptr(), Int32(subjects), Int32(rows), Int32(pk_word(pp, 3)),
        Int32(pk_word(pp, 4)), Int32(pk_word(pp, 5)), Int32(pk_word(pp, 6)), Float32(pk_real(ff, 0)),
        Float32(pk_real(ff, 1)), Float32(pk_real(ff, 2)), Float32(pk_real(ff, 3)), Float32(pk_real(ff, 4)),
        Float32(pk_real(ff, 5)), Int32(words), grid_dim=_grid(subjects), block_dim=_TPB,
    )
    ctx.enqueue_copy(dst_ptr=pk_fptr(pk_word(aa, 7)), src_buf=d_out)
    ctx.enqueue_copy(dst_ptr=pk_fptr(pk_word(aa, 8)), src_buf=d_conc)
    ctx.enqueue_copy(dst_ptr=pk_iptr(pk_word(aa, 9)), src_buf=d_stat)
    ctx.synchronize()
    _ = d_rf^
    _ = d_ri^
    _ = d_off^
    _ = d_phys^
    _ = d_dmod^
    _ = d_x0^
    _ = d_spec^
    _ = d_out^
    _ = d_conc^
    _ = d_stat^
    _ = d_ws^
    _ = d_piv^


def _up_w(ctx: DeviceContext, address: Int, count: Int) raises -> DeviceBuffer[DType.uint64]:
    """`count` float64 values at `address` as their IEEE words: uploaded, or a lent array's own."""
    if count > 0 and is_lent_word(address):
        return lent_wide(ctx, address, count)
    var buf = ctx.enqueue_create_buffer[DType.uint64](count if count > 0 else 1)
    if count > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address))
    return buf^


def pd_be_device(aa: Int, pp: Int, ff: Int) raises:
    """Bioequivalence on the device (lane cov-nf-c-gpu-bayesbe, 2026-12-01): one upload of the test and reference
    values (and the sequences of a 2x2 design), ONE launch (one thread per metric), one download of the table and the
    refusal words."""
    var design = pk_word(pp, 0)
    var n_t = pk_word(pp, 1)
    var n_r = pk_word(pp, 2)
    var metrics = pk_word(pp, 3)
    var ctx = pharmadev_ctx()
    var d_test = _up_w(ctx, pk_word(aa, 0), n_t * metrics)
    var d_ref = _up_w(ctx, pk_word(aa, 1), n_r * metrics)
    var d_seq = _up_i(ctx, pk_word(aa, 2), n_t if pk_word(aa, 2) != 0 else 0)
    var d_ws = ctx.enqueue_create_buffer[DType.uint64](max(metrics * pd_be_ws_words(n_t, n_r), 1))
    var d_out = ctx.enqueue_create_buffer[DType.uint64](max(PD_BE_WORDS * metrics, 1))
    var d_err = ctx.enqueue_create_buffer[DType.int32](max(2 * metrics, 1))
    ctx.enqueue_function[pd_be_kernel](
        d_test.unsafe_ptr(), d_ref.unsafe_ptr(), d_seq.unsafe_ptr(), d_ws.unsafe_ptr(), d_out.unsafe_ptr(),
        d_err.unsafe_ptr(), Int32(design), Int32(n_t), Int32(n_r), Int32(metrics), dw(pk_real(ff, 0)),
        dw(pk_real(ff, 1)), dw(pk_real(ff, 2)), grid_dim=_grid(metrics), block_dim=_TPB,
    )
    var out_view = d_out.create_sub_buffer[DType.uint64](0, PD_BE_WORDS * metrics)
    var err_view = d_err.create_sub_buffer[DType.int32](0, 2 * metrics)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=pk_word(aa, 3)),
                     src_buf=out_view)
    ctx.enqueue_copy(dst_ptr=pk_iptr(pk_word(aa, 4)), src_buf=err_view)
    ctx.synchronize()
    _ = out_view^
    _ = err_view^
    _ = d_test^
    _ = d_ref^
    _ = d_seq^
    _ = d_ws^
    _ = d_out^
    _ = d_err^


def pd_pbpk_device(aa: Int, pp: Int, ff: Int) raises:
    var method = pk_word(pp, 0)
    if method == PK_METHOD_EXPM:
        _pbpk_device[PK_METHOD_EXPM](aa, pp, ff)
    elif method == PK_METHOD_RK45:
        _pbpk_device[PK_METHOD_RK45](aa, pp, ff)
    else:
        _pbpk_device[PK_METHOD_BDF](aa, pp, ff)
