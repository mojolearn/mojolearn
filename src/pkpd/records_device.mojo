# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The event records on the device (pkpd/records.mojo): each column the caller gave is uploaded once, one launch lays
the records out by `pk_record`, one thread a record, and the engine's launch reads them where they lie. Nothing is
laid out on the host. Queued work only: the caller holds the answer to its wait. No module state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import PK_REC_F, PK_REC_I
from pkpd.pkpd_dispatch import pk_word, pk_fptr, pk_iptr
from pkpd.records import pk_columns_given, pk_record

comptime _TPB = 256


struct PkDeviceRecords(Movable):
    """The engine's records (`rf`, `ri`) and the columns the queued launch reads."""
    var rf: DeviceBuffer[DType.float32]
    var ri: DeviceBuffer[DType.int32]
    var columns_f: List[DeviceBuffer[DType.float32]]
    var columns_i: List[DeviceBuffer[DType.int32]]

    def __init__(out self, ctx: DeviceContext, rows: Int) raises:
        self.rf = ctx.enqueue_create_buffer[DType.float32](max(rows * PK_REC_F, 1))
        self.ri = ctx.enqueue_create_buffer[DType.int32](max(rows * PK_REC_I, 1))
        self.columns_f = List[DeviceBuffer[DType.float32]](capacity=4)
        self.columns_i = List[DeviceBuffer[DType.int32]](capacity=4)


def pk_records_kernel(rf: FPtr, ri: IPtr, time: FPtr, amt: FPtr, rate: FPtr, ii: FPtr, evid: IPtr, cmt: IPtr, ss: IPtr,
                      addl: IPtr, given: Int32, rows: Int32):
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if r < Int(rows):
        pk_record(rf, ri, time, amt, rate, ii, evid, cmt, ss, addl, Int(given), r)


def pk_records_device(ctx: DeviceContext, columns_f: Int, columns_i: Int, rows: Int) raises -> PkDeviceRecords:
    """The records of a request's columns, laid out by queued work. An absent column is one unread word."""
    var made = PkDeviceRecords(ctx, rows)
    for k in range(4):  # small-loop(the four float32 columns, one upload each)
        var address = pk_word(columns_f, k)
        var buf = ctx.enqueue_create_buffer[DType.float32](rows if address != 0 and rows > 0 else 1)
        if address != 0 and rows > 0:
            ctx.enqueue_copy(dst_buf=buf, src_ptr=pk_fptr(address))
        made.columns_f.append(buf^)
    for k in range(4):  # small-loop(the four int32 columns, one upload each)
        var address = pk_word(columns_i, k)
        var buf = ctx.enqueue_create_buffer[DType.int32](rows if address != 0 and rows > 0 else 1)
        if address != 0 and rows > 0:
            ctx.enqueue_copy(dst_buf=buf, src_ptr=pk_iptr(address))
        made.columns_i.append(buf^)
    if rows > 0:
        # (the columns of one list are one origin to the compiler: each is named as the kernel's own argument)
        var time = made.columns_f[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var amt = made.columns_f[1].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var rate = made.columns_f[2].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var ii = made.columns_f[3].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var evid = made.columns_i[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var cmt = made.columns_i[1].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var ss = made.columns_i[2].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var addl = made.columns_i[3].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var rf = made.rf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var ri = made.ri.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[pk_records_kernel](
            rf, ri, time, amt, rate, ii, evid, cmt, ss, addl,
            Int32(pk_columns_given(columns_f, columns_i)), Int32(rows), grid_dim=(rows + _TPB - 1) // _TPB,
            block_dim=_TPB,
        )
    return made^
