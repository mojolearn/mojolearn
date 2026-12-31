# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN OPERATOR WHOSE NUMBERS STAY ON THE DEVICE (lane w1283, 2026-12-31): what `operator_from_matrix` and `operator_diagonal`
do with a matrix or a diagonal lent there. Its words are copied, device to device, into a slot of the resident store
(core/fold_x_device.mojo FOLD_X_STORE), the operator names the slot (operators/words.mojo ON_HELD), and the RESULT that answers
the operator owns it: a device field beside the operator's, whose free gives the slot back. The operator is read by whatever
call is given it while that RESULT lives (a session keeps the RESULTs of its nodes until it is reset), and refused after.

A MATRIX is held as it was lent, dense by rows. A solver given the operator alone reads it as a dense matrix on the device; a
product makes of it the CSR of its nonzeros, or of its transpose's, by three launches when its runner is made: `dense_csr`,
the one body that spectral/sparse_lent.mojo's solvers have too. The words of both are those of the host's CSR.

CARE: once per operator made and once per runner; nothing in a product. No state: the free callback a field carries is this
binary's own copy, over the one store every library of the process shares."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import device_words_copy, lent_home
from core.device_result import _DL_DEVICE
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.fold_x_device import FOLD_X_STORE
from core.launch_words import launch_tid as _gid
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray, result_device_field
from core.session_context import sequence_ctx
from operators.words import operator_held

comptime F32Ptr = MutPointer[Float32, MutAnyOrigin]
comptime I32Ptr = MutPointer[Int32, MutAnyOrigin]
comptime _TPB = 256
#: the RESULT's field that owns the slot; no output of a function (a reserved name: it begins with '@')
comptime HELD_FIELD = "@held"


# ---------------------------------------------------------------- a dense matrix' nonzeros


def dense_count_kernel(a: F32Ptr, rows: Int64, cols: Int64, by_row: Int64, by_col: Int64, counts: I32Ptr):
    """Row r's nonzeros (a NaN is one) of the matrix whose element (r, c) is a[r by_row + c by_col]; 0 after the last."""
    var r = _gid()
    if r < Int(rows):
        var count = 0
        for c in range(Int(cols)):
            if a.unsafe_load(r * Int(by_row) + c * Int(by_col)) != Float32(0.0):
                count += 1
        counts.unsafe_store(r, Int32(count))
    elif r == Int(rows):
        counts.unsafe_store(r, Int32(0))


def dense_fill_kernel(a: F32Ptr, rows: Int64, cols: Int64, by_row: Int64, by_col: Int64, offsets: I32Ptr,
                      columns: I32Ptr, values: F32Ptr):
    var r = _gid()
    if r < Int(rows):
        var at = Int(offsets.unsafe_load(r))
        for c in range(Int(cols)):
            var v = a.unsafe_load(r * Int(by_row) + c * Int(by_col))
            if v != Float32(0.0):
                columns.unsafe_store(at, Int32(c))
                values.unsafe_store(at, v)
                at += 1


def dense_csr(
    ctx: DeviceContext, dense: Int, rows: Int, cols: Int, by_columns: Bool, mut offsets: DeviceBuffer[DType.int32],
    mut columns: DeviceBuffer[DType.int32], mut values: DeviceBuffer[DType.float32],
) raises -> Int:
    """The CSR of the nonzeros of the C-order array at device `dense`: rows x cols, or with `by_columns` its cols x rows one's
    transpose. How many there are, the one word home; the last launch is enqueued."""
    var a = F32Ptr(unsafe_from_address=dense)
    var by_row = 1 if by_columns else cols
    var by_col = rows if by_columns else 1
    offsets = ctx.enqueue_create_buffer[DType.int32](rows + 1)
    var sums = ctx.enqueue_create_buffer[DType.int32](frs_scan_blocks(rows + 1))
    ctx.enqueue_function[dense_count_kernel](a, Int64(rows), Int64(cols), Int64(by_row), Int64(by_col), offsets.unsafe_ptr(),
                                             grid_dim=(rows + _TPB) // _TPB, block_dim=_TPB)
    frs_exclusive_scan(ctx, offsets, rows + 1, sums)
    var total = List[Int32](length=1, fill=Int32(0))
    var last = offsets.create_sub_buffer[DType.int32](rows, 1)
    ctx.enqueue_copy(dst_ptr=total.unsafe_ptr(), src_buf=last)
    ctx.synchronize()
    _ = last^  # read by the copy, `sums` written by the scan: named after the wait
    _ = sums^
    var entries = Int(total[0])
    columns = ctx.enqueue_create_buffer[DType.int32](max(entries, 1))
    values = ctx.enqueue_create_buffer[DType.float32](max(entries, 1))
    ctx.enqueue_function[dense_fill_kernel](a, Int64(rows), Int64(cols), Int64(by_row), Int64(by_col), offsets.unsafe_ptr(),
                                            columns.unsafe_ptr(), values.unsafe_ptr(),
                                            grid_dim=max(1, (rows + _TPB - 1) // _TPB), block_dim=_TPB)
    return entries


# ---------------------------------------------------------------- the slot and its owner


def held_free(owner: Int) abi("C") -> NoneType:
    """Slot `owner` of the resident store given back, once, by the RESULT's last holder (core/device_result.mojo
    `device_result_free`'s twin: any thread, under the device-work lock). Never raises; 0 does nothing."""
    if owner == 0:
        return None
    var hold = DeviceWorkHold(device_work_entry_root0())
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        try:
            FOLD_X_STORE.get_or_create_ptr()[].free(sequence_ctx(), owner)
        except:
            pass  # (a slot already freed: nothing of another's is touched)
    hold.give()
    return None


def _held_field(address: Int, count: Int, slot: Int) -> ResultArray:
    """The RESULT's device field over the slot's words, which gives the slot back with the RESULT's last holder
    (core/device_result.mojo `device_result_field` with this file's free)."""
    var callback: def(Int) thin abi("C") -> NoneType = held_free
    var code = Pointer(to=callback).unsafe_bitcast[Int]()[]
    _ = callback
    return result_device_field(String(HELD_FIELD), MEMBER_F32, [count], address, _DL_DEVICE, 0, slot, code)


def operator_held_of(form: Int, address: Int, rows: Int, cols: Int, count: Int, mut fields: List[ResultArray]) raises -> List[UInt32]:
    """The operator (HELD_*) of the `count` float32 words lent at device `address`, copied into a slot that the field appended
    to `fields` owns. Waits: the caller's words may change after the call."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var store = FOLD_X_STORE.get_or_create_ptr()
        var slot = store[].create(ctx, count)
        var there = 0
        try:
            there = Int(store[].ptr(slot, count))
            device_words_copy(ctx, there, address, count)
        except problem:
            held_free(slot)
            raise problem^
        fields.append(_held_field(there, count, slot))
        return operator_held(form, rows, cols, slot, there)


def held_home(address: Int, rows: Int, cols: Int) raises -> List[Float32]:
    """The dense matrix an operator holds (operators/words.mojo `operator_held_dense`), brought to the host for a step that
    reads its entries there: counted."""
    return lent_home(address, rows * cols)
