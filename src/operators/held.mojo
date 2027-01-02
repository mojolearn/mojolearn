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

A MULTIGRID HIERARCHY (lane w1332) lies in one slot, each matrix' three arrays as its host words have them (multigrid/hierarchy_held.mojo): a
product reads them there, and the transpose of one that is not symmetric is turned there (`csr_turned`).

A FORM OF FINITE ELEMENTS (fem/fem_entry.mojo `_operator`) is two CSR matrices in one slot, made there by its own launches.

CARE: once per operator made and once per runner; nothing in a product. No state: the free callback a field carries is this
binary's own copy, over the one store every library of the process shares."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.csr_turn import TurnAt, csr_turn_room, csr_turn_structure, csr_turn_values
from core.device_lent import device_view, device_words_copy, lent_home
from core.device_result import _DL_DEVICE
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.fold_x_device import FOLD_X_STORE
from core.launch_words import launch_tid as _gid
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray, result_device_field
from core.session_context import sequence_ctx
from core.width_words import ueq
from operators.words import OpWords, held_address, held_words, operator_held

comptime I32Ptr = MutPointer[Int32, MutAnyOrigin]
comptime _TPB = 256
#: the RESULT's field that owns the slot; no output of a function (a reserved name: it begins with '@')
comptime HELD_FIELD = "@held"


# ---------------------------------------------------------------- a dense matrix' nonzeros


def dense_count_kernel[W: DType](a: MutPointer[Scalar[W], MutAnyOrigin], rows: Int64, cols: Int64, by_row: Int64, by_col: Int64, counts: I32Ptr):
    """Row r's nonzeros (a NaN is one) of the matrix whose element (r, c) is a[r by_row + c by_col]; 0 after the last."""
    var r = _gid()
    if r < Int(rows):
        var count = 0
        for c in range(Int(cols)):
            if not ueq(a.unsafe_load(r * Int(by_row) + c * Int(by_col)), Scalar[W](0)):
                count += 1
        counts.unsafe_store(r, Int32(count))
    elif r == Int(rows):
        counts.unsafe_store(r, Int32(0))


def dense_fill_kernel[W: DType](a: MutPointer[Scalar[W], MutAnyOrigin], rows: Int64, cols: Int64, by_row: Int64, by_col: Int64, offsets: I32Ptr,
                                columns: I32Ptr, values: MutPointer[Scalar[W], MutAnyOrigin]):
    var r = _gid()
    if r < Int(rows):
        var at = Int(offsets.unsafe_load(r))
        for c in range(Int(cols)):
            var v = a.unsafe_load(r * Int(by_row) + c * Int(by_col))
            if not ueq(v, Scalar[W](0)):
                columns.unsafe_store(at, Int32(c))
                values.unsafe_store(at, v)
                at += 1


def dense_csr[W: DType, //](
    ctx: DeviceContext, dense: Int, rows: Int, cols: Int, by_columns: Bool, mut offsets: DeviceBuffer[DType.int32],
    mut columns: DeviceBuffer[DType.int32], mut values: DeviceBuffer[W],
) raises -> Int:
    """The CSR of the nonzeros of the C-order array at device `dense`: rows x cols, or with `by_columns` its cols x rows one's
    transpose. How many there are, the one word home; the last launch is enqueued. W: float32, or float64 as its 64 bits."""
    var a = MutPointer[Scalar[W], MutAnyOrigin](unsafe_from_address=dense)
    var by_row = 1 if by_columns else cols
    var by_col = rows if by_columns else 1
    offsets = ctx.enqueue_create_buffer[DType.int32](rows + 1)
    var sums = ctx.enqueue_create_buffer[DType.int32](frs_scan_blocks(rows + 1))
    ctx.enqueue_function[dense_count_kernel[W]](a, Int64(rows), Int64(cols), Int64(by_row), Int64(by_col), offsets.unsafe_ptr(),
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
    values = ctx.enqueue_create_buffer[W](max(entries, 1))
    ctx.enqueue_function[dense_fill_kernel[W]](a, Int64(rows), Int64(cols), Int64(by_row), Int64(by_col), offsets.unsafe_ptr(),
                                            columns.unsafe_ptr(), values.unsafe_ptr(),
                                            grid_dim=max(1, (rows + _TPB - 1) // _TPB), block_dim=_TPB)
    return entries


def turned_numbers_kernel(src: MutPointer[UInt64, MutAnyOrigin], places: I32Ptr, count: Int64, dst: MutPointer[UInt64, MutAnyOrigin]):
    """Number t of a transpose: the matrix' number at places[t]."""
    var t = _gid()
    if t < Int(count):
        dst.unsafe_store(t, src.unsafe_load(Int(places.unsafe_load(t))))


def csr_turned[W: DType, //](
    ctx: DeviceContext, rows: Int, cols: Int, entries: Int, from_offsets: Int, from_columns: Int, from_values: Int,
    mut offsets: DeviceBuffer[DType.int32], mut columns: DeviceBuffer[DType.int32], mut values: DeviceBuffer[W],
) raises:
    """The transpose of the rows x cols CSR whose three arrays lie at device addresses, each row's columns ascending where the
    matrix' do (core/csr_turn.mojo). Waits. W uint64: float64 numbers, which follow their places and not the sort's 32-bit words."""
    var at = TurnAt(rows, cols, entries)
    var room = csr_turn_room(rows, cols, entries)
    if room > 2147483647:
        raise Error("ValueError: mojolearn.sparse.linalg: a matrix of " + String(entries)
            + " stored entries passes the words a 32-bit index reaches")
    var words = ctx.enqueue_create_buffer[DType.int32](room)
    var given: List[Int] = [from_offsets, from_columns, from_values]
    var to: List[Int] = [at.ptr, at.idx, at.val]
    var views = List[DeviceBuffer[DType.int32]]()  # (named after the last wait)
    for k in range((2 if W == DType.uint64 else 3) if entries > 0 else 1):  # small-loop(the matrix' three arrays)
        var count = rows + 1 if k == 0 else entries
        var theirs = device_view[DType.int32](ctx, given[k], count)
        var own = words.create_sub_buffer[DType.int32](to[k], count)
        ctx.enqueue_copy(dst_buf=own, src_buf=theirs)
        views.append(theirs^)
        views.append(own^)
    csr_turn_structure(ctx, words, rows, cols, entries)
    offsets = ctx.enqueue_create_buffer[DType.int32](cols + 1)
    columns = ctx.enqueue_create_buffer[DType.int32](max(entries, 1))
    values = ctx.enqueue_create_buffer[W](max(entries, 1))
    var starts = words.create_sub_buffer[DType.int32](at.t_ptr, cols + 1)
    ctx.enqueue_copy(dst_buf=offsets, src_buf=starts)
    if entries > 0:
        var lines = words.create_sub_buffer[DType.int32](at.t_idx, entries)
        ctx.enqueue_copy(dst_buf=columns, src_buf=lines)
        comptime if W == DType.uint64:
            var places = words.create_sub_buffer[DType.int32](at.place, entries)
            ctx.enqueue_function[turned_numbers_kernel](
                MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=from_values), places.unsafe_ptr(), Int64(entries),
                MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(values.unsafe_ptr())),
                grid_dim=(entries + _TPB - 1) // _TPB, block_dim=_TPB)
            ctx.synchronize()
            _ = places^  # a view, read by the launch the wait ended
        else:
            csr_turn_values(ctx, words, rows, cols, entries)
            var numbers = words.create_sub_buffer[W](at.key, entries)
            ctx.enqueue_copy(dst_buf=values, src_buf=numbers)
            ctx.synchronize()
            _ = numbers^
        _ = lines^  # views, read by the copies the wait ended
    ctx.synchronize()
    _ = starts^
    _ = views^
    _ = words^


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


def held_field(address: Int, count: Int, slot: Int) -> ResultArray:
    """The RESULT's device field over the slot's words, which gives the slot back with the RESULT's last holder
    (core/device_result.mojo `device_result_field` with this file's free)."""
    var callback: def(Int) thin abi("C") -> NoneType = held_free
    var code = Pointer(to=callback).unsafe_bitcast[Int]()[]
    _ = callback
    return result_device_field(String(HELD_FIELD), MEMBER_F32, [count], address, _DL_DEVICE, 0, slot, code)


def operator_held_of(form: Int, address: Int, rows: Int, cols: Int, count: Int, mut fields: List[ResultArray], wide: Bool = False) raises -> List[UInt32]:
    """The operator (HELD_*) of the `count` float32 (`wide`: float64) numbers lent at device `address`, copied into a slot that the field
    appended to `fields` owns. Waits: the caller's words may change after the call."""
    var slot = held_slot_of(address, 2 * count if wide else count, fields)
    return operator_held(form, rows, cols, slot[0], slot[1], wide=wide)


def held_slot_of(address: Int, count: Int, mut fields: List[ResultArray]) raises -> Tuple[Int, Int]:
    """(the slot, the device address of its words) of a copy of the `count` 32-bit words at device `address`, which the field
    appended to `fields` owns: one operator's numbers, or the matrices of several one behind another. Waits."""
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
        fields.append(held_field(there, count, slot))
        return (slot, there)


def held_csr_home(p: OpWords, at: Int) raises -> List[Int32]:
    """The offsets, the columns and the values of the HELD_SPARSE node at word `at`, one after another on the host, for a step that
    reads its entries there: one download, counted."""
    return lent_home[DType.int32](held_address(p, at), held_words(p, at))


def offsets_widened_kernel(src: I32Ptr, count: Int64, dst: MutPointer[Int64, MutAnyOrigin]):
    """Row offset i on thread i, as the int64 a CSR answer has."""
    var i = _gid()
    if i < Int(count):
        dst.unsafe_store(i, Int64(src.unsafe_load(i)))


def held_csr_answer(p: OpWords, at: Int, rows: Int, cols: Int, entries: Int, turned: Bool, offsets: Int, columns: Int, values: Int) raises:
    """The rows x cols HELD_SPARSE node at word `at`, or (`turned`) its transpose, into an answer's three arrays on the device:
    int64 offsets, and for `entries` above 0 int32 columns and float32 values. Nothing comes home (lane w1433). Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var source = held_address(p, at)
        var given: List[Int] = [source, source + 4 * (rows + 1), source + 4 * (rows + 1 + entries)]
        var to_ptr = ctx.enqueue_create_buffer[DType.int32](1)
        var to_idx = ctx.enqueue_create_buffer[DType.int32](1)
        var to_val = ctx.enqueue_create_buffer[DType.float32](1)
        if turned:
            csr_turned(ctx, rows, cols, entries, given[0], given[1], given[2], to_ptr, to_idx, to_val)
            given = [Int(to_ptr.unsafe_ptr()), Int(to_idx.unsafe_ptr()), Int(to_val.unsafe_ptr())]
        var count = (cols if turned else rows) + 1
        ctx.enqueue_function[offsets_widened_kernel](
            I32Ptr(unsafe_from_address=given[0]), Int64(count), MutPointer[Int64, MutAnyOrigin](unsafe_from_address=offsets),
            grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)
        if entries > 0:
            device_words_copy(ctx, columns, given[1], entries, MEMBER_I32)
            device_words_copy(ctx, values, given[2], entries)
        ctx.synchronize()
        _ = to_ptr^  # read by the launch and the copies above
        _ = to_idx^
        _ = to_val^


def held_home(address: Int, rows: Int, cols: Int) raises -> List[Float32]:
    """The dense matrix an operator holds (operators/words.mojo `operator_held_dense`), brought to the host for a step that
    reads its entries there: counted."""
    return lent_home(address, rows * cols)
