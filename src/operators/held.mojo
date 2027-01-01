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

A MULTIGRID HIERARCHY (lane w1332) lies in one slot, each matrix' three arrays as its host words have them (`cycle_held_of`): a
product reads them there, and the transpose of one that is not symmetric is turned there (`csr_turned`).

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
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray, result_device_field
from core.session_context import sequence_ctx
from operators.words import (
    HELD_DIAGONAL, HELD_SPARSE, OC_AFTER, OC_BEFORE, OC_FORM, OC_HEAD, OC_LEVELS, OC_SOLVED, OC_SYMMETRIC, ON_COLS, ON_HEAD,
    ON_KIND, ON_MATRIX, ON_ROWS, ON_WORDS, OW_HEAD, OpWords, cycle_nodes, held_address, held_words, node_entries, op_float,
    op_int, op_words, operator_cycle, operator_held,
)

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


def csr_turned(
    ctx: DeviceContext, rows: Int, cols: Int, entries: Int, from_offsets: Int, from_columns: Int, from_values: Int,
    mut offsets: DeviceBuffer[DType.int32], mut columns: DeviceBuffer[DType.int32], mut values: DeviceBuffer[DType.float32],
) raises:
    """The transpose of the rows x cols CSR whose three arrays lie at device addresses, each row's columns ascending where the
    matrix' do (core/csr_turn.mojo). Waits."""
    var at = TurnAt(rows, cols, entries)
    var room = csr_turn_room(rows, cols, entries)
    if room > 2147483647:
        raise Error("ValueError: mojolearn.sparse.linalg: a matrix of " + String(entries)
            + " stored entries passes the words a 32-bit index reaches")
    var words = ctx.enqueue_create_buffer[DType.int32](room)
    var given: List[Int] = [from_offsets, from_columns, from_values]
    var to: List[Int] = [at.ptr, at.idx, at.val]
    var views = List[DeviceBuffer[DType.int32]]()  # (named after the last wait)
    for k in range(3 if entries > 0 else 1):  # small-loop(the matrix' three arrays)
        var count = rows + 1 if k == 0 else entries
        var theirs = device_view[DType.int32](ctx, given[k], count)
        var own = words.create_sub_buffer[DType.int32](to[k], count)
        ctx.enqueue_copy(dst_buf=own, src_buf=theirs)
        views.append(theirs^)
        views.append(own^)
    csr_turn_structure(ctx, words, rows, cols, entries)
    csr_turn_values(ctx, words, rows, cols, entries)
    offsets = ctx.enqueue_create_buffer[DType.int32](cols + 1)
    columns = ctx.enqueue_create_buffer[DType.int32](max(entries, 1))
    values = ctx.enqueue_create_buffer[DType.float32](max(entries, 1))
    var starts = words.create_sub_buffer[DType.int32](at.t_ptr, cols + 1)
    ctx.enqueue_copy(dst_buf=offsets, src_buf=starts)
    if entries > 0:
        var lines = words.create_sub_buffer[DType.int32](at.t_idx, entries)
        var numbers = words.create_sub_buffer[DType.float32](at.key, entries)
        ctx.enqueue_copy(dst_buf=columns, src_buf=lines)
        ctx.enqueue_copy(dst_buf=values, src_buf=numbers)
        ctx.synchronize()
        _ = lines^  # views, read by the copies the wait ended
        _ = numbers^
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


def cycle_held_of(words: List[UInt32], mut fields: List[ResultArray]) raises -> List[UInt32]:
    """The hierarchy of `words` (an ON_CYCLE of host words) with every matrix and diagonal in one slot, which the field appended to
    `fields` owns: what a caller that keeps the RESULT is given, so that no product and no solve sends a word of it again. One copy a
    matrix, none of them waited for alone."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was asked for a hierarchy on a device")
    else:
        var p = op_words(Int(words.unsafe_ptr()))
        var nodes = cycle_nodes(p, OW_HEAD)
        var skips = List[Int]()
        var total = 0
        for k in range(len(nodes)):  # small-loop(the hierarchy's matrices)
            skips.append(total)
            total += op_int(p, nodes[k] + ON_WORDS) - ON_HEAD - (1 if op_int(p, nodes[k] + ON_KIND) == ON_MATRIX else 0)
        if total > 2147483647:
            raise Error("ValueError: mojolearn.sparse.linalg: a hierarchy of " + String(total) + " words passes the 2^31 - 1 a 32-bit "
                + "index reaches")
        var ctx = sequence_ctx()
        var store = FOLD_X_STORE.get_or_create_ptr()
        var slot = store[].create(ctx, total)
        try:
            var there = Int(store[].ptr(slot, total))
            var views = List[DeviceBuffer[DType.uint32]]()
            var held = List[List[UInt32]]()
            for k in range(len(nodes)):  # driver-loop: over the hierarchy's matrices
                var matrix = op_int(p, nodes[k] + ON_KIND) == ON_MATRIX
                var first = nodes[k] + ON_HEAD + (1 if matrix else 0)
                var count = (skips[k + 1] if k + 1 < len(nodes) else total) - skips[k]
                var own = device_view[DType.uint32](ctx, there + 4 * skips[k], count)
                ctx.enqueue_copy(dst_buf=own, src_ptr=op_words(Int(p) + 4 * first))
                views.append(own^)
                held.append(operator_held(HELD_SPARSE if matrix else HELD_DIAGONAL, op_int(p, nodes[k] + ON_ROWS),
                                          op_int(p, nodes[k] + ON_COLS), slot, there + 4 * skips[k],
                                          node_entries(p, nodes[k]) if matrix else 0, skips[k]))
            ctx.synchronize()
            _ = views^  # written by the copies the wait ended
            var body = OW_HEAD + ON_HEAD
            var before = op_int(p, body + OC_BEFORE)
            var after = op_int(p, body + OC_AFTER)
            var factors = List[Float32]()
            for k in range(op_int(p, body + OC_LEVELS) * (before + after)):  # small-loop(the sweeps' factors)
                factors.append(op_float(p, body + OC_HEAD + k))
            var made = operator_cycle(op_int(p, body + OC_FORM), op_int(p, body + OC_SYMMETRIC) == 1, before, after,
                                      op_int(p, body + OC_SOLVED) == 1, factors, held)
            _ = len(words)  # read through its address above
            fields.append(_held_field(there, total, slot))
            return made^
        except problem:
            held_free(slot)
            raise problem^


def held_csr_home(p: OpWords, at: Int) raises -> List[Int32]:
    """The offsets, the columns and the values of the HELD_SPARSE node at word `at`, one after another on the host, for a step that
    reads its entries there: one download, counted."""
    return lent_home[DType.int32](held_address(p, at), held_words(p, at))


def held_home(address: Int, rows: Int, cols: Int) raises -> List[Float32]:
    """The dense matrix an operator holds (operators/words.mojo `operator_held_dense`), brought to the host for a step that
    reads its entries there: counted."""
    return lent_home(address, rows * cols)
