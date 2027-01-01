# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A MULTIGRID HIERARCHY LEFT ON THE DEVICE (lane w1332): the nodes of a setup (multigrid/setup.mojo `MgHierarchy`) in one slot of the resident store,
each matrix' three arrays one behind another as the host words of an operator have them, a diagonal's numbers alone, and the operator that names them
(operators/words.mojo HELD_SPARSE, HELD_DIAGONAL). What the setup made there is copied device to device; the coarsest level's inverse, and the matrix of a
hierarchy of one level, go up once. The slot is a RESULT's (`hierarchy_field`), or a call's own (`HeldSlot`).

CARE: once a hierarchy, one copy an array, none of them waited for alone. No state."""
from max.gpu.host import DeviceBuffer
from core.device_lent import device_view
from core.fold_x_device import FOLD_X_STORE
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.result_array import ResultArray
from core.session_context import sequence_ctx
from core.session_queue import on_session_queue
from core.structured_context import STRUCTURED_CTX_SLOT
from multigrid.setup import MgHierarchy
from operators.held import held_field, held_free
from operators.words import CYCLE_V, HELD_DIAGONAL, HELD_SPARSE, operator_cycle, operator_held


struct HeldSlot(Movable):
    """A slot of the resident store that is given back when this value goes, unless a RESULT took it (`slot` 0). Its holder names it after the last
    run that reads it."""
    var slot: Int
    var address: Int
    var count: Int

    def __init__(out self):
        self.slot = 0
        self.address = 0
        self.count = 0

    def keep(self):
        """Named after the last run that reads the slot."""
        pass

    def __deinit__(deinit self):
        held_free(self.slot)


def hierarchy_held(h: MgHierarchy, mut held: HeldSlot) raises -> List[UInt32]:
    """The V cycle whose matrices lie in a slot, which `held` has from here on. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was asked for a hierarchy on a device")
    else:
        comptime assert on_session_queue(STRUCTURED_CTX_SLOT), "the setup's matrices are copied on the session's queue"
        var skips = List[Int]()
        var total = 0
        for k in range(len(h.nodes)):  # small-loop(the hierarchy's matrices)
            skips.append(total)
            total += h.nodes[k].rows if h.weighs[k] else h.nodes[k].rows + 1 + 2 * h.nodes[k].entries()
        if total > 2147483647:
            raise Error("ValueError: mojolearn.sparse.linalg: a hierarchy of " + String(total) + " words passes the 2^31 - 1 a 32-bit "
                + "index reaches")
        var ctx = sequence_ctx()
        var store = FOLD_X_STORE.get_or_create_ptr()
        held.slot = store[].create(ctx, total)
        held.count = total
        held.address = Int(store[].ptr(held.slot, total))
        var views = List[DeviceBuffer[DType.int32]]()
        var made = List[List[UInt32]]()
        for k in range(len(h.nodes)):  # driver-loop: over the hierarchy's matrices
            ref node = h.nodes[k]
            var entries = 0 if h.weighs[k] else node.entries()
            var at = held.address + 4 * skips[k]
            for part in range(2 if h.weighs[k] else 0, 3):  # small-loop(the matrix' arrays)
                var count = node.rows + 1 if part == 0 else (node.rows if h.weighs[k] else entries)
                if count == 0:
                    continue
                var dst = device_view[DType.int32](ctx, at, count)
                if node.lies():
                    var src = node.on[part].create_sub_buffer[DType.int32](0, count)
                    ctx.enqueue_copy(dst_buf=dst, src_buf=src)
                    views.append(src^)
                elif part == 0:
                    ctx.enqueue_copy(dst_buf=dst, src_ptr=node.ptr.unsafe_ptr())
                elif part == 1:
                    ctx.enqueue_copy(dst_buf=dst, src_ptr=node.idx.unsafe_ptr())
                else:
                    ctx.enqueue_copy(dst_buf=dst, src_ptr=node.val.unsafe_ptr())
                views.append(dst^)
                at += 4 * count
            made.append(operator_held(HELD_DIAGONAL if h.weighs[k] else HELD_SPARSE, node.rows, node.cols, held.slot,
                                      held.address + 4 * skips[k], entries, skips[k]))
        ctx.synchronize()
        _ = len(views)  # read and written by the copies the wait ended, as `h`, which the caller keeps, is
        return operator_cycle(CYCLE_V, h.alike, h.before, h.after, h.solved, h.factors, made)


def hierarchy_field(mut held: HeldSlot) -> ResultArray:
    """The RESULT's field that owns the slot from here on."""
    var field = held_field(held.address, held.count, held.slot)
    held.slot = 0
    return field^
