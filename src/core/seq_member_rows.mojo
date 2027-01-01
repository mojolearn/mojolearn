# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RESIDENT ROUTE of the x_sequence members (lane vdf-scope-neural, 2026-11-24; core/member_abi.mojo
MEMBER_CAN_ROW_INDEX / MEMBER_CAN_SCOPE): where one member operation's X rows are.

A GPU column's route rows put its member device store (sequence/seq_member_store.mojo) in `route.fifth` and set
`SEQ_ROUTE_STORE` in `route.flags` (sequence/member_route_rows_fam2g.mojo `seq_route_store_row`, lane w75-seq-rows;
the Python doors' UNPACK did it from the image's table before bindings/ went). On such a route an operation reads:

  * no row index: the caller's X. With a scope and a pin (THE PIN RULE) and X at the scope's floor or above, X is
    put ONCE in the scope's "x_sequence" cache (bindings/arena_cache_run.mojo `arena_scope_store_put`) and the
    operation reads that slot in place (X word `-(slot + 1)`, resolved by the device dispatch,
    sequence/model_device_dispatch.mojo `seq_x_slot_resolve`).
  * a row index (`call.row_index`, a dense host int32 / int64 vector of rows of the WHOLE X): with a scope and a
    pin, the whole X is found or put resident in the scope's cache and the fold is taken ON THE DEVICE
    (`arena_store_take_rows`, a word gather into a fresh slot this operation frees after its run); without a pin
    (nothing the cache may keep) the fold's rows are gathered on the host, split across its cores, and go up as
    the gathered route's block did. The target (`y`, `y_cols` 4-byte words a row) is then the whole X's and the
    fold's words are taken on the host in the same row tasks (labels: n * y_cols words, the naive Bayes members'
    label take).

Every form reads the same words in the same order as the host-gathered block, so the fit and predict bits are the
gathered route's and the CPU column's. A route without the store (the host image) answers no row index and keeps
X on the host as before.
"""
from std.memory import unsafe_memcpy
from core.admitted_refusals import admitted_rows_range_refusal
from core.device_route import DeviceRoute
from core.abi.abi_core import MemberCall, MemberMatrix
from core.member_dtypes import MEMBER_I32, MEMBER_I64
from core.host_parallel import host_parallelize, host_widen_index_i64
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.arena_cache_run import (
    arena_scope_floor, arena_scope_store_put, arena_scope_store_hold, arena_cache_unhold, arena_store_take_rows,
    arena_cache_free,
)
from core.fold_x_word import fold_x_slot, fold_x_word
from core.prep_entry_table import xp_transport_call
from core.transport_abi import XP_DEV_ADOPT

# `route.flags` bit: `route.fifth` is the image's member device store. Defined in the leaf core/seq_route_words.mojo
# (lane w55-layers: the scaler's route words name it without compiling this module) and named here as before.
from core.seq_route_words import SEQ_ROUTE_STORE
#: The scope cache's family prefix of the x_sequence members.
comptime SEQ_STORE_PREFIX = "x_sequence"

comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def seq_rows_route(route: DeviceRoute) -> Bool:
    """The route holds the image's member store: the kind answers
    MEMBER_CAN_ROW_INDEX and MEMBER_CAN_SCOPE."""
    return (route.flags & SEQ_ROUTE_STORE) != 0 and route.has_fifth


struct SeqRows(Movable):
    """One operation's rows: `n` rows of `d` words; `x` the X word the
    descriptor takes (a host address, or `-(slot + 1)` of the store); `y`
    the target's host address (the fold's words under a row index; 0: none);
    `taken` the fold slot this operation frees (-1: none), and `y_taken` a
    hand-off target's, whose word is then `y` (lane w1108: a fit alone is
    handed one)."""
    var n: Int
    var d: Int
    var x: Int
    var y: Int
    var taken: Int
    var y_taken: Int
    var gathered: List[Float32]
    var y_fold: List[Int32]
    var wide: List[Int64]

    def __init__(out self, n: Int, d: Int, x: Int, y: Int):
        self.n = n
        self.d = d
        self.x = x
        self.y = y
        self.taken = -1
        self.y_taken = -1
        self.gathered = List[Float32]()
        self.y_fold = List[Int32]()
        self.wide = List[Int64]()


def _take_host(source: Int, wide: Bool, n: Int, base: Int, src: Int, row_words: Int, dst: Int) raises:
    """Rows `index` of the `base` rows of `row_words` 4-byte words at `src`
    into `dst`, bounds-checked, split across the host's cores."""
    var tasks = host_predict_task_count_work(n, n * row_words)
    var chunk = host_predict_chunk(n, tasks)
    var bad = List[Int](length=tasks, fill=0)
    var flags = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))
    var from_words = _I32P(unsafe_from_address=src)
    var into = _I32P(unsafe_from_address=dst)

    def task(worker: Int) {imm chunk, imm n, imm base, imm wide, imm source, imm flags, imm from_words, imm into,
                           imm row_words}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        var out_of_range = 0
        for r in range(begin, end):
            var row = Int(_I64P(unsafe_from_address=source)[unsafe_offset=r]) if wide else Int(_I32P(unsafe_from_address=source)[unsafe_offset=r])
            if row < 0 or row >= base:
                out_of_range = 1
                continue
            unsafe_memcpy(dest=into.unsafe_offset(r * row_words), src=from_words.unsafe_offset(row * row_words), count=row_words)
        flags[unsafe_offset=worker] = out_of_range

    host_parallelize(task, tasks)
    for w in range(tasks):  # driver-loop: over the workers' range flags
        if bad[w] != 0:
            raise Error(admitted_rows_range_refusal(base))


def seq_rows_open(call: _CallP, y_cols: Int, estimator: String) raises -> SeqRows:
    """The rows of one operation (module note). `y_cols`: the target's
    4-byte words a row to take with a row index (0: the operation reads no
    target). Call `seq_rows_close` after the operation's run, raised or not."""
    return member_rows_open(call, y_cols, estimator, String(SEQ_STORE_PREFIX))


def member_rows_open(call: _CallP, y_cols: Int, estimator: String, prefix: String) raises -> SeqRows:
    """`seq_rows_open` for any family whose UNPACK put its image's member
    store in `route.fifth` with `SEQ_ROUTE_STORE` (lane vdf-scope-neural2:
    the preprocessing scalers, prefix "preprocessing"); `prefix` names the
    scope cache of that family's store."""
    if call[].column_index.rows > 0:
        raise Error("TypeError: an " + estimator + " member reads every column of X (no column index)")
    var route = call[].route
    var store_route = seq_rows_route(route)
    var base = call[].x.rows
    var d = call[].x.cols
    var index = call[].row_index
    if index.rows == 0:
        var plain = SeqRows(base, d, call[].x.data, call[].y.data if y_cols > 0 else 0)
        if call[].x.data < 0:
            # A HAND-OFF X (lane w833; core/member_device_io.mojo `member_handoff_enter`'s word): this store takes the
            # x_prep slot's words device to device into a slot the operation frees, as it frees a fold's
            if not store_route:
                raise Error("TypeError: an " + estimator + " member reads a hand-off X on a GPU route with its store")
            plain.taken = xp_transport_call(route.fifth, XP_DEV_ADOPT, List[Int](), [fold_x_slot(call[].x.data), base * d])
            plain.x = fold_x_word(plain.taken)
            if y_cols > 0 and call[].y.data < 0:
                # A HAND-OFF y beside it (lane w1108): its words, targets or int32 codes, taken the same way
                try:
                    plain.y_taken = xp_transport_call(route.fifth, XP_DEV_ADOPT, List[Int](),
                                                      [fold_x_slot(call[].y.data), call[].y.rows * y_cols])
                except error:
                    seq_rows_close(call, plain)
                    raise error^
                plain.y = fold_x_word(plain.y_taken)
        elif store_route and call[].scope >= 0 and call[].pin != 0 and base * d >= arena_scope_floor(call[].scope):
            var put = arena_scope_store_put(call[].scope, route.fifth, prefix, call[].x.data,
                                            base * d, call[].pin)
            if put.pinned:
                call[].pin_kept = 1
            plain.x = -(put.store_id + 1)
        return plain^
    if not ((index.dtype == MEMBER_I32 or index.dtype == MEMBER_I64) and index.cols == 1
            and index.dense_host(index.dtype)):
        raise Error("TypeError: an " + estimator + " member reads its row index as one host int32 or int64 column")
    var n = index.rows
    var wide = index.dtype == MEMBER_I64
    var rows = SeqRows(n, d, 0, 0)
    if store_route and call[].scope >= 0 and call[].pin != 0:
        var idx = index.data
        if not wide:
            rows.wide = List[Int64](unsafe_uninit_length=n)
            host_widen_index_i64(index.data, Int(rows.wide.unsafe_ptr()), n)
            idx = Int(rows.wide.unsafe_ptr())
        # HELD (lane gd-device-store): the cached whole X is not freed under the gather.
        var held = arena_scope_store_hold(call[].scope, route.fifth, prefix, call[].x.data,
                                          base * d, call[].pin)
        if held.pinned:
            call[].pin_kept = 1
        var failure = String("")
        try:
            rows.taken = arena_store_take_rows(route.fifth, held.store_id, d, idx, n)
        except error:
            failure = String(error)
        try:
            arena_cache_unhold(held)
        except unhold_error:
            if failure.byte_length() == 0:
                failure = String(unhold_error)
        if failure.byte_length() > 0:
            raise Error(failure)  # a taken slot is freed by `seq_rows_close`
        rows.x = -(rows.taken + 1)
    else:
        rows.gathered = List[Float32](length=max(n * d, 1), fill=Float32(0))
        _take_host(index.data, wide, n, base, call[].x.data, d, Int(rows.gathered.unsafe_ptr()))
        rows.x = Int(rows.gathered.unsafe_ptr())
    if y_cols > 0 and call[].y.rows > 0:
        if call[].y.rows != base:
            raise Error("ValueError: X and y have different numbers of rows")
        rows.y_fold = List[Int32](length=max(n * y_cols, 1), fill=Int32(0))
        _take_host(index.data, wide, n, base, call[].y.data, y_cols, Int(rows.y_fold.unsafe_ptr()))
        rows.y = Int(rows.y_fold.unsafe_ptr())
    return rows^


def seq_rows_close(call: _CallP, mut rows: SeqRows) raises:
    """Free the fold slot an operation took on the device (its launches are
    done: the store's free synchronizes the shared sequence context)."""
    if rows.taken >= 0:
        var taken = rows.taken
        rows.taken = -1
        arena_cache_free(call[].route.fifth, taken)
    if rows.y_taken >= 0:
        var y_taken = rows.y_taken
        rows.y_taken = -1
        arena_cache_free(call[].route.fifth, y_taken)


def seq_rows_host(call: _CallP, mut rows: SeqRows) raises -> Int:
    """The host address of the operation's rows (lane vdf-scope-neural2):
    `rows.x` itself when it is a host address; for a store slot, X as given
    (no row index) or the fold gathered on the host into `rows.gathered`
    (split across the host's cores). A family whose device route cannot
    finish on the slot (a NaN X taking its host program) reads these: the
    same words in the same order."""
    if rows.x >= 0:
        return rows.x
    var index = call[].row_index
    if index.rows == 0:
        return call[].x.data
    if len(rows.gathered) == 0:
        rows.gathered = List[Float32](length=max(rows.n * rows.d, 1), fill=Float32(0))
        _take_host(index.data, index.dtype == MEMBER_I64, rows.n, call[].x.rows, call[].x.data, rows.d,
                   Int(rows.gathered.unsafe_ptr()))
    return Int(rows.gathered.unsafe_ptr())


def seq_rows_count(call: _CallP) -> Int:
    """The rows an operation reads: the row index's length, else X's."""
    return call[].row_index.rows if call[].row_index.rows > 0 else call[].x.rows


def seq_rows_target(call: _CallP, view: MemberMatrix, cols: Int) raises -> List[Int32]:
    """The fold's words of a per-row view of the whole X (the target or the
    sample weights: `cols` 4-byte words a row) under a row index, taken in
    host row tasks; empty without a row index (the caller reads the view as
    it is)."""
    var index = call[].row_index
    if index.rows == 0:
        return List[Int32]()
    if view.rows != call[].x.rows:
        raise Error("ValueError: X and y have different numbers of rows")
    var out = List[Int32](length=max(index.rows * cols, 1), fill=Int32(0))
    _take_host(index.data, index.dtype == MEMBER_I64, index.rows, view.rows, view.data, cols,
               Int(out.unsafe_ptr()))
    return out^


# REMOVED (lane w75-seq-rows, 2026-12-14): `seq_rows_admit`, the Python doors' UNPACK step that put the x_sequence
# image's published store (core/xseq_entry_table.mojo `xseq_store_ref`) into `route.fifth`. Its callers went with
# bindings/ (e8b04101e1) and the C library never called it; the GPU column's route rows now carry the store
# (sequence/member_route_rows_fam2g.mojo `seq_route_store_row`), so the decision it made at run time is made once in
# the row. Recoverable at e8b04101e1.
