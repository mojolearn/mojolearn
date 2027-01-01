# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP X RECORD: the X-handling helpers of a Prep program run, shared by the Prep member
(x_prep/prep_member.mojo), the Select member (x_prep/select_member.mojo) and the native IterativeImputer runner
(x_prep/iterimp_native_runner.mojo). A leaf: it imports no member, so a caller of these helpers does not pull in
the Prep member (lane pyout-w6-L6e: moved out of x_prep/prep_member.mojo UNCHANGED, orchestrator decision; the
Prep member re-exports nothing, its importers import this module). No Python (tools/python_free_dirs.sh).

What is here: the x_prep route words a member's admit reads from its image (PREP_ROUTE_*), the direct-put limit,
the fold-row words an operation owns (`PrepXHeld`), the fold's row check / widening / host gather
(`_fold_rows`, `_fold_rows_of`), the scope-resident copy of a gathered input (`_resident_of`,
`_resident_pinned`), X's (or a second gathered input's) program input record (`_x_record`, `_gathered_record`),
the program's host arena size (`_enc_arena_words`) and one program run through the route's transport
(`_execute`, `_execute_ranges`, `_execute_at`)."""
from std.memory import unsafe_memcpy
from core.admitted_refusals import admitted_rows_range_refusal
from x_prep.x_prep_native_owner_run import XprepRunInput, XprepRoute, xprep_execute_only, xprep_release
from x_prep.prep_encode_prog_run import EncProgram
from x_prep.host_zero_arena import HostZeroArena
from core.abi.abi_core import MemberCall, MemberMatrix, MEMBER_HOME_HANDOFF
from core.member_dtypes import MEMBER_I64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.arena_cache_run import arena_scope_floor, arena_scope_cache, arena_cache_find_or_put

# PREP_ROUTE_* moved unchanged to the words leaf x_prep/prep_route_words.mojo (audit of lane untangle2-map, 2026-12-09);
# imported back, so every importer of them from this module keeps them
from x_prep.prep_route_words import (
    PREP_ROUTE_OUT, PREP_ROUTE_SCRATCH, PREP_ROUTE_RANGES, PREP_ROUTE_DEV_PUT, PREP_ROUTE_TAKE_ROWS,
    PREP_ROUTE_MAXABS_DIRECT,
)

#: The door's limit for the direct put (x_prep_native_owner_door).
comptime _PUT_WORDS = 1048576

comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


struct PrepXHeld(Movable):
    """Words X's input record addresses beyond the caller's views, owned by
    one operation and named again after its program ran: the fold's rows
    gathered on the host (a route without the device row gather) and an
    int32 row index widened to the int64 numbers the device gather reads."""
    var gathered: List[Float32]
    var indices: List[Int64]

    def __init__(out self):
        self.gathered = List[Float32]()
        self.indices = List[Int64]()


def _fold_rows(call: _Call, mut held: PrepXHeld, gather: Bool) raises -> Int:
    """The fold's row numbers, bounds-checked against X's rows, split across
    the host's workers: with `gather`, its rows copied into `held.gathered`
    (0 returned); else the address of int64 numbers (the caller's, or an
    int32 index widened into `held.indices`). Once per operation."""
    return _fold_rows_of(call[].x, call[].row_index, held, gather)


def _fold_rows_of(source_view: MemberMatrix, row_index: MemberMatrix, mut held: PrepXHeld, gather: Bool) raises -> Int:
    """`_fold_rows` of any gathered input: the rows `row_index` selects of the whole base `source_view` (X's, or
    a second gathered input's: RegressOut's covariates, lane pyout-w6-L6d). The same work, split across the host's
    workers, once per operation and input."""
    var n = row_index.rows
    var base = source_view.rows
    var d = source_view.cols
    var wide = row_index.dtype == MEMBER_I64
    var widen = not gather and not wide
    if gather and len(held.gathered) == 0:
        held.gathered = List[Float32](length=max(n * d, 1), fill=Float32(0))
    if widen and len(held.indices) == 0:
        held.indices = List[Int64](length=n, fill=Int64(0))
    # a row: its index read and tested, then its d values copied or its index widened, each into the row's own place
    var tasks = host_predict_task_count_work(n, n * (4 + d) if gather else 4 * n)
    var chunk = host_predict_chunk(n, tasks)
    var bad = List[Int](length=tasks, fill=0)
    var flags = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))
    var source = row_index.data
    var x = _F32P(unsafe_from_address=source_view.data)
    var into = _F32P(unsafe_from_address=Int(held.gathered.unsafe_ptr()))
    var wider = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(held.indices.unsafe_ptr()))

    def task(worker: Int) {imm chunk, imm n, imm base, imm d, imm wide, imm gather, imm widen, imm source, imm flags,
                           imm x, imm into, imm wider}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        var out_of_range = 0
        for r in range(begin, end):
            var row = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=source)[unsafe_offset=r]) if wide else Int(
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=source)[unsafe_offset=r])
            if row < 0 or row >= base:
                out_of_range = 1
                continue
            if gather:
                unsafe_memcpy(dest=into.unsafe_offset(r * d), src=x.unsafe_offset(row * d), count=d)
            elif widen:
                wider[unsafe_offset=r] = Int64(row)
        flags[unsafe_offset=worker] = out_of_range

    host_parallelize(task, tasks)
    for w in range(tasks):  # driver-loop: over the workers' range flags
        if bad[w] != 0:
            raise Error(admitted_rows_range_refusal(base))
    if gather:
        return 0
    return Int(held.indices.unsafe_ptr()) if widen else source


def _resident_of(call: _Call, address: Int, words: Int, rows: Bool, of_y: Bool) raises -> Int:
    """The store id of a gathered input's resident copy in the caller's scope
    (found, or put once and published with its pin as the entry's pin), -1
    when the call keeps nothing resident: no scope, nothing pinned, or below
    the scope's floor (a row-gathered base at any size, as the door). The
    input is X (`call.pin`; `call.pin_kept` = 1 when the cache KEPT it, the
    scope drops that reference at its close; left as is otherwise: found,
    lost a race, or not kept), or with `of_y` the second gathered input whose
    whole base is at `address` (THE PER-INPUT PINS: `call.y_pin`,
    `call.y_pin_kept`; lane pyout-w6-L6d: RegressOut's covariates, which the
    door's run kept resident by the same rule as X). Lane pyout-w6-L6d: was
    `_resident` (X only; its one caller is `_gathered_record` now)."""
    return _resident_pinned(call, address, words, rows, call[].y_pin if of_y else call[].pin, of_y, 0)


def _resident_pinned(call: _Call, address: Int, words: Int, rows: Bool, pin: Int, of_y: Bool,
    kept_at: Int) raises -> Int:
    """The body of `_resident_of` with the input's pin token `pin` given; the kept word written is the Int at
    `kept_at` when nonzero (a CSR buffer's, PREP_CSR_PINS; lane pyout-w6-L6d), else `call.y_pin_kept` (`of_y`) or
    `call.pin_kept`, at the moment the cache published the entry."""
    if call[].scope < 0 or pin == 0:
        return -1
    if not rows and words < arena_scope_floor(call[].scope):
        return -1
    var store = call[].route.second
    var cache = arena_scope_cache(call[].scope, store, "x_prep")
    var put = arena_cache_find_or_put(cache, store, address, words, pin)
    if put.pinned:
        if kept_at != 0:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=kept_at)[] = 1
        elif of_y:
            call[].y_pin_kept = 1
        else:
            call[].pin_kept = 1
    return put.store_id


def _x_record(call: _Call, offset: Int, words: Int, mut held: PrepXHeld, in_out: Bool,
    scoped: Bool = True) raises -> XprepRunInput:
    """X's input record (`_gathered_record` over `call.x`, `call.row_index` and `call.pin`)."""
    return _gathered_record(call, offset, words, held, in_out, scoped, call[].x, call[].row_index, False)


def _gathered_record(call: _Call, offset: Int, words: Int, mut held: PrepXHeld, in_out: Bool, scoped: Bool,
    source_view: MemberMatrix, row_index: MemberMatrix, of_y: Bool) raises -> XprepRunInput:
    """X as a program's input record at `offset` (`words` = the rows the
    operation reads times X's width). The door's rules
    (bindings/x_prep_native_owner_door.mojo `xprep_run_records`), from the
    route words read at admit: on a device route with the range runner a
    whole X stays resident in the caller's scope when it is pinned, and a
    fold (`call.row_index`) is taken on the device out of the resident (or
    put) whole X; without the device gather the fold's rows are gathered on
    the host; otherwise X is copied into the arena, or put on the device
    directly when the image has the put and X is large. An in-out input is
    never resident nor device-gathered. Lane pyout-w6-L6d: the body of
    `_x_record` over any gathered input (`source_view` the whole base,
    `row_index` its fold's rows, `of_y` its pin words: X's or `call.y`'s),
    the same rules and the same work: the door's run applied them to every
    `xprep_values` record it owned (`EncProg.own_x`), X and RegressOut's
    covariates alike. A hand-off view's is its slot (lane w999: whole rows, on a route whose capability said so; lane
    w1143: `call.y`'s too; one compare an input)."""
    if source_view.home == MEMBER_HOME_HANDOFF:
        return XprepRunInput(offset, words, 0, source_view.data, False, 0, False, 0, 0, 0)
    var flags = call[].route.flags
    # The range runner is certain for any scratch only with an output or a
    # scratch entry (`_execute_ranges`): a resident or gathered record needs it.
    var device = ((flags & PREP_ROUTE_DEV_PUT) != 0 and (flags & PREP_ROUTE_RANGES) != 0
                  and (flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0 and not in_out)
    var d = source_view.cols
    var base_words = source_view.rows * d
    if row_index.rows > 0:
        var n = row_index.rows
        if device and (flags & PREP_ROUTE_TAKE_ROWS) != 0:
            var indices = _fold_rows_of(source_view, row_index, held, False)
            var source = _resident_of(call, source_view.data, base_words, True, of_y) if scoped else -1
            return XprepRunInput(offset, words, source_view.data, source, source < 0, base_words, True, indices, n, d)
        _ = _fold_rows_of(source_view, row_index, held, True)
        var put_rows = (flags & PREP_ROUTE_DEV_PUT) != 0 and words >= _PUT_WORDS
        return XprepRunInput(offset, words, Int(held.gathered.unsafe_ptr()), -1, put_rows, words, False, 0, 0, 0)
    if device and scoped:
        var source = _resident_of(call, source_view.data, base_words, False, of_y)
        if source >= 0:
            return XprepRunInput(offset, words, 0, source, False, 0, False, 0, 0, 0)
    var put = (flags & PREP_ROUTE_DEV_PUT) != 0 and words >= _PUT_WORDS
    return XprepRunInput(offset, words, source_view.data, -1, put, words, False, 0, 0, 0)


def _enc_arena_words(prog: EncProgram, route_flags: Int) -> Int:
    # The host arena `_enc_run` runs a program in (the door's `EncProg.run_caps` storage): the host words, and the
    # scratch words unless the route keeps scratch on the device (lane pyout-w5-L6: split out of `_enc_run`, the
    # same arithmetic, so the spline fit's caller-arena layout is sized by the one rule).
    var device_scratch = prog.scratch_size > 0 and (route_flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0
    return prog.host + (0 if device_scratch else prog.scratch_size)


def _execute(call: _Call, mut arena: HostZeroArena, host: Int, scratch: Int, output: Int, out_words: Int,
    program: List[Int32], inputs: List[XprepRunInput]) raises:
    """One program run through the route's transport (the door's
    `xprep_run_records` RUN and cleanup, without its Python records)."""
    _execute_ranges(call, arena, host, scratch, output, out_words, program, inputs, List[Int]())


def _execute_ranges(call: _Call, mut arena: HostZeroArena, host: Int, scratch: Int, output: Int, out_words: Int,
    program: List[Int32], inputs: List[XprepRunInput], inout_ranges: List[Int]) raises:
    # `_execute` with the program's inout ranges (an `EncProgram`'s).
    _execute_at(call, Int(arena.unsafe_ptr()), host, scratch, output, out_words, program, inputs, inout_ranges)
    _ = arena


def _execute_at(call: _Call, address: Int, host: Int, scratch: Int, output: Int, out_words: Int,
    program: List[Int32], inputs: List[XprepRunInput], inout_ranges: List[Int]) raises:
    _execute_only_at(call, address, host, scratch, output, out_words, program, inputs, inout_ranges, False, List[Int]())


def _execute_only_at(call: _Call, address: Int, host: Int, scratch: Int, output: Int, out_words: Int,
    program: List[Int32], inputs: List[XprepRunInput], inout_ranges: List[Int], only: Bool, wanted: List[Int]) raises:
    # The run in the zeroed host arena at `address`: the member's own, or the caller's (MEMBER_DST_ARENA). `only`,
    # `wanted` (lane w1132c): `xprep_execute_only`.
    var flags = call[].route.flags
    var has_out = (flags & PREP_ROUTE_OUT) != 0
    var has_scratch = (flags & PREP_ROUTE_SCRATCH) != 0
    var device_scratch = scratch > 0 and (has_out or has_scratch)
    var ranges = (scratch == 0 or has_out or has_scratch) and (flags & PREP_ROUTE_RANGES) != 0
    if not ranges:
        for i in range(len(inputs)):  # driver-loop: over the program's input records
            if inputs[i].source != -1 or inputs[i].rows:
                raise Error("RuntimeError: x_prep member: a resident or row-gathered input needs the range runner")
    var key = call[].route.second
    var owned = List[Int](capacity=2 * len(inputs))
    try:
        xprep_execute_only(key, address, host, scratch, output, out_words, program, inputs, inout_ranges,
            XprepRoute(ranges, device_scratch, has_out), owned, only, wanted)
    except error:
        var cleanup = xprep_release(key, owned)
        if cleanup.byte_length() > 0:
            raise Error("RuntimeError: x_prep operation failed: " + String(error) + "; cleanup also failed: " + cleanup)
        raise error^
    var cleanup = xprep_release(key, owned)
    if cleanup.byte_length() > 0:
        raise Error("RuntimeError: x_prep slot cleanup failed: " + cleanup)
