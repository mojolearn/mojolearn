# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A LONG TABLE THAT LIES IN A HAND-OFF SLOT, SPLIT BY ROLE ON THE DEVICE (lane w1178; core/member_device_io.mojo):
survival/cox_tv.mojo `cox_tv_table` and `cox_tv_formula_table` for a table a session keeps on the device. The columns by
role become slots of the call's own, which the shared Cox fit reads as it reads any slot (survival/device_words.mojo
`surv_up_w`, `surv_up_i`: each float32 widened exactly, the host's cast); no row of the table comes home.

  start, stop, event (1 where the column is not 0), weight (1 without a column)   k_tv_roles, one thread a row, with the
                          refusals of `_check_values` as flags that are only ever set to 1
  the covariates          a gather of their columns; a constant one found by k_tv_varies, one thread a cell
  strata, subject ids     the library's device encoder in its form for numbers (`coded_column`): the codes in a slot, the
                          distinct labels home, which strata_ is and whose count n_subjects_ is

A table that is refused comes home for the refusal alone: `cox_tv_table` then says it, in its words and its order.

`coded_column` is ComBat's too (combat/combat_there.mojo: its sites and the levels of its categorical covariates). The
values are compared as the integers their bits are, so no column's denormal flush decides a comparison. No state."""
from core.device_route import DeviceRoute
from core.fold_x_device import fold_x_view
from core.fold_x_word import fold_x_word
from core.launch_words import launch_tid as _tid
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_I32
from core.io.io_core import MemberHandoff, member_handoff_finite, member_handoff_home, member_handoff_new
from core.io.io_columns import member_handoff_columns
from core.member_predict_dst import MemberLeft, member_left_keep
from core.prep_entry_table import xp_transport_call
from core.session_context import sequence_ctx
from core.transfer import transfer_download_list, transfer_upload_list
from core.transport_abi import XP_DEV_READ
from core.xp_dev_codes import XP_DEV_LABEL_CODES
from survival.cox_tv import (
    CoxTvRoles, CoxTvTable, cox_tv_formula_covariates, cox_tv_formula_roles, cox_tv_roles_check, cox_tv_table,
    TV_SLOTS, TV_SLOT_X, TV_SLOT_START, TV_SLOT_STOP, TV_SLOT_EVENT, TV_SLOT_WEIGHT, TV_SLOT_STRATA, TV_SLOT_IDS,
)
from survival.cox_tv_formula import tv_formula_categories

comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _TPB = 256
comptime _ONE_BITS = UInt32(0x3F800000)
#: XP_DEV_LABEL_CODES' third integer: numbers, a fraction a value too (x_prep/label_codes_device.mojo LABEL_WORDS_NUMBERS,
#: restated: that module is the device library's)
comptime _NUMBERS = 2
#: `k_tv_roles`' flags
comptime _FLAG_STOP = 0
comptime _FLAG_DEATH = 1
comptime _FLAG_WEIGHT = 2
comptime _FLAGS = 3


@always_inline
def _grid(total: Int) -> Int:
    return max((total + _TPB - 1) // _TPB, 1)


@always_inline
def _place(bits: UInt32) -> Int32:
    """The place of the finite float32 of these bits in their order; 0 and -0 have one."""
    var size = Int32(bits & UInt32(0x7FFFFFFF))
    return -size if (bits >> UInt32(31)) != 0 else size


def k_tv_roles(table: _U32P, n: Int32, c: Int32, start_col: Int32, stop_col: Int32, event_col: Int32, weight_col: Int32,
               start: _U32P, stop: _U32P, event: _U32P, weight: _U32P, flags: _I32P):
    """One thread a row: its start, stop, event and weight (`weight_col` -1: 1), and the flags of a refused row."""
    var i = _tid()
    if i >= Int(n):
        return
    var row = i * Int(c)
    var a = table[unsafe_offset=row + Int(start_col)]
    var b = table[unsafe_offset=row + Int(stop_col)]
    var happened = (table[unsafe_offset=row + Int(event_col)] & UInt32(0x7FFFFFFF)) != 0
    start[unsafe_offset=i] = a
    stop[unsafe_offset=i] = b
    event[unsafe_offset=i] = _ONE_BITS if happened else UInt32(0)
    if _place(b) < _place(a):
        flags[unsafe_offset=_FLAG_STOP] = Int32(1)
    elif _place(b) == _place(a) and happened:
        flags[unsafe_offset=_FLAG_DEATH] = Int32(1)
    var w = _ONE_BITS
    if weight_col >= 0:
        w = table[unsafe_offset=row + Int(weight_col)]
        if _place(w) <= 0:
            flags[unsafe_offset=_FLAG_WEIGHT] = Int32(1)
    weight[unsafe_offset=i] = w


def k_tv_varies(table: _U32P, n: Int32, c: Int32, columns: _I32P, p: Int32, varies: _I32P):
    """One thread a (row, covariate) cell: 1 in `varies` for a covariate that has a value other than its first row's."""
    var cell = _tid()
    if cell >= Int(n) * Int(p):
        return
    var i = cell // Int(p)
    var j = cell - i * Int(p)
    var col = Int(columns[unsafe_offset=j])
    if _place(table[unsafe_offset=i * Int(c) + col]) != _place(table[unsafe_offset=col]):
        varies[unsafe_offset=j] = Int32(1)


def coded_column(route: DeviceRoute, table: MemberMatrix, col: Int, mut labels: List[Float64]) raises -> MemberHandoff:
    """Column `col` of the hand-off view `table` (finite float32 rows) as int32 codes 0 .. k-1 in ascending order of its
    values, in a slot the caller frees; `labels` the k values. survival/cox_tv.mojo `encode_codes` on the device: one
    gather, the encoder's launches, and the labels home."""
    var column = MemberLeft(member_handoff_new(route, table.rows, 1))
    var which: List[Int32] = [Int32(col)]
    member_handoff_columns(route, table, which, column.slot.view(), 0, 1.0)
    var said = List[Int64](length=2, fill=Int64(0))
    var at: List[Int] = [Int(said.unsafe_ptr())]
    var codes = MemberHandoff()
    codes.store = column.slot.store
    codes.rows = table.rows
    codes.cols = 1
    codes.dtype = MEMBER_I32
    codes.slot = xp_transport_call(column.slot.store, XP_DEV_LABEL_CODES, at, [column.slot.slot, table.rows, _NUMBERS])
    if codes.slot < 0:
        raise Error("RuntimeError: mojolearn core: a column of finite numbers holds a NaN")
    var kept = MemberLeft(codes^)
    var count = Int(said[0])  # (written through its address above)
    var words = MemberHandoff()
    words.store = column.slot.store
    words.slot = Int(said[1])
    words.rows = count
    words.cols = 2
    var values = MemberLeft(words^)
    labels = List[Float64](length=count, fill=0.0)
    # (the labels are the fit's own answer, not a step's input: not counted as a crossing)
    var into: List[Int] = [Int(labels.unsafe_ptr())]
    _ = xp_transport_call(column.slot.store, XP_DEV_READ, into, [values.slot.slot, 2 * count])
    _ = len(labels)  # written through its address above
    _ = values.slot.given()  # held up to here
    var out = MemberHandoff()
    swap(out, kept.slot)
    return out^


def _refused(route: DeviceRoute, table: MemberMatrix, roles: CoxTvRoles, refuse_constant: Bool) raises:
    """The refusal of a table, said by the host's own split of it, which comes home for that alone. Always raises."""
    var home = member_handoff_home(route, table)
    _ = cox_tv_table(Int(home.unsafe_ptr()), table.rows, table.cols, roles, refuse_constant)
    _ = len(home)  # read through its address above
    raise Error("RuntimeError: mojolearn core: the device refused a long table the host takes")


def _split(route: DeviceRoute, table: MemberMatrix, roles: CoxTvRoles, refuse_constant: Bool,
           mut held: List[MemberLeft]) raises -> CoxTvTable:
    """`cox_tv_table` of the hand-off view `table`, but for the covariates' own slot: the columns by role in slots that
    `held` owns, their words in the answer's `slots`."""
    var n = table.rows
    var c = table.cols
    var covariates = cox_tv_roles_check(roles, c)
    var p = len(covariates)
    if not member_handoff_finite(route, table):
        _refused(route, table, roles, refuse_constant)
    var made = CoxTvTable()
    made.n = n
    made.p = p
    made.x = List[Float64](length=1, fill=0.0)
    made.slots = List[Int](length=TV_SLOTS, fill=0)
    for s in range(TV_SLOT_START, TV_SLOT_WEIGHT + 1):  # small-loop(start, stop, event, weight)
        made.slots[s] = member_left_keep(held, member_handoff_new(route, n, 1))
    # the slots live on the session's context, so the launches that write them run there
    var ctx = sequence_ctx()
    var rows = fold_x_view(fold_x_word(table.data), n * c)
    var start = fold_x_view(made.slots[TV_SLOT_START], n)
    var stop = fold_x_view(made.slots[TV_SLOT_STOP], n)
    var event = fold_x_view(made.slots[TV_SLOT_EVENT], n)
    var weight = fold_x_view(made.slots[TV_SLOT_WEIGHT], n)
    var flags = ctx.enqueue_create_buffer[DType.int32](_FLAGS + p)
    ctx.enqueue_memset(flags, Int32(0))
    ctx.enqueue_function[k_tv_roles](
        rows.unsafe_ptr().unsafe_bitcast[UInt32](), Int32(n), Int32(c), Int32(roles.start_col), Int32(roles.stop_col),
        Int32(roles.event_col), Int32(roles.weights_col), start.unsafe_ptr().unsafe_bitcast[UInt32](),
        stop.unsafe_ptr().unsafe_bitcast[UInt32](), event.unsafe_ptr().unsafe_bitcast[UInt32](),
        weight.unsafe_ptr().unsafe_bitcast[UInt32](), flags.unsafe_ptr(), grid_dim=_grid(n), block_dim=_TPB)
    var columns = List[Int32](capacity=p)
    for j in range(p):  # small-loop(p: covariates)
        columns.append(Int32(covariates[j]))
    var places = transfer_upload_list[DType.int32](ctx, columns, p, p)
    if refuse_constant and n > 1:
        var varies = flags.create_sub_buffer[DType.int32](_FLAGS, p)
        ctx.enqueue_function[k_tv_varies](
            rows.unsafe_ptr().unsafe_bitcast[UInt32](), Int32(n), Int32(c), places.unsafe_ptr(), Int32(p),
            varies.unsafe_ptr(), grid_dim=_grid(n * p), block_dim=_TPB)
        _ = varies^  # (a view of `flags`)
    var found = transfer_download_list[DType.int32](ctx, flags, _FLAGS + p)  # (its wait ends the launches)
    _ = rows^
    _ = start^
    _ = stop^
    _ = event^
    _ = weight^
    _ = flags^
    _ = places^
    var bad = found[_FLAG_STOP] != 0 or found[_FLAG_DEATH] != 0 or found[_FLAG_WEIGHT] != 0
    for j in range(p if refuse_constant and n > 1 else 0):  # small-loop(p: covariates)
        bad = bad or found[_FLAGS + j] == 0
    if bad:
        _refused(route, table, roles, refuse_constant)
    if roles.strata_col >= 0:
        made.slots[TV_SLOT_STRATA] = member_left_keep(held, coded_column(route, table, roles.strata_col,
                                                                         made.strata_labels))
        made.k = len(made.strata_labels)
        made.has_strata = made.k > 1
    made.n_subjects = n
    if roles.id_col >= 0:
        var ids = List[Float64]()
        made.slots[TV_SLOT_IDS] = member_left_keep(held, coded_column(route, table, roles.id_col, ids))
        made.n_subjects = len(ids)
        made.has_id = True
    made.covariates = covariates^
    return made^


def cox_tv_table_there(route: DeviceRoute, table: MemberMatrix, roles: CoxTvRoles,
                       mut held: List[MemberLeft]) raises -> CoxTvTable:
    """`cox_tv_table` of a long table in a hand-off slot (module note). `held` owns the columns' slots; the caller names it
    after the fit that reads them. Once per fit."""
    var made = _split(route, table, roles, True, held)
    var columns = List[Int32](capacity=made.p)
    for j in range(made.p):  # small-loop(p: covariates)
        columns.append(Int32(made.covariates[j]))
    var x = member_handoff_new(route, made.n, made.p)
    made.slots[TV_SLOT_X] = member_left_keep(held, x^)
    member_handoff_columns(route, table, columns, held[len(held) - 1].slot.view(), 0, 1.0)
    return made^


def cox_tv_formula_table_there(route: DeviceRoute, table: MemberMatrix, roles: CoxTvRoles, var formula: List[UInt8],
                               mut held: List[MemberLeft]) raises -> CoxTvTable:
    """`cox_tv_formula_table` of a long table in a hand-off slot: the fit makes the formula's covariates from the slot
    itself, which its caller keeps past the fit; the distinct values of a C() column come home, a covariate each."""
    var made = _split(route, table, roles, False, held)
    var role = cox_tv_formula_roles(made, table.cols)
    var levels = List[List[Float64]]()
    for _ in range(table.cols):  # small-loop(the table's columns)
        levels.append(List[Float64]())
    var categories = tv_formula_categories(formula, role)
    for g in range(len(categories)):  # small-loop(the formula's C() columns)
        var values = List[Float64]()
        var codes = MemberLeft(coded_column(route, table, categories[g], values))
        _ = codes.slot.given()  # (the fit compares the rows with the values: the codes are not read)
        levels[categories[g]] = values^
    cox_tv_formula_covariates(made, formula^, role, levels)
    made.source = fold_x_word(table.data)
    made.source_cols = table.cols
    return made^
