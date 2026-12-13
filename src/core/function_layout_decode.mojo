# SPDX-License-Identifier: Apache-2.0
"""THE FUNCTION LAYOUT DECODER (lane w55-fn-verify-tables, 2026-12-13): a function's call layout of the PACKED
function schema tables (core/function_schema_<unit>.mojo, written by tools/ops/gen_function_schema.py as packed rows:
core/packed_rows.mojo) decoded into the `FunctionLayout` the call reads (core/function_call.mojo), field for field
what the table's generated statements built before (`var lay = FunctionLayout(...)`, `lay.dims.append(...)`,
`a0.role = ...`, `lay.arrays.append(a0^)`: about 25,000 lines for 563 functions, compiled into the front). The tables
are constants now and THIS is the one body that builds a layout.

WHEN. Once per function per process per library: core/function_route.mojo `_plan_build` decodes the layout at the
function's FIRST use and keeps the plan; every later call reads the kept plan with one acquire load, exactly as
before. Nothing here is reached by a call of a built plan.

A LAYOUT'S ROW (tools/ops/packed_statements.py writes it from the same statements the generator wrote before):

    name:text path:text table:text operation:int layout:int addresses:int ints:int floats:int    FunctionLayout(...)
    then FIELD OPS until the END word (-1):
      <field number>  <its value>
    The field numbers are the `if f == N:` chains below, one per record: `_layout_field`, `_array_field`,
    `_output_field`, `_text_field`. A plain field is ASSIGNED; a list field is APPENDED one element per op; `arrays`,
    `outputs` and `texts` append ONE record per op: the record's constructor words, then its own field ops to its own
    END word.

THE GENERATOR READS THIS FILE (tools/ops/packed_statements.py `decoder_fields`): each `if f == N:` / `elif f == N:`
line and the ONE statement under it give the field's number, whether it is assigned or appended, and its value's form
(`r.text()`, `r.int()`, `r.int() != 0`, `_array_spec(r)`, `_output_spec(r)`, `_text_spec(r)`). A new field of
FunctionLayout / FunctionArraySpec / FunctionOutputSpec / FunctionTextSpec is ONE new case here (the next free number
of its chain, one statement) and nothing in the generator; a statement whose field has no case here is refused by the
generator, naming this file. Keep each case to that one-statement form.

Serial by nature: one function's row is one stream of a few dozen words. No state.
"""
from core.packed_rows import PackedReader
from core.function_call import FunctionLayout, FunctionArraySpec, FunctionOutputSpec, FunctionTextSpec

comptime _WORDS = "mojolearn core: "

#: the END word of a record's field ops (a field number is never negative)
comptime FUNCTION_PACK_END = -1


def _no_field(record: StaticString, f: Int) -> Error:
    return Error("RuntimeError: " + _WORDS + "a packed function layout names field " + String(f) + " of "
        + String(record) + ", which core/function_layout_decode.mojo does not decode (the table is of another "
        + "generator: run python3 tools/ops/gen_function_schema.py and rebuild)")


def _array_field(mut a: FunctionArraySpec, f: Int, mut r: PackedReader) raises:
    if f == 0:
        a.role = r.text()
    elif f == 1:
        a.optional = r.int() != 0
    elif f == 2:
        a.dim0 = r.int()
    elif f == 3:
        a.dim1 = r.int()
    elif f == 4:
        a.dtype_slot = r.int()
    elif f == 5:
        a.finite_text = r.text()
    elif f == 6:
        a.dtype_text = r.text()
    elif f == 7:
        a.shape_text = r.text()
    elif f == 8:
        a.cast_from = r.int()
    elif f == 9:
        a.min_rows = r.int()
    elif f == 10:
        a.inplace = r.int() != 0
    elif f == 11:
        a.unchanged_slot = r.int()
    elif f == 12:
        a.axes.append(r.int())
    elif f == 13:
        a.column_major = r.int() != 0
    elif f == 14:
        a.rank_slot = r.int()
    elif f == 15:
        a.mismatch_text = r.text()
    elif f == 16:
        a.mismatch_dims.append(r.int())
    elif f == 17:
        a.mismatch_texts.append(r.text())
    elif f == 18:
        a.extents_slot = r.int()
    elif f == 19:
        a.sparse = r.int() != 0
    elif f == 20:
        a.list = r.int() != 0
    elif f == 21:
        a.named = r.int() != 0
    elif f == 22:
        a.any_rank = r.int() != 0
    elif f == 23:
        a.same_rows = r.int() != 0
    elif f == 24:
        a.min_items = r.int()
    elif f == 25:
        a.max_items = r.int()
    elif f == 26:
        a.min_text = r.text()
    elif f == 27:
        a.none_item_text = r.text()
    elif f == 28:
        a.fold_tail = r.int() != 0
    else:
        raise _no_field("FunctionArraySpec", f)


def _array_spec(mut r: PackedReader) raises -> FunctionArraySpec:
    """One FunctionArraySpec: name, dtypes, cast, rank, slot, then its field ops to its END word."""
    var name = r.text()
    var dtypes = r.int()
    var cast = r.int()
    var rank = r.int()
    var a = FunctionArraySpec(name^, dtypes, cast, rank, r.int())
    var f = r.int()
    while f != FUNCTION_PACK_END:  # small-loop(the statements of one array spec)
        _array_field(a, f, r)
        f = r.int()
    return a^


def _output_field(mut o: FunctionOutputSpec, f: Int, mut r: PackedReader) raises:
    if f == 0:
        o.from_result = r.int() != 0
    elif f == 1:
        o.capacity_slot = r.int()
    elif f == 2:
        o.dim0 = r.int()
    elif f == 3:
        o.dim1 = r.int()
    elif f == 4:
        o.elements = r.int()
    elif f == 5:
        o.bound_dim = r.int()
    elif f == 6:
        o.bound_mul = r.int()
    elif f == 7:
        o.bound_add = r.int()
    elif f == 8:
        o.count_output = r.int()
    elif f == 9:
        o.count_at = r.int()
    elif f == 10:
        o.count_minus = r.int()
    elif f == 11:
        o.hidden = r.int() != 0
    elif f == 12:
        o.bound_div = r.int()
    elif f == 13:
        o.when_slot = r.int()
    elif f == 14:
        o.when_value = r.int()
    elif f == 15:
        o.when_equal = r.int() != 0
    elif f == 16:
        o.axes.append(r.int())
    elif f == 17:
        o.by_entry = r.int() != 0
    elif f == 18:
        o.count_axis = r.int()
    elif f == 19:
        o.bound_mul_dim = r.int()
    elif f == 20:
        o.bound_dim2 = r.int()
    elif f == 21:
        o.bound_mul2 = r.int()
    elif f == 22:
        o.per_item = r.int()
    elif f == 23:
        o.shape_of = r.int()
    elif f == 24:
        o.tail_of = r.int()
    elif f == 25:
        o.notice_bits.append(r.int())
    elif f == 26:
        o.notice_categories.append(r.int())
    elif f == 27:
        o.notice_texts.append(r.text())
    elif f == 28:
        o.is_state = r.int() != 0
    elif f == 29:
        o.state_family = r.int()
    elif f == 30:
        o.state_kind = r.int()
    elif f == 31:
        o.dtype_follows = r.int()
    elif f == 32:
        o.dtype_word = r.int()
    elif f == 33:
        o.positions = r.int() != 0
    elif f == 34:
        o.none_when_word = r.int() != 0
    elif f == 35:
        o.none_value = r.int()
    elif f == 36:
        o.entry_may_omit = r.int() != 0
    elif f == 37:
        o.digest_of.append(r.text())
    elif f == 38:
        o.given_param = r.text()
    elif f == 39:
        o.one_item_itself = r.int() != 0
    elif f == 40:
        o.list_items = r.int() != 0
    elif f == 41:
        o.split_by = r.int()
    elif f == 42:
        o.split_form = r.int()
    elif f == 43:
        o.split_minus = r.int()
    elif f == 44:
        o.families_of = r.int()
    elif f == 45:
        o.text_form = r.int()
    elif f == 46:
        o.container_form = r.int()
    elif f == 47:
        o.container_rows = r.int() != 0
    elif f == 48:
        o.parts_tuple = r.int() != 0
    elif f == 49:
        o.field_names.append(r.text())
    else:
        raise _no_field("FunctionOutputSpec", f)


def _output_spec(mut r: PackedReader) raises -> FunctionOutputSpec:
    """One FunctionOutputSpec: name, kind, dtype, rank, slot, then its field ops to its END word."""
    var name = r.text()
    var kind = r.int()
    var dtype = r.int()
    var rank = r.int()
    var o = FunctionOutputSpec(name^, kind, dtype, rank, r.int())
    var f = r.int()
    while f != FUNCTION_PACK_END:  # small-loop(the statements of one output spec)
        _output_field(o, f, r)
        f = r.int()
    return o^


def _text_field(mut t: FunctionTextSpec, f: Int, mut r: PackedReader) raises:
    if f == 0:
        t.count_slot = r.int()
    elif f == 1:
        t.pair = r.int() != 0
    elif f == 2:
        t.given_slot = r.int()
    elif f == 3:
        t.given_value = r.int()
    else:
        raise _no_field("FunctionTextSpec", f)


def _text_spec(mut r: PackedReader) raises -> FunctionTextSpec:
    """One FunctionTextSpec: param, slot, length slot, then its field ops to its END word."""
    var param = r.text()
    var slot = r.int()
    var t = FunctionTextSpec(param^, slot, r.int())
    var f = r.int()
    while f != FUNCTION_PACK_END:  # small-loop(the statements of one text spec)
        _text_field(t, f, r)
        f = r.int()
    return t^


def _layout_field(mut lay: FunctionLayout, f: Int, mut r: PackedReader) raises:
    if f == 0:
        lay.dims.append(r.text())
    elif f == 1:
        lay.dim_slots.append(r.int())
    elif f == 2:
        lay.arrays.append(_array_spec(r))
    elif f == 3:
        lay.outputs.append(_output_spec(r))
    elif f == 4:
        lay.nested_outputs = r.int() != 0
    elif f == 5:
        lay.result_object = r.int() != 0
    elif f == 6:
        lay.devices = r.int()
    elif f == 7:
        lay.modes = r.int()
    elif f == 8:
        lay.c_pending = r.text()
    elif f == 9:
        lay.mismatch_text = r.text()
    elif f == 10:
        lay.takes_estimator = r.int() != 0
    elif f == 11:
        lay.dim_param_slots.append(r.int())
    elif f == 12:
        lay.dim_fallback.append(r.int())
    elif f == 13:
        lay.texts.append(_text_spec(r))
    elif f == 14:
        lay.aux_count_index.append(r.int())
    elif f == 15:
        lay.aux_count_slot.append(r.int())
    elif f == 16:
        lay.entry_result = r.int() != 0
    elif f == 17:
        lay.has_none_word = r.int() != 0
    elif f == 18:
        lay.has_entry_omit = r.int() != 0
    elif f == 19:
        lay.has_digest = r.int() != 0
    elif f == 20:
        lay.has_given = r.int() != 0
    elif f == 21:
        lay.sizes_slot = r.int()
    elif f == 22:
        lay.aux_keys_index.append(r.int())
    elif f == 23:
        lay.aux_keys_slot.append(r.int())
    elif f == 24:
        lay.aux_keys_length.append(r.int())
    elif f == 25:
        lay.aux_exact_index.append(r.int())
    elif f == 26:
        lay.aux_exact_slot.append(r.int())
    elif f == 27:
        lay.dim_select_slot.append(r.int())
    elif f == 28:
        lay.dim_select_first.append(r.int())
    elif f == 29:
        lay.dim_select_second.append(r.int())
    elif f == 30:
        lay.process_state = r.int() != 0
    elif f == 31:
        lay.per_key = r.int()
    elif f == 32:
        lay.per_key_names = r.text()
    else:
        raise _no_field("FunctionLayout", f)


def function_layout_decode(mut r: PackedReader) raises -> FunctionLayout:
    """The call layout of one packed row (module note, A LAYOUT'S ROW), built fresh (its own lists). Once per function
    per process per library (the plan's build)."""
    var name = r.text()
    var path = r.text()
    var table = r.text()
    var operation = r.int()
    var layout = r.int()
    var addresses = r.int()
    var ints = r.int()
    var lay = FunctionLayout(name^, path^, table^, operation, layout, addresses, ints, r.int())
    var f = r.int()
    while f != FUNCTION_PACK_END:  # small-loop(the statements of one layout)
        _layout_field(lay, f, r)
        f = r.int()
    return lay^
