# SPDX-License-Identifier: Apache-2.0
"""The category encoders' PACK (lane pyout-w5-L6, moved unchanged): the fitted attributes of an OrdinalEncoder /
OneHotEncoder fit, written from typed fit words, shared by the encode door (bindings/prep_encode_native_door.mojo,
which imports them back), the Prep member boundary (providers/python/member_prep_boundary_door.mojo, the meta
callers' PACK) and the public encoder adapter (providers/python/prep_encoder_public_door.mojo) without a module
cycle. A leaf: it imports no preprocessing door and no member boundary.

  * from the encode door: `_int_list`, `_f32_array`, `encode_infrequent_fields`, `encode_auto_categories`,
    `encode_auto_drops`, `encode_drop_fields`;
  * from the Prep member boundary: its block export (`prep_block_export`, the boundary's `_export`) and the encoder
    PACK over a member state's EXPORT blocks (`encode_state_of`, `encode_block_lists`, `encode_block_ints`,
    `encode_member_pack`: the boundary's `_encoder_state_of`, `_block_lists`, `_block_ints`, `_pack_encoder`).

SERIAL BY NATURE: one fit's PACK (per-column fitted metadata); no loop over data.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_setitem
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import NativeModules
from bindings.native_prepared_owner_unpack import prepared_put
from bindings.classical_arrays_door import classical_address, classical_typed, classical_wrap_array
from bindings.scaler_door_unpack import _ptr
from bindings.prep_encode_cats_unpack import _category_freeze, _CAT_SLOT, _floats, _to_floats
from core.prep_encode_cats_run import CatAuto, CatInfrequent
from core.prep_encode_onehot_run import OH_DROP_NONE
from core.hostptr import f32_ptr
from core.prep_member import (
    PREP_KIND_ONEHOT, PREP_BLOCK_CENTER, PREP_BLOCK_SCALE, PREP_BLOCK_EXTRA, PREP_BLOCK_ANCHOR, PREP_BLOCK_GROUPS,
    PREP_BLOCK_INFREQUENT, PREP_BLOCK_DROP_IDX, PREP_EXPORT_REFUSED,
)
from core.member_abi import MemberPlan, MemberCall, MemberMatrix, member_call, MEMBER_OP_EXPORT

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _int_list(values: List[Int]) raises -> PythonObject:
    var out = Python.list()
    for i in range(len(values)):  # driver-loop: over fitted per-column metadata
        _ = py_call(out.append, PythonObject(values[i]))
    return out


def _f32_array(values: List[Float32], context: PythonObject) raises -> PythonObject:
    # Array.from_list(values, "<f4"); an empty list is an empty Array.
    if len(values) == 0:
        return classical_wrap_array(py_call(context["array_type"], "f"), Python.tuple(0), "<f4", "C", context["output_context"])
    var out = classical_typed(Python.tuple(len(values)), "<f4", context["output_context"])
    var dest = _ptr(out)
    _ = out  # keep the Python object alive through the native call above
    for i in range(len(values)):  # driver-loop: over one column's category words
        dest[i] = values[i]
        _ = out  # keep the Python object alive through the native call above
    return out


def encode_infrequent_fields(fields: PythonObject, lists: CatInfrequent, columns: List[List[Float32]],
                             context: PythonObject) raises:
    """PACK of a fitted grouping (this door's `_fit_infrequent` and the Prep
    member): `_infrequent`, `_grouping` and infrequent_categories_ (column
    j's infrequent category values from its fitted words `columns[j]`),
    None for a column with no infrequent category."""
    var infrequent = Python.list()
    var grouping = Python.list()
    var categories = Python.list()
    for j in range(len(lists.infrequent)):  # driver-loop: the fitted per-column lists (feature metadata)
        if len(lists.infrequent[j]) == 0:
            _ = py_call(infrequent.append, PythonObject(None))
            _ = py_call(grouping.append, PythonObject(None))
            _ = py_call(categories.append, PythonObject(None))
            continue
        _ = py_call(infrequent.append, _int_list(lists.infrequent[j]))
        _ = py_call(grouping.append, _int_list(lists.groups[j]))
        var picked = List[Float32]()
        for i in range(len(lists.infrequent[j])):  # driver-loop: over one column's infrequent categories
            picked.append(columns[j][lists.infrequent[j][i]])
        _ = py_call(categories.append, _f32_array(picked, context))
    py_setitem(fields, "_infrequent", infrequent)
    py_setitem(fields, "_grouping", grouping)
    py_setitem(fields, "infrequent_categories_", categories)


def encode_auto_categories(model: PythonObject, fields: PythonObject, state: CatAuto, context: PythonObject) raises:
    """PACK of a restricted category fit (this door's and the Prep member's):
    `categories_` as frozen float32 Arrays, the category record of
    `_category_record` built from the state's block (no admission of the
    new Arrays), `_missing`, and `_infrequent` / `_grouping` None."""
    encode_auto_categories(model, fields, state, context, PythonObject(None))


def encode_auto_categories(model: PythonObject, fields: PythonObject, state: CatAuto, context: PythonObject,
                           owner: PythonObject) raises:
    """`encode_auto_categories` whose record also keeps `owner` as its eighth word (lane pyout-w5-L6, THE CATEGORY
    RECORD HOLD of the public encoder adapter, providers/python/prep_encoder_public_door.mojo: the held member owner of
    this fit; None: a seven-word record, as before). The same one registry write."""
    encode_categories_record(model, fields, state, context, owner)
    py_setitem(fields, "_missing", _int_list(state.missing))
    py_setitem(fields, "_infrequent", PythonObject(None))
    py_setitem(fields, "_grouping", PythonObject(None))


def encode_categories_record(model: PythonObject, fields: PythonObject, state: CatAuto, context: PythonObject,
                             owner: PythonObject) raises:
    """`categories_` (frozen float32 Arrays) and the category record of a fitted category state, keeping `owner`
    (None: none): `encode_auto_categories` before its `_missing` / grouping fields (lane pyout-w5-L6, split unchanged;
    TargetEncoder's PACK writes these two only)."""
    var b = builtin_types()
    var categories = Python.list()
    for j in range(state.d):  # driver-loop: over the per-column category arrays
        _ = py_call(categories.append, _f32_array(state.column(j), context))
    py_setitem(fields, "categories_", categories)
    var frozen = _category_freeze(categories, context)  # hazard A: fitted categories are read-only (p3-prep)
    var words = len(state.block)
    var block = classical_typed(Python.tuple(words), "<f4", context["output_context"])
    unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(py=classical_address(block))),
                  src=_F32P(unsafe_from_address=Int(state.block.unsafe_ptr())), count=words)
    var size_list = Python.list()
    for j in range(state.d):  # driver-loop: over the per-column category counts
        _ = py_call(size_list.append, PythonObject(state.sizes[j]))
    var items = py_call(b[].t_tuple, categories)
    var sizes = py_call(b[].t_tuple, size_list)
    var size_words = _floats(_to_floats(state.sizes), context)
    var record = Python.tuple(categories, items, block, state.kmax, sizes, size_words, words) if owner is None else (
        Python.tuple(categories, items, block, state.kmax, sizes, size_words, words, owner))
    var mods = NativeModules()
    prepared_put(mods, _CAT_SLOT, model, record if frozen else PythonObject(None))


def encode_auto_drops(fields: PythonObject, drops: List[Int], none: Bool) raises:
    """PACK of `onehot_auto_drops`: `_drop_after` and `drop_idx_` (the same
    indices without grouping), None for drop=None."""
    encode_drop_fields(fields, drops, drops, none)


def encode_drop_fields(fields: PythonObject, after: List[Int], idx: List[Int], none: Bool) raises:
    """PACK of a drop fit (`onehot_auto_drops`, `onehot_drop_index`; this
    door's and the Prep member's): `_drop_after` (grouped codes) and
    drop_idx_ (category indices), -1 as None; both None for drop=None."""
    if none:
        py_setitem(fields, "_drop_after", PythonObject(None))
        py_setitem(fields, "drop_idx_", PythonObject(None))
        return
    var after_list = Python.list()
    var idx_list = Python.list()
    for j in range(len(after)):  # driver-loop: over the per-column drop indices
        _ = py_call(after_list.append, PythonObject(None) if after[j] < 0 else PythonObject(after[j]))
    for j in range(len(idx)):  # driver-loop: over the per-column drop indices
        _ = py_call(idx_list.append, PythonObject(None) if idx[j] < 0 else PythonObject(idx[j]))
    py_setitem(fields, "_drop_after", after_list)
    py_setitem(fields, "drop_idx_", idx_list)


# ---------------------------------------------------------------- PACK over a member state (the boundary's)
def prep_block_export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    # A view of one fitted block of `call.state` (the boundary's `_export`).
    return prep_block_export(plan, call, block, 0)


def prep_block_export(plan: MemberPlan, mut call: MemberCall, block: Int, flags: Int) raises -> MemberMatrix:
    # `prep_block_export` with the EXPORT flags word `flags` (lane pyout-w5-L6: PREP_EXPORT_REFUSED).
    call.block = block
    call.flags = flags
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def encode_state_of(plan: MemberPlan, mut call: MemberCall, d: Int, kmax: Int) raises -> CatAuto:
    # The fitted category state from the member's blocks (the docstring's table).
    return encode_state_of(plan, call, d, kmax, 0)


def encode_state_of(plan: MemberPlan, mut call: MemberCall, d: Int, kmax: Int, flags: Int) raises -> CatAuto:
    # `encode_state_of` exporting under `flags` (lane pyout-w5-L6: a refused fit's blocks, PREP_EXPORT_REFUSED).
    # The encoders' third block is the NaN slots (`_missing`, block 3 of OrdinalEncoder / OneHotEncoder).
    var state = encode_categories_of(plan, call, d, kmax, flags)
    var missing = prep_block_export(plan, call, PREP_BLOCK_EXTRA, flags)
    if missing.rows * missing.cols != d:
        raise Error("RuntimeError: mojolearn: a fitted encoder block has the wrong size")
    var mp = f32_ptr(missing.data)
    for j in range(d):  # driver-loop: over the per-column NaN slots (feature metadata)
        state.missing.append(Int(mp[j]))
    return state^


def encode_categories_of(plan: MemberPlan, mut call: MemberCall, d: Int, kmax: Int) raises -> CatAuto:
    """The fitted category block and sizes only (`missing` left empty): TargetEncoder's state, whose block 3
    (PREP_BLOCK_EXTRA) is `_enc`, not the NaN slots (core/prep_member.mojo's block table). Lane TFIX2-NEIGH
    (2026-12-05): its PACK read block 3 through `encode_state_of` as d NaN-slot words, so every fit whose
    d x cmax x T differs from d refused with "a fitted encoder block has the wrong size" (since pyout-w5-L6b,
    c559b6bc78)."""
    return encode_categories_of(plan, call, d, kmax, 0)


def encode_categories_of(plan: MemberPlan, mut call: MemberCall, d: Int, kmax: Int, flags: Int) raises -> CatAuto:
    # The category block (CENTER) and sizes (SCALE), exported under `flags`: the part every category state shares.
    var block = prep_block_export(plan, call, PREP_BLOCK_CENTER, flags)
    var sizes = prep_block_export(plan, call, PREP_BLOCK_SCALE, flags)
    if block.rows * block.cols != max(d * kmax, 1) or sizes.rows * sizes.cols != d:
        raise Error("RuntimeError: mojolearn: a fitted encoder block has the wrong size")
    var state = CatAuto()
    state.d = d
    state.kmax = kmax
    state.block = List[Float32](length=block.rows * block.cols, fill=Float32(0))
    unsafe_memcpy(dest=f32_ptr(Int(state.block.unsafe_ptr())), src=f32_ptr(block.data), count=len(state.block))
    var sp = f32_ptr(sizes.data)
    for j in range(d):  # driver-loop: over the per-column category counts (feature metadata)
        state.sizes.append(Int(sp[j]))
    return state^


def encode_block_lists(view: MemberMatrix, d: Int) raises -> List[List[Int]]:
    # Per-column lists from export words `[k, k words]` (core/prep_member.mojo `_lists_words`).
    var words = f32_ptr(view.data)
    var count = view.rows * view.cols
    var lists = List[List[Int]]()
    var at = 0
    for _ in range(d):  # driver-loop: over the per-column lists (feature metadata)
        if at >= count:
            raise Error("RuntimeError: mojolearn: a fitted encoder block has the wrong size")
        var k = Int(words[at])
        var column = List[Int](capacity=k)
        for i in range(k):  # driver-loop: over one column's list
            column.append(Int(words[at + 1 + i]))
        lists.append(column^)
        at += 1 + k
    return lists^


def encode_block_ints(view: MemberMatrix) raises -> List[Int]:
    # A fitted float32 index block as ints (-1: None).
    var words = f32_ptr(view.data)
    var out = List[Int](capacity=view.rows * view.cols)
    for i in range(view.rows * view.cols):  # driver-loop: over the per-column indices (feature metadata)
        out.append(Int(words[i]))
    return out^


def encode_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    mut call: MemberCall, d: Int, kmax: Int) raises:
    """The encode door's fit PACK in its order (bindings/prep_encode_native_door.mojo
    `encode_auto_categories`: categories_, the category record, `_missing`,
    `_infrequent` / `_grouping` None; with the grouping
    `encode_infrequent_fields`: `_infrequent`, `_grouping`,
    infrequent_categories_; OneHotEncoder's `encode_drop_fields`:
    `_drop_after` / drop_idx_), then its fields."""
    encode_member_fields(model, fields, context, plan, call, d, kmax, PythonObject(None), False)
    py_setitem(fields, "numeric_mode_", context["backend_fields"]["_DEFAULT_MODE"])
    py_setitem(fields, "n_features_in_", d)


def encode_member_fields(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    mut call: MemberCall, d: Int, kmax: Int, owner: PythonObject, refused: Bool) raises:
    """`encode_member_pack` before its last two fields (lane pyout-w5-L6, split unchanged; the public adapter writes
    numeric_mode_ / n_features_in_ itself). `owner`: the held member owner the category record keeps (None: none).
    `refused`: the state of a fit the member refused after the encode door had written its categories and grouping
    (an OrdinalEncoder code clash, a OneHotEncoder drop not found): its blocks are exported under
    PREP_EXPORT_REFUSED and the drops are not written (the door raised before them)."""
    var flags = PREP_EXPORT_REFUSED if refused else 0
    var state = encode_state_of(plan, call, d, kmax, flags)
    encode_auto_categories(model, fields, state, context, owner)
    var groups = prep_block_export(plan, call, PREP_BLOCK_GROUPS, flags)
    if groups.rows * groups.cols > 0:
        var lists = CatInfrequent()
        lists.groups = encode_block_lists(groups, d)
        lists.infrequent = encode_block_lists(prep_block_export(plan, call, PREP_BLOCK_INFREQUENT, flags), d)
        var columns = List[List[Float32]](capacity=d)
        for j in range(d):  # driver-loop: over the per-column category words (feature metadata)
            columns.append(state.column(j))
        encode_infrequent_fields(fields, lists, columns, context)
    if plan.kind == PREP_KIND_ONEHOT and not refused:
        var after = encode_block_ints(prep_block_export(plan, call, PREP_BLOCK_ANCHOR))
        var idx = encode_block_ints(prep_block_export(plan, call, PREP_BLOCK_DROP_IDX))
        encode_drop_fields(fields, after, idx, Int(plan.params[5]) == OH_DROP_NONE)
