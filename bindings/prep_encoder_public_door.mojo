# SPDX-License-Identifier: Apache-2.0
"""OrdinalEncoder's and OneHotEncoder's PUBLIC adapter (lane pyout-w5-L6, docs/plans/PYTHON_OUT_OF_CORE.md wave 5):
fit, fit_transform, transform and inverse_transform as UNPACK -> `member_call` -> PACK over the Prep member kinds 10
and 11 (core/prep_member.mojo), the one implementation. The encode door (bindings/prep_encode_native_door.mojo
`_encode_dispatch`) keeps the public lifecycle, the parameter precheck and X's admission (`xprep_values`, before
these) and decides and computes nothing of its own.

  UNPACK  fit: the door's `_ordinal_fit` / `_onehot_fit` reads (`prep_ordinal_admit_on` / `prep_onehot_admit_on` on
          the door's image selection: the checks in its order and words, the route words, given categories and drops
          as DATA); the member route resolved on the estimator's FIRST fit only (a refit reuses the held plan's).
          transform / inverse_transform: the door's per-call reads in its order (n_features_in_, handle_unknown,
          unknown_value, encoded_missing_value, `_missing`, `_grouping`, `_drop_after`, `_infrequent`, `drop`) as the
          member's per-call words (PREP_ENC_WORDS_GIVEN), and the fitted category record (`_category_record`): the
          hold.
  RUN     one member operation, the GIL released (the door's transport ran with it released; under
          PREP_ENC_WORDS_GIVEN the member writes nothing in the held state): FIT into a NEW state (a fit_transform on
          the C08 route in the door's fit arena, `prep_cat_codes_fit_words`, its codes left there); TRANSFORM /
          INVERSE_TRANSFORM in the door's arena (`xprep_storage` of `prep_*_dst_words` words) under MEMBER_DST_ARENA:
          the member runs there and copies nothing; the C08 fit_transform's transform reads the fit's codes
          (PREP_ENC_CODES_GIVEN) as the door's read its fit's inverse.
  PACK    the door's fit attributes in its order (bindings/prep_encode_cats_pack.mojo `encode_member_fields`:
          categories_ as frozen float32 Arrays with the category record, `_missing`, `_infrequent`, `_grouping`,
          infrequent_categories_, OneHotEncoder's `_drop_after` / drop_idx_), then numeric_mode_ and n_features_in_;
          a fit the member refused after the door had written its categories (an OrdinalEncoder code clash, a
          OneHotEncoder drop not found) writes those first, as the door did, and raises the door's words; the output
          as the door took it (`_take2`: a view of a large mapped arena, else one copy); OneHotEncoder's
          unknown-category UserWarning from the unknown counts in that arena, attributed to the public method's
          caller.

THE HOLD (orchestrator decision, wave 5b, form (b); bindings/prep_encode_cats_unpack.mojo "THE CATEGORY RECORD HOLD"):
the door's category record is the validity test, exactly the door's per-call check (`_category_record`: one registry
read and the identity compares of `categories_` and its columns, which the record pins); its eighth word is the held
owner (`MemberHeldOwner`: the state's handle, whose generation the member checks on every call, made for the image
selection `entries` and the route context `run`: two identity compares, both objects pinned by the owner). A MISS (no
owner: unpickle, clone, copy, a fit without the owner type; a reassigned `categories_` or column; another
`numeric_mode_` image or device route) imports the record's block and sizes ONCE (`prep_encoder_serving_state`) and
keeps the owner in the record and in the estimator's held slot. A record the door did not keep (a column that is
not a mojolearn Array: the door rebuilt it on every call) holds nothing: its state is imported for the call and freed
(the loose rule, as without the owner type).

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's program runs X's words on the image.
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_balanced import py_call, py_type, py_setitem, py_fields, py_get
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_warnings_unpack import classical_warning
from bindings.native_caller_frame_pack import native_frame_globals
from bindings.py_cpython_table import cpython_table
from bindings.classical_arrays_door import classical_wrap_array
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import MemberHeldOwner, member_held_type_ready
from bindings.member_held_view_door import member_held_scalars_keep, member_held_route_plan
from bindings.scaler_lifecycle_native_door import scaler_entries
from bindings.x_prep_native_owner_door import xprep_storage, xprep_take
from core.x_prep_native_owner_run import xprep_r3
from bindings.prep_encode_words_unpack import enc_caps, _is_str, _float
from bindings.prep_encode_cats_unpack import (
    _category_record, _index_list, _list_text, _check_width, _record_sizes, encode_record_owner, encode_record_kept,
    encode_record_hold, encode_group_lists, encode_held_plan_head,
)
from bindings.prep_encode_cats_pack import encode_member_fields, prep_block_export
from core.prep_encode_cats_run import cat_grouped_sizes
from core.prep_encode_onehot_run import onehot_widths, onehot_total
from bindings.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_BLOCK_SCALARS, MEMBER_DST_ARENA,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_ORDINAL, PREP_KIND_ONEHOT, PREP_ORDINAL_PARAM_COUNT, PREP_ONEHOT_PARAM_COUNT, PREP_ENC_TAIL_ORDINAL,
    PREP_ENC_TAIL_ONEHOT, PREP_ONEHOT_ERROR, PREP_ONEHOT_IGNORE, PREP_ONEHOT_INFREQUENT, PREP_ONEHOT_WARN,
    PREP_ONEHOT_OTHER, PREP_ORDINAL_OTHER, PREP_ENC_WORDS_GIVEN, PREP_ENC_CODES_GIVEN, PREP_EXPORT_REFUSED,
    prep_enc_table_words, prep_ordinal_dst_words, prep_onehot_dst_words, prep_ordinal_inverse_dst_words,
    prep_onehot_inverse_dst_words, prep_cat_codes_fit_words, prep_onehot_in_region,
)
from bindings.member_prep_route_unpack import (
    prep_route_admit, prep_ordinal_admit_on, prep_onehot_admit_on, prep_encoder_serving_state,
)
from bindings.prep_binarizer_public_door import _BinarizerX, prep_record_x, prep_stateless_member_call

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
#: The member's code-clash refusals (core/prep_member.mojo `_fit_encoder`, core/prep_encode_ordinal_run.mojo
#: `ordinal_auto_refusal`), whose numbers the adapter prints as the door did (Python's format of the parameter).
comptime _CLASH_UNKNOWN = "mojolearn: the used value for unknown_value "
comptime _CLASH_MISSING = "mojolearn: encoded_missing_value ("
comptime _CLASH_MISSING_TAIL = ") is already used to encode a known category in features: "


@fieldwise_init
struct _EncHeld(Copyable, Movable):
    """One operation's state: `keeper` (the held owner, or None) is kept named until the RUN has joined; `loose`: the
    state is this call's own (freed after it)."""
    var plan: MemberPlan
    var state: Int
    var keeper: PythonObject
    var loose: Bool


def _fixed(kind: Int) -> Int:
    # The kind's fixed parameter words (the per-call section follows them).
    return PREP_ORDINAL_PARAM_COUNT if kind == PREP_KIND_ORDINAL else PREP_ONEHOT_PARAM_COUNT


def _fit_plan(model: PythonObject, fields: PythonObject, kind: Int, entries: PythonObject,
    run: PythonObject) raises -> MemberPlan:
    """The fit's plan: the door's `_ordinal_fit` / `_onehot_fit` reads with its checks, on the door's image selection
    `entries`; when the estimator's held state was made on this selection and context, that state's resolved member
    and route (a refit resolves nothing), else resolved once here."""
    var owner = MemberOwner()
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = kind
    if kind == PREP_KIND_ORDINAL:
        _ = prep_ordinal_admit_on(model, fields, entries, run, owner)
    else:
        _ = prep_onehot_admit_on(model, fields, entries, run, owner)
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        var plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        swap(plan.params, owner.plan.params)  # the admitted words moved, not copied (R1-PREP); `owner` is not read after
        return plan^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _serving_plan(model: PythonObject, kind: Int, entries: PythonObject, run: PythonObject) raises -> MemberPlan:
    """A transform's plan after a MISS: no fit word (the door's transform read none; the handle words travel per call),
    word [3] the program's work region word, as the fit's; the held route when there is one, else admitted and
    resolved once here."""
    var words = List[Float64](length=_fixed(kind), fill=0.0)
    words[0] = Float64(kind)
    words[3] = 1.0 if xprep_r3("work") else 0.0
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        var plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        plan.params = words^
        return plan^
    var owner = MemberOwner()
    owner.serving = True
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = kind
    prep_route_admit(model, entries, run, owner, enc_caps(model, entries), False)
    owner.plan.params = words^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _hold(model: PythonObject, kind: Int, record: PythonObject, entries: PythonObject,
    run: PythonObject) raises -> _EncHeld:
    """THE HOLD (module docstring): the owner `record` keeps when it was made for `entries` and `run` (a HIT: two
    identity compares beyond the door's record check); else the record's state imported once and kept in the record
    and the estimator's held slot, or, when the record is not the one kept or the owner type is not loaded, imported
    for this call only (`loose`)."""
    var keeper = encode_record_owner(record)
    if keeper is not None:
        var native = keeper.downcast_value_ptr[MemberHeldOwner]()
        if native[].plan_key is entries and native[].context is run:
            # The kind's fixed words only (lane loop-prep): `_head` reads those, `_run` replaces them with the call's.
            return _EncHeld(encode_held_plan_head(native[].plan, _fixed(kind)), native[].state, keeper, False)
    var plan = _serving_plan(model, kind, entries, run)
    var state = prep_encoder_serving_state(record, plan)
    var kept = False
    try:
        if member_held_type_ready():
            kept = encode_record_kept(model, record)
    except error:
        # THE SAFETY RULES 4 (wave 7 round 3, R3-PREP): the registry read sits between the import and the keep.
        var free_call = MemberCall(plan.route, state)
        member_free(plan, free_call)
        raise error^
    if kept:
        var words: List[Float64] = [Float64(len(record[4]))]
        var owner = member_held_scalars_keep(model, entries, run, entries, plan, state, words^)
        encode_record_hold(model, record, owner)
        return _EncHeld(plan^, state, owner, False)
    return _EncHeld(plan^, state, PythonObject(None), True)


def _head(plan: MemberPlan, kind: Int) -> List[Float64]:
    # The kind's fixed words of `plan` (the fit's NEW words, or the serving words), before the per-call section.
    var fixed = _fixed(kind)
    var words = List[Float64](capacity=fixed)
    for i in range(fixed):  # small-loop(params: the kind's fixed words)
        words.append(plan.params[i])
    return words^


def _put_groups(mut words: List[Float64], grouped: Bool, groups: List[List[Int]]):
    # `[c, then c lists [k, k grouped codes]]` (c -1: `_grouping` None), the flag's layout.
    if not grouped:
        words.append(-1.0)
        return
    words.append(Float64(len(groups)))
    for j in range(len(groups)):  # driver-loop: over the per-column grouping lists (feature metadata)
        words.append(Float64(len(groups[j])))
        for i in range(len(groups[j])):  # driver-loop: over one column's grouping
            words.append(Float64(groups[j][i]))


def _onehot_drops(fields: PythonObject) raises -> List[Int]:
    # `_widths`' drop indices per column in grouped codes (-1: none). The encode door's `_onehot_drops`, moved
    # unchanged (its transforms read it per call).
    var d = len(fields["categories_"])
    var after = fields["_drop_after"]
    var drops = List[Int]()
    for j in range(d):  # driver-loop: per-column drop indices
        var dr = PythonObject(None) if after is None else after[j]
        drops.append(-1 if dr is None else Int(py=dr))
    return drops^


def _empty(rows: Int, cols: Int, run: PythonObject) raises -> PythonObject:
    # The door's `_take2` of no words: an empty block.
    return classical_wrap_array(py_call(run["array_type"], "f"), Python.tuple(rows, cols), "<f4", "C",
                                run["output_context"])


def _run(mut held: _EncHeld, var words: List[Float64], operation: Int, x: _BinarizerX, arena_words: Int, codes: Int,
    run: PythonObject, region_store: PythonObject, region_cols: Int) raises -> Tuple[PythonObject, Int, Int]:
    """RUN one transform or inverse_transform with the per-call `words` in the door's storage of `arena_words` words
    (one word past the Int32 bound: the member refuses in the door's words first). Returns (the storage, the output's
    word, the unknown counts' word). Frees a loose state. `region_store`: OneHotEncoder's separate store of an output
    in the image's output region (`xprep_storage` of n x `region_cols` words, handed in `call.weights`; audit A6),
    else None. `held.plan` is moved out here (lane SHR-B, F1 option b: no second copy per transform); no caller
    reads it after."""
    var plan = MemberPlan()
    swap(plan, held.plan)
    plan.params = words^
    var storage = PythonObject(None)
    var output = 0
    var unknown = -1
    try:
        # Inside the try (wave 7 round 3, R3-PREP; THE SAFETY RULES 4): a loose state is freed when it raises.
        storage = xprep_storage(max(arena_words, 1), run)
        var call = member_call_of(plan, held.state)
        call.dst = MemberMatrix(Int(py=storage[1]), 1, max(arena_words, 1))
        call.flags |= MEMBER_DST_ARENA | PREP_ENC_WORDS_GIVEN
        if region_store is not None:
            call.weights = MemberMatrix(Int(py=region_store[1]), x.rows, region_cols)
        if codes != 0:
            call.y = MemberMatrix(codes, x.rows, x.cols)
            call.flags |= PREP_ENC_CODES_GIVEN
        prep_stateless_member_call(plan, call, operation, x.x, x.row_index, x.record[1], run)
        output = Int(call.value)
        unknown = call.out_cols
    finally:
        if held.loose:
            var free_call = MemberCall(plan.route, held.state)
            member_free(plan, free_call)
    _ = held.keeper
    return (storage, output, unknown)


# ---------------------------------------------------------------- OrdinalEncoder
def _ordinal_transform(model: PythonObject, fields: PythonObject, x: _BinarizerX, entries: PythonObject,
    run: PythonObject, var fresh: Optional[_EncHeld], codes: Int) raises -> PythonObject:
    """The encode door's `_ordinal_transform` reads, in its order, then the member's TRANSFORM. `fresh`: the state a
    fit_transform just made (no hold); `codes`: its C08 codes (0: X is looked up)."""
    var handle = fields["handle_unknown"]
    var handle_text = String(handle) if _is_str(handle) else String("")
    var use = handle_text == "use_encoded_value"
    var unknown_value = _float(fields["unknown_value"]) if use else 0.0
    var missing = _index_list(fields["_missing"])
    var any_missing = False
    for j in range(len(missing)):  # driver-loop: checks for a NaN category slot (per-column NaN category slots)
        any_missing = any_missing or missing[j] >= 0
    var encoded_missing = _float(fields["encoded_missing_value"]) if any_missing else 0.0
    var grouping = fields["_grouping"]
    var grouped = grouping is not None
    var groups = List[List[Int]]()
    if grouped:
        groups = encode_group_lists(grouping)
    var record = PythonObject(None)
    if codes == 0:
        record = _category_record(model, fields["categories_"], run)
    var n = x.rows
    var d = x.cols
    if n * d == 0:
        return _empty(n, d, run)
    # The record's words read before the hold (wave 7 round 3, R3-PREP; THE SAFETY RULES 4): nothing that can raise
    # sits between a loose state's import and `_run`, which frees it.
    var block_words = 0 if codes != 0 else Int(py=record[6])
    var sizes_words = d if codes != 0 else len(record[4])
    var held = fresh.take() if fresh else _hold(model, PREP_KIND_ORDINAL, record, entries, run)
    var words = _head(held.plan, PREP_KIND_ORDINAL)
    words[4] = 1.0 if use else (0.0 if handle_text == "error" else Float64(PREP_ORDINAL_OTHER))
    words[5] = unknown_value
    words[7] = encoded_missing
    words.append(Float64(len(missing)))
    for j in range(len(missing)):  # driver-loop: over the per-column NaN slots (feature metadata)
        words.append(Float64(missing[j]))
    _put_groups(words, grouped, groups)
    # `sizes_words`: the size words of every fitted column (the door's `_cat_block`: len(categories_) of them, more
    # than X's d when a user-assigned `categories_` is wider; lane pyout-w6-L6c).
    var arena_words = prep_ordinal_dst_words(n, d, block_words, sizes_words, codes != 0, missing, grouped,
                                             prep_enc_table_words(groups, False), use)
    var ran = _run(held, words^, MEMBER_OP_TRANSFORM, x, arena_words, codes, run, PythonObject(None), 0)
    _ = record  # the record (and the owner it keeps) lives past the RUN
    return xprep_take(ran[0][0], ran[1], n, d, run["output_context"])


def _ordinal_inverse(model: PythonObject, fields: PythonObject, x: _BinarizerX, run: PythonObject) raises -> PythonObject:
    """The encode door's `_ordinal_inverse` reads, in its order, then the member's INVERSE_TRANSFORM."""
    var n = x.rows
    var d = x.cols
    _check_width(model, d)
    var entries = scaler_entries(model, fields["numeric_mode_"], run)
    var handle = fields["handle_unknown"]
    var encoded = _is_str(handle) and String(handle) == "use_encoded_value"
    var handle_text = String(handle) if _is_str(handle) else String("")
    var record = _category_record(model, fields["categories_"], run)
    var grouping = fields["_grouping"]
    var grouped = grouping is not None
    var groups = List[List[Int]]()
    if grouped:
        groups = encode_group_lists(grouping)
    var missing = _index_list(fields["_missing"])
    var encoded_missing = _float(fields["encoded_missing_value"])
    var unknown_value = _float(fields["unknown_value"]) if encoded else 0.0
    if n == 0:
        return _empty(n, d, run)
    var block_words = Int(py=record[6])  # read before the hold (R3-PREP, THE SAFETY RULES 4)
    var fitted_d = len(record[4])
    var held = _hold(model, PREP_KIND_ORDINAL, record, entries, run)
    var words = _head(held.plan, PREP_KIND_ORDINAL)
    words[4] = 1.0 if encoded else (0.0 if handle_text == "error" else Float64(PREP_ORDINAL_OTHER))
    words[5] = unknown_value
    words[7] = encoded_missing
    words.append(Float64(len(missing)))
    for j in range(len(missing)):  # driver-loop: over the per-column NaN slots (feature metadata)
        words.append(Float64(missing[j]))
    _put_groups(words, grouped, groups)
    var arena_words = prep_ordinal_inverse_dst_words(n, d, block_words, len(missing), grouped,
                                                     prep_enc_table_words(groups, True), fitted_d)
    var ran = _run(held, words^, MEMBER_OP_INVERSE_TRANSFORM, x, arena_words, 0, run, PythonObject(None), 0)
    _ = record
    _ = entries
    return xprep_take(ran[0][0], ran[1], n, d, run["output_context"])


# ---------------------------------------------------------------- OneHotEncoder
def _onehot_code(text: String) -> Int:
    # handle_unknown as the member's code; a value set after the fit that is none of the four: PREP_ONEHOT_OTHER.
    if text == "error":
        return PREP_ONEHOT_ERROR
    if text == "ignore":
        return PREP_ONEHOT_IGNORE
    if text == "infrequent_if_exist":
        return PREP_ONEHOT_INFREQUENT
    if text == "warn":
        return PREP_ONEHOT_WARN
    return PREP_ONEHOT_OTHER


def _onehot_caller_location() raises -> PythonObject:
    """(filename, line, module) of the code that called the public method
    (the Python frame below the shell's), read through public CPython frame
    accessors (no sys._getframe or frame attribute audit hook); None when
    the stack is not that deep (the context's default location is used).
    Lane pyout-w5-L6: moved unchanged from the encode door."""
    ref cpy = Python().cpython()
    var pointer = cpy.lib.get_function[PyObjectPtr]("PyEval_GetFrame")()
    if not pointer:
        return PythonObject(None)
    var current = PythonObject(from_borrowed=pointer)
    pointer = cpy.lib.get_function[PyObjectPtr]("PyFrame_GetBack")(current._obj_ptr)
    _ = current^
    if not pointer:
        if cpython_table()[].PyErr_Occurred():
            raise cpy.unsafe_get_error()
        return PythonObject(None)
    var frame = PythonObject(from_owned=pointer)
    pointer = cpy.lib.get_function[PyObjectPtr]("PyFrame_GetCode")(frame._obj_ptr)
    if not pointer:
        raise cpy.unsafe_get_error()
    var code = PythonObject(from_owned=pointer)
    var line = cpy.lib.get_function[Int32]("PyFrame_GetLineNumber")(frame._obj_ptr)
    var module = py_get(native_frame_globals(frame), "__name__", "")
    if py_type(module) is not builtin_types()[].t_str:
        module = PythonObject("")
    return Python.tuple(code.co_filename, Int(line), module)


def _onehot_transform(model: PythonObject, fields: PythonObject, x: _BinarizerX, entries: PythonObject,
    run: PythonObject, var fresh: Optional[_EncHeld], codes: Int) raises -> PythonObject:
    """The encode door's `_onehot_transform` reads, in its order, then the member's TRANSFORM and the door's
    unknown-category warning. `fresh` / `codes` as `_ordinal_transform`'s."""
    var record = _category_record(model, fields["categories_"], run)
    var grouping = fields["_grouping"]
    var grouped = grouping is not None
    var groups = List[List[Int]]()
    var sizes = _record_sizes(record)
    if grouped:
        groups = encode_group_lists(grouping)
        sizes = cat_grouped_sizes(sizes, groups)
    var drops = _onehot_drops(fields)
    var widths = onehot_widths(sizes, drops)
    var total = onehot_total(widths)
    var handle = fields["handle_unknown"]
    var handle_text = String(handle) if _is_str(handle) else String("")
    var code = _onehot_code(handle_text)
    var dropping = fields["drop"] is not None
    var n = x.rows
    var d = x.cols
    if n * d == 0:
        return _empty(n, total, run)
    var block_words = Int(py=record[6])  # read before the hold (R3-PREP, THE SAFETY RULES 4)
    var held = fresh.take() if fresh else _hold(model, PREP_KIND_ONEHOT, record, entries, run)
    var words = _head(held.plan, PREP_KIND_ONEHOT)
    words[4] = Float64(code)
    words[5] = 1.0 if dropping else 0.0
    _put_groups(words, grouped, groups)
    for j in range(len(drops)):  # driver-loop: over the per-column drop indices (feature metadata)
        words.append(Float64(drops[j]))
    var unknown_slots = code == PREP_ONEHOT_INFREQUENT or code == PREP_ONEHOT_WARN
    # The size words, block starts and drops of every fitted column (len(categories_): more than X's d when a
    # user-assigned `categories_` is wider; lane pyout-w6-L6c).
    var arena_words = prep_onehot_dst_words(n, d, block_words, len(sizes), codes != 0, grouped,
                                            prep_enc_table_words(groups, False), unknown_slots, len(groups), total,
                                            len(widths))
    # An output in the image's output region goes to the door's separate store (audit A6: in one storage with the
    # host words the returned view kept them alive, and was a slice copy with R3 'mapped' off); the arena then holds
    # the host words alone (one word past the Int32 bound stays one word: the member refuses first).
    var region_store = PythonObject(None)
    if arena_words > 0 and prep_onehot_in_region(n, total, held.plan.route.flags):
        arena_words -= n * total
        try:
            region_store = xprep_storage(n * total, run)
        except error:
            # THE SAFETY RULES 4 (wave 7 round 3, R3-PREP): a loose state (`_run` frees it) is freed here when the
            # allocation before `_run` raises.
            if held.loose:
                var free_call = MemberCall(held.plan.route, held.state)
                member_free(held.plan, free_call)
            raise error^
    var ran = _run(held, words^, MEMBER_OP_TRANSFORM, x, arena_words, codes, run, region_store, total)
    if handle_text == "warn" or (dropping and (handle_text == "ignore" or handle_text == "infrequent_if_exist")):
        # The door's PACK of the unknown counts the program wrote (its `_unknown_columns`), from the same arena.
        var counts = _F32P(unsafe_from_address=Int(py=ran[0][1])) + ran[2]
        var bad = List[Int]()
        for j in range(d):  # driver-loop: over the per-column unknown flags (feature metadata)
            if counts[j] > 0:
                bad.append(j)
        if len(bad) > 0:
            var where = String("encoded as the infrequent category") if handle_text != "ignore" else String(
                "encoded as all zeros")
            # TOMBSTONE: P1_ONEHOT_WARN_IN_NATIVE (removed: warnings.warn through Python inside the native transform; filters and any showwarning hook ran in the operation) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
            # Restore: experiments/removed/P1_ONEHOT_WARN_IN_NATIVE.patch.
            # Delivered by the native warning path (bindings/classical_warnings
            # .mojo: the filters read natively, only the standard display
            # hooks admitted, a custom showwarning refused), attributed to the
            # caller of the public method.
            classical_warning("Found unknown categories in columns " + _list_text(bad)
                              + " during transform. These unknown categories will be " + where + ".",
                              native_loaded_module("builtins").UserWarning, run, _onehot_caller_location(),
                              "UserWarning")
    _ = record
    if n * total == 0:
        return _empty(n, total, run)
    if region_store is not None:
        return xprep_take(region_store[0], 0, n, total, run["output_context"])
    return xprep_take(ran[0][0], ran[1], n, total, run["output_context"])


def _onehot_inverse(model: PythonObject, fields: PythonObject, x: _BinarizerX, run: PythonObject) raises -> PythonObject:
    """The encode door's `_onehot_inverse` reads, in its order, then the member's INVERSE_TRANSFORM."""
    var record = _category_record(model, fields["categories_"], run)
    var grouping = fields["_grouping"]
    var grouped = grouping is not None
    var groups = List[List[Int]]()
    var sizes = _record_sizes(record)
    if grouped:
        groups = encode_group_lists(grouping)
        sizes = cat_grouped_sizes(sizes, groups)
    var drops = _onehot_drops(fields)
    var widths = onehot_widths(sizes, drops)
    var n = x.rows
    var cols = x.cols
    var d = len(widths)
    var total = onehot_total(widths)
    if cols != total:
        raise Error("mojolearn: X has " + String(cols) + " columns, expected " + String(total))
    var entries = scaler_entries(model, fields["numeric_mode_"], run)
    # an all-zero block is unknown (NaN) under 'ignore', and under
    # 'infrequent_if_exist' / 'warn' for a column with no infrequent
    # category; anywhere else it cannot be inverted
    var handle = fields["handle_unknown"]
    var handle_text = String(handle) if _is_str(handle) else String("")
    var infrequent = fields["_infrequent"]
    var flags = List[Float64](capacity=d)
    for j in range(d):  # driver-loop: over the per-column strictness flags
        var flag = (handle_text != "error" and handle_text != "ignore" and infrequent is not None
                    and infrequent[j] is not None)
        flags.append(1.0 if flag else 0.0)
    if n == 0:
        return _empty(n, d, run)
    var block_words = Int(py=record[6])  # read before the hold (R3-PREP, THE SAFETY RULES 4)
    var held = _hold(model, PREP_KIND_ONEHOT, record, entries, run)
    var words = _head(held.plan, PREP_KIND_ONEHOT)
    words[4] = Float64(_onehot_code(handle_text))
    _put_groups(words, grouped, groups)
    for j in range(len(drops)):  # driver-loop: over the per-column drop indices (feature metadata)
        words.append(Float64(drops[j]))
    for j in range(d):  # driver-loop: over the per-column infrequent flags (feature metadata)
        words.append(flags[j])
    var arena_words = prep_onehot_inverse_dst_words(n, d, total, block_words, grouped,
                                                    prep_enc_table_words(groups, True))
    var ran = _run(held, words^, MEMBER_OP_INVERSE_TRANSFORM, x, arena_words, 0, run, PythonObject(None), 0)
    _ = record
    _ = entries
    return xprep_take(ran[0][0], ran[1], n, d, run["output_context"])


# ---------------------------------------------------------------- the public operations
def encoder_public_transform(model: PythonObject, kind: Int, values: PythonObject, run: PythonObject) raises -> PythonObject:
    """transform of the public OrdinalEncoder (`kind` PREP_KIND_ORDINAL) or OneHotEncoder `model` over the door's
    admitted X record `values` (the door checked the model is fitted): the door's `_transform` width check, then
    its per-call reads, in its words and order."""
    var fields = py_fields(model)
    var x = prep_record_x(values)
    _check_width(model, x.cols)
    var entries = scaler_entries(model, fields["numeric_mode_"], run)
    var output = PythonObject(None)
    if kind == PREP_KIND_ORDINAL:
        output = _ordinal_transform(model, fields, x, entries, run, Optional[_EncHeld](None), 0)
    else:
        output = _onehot_transform(model, fields, x, entries, run, Optional[_EncHeld](None), 0)
    _ = x^
    _ = entries
    return output


def encoder_public_inverse(model: PythonObject, kind: Int, values: PythonObject, run: PythonObject) raises -> PythonObject:
    """inverse_transform of the public OrdinalEncoder / OneHotEncoder `model` over the door's admitted X record
    `values` (the door checked the model is fitted)."""
    var fields = py_fields(model)
    var x = prep_record_x(values)
    var output = PythonObject(None)
    if kind == PREP_KIND_ORDINAL:
        output = _ordinal_inverse(model, fields, x, run)
    else:
        output = _onehot_inverse(model, fields, x, run)
    _ = x^
    return output


def _num_text(value: PythonObject) raises -> String:
    # A number in an f-string (format(value, "")). Lane pyout-w5-L6: moved unchanged from the encode door.
    return String(py_call(native_loaded_module("builtins").format, value, ""))


def _fit_refusal(kind: Int, text: String, fields: PythonObject) raises -> Error:
    """The member's fit refusal in the door's words: a code clash prints its numbers with Python's format of the
    parameter (the door's `_num_text`; the member prints the Float64 word), every other refusal as it is."""
    if kind != PREP_KIND_ORDINAL:
        return Error(text)
    if text.startswith(_CLASH_UNKNOWN):
        return Error(_CLASH_UNKNOWN + _num_text(fields["unknown_value"])
                     + " is one of the values already used for encoding the seen categories.")
    if text.startswith(_CLASH_MISSING):
        var cut = text.find(_CLASH_MISSING_TAIL)
        if cut >= 0:
            return Error(_CLASH_MISSING + _num_text(fields["encoded_missing_value"]) + String(text[byte=cut:]))
    return Error(text)


def encoder_public_fit(model: PythonObject, kind: Int, values: PythonObject, entries: PythonObject,
    run: PythonObject, project: Bool) raises -> PythonObject:
    """fit (`project` False: returns `model`) or fit_transform (returns the encoded training rows) of the public
    OrdinalEncoder / OneHotEncoder `model` over the door's admitted X record `values`, on the door's image selection
    `entries` (the process's default mode) and route context `run`."""
    var fields = py_fields(model)
    var mode = run["backend_fields"]["_DEFAULT_MODE"]
    # UNPACK: the door's `_ordinal_fit` / `_onehot_fit` reads and checks, in its order and words.
    var plan = _fit_plan(model, fields, kind, entries, run)
    var x = prep_record_x(values)
    var tail = PREP_ENC_TAIL_ORDINAL if kind == PREP_KIND_ORDINAL else PREP_ENC_TAIL_ONEHOT
    # The C08 fit_transform (the image's word [2], categories 'auto'): the door's `capture`.
    var capture = project and plan.params[2] != 0.0 and plan.params[tail + 4] < 0.0
    var call = member_new(plan)
    var fit_arena = PythonObject(None)
    try:
        if capture:
            # The door's fit arena: the C08 program runs there and leaves its (n, d) codes for the transform.
            var words = prep_cat_codes_fit_words(x.rows, x.cols, plan.params[3] != 0.0, plan.route.flags)
            fit_arena = xprep_storage(max(words, 1), run)
            call.dst = MemberMatrix(Int(py=fit_arena[1]), 1, max(words, 1))
            call.flags |= MEMBER_DST_ARENA
        # RUN
        prep_stateless_member_call(plan, call, MEMBER_OP_FIT, x.x, x.row_index, x.record[1], run)
    except error:
        var refusal = _fit_refusal(kind, String(error), fields)
        # A refusal after the categories were kept (the state unfitted, PREP_EXPORT_REFUSED): the door had written
        # categories_, the record, `_missing` and the grouping before it raised; write them, then raise.
        var kept_d = -1
        var kept_kmax = 0
        try:
            var probe = MemberCall(plan.route, call.state)
            var scalars = prep_block_export(plan, probe, MEMBER_BLOCK_SCALARS, PREP_EXPORT_REFUSED)
            var sw = _F64P(unsafe_from_address=scalars.data)
            kept_d = Int(sw[0])
            kept_kmax = Int(sw[1])
        except:
            kept_d = -1  # refused before anything was kept: the door had written nothing
        if kept_d >= 0:
            try:
                var pack_call = MemberCall(plan.route, call.state)
                encode_member_fields(model, fields, run, plan, pack_call, kept_d, kept_kmax, PythonObject(None), True)
            except pack_error:
                member_free(plan, call)
                raise pack_error^
        member_free(plan, call)
        raise refusal^
    var state = call.state
    var codes = 0
    # PACK, in the door's order: the categories, the record (holding the owner), the grouping, the drops, then
    # numeric_mode_ and n_features_in_. Without the owner type the state is this call's: freed here.
    var owner = PythonObject(None)
    if member_held_type_ready():
        var hold_words: List[Float64] = [Float64(x.cols)]
        owner = member_held_scalars_keep(model, entries, run, entries, plan, state, hold_words^)
    var output = model
    try:
        if capture:
            # (inside the try, wave 7 round 3, R3-PREP: a raise here frees an unkept state; THE SAFETY RULES 4)
            codes = Int(py=fit_arena[1]) + 4 * Int(call.value)
        var pack_call = MemberCall(plan.route, state)
        var scalars = prep_block_export(plan, pack_call, MEMBER_BLOCK_SCALARS)
        var sw = _F64P(unsafe_from_address=scalars.data)
        encode_member_fields(model, fields, run, plan, pack_call, Int(sw[0]), Int(sw[1]), owner, False)
        py_setitem(fields, "numeric_mode_", mode)
        py_setitem(fields, "n_features_in_", x.cols)
        if project:
            # The door's fit_transform: its `_transform` of the same X record (the width check, the per-call reads)
            # on the state just made (no hold lookup); the C08 route reads the fit's codes.
            var held = Optional[_EncHeld](_EncHeld(plan.copy(), state, owner, False))
            _check_width(model, x.cols)
            if kind == PREP_KIND_ORDINAL:
                output = _ordinal_transform(model, fields, x, entries, run, held^, codes)
            else:
                output = _onehot_transform(model, fields, x, entries, run, held^, codes)
    finally:
        if owner is None:
            member_free(plan, call)
    _ = fit_arena  # the C08 codes the transform read live past it
    _ = x^
    return output
