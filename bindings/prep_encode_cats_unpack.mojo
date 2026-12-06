# SPDX-License-Identifier: Apache-2.0
"""The category encoders' UNPACK helpers (lane pyout-w5-L6): moved unchanged from the encode door
(bindings/prep_encode_native_door.mojo, which imports them back) so that the Prep member's admission leaf
(providers/python/member_prep_route_unpack.mojo: OrdinalEncoder / OneHotEncoder admission and import) and the
public adapters the door calls import them without a module cycle. A leaf: it imports no preprocessing door and
no member boundary.

  * the parameter checks and words: `_check_infrequent_params` (with `_integral`, `_is_bool`, `_cmp`),
    `encode_min_frequency`, `encode_given_words`, `encode_drop_word`, `encode_drop_given` / `EncodeDropGiven`;
  * the image switches read once per fit: `_fast_unique`, `_cls2_cat`, `_c08_route`;
  * the fitted category record (`_category_record`: built once per fitted `categories_`, kept in the
    prepared-owner registry keyed weakly by the model; `_category_build`, `_category_same`, `_category_freeze`,
    `_cat_values`) and the small converters it and its callers use (`_floats`, `_to_floats`, `_index_list`,
    `_str_text`);
  * (lane pyout-w5-L6, wave 5b) THE CATEGORY RECORD HOLD of the public encoder adapter (`encode_record_owner`,
    `encode_record_kept`, `encode_record_hold`), and the door's per-call readers it shares with the adapter
    (`encode_group_lists`, `_record_sizes`, `_check_width`, `_list_text`).

SERIAL BY NATURE: one public operation's UNPACK (Python objects into typed words); no loop over data.
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_get, py_type, py_setattr, py_fields
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.native_prepared_owner_unpack import prepared_get, prepared_put
from bindings.classical_arrays_door import classical_typed
from bindings.scaler_door_unpack import _ptr, _input
from bindings.prep_stateless_words_unpack import _int_like, _repr
from bindings.prep_entry_cache_unpack import prep_entry_word
from bindings.prep_encode_words_unpack import _user_values, _f32, _is_nan_value, _real_like, _float, _truth, _is_str
from core.prep_encode_cats_run import CAT_MF_NONE, CAT_MF_COUNT, CAT_MF_FRACTION
from core.member_abi import MemberPlan
from core.prep_encode_onehot_run import OH_DROP_NONE, OH_DROP_FIRST, OH_DROP_IF_BINARY


def _floats(values: List[Float64], context: PythonObject) raises -> PythonObject:
    var out = classical_typed(Python.tuple(max(len(values), 1)), "<f4", context["output_context"])
    var dest = _ptr(out)
    _ = out  # keep the Python object alive through the native call above
    for i in range(len(values)):  # driver-loop: over a program's parameter words
        dest[i] = Float32(values[i])
        _ = out  # keep the Python object alive through the native call above
    return out


def _str_text(value: PythonObject) raises -> String:
    return String(py_call(builtin_types()[].t_str, value))


def _index_list(value: PythonObject) raises -> List[Int]:
    # A fitted list of Python ints (`_keep`, `_indicator`).
    var b = builtin_types()
    var items = py_call(b[].t_list, value)
    var out = List[Int]()
    for i in range(len(items)):  # driver-loop: over fitted column indices (feature metadata)
        out.append(Int(py=py_call(b[].t_int, items[i])))
    return out^


def _list_text(values: List[Int]) -> String:
    # A Python list's str of ints. Lane pyout-w5-L6: moved unchanged from the encode door.
    var text = String("[")
    for i in range(len(values)):  # driver-loop: over reported row or column indices
        text += (", " if i > 0 else "") + String(values[i])
    return text + "]"


def _check_width(model: PythonObject, d: Int) raises:
    # `_check_width`. Lane pyout-w5-L6: moved from the encode door (imported back), its `_name(model)` written out
    # (the stateless door's `String(py_type(model).__name__)`).
    var fitted = py_fields(model)["n_features_in_"]
    if py_type(fitted) is not builtin_types()[].t_int or Int(py=fitted) != d:
        raise Error("mojolearn: X has " + String(d) + " features, " + String(py_type(model).__name__)
                    + " was fitted with " + _str_text(fitted))


def _to_floats(values: List[Int]) -> List[Float64]:
    var out = List[Float64]()
    for i in range(len(values)):  # driver-loop: over parameter words
        out.append(Float64(values[i]))
    return out^


# ---------------------------------------------------------------- categories
def _fast_unique(mode: PythonObject, entries: PythonObject) raises -> Bool:
    # `_fast_on("UNIQUE", mode)`: the FAST binding exports x_prep_fast_unique.
    return String(mode) == "fast" and py_get(entries, "x_prep_fast_unique") is not None


def _cls2_cat(mode: PythonObject, entries: PythonObject) raises -> Int:
    # `_cls2_cat`: bit 1 PACK, bit 2 PRESENT on the FAST binding built with them.
    if String(mode) != "fast":
        return 0
    return prep_entry_word(entries, "x_prep_cls2_cat")  # read once per binding


def _c08_route(mode: PythonObject, entries: PythonObject, bit: Int) raises -> Bool:
    # `_c08_route`: the IDENTICAL binding's x_prep_c08_routes bit.
    if String(mode) != "identical":
        return False
    return (prep_entry_word(entries, "x_prep_c08_routes") & bit) != 0  # read once per binding


def _cat_values(cats: PythonObject, context: PythonObject) raises -> List[Float32]:
    # A fitted category Array's float32 words.
    var out = List[Float32]()
    var count = Int(py=cats.size)
    if count == 0:
        return out^
    var flat = _input(cats, 1, False, context)
    var source = _ptr(flat)
    _ = flat  # keep the Python object alive through the native call above
    for i in range(count):  # driver-loop: over one column's fitted categories
        out.append(source[i])
        _ = flat  # keep the Python object alive through the native call above
    return out^


# ---------------------------------------------------------------- fitted category record
# The fitted category state a transform, inverse_transform or infrequent
# step reads (the (d, kmax) float32 category block, kmax, the per-column
# sizes and their float32 words) used to be rebuilt and re-admitted on every
# call: per column a full `_input` admission of the category Array (about
# 40-60 CPython calls each, ~700-900 per 16-column transform). It is built
# once per fitted `categories_` and kept in the prepared-owner registry
# (bindings/native_prepared_owner.mojo) keyed weakly by the model, outside
# its `__dict__` (perf2-prep). The record is valid while `categories_` is the
# same object holding the same column objects (identity compares, no Python
# protocol runs); a refit, set_params + fit, a reassignment or an item
# replacement misses and rebuilds. In-place writes (hazard class A, p3-prep):
# the record is only kept when every column is an exact mojolearn Array, and
# those Arrays are made read-only at fit and when the record is taken
# (`_category_freeze`), so `enc.categories_[0][1] = 9.0` through the public
# NumPy view raises NumPy's read-only error instead of silently diverging
# from the record. A column that cannot be frozen (a NumPy array or a list
# assigned by the user) keeps no record: the block is rebuilt per call. A
# copied or unpickled model has no record and builds one on first use
# (pickle keeps the read-only flag). Same float32 words as before.
comptime _CAT_SLOT = "prep_encode_category_block_v1"


def _category_freeze(categories: PythonObject, context: PythonObject) raises -> Bool:
    """Marks every fitted category column read-only; False (nothing kept)
    when a column is not an exact mojolearn Array (its writes cannot be
    refused, so no copy of it may be served later)."""
    var b = builtin_types()
    var kind = py_type(categories)
    if kind is not b[].t_list and kind is not b[].t_tuple:
        return False
    var d = len(categories)
    for j in range(d):  # driver-loop: type check of the per-column category arrays
        if py_type(categories[j]) is not context["array_class"]:
            return False
    for j in range(d):  # driver-loop: freezes the per-column category arrays
        py_setattr(categories[j], "_readonly", PythonObject(True))
    return True


def _category_build(categories: PythonObject, context: PythonObject) raises -> PythonObject:
    """(categories, column objects, block, kmax, sizes, size words, block
    words): `_category_block`'s block and `_sizes` built once."""
    var b = builtin_types()
    var d = len(categories)
    var items = Python.list()
    var sizes = List[Int]()
    var kmax = 0
    for j in range(d):  # driver-loop: over the per-column category arrays
        var cats = categories[j]
        _ = py_call(items.append, cats)
        var k = Int(py=cats.size)
        sizes.append(k)
        kmax = max(kmax, k)
    var words = max(d * kmax, 1)
    var block = classical_typed(Python.tuple(words), "<f4", context["output_context"])
    var dest = _ptr(block)
    _ = block  # keep the Python object alive through the native call above
    for j in range(d):  # driver-loop: over the per-column category arrays
        var cats = _cat_values(items[j], context)
        for i in range(len(cats)):  # driver-loop: over one column's categories
            dest[j * kmax + i] = cats[i]
            _ = block  # keep the Python object alive through the native call above
    var size_list = Python.list()
    for j in range(d):  # driver-loop: over the per-column category counts
        _ = py_call(size_list.append, PythonObject(sizes[j]))
    return Python.tuple(categories, py_call(b[].t_tuple, items), block, kmax, py_call(b[].t_tuple, size_list),
                        _floats(_to_floats(sizes), context), words)


def _category_same(record: PythonObject, categories: PythonObject) raises -> Bool:
    if record is None or record[0] is not categories:
        return False
    var held = record[1]
    var d = len(held)
    if len(categories) != d:
        return False
    for j in range(d):  # driver-loop: identity compare of the per-column category arrays
        if categories[j] is not held[j]:
            return False
    return True


def _category_record(owner: PythonObject, categories: PythonObject, context: PythonObject) raises -> PythonObject:
    """The category record of `categories` (the fitted `categories_` of
    `owner`); without an owner (a fit's fresh lists) it is built for this
    call only."""
    if owner is None:
        return _category_build(categories, context)
    var mods = NativeModules()
    var record = prepared_get(mods, _CAT_SLOT, owner)
    if _category_same(record, categories):
        return record
    record = _category_build(categories, context)
    if _category_freeze(categories, context):
        prepared_put(mods, _CAT_SLOT, owner, record)
    else:
        prepared_put(mods, _CAT_SLOT, owner, PythonObject(None))
    return record


# ---------------------------------------------------------------- THE CATEGORY RECORD HOLD (lane pyout-w5-L6)
# The public OrdinalEncoder / OneHotEncoder adapter (bindings/prep_encoder_public_door.mojo) holds its fitted
# member state in the category record above (orchestrator decision, wave 5b, form (b)): the record stays the
# validity test the encode door's transform made on every call (`_category_record`: `categories_` and each column
# the same objects, every column a frozen mojolearn Array; the record pins them, so its identity compares cannot
# match a freed object, and a `categories_` or column the user assigns misses as the door's did), and its eighth
# word is the held member owner (bindings/member_held_owner_unpack.mojo `MemberHeldOwner`: the state's handle, whose
# generation the member checks on every call, and the plan it was made with). A record without an eighth word (a
# meta caller's PACK, a rebuilt record) holds nothing. A record that is not kept (a column that cannot be frozen)
# holds nothing either: the door rebuilt it per call, and the adapter imports per call then (its rule).
def _record_sizes(record: PythonObject) raises -> List[Int]:
    # `_sizes` from a category record (exact ints, no attribute reads). Lane pyout-w5-L6: moved unchanged from the
    # encode door (imported back).
    var held = record[4]
    var out = List[Int]()
    for j in range(len(held)):  # driver-loop: over the per-column category counts
        out.append(Int(py=held[j]))
    return out^


def encode_record_owner(record: PythonObject) raises -> PythonObject:
    """The held member owner `record` keeps (its eighth word), None without one."""
    if len(record) < 8:
        return PythonObject(None)
    return record[7]


def encode_held_plan_head(mut held: MemberPlan, fixed: Int) -> MemberPlan:
    """A transform's copy of a held encoder owner's plan (OrdinalEncoder, OneHotEncoder, TargetEncoder; lane
    loop-prep) with only the kind's first `fixed` words, the words a transform reads: the fit's plan the owner keeps
    also carries the fit's given category lists (and drop entries), which no transform reads and which a full copy
    paid per call (O(given categories) words; the encode door made no such copy). The held words are taken out for
    the copy and put back (one swap each way, no allocation): the caller holds the GIL, and no other reader of the
    owner's plan runs without it (each RUN reads its own copy)."""
    var words = List[Float64]()
    swap(words, held.params)
    var plan = held.copy()
    swap(words, held.params)
    var head = List[Float64](capacity=fixed)
    for i in range(min(fixed, len(held.params))):  # small-loop(params: the kind's fixed words)
        head.append(held.params[i])
    plan.params = head^
    return plan^


def encode_record_kept(owner: PythonObject, record: PythonObject) raises -> Bool:
    """True when `record` is the category record kept for the model `owner` (one registry read)."""
    var mods = NativeModules()
    return prepared_get(mods, _CAT_SLOT, owner) is record


def encode_record_hold(owner: PythonObject, record: PythonObject, held: PythonObject) raises:
    """Keep the member owner `held` in the model `owner`'s kept category record `record` (its words unchanged, the
    eighth word `held`; one registry write, replacing, and so releasing, the record's earlier owner)."""
    var mods = NativeModules()
    prepared_put(mods, _CAT_SLOT, owner, Python.tuple(record[0], record[1], record[2], record[3], record[4], record[5],
                                                      record[6], held))


def encode_group_lists(grouping: PythonObject) raises -> List[List[Int]]:
    # The fitted `_grouping` as native lists: column j's grouped code of each category, empty for a column that is
    # not grouped (None). Lane pyout-w5-L6: the encode door's `_group_lists`, moved unchanged.
    var groups = List[List[Int]]()
    for j in range(len(grouping)):  # driver-loop: over the per-column grouping lists (feature metadata)
        if grouping[j] is None:
            groups.append(List[Int]())
        else:
            groups.append(_index_list(grouping[j]))
    return groups^


# ---------------------------------------------------------------- the given lists and drops
def encode_given_words(values: PythonObject, context: PythonObject) raises -> List[Float32]:
    """UNPACK of one user category (or drop) list: its values as float32
    words (`_user_values`, then float(v) rounded to float32). The door per
    fit and the Prep member's admission once (lane mf-enc6)."""
    var raw = _user_values(values, context)
    var words = List[Float32](capacity=len(raw))
    for i in range(len(raw)):  # driver-loop: over one user category list
        words.append(_f32(raw[i]))
    return words^


def encode_min_frequency(min_frequency: PythonObject, context: PythonObject) raises -> Tuple[Int, Float64]:
    """UNPACK of a checked `min_frequency` (`_check_infrequent_params`) as
    its (CAT_MF_*, value) words for `cat_infrequent_threshold`."""
    if min_frequency is None:
        return (Int(CAT_MF_NONE), Float64(0.0))
    if _integral(min_frequency, context):
        return (Int(CAT_MF_COUNT), Float64(Int(py=py_call(builtin_types()[].t_int, min_frequency))))
    return (Int(CAT_MF_FRACTION), _float(min_frequency))


struct EncodeDropGiven(Movable):
    """UNPACK of a `drop` given per column (`_set_drop_idx` reads it): per
    value a Python float NaN flag (`_is_nan_value`), else its float32 word
    (`_f32`), and its str() text for the refusal."""
    var nan: List[Bool]
    var values: List[Float32]
    var texts: List[String]

    def __init__(out self):
        self.nan = List[Bool]()
        self.values = List[Float32]()
        self.texts = List[String]()


def encode_drop_given(drop: PythonObject, context: PythonObject) raises -> EncodeDropGiven:
    var given = EncodeDropGiven()
    var vals = _user_values(drop, context)
    for j in range(len(vals)):  # driver-loop: over the per-column drop arguments
        var v = vals[j]
        var is_nan = _is_nan_value(v)
        given.nan.append(is_nan)
        given.values.append(Float32(0.0) if is_nan else _f32(v))
        given.texts.append(_str_text(v))
    return given^


def encode_drop_word(drop: PythonObject) raises -> Int:
    """OneHotEncoder `drop` as its word (OH_DROP_*); -1 for one category per
    column (served by `_set_drop_idx`)."""
    if drop is None:
        return OH_DROP_NONE
    if _is_str(drop):
        var text = String(drop)
        if text == "first":
            return OH_DROP_FIRST
        if text == "if_binary":
            return OH_DROP_IF_BINARY
    return -1


# ---------------------------------------------------------------- infrequent categories
def _integral(value: PythonObject, context: PythonObject) raises -> Bool:
    # numbers.Integral: Python ints (bool included), NumPy integers.
    return _int_like(value, context)


def _is_bool(value: PythonObject) raises -> Bool:
    var b = native_loaded_module("builtins")
    return Bool(py=py_call(b.isinstance, value, b.bool))


def _cmp(name: String, a: PythonObject, b: PythonObject) raises -> Bool:
    # A Python comparison (operator.<name>) of two numbers.
    var operator = native_loaded_module("operator")
    return _truth(py_call(py_get(operator.__dict__, PythonObject(name)), a, b))


def _check_infrequent_params(fields: PythonObject, context: PythonObject) raises -> Bool:
    """`_check_infrequent_params`: the reference's constraints; True when
    grouping is on."""
    var mf = fields["min_frequency"]
    var mc = fields["max_categories"]
    if mf is not None:
        var ok = (_integral(mf, context) and not _is_bool(mf) and _cmp("ge", mf, PythonObject(1))) or (
            _real_like(mf, context) and not _integral(mf, context) and _cmp("lt", PythonObject(0), mf) and _cmp("lt", mf, PythonObject(1)))
        if not ok:
            raise Error("mojolearn: min_frequency must be an int >= 1 or a float in (0, 1), got " + _repr(mf))
    if mc is not None and not (_integral(mc, context) and not _is_bool(mc) and _cmp("ge", mc, PythonObject(1))):
        raise Error("mojolearn: max_categories must be an int >= 1, got " + _repr(mc))
    return mc is not None or mf is not None
