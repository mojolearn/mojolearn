# SPDX-License-Identifier: Apache-2.0
"""lane w1371 (2026-12-31): core/fn_entry_kit.mojo is frozen (its note FROZEN). Every typed function entry imports it, so
a line of code added to it rebuilds nearly every function unit. A static pin over the tree: a new top-level name, a new
method of its structs or a new import fails here first, with where the addition belongs (a leaf beside the kit, imported
by the entries that use it). An edit inside an existing body (a repair) does not fail: it is owed once, knowingly.
Reads source text only.

    python3 -m pytest -q tools/tests/test_fn_entry_kit_frozen.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "src" / "core" / "fn_entry_kit.mojo"
WHERE = ("core/fn_entry_kit.mojo is frozen: put it in a leaf beside the kit (core/fn_result_<topic>.mojo, "
         "core/fn_array_<topic>.mojo) that the entries using it import")

NAMES = {
    "FN_F32", "FN_F64", "FN_I32", "FN_I64", "FN_U8", "FN_TEXT", "FN_U32", "FN_C64", "FN_C128", "FN_SHAPE_WORDS",
    "FN_FIELD_MAX_BYTES", "FnF32Ptr", "FnF64Ptr", "FnIntPtr", "fn_ints", "fn_floats", "FnArray", "fn_array",
    "fn_item_bytes", "fn_cast_kind", "fn_is_integer", "FnF32", "fn_as_f32", "fn_strided_f32", "fn_numbers", "fn_lent",
    "fn_copy_words", "fn_table_call", "fn_text", "FnResult", "fn_field_dims", "fn_result_alloc", "fn_result_widen_f64",
    "_widened", "fn_own_addresses", "fn_shape_text", "field_bytes", "field_f64", "field_i64", "field_vector",
    "field_matrix", "field_text", "fields_mint",
}
METHODS = {
    "FnArray": {"__init__", "given", "rank", "count"},
    "FnF32": {"__init__"},
    "FnResult": {"__init__", "__deinit__", "drop_last", "notice", "named", "alloc", "alloc_ints", "widen", "mint"},
}
IMPORTS = {
    "std.memory", "core.native_descriptor_abi", "core.native_descriptor_call", "core.admitted_input_nd", "core.cast_in",
    "core.member_dtypes", "core.tensor_view", "core.host_parallel", "core.result_store", "core.member_abi",
}


def _lines():
    return KIT.read_text().split("\n")


def test_the_kit_defines_what_it_defined_and_nothing_more():
    found = {m.group(2) for line in _lines() for m in [re.match(r"^(comptime|def|struct|trait) (\w+)", line)] if m}
    assert found - NAMES == set(), "%s: %s" % (WHERE, sorted(found - NAMES))
    # (a name that left is no growth: take it out of NAMES with the change that moved it)
    assert NAMES - found == set(), "no longer defined by the kit (take it out of NAMES): %s" % sorted(NAMES - found)


def test_the_kits_structs_have_the_methods_they_had():
    owner, found = None, {}
    for line in _lines():
        top = re.match(r"^(struct|def|comptime|trait) (\w+)", line)
        if top:
            owner = top.group(2) if top.group(1) == "struct" else None
        method = re.match(r"^    def (\w+)", line)
        if owner and method:
            found.setdefault(owner, set()).add(method.group(1))
    assert set(found) == set(METHODS)
    for struct in sorted(METHODS):
        assert found[struct] - METHODS[struct] == set(), "%s (a free function over %s): %s" % (
            WHERE, struct, sorted(found[struct] - METHODS[struct]))


def test_the_kit_imports_what_it_imported_and_nothing_more():
    found = {m.group(1) for line in _lines() for m in [re.match(r"^\s*from ([\w.]+) import", line)] if m}
    assert found - IMPORTS == set(), "a new import of the kit enters every function unit's closure: %s" % sorted(found - IMPORTS)
