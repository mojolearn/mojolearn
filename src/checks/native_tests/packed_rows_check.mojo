# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PACKED-ROWS NATIVE CHECK (lane w55-schema-tables, 2026-12-13): the reader of core/packed_rows.mojo on a row
written by hand in the format's own words, and the estimator schema read through it
(core/member_schema_decode.mojo over the rows of core/member_schema_rows.mojo), each so that it can fail:

  cells      every cell kind taken in order from one row (an integer, a flag, a float by its integer and by its bits,
             a text in place and by pool reference, bytes, a counted list) and the record's end mark
  refusals   a row that is cut short, a tag that is not the one asked for, a text or a pool reference that runs
             outside its bytes, a row with another decoder's stamp: refused in words, nothing read outside the row
  the table  every estimator of the table decodes from its packed row; its name and family are the index's; the cache
             finds it by name; one estimator's first parameter is read in depth (its name, its packing, a kind text
             from the pool with the slots filled by the parameter's and the estimator's names)

The tool tests (tools/tests/test_gen_member_schema_packed.py) prove on the generator's side that each row holds its
statements' records, fields, values and order; this check proves the Mojo reader and decoder read them.

Cost: no state but the schema cache's one section, no fit. The table pass decodes each estimator once (a few thousand
cells each, milliseconds for the whole table): one serial pass, since starting workers costs more than the pass.
Independent tests, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.packed_rows import PackedReader, packed_text
from core.member_schema_index import (
    schema_estimator_count, schema_name_at, schema_family_at, schema_kind_at, schema_estimator_at,
)
# lane w622-untangle-hubs: the generated count (the directory's constant this program compiles) beside the readers
from core.member_schema_directory import SCHEMA_DIRECTORY_COUNT as SCHEMA_ESTIMATOR_COUNT
from core.member_schema_cache import schema_estimator_ref, schema_find_cached
from core.member_schema_decode import schema_decode_estimator
from core.member_schema_types import SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT

comptime _ROW: StaticString = "i-12;i1;d4;x3fe0000000000000s3:fitt0;h2:00ffi2;d1;xbff8000000000000."
comptime _POOL: StaticString = "s11:pooled text"


def test_cells_are_taken_in_order() raises:
    var r = PackedReader(packed_text(_ROW, _POOL))
    require(r.next_int() == -12, "the integer cell i-12; is not -12")
    require(r.next_flag(), "the flag cell i1; is not true")
    require(r.next_float() == 4.0, "the float cell d4; is not 4.0")
    require(r.next_float() == 0.5, "the float cell x3fe0000000000000 is not 0.5")
    require(r.next_text() == "fit", "the text cell s3:fit is not 'fit'")
    require(r.next_text() == "pooled text", "the pool reference t0; is not the pool's first text")
    var bytes = r.next_bytes()
    require(len(bytes) == 2 and bytes[0] == 0 and bytes[1] == 255, "the bytes cell h2:00ff is not 0, 255")
    var numbers = r.next_floats()
    require(len(numbers) == 2 and numbers[0] == 1.0 and numbers[1] == -1.5, "the counted floats are not 1.0, -1.5")
    require(r.at_end(), "the record's end mark is not next")
    r.skip_end()


def _int_refused(row: StaticString) -> Bool:
    var r = PackedReader(packed_text(row, _POOL))
    try:
        _ = r.next_int()
    except:
        return True
    return False


def _text_refused(row: StaticString) -> Bool:
    var r = PackedReader(packed_text(row, _POOL))
    try:
        _ = r.next_text()
    except:
        return True
    return False


def _end_refused(row: StaticString) -> Bool:
    var r = PackedReader(packed_text(row, _POOL))
    try:
        _ = r.at_end()
    except:
        return True
    return False


def test_malformed_rows_are_refused() raises:
    require(_int_refused("i12"), "an integer with no end mark was read")
    require(_int_refused("i;"), "an integer with no digit was read")
    require(_int_refused("s3:fit"), "a text cell was read as an integer")
    require(_int_refused(""), "an empty row gave an integer")
    require(_text_refused("s9:short"), "a text past the end of its row was read")
    require(_text_refused("t99;"), "a pool reference outside the pool was read")
    require(_text_refused("i4;"), "an integer cell was read as a text")
    require(_end_refused(""), "a row with no end mark was read as ended")
    require(not _int_refused("i-7;"), "a well-formed integer was refused")
    require(not _text_refused("t0;"), "a well-formed pool reference was refused")


def test_a_row_of_another_decoder_is_refused() raises:
    # stamp 1, then a record the decoder would otherwise take: SchemaEstimator("x", 0, 0, 0) and its end mark
    var refused = False
    try:
        _ = schema_decode_estimator(packed_text("i1;s1:xi0;i0;i0;.", _POOL))
    except:
        refused = True
    require(refused, "a row with another decoder's stamp was decoded")


def test_every_estimator_decodes_from_its_row() raises:
    require(SCHEMA_ESTIMATOR_COUNT > 0, "the schema table is empty")
    require(schema_estimator_count() == SCHEMA_ESTIMATOR_COUNT, "the directory's count is not the generated count")
    for i in range(SCHEMA_ESTIMATOR_COUNT):  # small-loop(the table's estimators, once per check run: module note)
        var e = schema_estimator_at(i)
        var name = schema_name_at(i)
        require(e.name == name, "estimator " + String(i) + " decodes as '" + e.name + "', the index names '" + name + "'")
        require(e.family == schema_family_at(i), name + ": the decoded family is not the index's")
        require(e.kind == schema_kind_at(i), name + ": the decoded kind is not the index's")
        require(schema_find_cached(name) == i, name + ": the cache does not find it at its index")
    require(schema_name_at(-1) == "" and schema_name_at(SCHEMA_ESTIMATOR_COUNT) == "",
            "a name outside the table is not empty")
    require(schema_family_at(SCHEMA_ESTIMATOR_COUNT) == -1 and schema_kind_at(-1) == -1,
            "a family or a kind outside the table is not -1")


def test_one_estimator_in_depth() raises:
    var at = schema_find_cached(String("IVFPQIndex"))
    require(at >= 0, "the table has no IVFPQIndex")
    var e = schema_estimator_ref(at)
    require(len(e[].params) > 0 and e[].params[0].name == "n_lists", "IVFPQIndex's first parameter is not n_lists")
    require(e[].params[0].required, "n_lists is not required")
    # n_lists is an int parameter: an int is accepted (its kind text is "", src/core/schema/ann.json since the table
    # was written), and a float is refused with the pooled "{@E}: {@P} must be an int" text, the one read in depth.
    # (w60-packed-rows: this test read kind_texts[0], the INT slot, and so asserted a refusal for the accepted kind.)
    require(e[].params[0].kind_texts[SCHEMA_VALUE_INT].byte_length() == 0, "n_lists refuses an int: "
            + e[].params[0].kind_texts[SCHEMA_VALUE_INT])
    var text = e[].params[0].kind_texts[SCHEMA_VALUE_FLOAT].copy()
    require(text.byte_length() > 0, "n_lists has no kind text for a float")
    require(not ("{@" in text), "a kind text kept a slot: " + text)
    require("IVFPQIndex" in text and "n_lists" in text, "the kind text's slots are not the estimator's and the "
            + "parameter's names: " + text)
    var fits = False
    for m in range(len(e[].methods)):  # small-loop(the estimator's methods)
        if e[].methods[m].name == "fit":
            fits = True
    require(fits, "IVFPQIndex has no fit method")
    # the kept estimator is the one a second read gives (built once per binary)
    require(Int(schema_estimator_ref(at)) == Int(e), "a second read built the estimator again")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
