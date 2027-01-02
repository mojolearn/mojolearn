# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of the verify's data reader (core/verify_data.mojo `verify_tables_load`; audit w591a, 2026-12-21).
Verify is started and judged through the exported C functions (`mojolearn_verify_count`, `mojolearn_verify_run` in
capi/mojolearn_core_capi.mojo); this check enters the reader those functions load the tables with, on small files it
writes itself in the format of tools/ops/verify_data.py (stated here by its rule: a header line
`MOJOLEARN-VERIFY-DATA <version> <kind> <name> <schema> <sha256 of the body>`, then entries
`<tag> <size>\\n<bytes>\\n`),
so no packaged table is needed and none is changed.

Each failure is an explicit refusal in words, each with its fault arm (tools/identity_lanes/native_faults.checks):
  test_a_good_pair_loads           an index and its one table load; the index's sha256 is recorded; the seal of that
                                   sha256 reads as sealed, "unsealed" as development tables
  test_a_missing_table             the table's file is absent: refused naming the file
                                   (core/sabotage/verify_data_missing_table.patch: a table that cannot be read skipped)
  test_a_corrupted_table           one byte of the body flipped, the header's checksum left: refused as altered
                                   (core/sabotage/verify_data_body_sha.patch: the body's sha256 not compared)
  test_an_incompatible_table       another format version, and another schema: refused naming both
                                   (core/sabotage/verify_data_version.patch, core/sabotage/verify_data_schema.patch)
  test_a_substituted_table         unit beta's table under alpha's name: refused naming both units; a well-formed table
                                   the index does not list: refused (core/sabotage/verify_data_unit_name.patch,
                                   core/sabotage/verify_data_listed_sha.patch)
  test_a_flipped_reference         a lane's expected digest flipped and every checksum recomputed: in development the
                                   load takes it and the lane's expected digest is the flipped one (so its comparison
                                   with the real digest FAILS: core/core_verify.mojo DIFFERS, the tamper flag's rule);
                                   against the release's seal it is refused naming both sha256
                                   (core/sabotage/verify_data_seal.patch: the seal not compared)
  test_a_table_past_ninety_nine    a lane placed in table 100 of an index of one table: refused naming table 100, all four
                                   digits of it (core/sabotage/verify_data_table_digits.patch: two digits read, table 1)
Light fixtures (one lane, a few bytes); the tests run in order, each a few file writes and one load: nothing to split.
"""
from std.testing import TestSuite
from std.os import mkdir
from std.os.path import isdir
from core.sha256 import sha256_hex_text
from core.member_schema_hash import SCHEMA_HASH
from core.verify_lane_decode import VERIFY_LANE_LAYOUT
from core.verify_scratch import verify_scratch_dir
from core.verify_data import VerifyTables, verify_tables_load, VERIFY_UNSEALED
from checks.native_tests.testsuite_cases import require

comptime _MAGIC = "MOJOLEARN-VERIFY-DATA"
comptime _REF = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
comptime _FLIPPED = "1123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
comptime _PLACE = "000000000"  # table 0, number 0 there


def _entry(tag: String, value: String) -> String:
    """One entry of the format: its tag, its byte count, its bytes."""
    return tag + " " + String(value.byte_length()) + "\n" + value + "\n"


def _file(version: String, kind: String, name: String, schema: String, body: String) -> String:
    """A file: the header (with the body's sha256) and the body."""
    return (String(_MAGIC) + " " + version + " " + kind + " " + name + " " + schema + " " + sha256_hex_text(body)
            + "\n" + body)


def _table_body(unit: String, row: String) -> String:
    var b = _entry(String("unit"), unit)
    b += _entry(String("layout"), String(VERIFY_LANE_LAYOUT))
    b += _entry(String("lanes"), String("1"))
    b += _entry(String("reach"), String(""))
    b += _entry(String("pool"), String(""))
    b += _entry(String("row"), String("0\n") + row)
    return b^


def _index_body(table_sha: String, reference: String, place: String) -> String:
    """One lane `alpha.lane` at PLACE (its table in four digits, its number there in five; the one table is `alpha`), its
    reference REFERENCE, one fixture, the table's sha256."""
    var b = _entry(String("schema"), String(SCHEMA_HASH))
    b += _entry(String("layout"), String(VERIFY_LANE_LAYOUT))
    b += _entry(String("lanes"), String("1"))
    b += _entry(String("estimators"), String("1"))
    b += _entry(String("names"), String("alpha.lane"))
    b += _entry(String("tables"), String("alpha"))
    b += _entry(String("library"), String("alpha"))
    b += _entry(String("places"), place)
    b += _entry(String("references"), reference)
    b += _entry(String("families"), String("---"))
    b += _entry(String("owners"), String("-----"))
    b += _entry(String("shared_calls"), String("-----"))
    b += _entry(String("quick"), String("0"))
    b += _entry(String("table_sha"), String("alpha ") + table_sha)
    b += _entry(String("fixture_count"), String("1"))
    # a fixture by tools/ops/verify_data.py `fixture_entry`'s rule: name, rows cols classes, X and y as float32 bit
    # words, the class codes
    b += _entry(String("fixture"), String("tiny\n1 1 2\n3f800000\n00000000\n0"))
    return b^


def _case_dir(which: String) raises -> String:
    var d = verify_scratch_dir() + "/verify-data-check-" + which
    if not isdir(d):
        mkdir(d, 0o700)
    return d^


def _write(path: String, text: String) raises:
    with open(path, "w") as fh:
        fh.write(text)


def _good(which: String, table_text: String, index_reference: String) raises -> String:
    """A case directory holding the index (listing TABLE_TEXT's body sha256) and TABLE_TEXT as alpha's table; the
    index's path."""
    var d = _case_dir(which)
    var body = _table_body(String("alpha"), String("i1;s3:abc."))
    _write(d + "/verify_table_alpha.rows", table_text)
    _write(d + "/verify_index.rows", _file(String("3"), String("index"), String("index"), String(SCHEMA_HASH),
                                           _index_body(sha256_hex_text(body), index_reference, String(_PLACE))))
    return d + "/verify_index.rows"


def _alpha() -> String:
    return _file(String("3"), String("table"), String("alpha"), String(SCHEMA_HASH),
                 _table_body(String("alpha"), String("i1;s3:abc.")))


def _refusal(path: String, seal: String) -> String:
    """The load's refusal words ("" when it loads)."""
    var t = VerifyTables()
    try:
        verify_tables_load(t, path, seal)
    except e:
        return String(e)
    return String("")


def _says(words: String, part: String, what: String) raises:
    require(words.find(part) >= 0, what + ": the refusal does not say '" + part + "' (it says '" + words + "')")


def test_a_good_pair_loads() raises:
    var path = _good(String("good"), _alpha(), String(_REF))
    var t = VerifyTables()
    verify_tables_load(t, path, String(VERIFY_UNSEALED))
    require(t.lanes == 1 and len(t.names) == 1 and t.names[0] == String("alpha.lane"), "the one lane was not read")
    require(not t.sealed, "unsealed tables read as sealed")
    require(t.index_sha.byte_length() == 64, "the index's sha256 was not recorded")
    require(len(t.fixtures) == 1, "the fixture was not read")
    var sealed = VerifyTables()
    verify_tables_load(sealed, path, t.index_sha)
    require(sealed.sealed, "the release's own seal did not read as sealed")


def test_a_missing_table() raises:
    var d = _case_dir(String("missing"))
    _write(d + "/verify_index.rows", _file(String("3"), String("index"), String("index"), String(SCHEMA_HASH),
                                           _index_body(sha256_hex_text(_table_body(String("alpha"),
                                                                                   String("i1;s3:abc."))),
                                                       String(_REF), String(_PLACE))))
    var words = _refusal(d + "/verify_index.rows", String(VERIFY_UNSEALED))
    _says(words, String("verify_table_alpha.rows"), String("a missing table"))
    _says(words, String("could not be read"), String("a missing table"))


def test_a_corrupted_table() raises:
    # the row's text "abc" flipped to "abd", the header (and its checksum) left as written
    var text = _alpha()
    var at = text.find("s3:abc.")
    require(at > 0, "the fixture table holds no row text")
    var flipped = String(text[byte=0:at]) + "s3:abd." + String(text[byte=at + 7 : text.byte_length()])
    var words = _refusal(_good(String("corrupt"), flipped, String(_REF)), String(VERIFY_UNSEALED))
    _says(words, String("was altered or cut short"), String("a corrupted table"))


def test_an_incompatible_table() raises:
    var body = _table_body(String("alpha"), String("i1;s3:abc."))
    var v1 = _file(String("1"), String("table"), String("alpha"), String(SCHEMA_HASH), body)
    var words = _refusal(_good(String("version"), v1, String(_REF)), String(VERIFY_UNSEALED))
    _says(words, String("is of format version 1; this library reads version 3"), String("another format version"))
    var other = _file(String("3"), String("table"), String("alpha"), String("7"), body)
    words = _refusal(_good(String("schema"), other, String(_REF)), String(VERIFY_UNSEALED))
    _says(words, String("was generated for schema 7; this library is of schema " + String(SCHEMA_HASH)),
          String("another schema"))


def test_a_substituted_table() raises:
    # unit beta's table (its header and its body) under alpha's file name
    var beta = _file(String("3"), String("table"), String("beta"), String(SCHEMA_HASH),
                     _table_body(String("beta"), String("i1;s3:abc.")))
    var words = _refusal(_good(String("beta"), beta, String(_REF)), String(VERIFY_UNSEALED))
    _says(words, String("is the table file of beta, not the table file of alpha"), String("another unit's table"))
    # a well-formed alpha table the index does not list (its row differs from the one whose sha256 the index lists)
    var unlisted = _file(String("3"), String("table"), String("alpha"), String(SCHEMA_HASH),
                         _table_body(String("alpha"), String("i2;s3:xyz.")))
    words = _refusal(_good(String("unlisted"), unlisted, String(_REF)), String(VERIFY_UNSEALED))
    _says(words, String("is not the table the index lists"), String("an unlisted table"))


def test_a_flipped_reference() raises:
    var good = _good(String("reference-good"), _alpha(), String(_REF))
    var release = VerifyTables()
    verify_tables_load(release, good, String(VERIFY_UNSEALED))
    var seal = release.index_sha.copy()  # what the release compiled in: the sha256 of the index it ships
    # the expected digest flipped, the index's checksum recomputed (`_file` writes the new body's sha256)
    var flipped = _good(String("reference-flipped"), _alpha(), String(_FLIPPED))
    var t = VerifyTables()
    verify_tables_load(t, flipped, String(VERIFY_UNSEALED))
    # the lane's expected digest as the reader holds it (core/verify_data.mojo `verify_lane_expected` reads these
    # 64 bytes of the index), byte by byte against the flipped and the recorded words
    var want_text = String(_FLIPPED)
    var old_text = String(_REF)
    var want = want_text.as_bytes()  # (both texts named again after the loop: the views read them)
    var old = old_text.as_bytes()
    var same_flipped = True
    var same_old = True
    for i in range(64):  # small-loop(the hex digits of one reference)
        var b = t.index[t.references + i]
        same_flipped = same_flipped and b == want[i]
        same_old = same_old and b == old[i]
    _ = want_text.byte_length()
    _ = old_text.byte_length()
    require(same_flipped, "the development load did not read the flipped reference: the lane would not be compared "
            + "with it")
    require(not same_old, "the flipped reference reads as the recorded one")
    var words = _refusal(flipped, seal)
    _says(words, String("is not the index this release sealed: its sha256 is " + t.index_sha), String("a sealed flip"))
    _says(words, seal, String("a sealed flip"))


def test_a_table_past_ninety_nine() raises:
    # table 0100, number 00000 there: an index of one table holds no table 100
    var d = _case_dir(String("table-digits"))
    _write(d + "/verify_table_alpha.rows", _alpha())
    _write(d + "/verify_index.rows", _file(String("3"), String("index"), String("index"), String(SCHEMA_HASH),
                                           _index_body(sha256_hex_text(_table_body(String("alpha"),
                                                                                   String("i1;s3:abc."))),
                                                       String(_REF), String("010000000"))))
    var words = _refusal(d + "/verify_index.rows", String(VERIFY_UNSEALED))
    _says(words, String("places lane 0 in table 100 of 1"), String("a table past ninety-nine"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
