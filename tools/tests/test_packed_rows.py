# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the packed-rows writer (tools/ops/packed_rows.py; the reader is src/core/packed_rows.mojo, whose
Python mirror `Reader` these tests read with). Pure functions, no build, no core.

    python3 -m pytest -q tools/tests/test_packed_rows.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import json
import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import packed_rows as pr  # noqa: E402

TYPES = '''
struct Check(Copyable, Movable):
    """A flattened part."""
    var kind_texts: List[String]
    var low: Float64
    var has_low: Bool

    def __init__(out self):
        var local: Int = 0
        self.low = 0.0


struct Value(Copyable, Movable):
    var kind: Int
    var number: Float64


struct Gate(Copyable, Movable):
    var cond: Int
    var check: Check
    var words: List[Int]
    var text: String


struct Param(Copyable, Movable):
    var name: String
    var reads: Int
    var default_value: Value
    var index: Int             # a comment
    var big: Int64
    var spellings: List[String]
    var codes: List[Float64]
    var marks: List[Bool]
    var gates: List[Gate]
    var skipped: List[Unknown]


struct Root(Movable):
    var name: String
    var params: List[Param]
    var fit_flags: Int


def after():
    var not_a_field: Int = 1
'''


def layout():
    return pr.Layout(pr.parse_structs(TYPES), {"Root": "si", "Param": "si", "Gate": "i"}, custom=("Value",),
                     indexed={("Check", "kind_texts")}, specials={"Param": ["@row"]}, owner_from={"Root": "name"})


def _value(packer, arguments):
    if len(arguments) == 1 and arguments[0].endswith("^"):
        numbers = packer.floats[arguments[0][:-1]]
        return pr.cell_int(1) + pr.cells_floats(numbers), ("Value", "numbers", numbers)
    kind, number = packer.int_of(arguments[0]), packer.float_of(arguments[1])
    return pr.cell_int(0) + pr.cell_int(kind) + pr.cell_float(number), ("Value", kind, number)


def _read_value(reader):
    if reader.next_int() == 1:
        return ("Value", "numbers", reader.next_floats())
    return ("Value", reader.next_int(), reader.next_float())


def _row(packer, arguments):
    cells = "".join(packer.pool.text(packer.text_of(a)) for a in arguments[1:])
    packer.add_special(arguments[0], "@row", packer.pool.ref(pr.cell_int(len(arguments) - 1) + cells))


def _read_row(reader):
    entry = reader.next_pooled()
    return [entry.next_text() for _ in range(entry.next_int())]


LINES = '''
    var e = Root("Thing", 3)
    e.fit_flags = FLAG_A
    var p0 = Param("alpha", KIND_NUMBER)
    p0.default_value = Value(KIND_NUMBER, 0.5)
    p0.index = 4
    p0.big = -9007199254740993
    p0.spellings.append("auto")
    p0.spellings.append(String(_T1))
    p0.codes.append(1.0)
    p0.codes.append(nan[DType.float64]())
    p0.codes.append(-inf[DType.float64]())
    p0.marks.append(True)
    row(p0, _T0, "", _T1)
    var p0_g0 = Gate(2)
    p0_g0.check.kind_texts[3] = String(_T0)
    p0_g0.check.low = 1e-05
    p0_g0.check.has_low = True
    p0_g0.words.append(7)
    p0_g0.text = String("a \\"quoted\\" text, with a comma")
    p0.gates.append(p0_g0^)
    e.params.append(p0^)
    var p1 = Param("beta", 0)
    var p1_default: List[Float64] = [1.0, -2.5]
    p1.default_value = Value(p1_default^)
    p1.gates.append(Gate(5))
    p1.gates[0].words.append(9)
    e.params.append(p1^)
'''
TEXTS = {"_T0": "TypeError: a long refusal text", "_T1": "another long text"}
WORDS = {"FLAG_A": 64, "KIND_NUMBER": 2}


def packed():
    pool = pr.Pool()
    packer = pr.StatementPacker(layout(), WORDS, TEXTS.__getitem__, pool, custom={"Value": _value},
                                calls={"row": _row})
    for line in LINES.strip().split("\n"):
        packer.feed(line)
    return packer.record("e"), pool


def test_cells_round_trip():
    values = [0.0, 4.0, -3.0, 0.5, 1e-05, 2.0 ** 60, -0.0, math.inf, -math.inf]
    text = "".join(pr.cell_float(x) for x in values) + pr.cell_float(math.nan)
    reader = pr.Reader(text)
    got = [reader.next_float() for _ in values]
    assert got == values
    assert math.copysign(1.0, got[6]) < 0 < math.copysign(1.0, got[0])  # -0.0 keeps its sign: written by its bits
    assert math.isnan(reader.next_float())
    assert pr.cell_float(4.0) == "d4;" and pr.cell_float(0.5) == "x3fe0000000000000" and pr.cell_float(-0.0)[0] == "x"
    assert pr.cell_float(2.0 ** 53) == "d9007199254740992;" and pr.cell_float(2.0 ** 60)[0] == "x"
    row = pr.cell_int(-12) + pr.cell_flag(True) + pr.cell_text("naïve; s3:x") + pr.cell_bytes(b"\x00\xff") + pr.END
    reader = pr.Reader(row)
    assert reader.next_int() == -12 and reader.next_flag() is True and reader.next_text() == "naïve; s3:x"
    assert reader.next_bytes() == b"\x00\xff" and reader.at_end()
    reader.skip_end()
    with pytest.raises(pr.PackedError):
        reader.at_end()  # nothing left: a record always ends with its mark
    with pytest.raises(pr.PackedError):
        pr.Reader("s9:short").next_text()
    with pytest.raises(pr.PackedError):
        pr.Reader("i12").next_int()
    with pytest.raises(pr.PackedError):
        pr.cell_int(True)
    with pytest.raises(pr.PackedError):
        pr.cell_int(1 << 63)
    lists = pr.cells_floats([1.0, 0.25]) + pr.cells_ints([3, -4]) + pr.cells_texts(["a", "b"])
    reader = pr.Reader(lists)
    assert reader.next_floats() == [1.0, 0.25] and reader.next_ints() == [3, -4] and reader.next_texts() == ["a", "b"]


def test_pool_references_offsets_and_rollback():
    pool = pr.Pool()
    assert pool.text("short") == "s5:short"                  # in place: no entry
    first = pool.text("a text longer than the limit")
    assert first == "t0;" and pool.text("a text longer than the limit") == "t0;"
    second = pool.text("naïve text, two bytes for ï")
    assert second == "t%d;" % len("s28:a text longer than the limit".encode("utf-8"))
    mark = pool.mark()
    third = pool.text("dropped by the rollback")
    assert pr.Reader(third, pool.packed()).next_text() == "dropped by the rollback"
    pool.rollback(mark)
    assert "dropped" not in pool.packed() and pool.text("kept after the rollback") == third
    assert pr.Reader(second, pool.packed()).next_text() == "naïve text, two bytes for ï"
    with pytest.raises(pr.PackedError):
        pr.Reader("t99999;", pool.packed()).next_text()


def test_mojo_literal_escapes_and_limit():
    assert pr.mojo_literal('a "b" \\ c\n\t') == '"a \\"b\\" \\\\ c\\n\\t"'
    assert pr.mojo_literal("a\x1fb\x7f") == '"a\\x1fb\\x7f"'  # a control character as one escaped byte
    with pytest.raises(pr.PackedError):
        pr.mojo_literal("a\x00b")
    with pytest.raises(pr.PackedError):
        pr.mojo_literal("x" * (pr.LITERAL_LIMIT + 1))
    assert pr.mojo_literal("x" * 40, limit=42) == '"' + "x" * 40 + '"'
    with pytest.raises(pr.PackedError):
        pr.mojo_literal("x" * 41, limit=42)
    # a text too long for one literal, in chunks: each within the limit, no escape cut in two, the values joined
    # are the text
    text = 'ab"c\\dé\n' * 9
    chunks = pr.mojo_literal_chunks(text, limit=20)
    assert len(chunks) > 3 and all(len(c) <= 20 and c[0] == c[-1] == '"' for c in chunks)
    assert "".join(json.loads(c) for c in chunks) == text
    assert pr.mojo_literal_chunks("", limit=20) == ['""']
    assert pr.cell_float_bits(0x7ff8000000000001) == "x7ff8000000000001"
    with pytest.raises(pr.PackedError):
        pr.cell_float_bits(-1)


def test_parse_structs_reads_fields_only():
    structs = pr.parse_structs(TYPES)
    assert [f for f, _t in structs["Check"]] == ["kind_texts", "low", "has_low"]
    assert ("index", "Int") in structs["Param"] and ("skipped", "List[Unknown]") in structs["Param"]
    assert "after" not in structs and all(f != "not_a_field" for rows in structs.values() for f, _t in rows)


def test_layout_ids_are_declaration_order_then_specials():
    lay = layout()
    assert [row["key"] for row in lay.fields["Gate"]] == ["cond", "check.kind_texts", "check.low", "check.has_low",
                                                          "words", "text"]
    keys = [row["key"] for row in lay.fields["Param"]]
    assert keys == ["name", "reads", "default_value", "index", "big", "spellings", "codes", "marks", "gates", "@row"]
    assert lay.fields["Gate"][1]["indexed"] and not lay.fields["Gate"][4]["indexed"]
    other = pr.Layout(pr.parse_structs(TYPES.replace("    var index: Int ", "    var index2: Int ")),
                      {"Root": "si", "Param": "si", "Gate": "i"}, custom=("Value",))
    assert lay.stamp() != other.stamp() and 0 <= lay.stamp() < (1 << 32) and lay.stamp() == layout().stamp()


def _with_forms(types, forms):
    return pr.Layout(pr.parse_structs(types), {"Root": "si", "Param": "si", "Gate": "i"}, custom=("Value",),
                     indexed={("Check", "kind_texts")}, specials={"Param": ["@row"]}, owner_from={"Root": "name"},
                     forms=forms)


def test_a_custom_records_form_is_in_the_stamp():
    # (audit w509a, 2026-12-20) a custom record's cells are written by hand, so the laid-out fields do not show them:
    # a field added to it (VerifyRef's columns) or its version word raised changes the stamp only through `forms`
    # (planted fault: a stamp that leaves `forms` out gives the same stamp for the three layouts below)
    base = _with_forms(TYPES, {"Value": 1})
    wider = _with_forms(TYPES.replace("    var number: Float64\n", "    var number: Float64\n    var extra: Int\n"),
                        {"Value": 1})
    raised = _with_forms(TYPES, {"Value": 2})
    assert len({base.stamp(), wider.stamp(), raised.stamp()}) == 3
    assert base.stamp() == _with_forms(TYPES, {"Value": 1}).stamp() and 0 <= base.stamp() < (1 << 32)
    # without forms the custom record's fields leave the stamp as it was (every other generator's layout)
    plain = layout().stamp()
    assert plain == pr.Layout(pr.parse_structs(TYPES.replace("    var number: Float64\n",
                                                             "    var number: Float64\n    var extra: Int\n")),
                              {"Root": "si", "Param": "si", "Gate": "i"}, custom=("Value",),
                              indexed={("Check", "kind_texts")}, specials={"Param": ["@row"]},
                              owner_from={"Root": "name"}).stamp()
    for bad in ({"Gate": 1}, {"Value": 0}, {"Value": True}, {"Value": "1"}):
        with pytest.raises(pr.PackedError):
            _with_forms(TYPES, bad)


def test_statements_pack_and_unpack_the_same_tree():
    row, pool = packed()
    lay = layout()
    reader = pr.Reader(row, pool.packed())
    tree = lay.unpack(reader, "Root", {"Value": _read_value}, {("Param", "@row"): _read_row})
    assert reader.at == len(row.encode("utf-8"))
    name, head, ops = tree
    assert name == "Root" and head == ["Thing", 3] and ops[0] == ("fit_flags", 64)
    _n, p0_head, p0 = ops[1][1]
    assert ops[1][0] == "params" and p0_head == ["alpha", 2]
    assert p0[0] == ("default_value", ("Value", 2, 0.5)) and p0[1] == ("index", 4)
    assert p0[2] == ("big", -9007199254740993)
    assert p0[3:5] == [("spellings", "auto"), ("spellings", "another long text")]
    assert p0[5] == ("codes", 1.0) and math.isnan(p0[6][1]) and p0[7] == ("codes", -math.inf)
    assert p0[8] == ("marks", True)
    assert p0[9] == ("@row", ["TypeError: a long refusal text", "", "another long text"])
    gate = p0[10][1]
    assert gate == ("Gate", [2], [("check.kind_texts", (3, "TypeError: a long refusal text")), ("check.low", 1e-05),
                                  ("check.has_low", True), ("words", 7),
                                  ("text", 'a "quoted" text, with a comma')])
    _n, p1_head, p1 = ops[2][1]
    assert p1_head == ["beta", 0] and p1[0] == ("default_value", ("Value", "numbers", [1.0, -2.5]))
    # a record built in place and written to afterwards (`p1.gates[0].words.append(9)`)
    assert p1[1] == ("gates", ("Gate", [5], [("words", 9)]))


def test_statements_the_packed_form_does_not_read_are_refused():
    def fresh():
        packer = pr.StatementPacker(layout(), WORDS, TEXTS.__getitem__, pr.Pool(), custom={"Value": _value},
                                    calls={"row": _row})
        packer.feed('    var e = Root("Thing", 3)')
        packer.feed('    var p0 = Param("alpha", 0)')
        return packer

    for bad in ("    p0.missing = 4",                  # no such field
                "    p0.skipped.append(4)",            # a field whose type is not packed
                "    p0.index.append(4)",              # not a list
                "    p0.spellings = 4",                # a list is appended to
                "    p0.index = UNKNOWN_WORD",         # no such named integer
                "    p0.marks.append(1)",              # a flag is True / False
                "    p0.gates.append(q9^)",            # no such record
                "    p0.gates.append(e^)",             # a record of another struct
                "    p0.gates[0].cond = 1",            # no record appended yet
                "    p0.default_value.kind = 1",       # nothing is written inside a custom record
                "    for k in range(3):",              # no statement of a builder
                "    var x: Int = 3",                  # a declaration the packed form does not read
                '    var p9 = Param("alpha")'):       # the constructor's arity
        with pytest.raises(pr.PackedError):
            fresh().feed(bad)
    packer = fresh()
    packer.feed("    var g = Gate(1)")
    with pytest.raises(pr.PackedError):
        packer.feed("    g.check.kind_texts.append(String(_T0))")  # an indexed field is written by index
    with pytest.raises(pr.PackedError):
        packer.record("nothing")


def test_decoder_lines_cover_every_field_of_the_layout():
    lay = layout()
    lines = lay.decoder_lines(lambda name: "unpack_" + name.lower(),
                              {("Param", "@row"): ["var entry = r.next_pooled()", "use(v, {owner}, entry)"]})
    text = "\n".join(lines)
    assert "def unpack_root(mut r: PackedReader, owner: String) raises -> Root:" in text
    assert "    var a0 = r.next_text()\n    var a1 = r.next_int()\n    var v = Root(a0^, a1)" in text
    assert "    var own = v.name.copy()" in text and "v.params.append(unpack_param(r, own))" in text
    assert "v.default_value = unpack_value(r, owner)" in text and "v.big = Int64(r.next_int())" in text
    assert "v.marks.append(r.next_flag())" in text and "v.codes.append(r.next_float())" in text
    assert "v.check.kind_texts[k] = r.next_text()" in text and "if k < 0 or k >= len(v.check.kind_texts):" in text
    assert "            use(v, owner, entry)" in text
    for name, rows in lay.fields.items():
        body = text.split("def unpack_%s(" % name.lower())[1].split("\n\n\ndef ")[0]
        # one branch per field id, in order, then the refusal of an unknown id
        assert [int(x.split("== ")[1].rstrip(":")) for x in body.split("\n") if " f == " in x] == list(range(len(rows)))
        assert 'has no field " + String(f))' in body and body.rstrip().endswith("return v^")
    with pytest.raises(pr.PackedError):
        lay.decoder_lines(lambda name: name)  # a special with no decoder lines


def test_decoder_setters_are_the_same_reads_written_once():
    lay = layout()
    specials = {("Param", "@row"): ["var entry = r.next_pooled()", "use(v, {owner}, entry)"]}
    name = lambda struct: "unpack_" + struct.lower()  # noqa: E731
    plain = lay.decoder_lines(name, specials)
    shared = lay.decoder_lines(name, specials, setters="_set")
    text = "\n".join(shared)
    # a scalar field's branch is one call of its type's reader; an Int64, an indexed, a record and a special branch
    # keep their lines
    assert "            _set_text(r, v.name)" in text and "_set_text_add(r, v.check.kind_texts)" not in text
    assert "            _set_text_add(r, v.spellings)" in text and "            _set_flag_add(r, v.marks)" in text
    assert "            _set_float(r, v.check.low)" in text and "            _set_flag(r, v.check.has_low)" in text
    assert "v.big = Int64(r.next_int())" in text and "v.check.kind_texts[k] = r.next_text()" in text
    assert "v.default_value = unpack_value(r, owner)" in text and "            use(v, owner, entry)" in text
    assert shared != plain and pr.expand_setters(shared, "_set") == plain
    # the readers: one per (type, set or append) the layout has, each `@no_inline` and exactly the statement the
    # branch held
    uses = lay.setter_uses()
    assert ("text", False) in uses and ("text", True) in uses and ("int", True) in uses and ("flag", True) in uses
    readers = "\n".join(lay.setter_lines("_set"))
    assert readers.count("@no_inline\ndef _set_") == len(uses)
    for kind, many in uses:
        if many:
            assert re.search(r"@no_inline\ndef _set_%s_add\(mut r: PackedReader, mut dst: List\[\w+\]\) raises:\n"
                             r'    """[^\n]*"""\n    dst\.append\(r\.next_%s\(\)\)(\n|$)' % (kind, kind), readers)
        else:
            assert re.search(r"@no_inline\ndef _set_%s\(mut r: PackedReader, mut dst: \w+\) raises:\n"
                             r'    """[^\n]*"""\n    dst = r\.next_%s\(\)(\n|$)' % (kind, kind), readers)
    called = set(re.findall(r"\b(_set_\w+)\(r, ", text))
    assert called == {"_set_%s%s" % (kind, "_add" if many else "") for kind, many in uses}
