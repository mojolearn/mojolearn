# SPDX-License-Identifier: Apache-2.0
"""The estimator schema table as PACKED DATA (lane w55-schema-tables, 2026-12-13): what tools/ops/gen_member_schema.py
`packed_outputs` writes, proved against the statements it packs. The chain a reader can check here:

  1. the statements (`statements_text`, the generator's intermediate form) are, byte for byte, the table the tree
     compiled before this lane (ONE-SHOT, while HEAD still holds that table: `test_statements_are_the_committed_table`);
  2. every estimator's packed row, read back by the Python mirror of the Mojo reader and decoder, holds exactly the
     records, fields, values and order of its statements, which this file reads with a small interpreter of its own
     that shares nothing with tools/ops/packed_rows.py `StatementPacker` (`test_rows_unpack_to_the_statements`);
  3. the decoder the generator writes has one branch per packed field, names only functions it defines, and its
     stamp is the rows' (`test_decoder_covers_the_layout`);
  4. the modules agree with each other: every estimator in exactly one rows module, the index's directory gives
     each name and family back, no literal over the limit the tree is known to compile (`test_modules_agree`).

No build, no core: pure functions over the repository's core/schema/*.json.

    python3 -m pytest -q tools/tests/test_gen_member_schema_packed.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import functools
import importlib.util
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))

import packed_rows as pr  # noqa: E402

_spec = importlib.util.spec_from_file_location("gen_member_schema", OPS / "gen_member_schema.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

LIT = r'"(?:[^"\\]|\\.)*"'


@functools.lru_cache(maxsize=1)
def loaded():
    """The repository's schema and everything `packed_outputs` derives, once per test process."""
    estimators, digest = gen.load()
    finishes, hooks = gen.finish_refs(estimators), gen.hook_refs(estimators)
    texts = gen.Texts()
    bodies = [gen.builder_statements(gen.estimator_lines(i, e, texts, hooks, finishes))
              for i, e in enumerate(estimators)]
    texts.prove()
    layout = gen.schema_layout()
    words = gen.schema_words(gen.fit_flag_refs(estimators))
    named = gen.text_resolver(texts)
    return estimators, digest, bodies, layout, words, named


# ---- an interpreter of the statements that shares nothing with the packer


def _args(text):
    out = []
    while text.strip():
        m = re.match(r"\s*(String\(%s\)|%s|[^,]+?)\s*(?:,|$)" % (LIT, LIT), text)
        out.append(m.group(1).strip())
        text = text[m.end():]
    return out


def _norm(value):
    if isinstance(value, bool) or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return "nan" if value != value else float(value)
    if isinstance(value, dict):
        return tuple(sorted((k, _norm(v)) for k, v in value.items()))
    return tuple(_norm(v) for v in value)


def _scalar(expr, words, named):
    expr = expr.strip()
    wrapped = re.match(r"^String\((.*)\)$", expr)
    if wrapped:
        expr = wrapped.group(1).strip()
    if expr in ("True", "False"):
        return expr == "True"
    if re.match(r"^-?\d+$", expr):
        return float(int(expr))
    if expr in words:
        return float(words[expr])
    if expr.startswith('"'):
        return json.loads(expr, strict=False)
    if re.match(r"^_T\d+$", expr):
        return named(expr)
    if expr == "nan[DType.float64]()":
        return "nan"
    if expr == "inf[DType.float64]()":
        return math.inf
    if expr == "-inf[DType.float64]()":
        return -math.inf
    return float(expr)


def statements_view(statements, words, named):
    """(records, fields) of one builder's statements: records [(struct, constructor values)] in the order they are
    built, fields [(struct, key, value)] in statement order; a List[Float64] variable feeds the value built from it."""
    records, fields, structs, lists, kids = [], [], {}, {}, {}

    def value_of(inner):
        args = _args(inner)
        if len(args) == 1 and args[0].endswith("^"):
            return ("SchemaValue", "numbers", tuple(lists[args[0][:-1]]))
        assert len(args) == 3, inner
        return ("SchemaValue",) + tuple(_scalar(a, words, named) for a in args)

    for line in statements:
        s = line.strip()
        m = re.match(r"^var (\w+): List\[Float64\] = \[(.*)\]$", s)
        if m:
            lists[m.group(1)] = [_scalar(x, words, named) for x in _args(m.group(2))]
            continue
        m = re.match(r"^var (\w+) = List\[Float64\]\(\)$", s)
        if m:
            lists[m.group(1)] = []
            continue
        m = re.match(r"^var (\w+) = (Schema\w+)\((.*)\)$", s)
        if m:
            structs[m.group(1)] = m.group(2)
            records.append((m.group(2), tuple(_scalar(a, words, named) for a in _args(m.group(3)))))
            continue
        m = re.match(r"^schema_kind_texts\((\w+), e\.name, (.*)\)$", s)
        if m:
            row = tuple((k, named(a)) for k, a in enumerate(_args(m.group(2))) if a != '""')
            fields.append((structs[m.group(1)], "@kind_texts", row))
            continue
        appended = True
        m = re.match(r"^(\w+)((?:\.\w+|\[\d+\])*)\.append\((.*)\)$", s)
        if not m:
            appended = False
            m = re.match(r"^(\w+)((?:\.\w+|\[\d+\])*) = (.*)$", s)
        assert m, "a statement this test does not read: %r" % s
        name, rest, expr = m.group(1), m.group(2), m.group(3).strip()
        struct = structs[name]
        inside = re.match(r"^\.(\w+)\[(\d+)\]\.(.+)$", rest)
        if inside:  # `m0.arrays[1].shape`: a field of a record appended earlier
            struct = kids[(name, inside.group(1))][int(inside.group(2))]
            rest = "." + inside.group(3)
        key, index = rest[1:], None
        at = re.match(r"^(.*)\[(\d+)\]$", key)
        if at:
            key, index = at.group(1), int(at.group(2))
        moved = re.match(r"^(\w+)\^$", expr)
        built = re.match(r"^(Schema\w+)\((.*)\)$", expr)
        if moved:
            assert appended
            kids.setdefault((name, key), []).append(structs[moved.group(1)])
            continue
        if built and built.group(1) == "SchemaValue":
            fields.append((struct, key, value_of(built.group(2))))
            continue
        if built:
            assert appended
            kids.setdefault((name, key), []).append(built.group(1))
            records.append((built.group(1), tuple(_scalar(a, words, named) for a in _args(built.group(2)))))
            continue
        value = _scalar(expr, words, named)
        fields.append((struct, key, value if index is None else (float(index), value)))
    return records, fields


def tree_view(tree, records, fields):
    """The same two lists from an unpacked record (tools/ops/packed_rows.py `Layout.unpack`), depth first."""
    name, head, ops = tree
    records.append((name, _norm(head)))
    for key, value in ops:
        if (isinstance(value, tuple) and len(value) == 3 and value[0] in gen.SCHEMA_CTORS
                and isinstance(value[1], list) and isinstance(value[2], list)):
            tree_view(value, records, fields)
        else:
            fields.append((name, key, _norm(value)))


def _by_struct(items):
    out = {}
    for item in items:
        out.setdefault(item[0], []).append(item)
    return out


# ---- the proofs


def test_statements_are_the_committed_table():
    # ONE-SHOT: runs while HEAD still holds the statement-form table (the orchestrator regenerates, runs this, then
    # commits the packed files). Afterwards the durable checks are the unpack proof below and the conformance cases.
    done = subprocess.run(["git", "show", "HEAD:src/core/member_schema_table.mojo"], cwd=ROOT, capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stderr[-400:]
    if "\ndef _estimator_0() -> SchemaEstimator:" not in done.stdout:
        pytest.skip("one-shot: the committed table is already the packed form (the proof ran before that commit)")
    estimators, digest = loaded()[:2]
    new = gen.statements_text(estimators, digest)
    if new != done.stdout:
        old_lines, new_lines = done.stdout.split("\n"), new.split("\n")
        first = next((k for k, (a, b) in enumerate(zip(old_lines, new_lines)) if a != b), min(len(old_lines),
                                                                                             len(new_lines)))
        raise AssertionError("the statements differ from the committed table at line %d (%d lines before, %d now): the "
                             "JSON moved since the table was generated, or the statement form changed:\n old %s\n new %s"
                             % (first + 1, len(old_lines), len(new_lines), old_lines[first:first + 1],
                                new_lines[first:first + 1]))


def test_rows_unpack_to_the_statements():
    estimators, _digest, bodies, layout, words, named = loaded()
    stamp = layout.stamp()
    seen = 0
    for owner, indexes in gen.schema_owners(estimators):
        pools, rows = gen.pack_owner(layout, words, named, estimators, bodies, indexes)
        assert [i for i, _row, _g in rows] == indexes
        for i, row, g in rows:
            got_stamp, tree = gen.unpack_estimator(layout, row, pools[g])
            assert got_stamp == stamp
            got_records, got_fields = [], []
            tree_view(tree, got_records, got_fields)
            want_records, want_fields = statements_view(bodies[i], words, named)
            name = estimators[i]["name"]
            assert tree[1][0] == name, (owner, i)
            # every record the statements build, with its constructor's values (one multiset: the unpacked tree lists
            # a record where it is appended, the statements where it is declared)
            assert sorted(map(repr, got_records)) == sorted(map(repr, [(s, _norm(h)) for s, h in want_records])), name
            # every field of every struct: the same values in the same order
            got, want = _by_struct(got_fields), _by_struct([(s, k, _norm(v)) for s, k, v in want_fields])
            assert sorted(got) == sorted(want), name
            for struct in want:
                assert got[struct] == want[struct], "%s: the %s fields differ" % (name, struct)
            seen += 1
    assert seen == len(estimators)


def test_a_small_pool_limit_splits_a_rows_module_into_groups():
    estimators, _digest, bodies, layout, words, named = loaded()
    owner, indexes = max(gen.schema_owners(estimators), key=lambda item: len(item[1]))
    one_pools, one_rows = gen.pack_owner(layout, words, named, estimators, bodies, indexes)
    pools, rows = gen.pack_owner(layout, words, named, estimators, bodies, indexes, limit=4000)
    assert len(pools) > len(one_pools) and [g for _i, _row, g in rows] == sorted(g for _i, _row, g in rows)
    for (i, row, g), (j, one_row, one_g) in zip(rows, one_rows):
        # the same estimator, whatever group its pool is: the same tree
        assert i == j
        split_stamp, split_tree = gen.unpack_estimator(layout, row, pools[g])
        one_stamp, one_tree = gen.unpack_estimator(layout, one_row, one_pools[one_g])
        assert split_stamp == one_stamp and _norm(split_tree) == _norm(one_tree), estimators[i]["name"]
    text = gen.rows_text(owner, pools, rows, estimators)
    assert text.count("comptime _P") == len({g for _i, _row, g in rows}) and "packed_text(_R%d, _P%d)" % (
        rows[-1][0], rows[-1][2]) in text


def test_decoder_covers_the_layout():
    _estimators, _digest, bodies, layout, words, named = loaded()
    text = gen.decode_text(layout)
    assert "comptime SCHEMA_DECODE_STAMP = %d\n" % layout.stamp() in text
    defined = set(re.findall(r"^def (\w+)\(", text, re.M))
    called = set(re.findall(r"\b(schema_unpack_\w+)\(r, ", text))
    assert called <= defined and "schema_decode_estimator" in defined and "schema_unpack_value" in defined
    for struct, rows in layout.fields.items():
        body = text.split("def %s(" % gen.unpack_name(struct))[1].split("\n\n\ndef ")[0]
        assert [int(x) for x in re.findall(r"^        if f == (\d+):$", body, re.M)] == list(range(len(rows)))
        assert body.count("\n            continue") == len(rows)
    # every field a statement of the repository's table writes has its id (a statement naming an unpacked field
    # would have failed `pack_owner`): the ids in use are a subset of the decoder's
    used = {}
    for body in bodies[:40]:
        packer = pr.StatementPacker(layout, words, named, pr.Pool(), custom={"SchemaValue": gen.pack_value},
                                    calls={"schema_kind_texts": gen.pack_kind_texts})
        for line in body:
            packer.feed(line)
        for node in packer.env.values():
            for fid, _value in node.ops:
                used.setdefault(node.struct, set()).add(fid)
    assert used and all(max(ids) < len(layout.fields[struct]) for struct, ids in used.items())


def _decoders_from(text):
    """The decoder module's functions from `schema_unpack_value` on (its header, stamp and shared readers before)."""
    return text[text.index("\n\n\ndef schema_unpack_value("):]


def test_decoder_setters_read_what_the_branches_read():
    # lane w59-specialization: a scalar field's branch calls its type's shared reader (`_schema_set_text(r, v.name)`)
    # where it held the read (`v.name = r.next_text()`). With every call written back as the one statement its reader
    # is, the decoder is, line for line, the decoder written with the reads in the branches: the same cells into the
    # same fields in the same order.
    layout = loaded()[3]
    text = gen.decode_text(layout)
    setters = gen.DECODE_SETTERS
    plain = gen.VALUE_DECODER + layout.decoder_lines(gen.unpack_name,
                                                     {("SchemaParam", "@kind_texts"): gen.KIND_TEXT_LINES})
    expanded = "\n".join(pr.expand_setters(text.split("\n"), setters))
    assert "\n".join(plain) + "\n\n\ndef schema_decode_estimator_at(" in expanded
    # the readers the branches call are defined once each, `@no_inline`, before the first decoder
    readers = text[:text.index("\n\n\ndef schema_unpack_value(")]
    called = set(re.findall(r"\b(%s_\w+)\(r, " % re.escape(setters), text))
    defined = set(re.findall(r"^@no_inline\ndef (%s_\w+)\(mut r: PackedReader, mut dst: " % re.escape(setters),
                             readers, re.M))
    assert called and called == defined
    assert called == {"%s_%s%s" % (setters, kind, "_add" if many else "") for kind, many in layout.setter_uses()}
    # no scalar read is left in a branch of the big records (an indexed field's and a constructor's reads stay)
    body = text.split("def %s(" % gen.unpack_name("SchemaParam"))[1].split("\n\n\ndef ")[0]
    left = [line for line in body.split("\n") if re.match(r"^            v\.[\w.]+(\.append\(| = )r\.next_", line)]
    assert left == [], left[:3]
    # ONE-SHOT, while HEAD still holds the decoder with the reads in its branches (the orchestrator regenerates, runs
    # this, then commits the regenerated decoder): the committed decoder is that same text, byte for byte.
    done = subprocess.run(["git", "show", "HEAD:src/core/member_schema_decode.mojo"], cwd=ROOT, capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stderr[-400:]
    if "\ndef %s_" % setters in done.stdout:
        return  # the committed decoder already calls the readers (the one-shot proof ran before that commit)
    assert "comptime SCHEMA_DECODE_STAMP = %d\n" % layout.stamp() in done.stdout
    assert _decoders_from(done.stdout) == _decoders_from(expanded)
    # the Mojo text names only what it imports or defines (tools/mojo_name_lint.py runs at the merge; this is the
    # same question for the names the generator composes)
    for name in ("PackedReader", "PackedText", "SCHEMA_VALUE_KINDS", "schema_kind_text_fill") + tuple(gen.SCHEMA_CTORS):
        assert re.search(r"^(from core\.\w+ import .*|    .*)\b%s\b" % name, text, re.M), name


def test_modules_agree():
    estimators, digest = loaded()[:2]
    outputs = gen.packed_outputs(estimators)
    owners = gen.schema_owners(estimators)
    rows_files = {gen.rows_path(owner) for owner, _indexes in owners}
    assert rows_files | {gen.ROWS_OUT, gen.DIRECTORY_OUT, gen.INDEX_NAMES_OUT, gen.DECODE_OUT, gen.DISPATCH_OUT,
                         gen.MOJO_OUT} == set(outputs)
    units = json.loads(gen.UNITS_JSON.read_text())["units"]
    assert [owner for owner, _i in owners] == ["front"] + [u["unit"] for u in units if u.get("families")]
    # every estimator's row in exactly one rows module, named by its table index
    held = {}
    for owner, indexes in owners:
        text = outputs[gen.rows_path(owner)]
        found = [int(x) for x in re.findall(r"^comptime _R(\d+): StaticString = ", text, re.M)]
        assert found == indexes and "def schema_rows_%s(index: Int) raises -> PackedText:" % owner in text
        assert [int(x) for x in re.findall(r"^    if index == (\d+):$", text, re.M)] == indexes
        for i in indexes:
            assert i not in held
            held[i] = owner
        # an estimator belongs to the unit that holds its family
        families = {int(f) for u in units if u["unit"] == owner for f in u.get("families", [])}
        assert all((estimators[i]["_family"] in families) == (owner != "front") for i in indexes), owner
    assert sorted(held) == list(range(len(estimators)))
    # the single form: one import per rows module, the owners' directory names each estimator's module
    single = outputs[gen.ROWS_OUT]
    letters = json.loads(re.search(r"^comptime _OWNERS: StaticString = (%s)$" % LIT, single, re.M).group(1))
    assert [owners[ord(c) - 48][0] for c in letters] == [held[i] for i in range(len(estimators))]
    for g, (owner, _indexes) in enumerate(owners):
        assert "from core.member_schema_rows_%s import schema_rows_%s\n" % (owner, owner) in single
        assert "    if owner == %d:\n        return schema_rows_%s(index)\n" % (g, owner) in single
    # the directory (lane w622-untangle-hubs: the list's one generated module): every name, family and kind back, and
    # each family's unit as the map gives it
    index = outputs[gen.DIRECTORY_OUT]
    directory = json.loads(re.search(r"^comptime _DIRECTORY: StaticString = (%s)$" % LIT, index, re.M).group(1))
    names = json.loads(re.search(r"^comptime _NAMES: StaticString = (%s)$" % LIT, index, re.M).group(1)).encode()
    assert len(directory) == 16 * len(estimators) and "comptime SCHEMA_DIRECTORY_COUNT = %d\n" % len(estimators) in index
    for i, e in enumerate(estimators):
        slot = directory[16 * i:16 * i + 16]
        start, count, family, kind = int(slot[:6]), int(slot[6:9]), int(slot[9:12]), int(slot[12:])
        assert names[start:start + count].decode() == e["name"] and family == e["_family"] and kind == e["kind"]
    owners_text = json.loads(re.search(r"^comptime _OWNERS: StaticString = (%s)$" % LIT, index, re.M).group(1))
    for i, u in enumerate(units):
        for f in u.get("families") or []:
            assert owners_text[int(f)] == chr(48 + i), (u["unit"], f)
    held_by_unit = {int(f) for u in units for f in (u.get("families") or [])}
    assert all(c == "." for f, c in enumerate(owners_text) if f not in held_by_unit)
    assert "def schema_directory_here() -> SchemaDirectory:" in index
    # the directory holds no table index and imports nothing but its reader: the indexes are their own leaf
    assert "SCHEMA_INDEX_" not in index and re.findall(r"^from .*$", index, re.M) == [
        "from core.member_schema_directory_read import SchemaDirectory"]
    names_leaf = outputs[gen.INDEX_NAMES_OUT]
    # (audit w622a: only the estimators a door names at compile time, gen.INDEX_NAMES, each at its table index)
    assert names_leaf.count("\ncomptime SCHEMA_INDEX_") == len(gen.INDEX_NAMES) and "\nfrom " not in names_leaf
    at = {e["name"]: i for i, e in enumerate(estimators)}
    for n in gen.INDEX_NAMES:
        assert "\ncomptime SCHEMA_INDEX_%s = %d\n" % (gen.c_name(n), at[n]) in names_leaf
    # the table's public words are what its outside importers name
    table = outputs[gen.MOJO_OUT]
    assert "comptime SCHEMA_ESTIMATOR_COUNT = %d\n" % len(estimators) in table
    # lane w1113: the hash of the whole schema is one module's one line, and no other output of the table holds it
    code = [line for line in re.sub(r'"""[\s\S]*?"""', "", gen.hash_text(digest)).split("\n")
            if line.strip() and not line.startswith("#")]
    assert code == ["comptime SCHEMA_HASH = %d" % digest]
    assert not any("SCHEMA_HASH" in text or str(digest) in text for text in outputs.values())
    assert "def schema_estimator_name(index: Int) -> String:" in table
    assert "def schema_estimator(index: Int) raises -> SchemaEstimator:" in table
    # each estimator's index is the index module's (a door naming an estimator by index compiles no hash)
    assert "SCHEMA_INDEX_" not in table
    assert len(table.split("\n")) < 80
    dispatch = outputs[gen.DISPATCH_OUT]
    assert "def schema_finish(code: Int, kind: Int, mut words: List[Float64]) raises:" in dispatch
    assert "def schema_hook(code: Int, e: SchemaEstimator, at: Int, finals: List[SchemaValue]," in dispatch
    # no literal over what the tree is known to compile, and the whole table is a small fraction of the statements
    longest = max(len(line) for text in outputs.values() for line in text.split("\n"))
    assert longest <= pr.LITERAL_LIMIT + 64
    total = sum(len(text.split("\n")) for text in outputs.values())
    assert total < 12000, total  # the statement form was 108,763 lines


def test_a_stale_rows_module_is_reported(tmp_path, monkeypatch):
    core = tmp_path / "core"
    core.mkdir()
    monkeypatch.setattr(gen, "SRC", tmp_path)
    kept, stale = gen.rows_path("linear"), core / "member_schema_rows_gone.mojo"
    for path in (kept, stale, core / "member_schema_rows.mojo", core / "member_schema_seam.mojo"):
        path.write_text("# a module\n")
    assert gen.stale_rows({kept: "x", core / "member_schema_rows.mojo": "y"}) == [stale]
