# SPDX-License-Identifier: Apache-2.0
"""lane verify-compact (2026-12-10): THE VERIFY TABLES' PAIR FORM (tools/ops/gen_verify_table.py `pair_line`,
`word_pair_line`, the pair helpers `_kv` / `_ki` / `_kf` / `_kb` / `_kt` / `_kn` / `_kc` defined once in
core/verify_types.mojo and imported by one preamble line of each table, and VerifyLane's six-argument overload). A named value is one helper call instead of a key line and a value line; an
estimator lane's fixture and fit form are its constructor's last two arguments instead of two lines. Verify is
protected: what a lane runs, hashes and compares must not change, only how its table is written.

THE PROOF is written here, independently of the generator: `_canon` reads a table's Mojo text (either form) and
expands every helper call back to the two `.append(` lines the old generator wrote, with the value built as the
helper's body (`HELPER_TEXT`, this file's own copy) builds it, and the six-argument constructor back to the four-argument
one and its two lines, and the one import line of the helpers dropped. Then

  - test_pair_form_gives_the_committed_old_tables (ONE-SHOT, while HEAD still holds the old-form tables: the
    orchestrator regenerates, runs this, then commits): every unit table the generator now writes, expanded, equals
    the committed old table line for line (every lane, every field, every list element in order, its fixture and fit
    form); every other generated file (the index with the references, the fixtures, the coverage table with the arms,
    the two lanes files) is byte-identical to the committed one; the class names capi_split.py's reuse keys read
    (`String("<Name>")` literals) are the same set per table; every table that had a pair is shorter, and all of them
    together are. It skips once the pair form is committed.
  - test_emitted_tables_are_the_pair_form (durable, needs no old file): core/verify_types.mojo defines the helpers
    exactly as HELPER_TEXT, each emitted unit table imports them by the one line and defines none of its own, no
    two-line pair is left, every helper call expands, and core/verify_types.mojo's overload sets exactly the two
    fields.

(audit verify-compact: the lane first emitted the helper bodies into every table; the evidence table, which has no
lanes, then grew 112 -> 152 lines and the length check failed. The helpers are now defined once.)

    python3 -m pytest -q tools/tests/test_gen_verify_table_compact.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import ast
import importlib.util
import json
import re
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


table = _load("gen_verify_table")
VD = _load("verify_data")  # lane w591: the verify's data files' own reader


# ---- the independent reader (shares nothing with the generator's PAIR_VALUES / PAIR_HELPER_IMPORT)

#: the pair helpers' bodies as core/verify_types.mojo must define them; `_canon` expands their calls by these bodies
HELPER_TEXT = '''def _kv(mut keys: List[String], mut values: List[SchemaValue], var key: String, var value: SchemaValue):
    """A named value: `key` appended to `keys`, `value` to `values` (one line of a lane)."""
    keys.append(key^)
    values.append(value^)


def _ki(mut keys: List[String], mut values: List[SchemaValue], var key: String, integer: Int):
    keys.append(key^)
    values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(integer), String("")))


def _kf(mut keys: List[String], mut values: List[SchemaValue], var key: String, number: Float64):
    keys.append(key^)
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, number, String("")))


def _kb(mut keys: List[String], mut values: List[SchemaValue], var key: String, flag: Bool):
    keys.append(key^)
    if flag:
        values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String("")))
    else:
        values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))


def _kt(mut keys: List[String], mut values: List[SchemaValue], var key: String, var text: String):
    keys.append(key^)
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text^))


def _kn(mut keys: List[String], mut values: List[SchemaValue], var key: String):
    keys.append(key^)
    values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))


def _kc(mut keys: List[String], mut words: List[Int], var key: String, word: Int):
    """A text key and its Int word (a value read from an earlier call, a fill word, a saved make)."""
    keys.append(key^)
    words.append(word)


'''

#: the one preamble line by which a unit table imports the helpers (this file's own copy; `_canon` drops it)
HELPER_IMPORT = "from core.verify_types import _kv, _ki, _kf, _kb, _kt, _kn, _kc"

#: the (keys, words) field pairs `_kc` may name, as the old generator wrote them
WORD_PAIRS = {("ref_keys", "ref_calls"), ("fill_keys", "fill_values"), ("saved_keys", "saved_makes")}
#: the key prefixes a value pair may name (lane construct values, fit keywords, call keywords, set_params)
VALUE_PREFIXES = ("", "fit_", "call_", "set_")

_HELPER_CALL = re.compile(r"^    _k([vifbtnc])\((.*)\)$")
_LANE_CTOR = re.compile(r"^    var lane = VerifyLane\((.*)\)$")
_STRING_LIT = re.compile(r'^String\("(?:[^"\\]|\\.)*"\)$')
_INT_LIT = re.compile(r"^-?[0-9]+$")
_FLOAT_ARG = re.compile(r"^-?(?:[0-9]+\.[0-9]*(?:e[+-]?[0-9]+)?|[0-9]+e[+-]?[0-9]+)$|^_bits64\(UInt64\([0-9]+\)\)$")
_FIELD = re.compile(r"^([a-z_][a-z0-9_]*)\.([a-z_]+)$")
#: tools/ops/capi_split.py TABLE_NAME_RE's pattern (the reuse key reads the class names a table names), copied
_NAME_LIT = re.compile(r'String\("([A-Za-z_][A-Za-z0-9_.]*)"\)')
#: a line of the two-line pair form (a key list's append; json_dict_keys is a triple of its own and stays)
_OLD_PAIR = re.compile(r"^    [a-z_0-9]+\.(?:|fit_|call_|set_|ref_|fill_|saved_)keys\.append\(")


def _split_args(text):
    """The top-level comma-separated arguments of a call's argument text (string literals and brackets kept whole)."""
    out, depth, start, i, n = [], 0, 0, 0, len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            i += 1
            while text[i] != '"':
                i += 2 if text[i] == "\\" else 1
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
            assert depth >= 0, text[:200]
        elif ch == "," and depth == 0:
            out.append(text[start:i].strip())
            start = i + 1
        i += 1
    assert depth == 0, text[:200]
    out.append(text[start:].strip())
    return out


def _value_of(letter, arg, line):
    """The SchemaValue expression helper `_k<letter>` builds from `arg` (HELPER_TEXT's bodies)."""
    if letter == "i":
        assert _INT_LIT.match(arg), line[:200]
        return 'SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(%s), String(""))' % arg
    if letter == "f":
        # a float literal as the old line wrote it (the same digits reach the same Float64), or a non-finite's word
        assert _FLOAT_ARG.match(arg), line[:200]
        return 'SchemaValue(SCHEMA_VALUE_FLOAT, %s, String(""))' % arg
    if letter == "b":
        assert arg in ("True", "False"), line[:200]
        return 'SchemaValue(SCHEMA_VALUE_BOOL, %s, String(""))' % ("1.0" if arg == "True" else "0.0")
    if letter == "t":
        assert _STRING_LIT.match(arg), line[:200]
        return "SchemaValue(SCHEMA_VALUE_TEXT, 0.0, %s)" % arg
    assert letter == "v", line[:200]
    return arg


def _drop_helpers(lines):
    """The lines without the pair helpers' definitions (each from its `def _k<x>(` to the next other line at column
    0 that is not blank), and the helper text found, for the durable check."""
    out, found, inside = [], [], False
    for line in lines:
        if re.match(r"^def _k[vifbtnc]\(", line):
            inside = True
        elif inside and line and not line.startswith(" "):
            inside = False
        (found if inside else out).append(line)
    return out, found


def _canon(text):
    """A unit table's lines in the OLD form, whichever form wrote it: every pair-helper call expanded to its key line
    and its value line, the six-argument VerifyLane constructor to the four-argument one and its `lane.fixture` /
    `lane.fit_form` lines; the one import line of the helpers dropped. Fails on a helper call it cannot read, or on a
    table that defines a helper of its own (the helpers are core/verify_types.mojo's, defined once)."""
    lines, helpers = _drop_helpers(text.split("\n"))
    assert not helpers, "a table defines a pair helper of its own: %r" % helpers[:1]
    assert lines.count(HELPER_IMPORT) <= 1, "the helpers' import line twice"
    out = []
    for line in lines:
        if line == HELPER_IMPORT:
            continue
        m = _LANE_CTOR.match(line)
        if m:
            args = _split_args(m.group(1))
            if len(args) == 6:
                assert args[1] == "VERIFY_KIND_ESTIMATOR", line[:200]
                assert _INT_LIT.match(args[4]) and _INT_LIT.match(args[5]), line[:200]
                out.append("    var lane = VerifyLane(%s)" % ", ".join(args[:4]))
                out.append("    lane.fixture = %s" % args[4])
                out.append("    lane.fit_form = %s" % args[5])
                continue
            assert len(args) == 4, line[:200]
            out.append(line)
            continue
        m = _HELPER_CALL.match(line)
        if not m:
            assert not re.search(r"\b_k[vifbtnc]\(", line), "a helper call the reader cannot read: %r" % line[:200]
            out.append(line)
            continue
        letter, args = m.group(1), _split_args(m.group(2))
        assert len(args) == (3 if letter == "n" else 4), line[:200]
        keys, values, key = args[0], args[1], args[2]
        assert _STRING_LIT.match(key), line[:200]
        mk, mv = _FIELD.match(keys), _FIELD.match(values)
        assert mk and mv and mk.group(1) == mv.group(1), line[:200]
        if letter == "c":
            assert (mk.group(2), mv.group(2)) in WORD_PAIRS and _INT_LIT.match(args[3]), line[:200]
            out.append("    %s.append(%s)" % (keys, key))
            out.append("    %s.append(%s)" % (values, args[3]))
            continue
        prefix = mk.group(2)[:-len("keys")]
        assert mk.group(2).endswith("keys") and prefix in VALUE_PREFIXES and mv.group(2) == prefix + "values", line[:200]
        out.append("    %s.append(%s)" % (keys, key))
        out.append("    %s.append(%s)" % (values, 'SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))' if letter == "n"
                                          else _value_of(letter, args[3], line)))
    return out


def _committed(rel):
    done = subprocess.run(["git", "show", "HEAD:%s" % rel], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-400:]
    return done.stdout


def _committed_unit_tables():
    done = subprocess.run(["git", "ls-tree", "--name-only", "HEAD", "src/core/"], cwd=ROOT, capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stderr[-400:]
    return sorted(p for p in done.stdout.split() if re.fullmatch(r"src/core/verify_table_[a-z]+\.mojo", p))


_GENERATED = {}
#: the generator's lanes (each with its "table" and its statements, "lines") and unit names, set by `_generated`
_LANES = []
_UNITS = []


def _generated():
    """{repository-relative path: text} of every file the generator writes from the repository's inputs (no reference
    files), computed once."""
    if not _GENERATED:
        conformance, function_conformance = table.load_conformance()
        manifest = json.loads(table.MANIFEST.read_text())
        references = table.load_references()[0]
        internal = json.loads(table.INTERNAL.read_text()).get("estimators") or ()  # audit w513a: as main reads it
        files, lanes, _rows, units = table.table_text(conformance, function_conformance, manifest, references, internal)
        _LANES.extend(lanes)
        _UNITS.extend(units)
        _GENERATED.update({str(p.relative_to(ROOT)): t for p, t in files.items()})
    return _GENERATED


def _is_unit_table(rel):
    return re.fullmatch(r"src/core/verify_table_[a-z]+\.mojo", rel) is not None


# ---- the proof

def test_pair_form_gives_the_committed_old_tables():
    # ONE-SHOT (lane verify-compact): runs while HEAD still holds the old two-line tables. HEAD's tables must be the
    # old generator's output of the same inputs (gen_verify_table.py --check clean at HEAD before the regeneration).
    old_tables = _committed_unit_tables()
    if not any(any(_OLD_PAIR.match(x) or x.startswith("    lane.fit_form = ") for x in _committed(p).split("\n"))
               for p in old_tables):
        pytest.skip("one-shot: the committed tables are already the pair form (the proof ran before that commit)")
    generated = _generated()
    assert sorted(p for p in generated if _is_unit_table(p)) == old_tables
    old_total = new_total = 0
    for rel, new_text in sorted(generated.items()):
        old_text = _committed(rel)
        if not _is_unit_table(rel):
            assert new_text == old_text, "%s: not a unit table, must be byte-identical" % rel
            continue
        old_lines, new_lines = old_text.split("\n"), new_text.split("\n")
        assert not _drop_helpers(old_lines)[1], "%s: the committed table already has pair helpers" % rel
        assert HELPER_IMPORT not in old_lines, "%s: the committed table already imports the pair helpers" % rel
        assert new_lines.count(HELPER_IMPORT) == 1, "%s: the helpers' import line missing" % rel
        old, new = _canon(old_text), _canon(new_text)
        assert old == old_lines  # the old form has nothing to expand
        # EQUALITY OF THE EXPANDED CONTENT: every lane's every field, list element (in order), fixture and fit form
        for i, (a, b) in enumerate(zip(old, new)):
            assert a == b, "%s: line %d differs:\n old %s\n new %s" % (rel, i + 1, a[:300], b[:300])
        assert len(old) == len(new), "%s: %d lines expanded, %d old" % (rel, len(new), len(old))
        # the reuse key's inputs: the same class-name literals (capi_split.py TABLE_NAME_RE)
        assert set(_NAME_LIT.findall(old_text)) == set(_NAME_LIT.findall(new_text)), rel
        # the saving: each helper call or six-argument constructor saved one line, the import line costs one; a table
        # with no pair (the evidence table has no lanes) is one line longer, every other one shorter
        saved = len(new) - (len(new_lines) - 1)
        assert len(new_lines) == len(old_lines) - saved + 1, rel
        if saved > 1:
            assert len(new_lines) < len(old_lines), rel
        old_total += len(old_lines)
        new_total += len(new_lines)
    assert new_total < old_total, (new_total, old_total)


# ---- lane w55-fn-verify-tables (2026-12-13): THE PACKED TABLES. A unit table is one packed row a lane
# (tools/ops/packed_rows.py) made of the lane's statements (`lane_lines`, still the pair form: the statement form is
# the generator's intermediate form, no longer compiled). THE PROOF, independent of the packer: `_statement_tree`
# below reads a lane's STATEMENTS with its own small interpreter (its own expression reader, its own expansion of the
# pair helpers by HELPER_TEXT's bodies) into the tree the packed row must unpack to; the packed row is read with the
# Python mirror of the Mojo reader and of the decoder's layout (`LanePacking.unpacked`). Two tests compare them:
#   - test_packed_rows_give_the_committed_statement_tables (ONE-SHOT, while HEAD still holds the statement tables:
#     the orchestrator regenerates, runs this, then commits): every lane of every COMMITTED table, read from the
#     committed file, is the tree of the generated packed row at the same place;
#   - test_packed_rows_unpack_to_their_statements (durable): the same for the statements the generator writes now.

_LANE_HEAD = re.compile(r"^def _lane_(\d+)\(\) raises -> VerifyLane:$")
_ROW_CONST = re.compile(r'^comptime _R(\d+): StaticString = (".*")$', re.M)
_POOL_CONST = re.compile(r'^comptime _P(\d+): StaticString = (".*")$', re.M)
_ROW_PLACE = re.compile(r"return packed_text\(_R(\d+), _P(\d+)\)")
_LIST_HELPERS = ("_f64", "_i64", "_ints", "_shape", "_texts")
_VALUE_KINDS = {"SCHEMA_VALUE_INT": "int", "SCHEMA_VALUE_FLOAT": "float", "SCHEMA_VALUE_BOOL": "bool",
                "SCHEMA_VALUE_TEXT": "text", "SCHEMA_VALUE_NONE": "none", "SCHEMA_VALUE_ARRAY": "array"}
_VALUE_BUILDERS = {"_integers_value": "integers", "_texts_value": "texts", "_dict_value": "dict",
                   "_tree_value": "tree", "schema_bytes_value_hex": "bytes",
                   "_shaped_value": "shaped"}   # lane w560: (float64 views, exact integers, shape, dtype)
_RECORDS = ("VerifyCall", "VerifyMake", "VerifyGrid")


class _ZerosMark:
    def __init__(self, count):
        self.count = count


def _plain(node):
    """An expression of a lane statement as a Python value (this file's own reading: no generator code)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_plain(node.operand)
    if isinstance(node, ast.List):
        return [_plain(e) for e in node.elts]
    if isinstance(node, ast.Name):
        return {"VERIFY_KIND_ESTIMATOR": 0, "VERIFY_KIND_FUNCTION": 1}[node.id]
    assert isinstance(node, ast.Call), ast.dump(node)[:200]
    if isinstance(node.func, ast.Subscript):  # List[T]() / List[Float64](length=n, fill=0.0)
        if not node.keywords:
            return []
        given = {kw.arg: _plain(kw.value) for kw in node.keywords}
        assert set(given) == {"length", "fill"} and given["fill"] == 0.0, given
        return _ZerosMark(given["length"])
    name = node.func.id
    if name == "_bits64":
        return struct.unpack("<d", struct.pack("<Q", _plain(node.args[0])))[0]
    if name in ("String", "Int", "Int64", "UInt64") + _LIST_HELPERS:
        return _plain(node.args[0])
    if name in ("Float64", "Float32"):
        return float(_plain(node.args[0]))
    raise AssertionError("no reading of %s" % ast.unparse(node)[:120])


def _typed(node):
    """The value of an append / assignment's right side as the packed row's mirror shows it: a SchemaValue, a
    VerifyArray and a VerifyRef as their tuples (tools/ops/gen_verify_table.py `LanePacking._read_*`), a record
    constructed in place, else the plain value."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name, args = node.func.id, node.args
        if name == "SchemaValue":
            if len(args) == 1:
                items = _plain(args[0])
                return ("zeros", items.count) if isinstance(items, _ZerosMark) else ("numbers", [float(x) for x in items])
            kind = _VALUE_KINDS[args[0].id]
            if kind == "int":
                return ("int", _plain(args[2]))
            if kind == "float":
                return ("float", float(_plain(args[1])))
            if kind == "bool":
                return ("bool", _plain(args[1]) == 1.0)
            if kind == "text":
                return ("text", _plain(args[2]))
            if kind == "none":
                return ("none",)
            items, cols = _plain(args[1]), _plain(args[2])
            if isinstance(items, _ZerosMark) and cols == 0:
                return ("zero_array", items.count)
            if isinstance(items, _ZerosMark):
                items = [0.0] * items.count
            return ("array", [float(x) for x in items], cols)
        if name in _VALUE_BUILDERS:
            parts = [_plain(a) for a in args]
            if name in ("_dict_value", "_tree_value"):
                parts[1] = [float(x) for x in parts[1]]
            if name == "_shaped_value":
                parts[0] = [float(x) for x in parts[0]]
            return (_VALUE_BUILDERS[name],) + tuple(parts)
        if name == "VerifyArray":
            hexed = args[3].args[0].args[0].value  # verify_hex_bytes(String("<hex>"))
            return ("array", _plain(args[0]), _plain(args[1]), _plain(args[2]), bytes.fromhex(hexed))
        if name == "VerifyRef":
            return ("ref", _plain(args[0]), _plain(args[1]), _plain(args[2]), _plain(args[3]))
    return _plain(node)


def _pair_value(letter, node):
    """The SchemaValue a pair helper builds from its argument (HELPER_TEXT's bodies), as the mirror shows one."""
    if letter == "v":
        return _typed(node)
    if letter == "i":
        return ("int", _plain(node))
    if letter == "f":
        return ("float", float(_plain(node)))
    if letter == "b":
        return ("bool", _plain(node))
    assert letter == "t", letter
    return ("text", _plain(node))


def _statement_tree(lines):
    """A lane's statements (`def _lane_k` .. `return lane^`, the pair form) as the tree its packed row unpacks to:
    ("VerifyLane", [name, kind, "", gpu_only, fixture, fit_form], [(field, value)]) with nested records the same."""
    nodes, opened = {}, None

    def ops_of(owner):
        return nodes[owner][2]

    for line in lines:
        s = line.strip()
        if not s or s.startswith(("def ", "return ")):
            continue
        made = re.match(r"^var (\w+) = (\w+)\((.*)\)$", s)
        if made:
            call = ast.parse("%s(%s)" % (made.group(2), made.group(3)), mode="eval").body
            head = [_plain(a) for a in call.args]
            if made.group(2) == "VerifyLane":
                head = (head + [0, 0])[:6]  # a function lane's four-argument constructor: fixture 0, fit form 0
            nodes[made.group(1)] = (made.group(2), head, [])
            continue
        moved = re.match(r"^(\w+)\.(\w+)\.append\((\w+)\^\)$", s)
        if moved:
            ops_of(moved.group(1)).append((moved.group(2), nodes.pop(moved.group(3))))
            continue
        stmt = ast.parse(s).body[0]
        if isinstance(stmt, ast.Assign):
            owner, name = stmt.targets[0].value.id, stmt.targets[0].attr
            value = stmt.value
            elements = (value.args[0] if isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                        and value.func.id in _LIST_HELPERS else value)
            if isinstance(elements, ast.List):  # a list assigned whole: one op an element
                key = "@fit_weight" if name == "fit_weights" else name
                ops_of(owner).extend((key, _typed(e)) for e in elements.elts)
            else:
                ops_of(owner).append((name, _typed(value)))
            continue
        call = stmt.value
        if isinstance(call.func, ast.Attribute):  # owner.field.append(value)
            target = call.func.value
            value = call.args[0]
            if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in _RECORDS):
                shown = (value.func.id, [_plain(a) for a in value.args], [])
            else:
                shown = _typed(value)
            ops_of(target.value.id).append((target.attr, shown))
            continue
        helper = call.func.id  # a pair helper: the key, then the value (HELPER_TEXT)
        assert re.fullmatch(r"_k[vifbtnc]", helper), s[:200]
        keys, values = call.args[0], call.args[1]
        ops_of(keys.value.id).append((keys.attr, _plain(call.args[2])))
        if helper == "_kc":
            ops_of(values.value.id).append((values.attr, _plain(call.args[3])))
        elif helper == "_kn":
            ops_of(values.value.id).append((values.attr, ("none",)))
        else:
            ops_of(values.value.id).append((values.attr, _pair_value(helper[2], call.args[3])))
    assert list(nodes) == ["lane"], sorted(nodes)
    return nodes["lane"]


def _exact(tree):
    """A tree with every float as its IEEE word and every bool marked (a NaN equals itself; True is not 1)."""
    if isinstance(tree, bool):
        return ("bool!", tree)
    if isinstance(tree, float):
        return ("f64!", struct.unpack("<Q", struct.pack("<d", tree))[0])
    if isinstance(tree, (list, tuple)):
        return tuple(_exact(x) for x in tree)
    return tree


def _packed_lanes(text):
    """[(row, pool)] of a generated packed unit table, in lane order, read from its TEXT (the string constants and
    the dispatch's `packed_text(_R<k>, _P<g>)` lines; a packed literal's escapes are Python's)."""
    rows = {int(k): ast.literal_eval(v) for k, v in _ROW_CONST.findall(text)}
    pools = {int(g): ast.literal_eval(v) for g, v in _POOL_CONST.findall(text)}
    place = {int(k): int(g) for k, g in _ROW_PLACE.findall(text)}
    assert sorted(rows) == list(range(len(rows))) and sorted(place) == sorted(rows)
    return [(rows[k], pools[place[k]]) for k in range(len(rows))]


def _statement_lanes(text):
    """The lanes of a STATEMENT-form unit table (its `_lane_<k>` functions' lines), in lane order."""
    lanes, current = [], None
    for line in text.split("\n"):
        head = _LANE_HEAD.match(line)
        if head:
            assert int(head.group(1)) == len(lanes)
            current = []
            lanes.append(current)
        elif current is not None:
            if line == "    return lane^":
                current = None
            else:
                current.append(line)
    return lanes


def _assert_same_lanes(rel, packing, packed, statements):
    assert len(packed) == len(statements), "%s: %d packed rows, %d lanes" % (rel, len(packed), len(statements))
    for k, ((row, pool), lines) in enumerate(zip(packed, statements)):
        got, want = _exact(packing.unpacked(row, pool)), _exact(_statement_tree(lines))
        assert got[:2] == want[:2], "%s lane %d: constructor %r, statements say %r" % (rel, k, got[:2], want[:2])
        for i, (a, b) in enumerate(zip(got[2], want[2])):
            assert a == b, "%s lane %d (%s): op %d is %s, statements say %s" % (
                rel, k, want[1][0], i, repr(a)[:300], repr(b)[:300])
        assert len(got[2]) == len(want[2]), "%s lane %d: %d ops packed, %d statements" % (
            rel, k, len(got[2]), len(want[2]))


def test_packed_rows_give_the_committed_statement_tables():
    # ONE-SHOT (lane w55-fn-verify-tables): runs while HEAD still holds the statement tables (the pair form). HEAD's
    # tables must be the old generator's output of the same inputs (gen_verify_table.py --check clean at HEAD before
    # the regeneration). Every lane of every committed table equals the generated packed row at the same place.
    old_tables = _committed_unit_tables()
    old_texts = {p: _committed(p) for p in old_tables}
    if not any("\ndef _lane_0() raises -> VerifyLane:" in text for text in old_texts.values()):
        pytest.skip("one-shot: the committed tables are already packed (the proof ran before that commit)")
    generated = _generated()
    assert sorted(p for p in generated if _is_unit_table(p)) == old_tables
    packing = table.LanePacking()
    for rel in old_tables:
        _assert_same_lanes(rel, packing, _packed_lanes(generated[rel]), _statement_lanes(old_texts[rel]))
        # the reuse key's inputs: the same class-name literals (capi_split.py TABLE_NAME_RE), now in the reach lines
        assert set(_NAME_LIT.findall(old_texts[rel])) == set(_NAME_LIT.findall(generated[rel])), rel
        assert len(generated[rel].split("\n")) < len(old_texts[rel].split("\n")) or "_lane_0" not in old_texts[rel], rel


def _data_lanes(data):
    """[(row, pool)] of a generated unit table DATA file (lane w591: tools/ops/verify_data.py, read by its own reader),
    in lane order."""
    _kind, _name, _sha, entries = VD.decode(data, "test")
    pools = [v.decode("utf-8") for t, v in entries if t == "pool"]
    out = []
    for t, v in entries:
        if t == "row":
            group, row = v.split(b"\n", 1)
            out.append((row.decode("utf-8"), pools[int(group)]))
    return out


def test_packed_rows_unpack_to_their_statements():
    # durable: every lane the generator writes now, its statements (the pair form) against its packed row, read from
    # the unit's DATA file (lane w591: no table is Mojo source any more)
    generated = _generated()
    packing = table.LanePacking()
    assert not any(_is_unit_table(rel) for rel in generated), "a compiled .mojo unit table is generated again"
    by_table = {}
    for lane in _LANES:
        by_table.setdefault(lane["table"], []).append(lane)
    assert _UNITS
    for t, unit in enumerate(_UNITS):
        rel = "python_capi/mojolearn_capi/models/verify_table_%s.rows" % unit
        lanes = by_table.get(t, [])
        data = generated[rel]
        kind, name, _sha, entries = VD.decode(data, rel)
        assert (kind, name) == ("table", unit), rel
        assert int(VD.one(entries, "lanes", rel)) == len(lanes), rel
        assert int(VD.one(entries, "layout", rel)) == packing.stamp, rel
        statements = [table.lane_lines(k, dict(lane, expected="")) for k, lane in enumerate(lanes)]
        _assert_same_lanes(rel, packing, _data_lanes(data), statements)
        # the reuse key's inputs: every class-name literal of the statements is in the table's reach entry
        reach = set(VD.lines(VD.one(entries, "reach", rel)))
        assert {n for lines in statements for n in _NAME_LIT.findall("\n".join(lines))} <= reach, rel
        for lines in statements:  # the statement form is still the pair form (one helper call a named value)
            assert not any(_OLD_PAIR.match(x) for x in lines), rel
    decoder = generated["src/core/verify_lane_decode.mojo"]
    assert "comptime VERIFY_LANE_LAYOUT = %d" % packing.stamp in decoder
    assert "def verify_lane_decode(row: PackedText) raises -> VerifyLane:" in decoder
    assert "v.fit_weights.append(Float32(r.next_float()))" in decoder and "verify_value_decode(r, owner)" in decoder


def test_onnx_lanes_keep_the_written_model_and_digest_its_outputs():
    # Read the lanes' statements (the generator's intermediate form; the tables hold their packed rows)
    # independently of the schema's call resolver.
    def lane_body(name):
        _generated()
        matches = ["\n".join(table.lane_lines(0, dict(lane, expected="")))
                   .split("\n", 2)[2].split("    return lane^", 1)[0]
                   for lane in _LANES if lane["name"] == name]
        assert len(matches) == 1, name
        return matches[0]

    sequential = lane_body("identity.onnx-port.sequential-write-read")
    # calls 0 .. 7: three layers, the loss and the optimizer made (configure's object form), configure, loss_and_grads,
    # apply_gradients
    assert 'call_8.function = String("exporters.onnx.write")' in sequential
    assert 'call_9.function = String("importers.onnx.read")' in sequential
    assert '_kc(call_10.ref_keys, call_10.ref_calls, String("source"), 9)' in sequential
    assert "call_11.on_call = 10" in sequential and "call_11.digest = True" in sequential

    direct = lane_body("identity.onnx-ext.forest.predict")
    loaded = lane_body("identity.onnx-ext.forest.write-load")
    assert 'call_1.function = String("exporters.onnx.write")' in loaded
    path = 'String("{verify_dir}/onnx-ext-forest.onnx")'
    assert '_kt(call_1.keys, call_1.values, String("path"), %s)' % path in loaded
    assert 'call_2.load_path = %s' % path in loaded
    assert 'call_2.load_as = String("RandomForestClassifier")' in loaded
    assert "call_3.on_call = 2" in loaded and "call_4.on_call = 2" in loaded
    assert 'lane.same_as = String("identity.onnx-ext.forest.predict")' in loaded
    for body, predict, proba in ((direct, 1, 2), (loaded, 3, 4)):
        assert 'call_%d = VerifyCall(String("predict"))' % predict in body
        assert 'call_%d = VerifyCall(String("predict_proba"))' % proba in body
        assert "call_%d.digest = True" % predict in body and "call_%d.digest = True" % proba in body
        assert re.findall(r"call_(\d+)\.tamper = True", body) == [str(proba)]


def test_verify_lane_overload_sets_the_two_fields():
    src = (ROOT / "src" / "core" / "verify_types.mojo").read_text()
    head = ("    def __init__(out self, var name: String, kind: Int, var expected: String, gpu_only: Bool, fixture: Int,\n"
            "                 fit_form: Int):\n")
    at = src.index(head)
    body = [x for x in src[at + len(head):].split("\n")[:8] if x.strip() and not x.strip().startswith(('"""', "An ",
                                                                                                     "tools/"))]
    assert body[:3] == ["        self = Self(name^, kind, expected^, gpu_only)", "        self.fixture = fixture",
                        "        self.fit_form = fit_form"], body[:4]


# ---- the forms, one by one

def _lines(kind, value, var="", owner="lane", **extra):
    return table.construct_value_lines(var, dict({"param": "p", "kind": kind, "value": value}, **extra), "w",
                                       owner=owner)


def test_construct_values_are_one_line_each():
    assert _lines("int", 20) == ['    _ki(lane.keys, lane.values, String("p"), 20)']
    assert _lines("float", 0.5, var="fit_") == ['    _kf(lane.fit_keys, lane.fit_values, String("p"), 0.5)']
    assert _lines("float", "inf") == ['    _kf(lane.keys, lane.values, String("p"), _bits64(UInt64(9218868437227405312)))']
    assert _lines("bool", True, owner="make_1") == ['    _kb(make_1.keys, make_1.values, String("p"), True)']
    assert _lines("bool", False, var="set_") == ['    _kb(lane.set_keys, lane.set_values, String("p"), False)']
    assert _lines("str", 'a"b', var="call_") == ['    _kt(lane.call_keys, lane.call_values, String("p"), String("a\\"b"))']
    assert _lines("None", None) == ['    _kn(lane.keys, lane.values, String("p"))']
    assert _lines("numbers", [1.0, 2.0]) == ['    _kv(lane.keys, lane.values, String("p"), SchemaValue(_f64([1.0, 2.0])))']
    for x in [_lines("int", -3), _lines("float", 1e-05), _lines("str", "KMeans"), _lines("array", [[1, 2]], cols=2)]:
        assert len(x) == 1 and len(_canon(x[0])) == 2


def test_function_values_are_one_line_each():
    f = table.function_value_lines
    assert f({"key": "k", "kind": "int", "integer": 7}, "w", owner="call_0") == [
        '    _ki(call_0.keys, call_0.values, String("k"), 7)']
    assert f({"key": "k", "kind": "bool", "integer": 1}, "w") == ['    _kb(lane.keys, lane.values, String("k"), True)']
    assert f({"key": "k", "kind": "none"}, "w") == ['    _kn(lane.keys, lane.values, String("k"))']
    assert f({"key": "k", "kind": "str", "text": "x"}, "w") == [
        '    _kt(lane.keys, lane.values, String("k"), String("x"))']


def test_a_function_value_may_be_a_dict_of_numeric_keys():
    # lane w1031: class_weight={0: 0.0, 1: 2.5}: no text keys, the keys then their numbers, the line a construct value of
    # the same kind writes
    given = [[0, 0.0], [1, 2.5]]
    want = ['    _kv(lane.keys, lane.values, String("p"), _dict_value(List[String](), _f64([0.0, 1.0, 0.0, 2.5]), '
            'List[String]()))']
    assert table.function_value_lines({"key": "p", "kind": "numeric_dict", "numeric_dict": given}, "w") == want
    assert _lines("numeric_dict", {"numeric_dict": given}) == want
    # a dict of text keys is written as before
    assert table.function_value_lines({"key": "p", "kind": "dict", "dict": {"a": 1.0}}, "w") == [
        '    _kv(lane.keys, lane.values, String("p"), _dict_value(_texts([String("a")]), _f64([1.0]), _texts([String("")])))']
    for bad in (None, [], {"0": 1.0}, [[0]], [[0, "a"]], [["0", 1.0]], [[0, True]], [[0, 1.0], [0.0, 2.0]]):
        with pytest.raises(table.TableError):
            table.function_value({"key": "p", "kind": "numeric_dict", "numeric_dict": bad}, "w")


def test_a_keyword_may_be_a_dict_of_text_keys():
    # lane w1373: {"make": "KNeighborsTransformer", "keywords": {"metric_params": {"w.0": 4.0, "w.1": 1.0}}}: the line a
    # construct value of the same kind writes
    given = {"w.0": 4.0, "kind": "a", "none": None}
    assert table.keyword_values({"p": given}, "w") == [{"param": "p", "kind": "dict", "value": given}]
    assert table.construct_value_lines("", table.keyword_values({"p": {"w.0": 4.0, "w.1": 1}}, "w")[0], "w") == [
        '    _kv(lane.keys, lane.values, String("p"), _dict_value(_texts([String("w.0"), String("w.1")]), _f64([4.0, 1.0]), '
        '_texts([String(""), String("")])))']
    # an empty dict, a nested one, a bool, and an object that is another form's word are refused as before
    for bad in ({}, {"a": {"b": 1.0}}, {"a": [1.0]}, {"a": True}, {"zeros": 3}, {"float": "much"}, {"integers": 1}):
        with pytest.raises(table.TableError):
            table.keyword_values({"p": bad}, "w")


def test_word_pairs_are_one_line_each():
    lines = table.fill_lines("make_0", {"method": "m", "fill": "nn3_ramp", "words": {"b": 2, "a": 1}}, "w")
    assert lines[2:] == ['    _kc(make_0.fill_keys, make_0.fill_values, String("a"), 1)',
                         '    _kc(make_0.fill_keys, make_0.fill_values, String("b"), 2)']
    assert table.ref_to_lines("call_1", "x", "$s", {"s": 3}, 0, "w") == [
        '    _kc(call_1.ref_keys, call_1.ref_calls, String("x"), 3)']
    assert _canon(lines[2]) == ['    make_0.fill_keys.append(String("a"))', "    make_0.fill_values.append(1)"]


def test_grid_candidates_keep_their_value_line():
    v = {"makes": [], "refs": [], "estimator": "GridSearchCV", "fit_method": "fit", "construct": [], "fit_keywords": [],
         "call": None, "fixture": "shared",
         "grid": [{"dict": 0, "key": "alpha", "values": [{"param": "", "kind": "float", "value": 0.1},
                                                        {"param": "", "kind": "int", "value": 2}]}]}
    lines = table.verify_lane_lines(v, "GridSearchCV")
    assert '    grid_0.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 0.1, String("")))' in lines
    assert '    grid_0.values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(2), String("")))' in lines


def test_estimator_lane_constructor_carries_fixture_and_fit_form():
    lane = {"name": "Ridge", "kind": 0, "expected": "", "gpu_only": False, "fixture": 3, "fit_form": 1,
            "before_fit": True, "lines": []}
    out = table.lane_lines(0, lane)
    assert out[1] == '    var lane = VerifyLane(String("Ridge"), VERIFY_KIND_ESTIMATOR, String(""), False, 3, 1)'
    assert out[2] == "    lane.before_fit = True"
    fn = dict(lane, name="linalg.solve", kind=1)
    assert table.lane_lines(0, fn)[1] == \
        '    var lane = VerifyLane(String("linalg.solve"), VERIFY_KIND_FUNCTION, String(""), False)'
    assert _canon("\n".join(out))[1:4] == [
        '    var lane = VerifyLane(String("Ridge"), VERIFY_KIND_ESTIMATOR, String(""), False)',
        "    lane.fixture = 3", "    lane.fit_form = 1"]


def test_set_params_arm_reads_the_pair_line():
    v = {"makes": [], "refs": [], "estimator": "Ridge", "fit_method": "fit", "construct": [], "grid": [],
         "fit_keywords": [], "call": None, "fixture": "shared",
         "set_params": [{"param": "alpha", "kind": "float", "value": 2.0}]}
    lines = table.verify_lane_lines(v, "Ridge")
    assert '    _kf(lane.set_keys, lane.set_values, String("alpha"), 2.0)' in lines
    arms = table.lane_arms({"kind": 0, "src": v, "lines": lines, "gpu_only": False})
    assert "set_params" in arms
