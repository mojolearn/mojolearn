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
import importlib.util
import json
import re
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


def _generated():
    """{repository-relative path: text} of every file the generator writes from the repository's inputs (no reference
    files), computed once."""
    if not _GENERATED:
        conformance, function_conformance = table.load_conformance()
        manifest = json.loads(table.MANIFEST.read_text())
        references = table.load_references()[0]
        files = table.table_text(conformance, function_conformance, manifest, references)[0]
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


def test_emitted_tables_are_the_pair_form():
    # durable: needs no old file
    generated = _generated()
    units = [rel for rel in generated if _is_unit_table(rel)]
    assert units
    types_lines = (ROOT / "src" / "core" / "verify_types.mojo").read_text().split("\n")
    helpers = _drop_helpers(types_lines)[1]
    assert "\n".join(helpers) + "\n" == HELPER_TEXT, "core/verify_types.mojo: the pair helpers' bodies changed"
    for rel in units:
        text = generated[rel]
        lines = text.split("\n")
        rest, own = _drop_helpers(lines)
        assert not own, "%s: defines a pair helper of its own (core/verify_types.mojo defines them once)" % rel
        assert lines.count(HELPER_IMPORT) == 1, "%s: imports the pair helpers by the one line" % rel
        assert not any(_OLD_PAIR.match(x) for x in rest), rel
        assert not any(x.startswith(("    lane.fixture = ", "    lane.fit_form = ")) for x in rest), rel
        expanded = _canon(text)  # every helper call reads and expands
        assert not any(re.search(r"\b_k[vifbtnc]\(", x) for x in expanded), rel
        for x in rest:
            m = _LANE_CTOR.match(x)
            if m:
                args = _split_args(m.group(1))
                assert len(args) == (6 if args[1] == "VERIFY_KIND_ESTIMATOR" else 4), x[:200]


def test_onnx_lanes_keep_the_written_model_and_digest_its_outputs():
    # The historical two-line table is unnecessary for this check. Read the
    # generated instruction bodies independently of the schema's call resolver.
    def lane_body(name):
        needle = 'var lane = VerifyLane(String("%s"),' % name
        matches = [source.split(needle, 1)[1].split("    return lane^", 1)[0]
                   for path, source in _generated().items() if _is_unit_table(path) and needle in source]
        assert len(matches) == 1, name
        return matches[0]

    sequential = lane_body("identity.onnx-port.sequential-write-read")
    assert 'call_6.function = String("exporters.onnx.write")' in sequential
    assert 'call_7.function = String("importers.onnx.read")' in sequential
    assert '_kc(call_8.ref_keys, call_8.ref_calls, String("source"), 7)' in sequential
    assert "call_9.on_call = 8" in sequential and "call_9.digest = True" in sequential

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
