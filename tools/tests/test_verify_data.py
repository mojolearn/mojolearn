# SPDX-License-Identifier: Apache-2.0
"""lane w591 (2026-12-21; AGENTS.md part 5 "Compilation and verification are untangled"): THE VERIFY'S TABLES ARE
DATA. tools/ops/verify_data.py (the format, the one Python reader and writer) and core/verify_data.mojo (the one Mojo
reader) agree; no product library compiles a verify table (no unit root, no split form and no core module imports
one, and no generated .mojo table is left); the committed data index and tables agree with each other; a cut or
altered file is refused in words. Pure reads; no build, no core.

    python3 -m pytest -q tools/tests/test_verify_data.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
SRC = ROOT / "src"
MOJO = SRC / "core" / "verify_data.mojo"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VD = _load("verify_data")


def test_a_file_round_trips_and_an_altered_or_cut_one_is_refused():
    data = VD.encode("table", "linear", [("unit", "linear"), ("pool", "s3:abc"), ("row", "0\ni1;s3:x."),
                                         ("reach", "Ridge\nLasso")])
    kind, name, sha, entries = VD.decode(data, "t")
    assert (kind, name) == ("table", "linear") and VD.body_sha(data) == sha
    assert entries == [("unit", b"linear"), ("pool", b"s3:abc"), ("row", b"0\ni1;s3:x."), ("reach", b"Ridge\nLasso")]
    with pytest.raises(VD.DataError, match="altered or cut short"):
        VD.decode(data.replace(b"Ridge", b"Ridgf"), "t")
    with pytest.raises(VD.DataError, match="altered or cut short"):
        VD.decode(data[:-3], "t")
    with pytest.raises(VD.DataError, match="header"):
        VD.decode(b"not a verify file\n", "t")


def test_the_mojo_reader_names_the_same_format():
    text = MOJO.read_text()
    assert 'comptime _MAGIC = "%s"' % VD.MAGIC.decode() in text
    assert 'comptime _VERSION = "%d"' % VD.VERSION in text
    assert 'comptime VERIFY_INDEX_FILE = "%s"' % VD.INDEX_NAME in text
    prefix, suffix = VD.TABLE_NAME.split("%s")
    assert 'comptime _TABLE_PREFIX = "%s"' % prefix in text and 'comptime _TABLE_SUFFIX = "%s"' % suffix in text
    gen = (OPS / "gen_verify_table.py").read_text()
    for width, name in ((VD.TABLE_DIGITS, "_PLACE_TABLE"), (VD.AT_DIGITS, "_PLACE_AT"), (64, "_REFERENCE"), (3, "_FAMILY"),
                        (5, "_OWNER")):
        assert "comptime %s = %d\n" % (name, width) in text, name
    assert "comptime _PLACE = _PLACE_TABLE + _PLACE_AT\n" in text and VD.PLACE_WIDTH == VD.TABLE_DIGITS + VD.AT_DIGITS
    assert "REFERENCE_WIDTH = 64" in gen and "FAMILY_WIDTH = 3" in gen and "OWNER_WIDTH = 5" in gen
    # every read of a lane's place is by those words: the table's digits twice (the load's count, `verify_lane_table`), the
    # number's once (`verify_lane_at`)
    assert text.count("places + _PLACE * k, _PLACE_TABLE, where)") == 1
    assert text.count("places + _PLACE * which, _PLACE_TABLE)") == 1
    assert text.count("places + _PLACE * which + _PLACE_TABLE, _PLACE_AT)") == 1
    assert text.count("places + ") == 3


def test_a_lanes_place_holds_a_table_past_ninety_nine_and_refuses_what_does_not_fit():
    assert VD.place_word(7, 12) == "000700012" and VD.place_word(119, 0) == "011900000"
    assert VD.place_word(9999, 99999) == "999999999"
    for table, at, words in ((10000, 0, "a lane's table is 10000; the index holds 4 digits of it"),
                             (0, 100000, "a lane's number in its table is 100000; the index holds 5 digits of it"),
                             (-1, 0, "a lane's table is -1")):
        with pytest.raises(VD.DataError, match=words):
            VD.place_word(table, at)


def test_an_index_of_a_hundred_and_twenty_tables_reads_back_every_lanes_place(tmp_path):
    # one lane a unit, two in the last: a reader of two digits would put unit 100's lane in table 1 (0100 cut to 01)
    units = ["u" + chr(97 + k // 26) + chr(97 + k % 26) for k in range(120)]
    tests = {u: [(u + ".first", 0)] for u in units}
    tests[units[119]].append(("last.second", 0))
    ix = VD.index(_models(tmp_path, tests, FIXTURES))
    assert ix["places"] == [(k, 0) for k in range(120)] + [(119, 1)]
    lanes = VD.unit_lanes(tmp_path)
    assert lanes[units[100]] == [units[100] + ".first"] and lanes[units[1]] == [units[1] + ".first"]
    assert lanes[units[119]] == [units[119] + ".first", "last.second"]
    # an index whose places are of another width (the two-digit form's seven) is refused, never cut into other numbers
    _k, _n, _s, entries = VD.decode((tmp_path / VD.INDEX_NAME).read_bytes(), "t")
    short = VD.encode("index", "index", [(t, b"0000000" * 121 if t == "places" else v) for t, v in entries])
    with pytest.raises(VD.DataError, match="'places' holds 847 bytes, not 9 for each of 121 lanes"):
        VD.index_of(short, "t")


_TABLE_IMPORT = re.compile(r"^\s*(from|import)\s+core\.(verify_table\w*|verify_lanes|verify_fixtures|verify_data)\b",
                           re.M)


def test_no_product_library_compiles_a_verify_table():
    # the decisive check of the lane: no unit root, no front split form imports a table, the index or the reader;
    # no generated .mojo table, index, fixture or lanes form is left in the tree; no unit answers a verify ask
    split = SRC / "capi" / "split"
    for path in sorted(split.rglob("*.mojo")):
        text = path.read_text()
        assert not _TABLE_IMPORT.search(text), path
        assert "SPLIT_OP_VERIFY" not in text, path
    leftovers = sorted(p.name for p in (SRC / "core").glob("verify_table*.mojo"))
    leftovers += [p.name for p in (SRC / "core" / "verify_fixtures.mojo", SRC / "core" / "verify_lanes.mojo",
                                   split / "front" / "core" / "verify_lanes.mojo") if p.exists()]
    assert leftovers == []
    doc = json.loads((OPS / "capi_units.json").read_text())
    assert not any("verify_lanes" in k for k in doc["front"]["overlay"])
    # the reader is imported by the front's verify modules only (core/core_verify.mojo and its documents and runs)
    importers = sorted(p.relative_to(SRC).as_posix() for p in SRC.rglob("*.mojo")
                       if re.search(r"^from core\.verify_data import", p.read_text(errors="replace"), re.M))
    # audit w591a: exactly the verify's own modules (no product module, so no fit, predict, transform or function
    # call can reach the loader) and the reader's native check
    assert importers == ["checks/native_tests/verify_data_check.mojo", "core/core_verify.mojo",
                         "core/verify_conformance.mojo", "core/verify_documents.mojo", "core/verify_run.mojo"], importers
    seal_importers = sorted(p.relative_to(SRC).as_posix() for p in SRC.rglob("*.mojo")
                            if re.search(r"^from core\.verify_seal import", p.read_text(errors="replace"), re.M))
    assert seal_importers == ["core/verify_data.mojo"], seal_importers


def test_the_committed_index_and_tables_agree():
    # audit w591a: never skipped: the data files are committed (python3 tools/ops/gen_verify_table.py writes them);
    # a tree without them ships a verify that refuses every question
    ix = VD.index()
    assert len(ix["names"]) == ix["lanes"] and len(set(ix["names"])) == ix["lanes"]
    per = {u: VD.table(u) for u in ix["tables"]}
    assert sum(t["lanes"] for t in per.values()) == ix["lanes"]
    assert {u: t["sha"] for u, t in per.items()} == ix["table_sha"]
    assert all(t["layout"] == ix["layout"] for t in per.values())
    for u, t in per.items():
        assert len(t["rows"]) == t["lanes"] == len(VD.unit_lanes()[u]), u
        assert all(0 <= g < len(t["pools"]) for g, _row in t["rows"]), u
    # every package carries them: the wheel's data list names the index and every table (lane w1214 moved the list out of
    # capi_wheel.py, a file of every key, into package_parts.py, which the wheel's pack and audit read)
    assert "VD.packaged_names(ADAPTER / \"models\")" in (OPS / "package_parts.py").read_text()
    assert "PACKAGE_DATA = PP.DATA" in (OPS / "capi_wheel.py").read_text()
    assert set(VD.packaged_names()) == {"models/" + VD.INDEX_NAME} | {"models/" + VD.table_name(u) for u in per}


def test_a_units_slice_moves_with_its_own_lanes_only():
    def index(names_by_unit):
        names, places = [], []
        units = list(names_by_unit)
        for t, u in enumerate(units):
            for k, n in enumerate(names_by_unit[u]):
                names.append(n)
                places.append((t, k))
        n = len(names)
        return {"names": names, "tables": units, "places": places,
                "estimators": n, "families": [-1] * n, "owners": [-1] * n, "twins": [-1] * n, "quick": [False] * n,
                "references": [""] * n}
    before = index({"linear": ["Ridge", "Lasso"], "trees": ["Forest"]})
    after = index({"linear": ["Ridge", "Lasso", "ElasticNet"], "trees": ["Forest"]})
    assert VD.unit_slice(before, "trees") == VD.unit_slice(after, "trees")
    assert VD.unit_slice(before, "linear") != VD.unit_slice(after, "linear")


# ---- THE FIXTURES PER UNIT (lane w1111): a unit's row key holds the fixtures its own tests name

def _cells(text):
    return "s%d:%s" % (len(text), text)


def _models(directory, tests, fixtures, owners=None, broken=(), twins=(), carried=None, references=None):
    """An index and its tables written into DIRECTORY: TESTS {unit: [(test, the fixture number its row names)]}, FIXTURES
    [(name, its first value)], OWNERS {rider: owner}, BROKEN the tests whose row is of another layout, TWINS {test: the
    test its digest is compared with} (None: an index written before that entry), CARRIED {test: a text its row holds
    after the constructor's words, as a file it carries is, or a tuple of them}, REFERENCES {test: its digest in the index}."""
    more = {name: (text,) if isinstance(text, str) else text for name, text in (carried or {}).items()}
    units, names, places = list(tests), [], ""
    for t, u in enumerate(units):
        for at, (name, _which) in enumerate(tests[u]):
            names.append(name)
            places += VD.place_word(t, at)
    shas = []
    for u in units:
        # each row: the stamp, then VerifyLane's constructor words (the first test's name through the pool, as a shared one)
        rows = [("row", "0\ni%d;%si0;s0:i0;i%d;i1;%s." % (8 if name in broken else 9, "t0;" if k == 0 else _cells(name), which,
                                                         "i39;" + "".join(map(_cells, more[name])) if name in more else ""))
                for k, (name, which) in enumerate(tests[u])]
        data = VD.encode("table", u, [("unit", u), ("layout", "9"), ("lanes", str(len(tests[u]))), ("reach", ""),
                                      ("pool", _cells(tests[u][0][0]))] + rows)
        (directory / VD.table_name(u)).write_bytes(data)
        shas.append("%s %s" % (u, VD.body_sha(data)))
    n = len(names)
    other = lambda named: "".join("%05d" % names.index(named[x]) if x in named else "-----" for x in names)
    (directory / VD.INDEX_NAME).write_bytes(VD.encode("index", "index", [
        ("schema", "1"), ("layout", "9"), ("lanes", str(n)), ("estimators", str(n)), ("names", "\n".join(names)),
        ("tables", "\n".join(units)), ("library", "\n".join(units)), ("places", places),
        ("references", "".join((references or {}).get(x, "-" * 64) for x in names)),
        ("families", "---" * n), ("owners", other(owners or {})), ("quick", "0" * n), ("table_sha", "\n".join(shas)),
        ("fixture_count", str(len(fixtures)))]
        + ([("twins", other(dict(twins)))] if twins is not None else [])
        + [("fixture", VD.fixture_entry(name, 1, 1, 1, [value], [0.0], [0])) for name, value in fixtures]))
    return directory


TESTS = {"linear": [("Ridge", 0), ("Lasso", 1)], "trees": [("Forest", 0)], "signal": [("SHT", 2)]}
FIXTURES = [("shared", 1.0), ("counts", 2.0), ("fields", 3.0), ("spare", 4.0)]


def _verify_words(directory):
    """{unit: what its row key holds of the index and the fixtures} (capi_split.verify_keys and verdict_table.verify_part
    hash these two)."""
    ix = VD.index(directory)
    return {u: (VD.unit_slice(ix, u), VD.fixtures_sha(ix)) for u in ix["tables"]}


def _moved(a, b):
    return sorted(u for u in a if a[u] != b[u])


def test_a_changed_fixture_moves_exactly_the_units_whose_tests_name_it(tmp_path):
    before = _verify_words(_models(tmp_path, TESTS, FIXTURES))
    for which, moved in ((0, ["linear", "trees"]), (1, ["linear"]), (2, ["signal"])):
        changed = [(name, value + (k == which)) for k, (name, value) in enumerate(FIXTURES)]
        assert _moved(before, _verify_words(_models(tmp_path, TESTS, changed))) == moved, which


def test_a_fixture_no_test_names_and_a_file_the_code_opens_move_every_key(tmp_path):
    before = _verify_words(_models(tmp_path, TESTS, FIXTURES))
    changed = FIXTURES[:3] + [("spare", 5.0)]
    assert _moved(before, _verify_words(_models(tmp_path, TESTS, changed))) == sorted(TESTS)
    _models(tmp_path, TESTS, FIXTURES)
    (tmp_path / "net.onnx").write_bytes(b"one")
    with_file = _verify_words(tmp_path)
    assert _moved(before, with_file) == sorted(TESTS)
    (tmp_path / "net.onnx").write_bytes(b"two")
    assert _moved(with_file, _verify_words(tmp_path)) == sorted(TESTS)
    (tmp_path / "NET-NOTICE.txt").write_text("a licence notice is read by no code")
    assert [name for name, _blob in VD.shared_files(tmp_path)] == ["net.onnx"]


def test_an_added_test_adds_its_fixture_to_its_units_key(tmp_path):
    before = _verify_words(_models(tmp_path, TESTS, FIXTURES))
    tests = dict(TESTS, trees=TESTS["trees"] + [("Boosted", 1)])
    after = _verify_words(_models(tmp_path, tests, FIXTURES))
    assert _moved(before, after) == ["trees"]
    assert VD.fixture_reads(VD.index(tmp_path)) == {"linear": {0, 1}, "trees": {0, 1}, "signal": {2}}
    # and from then on a change of that fixture moves the unit too
    changed = [FIXTURES[0], ("counts", 9.0)] + FIXTURES[2:]
    assert _moved(after, _verify_words(_models(tmp_path, tests, changed))) == ["linear", "trees"]


def test_a_unit_whose_rows_do_not_read_holds_every_fixture(tmp_path):
    every = {0, 1, 2, 3}
    ix = VD.index(_models(tmp_path, TESTS, FIXTURES, broken=("Forest",)))   # another layout's row
    assert VD.fixture_reads(ix) == {"linear": {0, 1}, "trees": every, "signal": {2}}
    assert ix["named"] == {0, 1, 2}   # what it could not read is no other unit's reason to leave a fixture out
    before = _verify_words(tmp_path)
    changed = FIXTURES[:2] + [("fields", 9.0)] + FIXTURES[3:]
    assert _moved(before, _verify_words(_models(tmp_path, TESTS, changed, broken=("Forest",)))) == ["signal", "trees"]
    _models(tmp_path, TESTS, FIXTURES)
    (tmp_path / VD.table_name("linear")).unlink()   # no table file
    assert VD.fixture_reads(VD.index(tmp_path))["linear"] == every
    # an index read from its bytes alone, with no table beside it: every fixture is in every key
    data = (tmp_path / VD.INDEX_NAME).read_bytes()
    bare = VD.index_of(data, "t")
    assert VD.fixture_reads(bare) == {}
    assert VD.fixtures_sha(bare) != VD.fixtures_sha(dict(VD.index_of(data, "t"), fixtures=bare["fixtures"][:3]))


def test_a_rider_reads_its_owners_fixture(tmp_path):
    tests = dict(TESTS, trees=[("Forest", 0), ("Forest score", 0)])
    owners = {"Forest score": "SHT"}
    before = _verify_words(_models(tmp_path, tests, FIXTURES, owners=owners))
    assert VD.fixture_reads(VD.index(tmp_path))["trees"] == {0, 2}
    changed = FIXTURES[:2] + [("fields", 9.0)] + FIXTURES[3:]
    assert _moved(before, _verify_words(_models(tmp_path, tests, changed, owners=owners))) == ["signal", "trees"]


def test_a_test_compared_with_another_units_test_holds_that_ones_row_and_fixture(tmp_path):
    # audit w1111a: the core runs the test a "same_as" names for the comparison (core/core_verify.mojo `_same_as_pass`), so
    # a verdict of trees depends on signal's row and on the fixture that row names; until then neither was in trees' key
    twins = {"Forest": "SHT"}
    words = lambda **k: _verify_words(_models(tmp_path, TESTS, k.pop("fixtures", FIXTURES), twins=twins, **k))
    before = words()
    assert VD.twins_elsewhere(VD.index(tmp_path), "trees") == {3} and VD.fixture_reads(VD.index(tmp_path))["trees"] == {0, 2}
    assert _moved(before, words(fixtures=FIXTURES[:2] + [("fields", 9.0)] + FIXTURES[3:])) == ["signal", "trees"]
    # the other test's own row: its unit's key holds it by the table's sha256, trees' by the row
    assert _moved(before, words(carried={"SHT": "a longer text"})) == ["trees"]
    # one in the same unit is in the table already; one the index does not know is every table and every fixture
    twins = {"Ridge": "Lasso"}
    words()
    assert VD.twins_elsewhere(VD.index(tmp_path), "linear") == frozenset()
    old = _verify_words(_models(tmp_path, TESTS, FIXTURES, twins=None))
    assert VD.fixture_reads(VD.index(tmp_path)) == {u: {0, 1, 2, 3} for u in TESTS}
    assert _moved(old, _verify_words(_models(tmp_path, TESTS, FIXTURES, twins=None, carried={"SHT": "x"}))) == sorted(TESTS)
    # and the core's one place of the comparison is the one this section was written from
    core = (SRC / "core" / "core_verify.mojo").read_text()
    assert "_ask(verify_lane_find(other), VERIFY_ASK_RUN" in core[core.index("def _same_as_pass("):]


def test_a_test_that_runs_others_through_the_verify_holds_their_rows_and_fixtures(tmp_path):
    # audit w1114a: identity.w1076a.cross-check-two-tests names two tests of another unit, and its verdict is theirs
    def words(cells, fixtures=FIXTURES, twins=(), **others):
        return _verify_words(_models(tmp_path, TESTS, fixtures, twins=twins, carried=dict(others, Forest=cells)))

    def fixture(which):
        return [(name, value + 5.0 * (k == which)) for k, (name, value) in enumerate(FIXTURES)]
    named = ("verification.cross_check", "lanes", "SHT, Lasso")
    before = words(named)
    assert VD.twins_elsewhere(VD.index(tmp_path), "trees") == {1, 3} and VD.fixture_reads(VD.index(tmp_path))["trees"] == {0, 1, 2}
    assert _moved(before, words(named, SHT="a longer text")) == ["trees"]          # (signal's own: its table's sha256)
    assert _moved(before, words(named, Ridge="a longer text")) == []
    assert _moved(before, words(named, fixtures=fixture(1))) == ["linear", "trees"]
    # one that is run is compared with its own twin
    before = words(("verification.lanes", "SHT"), twins={"SHT": "Ridge"})
    assert VD.twins_elsewhere(VD.index(tmp_path), "trees") == {0, 3}
    # a call that names none could run any: every table and every fixture; one that runs none holds its own alone
    before = words(("verification.lanes", "quick"))
    assert VD.twins_elsewhere(VD.index(tmp_path), "trees") is None
    assert VD.fixture_reads(VD.index(tmp_path))["trees"] == {0, 1, 2, 3}
    assert _moved(before, words(("verification.lanes", "quick"), Ridge="a longer text")) == ["trees"]
    for quiet in (("verification.compare", "a.json"), ("verification.show_paths", "from_doc", "a.json"), ("a text", "SHT, Lasso")):
        words(quiet)
        assert VD.twins_elsewhere(VD.index(tmp_path), "trees") == frozenset(), quiet
    words(("verification.show_paths", "a.json"))
    assert VD.twins_elsewhere(VD.index(tmp_path), "trees") is None
    # lane w1415: a call that hands over a document and reads every test's input is of the tests the document names
    words(("verification.check_fixture", "expect", '{"inputs": {"SHT": "00"}}'))
    assert VD.twins_elsewhere(VD.index(tmp_path), "trees") == {3}
    words(("verification.check_fixture", "a.json"))
    assert VD.twins_elsewhere(VD.index(tmp_path), "trees") is None


def test_a_command_of_one_family_runs_the_tests_of_its_prefix(tmp_path):
    # lane w1415: what core/verify_profiles.mojo selects, and the key that holds it
    tests = dict(TESTS, signal=[("graph.one", 2), ("distributed.two", 2), ("DistributedProgram", 2)])
    which = {name: k for k, name in enumerate(n for unit in tests.values() for n, _f in unit)}
    for path, text, runs in (("verification.graph", "out", {"graph.one"}), ("verification.partitioned_program", "output", None),
                             ("verification.distributed_program", "output", {"distributed.two", "DistributedProgram"}),
                             ("verification.lanes", "profile", {"distributed.two"})):
        cells = (path, text) + (("distributed.",) if text == "profile" else ())
        _models(tmp_path, tests, FIXTURES, twins=(), carried={"Forest": cells})
        ix = VD.index(tmp_path)
        assert VD.twins_elsewhere(ix, "trees") == (None if runs is None else {ix["names"].index(x) for x in runs}), (path, which)
    source = (SRC / "core" / "verify_profiles.mojo").read_text()
    assert 'profile_lanes(String("graph."), family)' in source and 'var prefix = which + "."' in source
    for _prefix, own in VD.PROFILES.values():
        assert all('String("%s")' % name in source for name in own)


def test_the_functions_said_to_run_no_test_run_none_and_the_others_are_all_of_the_form_the_key_looks_for():
    paths = set()
    for name in ("verify_commands", "conformance_commands", "check_model", "model_verify", "recipe_run"):
        doc = json.loads((SRC / "core" / "schema" / "functions" / (name + ".json")).read_text())
        paths |= {(doc["module"] + "." if doc["module"] else "") + f["name"] for f in doc["functions"]}
    assert all(VD._ASKS.fullmatch(x) for x in paths) and VD.RUNS_NO_TEST | {"verification.show_paths"} <= paths, paths
    # the entry sends each of the functions to one body; those of RUNS_NO_TEST call none of the runs
    bodies = "".join((SRC / "core" / ("verify_%s.mojo" % x)).read_text() for x in ("documents", "conformance"))
    runs = re.compile(r"\b(?:run_selection\w*|verify_outcomes\w*|_outcomes_recorded|_outcomes_of|verify_lanes|profile_lanes|"
                      r"verify_select|lane_input_bytes|_lane_input_digest)\(")

    def body(name):
        at = bodies.index("\ndef %s(" % name) + 1
        return bodies[at + 4:].split("\ndef ", 1)[0]
    # (two have an entry of their own: the reader of a model file, and lane w1212's verification.model, which runs a saved
    # model file; no product unit imports the verify, so neither file reaches a test by any other module)
    own_entry = {"verification.recipe": "recipe/recipe_run_entry.mojo",
                 "verification.generation": "transformer/verify_lm_capture.mojo",
                 "verification.causal_lm": "transformer/verify_lm_capture.mojo",
                 "verification.check_model": "recipe/check_model_entry.mojo",
                 "verification.model": "autograd/model_verify_entry.mojo"}
    for path in VD.RUNS_NO_TEST - set(own_entry):
        name = path if path.startswith("conformance_") else "verify_" + path.split(".", 1)[1]
        assert not runs.search(body(name)), path
    assert runs.search(body("verify_cross_check")) and runs.search(body("verify_lanes"))
    for path, rel in own_entry.items():
        entry = (SRC / rel).read_text()
        assert "core_verify" not in entry and "verify_documents" not in entry and not runs.search(entry), path


def test_the_committed_tests_that_ask_the_verify_name_the_tests_they_run():
    # a call that names none puts every verify test in its key, so its unit runs again after an edit of any test: name one
    ix = VD.index()
    assert [u for u in ix["tables"] if VD.twins_elsewhere(ix, u) is None] == []
    beside = {ix["names"][k] for k in VD.twins_elsewhere(ix, "evidence")}
    assert {"identity.standard-scaler-no-mean", "identity.minmax-scaler-clip"} <= beside


def test_two_fixtures_that_change_places_move_their_readers_and_an_inserted_one_moves_every_later_reader(tmp_path):
    before = _verify_words(_models(tmp_path, TESTS, FIXTURES))
    # linear reads 0 and 1: the same two entries, each under the other's number, are another input for its two rows
    swapped = [FIXTURES[1], FIXTURES[0]] + FIXTURES[2:]
    assert _moved(before, _verify_words(_models(tmp_path, TESTS, swapped))) == ["linear", "trees"]
    # a fixture inserted at 1 with the rows as they were: number 1 and 2 are now other values. Every fixture is named, so
    # that nothing but the content under a row's own numbers can move a key
    tests = dict(TESTS, signal=[("SHT", 2), ("CZT", 3)])
    before = _verify_words(_models(tmp_path, tests, FIXTURES))
    tests_after = dict(tests, signal=tests["signal"] + [("FFT", 4)])
    inserted = FIXTURES[:1] + [("new", 7.0)] + FIXTURES[1:]
    assert _moved(before, _verify_words(_models(tmp_path, tests_after, inserted))) == ["linear", "signal"]


def test_the_reference_the_run_compares_with_is_in_the_key_wherever_it_was_recorded(tmp_path):
    # a test held to another test's reference (gen_verify_table.py `lends_program_device`) has it in that test's file: only
    # the index's word moves for this unit
    before = _verify_words(_models(tmp_path, TESTS, FIXTURES, references={"Forest": "a" * 64}))
    assert _moved(before, _verify_words(_models(tmp_path, TESTS, FIXTURES, references={"Forest": "b" * 64}))) == ["trees"]


def test_a_shared_file_is_every_file_but_the_verifys_own_and_the_notices():
    assert [n for n in ("verify_index.rows", "verify_table_linear.rows", "X-NOTICE.txt", ".DS_Store", "net.onnx", "words.rows",
                        "tokenizer/vocab.json", "tokenizer/verify_index.rows") if VD.is_shared(n)] == [
        "net.onnx", "words.rows", "tokenizer/vocab.json", "tokenizer/verify_index.rows"]
    # every file the core opens by this resolver is one of the verify's own two or a shared one: no other reader of a
    # packaged file (a new one is read here: does its file lie in the models directory?)
    readers = sorted(p.relative_to(SRC).as_posix() for p in SRC.rglob("*.mojo")
                     if re.search(r"^from core\.package_models import", p.read_text(errors="replace"), re.M))
    assert readers == ["autograd/hf_catalog_verify.mojo", "autograd/import_entry_nn2b2.mojo", "catalog/place.mojo",
                       "core/verify_data.mojo", "core/verify_run.mojo", "randstreams/sobol_numbers.mojo"], readers
    # (lane w1211: catalog/place.mojo takes the search's two helpers and opens no file of the models directory. Its own files,
    # the package's catalog, are in no key: every verify test of it reads a catalog it wrote into the scratch directory)
    place = (SRC / "catalog" / "place.mojo").read_text()
    assert re.findall(r"^from core\.package_models import (.*)", place, re.M) == ["_parent, _CHECKOUT_LEVELS"]
    lanes = json.loads((SRC / "core/schema/verify_lanes.d/catalog_w1211.json").read_text())["lanes"]
    given = [[v.get("text") for v in lane["verify"]["values"] if v["key"] == "directory"] for lane in lanes]
    assert given and all(d == ["{verify_dir}"] for d in given), given


def test_a_file_below_the_models_directory_is_in_every_key(tmp_path):
    before = _verify_words(_models(tmp_path, TESTS, FIXTURES))
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer" / "vocab.json").write_text("{}")
    assert _moved(before, _verify_words(tmp_path)) == sorted(TESTS)


def test_a_fixture_written_from_another_moves_with_it_by_its_own_values():
    # "fields" is the shared X laid out again (gen_member_schema.py `fixtures`): the generator writes each fixture's values
    # out, so a change of the shared X changes both entries of the index, each in the keys of its own readers
    gen = _load("gen_member_schema")
    fx = gen.fixtures()
    assert fx["fields"]["x"] == fx["shared"]["x"] and len(fx["fields"]["x"]) == 36
    text = lambda f: VD.fixture_entry("f", f["rows"], f["cols"], f["classes"], f["x"], f["y"], f["y_codes"])
    was = text(fx["fields"])
    fx["fields"]["x"][5] += 1.0
    assert text(fx["fields"]) != was


def test_an_array_made_at_run_time_is_made_by_the_front_from_the_rows_own_words():
    # a call array of a fill rule or a seed is no file and no fixture: its rule, seed and shape are words of the packed row
    # (the table's sha256) and the code that makes it is the front's, whose closure is in every key
    run = (SRC / "core" / "verify_run.mojo").read_text()
    assert "def _ramp_bytes(shape: List[Int64], j: Int) -> List[UInt8]:" in run
    imports = lambda rel, module: re.search(r"^from %s import" % re.escape(module), (SRC / rel).read_text(), re.M)
    assert imports("capi/mojolearn_core_capi.mojo", "core.core_verify") and imports("core/core_verify.mojo", "core.verify_run")
    # the scratch directory holds only what a test wrote into it (core/verify_scratch.mojo), never a file of the checkout:
    # the generator refuses a repository path in a test
    gen = _gen()
    with pytest.raises(gen.TableError, match="names a repository path"):
        gen.refuse_repository_texts({"values": [{"key": "path", "text": "src/checks/x.json"}]}, "lane x")


def test_the_row_says_its_fixture_where_the_generator_and_the_core_put_it():
    # the words the key reads are the ones the generator packs and the core's decoder reads, in this order, and the
    # fixture has no other writer; every read of a fixture in the core is of the lane's own word
    g = _gen()
    assert g.LANE_CTORS["VerifyLane"] == VD.LANE_WORDS
    assert "lane.fixture = " not in (OPS / "gen_verify_table.py").read_text()
    decoder = (SRC / "core" / "verify_lane_decode.mojo").read_text()
    head = decoder[decoder.index("def _lane("):]
    assert head.index("var a4 = r.next_int()") < head.index("var v = VerifyLane(a0^, a1, a2^, a3, a4, a5)")
    assert re.search(r"def __init__\(out self, var name: String, kind: Int, var expected: String, gpu_only: Bool, fixture: Int,",
                     (SRC / "core" / "verify_types.mojo").read_text())
    asked = [(p.name, what) for p in sorted((SRC / "core").glob("*.mojo"))
             for what in re.findall(r"(?<!def )\bverify_fixture\(([^)]*)\)", p.read_text(errors="replace"))
             if p.name != "verify_data.mojo"]
    assert asked and {what for _name, what in asked} <= {"lane.fixture", "fixture"}, asked
    run = (SRC / "core" / "verify_run.mojo").read_text()
    assert set(re.findall(r"(?<!def )\b_fit_make\([^,]+, ([\w.]+),", run)) == {"lane.fixture"}  # the one other word


def test_every_committed_row_says_its_fixture():
    # no unit of the committed tables falls back to every fixture because a row did not read
    ix = VD.index()
    reads = VD.fixture_reads(ix)
    numbers = set(range(len(ix["fixtures"])))
    assert set(reads) == set(ix["tables"]) and ix["named"] <= numbers
    assert all(which and which < numbers for u, which in reads.items() if VD.table(u)["lanes"]), {
        u: len(which) for u, which in reads.items() if which >= numbers or not which}
    # audit w1111a: the index says which test each is compared with, the word the statement form gives the row (the names
    # are the schema files'); a pair of two units exists (lmunpack's, held to a language model test of unit lmbyte)
    said = {ix["names"][k]: ix["names"][t] for k, t in enumerate(ix["twins"]) if t >= 0}
    assert said["identity.w965.byte-lm-e5m2-parameters"] == "identity.w965.byte-lm-flat-parameters"
    lanes = [lane for p in sorted((SRC / "core/schema/verify_lanes.d").glob("*.json")) for lane in json.loads(p.read_text())["lanes"]]
    stated = {lane["lane"]: lane["same_as"] for lane in lanes if lane.get("same_as") and lane["lane"] in ix["names"]}
    assert len(stated) > 100 and {n: said.get(n) for n in stated} == stated
    assert ix["names"].index("identity.w965.byte-lm-flat-parameters") in VD.twins_elsewhere(ix, "lmunpack")
    assert set(VD.table("lmbyte")["reach"]) & set(VD.table("lmunpack")["reach"])


def test_only_the_verifys_own_modules_and_the_front_compile_the_schema_hash():
    # lane w1111 (B): the hash of the whole schema moves with every schema edit, so only the library's front, the
    # verify's reader and its documents may compile it; a verify test, table or fixture moves none of these (the hash is
    # of what an adapter is generated from: gen_member_schema.manifest_body)
    importers = sorted(p.relative_to(SRC).as_posix() for p in SRC.rglob("*.mojo")
                       if re.search(r"^from core\.member_schema_hash import", p.read_text(errors="replace"), re.M)
                       and "/tests/" not in p.as_posix() and "native_tests" not in p.as_posix())
    assert importers == ["capi/mojolearn_core_capi.mojo", "core/core_verify.mojo", "core/verify_conformance.mojo",
                         "core/verify_data.mojo", "core/verify_documents.mojo", "core/verify_profiles.mojo"], importers
    # and of the units only `evidence` reaches one of them (core/multi_gpu_evidence.mojo runs the verify's lanes)
    roots = [p.name for p in sorted((SRC / "capi" / "split").glob("unit_*.mojo"))
             if re.search(r"^from core\.(?:core_verify|verify_\w+|multi_gpu_evidence) import", p.read_text(errors="replace"),
                          re.M)]
    assert roots == ["unit_evidence.mojo"], roots
    # lane w1113: the proof a verify key leaves the word out under (capi_split.py KEY_SCHEMA_MODULE) holds of the library's
    # own sources: one line, those importers, three readers at run time
    cs = _capi_split()
    assert set(importers) == cs.KEY_SCHEMA_IMPORTERS
    line = [x for x in re.sub(r'"""[\s\S]*?"""', "", (SRC / cs.KEY_SCHEMA_MODULE).read_text()).split("\n")
            if x.strip() and not x.startswith("#")]
    assert len(line) == 1 and cs._SCHEMA_LINE_RE.match(line[0]), line
    for p in sorted(SRC.rglob("*.mojo")):
        rel = p.relative_to(SRC).as_posix()
        if "/tests/" in "/" + rel or "native_tests" in rel or rel.startswith(("mojo_api/", "cli/")):
            continue   # (no library compiles these; cli/ is lane w1216's executable, which opens a library at run time)
        assert not re.search(r"^\s*(?:from|import) (?:cli|mojo_api)\b", p.read_text(errors="replace"), re.M), rel
        # audit w1113a: a line of a module that holds the word is one capi_split.py KEY_SCHEMA_LINES lists. A new or changed
        # line here: read who gets the word from it (a refusal in words, or an answer no test digests), then list it there
        assert cs.schema_word_lines(rel, p.read_text(errors="replace"), cs.schema_digits(SRC)) == [], rel
    # and no line is listed that the module does not have
    for rel, held in cs.KEY_SCHEMA_LINES.items():
        lines = {x.split("  #", 1)[0].strip() for x in (SRC / rel).read_text().splitlines()}
        assert held <= lines, (rel, sorted(held - lines))


def _capi_split():
    import sys
    for p in (str(ROOT / "tools"), str(OPS)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import capi_split
    return capi_split


def test_the_names_the_products_code_chooses_are_read_from_it():
    # audit w1113a (capi_split.py THE NAMES THE CODE CHOOSES): of the real sources, the names that reach a row through a
    # variable, an index constant or another function, and no name that is only compared with
    cs = _capi_split()
    entries, held = cs.schema_entries()
    classes, functions = frozenset(held), frozenset(set(entries) - set(held))
    assert len(classes) > 500 and "integrate.solve_ivp" in functions

    def chosen(rel):
        return set(cs.names_chosen((rel, str(SRC / rel), classes, functions))[1])
    assert "LogisticRegressionPropensityModel" in chosen("causal/fn_entry.mojo")
    assert {"LogisticRegression", "LinearRegression"} <= chosen("ensemble/nested_start_entry.mojo")
    assert "GridSearchCV" in chosen("model_selection/meta_admit_select.mojo")
    assert "DecisionTreeClassifier" in chosen("core/attribute_made.mojo")
    # lane w1446 (audit w1444's T-A): a class's name the code joins of two literals ("RandomForest" + "Classifier")
    assert {"RandomForestClassifier", "ExtraTreesRegressor", "DecisionTreeRegressor"} <= chosen("core/onnx_ml_import.mojo")
    assert cs.joined_classes({"Ridge", "CV", "Lasso"}, {"RidgeCV", "LassoCV", "ElasticNetCV", "Ridge"}) == {"RidgeCV", "LassoCV"}
    assert "_IterableCV" in chosen("capi/mojolearn_core_capi.mojo")
    assert "integrate.solve_ivp" in chosen("optimize/rules_adjoint_ivp.mojo")
    assert chosen("core/member_schema_index_names.mojo") == set()
    assert "DecisionTreeRegressor" in held["BaggingRegressor"] and "Ridge" in held["StackingRegressor"]
    # the one table of names that no form of the reading sees is asked by an entry no verify test calls
    # (lane w1372: what a test RUNS is read, every word of it but its prose: a note may say whose parameters it uses. The
    # one-file tests and the runner's own sources are read too: neither may ask that entry)
    prose = ("note", "old_case", "expect_source", "cost_allow")

    def run(node):
        if isinstance(node, dict):
            return {k: run(x) for k, x in node.items() if k not in prose}
        return [run(x) for x in node] if isinstance(node, list) else node
    schema = SRC / "core" / "schema"
    read = [json.dumps(run(json.loads(p.read_text())["lanes"]))
            for p in [schema / "verify_lanes.json"] + sorted((schema / "verify_lanes.d").glob("*.json"))]
    read += [p.read_text() for p in sorted((SRC / "core").glob("verify_*.mojo"))]
    assert len(read) > 100
    assert [text[:120] for text in read if "new_framework" in text or "parsnip" in text] == []
    assert "parsnip" in json.dumps(run([{"values": [{"text": "parsnip"}], "note": "x"}]))   # a value is never prose


#: the functions of the verify and of the bundles whose answer cannot hold the library's schema word: they read documents
#: the caller gives (core/verify_documents.mojo, core/verify_conformance.mojo), or (lane w1212) a saved model file, whose report
#: names the version, mode and vendor and no schema (core/model_verify_report.mojo)
READ_DOCUMENTS = {"verification.compare", "verification.commitment", "verification.install_reference",
                  "verification.model", "conformance_diff", "conformance_validate"}


def test_no_verify_test_digests_an_answer_that_says_the_schema_word():
    # lane w1113: capi_split.py KEY_SCHEMA_MODULE's fourth reason. An edit of any family's schema moves the word and, by its
    # proof, no other family's key: a digest over an answer that says the word would be carried though it moved. So a test
    # of runtime_report, or of a function of the verify that says which library answers, judges its answer and leaves it out
    # of the digest ("skip_fields"); a function new here is asked for the same until it is read and added above
    asked = 0
    for p in sorted((SRC / "core/schema/verify_lanes.d").glob("*.json")):
        for lane in json.loads(p.read_text())["lanes"]:
            path = str(lane.get("function") or "")
            verify = lane.get("verify") or {}
            if path == "catalog.installed":   # lane w1211: it answers the runtime report beside the catalog's own words
                assert lane.get("expect_refusal") or "text" in (verify.get("skip_fields") or []), (p.name, lane["lane"], path)
                asked += 1
                continue
            if path != "runtime_report" and not path.startswith(("verification.", "conformance_")):
                continue
            from_a_document = path in READ_DOCUMENTS or (path == "verification.show_paths" and any(
                v.get("key") == "from_doc" for v in verify.get("values") or []))
            assert from_a_document or "value" in (verify.get("skip_fields") or []), (p.name, lane["lane"], path)
            asked += 1
    assert asked >= 10, asked


def test_the_header_names_its_version_and_schema_and_another_version_is_refused_naming_both():
    # audit w591a: an INCOMPATIBLE file (another format version, another schema) is refused naming both sides
    data = VD.encode("index", "index", [("lanes", "0")], schema=450320761679305123)
    assert VD.header_schema(data) == 450320761679305123
    assert data.split(b"\n", 1)[0].split(b" ")[1] == b"%d" % VD.VERSION
    old = data.replace(b"MOJOLEARN-VERIFY-DATA %d " % VD.VERSION, b"MOJOLEARN-VERIFY-DATA 1 ", 1)
    with pytest.raises(VD.DataError, match="format version 1; these tools read version %d" % VD.VERSION):
        VD.decode(old, "t")
    mojo = MOJO.read_text()
    assert "is of format version " in mojo and "; this library reads version " in mojo
    assert "was generated for schema " in mojo and "; this library is of schema " in mojo
    assert "is not the index this release sealed: its sha256 is " in mojo


GEN = None


def _gen():
    global GEN
    if GEN is None:
        GEN = _load("gen_verify_table")
    return GEN


def test_the_seal_is_written_at_the_freeze_kept_while_it_matches_and_unsealed_otherwise(tmp_path, monkeypatch):
    g = _gen()
    monkeypatch.setattr(g, "SEAL_MODULE", tmp_path / "verify_seal.mojo")
    a, b = "a" * 64, "b" * 64
    assert 'VERIFY_DATA_SEAL: StaticString = "unsealed"' in g.seal_text(a, False)  # development: no file yet
    sealed = g.seal_text(a, True)  # the freeze (--seal)
    assert 'VERIFY_DATA_SEAL: StaticString = "%s"' % a in sealed
    g.SEAL_MODULE.write_text(sealed)
    assert g.seal_text(a, False) == sealed  # the same index: the seal stays (--check passes on the frozen tree)
    assert 'StaticString = "unsealed"' in g.seal_text(b, False)  # a verify edit after the release unseals


def test_the_front_is_keyed_without_the_seals_one_word_only_under_its_proof(tmp_path):
    cs_path = OPS / "capi_split.py"
    text = cs_path.read_text()
    assert 'KEY_SEAL_MODULE = "core/verify_seal.mojo"' in text and 'KEY_SEAL_IMPORTER = "core/verify_data.mojo"' in text
    # the proof's two checks, run on a staged tree written here (capi_split's own helper; imported as
    # tools/tests/test_identical_key_skip.py does)
    import sys
    for p in (str(ROOT / "tools"), str(OPS)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import capi_split as cs
    core = tmp_path / "core"
    core.mkdir()
    g_text = _gen().seal_text("c" * 64, True)
    (core / "verify_seal.mojo").write_text(g_text)
    (core / "verify_data.mojo").write_text("from core.verify_seal import VERIFY_DATA_SEAL\n")
    assert cs._seal_skip_holds(tmp_path)
    (core / "other.mojo").write_text("from core.verify_seal import VERIFY_DATA_SEAL\n")  # a second importer
    assert not cs._seal_skip_holds(tmp_path)
    (core / "other.mojo").unlink()
    (core / "verify_seal.mojo").write_text(g_text + "comptime OTHER = 1\n")  # more than the one word
    assert not cs._seal_skip_holds(tmp_path)


def test_the_equivalence_listing_reads_the_retired_form_and_the_data_form_alike(tmp_path, monkeypatch):
    # one lane in one unit, written in the retired compiled form (as the generator wrote it before lane w591) and in
    # the data form: the two listings are equal line for line (audit w591a: the orchestrator diffs the real ones)
    ref = "ab" * 32
    row, pool = 'i7;s3:a\\"b.', "s5:Ridge"
    index_mojo = "\n".join([
        "comptime VERIFY_TABLE_SCHEMA_HASH = 5", "comptime VERIFY_LANE_COUNT = 1", "comptime VERIFY_ESTIMATOR_LANES = 1",
        'comptime VERIFY_LANE_NAMES: StaticString = "Ridge"', 'comptime VERIFY_TABLE_UNITS: StaticString = "linear"',
        'comptime VERIFY_LANE_PLACES: StaticString = "0000000"',
        'comptime VERIFY_LANE_REFERENCES: StaticString = "%s"' % ref,
        'comptime VERIFY_LANE_FAMILIES: StaticString = "012"', 'comptime VERIFY_LANE_OWNERS: StaticString = "-----"',
        'comptime VERIFY_LANE_QUICK: StaticString = "1"', "comptime VERIFY_COVERAGE_COUNT = 1",
        'comptime VERIFY_COVERAGE_NAMES: StaticString = "Ridge"', 'comptime VERIFY_COVERAGE_FLAGS: StaticString = "01111"',
        'comptime VERIFY_COVERAGE_WHY: StaticString = "-"', 'comptime VERIFY_COVERAGE_BY: StaticString = "0"', ""])
    table_mojo = "\n".join([
        '# reach: String("Ridge")', "comptime VERIFY_LINEAR_LANE_COUNT = 1", "comptime VERIFY_LINEAR_LANE_LAYOUT = 9",
        'comptime _P0: StaticString = "%s"' % pool, 'comptime _R0: StaticString = "%s"' % row,
        "def _rows_0(at: Int) raises -> PackedText:", "    if at == 0:", "        return packed_text(_R0, _P0)", ""])
    fixtures_mojo = "\n".join([
        "def verify_fixture(which: Int) raises -> VerifyFixture:", "    if which == 0:",
        "        var x: List[Float32] = [0.5, -0.25]", "        var y: List[Float32] = [1.0]",
        "        var codes: List[Int32] = [0]", '        return VerifyFixture(String("shared"), 1, 2, x^, y^, codes^, 2)',
        '    raise Error("no fixture")', ""])
    files = {"src/core/verify_table.mojo": index_mojo, "src/core/verify_table_linear.mojo": table_mojo,
             "src/core/verify_fixtures.mojo": fixtures_mojo}
    monkeypatch.setattr(VD, "_git_show", lambda commit, rel: files[rel])
    retired = VD.listing_mojo("C")
    raw_row = row.replace('\\"', '"')
    t = VD.encode("table", "linear", [("unit", "linear"), ("layout", "9"), ("lanes", "1"), ("reach", "Ridge"),
                                      ("pool", pool), ("row", "0\n" + raw_row)], 5)
    (tmp_path / VD.table_name("linear")).write_bytes(t)
    ix = VD.encode("index", "index", [
        ("schema", "5"), ("layout", "9"), ("lanes", "1"), ("estimators", "1"), ("names", "Ridge"), ("tables", "linear"),
        ("library", "linear"), ("places", VD.place_word(0, 0)), ("references", ref), ("families", "012"), ("owners", "-----"),
        ("quick", "1"), ("coverage_count", "1"), ("coverage_names", "Ridge"), ("coverage_flags", "01111"),
        ("coverage_why", "-"), ("coverage_by", "0"), ("table_sha", "linear " + VD.body_sha(t)), ("fixture_count", "1"),
        ("fixture", VD.fixture_entry("shared", 1, 2, 2, [0.5, -0.25], [1.0], [0]))], 5)
    (tmp_path / VD.INDEX_NAME).write_bytes(ix)
    assert VD.listing(tmp_path) == retired
    assert any(line.startswith("lane\tRidge\tlinear\t0\testimator\t12\t-\t1\t" + ref) for line in retired)
