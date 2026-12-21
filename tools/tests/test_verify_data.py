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
    for width, name in ((7, "_PLACE"), (64, "_REFERENCE"), (3, "_FAMILY"), (5, "_OWNER")):
        assert "comptime %s = %d" % (name, width) in text, name
    assert "PLACE_WIDTH = 7" in gen and "REFERENCE_WIDTH = 64" in gen and "FAMILY_WIDTH = 3" in gen
    assert "OWNER_WIDTH = 5" in gen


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
    # every package carries them: the wheel's data list names the index and every table
    cw = (OPS / "capi_wheel.py").read_text()
    assert "VD.packaged_names(ADAPTER / \"models\")" in cw
    assert set(VD.packaged_names()) == {"models/" + VD.INDEX_NAME} | {"models/" + VD.table_name(u) for u in per}


def test_a_units_slice_moves_with_its_own_lanes_only():
    def index(names_by_unit):
        names, places = [], ""
        units = list(names_by_unit)
        for t, u in enumerate(units):
            for k, n in enumerate(names_by_unit[u]):
                names.append(n)
                places += "%02d%05d" % (t, k)
        n = len(names)
        return {"names": names, "tables": units, "places": [(int(places[7 * k:7 * k + 2]), int(places[7 * k + 2:7 * k + 7]))
                                                            for k in range(n)],
                "estimators": n, "families": [-1] * n, "owners": [-1] * n, "quick": [False] * n}
    before = index({"linear": ["Ridge", "Lasso"], "trees": ["Forest"]})
    after = index({"linear": ["Ridge", "Lasso", "ElasticNet"], "trees": ["Forest"]})
    assert VD.unit_slice(before, "trees") == VD.unit_slice(after, "trees")
    assert VD.unit_slice(before, "linear") != VD.unit_slice(after, "linear")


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
        ("library", "linear"), ("places", "0000000"), ("references", ref), ("families", "012"), ("owners", "-----"),
        ("quick", "1"), ("coverage_count", "1"), ("coverage_names", "Ridge"), ("coverage_flags", "01111"),
        ("coverage_why", "-"), ("coverage_by", "0"), ("table_sha", "linear " + VD.body_sha(t)), ("fixture_count", "1"),
        ("fixture", VD.fixture_entry("shared", 1, 2, 2, [0.5, -0.25], [1.0], [0]))], 5)
    (tmp_path / VD.INDEX_NAME).write_bytes(ix)
    assert VD.listing(tmp_path) == retired
    assert any(line.startswith("lane\tRidge\tlinear\t0\testimator\t12\t-\t1\t" + ref) for line in retired)
