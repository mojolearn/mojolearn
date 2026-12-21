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
    assert importers and all(p.startswith("core/") for p in importers), importers


def test_the_committed_index_and_tables_agree():
    try:
        ix = VD.index()
    except VD.DataError as e:
        pytest.skip("the data files are not generated in this tree yet (%s)" % e)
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
