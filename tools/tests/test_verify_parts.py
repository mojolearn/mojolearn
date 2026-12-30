# SPDX-License-Identifier: Apache-2.0
"""lane w1114 (docs/ARCHITECTURE.md: "a change is reverified only where its result could have been affected"): A VERIFY TEST
RUNS AGAIN ONLY WHEN WHAT ITS OWN RUN REACHES MOVED. The key per test (tools/ops/verify_data.py `test_parts`,
tools/ops/capi_split.py `verify_keys` "tests"), the decision (tools/release_changed.py `_tests_against`), and the run in
parts with its join (tools/ops/verify_parts.py). The failure that matters is a verdict carried that should have run again,
so each thing a test's key holds has the case in which it MOVES. No build and no library: the synthetic tree, the real
`verify_keys`, `keys_document`, `bind` and `decide` of test_release_changed.py."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "tools"), str(REPO / "tools" / "ops"), str(Path(__file__).resolve().parent)]
import capi_split as cs  # noqa: E402
import core_verify_merge as M  # noqa: E402
import release_changed as R  # noqa: E402
import verify_data as VD  # noqa: E402
import verify_parts as VP  # noqa: E402
from test_release_changed import (  # noqa: E402,F401  (`tree` is a fixture)
    BYTES, FRONT, NAME, VERSION, build, front_less, edit_keys, keys_of, tree, unit_file)
from test_verify_data import _models  # noqa: E402

TESTS = {"a": [("KMeans", 0), ("MiniBatchKMeans", 1)],
         "b": [("Pipeline", 0), ("Pipeline of KMeans", 0), ("Ridge", 1)], "c": [("svd", 2)]}
FIXTURES = [("shared", 1.0), ("counts", 2.0), ("fields", 3.0), ("spare", 4.0)]
#: MiniBatchKMeans is answered by KMeans's fit; Pipeline's digest is compared with svd's
OWNERS, TWINS = {"MiniBatchKMeans": "KMeans"}, {"Pipeline": "svd"}
#: a text of its row that names a class of unit a
NAMES = {"Pipeline of KMeans": "KMeans"}
LANES = {u: [t for t, _which in of_it] for u, of_it in TESTS.items()}
ALL = {t for of_it in LANES.values() for t in of_it}
UNITS = list(TESTS)
OLD = "0.9.1"


def write(tests=TESTS, fixtures=FIXTURES, carried=NAMES, twins=TWINS, **more):
    _models(cs.verify_models(), tests, fixtures, carried=carried, twins=twins, owners=OWNERS, **more)


def words(keys):
    """{test: its data digest} of every unit's keys."""
    return {t: w.partition(" ")[0] for row in keys.values() for t, w in row["tests"].items()}


def fixture_changed(which):
    return [(name, x + 5.0 * (k == which)) for k, (name, x) in enumerate(FIXTURES)]


@pytest.fixture
def data(tree, monkeypatch):  # noqa: F811
    """The synthetic tree with an index and tables; every unit can run in every other through the front, as in the library."""
    import check_tiers
    monkeypatch.setattr(check_tiers, "unit_reach", lambda m, units, *a, **k: {u: [v for v in units if v != u] for u in units})
    write()
    return tree


# ---------------------------------------------------------------------------------------- the key per test
def test_everything_a_tests_verdict_reads_of_the_verifys_data_moves_its_key_and_no_other_tests(data):
    before = words(keys_of())
    assert set(before) == ALL and all(len(w) == VD.TEST_DIGITS for w in before.values())
    models, refs = cs.verify_models(), cs.SRC / "core" / "verify_references"
    fit = {"KMeans", "MiniBatchKMeans"}      # one run answers both: they key on each other

    def packaged():
        (models / "net.onnx").write_bytes(b"a packaged model")
    ways = {
        "a fixture": (lambda: write(fixtures=fixture_changed(0)), fit | {"Pipeline", "Pipeline of KMeans"}),
        "a fixture a rider's row names": (lambda: write(fixtures=fixture_changed(1)), fit | {"Ridge"}),
        "a fixture the twin's row names": (lambda: write(fixtures=fixture_changed(2)), {"svd", "Pipeline"}),
        "a fixture no row names": (lambda: write(fixtures=fixture_changed(3)), ALL),
        "its own row": (lambda: write(carried=dict(NAMES, Ridge="alpha")), {"Ridge"}),
        "its owner's row": (lambda: write(carried=dict(NAMES, KMeans="n_init")), fit),
        "its rider's row": (lambda: write(carried=dict(NAMES, MiniBatchKMeans="batch")), fit),
        "its twin's row": (lambda: write(carried=dict(NAMES, svd="full")), {"svd", "Pipeline"}),
        "its reference in the index": (lambda: write(references={"Ridge": "a" * 64}), {"Ridge"}),
        "its reference in the unit's file": (
            lambda: (refs / "c.json").write_text(json.dumps({"lanes": {"estimator:svd": "b" * 64}})), {"svd"}),
        "a packaged model": (packaged, ALL),
        "a row that does not read": (lambda: write(broken=("svd",)), ALL),
        "an index that names no twins": (lambda: write(twins=None), ALL),
        "another twin": (lambda: write(twins={"Pipeline": "Ridge"}), {"Pipeline"}),
    }
    kept = (refs / "c.json").read_text()
    for way, (change, moved) in ways.items():
        change()
        after = words(keys_of())
        assert {t for t in ALL if after[t] != before[t]} == moved, way
        (models / "net.onnx").unlink(missing_ok=True)
        (refs / "c.json").write_text(kept)
        write()
    assert words(keys_of()) == before


def test_a_test_added_before_the_others_moves_none_of_them(data):
    # its place is no part of a test's key: neither its number, nor where its table's pool keeps its texts (the first
    # test's name is a pool reference in `_models`, so "Pipeline" is written out in the second form)
    before, rows = words(keys_of()), VD.table("b", cs.verify_models())["rows"]
    write(tests=dict(TESTS, b=[("Added", 0)] + TESTS["b"]))
    after = words(keys_of())
    assert {t: after[t] for t in ALL} == before and set(after) == ALL | {"Added"}
    assert [r for _g, r in VD.table("b", cs.verify_models())["rows"]][1] != rows[0][1]
    write(tests=dict(TESTS, b=TESTS["b"][1:]))         # and one removed: the twin's row is as it was
    assert {t: w for t, w in before.items() if t != "Pipeline"} == words(keys_of())


def test_a_row_is_read_with_its_pool_written_out_and_a_doubt_is_no_reading():
    pool = b"s3:fits8:accuracyh2:00ff"
    assert VD.row_cells(b"i9;t0;x3fe0000000000000t6;d4;t17;.", pool) == (
        b"i9;s3:fitx3fe0000000000000s8:accuracyd4;h2:00ff.", ["fit", "accuracy"])
    for row in (b"i9", b"q1;", b"s9:short", b"t99;", b"t-1;", b"x3f", b"s1:\xff"):
        assert VD.row_cells(row, pool) is None, row
    assert VD.row_cells(b"t0;", b"i5;") is None    # a reference to neither one text nor one bytes cell


def test_the_words_say_which_other_units_a_tests_rows_name(data):
    keys = keys_of()
    assert R.test_word(keys["b"], "Pipeline of KMeans")[1] == "a" and R.test_word(keys["b"], "Ridge")[1] == ""
    assert R.test_word(keys["a"], "KMeans")[1] == ""           # (its own unit's class)
    assert R.test_word(keys["b"], "gone") == R.test_word(None, "x") == ("", "")


def test_the_committed_tests_all_read_and_their_names_fit_a_comma_list():
    ix, lanes = VD.index(), VD.unit_lanes()
    for u in ix["tables"]:
        parts = VD.test_parts(ix, u, {})
        assert list(parts) == lanes[u] and all(texts is not None for _part, texts in parts.values()), u
    assert not [n for n in ix["names"] if "," in n or n != n.strip()]
    # the public setters of the process are the ones the note THE DATA PER TEST says something of
    setters = {f["name"] for name in ("config", "runtime")
               for f in json.loads((REPO / "src/core/schema/functions" / (name + ".json")).read_text())["functions"]
               if f["name"].startswith("set_")}
    assert setters == {"set_config", "set_numeric_mode", "set_numeric_profile"}, setters
    run = (REPO / "src/core/verify_run.mojo").read_text()
    body = run[run.index("def _lane_digest_run("):run.index("def _names_function(")]
    assert body.count("default_stream_put(callers)") == 2 and body.count("_settings_put_back(lane, profile, scope)") == 2


# ---------------------------------------------------------------------------------------- the decision per test
def cell(test, outcome="MATCHED", answer="CORRECT"):
    return {"lane": test, "kind": 0, "outcome": outcome, "digest": "%064x" % len(test), "answer": answer, "ns": 5}


def document(cells, version=VERSION, **more):
    counts = VP.counts_of(cells)
    verdict, code = M.verdict_of(counts)
    return dict({"format": M.EVIDENCE_FORMAT, "exit": code, "verdict": verdict, "counts": counts, "cells": cells,
                 "provenance": {"version": version, "numeric_mode": "identical"}, "selection": {"units": [], "lanes": []}}, **more)


#: what the processes of the recorded run opened: one test of b ran in a's library, beside none of the others
OPENED = {"a": [(["KMeans", "MiniBatchKMeans"], ["a"])], "b": [(["Pipeline of KMeans"], ["a", "b"]), (["Pipeline", "Ridge"], ["b"])],
          "c": [(["svd"], ["c"])]}


def record(out, lib, opened=OPENED, docs=None, version=VERSION, lanes=LANES):
    """A column's OUT of the library directory LIB whose units ran as the processes of OPENED (None: no record)."""
    (out / "units").mkdir(parents=True)
    (out / "library-form").write_text(R.form_line(lib, NAME) + "\n")
    (out / "unit-keys.json").write_bytes((lib / ("lib%s.unit-keys.json" % NAME)).read_bytes())
    for u in lanes:
        d = out / "units" / u
        d.mkdir()
        doc = (docs or {}).get(u) or document([cell(t) for t in lanes[u]], version)
        (d / "core-verify.json").write_text(json.dumps(doc))
        (d / "rc").write_text("%d\n" % doc["exit"])
        if opened is not None:
            (d / "parts.json").write_text(json.dumps([
                {"tests": tests, "opened": [FRONT] + [unit_file(v) for v in units], "absent": [], "from": ""}
                for tests, units in opened[u]]))
    return out


def decide(lib, priors, lanes=LANES, **more):
    now = R.bind(lib, NAME)
    now["form"] = R.form_line(lib, NAME)
    return R.decide(list(lanes), now, R.load_priors(priors), lanes=lanes, **more)


def ran(plan):
    return {u: row["run"] for u, row in plan["units"].items() if row["run"]}


def test_only_the_tests_whose_process_opened_the_changed_library_run_again(data, tmp_path):
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = record(tmp_path / "prior", lib0)
    data["x/a_kernel.mojo"] += "x"
    lib = build(tmp_path / "lib1", keys_of(), dict(BYTES, a=b"another a"))
    plan = decide(lib, [prior])
    assert ran(plan) == {"a": LANES["a"], "b": ["Pipeline of KMeans"]} and plan["changed"] == ["a", "b"]
    assert list(plan["units"]["b"]["carried"]) == ["Pipeline", "Ridge"] and plan["units"]["b"]["from"] == R.label(prior)
    # c is changed by its whole reach, and its one test, whose process opened no other library, is carried
    assert plan["unchanged"] == ["c"] and list(plan["units"]["c"]["carried"]) == ["svd"]
    assert (plan["lanes_changed"], plan["lanes_unchanged"]) == (3, 3)
    # the packed record says the same; one that does not say what was opened leaves every test to the whole reach
    assert ran(decide(lib, [R.pack(prior, tmp_path / "r" / "cpu.record.json.gz")])) == ran(plan)
    assert ran(decide(lib, [record(tmp_path / "blind", lib0, opened=None)])) == LANES
    # and of two priors the one that keeps more
    assert plan["units"]["b"] == decide(lib, [tmp_path / "blind", prior])["units"]["b"] | {"why": plan["units"]["b"]["why"]}


@pytest.mark.parametrize("what", ["own library", "front", "helper", "opened library named by no key", "harness"])
def test_what_every_test_of_a_unit_runs_in_moves_them_all(data, tmp_path, what):
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = record(tmp_path / "prior", lib0)
    data["x/b_only.mojo"] += "x"
    bytes_, more = dict(BYTES), {}
    if what == "own library":        # (a family whose own library changed is recorded whole)
        bytes_["b"] = b"another b"
        (prior / "units" / "b" / "parts.json").write_text(json.dumps([
            {"tests": LANES["b"], "opened": [FRONT], "absent": [], "from": ""}]))
    elif what == "front":            # the code that runs and judges every test
        data["core/front_only.mojo"] += "x"
        more["front"] = b"another front"
    elif what == "helper":
        more["helper"] = b"another math"
    elif what == "harness":
        (prior / "library-form").write_text("split %s harness=%s\n" % (NAME, "0" * 64))
    else:
        bytes_["a"] = b"another a"
        rows = json.loads((prior / "units" / "b" / "parts.json").read_text())
        rows[1]["opened"].append("libmojolearn_unit_gone.so")
        (prior / "units" / "b" / "parts.json").write_text(json.dumps(rows))
    assert ran(decide(build(tmp_path / "lib1", keys_of(), bytes_, **more), [prior]))["b"] == LANES["b"]


def test_the_front_of_another_word_keeps_a_test_whose_opened_libraries_are_the_same(data, tmp_path):
    # the front's bytes move with the version's or the schema's one word while its key holds. b's code moved and compiled to
    # the same bytes: its tests are kept by the record of what they opened, and without one by nothing
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = record(tmp_path / "prior", lib0)
    data["x/b_only.mojo"] += "x"
    write(carried=dict(NAMES, Ridge="alpha"))
    keys = keys_of()
    lib = build(tmp_path / "lib1", keys, BYTES, front=b"front library, another word")
    was = json.loads((prior / "unit-keys.json").read_text())["units"]["b"]
    assert was["front_key"] == keys["b"]["front_key"] and was["run_key"] != keys["b"]["run_key"]
    assert ran(decide(lib, [prior])) == {"b": ["Ridge"]}
    assert ran(decide(lib, [record(tmp_path / "blind", lib0, opened=None)])) == {"b": LANES["b"]}


def test_an_edited_an_added_and_a_removed_test_run_that_test_alone_or_none(data, tmp_path):
    prior = record(tmp_path / "prior", build(tmp_path / "lib0", keys_of(), BYTES))
    write(carried=dict(NAMES, Ridge="alpha"))
    plan = decide(build(tmp_path / "lib1", keys_of(), BYTES), [prior])
    assert ran(plan) == {"b": ["Ridge"]}
    added = dict(TESTS, b=[("Added", 0)] + TESTS["b"])
    write(tests=added)
    lanes = dict(LANES, b=["Added"] + LANES["b"])
    assert ran(decide(build(tmp_path / "lib2", keys_of(), BYTES), [prior], lanes=lanes)) == {"b": ["Added"]}
    write(tests=dict(TESTS, b=TESTS["b"][:2]))
    lanes = dict(LANES, b=LANES["b"][:2])
    plan = decide(build(tmp_path / "lib3", keys_of(), BYTES), [prior], lanes=lanes)
    assert plan["changed"] == [] and list(plan["units"]["b"]["carried"]) == lanes["b"]
    out = tmp_path / "out"
    R.materialize(plan, R.load_priors([prior]), out)       # the unit's record is of the tests it holds now
    doc = json.loads((out / "units" / "b" / "core-verify.json").read_text())
    assert [c["lane"] for c in doc["cells"]] == lanes["b"] and doc["counts"]["matched"] == 2 and doc["exit"] == 0
    assert (out / "units" / "b" / "reused").is_file() and [
        r["tests"] for r in json.loads((out / "units" / "b" / "parts.json").read_text())] == [["Pipeline of KMeans"], ["Pipeline"]]


def test_a_cell_that_did_not_pass_is_never_carried(data, tmp_path):
    def cells(**last):
        return {"b": document([cell("Pipeline"), cell("Pipeline of KMeans"), cell("Ridge", **last)])}
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    data["x/a_kernel.mojo"] += "x"
    lib = build(tmp_path / "lib1", keys_of(), dict(BYTES, a=b"another a"))
    for n, (last, owed, kept) in enumerate([
            ({"outcome": "NOT_ON_COLUMN", "answer": "UNJUDGED"}, False, ["Pipeline", "Ridge"]),
            ({"outcome": "OWED"}, False, []),                          # (exit 5: no passed run without --allow-owed)
            ({"outcome": "OWED"}, True, ["Pipeline", "Ridge"]),
            ({"outcome": "DIFFERS"}, True, []), ({"answer": "WRONG"}, True, [])]):
        prior = record(tmp_path / ("p%d" % n), lib0, docs=cells(**last))
        assert list(decide(lib, [prior], allow_owed=owed)["units"]["b"].get("carried", ())) == kept, last
    # a cell whose words are none the core has is no verdict
    odd = {"b": dict(document([cell(t) for t in LANES["b"]]))}
    odd["b"]["cells"] = [cell("Pipeline"), cell("Pipeline of KMeans"), dict(cell("Ridge"), outcome="FINE")]
    assert "Ridge" not in decide(lib, [record(tmp_path / "odd", lib0, docs=odd)])["units"]["b"]["carried"]


@pytest.mark.parametrize("other_column", [False, True])
def test_across_a_version_a_test_is_carried_on_the_probes_fact_of_it_alone(data, tmp_path, other_column):
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = record(tmp_path / "prior", lib0, version=OLD)
    data["x/a_kernel.mojo"] += "x"
    lib = build(tmp_path / "lib1", keys_of(), dict(BYTES, a=b"another a"))
    edit_keys(prior / "unit-keys.json", lambda d: d.update(version=OLD))
    front_less(prior / "unit-keys.json")
    front_less(lib / ("lib%s.unit-keys.json" % NAME))
    assert ran(decide(lib, [prior]))["b"] == LANES["b"]           # no fact
    keys = json.loads((prior / "unit-keys.json").read_text())
    row = {"key": keys["units"]["b"]["key"], "source_key": keys["units"]["b"]["source_key"],
           "lanes": {"Pipeline": R.FREE, "Pipeline of KMeans": R.FREE, "Ridge": R.BEARING}}
    fact = {"format": R.FACT_FORMAT, "base_version": OLD, "probe_word": R.probe_word(OLD), "target": "host", "mode": "identical",
            "library": "libmojolearn_core_other.so" if other_column else FRONT, "units": {"b": row}}
    assert ran(decide(lib, [prior], facts=[fact]))["b"] == ["Pipeline of KMeans", "Ridge"]
    row["key" if not other_column else "source_key"] = "0" * 64    # of another content than the prior's
    assert ran(decide(lib, [prior], facts=[fact]))["b"] == LANES["b"]


# ---------------------------------------------------------------------------------------- the parts and the join
def test_a_units_tests_are_split_by_the_units_they_name_into_a_few_processes():
    names = dict({"l%d" % i: "linear" for i in range(9)}, **{"t%d" % i: "trees" for i in range(VP.PART_TESTS)}, few="signal")
    tests = sorted([*names, *("own%d" % i for i in range(20))])
    parts = VP.partition(tests, names)
    assert [len(p) for p in parts] == [20, 9, VP.PART_TESTS, 1] and sorted(t for p in parts for t in p) == tests
    assert parts[-1] == ["few"] and VP.partition([], {}) == [] and VP.partition(["x", "y"], {"x": "a"}) == [["x", "y"]]
    many = {"%s%d" % (u, i): u for u in "abcdefghij" for i in range(VP.PART_TESTS)}
    parts = VP.partition(list(many), many)
    assert len(parts) == VP.PARTS and sorted(t for p in parts for t in p) == sorted(many)
    long = ["%05d" % i + "x" * 1000 for i in range(150)]          # one argument holds so many bytes
    parts = VP.partition(long, {})
    assert len(parts) == 2 and [t for p in parts for t in p] == long
    assert all(len(",".join(p).encode()) <= VP.NAMES_BYTES for p in parts)


def left(d, k, cells, asked=True, rc=None, opened=("b",), lib=None, **more):
    """What process K of the unit directory D leaves (the libraries it OPENED, with the digests the keys of LIB give them)."""
    known = R.key_files(json.loads((lib / ("lib%s.unit-keys.json" % NAME)).read_text())) if lib else {}
    p = d / "parts" / str(k)
    p.mkdir(parents=True, exist_ok=True)
    doc = document(cells, **more)
    if asked:
        (p / "tests").write_text("".join(c["lane"] + "\n" for c in cells))
    (p / "core-verify.json").write_text(json.dumps(doc))
    (p / "core-verify.log").write_text("process %s\n" % k)
    (p / "rc").write_text("%d\n" % (doc["exit"] if rc is None else rc))
    (p / "seconds").write_text("3\n")
    if opened is not None:
        (p / "opened.json").write_text(json.dumps({f: known.get(f, {"sha256": "1", "code_sha256": "-"})
                                                   for f in (FRONT, *map(unit_file, opened))}))
    return p


def test_the_plan_the_run_the_join_and_the_merge_make_one_record_that_is_reused_again(data, tmp_path, monkeypatch):
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = record(tmp_path / "prior", lib0)
    data["x/a_kernel.mojo"] += "x"
    moved = dict(BYTES, a=b"another a")
    lib = build(tmp_path / "lib1", keys_of(), moved)
    monkeypatch.setattr(R, "index_lanes", lambda src=None: LANES)
    out = tmp_path / "out"
    assert R.main(["plan", "--lib-dir", str(lib), "--name", NAME, "--out", str(out), "--units", "a b c", "--prior", str(prior),
                   "--facts-column", ""]) == 0
    # a runs whole in one process (no list of tests), b its one test, c nothing
    assert not (out / "units/a/parts/0/tests").exists() and (out / "units/b/parts/0/tests").read_text() == "Pipeline of KMeans\n"
    assert (out / "units/c/reused").is_file() and not (out / "units/c/parts").exists()
    left(out / "units/a", 0, [cell(t) for t in LANES["a"]], asked=False, opened=("a",), lib=lib)
    left(out / "units/b", 0, [cell("Pipeline of KMeans")], opened=("a", "b"), lib=lib)
    assert VP.join(out, LANES) == {"a": "", "b": ""} and not list(out.glob("units/*/parts"))
    doc = json.loads((out / "units/b/core-verify.json").read_text())
    assert [c["lane"] for c in doc["cells"]] == LANES["b"] and doc["counts"]["matched"] == 3 and doc["exit"] == 0
    keys = json.loads((out / "unit-keys.json").read_text())
    assert doc["tests"] == {"ran": ["Pipeline of KMeans"], "carried": {"from": R.label(prior), "tests": {
        t: R.test_word(keys["units"]["b"], t)[0] for t in ("Pipeline", "Ridge")}}}
    monkeypatch.setattr(M, "index_counts", lambda: (6, {u: len(ls) for u, ls in LANES.items()}))
    assert M.merge(out, UNITS) == 0
    column = json.loads((out / "core-verify.json").read_text())
    assert len(column["cells"]) == 6 and column["units"]["b"]["tests_carried"] == 2 and column["units"]["b"]["status"] == "ran"
    assert column["units"]["c"]["status"] == "reused" and "tests_carried" not in column["units"]["a"]
    # the run is a prior like any other, a carried test with the process that answered it: nothing runs on the same
    # bytes, and another edit of a runs the one test of b again
    assert decide(lib, [out])["changed"] == []
    data["x/a_kernel.mojo"] += "x"
    again = build(tmp_path / "lib2", keys_of(), dict(moved, a=b"a third a"))
    assert ran(decide(again, [out])) == {"a": LANES["a"], "b": ["Pipeline of KMeans"]}
    assert ran(decide(again, [R.pack(out, tmp_path / "r" / "cpu.record.json.gz")])) == ran(decide(again, [out]))
    # what each test reached, as the health record counts it
    assert R.tests_opened("b", R.load_record(out)) == {"Pipeline of KMeans": ["a", "b"], "Pipeline": ["b"], "Ridge": ["b"]}


def test_a_join_that_does_not_add_up_leaves_no_document(tmp_path):
    b = [cell(t) for t in LANES["b"]]
    prior = {"from": "p", "doc": {k: v for k, v in document([]).items() if k != "cells"}, "cells": [b[2]],
             "tests": {"Ridge": "f" * 20}, "parts": [VP.part_row(["Ridge"], None, "p")], "opened": None}

    def joined(name, *runs, carried=None, lanes=LANES["b"]):
        d = tmp_path / name / "b"
        for k, run in enumerate(runs):
            run(d, k)
        if carried:
            (d / "carried.json").write_text(json.dumps(carried))
        why = VP.join_unit(d, lanes)
        assert not why or (not (d / "core-verify.json").exists() and (d / "parts").is_dir()
                           and "JOIN: " + why in (d / "core-verify.log").read_text())
        return why, d
    run = lambda cells, **more: (lambda d, k: left(d, k, cells, **more))  # noqa: E731
    why, d = joined("two", run(b[:2]), run(b[2:]))
    assert why == "" and (d / "seconds").read_text() == "6\n" and "== part 1\nprocess 1\n" in (d / "core-verify.log").read_text()
    assert set(json.loads((d / "opened.json").read_text())) == {FRONT, unit_file("b")}
    why, d = joined("carried", run(b[:2]), carried=prior)
    assert why == "" and not (d / "opened.json").exists()         # (one process has no record: the unit has none)
    assert "in two processes" in joined("twice", run(b[:2]), run(b[1:]))[0]
    assert "not the unit's tests" in joined("missing", run(b[:2]))[0]
    assert "ran too" in joined("both", run(b), carried=prior)[0]
    assert "says 0" in joined("exit", run(b, rc=1))[0]
    assert "two libraries" in joined("version", run(b[:2]), run(b[2:], version="0.9.3"))[0]

    def other_cells(d, k):
        (left(d, k, b) / "tests").write_text("Pipeline\n")
    assert "asked for" in joined("asked", other_cells)[0]

    def wrong_counts(d, k):
        p = left(d, k, b)
        doc = json.loads((p / "core-verify.json").read_text())
        doc["counts"]["matched"] = 2
        (p / "core-verify.json").write_text(json.dumps(doc))
    assert "counts" in joined("counts", wrong_counts)[0]

    def crashed(d, k):
        p = left(d, k, b[2:], rc=139)
        (p / "core-verify.json").unlink()
    why, d = joined("crashed", run(b[:2]), crashed)
    assert "part 1: exit 139, no document" in why and (d / "rc").read_text() == "139\n"
    elsewhere = dict(prior, doc=dict(prior["doc"], provenance={"version": OLD, "numeric_mode": "fast"}))
    assert "provenance" in joined("mode", run(b[:2]), carried=elsewhere)[0]
    # a mismatch is the unit's verdict, its document whole
    why, d = joined("differs", run(b[:2]), run([cell("Ridge", outcome="DIFFERS")]))
    assert why == "" and (d / "rc").read_text() == "1\n" and json.loads((d / "core-verify.json").read_text())["verdict"] == "MISMATCH"


def test_the_counts_are_the_cores_words():
    types = (REPO / "src/core/verify_types.mojo").read_text()
    said = lambda name: types.split("comptime %s = \"" % name)[1].split('"')[0].split("\\n")  # noqa: E731
    assert said("VERIFY_OUTCOME_WORDS") == list(VP.OUTCOMES) and set(said("VERIFY_ANSWER_WORDS")) == set(VP.ANSWERS)
    assert {*VP.OUTCOMES.values(), *VP.ANSWERS.values()} == set(M.COUNT_KEYS)
    got = VP.counts_of([cell("a", answer="UNJUDGED"), cell("b", "REFUSED", "UNJUDGED"), cell("c", "NOT_ON_COLUMN", "UNJUDGED")])
    assert (got["answer_wrong"], got["answer_unjudged"], got["matched"], got["refused"]) == (1, 2, 1, 1)
    with pytest.raises(VP.JoinError):
        VP.counts_of([{"lane": "x", "outcome": "matched", "answer": "NONE"}])


def test_the_column_script_runs_the_parts_and_joins_them_before_the_merge():
    text = (REPO / "tools/ops/core_verify_column.sh").read_text()
    order = [text.index(x) for x in ('release_changed.py" plan "${plan_args[@]}"', "\nworkers=$n_runs", '    run_part "$r"\ndone\nwait\n',
                                     'release_changed.py" opened "$out"', 'verify_parts.py" join "$out"',
                                     'core_verify_merge.py" "$out" $units_merged', 'release_changed.py" pack "$out"')]
    assert order == sorted(order)
    assert 'lanes=(--lanes "$(paste -s -d , "$d/tests")")' in text
    assert "tools/ops/verify_parts.py" in R.HARNESS_FILES
    base = (REPO / "tools/release_tool/base.py").read_text()
    assert '"tools/ops/verify_parts.py"' in base[base.index("COLUMN_RUNNER = ("):].split(")", 1)[0]
    # the core's own selection takes both words: the named lanes that lie in the named units
    select = (REPO / "src/core/core_verify.mojo").read_text()
    select = select[select.index("def verify_select("):]
    assert select.index("if len(names) > 0:") < select.index("if len(units) > 0:") < select.index("if not quick:")
