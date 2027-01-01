# SPDX-License-Identifier: Apache-2.0
"""lane w1114 (docs/ARCHITECTURE.md: "a change is reverified only where its result could have been affected"): A VERIFY TEST
RUNS AGAIN ONLY WHEN WHAT ITS OWN RUN REACHES MOVED. The key per test (tools/ops/verify_data.py `test_parts`,
tools/ops/capi_split.py `test_words`), the decision (tools/release_changed.py `_tests_against`), and the run in
parts with its join (tools/ops/verify_parts.py). The failure that matters is a verdict carried that should have run again,
so each thing a test's key holds has the case in which it MOVES. No build and no library: the synthetic tree, the real
`verify_keys`, `keys_document`, `bind` and `decide` of test_release_changed.py."""
import gzip
import hashlib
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
    BYTES, FRONT, MAP, NAME, VERSION, build, front_less, edit_keys, tree, unit_file)
from test_release_changed import keys_of as unit_keys_of  # noqa: E402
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


def keys_of():
    """The unit keys a build writes, each with its tests' words as `plan` reads them from the data (R.data_now): the library
    directories below hold both, so that a decision is asked for without the data on disk."""
    index = VD.index(cs.verify_models())
    tests = cs.test_words(MAP, index, VD.references_of(cs.verify_models()))
    return {u: dict(row, tests=tests.get(u, {})) for u, row in unit_keys_of().items()}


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
        "a rider that has another owner": (
            lambda: _models(models, TESTS, FIXTURES, carried=NAMES, twins=TWINS, owners={"MiniBatchKMeans": "Ridge"}),
            fit | {"Ridge"}),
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


def test_a_test_that_runs_others_by_name_holds_their_data_and_one_that_names_none_holds_them_all(data):
    # audit w1114a: a call of the verify's own functions runs tests of other units (cross_check names two)
    def moved(cells, **change):
        write(carried=dict(NAMES, Ridge=cells))
        before, others = words(keys_of()), change.pop("carried", {})
        write(carried=dict(NAMES, Ridge=cells, **others), **change)
        after = words(keys_of())
        return {t for t in ALL if after[t] != before[t]}
    named = ("verification.cross_check", "lanes", "svd,MiniBatchKMeans")
    assert moved(named, carried={"svd": "full"}) == {"svd", "Pipeline", "Ridge"}
    assert moved(named, carried={"KMeans": "n_init"}) == {"KMeans", "MiniBatchKMeans", "Ridge"}    # (the fit of one it runs)
    assert moved(named, fixtures=fixture_changed(2)) == {"svd", "Pipeline", "Ridge"}
    assert "Ridge" not in moved(named, carried={"Pipeline of KMeans": "KMeans "})
    assert "Ridge" in moved(("verification.lanes", "quick"), carried={"Pipeline of KMeans": "KMeans "})
    assert "Ridge" not in moved(("verification.compare", "a.json"), carried={"Pipeline of KMeans": "KMeans "})
    # and the unit's own key holds the code of the units it runs in
    write(carried=dict(NAMES, Ridge=named))
    assert unit_keys_of()["b"]["reaches"] == ["a", "c"]


def test_tests_that_name_one_entry_of_the_scratch_directory_key_on_each_other(data):
    # audit w1114a: a directory of the process's scratch directory stays when the test that made it is done, with what a
    # call wrote there, and the next test that names it finds it. Those of one unit alone: another unit is another process
    def sharing(**more):
        write(carried=dict(NAMES, **{"Pipeline": "{verify_dir}/model/config.json", "Ridge": ("{verify_dir}/model", "a"),
                                     "svd": "{verify_dir}/model"}, **more))
        return words(keys_of())
    before = sharing()
    write(carried=dict(NAMES, **{"Pipeline": "{verify_dir}/model/config.json", "Ridge": ("{verify_dir}/model", "b"),
                                 "svd": "{verify_dir}/model"}))
    after = words(keys_of())
    assert {t for t in ALL if after[t] != before[t]} == {"Pipeline", "Ridge"}
    # (they name the same units then, so they run in one process and have one record of what it opened)
    assert len({R.test_word(keys_of()["b"], t)[1] for t in ("Pipeline", "Ridge")}) == 1
    # the committed tests: checkpoint directories of one name, several tests each; the companies are few and small
    ix = VD.index()
    companies = {tuple(c) for c in VD._companies(ix).values() if len(c) > len(VD._fits(ix)[
        ix["owners"][c[0]] if ix["owners"][c[0]] >= 0 else c[0]])}
    assert companies and max(map(len, companies)) < 100


def test_what_a_verify_process_keeps_between_two_tests_is_reset_where_the_note_says():
    # audit w1114a: the note WHY A TEST'S VERDICT DOES NOT DEPEND ON THE OTHERS, state by state, held to the sources
    run = (REPO / "src/core/verify_run.mojo").read_text()

    put_back = run[run.index("\ndef _settings_put_back("):run.index("\ndef _lane_digest_body(")]
    assert "np_set_default(profile, NP_USE_INFERENCE)" in put_back and "resident_close(left)" in put_back
    assert "left the resident scope it opened open" in put_back
    profile = (REPO / "src/core/numeric_profile_table.mojo").read_text()
    assert "    if use == NP_USE_INFERENCE:\n        return True\n    return i == 0\n" in profile     # one training default
    drivers = run[run.index("\ndef _multi_driver_check("):run.index("\ndef _riders_refused(")]
    assert drivers.index("device_plan_logical_set(_MULTI_DRIVER_RANKS)") < drivers.index("except error:")
    assert drivers.count("device_plan_logical_set(0)") == 2                       # on the refusal's path and on the other
    recorded = (REPO / "src/core/core_verify.mojo").read_text()
    recorded = recorded[recorded.index("\ndef _outcomes_recorded("):recorded.index("\ndef verify_all_lanes(")]
    assert recorded.index("activity_begin()\n") < recorded.index("activity_end()")
    # the one test of the device plans' record asks twice and judges the second answer
    lanes = json.loads((REPO / "src/core/schema/verify_lanes.d/coverage_w863.json").read_text())["lanes"]
    log = [x for x in lanes if x.get("function") == "device_plan_log"]
    assert len(log) == 1 and [c["function"] for c in log[0]["verify"]["calls"]] == ["device_plan_log"]
    # a test takes the files it named away and leaves a directory: the one state that is keyed, not reset
    assert "stays with the process's scratch directory" in run
    note = (REPO / "tools/ops/verify_data.py").read_text()
    assert "THE SCRATCH DIRECTORY         NOT RESET WHOLE" in note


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


def test_what_a_record_does_not_say_of_a_test_carries_nothing(data, tmp_path):
    # audit w1114a: a record of an older form (no words of tests), another mode, another runtime, a test said to have been
    # answered by two processes
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    data["x/a_kernel.mojo"] += "x"
    lib = build(tmp_path / "lib1", keys_of(), dict(BYTES, a=b"another a"))
    for n, (change, run) in enumerate([
            (lambda d: None, ["Pipeline of KMeans"]),
            (lambda d: d["units"]["b"].pop("tests"), LANES["b"]),
            (lambda d: d["units"]["b"]["tests"].update({"Ridge": ""}), ["Pipeline of KMeans", "Ridge"]),
            (lambda d: d["units"]["b"].pop("front_key") and d["units"]["b"].pop("run_key"), ["Pipeline of KMeans"]),
            (lambda d: d.update(mode="fast"), LANES["b"]),
            (lambda d: d.update(runtime={"libKGEN.so": "1"}), LANES["b"])]):
        prior = record(tmp_path / ("p%d" % n), lib0)
        edit_keys(prior / "unit-keys.json", change)
        assert ran(decide(lib, [prior]))["b"] == run, n
    prior = record(tmp_path / "both", lib0)
    rows = json.loads((prior / "units/b/parts.json").read_text())
    rows[0]["tests"].append("Ridge")
    (prior / "units/b/parts.json").write_text(json.dumps(rows))
    assert ran(decide(lib, [prior]))["b"] == ["Pipeline of KMeans", "Ridge"]


@pytest.mark.parametrize("device, cpu, run", [
    ("L40S|570.1", "1", ["Pipeline of KMeans"]), ("L40S|580.2", "1", LANES["b"]), ("L40S|unknown", "1", LANES["b"]),
    ("L40S|570.1", "2", LANES["b"])])
def test_a_gpu_columns_test_is_of_its_device_and_of_the_cpu_library_its_process_opened(data, tmp_path, device, cpu, run):
    own = "libmojolearn_core_sm_80_identical." + FRONT.rsplit(".", 1)[1]

    def gpu(doc):
        doc["library"], doc["libraries"][own] = own, doc["libraries"].pop(FRONT)
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = record(tmp_path / "prior", lib0)
    edit_keys(prior / "unit-keys.json", gpu)
    # the tests of the second process made a device='cpu' state, so it opened the CPU column's library beside its own
    (prior / "units/b/parts.json").write_text(json.dumps([
        {"tests": tests, "opened": [own] + more + [unit_file(v) for v in units], "absent": [], "from": ""}
        for (tests, units), more in zip(OPENED["b"], ([], [FRONT]))]))
    (prior / "device").write_text("L40S|570.1\n")
    (prior / "beside.json").write_text(json.dumps({FRONT: {"sha256": "1", "code_sha256": "-"}}))
    data["x/a_kernel.mojo"] += "x"
    lib = build(tmp_path / "lib1", keys_of(), dict(BYTES, a=b"another a"))
    now = R.bind(lib, NAME)
    now.update(form=R.form_line(lib, NAME), device=device, beside={FRONT: {"sha256": cpu, "code_sha256": "-"}})
    gpu(now["keys"])
    assert R.decide(UNITS, now, R.load_priors([prior]), lanes=LANES)["units"]["b"]["run"] == run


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
                   "--facts-column", "", "--models-dir", str(cs.verify_models())]) == 0
    # a runs whole in one process (no list of tests), b its one test, c nothing
    assert not (out / "units/a/parts/0/tests").exists() and (out / "units/b/parts/0/tests").read_text() == "Pipeline of KMeans\n"
    assert (out / "units/c/reused").is_file() and not (out / "units/c/parts").exists()
    left(out / "units/a", 0, [cell(t) for t in LANES["a"]], asked=False, opened=("a",), lib=lib)
    left(out / "units/b", 0, [cell("Pipeline of KMeans")], opened=("a", "b"), lib=lib)
    assert VP.join(out, LANES) == {"a": "", "b": ""} and not list(out.glob("units/*/parts"))
    doc = json.loads((out / "units/b/core-verify.json").read_text())
    assert [c["lane"] for c in doc["cells"]] == LANES["b"] and doc["counts"]["matched"] == 3 and doc["exit"] == 0
    keys = json.loads((out / "unit-keys.json").read_text())
    digest = {t: R.test_word(keys["units"][u], t)[0] for u in LANES for t in LANES[u]}
    assert all(len(w) == VD.TEST_DIGITS for w in digest.values())
    # the document says of each test whether it was run or carried, with its key; a unit run whole too
    assert doc["tests"] == {"ran": {"Pipeline of KMeans": digest["Pipeline of KMeans"]}, "carried": {
        "from": R.label(prior), "tests": {t: digest[t] for t in ("Pipeline", "Ridge")}}}
    assert json.loads((out / "units/a/core-verify.json").read_text())["tests"] == {"ran": {t: digest[t] for t in LANES["a"]}}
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


def packed_text(path):
    return gzip.decompress(Path(path).read_bytes()).decode()


def test_a_record_file_says_each_tests_name_once_and_gives_the_run_back(data, tmp_path):
    # audit w1114a: at 16,737 tests the names and keys written four times took a column's record to the file cap
    lib = build(tmp_path / "lib", keys_of(), BYTES)
    out = record(tmp_path / "out", lib)
    words = json.loads((out / "unit-keys.json").read_text())["units"]["b"]["tests"]
    digest = {t: w.partition(" ")[0] for t, w in words.items()}
    path = out / "units/b/core-verify.json"
    doc = json.loads(path.read_text())
    doc["tests"] = {"ran": {"Ridge": digest["Ridge"]}, "carried": {"from": "p", "tests": {
        t: digest[t] for t in ("Pipeline", "Pipeline of KMeans")}}}
    path.write_text(json.dumps(doc))
    packed = R.pack(out, tmp_path / "cpu.record.json.gz")
    assert packed_text(packed).count('"Ridge"') == 1 and packed_text(packed).count(digest["Ridge"]) == 1
    was, is_ = R.load_record(out), R.load_record(packed)
    order = lambda rec: {u: [dict(p, tests=sorted(p["tests"])) for p in r["parts"]] for u, r in rec["units"].items()}  # noqa: E731
    assert is_["keys"] == was["keys"] and order(is_) == order(was)
    assert {u: r["doc"] for u, r in is_["units"].items()} == {u: r["doc"] for u, r in was["units"].items()}
    # words that are not the cells' are packed as they are, and a list of another length is no words: nothing is carried on it
    keys = json.loads((out / "unit-keys.json").read_text())
    keys["units"]["b"]["tests"]["gone"] = "0" * 20 + " "
    (out / "unit-keys.json").write_text(json.dumps(keys))
    assert R.load_record(R.pack(out, tmp_path / "odd.json.gz"))["keys"] == keys
    cut = json.loads(packed_text(packed))
    cut["keys"]["units"]["b"]["tests"].pop()
    (tmp_path / "cut.json").write_text(json.dumps(cut))
    assert R.load_record(tmp_path / "cut.json")["keys"]["units"]["b"]["tests"] == {}
    # the size of a test in a record, by these forms: 16,737 of them with random digits stay under the file cap
    many = ["identity.w1114a.a-test-of-this-size-%05d" % i for i in range(16737)]
    said = {t: hashlib.sha256(t.encode()).hexdigest() for t in many}
    big = {"rc": 0, "log": "", "doc": dict(document([dict(cell(t), digest=said[t], expected=said[t], text="", answer_text="",
                                                          fit_of="", ns=int(said[t][:7], 16)) for t in many]),
                                           tests={"ran": {t: said[t][:20] for t in many}}),
           "parts": [{"tests": many[k::6], "opened": [FRONT], "absent": [], "from": ""} for k in range(6)]}
    rec, row = R._packed_unit(big, {"tests": {t: said[t][:20] + " " for t in many}})
    size = len(gzip.compress(json.dumps({"units": {"u": rec}, "keys": {"units": {"u": row}}}, sort_keys=True).encode()))
    import verdict_table
    assert isinstance(row["tests"], list) and size < 0.8 * verdict_table.FILE_CAP


def test_a_test_edited_after_the_build_is_known_from_the_data_and_not_from_the_builds_keys(data, tmp_path, monkeypatch):
    # audit w1114a: the keys file is of the build and a verify edit builds nothing, so the same library directory with one
    # test edited read as unchanged: every unit was taken, the edited test's stale verdict with it
    lib = build(tmp_path / "lib", unit_keys_of(), BYTES)              # (as a build leaves it: no words of tests)
    monkeypatch.setattr(R, "index_lanes", lambda src=None: LANES)

    def planned(name, *priors):
        out = tmp_path / name
        assert R.main(["plan", "--lib-dir", str(lib), "--name", NAME, "--out", str(out), "--units", "a b c", "--facts-column", "",
                       "--models-dir", str(cs.verify_models()), *(w for p in priors for w in ("--prior", str(p)))]) == 0
        return json.loads((out / "reuse-plan.json").read_text()), out
    plan, first = planned("first")
    assert plan["changed"] == UNITS
    for u in UNITS:
        for d in sorted((first / "units" / u / "parts").iterdir()):
            asked = (d / "tests").read_text().split("\n")[:-1] if (d / "tests").is_file() else LANES[u]
            left(first / "units" / u, d.name, [cell(t) for t in asked], asked=(d / "tests").is_file(), opened=(u,), lib=lib)
    assert VP.join(first, LANES) == dict.fromkeys(UNITS, "")
    assert planned("same", first)[0]["unchanged"] == UNITS
    write(carried=dict(NAMES, Ridge="alpha"))                         # nothing is built
    plan, second = planned("second", first)
    assert ran(plan) == {"b": ["Ridge"]} and plan["unchanged"] == ["a", "c"]
    keys = json.loads((second / "unit-keys.json").read_text())["units"]
    assert keys["b"]["key"] == "" and keys["a"]["key"] == unit_keys_of()["a"]["key"]
    assert keys["b"]["verify_part"] == unit_keys_of()["b"]["verify_part"]
    # a reference recorded after the build, and data that do not read
    write()
    (cs.SRC / "core" / "verify_references" / "c.json").write_text(json.dumps({"lanes": {"estimator:svd": "b" * 64}}))
    assert ran(planned("third", first)[0]) == {"c": ["svd"]}
    (cs.verify_models() / VD.INDEX_NAME).write_bytes(b"cut")
    assert ran(planned("fourth", first)[0]) == LANES


def test_a_runs_directory_holds_that_run_only(data, tmp_path, monkeypatch):
    # audit w1114a: the record packs every unit directory of OUT under the run's keys, so a unit an earlier run left there
    # was recorded as passed on bytes it never ran on
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    out = record(tmp_path / "out", lib0)
    data["x/c_only.mojo"] += "x"
    lib = build(tmp_path / "lib1", keys_of(), dict(BYTES, c=b"another c"))
    monkeypatch.setattr(R, "index_lanes", lambda src=None: LANES)
    assert R.main(["plan", "--lib-dir", str(lib), "--name", NAME, "--out", str(out), "--units", "a", "--facts-column", "",
                   "--models-dir", str(cs.verify_models())]) == 0
    assert sorted(p.name for p in (out / "units").iterdir()) == ["a"]


def test_a_join_that_does_not_add_up_leaves_no_document(tmp_path):
    b = [cell(t) for t in LANES["b"]]
    prior = {"from": "p", "doc": {k: v for k, v in document([]).items() if k != "cells"}, "cells": [b[2]],
             "tests": {"Ridge": "f" * 20}, "parts": [VP.part_row(["Ridge"], None, "p")], "opened": None}

    def joined(name, *runs, carried=None, lanes=LANES["b"]):
        d = tmp_path / name / "b"
        for k, run in enumerate(runs):
            run(d, k)
        if carried is not None:
            (d / "carried.json").write_text(json.dumps(carried))
        why = VP.join_unit(d, lanes, dict.fromkeys(LANES["b"], "f" * 20))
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
    # (audit w1114a) a process that was stopped, one that ran no test, one whose exit was never written; and what a carried
    # test may lack: its cell, this run's key, its form
    def stopped(d, k):
        left(d, k, b[2:], rc=124)

    def killed(d, k):
        (left(d, k, b[2:]) / "rc").unlink()
    assert "exit 124, its document says 0" in joined("stopped", run(b[:2]), stopped)[0]
    assert "exit None" in joined("killed", run(b[:2]), killed)[0]
    assert "not the unit's tests" in joined("empty", run([], asked=False))[0]
    assert "not the unit's tests" in joined("twice listed", run(b), lanes=LANES["b"] + ["Ridge"])[0]
    assert "the index does not say" in joined("no index", run(b), lanes=None)[0]
    assert "has no cell" in joined("no cell", run(b[:2]), carried=dict(prior, cells=[]))[0]
    assert "another key" in joined("another key", run(b[:2]), carried=dict(prior, tests={"Ridge": "0" * 20}))[0]
    assert "another key" in joined("no key", run(b[:2]), carried=dict(prior, tests={"Ridge": ""}))[0]
    assert "KeyError" in joined("no form", run(b[:2]), carried={"from": "p"})[0]
    assert "carried.json does not read" in joined("a list", run(b[:2]), carried=[])[0]
    elsewhere = dict(prior, doc=dict(prior["doc"], provenance={"version": OLD, "numeric_mode": "fast"}))
    assert "provenance" in joined("mode", run(b[:2]), carried=elsewhere)[0]
    # a mismatch is the unit's verdict, its document whole
    why, d = joined("differs", run(b[:2]), run([cell("Ridge", outcome="DIFFERS")]))
    assert why == "" and (d / "rc").read_text() == "1\n" and json.loads((d / "core-verify.json").read_text())["verdict"] == "MISMATCH"


def test_a_process_that_dies_leaves_each_of_its_tests_named_as_not_answered(tmp_path, monkeypatch):
    # lane w1438: three tests of b on one fit (Pipeline's), the process dead inside it: one document for all of them, so none
    # is there. The column named the unit and no test
    monkeypatch.setattr(M, "index_counts", lambda: (6, {u: len(ls) for u, ls in LANES.items()}))
    owner = LANES["b"][0]
    monkeypatch.setattr(M, "unit_tests", lambda: {u: [(t, owner if u == "b" and t != owner else "") for t in ls]
                                                  for u, ls in LANES.items()})

    def column(name, *runs):
        """The merged column whose units a and c are whole and whose unit b left RUNS, [(its tests, None: all; exit, None:
        no exit file)], an exit of 0 with its answer and any other without."""
        out = tmp_path / name
        for u in ("a", "c"):
            left(out / "units" / u, 0, [cell(t) for t in LANES[u]], asked=False)
        for k, (tests, rc) in enumerate(runs):
            p = left(out / "units" / "b", k, [cell(t) for t in tests or LANES["b"]], asked=tests is not None, rc=rc)
            if rc != 0:
                (p / "core-verify.json").unlink()
            if rc is None:
                (p / "rc").unlink()
        VP.join(out, LANES)
        code = M.merge(out, UNITS)
        return code, json.loads((out / "core-verify.json").read_text()), (out / "core-verify.log").read_text().splitlines()
    for name, rc, words in (("segv", 139, "its process ended with exit 139 and no answer"),
                            ("stuck", 124, "its process timed out (exit 124)"), ("gone", None, "its process left no exit")):
        code, doc, log = column(name, (None, rc))
        assert code == M.EXIT_CANNOT_RUN and doc["verdict"] == "CANNOT RUN", name
        assert [(row["lane"], row["fit_of"], row["unit"], row["why"]) for row in doc["not_answered"]] == [
            (t, "" if t == owner else owner, "b", words) for t in LANES["b"]], name
        # not one of them is a cell or a count, and each has its line
        assert not {c["lane"] for c in doc["cells"]} & set(LANES["b"]) and doc["counts"]["matched"] == len(doc["cells"]) == 3
        said = [line for line in log if line.startswith("NOT ANSWERED  ")]
        assert len(said) == 3 and all(line.startswith("NOT ANSWERED  %s  %s" % (t, words)) for line, t in zip(said, LANES["b"]))
        assert [line.endswith("; it runs on the fit of " + owner) for line in said] == [t != owner for t in LANES["b"]]
        assert any(line.startswith("FAILED UNITS") and "b; 3 tests not answered" in line for line in log)
    # one process of two dead: the tests of the other ran, and their unit has no record either
    _code, doc, _log = column("half", (LANES["b"][:2], 0), (LANES["b"][2:], 139))
    assert [row["why"] for row in doc["not_answered"]] == ["its process ended (exit 0), its unit has no record"] * 2 + [
        "its process ended with exit 139 and no answer"]
    _code, doc, log = column("whole", (None, 0))
    assert _code == 0 and doc["not_answered"] == [] and not any(line.startswith("NOT ANSWERED") for line in log)


def test_the_owners_of_the_index_are_named_by_unit():
    tests, lanes = M.unit_tests(), VD.unit_lanes()
    assert {u: [name for name, _owner in rows] for u, rows in tests.items()} == lanes
    ix = VD.index()
    assert sum(1 for rows in tests.values() for _name, owner in rows if owner) == sum(1 for o in ix["owners"] if o >= 0) > 0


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
    # audit w1114a: the plan reads the data the run reads, and no switch of the caller's environment reaches a test
    assert '--units "$units_merged" --models-dir "$plan_models")' in text and "\nplan_models=$MODELS_DIR\n" in text
    assert text.index("    clear_words+=(-u \"$w\")") < text.index('\nVERIFY_ENV=(env ${clear_words[@]+"${clear_words[@]}"}') < (
        text.index('"${VERIFY_ENV[@]}" ${trace[@]+"${trace[@]}"}'))
    assert text.count('env ${clear_words[@]+"${clear_words[@]}"}') == 2         # (the tests and the version probe)
    assert "tools/ops/verify_parts.py" in R.HARNESS_FILES
    base = (REPO / "tools/release_tool/base.py").read_text()
    assert '"tools/ops/verify_parts.py"' in base[base.index("COLUMN_RUNNER = ("):].split(")", 1)[0]
    # the core's own selection takes both words: the named lanes that lie in the named units
    select = (REPO / "src/core/core_verify.mojo").read_text()
    select = select[select.index("def verify_select("):]
    assert select.index("if len(names) > 0:") < select.index("if len(units) > 0:") < select.index("if not quick:")
