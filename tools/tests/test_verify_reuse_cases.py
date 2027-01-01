# SPDX-License-Identifier: Apache-2.0
"""lane w1435 (the reviewer's second objective: "Prove individual-test reuse works using recorded library dependencies").
THE FOUR CASES, BY NAME, over one recorded column, and THE FIRST RECORD, from the loader's traces to the record a later run
reuses. Nothing here is a second form of tools/tests/test_verify_parts.py (each thing a test's key holds, one at a time):
this file is the statement a reader asks for first, on one picture:

    unit b holds test A = "Pipeline of KMeans", answered by a process that opened {front, a, b}
                 tests B = "Pipeline" and "Ridge", answered by a process that opened {front, b, c}
    (a stands for the linear library and c for the cluster library of the reviewer's words; the synthetic tree, the real
    `verify_keys`, `keys_document`, `bind`, `plan`, `opened`, `join`, `store` and `decide` are those of the two files above)

  1. an edit of c's code (its library is other bytes)      B run again, A keeps its verdict; c's own tests run, a's do not
  2. an edit of the front (it runs and judges every test)  every test of every unit runs again
  3. a record that is missing, in each way it can be       what it does not say runs again: no record of what was opened,
                                                           no record of the unit, no prior at all
  4. a record of another toolchain                         every test runs again: its libraries are other bytes, and where
                                                           they are not, its runtime libraries are. The pin's text alone,
                                                           over byte-equal libraries and runtime, runs nothing (the bytes
                                                           are what runs: tools/release_changed.py invariant 2)
  5. a record of other compile flags                       as 4
  6. a test that opens more now than its record says       it runs: what makes it open more is an edit of what it opened
  7. a library renamed, or a unit added, by a split        what opened the old file runs; with no record of that, every test
No build, no library, no box: the orchestrator runs it with the tool tests (AGENTS.md "Lanes": no lane runs anything)."""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "tools"), str(REPO / "tools" / "ops"), str(Path(__file__).resolve().parent)]
import capi_split as cs  # noqa: E402
import release_changed as R  # noqa: E402
import verify_parts as VP  # noqa: E402
from test_release_changed import BYTES, FRONT, NAME, build, edit_keys, tree, unit_file  # noqa: E402,F401  (`tree`: a fixture)
from test_verify_parts import LANES, NAMES, UNITS, cell, data, decide, keys_of, left, ran, record, write  # noqa: E402,F401  (`data` too)

A, B = ["Pipeline of KMeans"], ["Pipeline", "Ridge"]
#: the recorded column's processes and the units whose libraries each opened (module note)
OPENED = {"a": [(LANES["a"], ["a"])], "b": [(A, ["a", "b"]), (B, ["b", "c"])], "c": [(LANES["c"], ["c"])]}


def test_the_picture_is_the_one_the_note_draws():
    assert LANES["b"] == ["Pipeline", "Pipeline of KMeans", "Ridge"] and sorted(A + B) == sorted(LANES["b"])


def test_case_1_an_edit_of_one_library_runs_the_tests_whose_process_opened_it(data, tmp_path):  # noqa: F811
    prior = record(tmp_path / "prior", build(tmp_path / "lib0", keys_of(), BYTES), opened=OPENED)
    data["x/c_only.mojo"] += "x"
    plan = decide(build(tmp_path / "lib1", keys_of(), dict(BYTES, c=b"another c")), [prior])
    assert ran(plan) == {"b": B, "c": LANES["c"]}
    assert list(plan["units"]["b"]["carried"]) == A and plan["units"]["b"]["from"] == R.label(prior)
    # a's process opened neither: its tests keep their verdicts though every unit can reach every other by its key
    assert plan["unchanged"] == ["a"] and list(plan["units"]["a"]["carried"]) == LANES["a"]
    assert (plan["lanes_changed"], plan["lanes_unchanged"]) == (3, 3)
    # the other library of the picture: A runs again and B keeps its verdicts
    data["x/c_only.mojo"] = data["x/c_only.mojo"][:-1]
    data["x/a_kernel.mojo"] += "x"
    plan = decide(build(tmp_path / "lib2", keys_of(), dict(BYTES, a=b"another a")), [prior])
    assert ran(plan) == {"a": LANES["a"], "b": A} and list(plan["units"]["b"]["carried"]) == B


def test_case_2_an_edit_of_the_front_runs_every_test_again(data, tmp_path):  # noqa: F811
    prior = record(tmp_path / "prior", build(tmp_path / "lib0", keys_of(), BYTES), opened=OPENED)
    data["core/front_only.mojo"] += "x"
    plan = decide(build(tmp_path / "lib1", keys_of(), BYTES, front=b"another front"), [prior])
    assert ran(plan) == LANES and plan["unchanged"] == [] and plan["lanes_unchanged"] == 0
    assert not any(row.get("carried") for row in plan["units"].values())


def test_case_3_what_a_record_does_not_say_runs_again(data, tmp_path):  # noqa: F811
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    data["x/c_only.mojo"] += "x"
    lib = build(tmp_path / "lib1", keys_of(), dict(BYTES, c=b"another c"))
    # no record of what a process opened: every test is held to every library its unit could run in, c's among them
    assert ran(decide(lib, [record(tmp_path / "blind", lib0, opened=None)])) == LANES
    # no record of unit b: its tests all run; the units the record does hold are decided as in case 1
    partial = record(tmp_path / "partial", lib0, opened=OPENED, lanes={u: LANES[u] for u in ("a", "c")})
    plan = decide(lib, [partial])
    assert ran(plan) == {"b": LANES["b"], "c": LANES["c"]} and plan["unchanged"] == ["a"]
    assert "holds no record of unit b" in " ".join(plan["units"]["b"]["why"])
    # one process of b with no record of what it opened (a Mac whose loader printed nothing): its tests run, the other
    # process's are decided by what that one opened
    half = record(tmp_path / "half", lib0, opened=OPENED)
    rows = json.loads((half / "units/b/parts.json").read_text())
    rows[0]["opened"] = None
    (half / "units/b/parts.json").write_text(json.dumps(rows))
    assert ran(decide(lib, [half]))["b"] == LANES["b"]      # (A by the whole reach, which holds c; B because it opened c)
    # no prior at all: record all
    plan = decide(lib, [])
    assert ran(plan) == LANES and "no prior record" in " ".join(plan["units"]["a"]["why"])


def test_case_4_a_record_of_another_toolchain_runs_every_test_again(data, tmp_path):  # noqa: F811
    pin = cs.REPO / "pixi.toml"
    pin.parent.mkdir(parents=True, exist_ok=True)
    pin.write_text('[dependencies]\nmojo = "1.2.0"\n')
    was = keys_of()
    lib0 = build(tmp_path / "lib0", was, BYTES)
    prior = record(tmp_path / "prior", lib0, opened=OPENED)
    pin.write_text('[dependencies]\nmojo = "1.3.0"\n')
    now = keys_of()
    # the pin is in what every test runs through: the key of every unit and the front's key of every test move
    for u in UNITS:
        assert all(was[u][word] != now[u][word] for word in ("key", "front_key", "run_key", "product_key")), u
    # another compiler's libraries are other bytes: every test runs again
    other = {u: b"compiled by 1.3.0: " + BYTES[u] for u in UNITS}
    plan = decide(build(tmp_path / "lib1", now, other, front=b"the front, compiled by 1.3.0"), [prior])
    assert ran(plan) == LANES and plan["unchanged"] == []
    # and were every library byte-equal, the toolchain's own runtime libraries beside them are not the prior's
    same = build(tmp_path / "lib2", now, BYTES)
    elsewhere = record(tmp_path / "elsewhere", lib0, opened=OPENED)
    edit_keys(elsewhere / "unit-keys.json", lambda d: d.update(runtime={"libKGEN.so": "1" * 64}))
    assert ran(decide(same, [elsewhere])) == LANES
    # the pin's text alone, over byte-equal libraries and runtime, runs nothing: what ran then is what would run now
    assert ran(decide(same, [prior])) == {}


def test_case_5_a_record_of_a_build_with_other_flags_runs_every_test_again(data, tmp_path, monkeypatch):  # noqa: F811
    """(audit w1444) One compile flag more: the key of every unit and the front's key of every test move, and libraries of
    other bytes run every test. A flag that changed no byte of any library runs nothing: the bytes are what runs."""
    was = keys_of()
    prior = record(tmp_path / "prior", build(tmp_path / "lib0", was, BYTES), opened=OPENED)
    monkeypatch.setattr(cs, "target_flags", lambda target, mode: ["-O3", "--target", target, mode, "-D", "MOJOLEARN_X=1"])
    now = keys_of()
    for u in UNITS:
        assert all(was[u][word] != now[u][word] for word in ("key", "front_key", "run_key", "product_key")), u
    other = {u: b"compiled with one flag more: " + BYTES[u] for u in UNITS}
    plan = decide(build(tmp_path / "lib1", now, other, front=b"the front, with one flag more"), [prior])
    assert ran(plan) == LANES and plan["unchanged"] == []
    # one library alone of other bytes: no key holds the front for the tests that did not open it, its bytes do
    plan = decide(build(tmp_path / "lib2", now, dict(BYTES, c=other["c"])), [prior])
    assert ran(plan) == {"b": B, "c": LANES["c"]}
    assert ran(decide(build(tmp_path / "lib3", now, BYTES), [prior])) == {}


def test_case_6_a_test_that_opens_more_than_its_record_says_runs_again(data, tmp_path):  # noqa: F811
    """(audit w1444) Since the record, A's process would open c too. Only an edit of something it opened then can make it: of
    a library (a's code calls into c now), of the front, or of the test's own row. Each runs it, though the record does not
    name c; and the record of the new run does, so the next edit of c runs it."""
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = record(tmp_path / "prior", lib0, opened=OPENED)
    data["x/a_kernel.mojo"] += "x"
    calls = dict(BYTES, a=b"a, which calls into c")
    lib1 = build(tmp_path / "lib1", keys_of(), calls)
    assert ran(decide(lib1, [prior])) == {"a": LANES["a"], "b": A}
    grown = {"a": [(LANES["a"], ["a", "c"])], "b": [(A, ["a", "b", "c"]), (B, ["b", "c"])], "c": OPENED["c"]}
    second = record(tmp_path / "second", lib1, opened=grown)
    data["x/c_only.mojo"] += "x"
    lib2 = build(tmp_path / "lib2", keys_of(), dict(calls, c=b"another c"))
    assert ran(decide(lib2, [second])) == LANES
    # against the record that does not know of c, both edits at once: a's library says it
    assert ran(decide(lib2, [prior])) == LANES
    # the test's own row names a class of another unit now: its data moved, whatever the libraries are
    data["x/a_kernel.mojo"], data["x/c_only.mojo"] = data["x/a_kernel.mojo"][:-1], data["x/c_only.mojo"][:-1]
    write(carried=dict(NAMES, Ridge="KMeans"))
    plan = decide(build(tmp_path / "lib3", keys_of(), BYTES), [prior])
    assert ran(plan) == {"b": ["Ridge"]}


def test_case_7_a_library_a_unit_split_renamed_or_added_runs_what_opened_it(data, tmp_path):  # noqa: F811
    """(audit w1444; lanes w1434, S3 and S11 add units) c is cut in two: its library has another name and other bytes, and
    the unit d holds the rest. The record names the old file, which no key names now: the processes that opened it run."""
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    data["x/c_only.mojo"] += "x"
    lib1 = build(tmp_path / "lib1", keys_of(), dict(BYTES, c=b"the first half of c"))
    renamed, added = unit_file("cfirst"), unit_file("d")
    (lib1 / unit_file("c")).rename(lib1 / renamed)
    (lib1 / added).write_bytes(b"the second half of c")

    def split(doc):
        rows = doc["units"]
        rows["c"]["file"] = renamed
        rows["d"] = dict(rows["c"], file=added, library_sha256=hashlib.sha256(b"the second half of c").hexdigest(), held={}, tests={})
        for u in UNITS:
            rows[u]["seam_reach"] = sorted({*rows[u]["seam_reach"], "d"})
    edit_keys(lib1 / ("lib%s.unit-keys.json" % NAME), split)
    assert R.bind(lib1, NAME)["bound"] is True
    plan = decide(lib1, [record(tmp_path / "prior", lib0, opened=OPENED)])
    assert ran(plan) == {"b": B, "c": LANES["c"]} and plan["unchanged"] == ["a"]
    # the record says nothing of what was opened: the new unit is in every reach, and no prior holds its bytes
    assert ran(decide(lib1, [record(tmp_path / "blind", lib0, opened=None)])) == LANES
    # the old NAME is not enough to be the same library: another unit's bytes under it run the same tests
    lib2 = build(tmp_path / "lib2", keys_of(), dict(BYTES, c=b"another library under c's old name"))
    assert ran(decide(lib2, [tmp_path / "prior"])) == {"b": B, "c": LANES["c"]}


def test_a_record_that_shows_a_library_outside_a_units_reach_takes_the_reach_away(data, tmp_path, monkeypatch):  # noqa: F811
    """tools/release_changed.py `reach_misses` (lane w1427's guard): the reach stands for the opened libraries where no
    record says them, so a record of ANY run that shows one outside it says the reach misses an edge."""
    import check_tiers
    # the seams give c no other unit (the class reach stays: b's rows name a class of a and a test of c)
    monkeypatch.setattr(check_tiers, "unit_reach", lambda m, units, *a, **k: {u: [] for u in units})
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    blind = record(tmp_path / "blind", lib0, opened=None)
    seen = record(tmp_path / "seen", lib0, opened=dict(OPENED, c=[(LANES["c"], ["a", "c"])]))   # c's process opened a
    data["x/a_kernel.mojo"] += "x"
    lib = build(tmp_path / "lib1", keys_of(), dict(BYTES, a=b"another a"))
    # by the reach alone c keeps its verdict, which a run in a's library gave: the take the guard is for
    assert "c" in decide(lib, [blind])["unchanged"]
    plan = decide(lib, [blind, seen])
    assert plan["reach_misses"] == {"c": ["a"]}
    assert ran(plan) == {"a": LANES["a"], "b": A, "c": LANES["c"]}
    assert "its key's reach does not hold" in " ".join(plan["units"]["c"]["why"])
    # a record that shows nothing outside the reach takes nothing away
    assert decide(lib, [blind, record(tmp_path / "plain", lib0, opened=OPENED)])["reach_misses"] == {}


def _run(out, lib, opened):
    """What a column's units leave in OUT after `plan`: each process's document and the loader's trace of it (OPENED:
    {unit: the units whose libraries its one process opened}), as tools/ops/core_verify_column.sh leaves them; then the
    column script's own three steps: `opened` (the traces read into the record), the join, and nothing else."""
    for u, units in opened.items():
        parts = sorted((out / "units" / u / "parts").iterdir())
        assert [p.name for p in parts] == ["0"] and not (parts[0] / "tests").exists(), u   # (the unit in one process)
        left(out / "units" / u, 0, [cell(t) for t in LANES[u]], asked=False, opened=None)
        (parts[0] / "trace.7").write_text("".join(
            "  7:\tfile=%s/%s [0];  dynamically loaded by /x/python3 [0]\n" % (lib, f)
            for f in [FRONT] + [unit_file(v) for v in units]))
    assert R.main(["opened", str(out), "--lib-dir", str(lib)]) == 0
    assert not list(out.glob("units/*/parts/*/trace.*"))
    assert VP.join(out, LANES) == dict.fromkeys(opened, "")


def test_the_first_run_writes_the_record_and_a_run_in_part_is_a_whole_record(data, tmp_path, monkeypatch):  # noqa: F811
    """~/mojolearn-evidence/w1435/first_records.md, as a test: `plan` with no prior (record all), the units' processes with
    their traces, `opened`, the join, `store`; then an edit, `plan` against the stored record, the changed units alone run,
    and the record of THAT run holds every unit, fresh and taken, and is the prior of the next."""
    monkeypatch.setattr(R, "index_lanes", lambda src=None: LANES)
    # (a store a run: a record's file name is its front's bytes and the second, and both runs here have one front)
    models, kept, kept1 = str(cs.verify_models()), tmp_path / "records", tmp_path / "records1"

    def plan(name, lib, *priors):
        out = tmp_path / name
        assert R.main(["plan", "--lib-dir", str(lib), "--name", NAME, "--out", str(out), "--units", " ".join(UNITS),
                       "--facts-column", "", "--models-dir", models, *(w for p in priors for w in ("--prior", str(p)))]) == 0
        return out, json.loads((out / "reuse-plan.json").read_text())
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    first, said = plan("first", lib0)
    assert said["changed"] == UNITS and said["bound"] is True
    # b's three tests are few and run in one process, which opened a's library for the one that builds a KMeans
    _run(first, lib0, {"a": ["a"], "b": ["a", "b"], "c": ["c"]})
    record0 = R.store(first, "cpu", store_dir=kept)
    assert record0 is not None and R.prior_records("cpu", store=kept, root=tmp_path / "no-tree") == [record0]
    assert R.tests_opened("b", R.load_record(record0)) == dict.fromkeys(LANES["b"], ["a", "b"])
    assert decide(lib0, [record0])["changed"] == []
    # an edit of a: a's tests and those of b's process run; c is taken from the record
    data["x/a_kernel.mojo"] += "x"
    lib1 = build(tmp_path / "lib1", keys_of(), dict(BYTES, a=b"another a"))
    second, said = plan("second", lib1, record0)
    assert said["changed"] == ["a", "b"] and said["unchanged"] == ["c"] and (second / "units/c/reused").is_file()
    assert (said["lanes_changed"], said["lanes_unchanged"]) == (5, 1)
    _run(second, lib1, {"a": ["a"], "b": ["a", "b"]})
    record1 = R.store(second, "cpu", store_dir=kept1)
    # the run in part is one whole record: the units that ran and the one that was taken, each with what its process opened
    rec = R.load_record(record1)
    assert sorted(rec["units"]) == UNITS and R.tests_opened("c", rec) == {"svd": ["c"]}
    assert decide(lib1, [record1])["changed"] == []
    # and it is the prior of the next: an edit of c runs c's test alone
    data["x/c_only.mojo"] += "x"
    lib2 = build(tmp_path / "lib2", keys_of(), dict(BYTES, a=b"another a", c=b"another c"))
    assert ran(decide(lib2, [record1])) == {"c": LANES["c"]}
    # against the first record the same build runs what both edits reach
    assert ran(decide(lib2, [record0])) == LANES
