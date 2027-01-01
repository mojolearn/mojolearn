# SPDX-License-Identifier: Apache-2.0
"""tools/ops/verify_saving.py (lane w1435): what an example edit runs again of the verify, counted three ways and priced
per column. The counting and the pricing on facts written by hand (the form tools/ops/untangle_demo.py `facts_of` gives):
no scratch copy, no staging, no build. The measured report itself is the orchestrator's run (needs.txt of the lane)."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "tools"), str(REPO / "tools" / "ops")]
import verify_parts as VP  # noqa: E402
import verify_saving as S  # noqa: E402

UNITS = ("linear", "cluster", "evidence", "index")
PLAIN = ["linear: plain%d" % i for i in range(VP.PART_TESTS)]       # name nothing outside their unit
NEST = ["linear: nest%d" % i for i in range(VP.PART_TESTS)]         # each builds a class of unit cluster
OWN = ["cluster: c0"]


def facts(moved=(), front_whole="F", by_name=None, tests=None, opened=None):
    """One tree's facts: the product key of each unit of MOVED is another; FRONT_WHOLE the front's whole closure; BY_NAME
    {unit: the front as its tests read it} (default: its own word, still)."""
    by_name = by_name or {}
    rows = {}
    for u in UNITS:
        word = "moved" if u in moved else "same"
        front = by_name.get(u, "front of " + u)
        rows[u] = {"front_key": front, "run_key": "run %s %s %s" % (u, front, word),
                   "product_key": "product %s %s %s" % (u, front, word),
                   "seam_reach": [v for v in UNITS if v != u],
                   "held": {} if u == "evidence" else {"evidence": "evidence as %s reads it, over %s" % (u, front)},
                   "whole": {"front_key": front_whole, "run_key": "run %s %s %s" % (u, front_whole, word),
                             "product_key": "product %s %s %s" % (u, front_whole, word)}}
    tests = PLAIN + NEST + OWN if tests is None else tests
    named = {t: [t.split(": ")[0]] + (["cluster"] if ": nest" in t else []) for t in tests}
    return {"rows": rows, "named": named, "parts": {t: "data of " + t for t in tests},
            "opened": dict.fromkeys(tests) if opened is None else opened}


def runs(edited, clean=None, always=("index",)):
    got = S.rerun(S.keys_of(clean or facts(), always)[0], S.keys_of(edited, always)[0])
    return {word: set(got[word]) for word in S.COUNTS}


def test_an_edit_of_one_library_runs_every_test_with_no_record_and_its_openers_with_one():
    got = runs(facts(moved=("cluster",)))
    every = set(PLAIN + NEST + OWN)
    assert got["no_record"] == every                           # cluster is in every unit's reach
    assert got["opened"] == got["by_name"] == set(NEST + OWN)  # the process of the tests that build a cluster class, and its own
    # the estimate is by process: groups too small for a process of their own run in one, which opens what any of them names
    few = PLAIN[:3] + NEST[:2] + OWN
    got = runs(facts(moved=("cluster",), tests=few), facts(tests=few))
    assert got["opened"] == set(few)
    # nothing moved, and a unit nobody opens
    assert runs(facts()) == dict.fromkeys(S.COUNTS, set())
    assert runs(facts(moved=("evidence",)))["opened"] == set()


def test_a_function_added_moves_the_whole_front_and_no_front_as_a_unit_reads_it():
    added = facts(moved=("evidence",), front_whole="F with one more function")
    every = set(PLAIN + NEST + OWN)
    got = runs(added)
    assert got["no_record"] == got["opened"] == every and got["by_name"] == set()
    # every process opened the library that compiles the directory: it is held by each unit's reading of it
    got = runs(added, always=("index", "evidence"))
    assert got["opened"] == every and got["by_name"] == set()
    # keys that do not say how a unit reads it: its product key decides, and it moved
    bare, was = added, facts()
    for tree in (bare, was):
        for row in tree["rows"].values():
            row["held"] = {}
    assert runs(bare, was, always=("index", "evidence"))["by_name"] == every
    # a function one unit's tests can ask for: that unit's front moves, and the tests that run in its library
    asked = facts(front_whole="F with one more function", by_name={"cluster": "front of cluster, one more entry"})
    assert runs(asked)["by_name"] == set(NEST + OWN)


def test_the_record_says_what_a_process_opened_and_the_rest_is_estimated():
    x, y = "linear: plainx", "linear: nestx"       # (two more tests, which the record speaks of)
    tests = PLAIN + NEST + [x, y] + OWN
    said = dict.fromkeys(tests)
    said.update({y: ["linear"], x: ["cluster", "linear"]})     # (the record: nestx opened no other library, plainx did)
    clean, edited = facts(tests=tests, opened=said), facts(moved=("cluster",), tests=tests, opened=said)
    opened, recorded = S.opened_of(clean, ("index",))
    assert recorded == 2 and opened[y] == ["linear"] and opened[x] == ["cluster", "linear"]
    assert opened[NEST[1]] == ["cluster", "index", "linear"] and opened[PLAIN[1]] == ["index", "linear"]
    assert runs(edited, clean)["opened"] == set(NEST + [x] + OWN)
    # a row that names a unit nobody knows: no estimate, the whole reach
    odd = facts(moved=("cluster",))
    odd["named"][PLAIN[0]] = ["linear", "?"]
    was = facts()
    was["named"][PLAIN[0]] = ["linear", "?"]
    assert S.opened_of(was, ())[0][PLAIN[0]] is None and set(PLAIN) <= runs(odd, was)["opened"]
    # a test the edited tree adds runs under every count; one it no longer holds is no test
    more = facts(tests=PLAIN + NEST + OWN + ["cluster: new"])
    assert runs(more) == dict.fromkeys(S.COUNTS, {"cluster: new"})
    assert runs(facts(tests=PLAIN + OWN)) == dict.fromkeys(S.COUNTS, set())


def test_a_test_is_priced_by_its_recorded_time_then_by_the_cost_model_and_else_counted_apart():
    ids = {t: "estimator:" + t.split(": ")[1] for t in PLAIN + NEST + OWN}
    # four tests timed on the column (enough to measure the two rates), the others declared only, one neither
    times = {ids[t]: 2.0 for t in PLAIN[:4]}
    declared = {ident: {"lane": ident, "launches": 2, "work": 100} for ident in ids.values() if ident != ids[OWN[0]]}
    priced, rates = S.price(ids, times, declared)
    assert rates is not None and priced[PLAIN[0]] == 2.0 and priced[OWN[0]] is None
    assert priced[NEST[0]] is not None and priced[NEST[0]] > 0
    total, unpriced = S.seconds(PLAIN[:4] + OWN, priced)
    assert (total, unpriced) == (8.0, 1)
    # a column with no record prices nothing, and says so by its count
    nothing, rates = S.price(ids, {}, declared)
    assert rates is None and set(nothing.values()) == {None} and S.seconds(PLAIN, nothing) == (0, len(PLAIN))


def test_the_report_says_each_count_and_each_columns_share():
    clean, edited = facts(), facts(moved=("cluster",))
    ids = {t: "estimator:" + t.split(": ")[1] for t in PLAIN + NEST + OWN}
    times = {"cpu": {ident: 1.0 for ident in ids.values()}, "cuda": {}}
    rows, recorded, total = S.report(clean, {"ridge": edited, "schema": "EDIT OR GENERATOR FAILED: x"}, ids, times, {})
    assert (recorded, total) == (0, 17) and [r["count"] for r in rows] == list(S.COUNTS)
    assert [(r["run"], r["kept"]) for r in rows] == [(17, 0), (9, 8), (9, 8)]
    assert [r["columns"]["cpu"]["run_s"] for r in rows] == [17.0, 9.0, 9.0] and rows[1]["columns"]["cpu"]["saved_s"] == 8.0
    assert rows[0]["columns"]["cuda"] == {"run_s": 0, "all_s": 0, "saved_s": 0, "unpriced": 17}
    text = S.report_text(rows, recorded, total, ("index",))
    assert "ESTIMATE for 17 of 17 tests" in text and "ridge: Change Ridge's arithmetic (17 verify tests)" in text
    assert "(ii)  what it opened   run      9  keep      8   cpu      9.0 s of     17.0 ( 52.9%)" in text
    assert "+17 unpriced" in text and "counted from the recorded CPU column" in S.report_text(rows, 17, 17, ())
    table = S.table_text(rows).splitlines()
    assert table[0].split("\t")[:5] == ["edit", "count", "tests", "run", "kept"] and len(table) == 4
    assert len({line.count("\t") for line in table}) == 1 and table[2].split("\t")[:5] == ["ridge", "opened", "17", "9", "8"]


def test_the_example_edits_are_the_health_records():
    import untangle_demo as UD
    assert set(S.EDITS) <= set(UD.HEALTH)
