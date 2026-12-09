# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CORE and BROAD measurement lists (tools/ops/measure_core_rows.tsv, tools/ops/measure_broad_rows.tsv; lane
measure-lists-1, 2026-11-30) against the board's own plan, and the 0.9.0 family lanes behind them
(tools/bench_board_families.py). Static: the planner's plan, no fit, no GPU, no mojolearn import."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "ops"))
sys.path.insert(0, HERE)
import paper_compare as PC  # noqa: E402
import targeted_rows as TR  # noqa: E402

PLANNER = os.path.join(HERE, "bench_board.py")
CORE = os.path.join(HERE, "ops", "measure_core_rows.tsv")
BROAD = os.path.join(HERE, "ops", "measure_broad_rows.tsv")
RECIPES = os.path.join(REPO, "bench", "results", "paper_compare", "recipes-nvidia.json")

_PLAN = {}


def plan():
    if not _PLAN:
        planner = PC.load_planner(PLANNER)
        full, _smoke, missing, _bargs, races = PC.plan_all(planner, "nvidia")
        _PLAN.update(planner=planner, full=full, missing=missing, races={r["race_id"]: r for r in races})
    return _PLAN


def ids(path):
    return [r["id"] for r in TR.read_rows(path)]


def test_broad_is_every_race_the_board_plans():
    got = ids(BROAD)
    assert len(got) == len(set(got)), "a race listed twice"
    want = set(plan()["full"])
    assert set(got) == want, ("BROAD differs from plan_all('nvidia'): missing %s, not planned %s"
                              % (sorted(want - set(got))[:20], sorted(set(got) - want)[:20]))


def test_core_is_the_paper_plus_one_race_per_family_and_inside_broad():
    core = TR.read_rows(CORE)
    got = [r["id"] for r in core]
    assert len(got) == len(set(got))
    assert set(got) <= set(ids(BROAD))
    assert got == ids(BROAD)[:len(got)], "BROAD starts with CORE, in CORE's order"
    fams = [x for r in core for x in r["reasons"] if x.startswith("family:")]
    assert len(fams) == len(set(fams)), "one representative per family"
    loops = [x for r in core for x in r["reasons"] if x.startswith("loop:")]
    assert len(loops) == len(set(loops)), "one LOOP row per family"
    for r in core:
        assert r["reasons"] in (["paper"],) or (len(r["reasons"]) == 1 and r["reasons"][0].startswith(
            ("family:", "loop:"))), r
    if not os.path.isfile(RECIPES):
        # a sparse checkout without bench/results (the integration worktree): the paper's recipe list is not there,
        # so the paper rows alone go unchecked (everything above still is)
        pytest.skip("bench/results/paper_compare/recipes-nvidia.json is not in this checkout (sparse); the paper "
                    "rows cannot be checked here")
    with open(RECIPES) as fh:
        paper = json.load(fh)["race_ids"]
    planned = set(plan()["full"])
    # a changed paper race (PC.CHANGED_ROWS, 2026-11-30: the per-token decode rows) is listed under its new id
    live = [PC.live_race_id(i) for i in paper]
    assert [r["id"] for r in core if "paper" in r["reasons"]] == [i for i in live if i in planned]


def test_loop_rows_time_one_call_on_the_tiny_tier():
    """lane measure-lists (2026-12-08): every LOOP lane is a CORE row with a `loop:` reason, has an infer cell (the one
    call, bench_board_algos.has_infer) on the tiny tier, and every CORE `loop:` row is a LOOP lane."""
    P = plan()
    A = P["planner"].ALGOS
    F = A._EXTRA.FAM
    loop_lanes = {slug for slug, s in F.LANES.items() if s["infer"] is not None}
    assert len(loop_lanes) >= 12, loop_lanes
    core = {r["id"]: r for r in TR.read_rows(CORE)}
    loop_rows = {i for i, r in core.items() if any(x.startswith("loop:") for x in r["reasons"])}
    assert loop_rows == {"algos/%s/synthetic/rows=full" % s for s in loop_lanes}
    for slug in loop_lanes:
        assert slug.startswith("loop-"), slug
        assert A.has_infer(slug) and A.infer_call(slug) == F.LANES[slug]["infer_text"], slug
        assert F.LANES[slug]["gen"] is F.gen_loop, slug
    assert F.LOOP_ROWS == A.SUB["tiny"], "the LOOP lanes' fit rows are the algos tiny tier"


def test_every_family_lane_is_planned_and_listed():
    P = plan()
    A = P["planner"].ALGOS
    F = A._EXTRA.FAM
    broad = set(ids(BROAD))
    fast = set(ids(FAST))
    for slug in F.SLUGS:
        spec = A.LANES[slug]
        assert spec["kind"] == "extra" and spec["task"] == "fam", slug
        for ds in spec["datasets"]:
            rid = "algos/%s/%s/rows=full" % (slug, ds)
            # a fast-only lane (modes_only, 2026-12-08: seq-amp-fit) is listed in FAST, every other one in BROAD
            assert rid in (fast if spec.get("modes_only") == ("fast",) else broad), rid
        for vendor in ("nvidia", "amd", "apple"):
            assert A.opponents(vendor, slug) == (), (slug, vendor)     # our arm only (AGENTS.md part 8)
        assert A.quality_kind(slug) in A.QUALITY_TEXT, slug
        assert all(isinstance(v, (str, int, float, bool, tuple, list, dict, type(None)))
                   for v in spec["params"].values()), slug
        # a TAB lane reads the board's staged taxi / Istella block, a synthetic one stages nothing
        assert spec["datasets"] in (("synthetic",), ("taxi", "istella")), slug


def test_rows_files_read_as_the_targeted_job_reads_them():
    for path in (CORE, BROAD):
        rows = TR.read_rows(path)
        assert rows and all(TR.is_full(r["id"]) for r in rows), path
        assert all(r["new_s"] is None and r["prior_s"] is None for r in rows), path


# ---- the FAST list (tools/ops/measure_fast_rows.tsv; lane fast-measure-prep, 2026-12-03) ------------------------------
FAST = os.path.join(HERE, "ops", "measure_fast_rows.tsv")
#: the NVIDIA/AMD fast decision modules: every route constant in them is a row's reason or named under NO ROW
FAST_MODULES = ("core/classical_fast_nvamd.mojo", "autograd/neural_fast_nvamd.mojo", "core/d64_words_fast.mojo",
                "gbdt/fast_pass_switches.mojo", "xtrees/fast_pass_switches.mojo",
                "ensemble/decisiontree/batched_levelalgo/fast_pass_switches.mojo",
                "extratrees/impl/decisiontree/batched_levelalgo/fast_pass_switches.mojo")
#: the master switches (each route constant is one of them), not routes
FAST_MASTERS = {"CLASSICAL_FAST_NVAMD", "NEURAL_FAST_NVAMD"}
#: routes a reason names that live outside the decision modules: {name: the file that holds it}
FAST_EXTRA = {"ROUTE_GEMM_MATRIX_UNITS": "checks/mode_policy.mojo", "sigmoid_fast": "sequence/ops_fast.mojo",
              "MOJOLEARN_RF_FAST_QUANTILES_FUSED": "ensemble/decisiontree/batched_levelalgo/quantiles_fast.mojo"}


def _fast_routes():
    import re
    out = set()
    for m in FAST_MODULES:
        with open(os.path.join(REPO, "src", m)) as fh:  # import-root-relative, under src/ (2026-12-09)
            out |= {n for n in re.findall(r"^comptime ([A-Z][A-Z0-9_]*)\b", fh.read(), re.M)
                    if n not in FAST_MASTERS}
    return out


def _fast_only_ids():
    """The rows of lanes the planner gives the fast mode only (modes_only, 2026-12-08): in FAST, in no identical list."""
    A = plan()["planner"].ALGOS
    return {"algos/%s/%s/rows=full" % (l, ds) for l, s in A.LANES.items() if s.get("modes_only") == ("fast",)
            for ds in s["datasets"]}


def test_fast_rows_are_broad_rows_with_route_reasons():
    rows = TR.read_rows(FAST)
    got = [r["id"] for r in rows]
    assert rows and len(got) == len(set(got)), "a race listed twice"
    only = _fast_only_ids()
    assert only and only <= set(got), sorted(only - set(got))
    assert set(got) <= set(ids(BROAD)) | only, sorted(set(got) - set(ids(BROAD)) - only)
    assert not only & set(ids(BROAD)), "a fast-only row in an identical list"
    assert all(TR.is_full(i) for i in got)
    assert all(r["new_s"] is None and r["prior_s"] is None for r in rows)
    core = {r["id"]: r["reasons"] for r in TR.read_rows(CORE)}
    for r in rows:
        assert r["reasons"] and all(x.startswith(("fast:", "loop:", "fastonly:")) for x in r["reasons"]), r
        if any(x.startswith("loop:") for x in r["reasons"]):
            assert core.get(r["id"]) == r["reasons"], r                 # a LOOP row: the same row and reason in CORE
        if any(x.startswith("fastonly:") for x in r["reasons"]):
            assert r["id"] in only, r


def test_every_fast_route_has_a_row_or_a_reason_why_not():
    with open(FAST) as fh:
        text = fh.read()
    comments = " ".join(ln for ln in text.splitlines() if ln.startswith("#"))
    reasons = {x[len("fast:"):] for r in TR.read_rows(FAST) for x in r["reasons"] if x.startswith("fast:")}
    routes = _fast_routes()
    assert not sorted(n for n in routes if n not in reasons and n not in comments), "a fast route with no row"
    for name in reasons - routes:
        assert name in FAST_EXTRA, "reason %s names no fast route" % name
        with open(os.path.join(REPO, "src", FAST_EXTRA[name])) as fh:
            assert name in fh.read(), (name, FAST_EXTRA[name])


def test_fast_rows_are_planned_by_the_fast_board():
    planner = plan()["planner"]
    full, _smoke, _missing, bargs, races = PC.plan_all(planner, "nvidia", "fast")
    assert bargs[bargs.index("--modes") + 1] == "fast"
    missing = [r["id"] for r in TR.read_rows(FAST) if r["id"] not in set(full)]
    assert not missing, missing
    plan_fast = {r["id"]: r for r in planner.plan_races("nvidia", ["fast"], planner.FAMILIES, None, planner.DATASETS)}
    for r in TR.read_rows(FAST):
        arms = plan_fast[r["id"]]["our_arms"]
        assert arms and set(arms.values()) == {"fast"}, (r["id"], arms)
