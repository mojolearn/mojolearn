# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CORE and BROAD measurement lists (tools/ops/measure_core_rows.tsv, tools/ops/measure_broad_rows.tsv; lane
measure-lists-1, 2026-11-30) against the board's own plan, and the 0.9.0 family lanes behind them
(tools/bench_board_families.py). Static: the planner's plan, no fit, no GPU, no mojolearn import."""
import json
import os
import sys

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
    with open(RECIPES) as fh:
        paper = json.load(fh)["race_ids"]
    planned = set(plan()["full"])
    # a changed paper race (PC.CHANGED_ROWS, 2026-11-30: the per-token decode rows) is listed under its new id
    live = [PC.live_race_id(i) for i in paper]
    assert [r["id"] for r in core if "paper" in r["reasons"]] == [i for i in live if i in planned]
    fams = [x for r in core for x in r["reasons"] if x.startswith("family:")]
    assert len(fams) == len(set(fams)), "one representative per family"
    for r in core:
        assert r["reasons"] in (["paper"],) or (len(r["reasons"]) == 1 and r["reasons"][0].startswith("family:")), r


def test_every_family_lane_is_planned_and_listed():
    P = plan()
    A = P["planner"].ALGOS
    F = A._EXTRA.FAM
    broad = set(ids(BROAD))
    for slug in F.SLUGS:
        spec = A.LANES[slug]
        assert spec["kind"] == "extra" and spec["task"] == "fam", slug
        for ds in spec["datasets"]:
            rid = "algos/%s/%s/rows=full" % (slug, ds)
            assert rid in broad, rid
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
