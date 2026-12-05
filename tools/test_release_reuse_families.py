# SPDX-License-Identifier: Apache-2.0
"""tools/release_families.py and its use by tools/release_reuse.py (AGENTS.md part 4, "A release rebuilds and
re-records only the families that changed", Andrew 2026-11-28): the map covers every binding, the plan is whole per
family, merged files tie families, shared reaches every lane, and a kept family's columns must rest on the shipped
bytes. Synthetic plans, tables and records only: nothing is built, archived or recorded."""
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import release_families as RF  # noqa: E402
import release_reuse as RR  # noqa: E402


def fam(lanes=None, rules=(), families=None, shared=None, shared_items=None, tests=None):
    """The checkout's map with these lanes. `shared` ({lane: [shared item]}) gives lanes a shared set; without it
    no lane has one (every lane's shared loads are unknown), whatever `derive --write` stored in the checkout.
    `tests` ({lane: family or [families]}) are the declarations (`lane_tests`); none unless given."""
    doc = dict(RF.load().doc)
    if families is not None:
        doc["families"] = families
    doc.update(lanes=dict(lanes or {}), lane_rules=[list(r) for r in rules], lane_tests=dict(tests or {}))
    sets, lane_sets = RF.shared_sets(dict(shared or {}))
    doc.update(shared_sets=sets, lane_shared=lane_sets)
    built = RF.Families(dict(doc, shared_items=[]))
    doc["shared_items"] = sorted(built.current_shared_items()) if shared_items is None else list(shared_items)
    return RF.Families(doc)


def row(name, decision="REUSE", target=RR.LINUX, vendor="cuda", arch="sm_89", tier="identical", reason=None):
    key = "/".join((target, vendor, arch or "-", tier, name))
    return dict(key=key, target=target, vendor=vendor, arch=arch, tier=tier, name=name, decision=decision,
                set_rel="%s/%s.so" % (tier, name),
                reason=reason or ("identity unchanged" if decision == "REUSE" else "changed: closure (gbdt/boost.mojo)"),
                identity_digest="d-" + name, reuse_from=dict(version="0.8.67") if decision == "REUSE" else None)


def plan_of(rows, runtime="REUSE"):
    return dict(rows=rows, runtime=dict(decision=runtime, reason="identity unchanged" if runtime == "REUSE"
                                        else "changed: toolchain"))


NO_MERGED = {"dirs": {}}


# ---------------------------------------------------------------- the map
def test_every_binding_the_release_and_the_builds_know_has_exactly_one_family():
    f = RF.load()
    names = RF.known_bindings()
    assert names and RF.check(f, names, []) == []
    assert {f.binding(n) for n in names} <= set(f.families)
    # a host binding sits with its device twin, the Metal 1 build with its binding
    assert f.binding("_mojolearn_gbdt") == f.binding("_mojolearn_gbdt_host") == "trees"
    assert f.binding("_mojolearn_estimators_m1") == f.binding("_mojolearn_estimators")


def test_the_map_refuses_a_binding_in_two_families_an_unknown_family_and_no_shared():
    doc = dict(RF.load().doc)
    with pytest.raises(SystemExit, match="in two families"):
        RF.Families(dict(doc, families=dict(doc["families"], extra=["_mojolearn_gbdt"])))
    with pytest.raises(SystemExit, match="unknown family"):
        RF.Families(dict(doc, lanes={"knn": "nope"}))
    with pytest.raises(SystemExit, match="no 'shared' family"):
        RF.Families(dict(doc, families={k: v for k, v in doc["families"].items() if k != "shared"}))


def test_check_refuses_a_binding_or_a_lane_with_no_family_and_a_lane_loading_another_family():
    f = fam(lanes={"gbdt-rmse": "trees", "knn": "cluster"})
    problems = RF.check(f, ["_mojolearn_gbdt", "_mojolearn_nope"], ["gbdt-rmse", "orphan"],
                        {"gbdt-rmse": ["_mojolearn_gbdt", "_mojolearn"], "knn": ["_mojolearn_x_neighbors",
                                                                                "_mojolearn_gbdt"]})
    assert any("binding _mojolearn_nope has no family" in p for p in problems)
    assert any("lane orphan has no family" in p for p in problems)
    assert any(p.startswith("lane knn is in family cluster but loads _mojolearn_gbdt (trees)") for p in problems)
    assert not any("gbdt-rmse" in p for p in problems)            # its own family and shared only
    # the committed families come from derive --write (b77574c45f and before): a lane nobody declared has none
    # (the check above refuses it), where the old `*` -> shared rule gave every lane one
    assert RF.load().lane("anything") is None


def test_derive_gives_a_lane_the_set_of_families_it_loads_and_shared_only_when_unknown():
    lanes, problems = RF.derive(fam(), {"gbdt-rmse": ["_mojolearn_gbdt", "_mojolearn_gbdt_host", "_mojolearn"],
                                        "pipeline": ["_mojolearn_gbdt", "_mojolearn_x_prep"],
                                        "core-only": ["_mojolearn"], "odd": ["_mojolearn_unknown"]})
    # one family: its name; several: the sorted list; none, or a binding with no family: shared (unknown)
    assert lanes == {"gbdt-rmse": "trees", "pipeline": ["prep", "trees"], "core-only": "shared", "odd": "shared"}
    assert problems == ["lane odd loads binding(s) with no family: _mojolearn_unknown"]
    lines = RF.derive_table(fam(), lanes)
    assert lines[0].startswith("DERIVED-SETS 4 lane(s): 1 family 1, 2 families 1; shared (unknown loads")
    by = {l.split()[1]: l for l in lines[1:]}
    assert "records    4 of 4 lane(s)" in by["trees"] and "(2 load it, 2 shared)" in by["trees"]
    assert "records    3 of 4 lane(s)" in by["prep"] and "records    2 of 4 lane(s)" in by["neural"]
    # derive --list-unknown and --list-binding (lane lane-loads-3): the shared lanes with what they load, and a
    # binding's lanes with their sets
    loads = {"gbdt-rmse": ["_mojolearn_gbdt", "_mojolearn_gbdt_host", "_mojolearn"],
             "pipeline": ["_mojolearn_gbdt", "_mojolearn_x_prep"], "core-only": ["_mojolearn"],
             "odd": ["_mojolearn_unknown"]}
    assert RF.unknown_lines(fam(), loads, lanes) == [
        "UNKNOWN core-only: _mojolearn (shared)", "UNKNOWN odd: _mojolearn_unknown (NO-FAMILY)"]
    assert RF.binding_lines(fam(), loads, lanes, ["_mojolearn_gbdt"]) == [
        "BINDING _mojolearn_gbdt (trees): 2 lane(s)", "BINDING-LANE _mojolearn_gbdt gbdt-rmse: trees",
        "BINDING-LANE _mojolearn_gbdt pipeline: prep+trees"]


def test_a_lane_of_several_families_records_when_any_of_them_does_and_only_then():
    f = fam(lanes={"stack": ["kernel", "trees"], "svc": "kernel", "mlp": "neural", "cv": "shared"})
    assert f.lane_families("stack") == ("kernel", "trees") and f.lane("stack") == "shared"
    assert f.lane_families("svc") == ("kernel",) and f.lane("svc") == "kernel"
    assert f.lane_families("cv") == ("shared",) and f.lane_families("orphan") is None
    order = ["stack", "svc", "mlp", "cv"]

    def recorded(*names):
        return RF.lanes_to_record(dict(families=[dict(family=n, record=n in names) for n in f.names()]), order, f)
    assert recorded("shared", "trees") == ["stack", "cv"]            # trees alone: the set that holds it, and shared
    assert recorded("shared", "kernel") == ["stack", "svc", "cv"]
    assert recorded("shared", "neural") == ["mlp", "cv"]             # neither family of `stack` changed: it keeps
    assert recorded() == []
    # the shared core changing marks every family (apply), so every set records
    out = RF.apply(plan_of([row("_mojolearn", "BUILD"), row("_mojolearn_svm"), row("_mojolearn_gbdt"),
                            row("_mojolearn_training")]), f, merged=NO_MERGED)
    assert RF.lanes_to_record(out, order, f) == order
    # a list that is empty or names shared is unknown, the safe side; an unknown family in a list is refused
    assert fam(lanes={"a": []}).lane_families("a") == ("shared",)
    assert fam(lanes={"a": ["shared", "trees"]}).lane_families("a") == ("shared",)
    with pytest.raises(SystemExit, match="unknown family"):
        fam(lanes={"a": ["trees", "nope"]})
    with pytest.raises(SystemExit, match="a family or a list"):
        fam(lanes={"a": 3})
    # check: a set lane may load its families and shared, nothing else
    problems = RF.check(f, [], order, {"stack": ["_mojolearn_svm", "_mojolearn_gbdt", "_mojolearn"],
                                       "svc": ["_mojolearn_svm", "_mojolearn_x_prep"]})
    assert problems == ["lane svc is in family kernel but loads _mojolearn_x_prep (prep)"]
    problems = RF.check(f, [], order, {"stack": ["_mojolearn_svm", "_mojolearn_training"]})
    assert problems == ["lane stack is in family kernel+trees but loads _mojolearn_training (neural)"]


# ---------------------------------------------------------------- the plan, whole per family
def test_one_changed_binding_builds_its_family_whole_on_every_target_and_nothing_else():
    rows = [row("_mojolearn_gbdt", "BUILD"), row("_mojolearn_rf"), row("_mojolearn_rf", vendor="hip", arch="gfx942"),
            row("_mojolearn_rf", target=RR.MACOS, vendor="metal", arch="apple"),
            row("_mojolearn_gbdt_host", vendor="host", arch="", tier="host"),
            row("_mojolearn_svm"), row("_mojolearn_training")]
    p = plan_of(rows)
    out = RF.apply(p, fam(), merged=NO_MERGED)
    by = RF.by_name(out)
    assert by["trees"]["decision"] == "BUILD" and "_mojolearn_gbdt" in by["trees"]["reason"]
    assert "changed: closure (gbdt/boost.mojo)" in by["trees"]["reason"]     # which file's digest changed
    assert by["trees"]["record"] and by["trees"]["built"] == 1 and by["trees"]["bindings"] == 5
    assert all(r["decision"] == "BUILD" for r in rows if r["family"] == "trees")
    assert all(r["reuse_from"] is None for r in rows if r["family"] == "trees")
    assert any("family trees builds whole" in r["reason"] for r in rows if r["name"] == "_mojolearn_rf")
    assert by["kernel"]["decision"] == "REUSE" and not by["kernel"]["record"]
    assert by["neural"]["decision"] == "REUSE" and not by["neural"]["record"]
    # shared's lanes load several families: they record whenever one family records
    assert by["shared"]["decision"] == "REUSE" and by["shared"]["record"]
    assert p["families"] is out and out["schema"] == RF.PLAN_SCHEMA


def test_a_merged_file_ties_the_families_it_serves():
    merged = {"dirs": {"identical": {"path": "identical", "groups": {
        "_mojolearn_native_trees": ["_mojolearn_gbdt", "_mojolearn_svm"],
        "_mojolearn_native_sequence": ["_mojolearn_training"]}, "optional": {}}}}
    rows = [row("_mojolearn_gbdt", "BUILD"), row("_mojolearn_svm"), row("_mojolearn_training")]
    by = RF.by_name(RF.apply(plan_of(rows), fam(), merged=merged))
    assert by["kernel"]["decision"] == "BUILD" and by["kernel"]["record"]
    assert "shares the merged file identical/_mojolearn_native_trees with family trees" in by["kernel"]["reason"]
    assert by["neural"]["decision"] == "REUSE" and not by["neural"]["record"]


def test_shared_or_the_runtime_building_records_every_family_and_keeps_their_bytes():
    rows = [row("_mojolearn", "BUILD"), row("_mojolearn_svm"), row("_mojolearn_training")]
    by = RF.by_name(RF.apply(plan_of(rows), fam(), merged=NO_MERGED))
    assert by["shared"]["decision"] == "BUILD"
    assert all(f["record"] for f in by.values())
    assert by["kernel"]["decision"] == "REUSE" and "shared builds" in by["kernel"]["record_reason"]
    assert next(r for r in rows if r["name"] == "_mojolearn_svm")["decision"] == "REUSE"
    rows = [row("_mojolearn"), row("_mojolearn_svm")]
    by = RF.by_name(RF.apply(plan_of(rows, runtime="BUILD"), fam(), merged=NO_MERGED))
    assert by["shared"]["decision"] == "BUILD" and "runtime .libs" in by["shared"]["reason"]
    assert by["kernel"]["record"]


def test_nothing_changed_keeps_every_family_and_records_nothing():
    rows = [row("_mojolearn"), row("_mojolearn_svm"), row("_mojolearn_gbdt")]
    out = RF.apply(plan_of(rows), fam(), merged=NO_MERGED)
    assert not RF.recording(out) and all(f["decision"] == "REUSE" for f in out["families"])
    assert RF.lanes_to_record(out, ["a", "b"], fam(lanes={"a": "trees", "b": "shared"})) == []


def test_rebuild_all_builds_and_records_everything():
    rows = [row("_mojolearn"), row("_mojolearn_svm")]
    p = plan_of(rows)
    out = RF.apply(p, fam(), merged=NO_MERGED, rebuild_all=True)
    assert all(f["decision"] == "BUILD" and f["record"] and f["reason"] == "--rebuild-all" for f in out["families"])
    assert all(r["decision"] == "BUILD" for r in rows) and p["runtime"]["decision"] == "BUILD" and out["rebuild_all"]


def test_a_row_with_no_family_stops_the_plan():
    with pytest.raises(SystemExit, match="no family for binding"):
        RF.apply(plan_of([row("_mojolearn_brand_new")]), fam(), merged=NO_MERGED)


def test_the_lanes_of_the_recording_families_in_order():
    f = fam(lanes={"gbdt-rmse": "trees", "svc": "kernel", "cross-val": "shared"})
    fplan = dict(families=[dict(family="shared", record=True), dict(family="trees", record=True),
                           dict(family="kernel", record=False)])
    assert RF.lanes_to_record(fplan, ["svc", "gbdt-rmse", "cross-val"], f) == ["gbdt-rmse", "cross-val"]
    with pytest.raises(SystemExit, match="no family"):
        RF.lanes_to_record(fplan, ["orphan"], fam(lanes={}, rules=()))


def test_render_states_per_family_bytes_lanes_and_the_reason():
    rows = [row("_mojolearn_gbdt", "BUILD"), row("_mojolearn_svm")]
    text = "\n".join(RF.render(RF.apply(plan_of(rows), fam(), merged=NO_MERGED)))
    assert "release families:" in text and "BUILD" in text and "KEEP" in text
    assert any(l.split()[:3] == ["trees", "BUILD", "RECORD"] for l in text.splitlines()[2:])
    assert any(l.split()[:3] == ["kernel", "REUSE", "KEEP"] for l in text.splitlines()[2:])


def test_release_reuse_render_prints_the_family_table():
    rows = [row("_mojolearn_gbdt", "BUILD"), row("_mojolearn_svm")]
    p = dict(plan_of(rows), commit="c" * 40, previous=dict(version="0.8.67", channel="pypi", source_commit="p" * 40),
             previous_identities_from="record", considered=[], legs=["cuda-sm_89"],
             leg_reasons={"cuda-sm_89": "a binding builds"})
    p["runtime"].update(identity_digest="r")
    RF.apply(p, fam(), merged=NO_MERGED)
    text = RR.render(p)
    assert "release families: " in text and "trees" in text


# ---------------------------------------------------------------- kept columns rest on the shipped bytes
def world(tmp_path, wheels=True, cells=True):
    src = tmp_path / "src"
    table = src / RF.TABLE
    table.parent.mkdir(parents=True)
    rec_dir = src / RF.RECORDS / "2026-11-20" / "amd"
    rec_dir.mkdir(parents=True)
    (rec_dir / "kernel.identical.json").write_text(json.dumps(dict(run=dict(wheels=[
        dict(name="mojolearn_amd-0.8.67.whl", sha256="a" * 64, version="0.8.67")] if wheels else []))))
    doc = dict(records=[dict(dir="2026-11-20/amd", file="kernel.identical.json", commit="k" * 40, vendor="amd",
                             **{"class": "amd"})],
               cells={"svc/base": {"train": dict(ref="h", cols={"amd": 0})}} if cells else {})
    table.write_text(json.dumps(doc))
    return src


def kept_plan():
    rows = [row("_mojolearn_gbdt", "BUILD"), row("_mojolearn_svm")]
    p = dict(plan_of(rows), host_toolchain=None)
    RF.apply(p, fam(), merged=NO_MERGED)
    return p


def test_a_kept_family_whose_cells_rest_on_todays_identity_from_release_wheels_is_kept(tmp_path, monkeypatch):
    p = kept_plan()
    f = fam(lanes={"svc": "kernel", "gbdt-rmse": "trees"})
    monkeypatch.setattr(RF, "_family_digests", lambda rows, commit, cache, root, tc: {r["key"]: r["identity_digest"]
                                                                                     for r in rows})
    assert RF.kept_refusals(p, ["svc", "gbdt-rmse"], f, source_root=world(tmp_path)) == {}
    assert RF.settle(p, ["svc", "gbdt-rmse"], f, source_root=world(tmp_path / "again")) == ["gbdt-rmse"]


@pytest.mark.parametrize("case", ["moved", "no-wheels", "no-cell"])
def test_a_kept_family_whose_columns_do_not_rest_on_the_shipped_bytes_records(tmp_path, monkeypatch, case):
    p = kept_plan()
    f = fam(lanes={"svc": "kernel", "gbdt-rmse": "trees"})
    monkeypatch.setattr(RF, "_family_digests", lambda rows, commit, cache, root, tc: {
        r["key"]: ("other" if case == "moved" else r["identity_digest"]) for r in rows})
    src = world(tmp_path, wheels=case != "no-wheels", cells=case != "no-cell")
    why = RF.kept_refusals(p, ["svc", "gbdt-rmse"], f, source_root=src)
    assert set(why) == {"kernel"}
    assert {"moved": "had another identity", "no-wheels": "names no installed wheels",
            "no-cell": "has no recorded cell"}[case] in why["kernel"]
    lanes = RF.settle(p, ["svc", "gbdt-rmse"], f, source_root=src)
    assert lanes == ["svc", "gbdt-rmse"]
    assert "do not rest on the shipped bytes" in RF.by_name(p["families"])["kernel"]["record_reason"]


# ---------------------------------------------------------------- the CLI the recorders call
def test_the_lanes_command_maps_families_to_lanes(tmp_path):
    lanes = tmp_path / "lanes.txt"
    lanes.write_text("knn,ols\n")
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "tools" / "release_families.py"), "lanes", *a,
                                     "--lanes-file", str(lanes)], capture_output=True, text=True, timeout=120)
    # the committed families (derive --write): a lane records when any family it loads is selected
    fams = sorted(set(RF.load().lane_families("knn")) | set(RF.load().lane_families("ols")))
    p = run("--families", ",".join(fams))
    assert p.returncode == 0 and p.stdout.strip().splitlines()[-1] == "knn,ols"
    p = run("--families", "none")
    assert p.returncode == 0 and p.stdout.strip() == ""
    p = run("--families", "nope")
    assert p.returncode != 0 and "unknown famil" in p.stderr


# ---------------------------------------------------------------- one family per merged file (lane family-groups-1)
def test_no_merged_file_of_this_checkout_holds_two_families():
    f = RF.load()
    assert RF.merged_span_problems(f) == []
    # every directory set, the optional byte LM in its group, and so each macOS <stem>_m1 file (a subset of a group)
    for key, members in RF.merged_files(f.merged):
        assert len({f.binding(m) for m in members}) == 1, key
    # the regroup moved no member in or out of a directory set and kept every module name
    names = {d: sorted(m for k, ms in RF.merged_files(f.merged) if k.startswith(d + "/") for m in ms)
             for d in ("fast", "identical", "host")}
    # 57 since lane host-split-1 (2026-11-28): the composition host, one new member in its own group
    # 60 since lane family-host-split-1 (2026-11-28): the cluster, metrics and linalg runtime hosts
    # 96 host and 66 fast + the identical-only nlme pair on 2026-12-02 (the post-0.9.0 families and GPU-gap round)
    assert len(names["host"]) == len(set(names["host"])) == 96
    assert len(names["identical"]) == len(set(names["identical"])) == 68
    assert set(names["identical"]) - set(names["fast"]) == {"_mojolearn_nlme", "_mojolearn_nlme_ext"}
    assert set(names["fast"]) <= set(names["identical"])
    assert "_mojolearn_byte_lm" in names["identical"]


def test_check_refuses_a_merged_file_that_spans_families():
    merged = {"dirs": {"host": {"path": "host", "groups": {
        "_mojolearn_native_host": ["_mojolearn_core_host", "_mojolearn_linalg_host"],
        "_mojolearn_native_forest_host": ["_mojolearn_gbdt_host", "_mojolearn_rf_host"]},
        "optional": {"_mojolearn_svm_host": {"group": "_mojolearn_native_forest_host", "platforms": ["linux"]}}}}}
    problems = RF.merged_span_problems(fam(), merged)
    assert len(problems) == 2
    assert any(p.startswith("merged file host/_mojolearn_native_host holds bindings of 2 families") and
               "linalg: _mojolearn_linalg_host" in p and "shared: _mojolearn_core_host" in p for p in problems)
    # an optional member counts in the group it joins
    assert any("host/_mojolearn_native_forest_host" in p and "kernel: _mojolearn_svm_host" in p for p in problems)
    merged["dirs"]["host"]["groups"]["_mojolearn_native_host"] = ["_mojolearn_core_host"]
    merged["dirs"]["host"]["optional"] = {}
    assert RF.merged_span_problems(fam(), merged) == []


def test_the_tokenizer_host_owner_is_shared():
    f = RF.load()
    assert f.binding("_mojolearn_tokenizer_host") == "shared"
    assert f.binding("_mojolearn_x_tokenizer") == "tokenizer"
    # the catalog host owns the model catalog and the language-model corpus doors: neural (cd82b231bd)
    assert f.binding("_mojolearn_runtime_catalog_host") == "neural"


# ---------------------------------------------------------------- the Python glue is in a family's identity
def py_fam(rules):
    doc = dict(RF.load().doc)
    doc["python"] = dict(root="bindings/mojolearn", rules=[list(r) for r in rules])
    return RF.Families(doc)


def test_every_python_file_of_this_checkout_has_a_family_and_no_family_file_is_imported_across():
    f = RF.load()
    assert RF.python_problems(f) == []
    assert f.python("_expansion_cnn.py") == "neural" and f.python("linalg_fast.py") == "linalg"
    assert f.python("_backend.py") == f.python("host_surface.py") == f.python("models/causal_lm.py") == "shared"
    # per-file families (lane py-glue-1, 2026-11-28): leaf modules have a family by name; what a shared file imports,
    # a composition, and a new file under a pattern stay shared
    assert f.python("ops.py") == f.python("importers/_program.py") == f.python("models/_catalog.py") == "neural"
    assert f.python("_x_sequence_ets.py") == "neural" and f.python("_x_sequence_autoarima.py") == "series"
    # _expansion_ann.py imports the shared hub parts, so derive --write gives it shared (395011ca9a); its fragment is
    # cluster's
    assert f.python("_surface_ann.py") == "cluster" and f.python("_surface_trees.py") == "trees"
    assert f.python("_expansion_ann.py") == "shared"
    assert f.python("_x_sequence_model.py") == f.python("_training_impl.py") == f.python("_expansion_trees.py") == "shared"
    assert f.python("_x_sequence_new.py") == f.python("importers/new.py") == f.python("models/__init__.py") == "shared"
    assert f.python("_surface_new.py") is None                # a new lane fragment must be given its family
    # verification tooling, tests and the version string are not product glue
    for rel in ("_verify.py", "_verify_light.py", "_verification_catalog.py", "__main__.py", "tests/test_x.py",
                "verify_reference/table.json", "_version.py", "ALPHA_API.md"):
        assert f.python(rel) == RF.PY_NOT_GLUE, rel
    assert f.python("_brand_new_module.py") is None           # a new runtime file must be given a family


def test_python_problems_refuse_an_unmapped_file_a_cross_family_import_and_another_familys_binding(tmp_path):
    base = tmp_path / "bindings/mojolearn"
    (base / "sub").mkdir(parents=True)
    files = {"_trees_glue.py": "from . import _common\nNAME = '_mojolearn_gbdt'\n",
             "_common.py": "X = 1\n",
             "_linear_glue.py": "from ._trees_glue import (\n    NAME,\n)\nB = '_mojolearn_estimators'\n",
             "_kernel_glue.py": "import os\nB = '_mojolearn_gbdt_host'\n",
             "_verify_thing.py": "from . import _trees_glue\n",
             "sub/__init__.py": "",
             "sub/inner.py": "from .. import _trees_glue\nfrom mojolearn import _common\n",
             "orphan.py": "X = 2\n"}
    for rel, text in files.items():
        (base / rel).write_text(text)
    f = py_fam([("_verify*.py", "-"), ("_trees_glue.py", "trees"), ("_linear_glue.py", "linear"),
                ("_kernel_glue.py", "kernel"), ("_common.py", "shared"), ("sub/*", "shared")])
    problems = RF.python_problems(f, root=tmp_path, files=sorted(files), workers=1)
    assert "python file bindings/mojolearn/orphan.py has no family (bindings/release_families.json python.rules)" in problems
    assert any(p.startswith("python glue _trees_glue.py is in family trees but _linear_glue.py (linear) imports it")
               for p in problems)
    assert any(p.startswith("python glue _trees_glue.py is in family trees but sub/inner.py (shared) imports it")
               for p in problems)
    assert any(p == "python glue _kernel_glue.py is in family kernel but names _mojolearn_gbdt_host (trees)"
               for p in problems)
    # verification tooling may import anything; a family file may import shared glue and name its own bindings
    assert not any("_verify_thing.py" in p or "_common.py is in family" in p for p in problems)
    assert len(problems) == 4
    assert RF.python_problems(py_fam([("*", "nope")]), root=tmp_path, files=["orphan.py"], workers=1)[0] == \
        "python rule * names the unknown family 'nope'"


def test_python_digests_and_owner_follow_the_first_matching_rule():
    f = py_fam([("tests/*", "-"), ("_a.py", "trees"), ("_*.py", "shared")])
    assert [RF.python_owner(f, r) for r in ("tests/t.py", "_a.py", "_b.py", "new.py")] == [None, "trees", "shared", "shared"]
    one = RF.python_digests(f, {"_a.py": "1" * 40, "_b.py": "2" * 40, "tests/t.py": "3" * 40})
    two = RF.python_digests(f, {"_a.py": "9" * 40, "_b.py": "2" * 40, "tests/t.py": "4" * 40})
    assert one["trees"] != two["trees"] and one["shared"] == two["shared"] and one["kernel"] == two["kernel"]


def test_python_glue_names_the_changed_files_per_family(tmp_path):
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t",
                                     *a], check=True, capture_output=True, text=True).stdout.strip()
    base = tmp_path / "bindings/mojolearn"
    (base / "tests").mkdir(parents=True)
    git("init", "-q")
    for rel, text in (("_a.py", "1"), ("_b.py", "1"), ("_version.py", "1"), ("tests/t.py", "1"), ("gone.py", "1")):
        (base / rel).write_text(text)
    git("add", "-A")
    git("commit", "-q", "-m", "one")
    first = git("rev-parse", "HEAD")
    f = py_fam([("tests/*", "-"), ("_version.py", "-"), ("_a.py", "trees"), ("_b.py", "shared")])
    assert RF.python_glue(f, first, first, root=tmp_path)["changed"] == {}
    for rel in ("_a.py", "_version.py", "tests/t.py"):
        (base / rel).write_text("2")
    (base / "gone.py").unlink()
    git("add", "-A")
    git("commit", "-q", "-m", "two")
    glue = RF.python_glue(f, "HEAD", first, root=tmp_path)
    # the version string and the tests are not glue; a file no rule matches is shared's (the safe side)
    assert glue["changed"] == {"trees": ["_a.py"], "shared": ["gone.py"]}
    assert glue["digests"]["trees"] != RF.python_glue(f, first, first, root=tmp_path)["digests"]["trees"]
    # no previous source commit, or one this clone lacks: nothing is known unchanged, every lane records
    for prev in (None, "0" * 40):
        assert list(RF.python_glue(f, "HEAD", prev, root=tmp_path)["changed"]) == ["shared"]


def test_changed_python_glue_records_its_family_and_reuses_its_binaries():
    rows = [row("_mojolearn"), row("_mojolearn_svm"), row("_mojolearn_gbdt"), row("_mojolearn_training")]
    p = plan_of(rows)
    out = RF.apply(p, fam(), merged=NO_MERGED, python=dict(changed={"kernel": ["_svm_glue.py"]},
                                                          digests={"kernel": "k", "shared": "s"}))
    by = RF.by_name(out)
    assert by["kernel"]["decision"] == "REUSE" and by["kernel"]["record"]
    assert "its Python glue changed (_svm_glue.py)" in by["kernel"]["record_reason"]
    assert all(r["decision"] == "REUSE" for r in rows)              # no binary reads a Python file
    assert not by["trees"]["record"] and not by["neural"]["record"]
    assert by["shared"]["record"] and "one records" in by["shared"]["record_reason"]
    assert out["python_digests"] == {"kernel": "k", "shared": "s"}
    assert RF.lanes_to_record(out, ["svc", "gbdt-rmse", "cv"], fam(lanes={"svc": "kernel", "gbdt-rmse": "trees",
                                                                          "cv": "shared"})) == ["svc", "cv"]
    text = "\n".join(RF.render(out))
    assert any(l.split()[:3] == ["kernel", "REUSE", "RECORD"] for l in text.splitlines()[2:])


def test_changed_shared_python_glue_records_every_family():
    rows = [row("_mojolearn"), row("_mojolearn_svm"), row("_mojolearn_gbdt")]
    out = RF.apply(plan_of(rows), fam(), merged=NO_MERGED, python=dict(changed={"shared": ["_backend.py"]}))
    assert all(f["record"] and f["decision"] == "REUSE" for f in out["families"])
    assert "the shared Python glue changed (_backend.py)" in RF.by_name(out)["trees"]["record_reason"]
    # a family another map names is shared's
    out = RF.apply(plan_of([row("_mojolearn_svm")]), fam(), merged=NO_MERGED, python=dict(changed={"nope": ["x.py"]}))
    assert all(f["record"] for f in out["families"])


def test_a_kept_family_whose_python_glue_cannot_be_read_at_its_records_commit_records(tmp_path, monkeypatch):
    p = kept_plan()
    p["families"]["python_digests"] = {"kernel": "k", "shared": "s"}
    f = fam(lanes={"svc": "kernel", "gbdt-rmse": "trees"})
    monkeypatch.setattr(RF, "_family_digests", lambda rows, commit, cache, root, tc: {r["key"]: r["identity_digest"]
                                                                                     for r in rows})
    # the fixture tree is no git clone: the glue at the record's commit is unreadable, so the family records
    why = RF.kept_refusals(p, ["svc", "gbdt-rmse"], f, source_root=world(tmp_path))
    assert set(why) == {"kernel"} and "the Python glue at" in why["kernel"]
    monkeypatch.setattr(RF, "python_tree", lambda commit, root, py_root: {})
    monkeypatch.setattr(RF, "python_digests", lambda fam_, tree: {"kernel": "k", "shared": "other"})
    why = RF.kept_refusals(p, ["svc", "gbdt-rmse"], f, source_root=world(tmp_path / "b"))
    assert "where the Python glue of shared was different" in why["kernel"]
    monkeypatch.setattr(RF, "python_digests", lambda fam_, tree: {"kernel": "k", "shared": "s"})
    assert RF.kept_refusals(p, ["svc", "gbdt-rmse"], f, source_root=world(tmp_path / "c")) == {}


def test_loaders_counts_the_lanes_a_family_of_its_own_would_turn_shared():
    loads = {"rf-fit": ["_mojolearn_rf", "_mojolearn_runtime_trees_host", "_mojolearn"],
             "kde": ["_mojolearn_runtime_trees_host", "_mojolearn_x_neighbors"],
             "stack": ["_mojolearn_runtime_trees_host", "_mojolearn_svm", "_mojolearn_x_prep"],
             "ols": ["_mojolearn_estimators"]}
    (row,) = RF.loaders(fam(), loads, ["_mojolearn_runtime_trees_host"])
    assert row == dict(binding="_mojolearn_runtime_trees_host", family="trees", lanes=3, alone=1,
                       by_family={"cluster": 1}, mixed=1)


# ---------------------------------------------------------------- metrics and linalg are families of their own
def test_metrics_and_linalg_are_families_of_their_own_and_their_merged_files_hold_nothing_else():
    f = RF.load()
    for name in ("_mojolearn_metrics", "_mojolearn_metrics_host"):
        assert f.binding(name) == "metrics"
    # the x_metrics program runner every estimator's score() runs is shared (lane audit-8, 2026-11-28)
    for name in ("_mojolearn_x_metrics", "_mojolearn_x_metrics_host"):
        assert f.binding(name) == "shared"
    for name in ("_mojolearn_linalg", "_mojolearn_linalg_host"):
        assert f.binding(name) == "linalg"
    # coordinate descent (the solver binding and its host twin) is linear's own (lane untangle-bridges-2, 2026-12-02)
    for name in ("_mojolearn_solver", "_mojolearn_solver_host"):
        assert f.binding(name) == "linear"
    # the Metal 1 builds take their binding's family
    assert f.binding("_mojolearn_metrics_m1") == "metrics"
    assert f.binding("_mojolearn_x_metrics_m1") == "shared"
    # what stays: the scalers and the prep programs, the GLMs, and the owner doors of both
    assert f.binding("_mojolearn_x_prep") == f.binding("_mojolearn_preprocessing") == "prep"
    assert f.binding("_mojolearn_runtime_prep_host") == "prep"
    assert f.binding("_mojolearn_estimators") == f.binding("_mojolearn_x_linear") == "linear"
    assert f.binding("_mojolearn_runtime_linear_host") == "linear"
    files = dict(RF.merged_files(f.merged))
    for tier in ("fast", "identical"):
        assert files[tier + "/_mojolearn_native_metrics"] == ["_mojolearn_metrics"]
        assert files[tier + "/_mojolearn_native_x_metrics"] == ["_mojolearn_x_metrics"]
        assert files[tier + "/_mojolearn_native_linalg"] == ["_mojolearn_linalg"]
        assert files[tier + "/_mojolearn_native_prep"] == ["_mojolearn_preprocessing", "_mojolearn_x_prep"]
        # lane untangle-bridges-2: coordinate descent (the solver binding) is linear's own again
        assert files[tier + "/_mojolearn_native_linear"] == ["_mojolearn_estimators", "_mojolearn_x_linear",
                                                             "_mojolearn_solver"]
    assert files["host/_mojolearn_native_metrics_host"] == ["_mojolearn_metrics_host"]
    assert files["host/_mojolearn_native_linalg_host"] == ["_mojolearn_linalg_host"]
    assert files["host/_mojolearn_native_linear_host"] == ["_mojolearn_estimators_host", "_mojolearn_solver_host"]
    assert RF.merged_span_problems(f) == []
    assert f.python("_surface_metrics.py") == "metrics" and f.python("linalg_fast.py") == "linalg"


def test_a_scaler_edit_no_longer_records_a_lane_that_only_scores_and_a_metrics_edit_still_does():
    lanes, problems = RF.derive(fam(), {"rf-clf": ["_mojolearn_rf", "_mojolearn_metrics", "_mojolearn_metrics_host"],
                                        "scaler": ["_mojolearn_preprocessing", "_mojolearn_metrics"],
                                        "pca": ["_mojolearn_x_decomp", "_mojolearn_linalg"],
                                        "ols": ["_mojolearn_estimators", "_mojolearn_linalg"],
                                        "lasso": ["_mojolearn_estimators", "_mojolearn_solver"]})
    assert problems == []
    assert lanes == {"rf-clf": ["metrics", "trees"], "scaler": ["metrics", "prep"],
                     "pca": ["decomp", "linalg"], "ols": ["linalg", "linear"], "lasso": "linear"}
    f = fam(lanes=lanes)

    def recorded(*names):
        return RF.lanes_to_record(dict(families=[dict(family=n, record=n in names) for n in f.names()]),
                                  sorted(lanes), f)
    assert recorded("prep") == ["scaler"]
    assert recorded("metrics") == ["rf-clf", "scaler"]
    assert recorded("linear") == ["lasso", "ols"]
    assert recorded("linalg") == ["ols", "pca"]


# ---------------------------------------------------------------- a lane loads the owners its calls reach
def test_lane_loads_adds_the_runtime_owners_a_lane_calls_through_the_import_aliases(monkeypatch):
    import lane_select
    why = {"kde": dict(bindings=["_mojolearn_x_neighbors", "_mojolearn_tokenizer_host"], declared=[]),
           "ops": dict(bindings=["_mojolearn", "_mojolearn_tokenizer_host"], declared=[])}
    calls = {
        # the density door sits in the trees owner: `trees_native_call` is named, so the owner is loaded
        "kde": [("bindings/_mojolearn_x_neighbors.mojo", True, (), frozenset({"bindings/_mojolearn_x_neighbors.mojo"})),
                ("bindings/_mojolearn_runtime_trees_host.mojo", "narrow", ("trees_native_call",),
                 frozenset({"bindings/_mojolearn_runtime_trees_host.mojo", "bindings/classical_trees_door.mojo"})),
                # connected, nothing of it named: the source alone, not a load by call
                ("bindings/_mojolearn_runtime_linear_host.mojo", "narrow", (),
                 frozenset({"bindings/_mojolearn_runtime_linear_host.mojo"}))],
        "ops": [("bindings/_mojolearn_tokenizer_host.mojo", "narrow", ("ops_native_call",),
                 frozenset({"bindings/_mojolearn_tokenizer_host.mojo"})),
                ("bindings/_mojolearn_runtime_neural_host.mojo", "narrow", (),
                 frozenset({"bindings/_mojolearn_runtime_neural_host.mojo", "autograd/tape.mojo"}))],
    }
    monkeypatch.setattr(lane_select, "lane_sources", lambda: ({}, why))
    monkeypatch.setattr(lane_select, "_LANE_SEED_CALLS", calls)
    assert lane_select.lane_called_bindings() == {
        "kde": {"_mojolearn_x_neighbors", "_mojolearn_runtime_trees_host"},
        "ops": {"_mojolearn_tokenizer_host", "_mojolearn_runtime_neural_host"}}
    loads = RF.lane_loads()
    assert loads["kde"] == ["_mojolearn_runtime_trees_host", "_mojolearn_tokenizer_host", "_mojolearn_x_neighbors"]
    lanes, problems = RF.derive(fam(), loads)
    # the names alone gave kde `cluster` (a trees-owner rebuild would have kept its columns) and ops `shared`
    assert problems == [] and lanes == {"kde": ["cluster", "trees"], "ops": "neural"}


# ---------------------------------------------------------------- shared, per binding (lane selector-shared-1)
COMP, PAR = "_mojolearn_runtime_composition_host", "_mojolearn_runtime_parallel_host"
FIVE = {"stack": ["kernel", "trees"], "svc": "kernel", "gbdt-rmse": "trees", "mlp": "neural", "cv": "shared"}
FIVE_SHARED = {"stack": [COMP, "_mojolearn"], "svc": ["_mojolearn"], "gbdt-rmse": ["_mojolearn"], "mlp": None,
               "cv": [COMP]}
ORDER = ["stack", "svc", "gbdt-rmse", "mlp", "cv"]


def host(name, decision="REUSE", reason=None):
    return row(name, decision, vendor="host", arch="", tier="host", reason=reason)


def test_the_map_reads_a_lanes_shared_set_and_an_unreadable_one_is_unknown():
    doc = dict(RF.load().doc, lanes={"a": "trees", "b": "trees", "c": "trees"}, lane_rules=[],
               shared_sets={"s000": ["_mojolearn"]}, shared_items=["_mojolearn"],
               lane_shared={"a": "s000", "b": "missing", "c": ["_mojolearn", COMP]})
    f = RF.Families(doc)
    assert f.shared_items("a") == {"_mojolearn"} and f.shared_items("c") == {"_mojolearn", COMP}
    assert f.shared_items("b") is None and f.shared_items("zz") is None       # unknown: records on any shared change
    assert COMP in f.current_shared_items() and f.base(COMP + "_m1") == COMP and f.base(COMP) == COMP
    sets, lanes = RF.shared_sets({"x": ["b", "a"], "y": ["a", "b"], "z": None, "w": []})
    assert lanes["x"] == lanes["y"] and "z" not in lanes and sets[lanes["x"]] == ["a", "b"] and sets[lanes["w"]] == []
    # check: an item the sets were not written with, a lane loading outside its set, a set with unknown loads
    problems = RF.check(f, [], ["a", "c"], None, {"a": ["_mojolearn", COMP], "c": None})
    assert any("not in the map's shared_items" in p for p in problems)
    assert any(p.startswith("lane a loads shared item(s) outside its shared set: " + COMP) for p in problems)
    assert any("lane c has a shared set in the map but its shared loads are not known" in p for p in problems)
    assert RF.check(fam(lanes={"a": "trees"}, shared={"a": ["_mojolearn"]}), [], ["a"], None, {"a": ["_mojolearn"]}) == []


def test_a_changed_shared_binding_records_only_the_lanes_that_load_it():
    f = fam(lanes=FIVE, shared=FIVE_SHARED)
    rows = [host(COMP, "BUILD", reason="changed: closure (svm/svc_fit.mojo)"), host(PAR), row("_mojolearn"),
            row("_mojolearn_svm"), row("_mojolearn_gbdt"), row("_mojolearn_training")]
    out = RF.apply(plan_of(rows), f, merged=NO_MERGED)
    by = RF.by_name(out)
    assert by["shared"]["decision"] == "BUILD" and by["shared"]["record"]
    assert not by["kernel"]["record"] and not by["trees"]["record"] and not by["neural"]["record"]
    assert out["shared_changed"]["per_item"] and list(out["shared_changed"]["bindings"]) == [COMP]
    # the other shared bindings ship the bytes their loaders' columns were recorded from
    assert [r["decision"] for r in rows] == ["BUILD", "REUSE", "REUSE", "REUSE", "REUSE", "REUSE"]
    # the loaders, the lane with no shared set, and the lane of unknown loads; not the kernel or trees lanes
    assert RF.lanes_to_record(out, ORDER, f) == ["stack", "mlp", "cv"]
    why = {lane: (group, text) for lane, group, text in RF.lane_reasons(out, ORDER, f)}
    assert why["stack"][0] == "shared" and COMP in why["stack"][1]
    assert why["mlp"][0] == "shared" and "unknown" in why["mlp"][1]
    assert why["cv"][0] == "unknown" and why["svc"][0] == "kept" and why["gbdt-rmse"][0] == "kept"
    text = "\n".join(RF.selection_lines(out, ORDER, f))
    assert "SELECTED 3 of 5 lane(s) record" in text and "svm/svc_fit.mojo" in text
    assert "SHARED-CHANGED %s: " % COMP in text and "2 lane(s) load it, 1 lane(s) have no shared set" in text
    assert "shared changed in these items; a lane records when one is in its shared set" in "\n".join(RF.render(out))


def test_a_host_and_a_family_changed_by_one_file_record_the_union_and_nothing_more():
    f = fam(lanes=FIVE, shared=FIVE_SHARED)
    rows = [host(COMP, "BUILD"), row("_mojolearn"), row("_mojolearn_svm", "BUILD"), row("_mojolearn_gbdt"),
            row("_mojolearn_training")]
    out = RF.apply(plan_of(rows), f, merged=NO_MERGED)
    assert RF.lanes_to_record(out, ORDER, f) == ["stack", "svc", "mlp", "cv"]      # gbdt-rmse keeps its columns
    # the recorders get the same decision as words, and read it back over the same map
    tokens = RF.record_tokens(out)
    assert "kernel" in tokens and "shared" in tokens and "shared." + COMP in tokens
    assert RF.lanes_to_record(RF.plan_of_tokens(tokens, f), ORDER, f) == ["stack", "svc", "mlp", "cv"]
    with pytest.raises(SystemExit, match="unknown --record-families entry"):
        RF.plan_of_tokens(["kernel", "nope.thing"], f)
    with pytest.raises(SystemExit, match="unknown famil"):
        RF.plan_of_tokens(["nope"], f)


def test_unknown_about_shared_is_every_lane():
    # an item the sets were not written with: every lane is taken to load it
    f = fam(lanes=FIVE, shared=FIVE_SHARED, shared_items=["_mojolearn"])
    out = RF.apply(plan_of([host(COMP, "BUILD"), row("_mojolearn"), row("_mojolearn_svm")]), f, merged=NO_MERGED)
    assert RF.lanes_to_record(out, ORDER, f) == ORDER
    assert any(g == "shared" and "not in the map's shared_items" in w for _, g, w in RF.lane_reasons(out, ORDER, f))
    # the runtime closure: shared changed whole, every family records and shared builds whole, as before
    f = fam(lanes=FIVE, shared=FIVE_SHARED)
    rows = [row("_mojolearn"), row("_mojolearn_svm")]
    out = RF.apply(plan_of(rows, runtime="BUILD"), f, merged=NO_MERGED)
    assert all(x["record"] for x in out["families"]) and out["shared_changed"]["whole"].startswith("runtime .libs")
    assert not out["shared_changed"]["per_item"] and rows[0]["decision"] == "BUILD"
    assert RF.lanes_to_record(out, ORDER, f) == ORDER
    # a map with no shared set at all: a shared binding records every family (the rule before the sets)
    out = RF.apply(plan_of([host(COMP, "BUILD"), row("_mojolearn"), row("_mojolearn_svm")]), fam(lanes=FIVE),
                   merged=NO_MERGED)
    assert all(x["record"] for x in out["families"]) and not out["shared_changed"]["per_item"]


def test_a_merged_file_of_shared_bindings_builds_together():
    f = fam(lanes=dict(FIVE, par="neural"), shared=dict(FIVE_SHARED, par=[PAR]))
    merged = {"dirs": {"host": {"path": "host", "groups": {"_mojolearn_native_owner": [COMP, PAR]}, "optional": {}}}}
    rows = [host(COMP, "BUILD"), host(PAR), row("_mojolearn")]
    out = RF.apply(plan_of(rows), f, merged=merged)
    assert sorted(out["shared_changed"]["bindings"]) == [COMP, PAR]
    assert [r["decision"] for r in rows] == ["BUILD", "BUILD", "REUSE"]
    assert "shares the merged file host/_mojolearn_native_owner" in rows[1]["reason"]
    assert RF.lanes_to_record(out, ORDER + ["par"], f) == ["stack", "mlp", "cv", "par"]


def test_changed_shared_python_glue_records_the_lanes_that_run_it_when_the_map_names_them():
    pattern, own = fam().python_rule("_backend.py")
    assert own == "shared"
    item = RF.SHARED_PY + pattern
    lanes = {"svc": "kernel", "gbdt-rmse": "trees", "mlp": "neural"}
    f = fam(lanes=lanes, shared={"svc": [item], "gbdt-rmse": [], "mlp": None})
    rows = [row("_mojolearn"), row("_mojolearn_svm"), row("_mojolearn_gbdt")]
    out = RF.apply(plan_of(rows), f, merged=NO_MERGED, python=dict(changed={"shared": ["_backend.py"]}))
    by = RF.by_name(out)
    assert by["shared"]["record"] and not by["kernel"]["record"] and not by["trees"]["record"]
    assert out["shared_changed"]["python"] == {pattern: ["_backend.py"]}
    assert all(r["decision"] == "REUSE" for r in rows)
    assert RF.lanes_to_record(out, ["svc", "gbdt-rmse", "mlp"], f) == ["svc", "mlp"]
    tokens = RF.record_tokens(out)
    assert RF.lanes_to_record(RF.plan_of_tokens(tokens, f), ["svc", "gbdt-rmse", "mlp"], f) == ["svc", "mlp"]
    # glue not known to be unchanged: shared changed whole, every family records
    out = RF.apply(plan_of(rows), f, merged=NO_MERGED, python=dict(changed={"shared": ["<unknown: no previous>"]}))
    assert all(x["record"] for x in out["families"]) and out["shared_changed"]["whole"]


def test_python_rule_digests_are_per_shared_rule():
    f = py_fam([("tests/*", "-"), ("_a.py", "trees"), ("_b*.py", "shared"), ("_c.py", "shared")])
    one = RF.python_rule_digests(f, {"_a.py": "1" * 40, "_b1.py": "2" * 40, "_c.py": "3" * 40, "new.py": "4" * 40})
    two = RF.python_rule_digests(f, {"_a.py": "9" * 40, "_b1.py": "2" * 40, "_c.py": "8" * 40, "new.py": "4" * 40})
    assert set(one) == {"py:_b*.py", "py:_c.py", RF.SHARED_PY_UNMATCHED}
    assert one["py:_b*.py"] == two["py:_b*.py"] and one["py:_c.py"] != two["py:_c.py"]
    assert one[RF.SHARED_PY_UNMATCHED] == two[RF.SHARED_PY_UNMATCHED]


def test_lane_shared_loads_names_the_shared_bindings_and_python_rules_a_lane_runs(monkeypatch):
    import lane_select
    f = fam()
    pattern, own = f.python_rule("_backend.py")
    assert own == "shared"
    why = {"kde": dict(bindings=["_mojolearn_x_neighbors", "_mojolearn_tokenizer_host"], declared=[]),
           "stack": dict(bindings=["_mojolearn_svm"], declared=[])}
    sources = {"kde": {"bindings/mojolearn/_backend.py", "cluster/kmeans.mojo"}, "stack": set()}
    monkeypatch.setattr(lane_select, "lane_sources", lambda: (sources, why))
    monkeypatch.setattr(lane_select, "lane_called_bindings", lambda: {"stack": {COMP}})
    monkeypatch.setattr(lane_select, "import_called_bindings", lambda: {"_mojolearn_runtime_classical_host"})
    monkeypatch.setattr(lane_select, "package_import_time_closure", lambda: frozenset())
    got = RF.lane_shared_loads(f)
    assert got["kde"] == sorted(["_mojolearn_tokenizer_host", "_mojolearn_runtime_classical_host",
                                 RF.SHARED_PY + pattern])
    assert got["stack"] == sorted([COMP, "_mojolearn_runtime_classical_host"])
    assert "DERIVED-SHARED %-44s records    1 of 2 lane(s)" % COMP in "\n".join(RF.derive_shared_table(f, got))
    # a Python file that is shared's because no rule matches it: the lane's shared loads are not known
    g = py_fam([("_b.py", "shared")])
    monkeypatch.setattr(lane_select, "lane_sources", lambda: ({"kde": {"bindings/mojolearn/zzz.py"}}, {"kde": {}}))
    monkeypatch.setattr(lane_select, "lane_called_bindings", lambda: {})
    assert RF.lane_shared_loads(g) == {"kde": None}


def test_a_kept_lane_rests_on_the_shared_bindings_of_its_set_and_a_shared_owed_lane_does_not_refuse(tmp_path, monkeypatch):
    f = fam(lanes={"svc": "kernel", "gbdt-rmse": "trees"}, shared={"svc": [COMP], "gbdt-rmse": ["_mojolearn"]})
    rows = [row("_mojolearn_gbdt", "BUILD"), row("_mojolearn_svm"), host(COMP), row("_mojolearn")]
    p = dict(plan_of(rows), host_toolchain=None)
    RF.apply(p, f, merged=NO_MERGED)
    seen = {}

    def digests(rows_, commit, cache, root, tc):
        seen["names"] = sorted(r["name"] for r in rows_)
        return {r["key"]: ("other" if r["name"] == seen.get("moved") else r["identity_digest"]) for r in rows_}
    monkeypatch.setattr(RF, "_family_digests", digests)
    assert RF.kept_refusals(p, ["svc", "gbdt-rmse"], f, source_root=world(tmp_path)) == {}
    assert COMP in seen["names"] and "_mojolearn_svm" in seen["names"]       # shared rows are compared too
    # the shared binding of svc's set had another identity where its cells were recorded: kernel is not kept
    seen["moved"] = COMP
    why = RF.kept_refusals(p, ["svc", "gbdt-rmse"], f, source_root=world(tmp_path / "b"))
    assert set(why) == {"kernel"} and "had another identity" in why["kernel"]
    # a shared binding outside its set may have moved: that is the per-binding rule
    seen["moved"] = "_mojolearn"
    assert RF.kept_refusals(p, ["svc", "gbdt-rmse"], f, source_root=world(tmp_path / "c")) == {}
    # the lane records for a changed shared item of its set: its old cells are not what keeps kernel
    rows = [row("_mojolearn_svm"), host(COMP, "BUILD"), row("_mojolearn"), row("_mojolearn_gbdt")]
    p = dict(plan_of(rows), host_toolchain=None)
    RF.apply(p, f, merged=NO_MERGED)
    seen["moved"] = COMP
    f2 = fam(lanes={"svc": "kernel", "svr": "kernel", "gbdt-rmse": "trees"},
             shared={"svc": [COMP], "svr": [], "gbdt-rmse": ["_mojolearn"]})
    src = world(tmp_path / "d")
    doc = json.loads((src / RF.TABLE).read_text())
    doc["cells"]["svr/base"] = doc["cells"]["svc/base"]
    doc["cells"]["gbdt-rmse/base"] = doc["cells"]["svc/base"]
    (src / RF.TABLE).write_text(json.dumps(doc))
    assert RF.kept_refusals(p, ["svc", "svr", "gbdt-rmse"], f2, source_root=src) == {}
    assert RF.settle(p, ["svc", "svr", "gbdt-rmse"], f2, source_root=src) == ["svc"]


# ---------------------------------------------------------------- the harness is in the decision (audit finding 3)
HARNESS_TEXT = '''"""A stand-in harness."""
LANE_REVISIONS = {
    "svc": "rows-1500-1",
}
BATCH_REVISIONS = {}


def _batch_decl(spec, *names, revision=None):
    for n in names:
        if revision is not None:
            BATCH_REVISIONS[n] = revision


def _shared_helper(x):
    return x + 1


_batch_decl(None, "svr", revision="batch-1")
_batch_decl(None, "gbdt-rmse")
'''


def harness_world(tmp_path):
    """A git clone with a harness, whose reference table holds one cell per lane recorded at its first commit."""
    src = tmp_path / "src"
    (src / "tools" / "identity_lanes").mkdir(parents=True)
    (src / "bindings" / "mojolearn").mkdir(parents=True)
    git = lambda *a: subprocess.run(["git", "-C", str(src), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                                    check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    (src / RF.HARNESS).write_text(HARNESS_TEXT)
    (src / "tools" / "identity_lanes" / "extra.py").write_text("X = 1\n")
    (src / "bindings" / "mojolearn" / "_verify_all.py").write_text("Y = 1\n")
    (src / "bindings" / "mojolearn" / "_other.py").write_text("Z = 1\n")
    git("add", "-A")
    git("commit", "-q", "-m", "one")
    first = git("rev-parse", "HEAD")
    table = src / RF.TABLE
    table.parent.mkdir(parents=True)
    cell = {"train": dict(ref="h", cols={"amd": 0})}
    table.write_text(json.dumps(dict(
        records=[dict(dir="d", file="f.json", commit=first, vendor="amd", **{"class": "amd"})],
        lane_revisions={"svc": "rows-1500-1"}, batch_revisions={"svr": "batch-1"},
        cells={"svc/base": cell, "svr/base": cell, "gbdt-rmse/base": cell})))
    return src


def test_harness_revisions_are_read_from_the_source_and_refuse_what_is_not_literal(tmp_path):
    src = harness_world(tmp_path)
    assert RF.harness_revisions(src) == ({"svc": "rows-1500-1"}, {"svr": "batch-1"}, None)
    (src / RF.HARNESS).write_text(HARNESS_TEXT + 'LANE_REVISIONS["svr"] = "x"\n')
    assert "changed by code" in RF.harness_revisions(src)[2]
    (src / RF.HARNESS).write_text(HARNESS_TEXT + 'NAME = "svr"\n_batch_decl(None, NAME, revision="r")\n')
    assert "not a string constant" in RF.harness_revisions(src)[2]
    (src / RF.HARNESS).write_text(HARNESS_TEXT.replace('{\n    "svc": "rows-1500-1",\n}', "dict(svc='r')"))
    assert "not a literal" in RF.harness_revisions(src)[2]
    # the lanes fragments are read too
    (src / RF.HARNESS).write_text(HARNESS_TEXT)
    (src / "tools" / "identity_lanes" / "extra.py").write_text('_batch_decl(None, "knn", revision="b2")\n')
    assert RF.harness_revisions(src)[1] == {"svr": "batch-1", "knn": "b2"}


def test_harness_code_ignores_comments_docstrings_and_revision_values_only():
    base = RF._harness_code(HARNESS_TEXT)
    assert RF._harness_code(HARNESS_TEXT.replace("rows-1500-1", "rows-9").replace("batch-1", "batch-2")
                            + "# a comment\n") == base
    assert RF._harness_code(HARNESS_TEXT.replace("A stand-in harness.", "Another docstring.")) == base
    assert RF._harness_code(HARNESS_TEXT.replace("x + 1", "x + 2")) != base
    assert RF._harness_code(HARNESS_TEXT + '_batch_decl(None, "new-lane")\n') != base


def test_a_lane_records_when_its_fixture_revision_or_the_harness_code_differs_from_its_recorded_cells(tmp_path):
    f = fam(lanes={"svc": "kernel", "svr": "kernel", "gbdt-rmse": "trees"})
    lanes = ["svc", "svr", "gbdt-rmse"]
    src = harness_world(tmp_path)
    assert RF.harness_owed(lanes, f, source_root=src, workers=1) == dict(all="", lanes={})
    assert RF.harness_lines(dict(all="", lanes={}))[0].startswith("HARNESS ok")
    # a per-lane revision (the audit's example): that lane, whatever its family's verdict; a comment moves nothing
    (src / RF.HARNESS).write_text(HARNESS_TEXT.replace("rows-1500-1", "rows-1500-verify-light-20261128-1")
                                  + "# why the fixture shrank\n")
    owed = RF.harness_owed(lanes, f, source_root=src, workers=1)
    assert set(owed["lanes"]) == {"svc"} and "fixture revision changed" in owed["lanes"]["svc"] and not owed["all"]
    assert "rows-1500-verify-light-20261128-1" in owed["lanes"]["svc"] and "'rows-1500-1'" in owed["lanes"]["svc"]
    (src / RF.HARNESS).write_text(HARNESS_TEXT.replace("batch-1", "batch-2"))
    assert set(RF.harness_owed(lanes, f, source_root=src, workers=1)["lanes"]) == {"svr"}
    # harness code that is not a per-lane revision: every lane whose cells were recorded with the old code
    (src / RF.HARNESS).write_text(HARNESS_TEXT.replace("x + 1", "x + 2"))
    owed = RF.harness_owed(lanes, f, source_root=src, workers=1)
    assert set(owed["lanes"]) == set(lanes) and all("harness code differs" in w for w in owed["lanes"].values())
    assert RF.HARNESS in owed["lanes"]["svc"]
    # the verifier modules and the lane fragments are harness; other package files are not
    (src / RF.HARNESS).write_text(HARNESS_TEXT)
    (src / "bindings" / "mojolearn" / "_other.py").write_text("Z = 2\n")
    assert RF.harness_owed(lanes, f, source_root=src, workers=1)["lanes"] == {}
    (src / "bindings" / "mojolearn" / "_verify_all.py").write_text("Y = 2\n")
    assert set(RF.harness_owed(lanes, f, source_root=src, workers=1)["lanes"]) == set(lanes)
    (src / "bindings" / "mojolearn" / "_verify_all.py").write_text("Y = 1\n")
    # revisions that cannot be read: every lane
    (src / RF.HARNESS).write_text(HARNESS_TEXT + 'LANE_REVISIONS["svr"] = "x"\n')
    owed = RF.harness_owed(lanes, f, source_root=src, workers=1)
    assert owed["all"] and RF.harness_lines(owed)[0].startswith("HARNESS every lane records")


def test_settle_adds_the_lanes_the_harness_owes_and_the_recorders_are_told(tmp_path, monkeypatch):
    f = fam(lanes={"svc": "kernel", "svr": "kernel", "gbdt-rmse": "trees"})
    lanes = ["svc", "svr", "gbdt-rmse"]
    src = harness_world(tmp_path)
    rec = src / RF.RECORDS / "d"
    rec.mkdir(parents=True)
    (rec / "f.json").write_text(json.dumps(dict(run=dict(wheels=[dict(name="w.whl", sha256="a" * 64)]))))
    monkeypatch.setattr(RF, "_family_digests", lambda rows, commit, cache, root, tc: {r["key"]: r["identity_digest"]
                                                                                     for r in rows})
    monkeypatch.setattr(RF, "python_tree", lambda commit, root, py_root: {})
    p = kept_plan()                                     # trees builds, kernel is kept
    assert RF.settle(p, lanes, f, source_root=src) == ["gbdt-rmse"]
    assert "harness_owed" not in p["families"]
    (src / RF.HARNESS).write_text(HARNESS_TEXT.replace("rows-1500-1", "rows-1500-2"))
    p = kept_plan()
    assert RF.settle(p, lanes, f, source_root=src) == ["svc", "gbdt-rmse"]         # kernel is still kept; svc records
    assert not RF.by_name(p["families"])["kernel"]["record"]
    assert [g for _, g, _ in RF.lane_reasons(p["families"], lanes, f)] == ["harness", "kept", "family"]
    tokens = RF.record_tokens(p["families"])
    assert "lane.svc" in tokens and "trees" in tokens
    assert RF.lanes_to_record(RF.plan_of_tokens(tokens, f), lanes, f) == ["svc", "gbdt-rmse"]
    assert any(line.strip().startswith("HARNESS 1 lane(s) record: fixture revision changed") for line in RF.render(p["families"]))
    # unreadable revisions: every lane, and the recorders get `all`
    (src / RF.HARNESS).write_text(HARNESS_TEXT + 'LANE_REVISIONS["svr"] = "x"\n')
    p = kept_plan()
    assert RF.settle(p, lanes, f, source_root=src) == lanes and RF.record_tokens(p["families"]) == ["all"]


# ---------------------------------------------------------------- declared lanes (lane post090-verify-split-1)
def _record(lanes, bindings, python=(), protocol=RF.LOADS_PROTOCOL, **extra):
    pkg = dict(bindings=[dict(module="mojolearn._host." + b) for b in bindings], loaded_python=list(python))
    if protocol:
        pkg["loads_protocol"] = protocol
    pkg.update(extra)
    return dict(cells={"%s/base" % lane: {} for lane in lanes}, package=pkg)


def test_a_declaration_wins_over_the_derived_set_and_refuses_shared_or_an_unknown_family():
    f = fam(lanes={"x": ["linear", "trees"]}, tests={"x": "trees"})
    assert f.lane_families("x") == ("trees",) and f.declared("x") == ("trees",)
    assert fam(lanes={"x": ["linear", "trees"]}).lane_families("x") == ("linear", "trees")
    for bad in ("shared", "nope", []):
        with pytest.raises(SystemExit):
            fam(lanes={"x": "trees"}, tests={"x": bad})


def test_a_declared_lane_passes_only_on_a_record_of_its_own_families_and_shared():
    f = fam(lanes={"x": ["linear", "trees"]}, tests={"x": "trees"})
    ok = _record(["x"], ["_mojolearn_gbdt_host", "_mojolearn_core_host"], python=["mojolearn"])
    assert RF.declared_load_problem(f, "x", ok) is None
    linear = _record(["x"], ["_mojolearn_gbdt_host", "_mojolearn_estimators_host"])
    assert "linear" in RF.declared_load_problem(f, "x", linear)
    # no lane-loads-v1 protocol, a provenance error, a binding the map does not have: the loads are not known
    assert "lane-loads-v1" in RF.declared_load_problem(f, "x", _record(["x"], ["_mojolearn_gbdt_host"], protocol=""))
    assert "incomplete" in RF.declared_load_problem(f, "x", _record(["x"], [], bindings_error="RuntimeError: x"))
    assert "no family" in RF.declared_load_problem(f, "x", _record(["x"], ["_mojolearn_not_a_binding"]))
    # an undeclared lane is never judged here (its set is derived)
    assert RF.declared_load_problem(f, "y", linear) is None


def test_record_problems_reads_a_directory_and_skips_what_is_not_a_record(tmp_path):
    f = fam(lanes={"x": "trees", "y": "linear"}, tests={"x": "trees"})
    (tmp_path / "x.json").write_text(json.dumps(_record(["x"], ["_mojolearn_estimators_host"])))
    (tmp_path / "y.json").write_text(json.dumps(_record(["y"], ["_mojolearn_estimators_host"])))
    (tmp_path / "other.json").write_text(json.dumps({"not": "a record"}))
    found, checked, read = RF.record_problems(f, RF.record_files(tmp_path))
    assert read == 2 and checked == ["x"] and len(found) == 1 and "x.json" in found[0]


def test_the_checkout_declares_the_pharmacometrics_lanes():
    f = RF.load()
    # every family declares its own lanes now (bindings/lane_tests/<family>.json): the pharmacometrics file's lanes
    doc = json.loads((ROOT / "bindings" / "lane_tests" / "pharmacometrics.json").read_text())
    names = [n for n in doc.get("lane_tests", doc) if not n.startswith("_")]
    assert names and {f.declared(n) for n in names} <= {("pkpd",), ("nlme",)}
    assert f.python("pharmacometrics.py") == "shared" and f.python("_pmx_diagnostics.py") == "nlme"

