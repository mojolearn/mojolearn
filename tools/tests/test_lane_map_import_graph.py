# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The import-graph lane map is the outer bound of the selector's map, and an
unmapped file is refused (CPU only: source parsing, no compiler, no GPU).

    python3 -m pytest -q tools/tests/test_lane_map_import_graph.py
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import lane_map_import_graph as graph  # noqa: E402
import lane_select  # noqa: E402


def _identity(rel):
    return rel.endswith((".mojo", ".py"))


def test_the_graph_map_is_a_superset_of_the_selectors_map_for_identity_paths():
    """THE BOUND. For every lane, every .mojo and .py file the selector
    attributes to it is reached from that lane by an import path: a file the
    selector places by any rule of its own must be one the compiler links
    into a binding the lane loads, or one the lane's Python imports. A file
    here that the graph does not reach is a hand-kept edge or an import form
    the walk does not read, and both are defects (`--compare` names them)."""
    derived, why = graph.derive()
    narrow, _ = lane_select.lane_sources()
    assert set(derived) == set(narrow) and len(narrow) > 200
    bad = []
    for lane in sorted(narrow):
        extra = {rel for rel in narrow[lane] - derived[lane] if _identity(rel)}
        if extra:
            bad.append(f"{lane}: {sorted(extra)[:4]}")
    assert not bad, "the selector attributes files no import path reaches:\n  " + "\n  ".join(bad[:8])
    # And the bound is not trivially the whole tree. What made it trivial
    # (2026-11-05, the registry read whole) was every lane loading every
    # family binding, so that is what is held: the bindings EVERY lane loads
    # are a minority of the built ones, and a Mojo file reaches every lane
    # exactly when one of those bindings compiles it, never by the walk
    # widening lane by lane.
    #
    # This replaces `every-lane files < half the identity files` (fx-import-
    # graph-saturation, 2026-11-19). That count never had a margin: 1939 of
    # 3893 on 28a780604c (bound 1946), 1956 of 3910 on b59aff2e57 (bound 1955).
    # Between the two no existing file changed its lane count or its binding
    # count; the 17 new `bindings/<family>_keys_unpack.mojo` tables are
    # imported by doors the always-loaded host bindings already compiled, and
    # 17 files tipped a ratio. The every-lane half is `_mojolearn`, its host
    # route and the eleven `_mojolearn_runtime_*_host` owners
    # `HOST_IMPORT_ALIASES` connects whenever the tokenizer host loads (on
    # every install, since the 2026-11-07 host split): a fact of the build
    # layout, which a file-count ratio measured by accident.
    common = set.intersection(*[set(ev["bindings"]) for ev in why.values()])
    built = graph.build_scripts()
    assert 0 < len(common) < len(built) // 2, (
        f"every lane loads {len(common)} of {len(built)} bindings; the bound says nothing: {sorted(common)[:6]}")
    held = set()
    for name in common:
        held |= {rel for rel in (graph.binding_closure(name)[0] or ()) if rel.endswith(".mojo")}
    rev = graph.reverse(derived)
    every = {rel for rel, lanes in rev.items() if rel.endswith(".mojo") and len(lanes) == len(derived)}
    assert every == held, (
        "a Mojo file reaches every lane that no binding every lane loads compiles (or the reverse): "
        f"{sorted(every ^ held)[:6]}")
    assert len(every) < len([r for r in rev if r.endswith(".mojo")]), "every Mojo file reaches every lane"


def test_a_file_only_the_graph_reaches_is_attributed_by_the_graph_never_widened(monkeypatch):
    """A file compiled into a binding some lanes load, that no export any
    lane's door calls names (the per-export narrowing credits it to no lane),
    used to read NOT ATTRIBUTABLE and stop a release. Now the graph attributes
    it to the lanes loading those bindings, by a rule that says so, and never
    to every lane unless every lane loads one. Held on a real kernel with the
    selector's own map made blind to it, so the case exists whatever the
    per-export scan reaches on this tree."""
    rel = "cluster/impl/kmeans.mojo"
    sources, _ = lane_select.lane_sources()
    blind = {lane: files - {rel} for lane, files in sources.items()}
    sel = lane_select.select([rel], sources=blind)
    assert not sel["unattributed"] and not sel["every_rules"], sel["reasons"]
    assert "by the import graph" in sel["reasons"][rel], sel["reasons"][rel]
    # the core binding compiles it, so every lane DECLARED for the core
    # binding (reaching it on its own, `_mode.py` among the doors) is in,
    # kmeans first among them, and a lane that never loads it is not
    assert "kmeans" in sel["lanes"], sel["lanes"][:5]
    assert set(sel["lanes"]) == lane_select.compiled_into(rel)
    holders = {name for name in graph.build_scripts() if rel in (graph.binding_closure(name)[0] or ())}
    assert "_mojolearn" in holders and "_mojolearn_svm" not in holders, holders
    _, why = lane_select.lane_sources()
    out = [lane for lane in sel["lanes"] if not holders & set(why[lane]["declared"])]
    assert not out, out[:5]
    assert 0 < len(sel["lanes"]) <= sel["total"]


def test_an_unmapped_file_is_refused_by_name_and_selects_nothing():
    """A binding source that no map holds and no import reaches: the selector
    prints it by name, selects no lane, and never widens to every lane."""
    path = "bindings/_mojolearn_probe_that_does_not_exist.mojo"
    sel = lane_select.select([path])
    assert sel["unattributed"] == [path] and sel["lanes"] == [] and not sel["every_rules"], sel
    assert not lane_select.compiled_into(path)
    lines = []
    assert lane_select.refuse_unattributed(sel, out=lines.append) is True
    assert any(line.startswith(f"UNATTRIBUTED PATH: {path}") for line in lines), lines
    # The CLI, in this process (`main` is what `python3 tools/lane_select.py` runs): a subprocess re-derived
    # the whole map, five minutes for one exit code.
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = lane_select.main(["--lanes-for-paths", path])
    assert rc == 3 and f"UNATTRIBUTED PATH: {path}" in buf.getvalue(), buf.getvalue()[-500:]


def test_the_mojo_closure_is_the_builds_walk(tmp_path):
    """The graph resolves a build script's root the way the build does: the
    `-I` roots on the `mojo build` line, the importer's own directory, the
    `__init__.mojo` of each package on the way, relative imports, and
    `from pkg import module`. The toolchain's modules resolve to nothing."""
    repo = tmp_path
    (repo / "bindings").mkdir()
    (repo / "pkg" / "sub").mkdir(parents=True)
    (repo / "pkg" / "__init__.mojo").write_text("")
    (repo / "pkg" / "sub" / "__init__.mojo").write_text("")
    (repo / "pkg" / "sub" / "leaf.mojo").write_text("from .sibling import g\nfrom std.math import sqrt\n")
    (repo / "pkg" / "sub" / "sibling.mojo").write_text("fn g(): pass\n")
    (repo / "pkg" / "other.mojo").write_text("fn h(): pass\n")
    (repo / "bindings" / "helper.mojo").write_text("fn k(): pass\n")
    (repo / "bindings" / "_mojolearn_x.mojo").write_text(
        "from pkg.sub.leaf import f\nfrom pkg import other\nfrom helper import k\nfrom max.gpu.host import DeviceContext\n")
    (repo / "bindings" / "build_x.sh").write_text(
        "pixi run mojo build -I . -I bindings bindings/_mojolearn_x.mojo -o out.so\n")
    keep = graph.ROOT
    graph.ROOT = str(repo)
    try:
        files, scope = graph.mojo_closure("bindings/build_x.sh")
    finally:
        graph.ROOT = keep
    assert scope == "closure"
    assert {"bindings/_mojolearn_x.mojo", "pkg/__init__.mojo", "pkg/sub/__init__.mojo", "pkg/sub/leaf.mojo",
            "pkg/sub/sibling.mojo", "pkg/other.mojo", "bindings/helper.mojo", "bindings/build_x.sh"} <= files, files
    assert not any(f.startswith("max") for f in files)


def test_a_binding_table_read_as_code_routes_the_saved_model_classes():
    """`_classical_host.py` loads `_HOST_BASENAMES[name]`: the four
    inference-only host bindings it names reach the map through that table,
    and a public class it subclasses routes to the host binding a saved model
    of it loads."""
    # the host glue split one module per family (c979a02a6b): each registers its rows of the table
    names = set()
    for module in ("_host_cluster.py", "_host_kernel.py", "_host_linear.py"):
        names |= lane_select._binding_names(os.path.join(lane_select.PKG, module))
    assert {"_mojolearn_gp_infer_host", "_mojolearn_hdbscan_infer_host", "_mojolearn_mixture_infer_host",
            "_mojolearn_estimators_host"} <= names, sorted(names)
    routes = lane_select.host_class_routes()
    # lane binding-split-2: a saved scaler loads through the preprocessing host binding.
    assert routes.get("StandardScaler") == {"_mojolearn_preprocessing_host"}, routes.get("StandardScaler")
    assert routes.get("GaussianMixture") == {"_mojolearn_mixture_infer_host"}, routes.get("GaussianMixture")
    assert "NumericModeMixin" not in routes, "an estimator's own _BINDING is not a host route"
    # the scaler lanes are DECLARED for the estimators host binding by that
    # route (their saved model loads through it); a lane that only resolves
    # the binding through a shared door carries its source and no more
    _, why = lane_select.lane_sources()
    assert "_mojolearn_preprocessing_host" in why["standard-scaler"]["declared"], why["standard-scaler"]["declared"]
    undeclared = [lane for lane, ev in why.items() if "_mojolearn_preprocessing_host" not in ev["declared"]]
    assert "byte-lm" in undeclared and len(undeclared) > len(why) // 2, len(undeclared)
    sel = lane_select.select(["bindings/_mojolearn_preprocessing_host.mojo"])
    assert "standard-scaler" in sel["lanes"], sel["lanes"][:8]
    sel = lane_select.select(["preprocessing/host/scaler_oracle.mojo"])
    assert "standard-scaler" in sel["lanes"], sel["lanes"][:8]
    # k-means does not run the scaler oracle. Since the native boundary migration it can still be selected,
    # only as native-dispatch precision debt (tools/LANE_SELECTOR_PRECISION.md): then it must carry the
    # unresolved-dispatch record that says so, never be selected silently.
    if "kmeans" in sel["lanes"]:
        assert any(row["lane"] == "kmeans" and "preprocessing/host/scaler_oracle.mojo" in row["paths"]
                   for row in sel.get("precision_limitations", ())), "kmeans selected with no dispatch record"


def test_check_stamps_agrees_with_a_stamp_the_build_wrote(tmp_path, monkeypatch):
    """A stamp records the closure the build digested; the graph derives the
    same set for the same script, and a stamp that recorded something else
    is reported."""
    import json
    import binding_stamps
    repo = tmp_path
    (repo / "bindings").mkdir()
    (repo / "bindings" / "mojolearn").mkdir(parents=True)
    (repo / "k.mojo").write_text("fn f() -> Int:\n    return 1\n")
    (repo / "bindings" / "_mojolearn_k.mojo").write_text("from k import f\n")
    (repo / "bindings" / "build_k.sh").write_text(
        "pixi run mojo build -I . -I bindings bindings/_mojolearn_k.mojo -o bindings/mojolearn/_mojolearn_k.so\n")
    so = repo / "bindings" / "mojolearn" / "_mojolearn_k.so"
    so.write_bytes(b"\0")
    subprocess.run(["git", "init", "-q", str(repo)])
    stamps = repo / "bindings" / ".binding-stamps"
    rec = binding_stamps.cmd_write("build_k.sh", so, stamps, repo / "bindings" / "mojolearn", repo)
    assert set(rec["sources"]) >= {"k.mojo", "bindings/_mojolearn_k.mojo", "bindings/build_k.sh"}, rec["sources"]
    monkeypatch.setattr(graph, "ROOT", str(repo))
    monkeypatch.setattr(binding_stamps, "STAMPS", stamps)
    out = []
    assert graph.check_stamps(out=out.append) == 0, out
    assert out[-1].startswith("# 1 stamp(s)"), out
    sp = next(stamps.glob("*.json"))
    rec["sources"].append("not/compiled.mojo")
    sp.write_text(json.dumps(rec))
    out = []
    assert graph.check_stamps(out=out.append) == 1, out
    assert "not/compiled.mojo" in out[0], out
