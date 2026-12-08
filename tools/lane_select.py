#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHICH LANES CAN A CHANGE POSSIBLY MOVE (lane/lane-selector, 2026-09-16).

Checking a two-file change used to mean running a sweep of identity lanes,
and on the Mac that sweep is Metal, one job at a time, hours of the scarcest
resource we own. Nothing in the tree could answer "run only the lanes this
change can affect", so the answer was always "run everything".

This file answers it. For every lane in `tools/identity_break.py`'s registry
it derives the source files the lane actually exercises, inverts that into
file -> lanes, and selects the lanes a set of changed paths can reach.

DERIVED, NOT HAND-WRITTEN. A hand-kept list rots silently and then answers
"nothing is affected" long after that stopped being true, which is the exact
shape of six failures in this repository. Every edge here comes from a
declaration that something else already enforces:

  the registry      `identity_break.LANES` itself, read by IMPORT, not by
                    grep. `--count` prints how many; on 2026-09-16 that was
                    211 against the 188 `grep -c '@lane('` finds, because 23
                    lanes register by call rather than by decorator (the kde,
                    knn, radius, gp and gmm families). The total is never
                    written down, here or in the docs: four of them were in
                    circulation in one afternoon.
  the lane body     the lane function's own code object: the names it touches
                    (`ml.RandomForestClassifier`, `ml.linalg`, the module's
                    own helpers, transitively) are in `co_names`.
  the Python door   `bindings/mojolearn/*.py`, indexed by the classes and
                    functions each file defines, then closed over the
                    package's own imports.
  the binding       the `_mojolearn_*` names those Python files name, which
                    are `bindings/_mojolearn_*.mojo`.
  the Mojo tree     each binding's own `from a.b.c import ...` lines, resolved
                    THE WAY THE BUILD RESOLVES THEM (`bincache.resolve` over
                    the `-I` roots the build scripts pass) and followed
                    transitively; the same walk `binding_stamps.py` digests.
  the CPU route     the tables `_backend` routes a CPU-only install through
                    (`routed_modules`, `inference_routes`, `ADAPTED_MODULES`)
                    and the `Host<Class>` dispatch of `host_model`, read as
                    code (`host_class_routes`). NOT the manifest's lane lists
                    or `host_modules`: since 2026-09-23 no hand-kept list
                    places a file, and `tools/lane_map_import_graph.py
                    --compare` reports every file this map attributes that no
                    import path reaches.

NO FALLBACK, NO GUESS (2026-09-22). A selector that misses an
affected lane is far worse than one that runs a few extra, and one that
silently runs EVERYTHING is the other failure: the 0.8.14 release-check
widened to 645 cells because two verifier edits and three corpus manifests
could not be placed. So:

  * a changed path is ATTRIBUTED to exactly the lanes whose derived source
    set reaches it: kernels, bindings, host oracles, the lane's own harness
    code by call graph (`harness_closure_lanes`), data files the lane reads;
  * a path nothing reaches (prose, evidence, a tool no lane runs, a check
    program no binding compiles) is inert and selects nothing, with its reason;
  * a path that genuinely moves every lane selects every lane BY A NAMED RULE
    (`every_rules`: the pinned toolchain, a whole-surface registry, harness
    code every column runs, the Linux set builder for the Linux columns);
  * a path that cannot be attributed is UNATTRIBUTED: it selects nothing and
    every caller refuses to run, printing `UNATTRIBUTED PATH: <path>`
    (`refuse_unattributed`), until the map is fixed. `--all` is the only full
    sweep, and it is asked for by name.

Everything that selects fewer than every lane rests on a DERIVED rule with
its own docstring and its own test that it still refuses where it must:
`build_script_roots`, `pixi_tasks_only`, `NATIVE_INPUTS`,
`_outside_python_unreachable`, `_unimported_mojo_unreachable`,
`_imported_only_by_unreachable`, `_package_file_unreachable`,
`_lane_keyed_prose`, `harness_closure_lanes`, `pandas_gated_units` and the
corpus-only reading of `test_module_inert`.

WHAT IT REFUSES TO DO. It never returns an empty selection quietly for a path
it could not place, and it never widens instead of saying so.

    python3 tools/lane_select.py --changed-since origin/main
    python3 tools/lane_select.py --lanes-for-paths glm/host/qn_oracle.mojo
    python3 tools/lane_select.py --lane logistic --why
    python3 tools/lane_select.py --all --shards 8
    python3 tools/lane_select.py --selfcheck

`tools/verify_lanes.py` is the one command that RUNS what this selects, for
one lane, for a change, or for everything.
"""
import argparse
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import bincache  # noqa: E402  the build's own Mojo import resolver
from boundary_keys_plain import plain as _keys_plain  # noqa: E402  held-key doors read in their by-name form
import door_routes as _door_routes  # noqa: E402  the classical doors' integer branches by operation name
import fast_only_modules as _fast_only_modules  # noqa: E402  modules no identical build can feel
from pathlib import Path  # noqa: E402
from mojo_registrations import registered_functions as _registered_functions_uncached, sole_registration
from import_metadata_effects import metadata_only_call
PKG = os.path.join("bindings", "mojolearn")
HARNESS = os.path.join("tools", "identity_break.py")
MANIFEST = os.path.join(PKG, "host_surface.py")

#: Paths that cannot move a bit. Prose, evidence, and the workflow files that
#: schedule runs rather than compute anything. EVERYTHING ELSE that this map
#: cannot attribute selects every lane, so this list is the only place where
#: "no lanes" is a legitimate answer, and it is short on purpose.
INERT_SUFFIXES = (".md", ".txt", ".tsv", ".cff", ".log", ".patch")
INERT_PREFIXES = (
    "docs/", "archive/", "parked/", "bench/results/", "verification/records/", "catboost_info/",
    # A/B records and build outputs (2026-10-12: five such paths made ONLY_CHANGED re-record all 439 lanes
    # for 0.8.39 and 0.8.42): the grid_controls JSON is read by the A/B planners (tools/six_lane_ab.py,
    # six_lane_grid.py), never by a build; .libs/ and .dylibs/ hold the packed runtime libraries whose SOURCE
    # (bindings/portable_math) stays attributed on its own.
    "experiments/six_lane_integration/grid_controls/", "bindings/mojolearn/.libs/", "bindings/mojolearn/.dylibs/",
    # The public docs site (2026-10-13): reStructuredText, the Sphinx conf.py and its exclude list build
    # docs.mojolearn.org and nothing a lane imports. Its .rst pages were UNATTRIBUTED, which made the 0.8.44
    # ONLY_CHANGED re-record select all 439 lanes (cpu-rerecord-0844/changed.err).
    "docs-site/",
    "run/", "build/", ".github/", "AUTHORS", "CHANGELOG", "CITATION",
    "CONTRIBUTING", "GOVERNANCE", "LICENSE", "NOTICE", "README", "ROADMAP",
    "SECURITY", "SUPPORT",
)

#: Paths whose change reaches every lane at once. The harness is here with a
#: refinement (`harness_lanes`); the manifest is here without one, because it
#: decides which lanes have a CPU route at all.
#: THE GPU PLUGIN TABLE (2026-09-25) is here too: only `_backend.py`, a
#: registry sink, imports it, and it decides which vendor set every lane
#: loads on a Linux install, so no one lane owns a change to it.
GPU_PLUGINS = os.path.join(PKG, "gpu_plugins.py")
#: THE LOADER (2026-10-12): `_backend.py` selects and loads the binary every lane runs (vendor, tier, host
#: twin), so a change to it reaches every lane by the same reasoning as the plugin table; until 2026-10-12
#: it was UNATTRIBUTED, which the identity re-record widened to all 439 lanes without saying why.
BACKEND = os.path.join(PKG, "_backend.py")
GLOBAL_PATHS = (HARNESS, MANIFEST, GPU_PLUGINS, BACKEND)

#: THE SELECTION MACHINERY ITSELF. These files decide WHICH lanes run; they
#: cannot change what any lane computes, because nothing the harness or the
#: package imports reaches them (`test_the_selector_is_not_imported_by_what_it
#: _selects` holds that). Without this the lane that introduced them ran into
#: its own tool: on 2026-09-16 `--changed-since origin/main` on this branch
#: read all five as NOT ATTRIBUTABLE and fell back to all 211 lanes, which is
#: the full sweep this file exists to avoid. They are not folded into
#: INERT_PREFIXES because "inert (prose or evidence)" would be a false
#: description of a tool, and the reason printed should say what they are.
SELECTION_MACHINERY = (
    os.path.join("tools", "lane_select.py"),
    os.path.join("tools", "verify_lanes.py"),
    os.path.join("tools", "test_lane_select.py"),
    os.path.join("tools", "identity_iterate.py"),
    os.path.join("tools", "mac_slot.py"),
    os.path.join("tools", "test_algorithm_scope.py"),
    os.path.join("tools", "test_mac_slot.py"),
    os.path.join("tools", "test_identity_runtime.py"),
    os.path.join("tools", "check_python_gates.py"),
    os.path.join("tools", "check_python_gates.sh"),
    os.path.join("tools", "test_backend_control.py"),
    os.path.join("tools", "test_gate_scope.py"),
    # `shard` above imports its lane split from here; its other commands run
    # the harness as a subprocess and never enter a lane's process.
    os.path.join("tools", "cpu_identity_gate_check.py"),
    os.path.join("tools", "test_lane_select_harness.py"),
    # The import-graph map the selector consults (2026-09-23), its test, and
    # the build's import resolver it shares with the binding cache: they
    # decide which lanes a path reaches, never what a lane computes.
    os.path.join("tools", "lane_map_import_graph.py"),
    os.path.join("tools", "tests", "test_lane_map_import_graph.py"),
    os.path.join("tools", "bincache.py"),
    # The changed-lanes checks (2026-10-13): they list the changed lanes, print the lq lines that record them
    # and summarize a verify report; they run lanes through the public CLI and the record script, never inside one.
    os.path.join("tools", "record_changed_lanes.py"),
    os.path.join("tools", "changed_lanes_check.sh"),
    os.path.join("tools", "changed_lanes_summary.py"),
    os.path.join("tools", "mac_changed_lanes.sh"),
    os.path.join("tools", "test_changed_lanes_summary.py"),
    # The lane accounting check (2026-10-21, lane/verify-coverage-audit): it reads the harness registry, the
    # shipped table and host_surface's declarations and reports a lane that is neither referenced nor declared.
    # Nothing a lane runs imports it (the package and harness only name it in comments).
    os.path.join("tools", "lane_accounting.py"),
)

#: FILES THE HARNESS IMPORTS WHILE IT RECORDS A COLUMN. `lane_applicability.py`
#: was selection machinery until 2026-09-19, when `identity_break.py` began
#: importing it at run time to write `degenerate_lanes` into every column it
#: records. From then on a change to it changes what EVERY column says about
#: itself, and which lanes it names is decided by `degenerate()` over the
#: whole registry, so no one lane owns the effect: a change to one of these
#: selects every lane. They stay out of the reaching corpus like the machinery,
#: because their text names paths to READ them, not to run them in a lane.
HARNESS_RUNTIME_IMPORTS = (
    os.path.join("tools", "lane_applicability.py"),
)

#: THE INSTALLED VERIFIER'S HARNESS: ORCHESTRATION VERSUS BYTES (Andrew, 2026-10-13). `python -m
#: mojolearn verify` runs the identity_break lanes through the byte copy of the harness
#: (`_identity_break.py`); the fixture bytes and the hashing come from it, and from the few
#: functions of `_verify_all.py` that feed them. Everything else in the verifier ORCHESTRATES: it
#: spawns and bounds cell workers, handles their crashes, schedules cells and formats the report. No
#: lane computes through that code, so a change confined to it moves no bit and selects NO lane
#: (the 0.8.44 re-record asked why a crash-handling edit of `cmd_verify_all` should re-record every
#: lane). A change that can move fixture bytes or a hash still selects EVERY lane, by rule.
#: The split is an ALLOWLIST of orchestration: a definition not named here, a changed module-level
#: statement (imports aside) or an unreadable diff counts as bytes, so new verifier code is never
#: quietly inert. tools/test_lane_select.py::test_verify_harness_orchestration_is_inert_and_bytes_are_every_lane
#: holds both directions.
#: Whole files that only orchestrate: the bounded, disposable cell workers.
VERIFY_ORCHESTRATION_FILES = (
    os.path.join(PKG, "_verify_worker.py"),
    # the core, memory and task allocation and the lanes' planning costs (rel-fix-3): worker counts and limits only;
    # tools/ops/allocation.py since 2026-12-08 (moved out of the old package by lane old-python-tools)
    os.path.join("tools", "ops", "allocation.py"),
)
VERIFY_ALL = os.path.join(PKG, "_verify_all.py")
#: The definitions of `_verify_all.py` that only orchestrate or report. NOT here (they feed bytes or
#: hashes, so a change to them selects every lane): load_harness, harness_path, run_cell,
#: run_sides, _run_cell_side and side_absent (the per-side cell, 2026-11-24: device="cpu" and
#: device="gpu" in one process, and the n/a value of a missing side), side_class (which column a
#: side is judged against), _probe_stepfull, _probe_arrays, _collapse, smoke_cell, run_smoke,
#: run_models, portable_contract_inputs, verification_contract, the commitment and challenge digests,
#: seeds and fixtures, _read_cells, _sided_lane, _bare_lane, _value_kind, judge_rows, select_lanes and
#: every definition added after this list was written.
VERIFY_ALL_ORCHESTRATION = frozenset({
    # errors, logging and refusals
    "CannotRun", "_emit", "_capped", "_error_text", "_finish", "_challenge_refusal", "_compare_refusal",
    # the drivers: cell workers, crash handling, scheduling (the fixtures they pass come from the harness)
    "cmd_verify_all", "_cmd_self_test", "_cmd_cross_check", "_cross_check_batched", "_reexec_identical",
    "_depth", "_extra_parts",
    # worker counts, cell limits and the cost hints that order the pool (rel-fix-1/2/3): no value reads them
    "verify_cell_workers", "cell_limit", "cell_cost_hints", "save_cell_cost_hints", "_cell_cost_cache",
    "_children_cpu_seconds",
    # reporting: counts, verdict text, accounting of which lanes ran
    "summarize", "lane_state_from_rows", "lane_accounting", "lane_verdict_gaps", "lane_scope",
    "lane_scope_clause", "verdict", "format_self_test", "format_cross_check", "_cell_lines", "format_compare",
    "_commitment_lines", "_challenge_lines", "_challenge_printout", "detail_line", "lanes_line",
    "format_lane_accounting", "harness_note", "format_human", "lane_counts",
})
VERIFY_HARNESS_WHY = {}


#: THE RELEASE OWNER'S BUILD LIST (tools/release_reuse.py, Andrew 2026-10-13). With
#: MOJOLEARN_RELEASE_BUILD_ONLY=gbdt,x_decomp,... the reuse plan BUILDS only those bindings (and their
#: `_host` twins; `core` is bindings/build.sh) and ships the published bytes of every other binding whose
#: only change is source. The lanes a release checks are then those whose bindings BUILD: a Mojo source or
#: a binding build script that no listed binding compiles cannot move a shipped bit, so it is inert here
#: exactly when the reuse plan reuses its bindings. Python, the toolchain and the Linux set builders keep
#: their own rules (Python ships fresh in every wheel; the toolchain is every lane).
RELEASE_BUILD_ONLY_ENV = "MOJOLEARN_RELEASE_BUILD_ONLY"
_BUILD_ONLY_CLOSURE = {}


def release_build_only():
    """The stems MOJOLEARN_RELEASE_BUILD_ONLY names, or None when unset (read
    at call time, like release_reuse.BUILD_ONLY at import)."""
    raw = os.environ.get(RELEASE_BUILD_ONLY_ENV, "")
    stems = frozenset(s.strip() for s in raw.split(",") if s.strip())
    return stems or None


def build_only_scripts(stems):
    """The build scripts of the bindings `stems` names, as release_reuse
    matches them (a stem, or a stem whose `_host` twin it is)."""
    out = set()
    for stem in stems:
        for name in (("build.sh", "build_core_host.sh") if stem == "core"
                     else (f"build_{stem}.sh", f"build_{stem}_host.sh")):
            rel = os.path.join("bindings", name)
            if os.path.isfile(os.path.join(ROOT, rel)):
                out.add(rel)
    return out


def build_only_inert(path, stems):
    """A reason when `path` (a Mojo source or a binding build script) is
    compiled into none of the bindings the release owner's list builds, else
    None. A list naming no existing build script never makes a path inert."""
    if not (path.endswith(".mojo") or (path.startswith("bindings" + os.sep) and path.endswith(".sh"))):
        return None
    if stems not in _BUILD_ONLY_CLOSURE:
        import lane_map_import_graph
        scripts = build_only_scripts(stems)
        files = set(scripts)
        for script in scripts:
            files |= lane_map_import_graph.mojo_closure(script)[0]
        _BUILD_ONLY_CLOSURE[stems] = (scripts, files)
    scripts, files = _BUILD_ONLY_CLOSURE[stems]
    if not scripts or path in files:
        return None
    return (f"{RELEASE_BUILD_ONLY_ENV}={','.join(sorted(stems))}: no binding the release builds compiles it, "
            "so the published bytes ship (tools/release_reuse.py) and no lane's bits move")


def _top_level_units(text):
    """{name: code dump} of a module's top-level definitions and a list of the
    dumps of its other statements (imports dropped), docstrings stripped; None
    when it does not parse."""
    try:
        tree = _strip_docstrings(ast.parse(text))
    except SyntaxError:
        return None
    defs, others = {}, []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs[node.name] = ast.dump(node)
        elif not isinstance(node, (ast.Import, ast.ImportFrom)):
            others.append(ast.dump(node))
    return defs, others


def verify_harness_change(ref, path):
    """"inert" when the diff of the verifier file `path` since `ref` is
    confined to orchestration (VERIFY_ORCHESTRATION_FILES, or definitions in
    VERIFY_ALL_ORCHESTRATION plus added or removed definitions), else
    "every": it can move fixture bytes or a hash. The reason is in
    VERIFY_HARNESS_WHY[f"{ref}:{path}"]."""
    key = f"{ref}:{path}"
    if path in VERIFY_ORCHESTRATION_FILES:
        VERIFY_HARNESS_WHY[key] = "a verifier file that only orchestrates (cell workers, crash handling)"
        return "inert"
    old = _git_show(ref, path) if ref else None
    try:
        new = _read(path)
    except OSError:
        new = None
    a = _top_level_units(old) if old is not None else None
    b = _top_level_units(new) if new is not None else None
    if a is None or b is None:
        VERIFY_HARNESS_WHY[key] = "no readable diff (no ref, or a side does not parse)"
        return "every"
    if a[1] != b[1]:
        VERIFY_HARNESS_WHY[key] = "a module-level statement changed"
        return "every"
    # An added definition runs only when a changed one calls it, and a removed one stops running only
    # when its callers changed; both are judged by those callers.
    changed = sorted(n for n in set(a[0]) & set(b[0]) if a[0][n] != b[0][n])
    # A feeding definition that only lost a defaulted switch no caller passes
    # runs the same body for every remaining call (`default_only_specialization`).
    old_defs = {n.name: n for n in ast.parse(old).body if isinstance(n, ast.FunctionDef)}
    new_defs = {n.name: n for n in ast.parse(new).body if isinstance(n, ast.FunctionDef)}
    same = set()
    for n in changed:
        if n in VERIFY_ALL_ORCHESTRATION or n not in old_defs or n not in new_defs:
            continue
        callers = _calls_named(n, path)
        if None not in callers and default_only_specialization(old_defs[n], new_defs[n], callers):
            same.add(n)
    feeding = [n for n in changed if n not in VERIFY_ALL_ORCHESTRATION and n not in same]
    if feeding:
        VERIFY_HARNESS_WHY[key] = "it can move fixture bytes or a hash: " + ", ".join(feeding[:6])
        return "every"
    VERIFY_HARNESS_WHY[key] = ("orchestration and reporting only: " + (", ".join(changed[:6]) or "none")
                               + (" and more" if len(changed) > 6 else "")
                               + (f" ({', '.join(sorted(same))}: a removed defaulted switch no caller passes)"
                                  if same else ""))
    return "inert"


#: RENTAL MEASUREMENT TOOLING (2026-09-25). Leg bodies, session scripts and
#: probes that run on a rented box to build a binding from the checkout, time
#: an optimizer step kernel by kernel and replay recorded steps against a
#: chain. No lane computes through them: what they build is the same source
#: every lane is built from, and what they prove is proven by the lanes they
#: run on the box. They are named by one another and by release leg bodies,
#: which is why the reaching walk found them, and they are not prose, so
#: "inert (prose or evidence)" would misdescribe them. A change here selects
#: no lane and says what the file is.
MEASUREMENT_TOOLING_PREFIXES = (
    os.path.join("tools", "nvidia_step_time") + os.sep,
    os.path.join("tools", "amd_step_time"),
    os.path.join("tools", "release_0819") + os.sep,
    # Apple speed profiling and A/B scripts (lane/cnn-apple, lane/neural-apple,
    # 2026-09-28): they time and compare builds of the same source on a Mac.
    os.path.join("tools", "apple_speed_cnn") + os.sep,
    os.path.join("tools", "apple_speed_neural") + os.sep,
    os.path.join("tools", "apple_speed_metrics") + os.sep,
    # The consolidated check driver (2026-09-28): builds and compares lanes
    # through algos_lane_check's own pieces; no lane computes through it.
    os.path.join("tools", "consolidated_check") + os.sep,
    # lane/py-consolidated's one check and lane/apple3-merged's light check
    # driver (2026-09-28): the same kind. They build a tree, run lanes' two
    # columns through algos_lane_check and compare; no lane computes through them.
    os.path.join("tools", "py_consolidated") + os.sep,
    os.path.join("tools", "merged_check") + os.sep,
)

#: Tools whose text is not evidence that a lane reaches a path.
_NOT_CORPUS = SELECTION_MACHINERY + HARNESS_RUNTIME_IMPORTS

#: VERIFICATION DOORS ON PRODUCT CLASSES (2026-11-20). `estimator.check(X)` (`CheckMixin.check` in
#: `_mode.py`, a base of every estimator) imports `_verify_check` inside its body, and through it
#: `_check_both`, `_verify` and `_verify_all`: the verifier and its harness. Classes enter a lane's
#: region whole, so that one function-local import put the whole verifier in every lane's map, every
#: binding the harness names in every lane, and `_verify_graph.py` in the package import closure
#: (check of 2874db9898: five tools/test_lane_select.py failures). No lane runs `check`: an identity
#: record or a race runs the lane's fit/predict cells, and `python -m mojolearn verify` has its own rules
#: (VERIFY_HARNESS_WHY). So the import of exactly these modules inside exactly these defs is not a lane
#: edge. Any OTHER import added to the def still counts, and a renamed def or module simply widens again.
#: {file: {(class or "", def): (dotted modules, package-relative)}}
VERIFICATION_DOORS = {
    os.path.join(PKG, "_mode.py"): {("CheckMixin", "check"): ("_verify_check",)},
    # `search.check(X)` (2026-11-18, the searches' check of their fitted `best_estimator_`): the same
    # door on the search base, importing the same module; no lane runs it. Without this entry the
    # import put `_verify_reference.py`, and with it verify_reference/table.json, in every lane's reach
    # (tools/test_lane_select.py::test_package_modules_the_verifier_alone_uses_are_unreachable, 2026-11-21).
    os.path.join(PKG, "model_selection.py"): {("_BaseSearch", "check"): ("_verify_check",)},
    # `model.check(ids)` on a causal language model (lane dw-neural-models, 2026-11-21): the same door.
    os.path.join(PKG, "models", "causal_lm.py"): {("CausalLM", "check"): ("_verify_check",)},
    # The cell worker's `execute` (74fe38e8d1 / 7f0de5302b, 2026-11-26): its "extended" action imports
    # `_verify_extended` to capture verify's single-device commands (verify-graph, -generation, -causal-lm,
    # the program verifiers) in the sweep's pool. No lane is an extended action: a lane's cells take the
    # "cells" path of the same def. Without this entry `_verify_extended` and through it `_verify_graph.py`
    # entered the package import closure (tools/test_lane_select.py::test_package_modules_the_verifier_alone_
    # uses_are_unreachable, w3-integrate-22). The def's other imports (`_verify_all`, `_verify`, ...) stay edges.
    os.path.join(PKG, "_verify_worker.py"): {("", "execute"): ("_verify_extended",)},
    # The same module, imported by `verify --all`'s own driver and report (7f0de5302b): no lane runs either.
    VERIFY_ALL: {("", "cmd_verify_all"): ("_verify_extended",), ("", "format_human"): ("_verify_extended",)},
}

_BINDING_RE = re.compile(r"_mojolearn[a-z0-9_]*")
_MOJO_IMPORT_RE = re.compile(r"^\s*(?:from\s+([a-zA-Z0-9_.]+)\s+import|import\s+([a-zA-Z0-9_.]+))")

#: A Python file that names more than this many bindings is a REGISTRY, not a
#: lane's door: `_backend.py` lists every binding it can load, `host_surface.py`
#: every host family, `_classical_host.py` every classical route, `__init__.py`
#: every public import. Measured on main 2026-09-16: 55, 43, 25 and 8 bindings
#: against 1 to 3 for a real estimator module.
#:
#: Harvesting binding names from those files gave EVERY lane EVERY binding and
#: so made every change select every lane, which is a selector that cannot
#: narrow anything. They are therefore sinks: their binding names are not
#: evidence for any one lane and the import walk stops at them. The
#: conservatism that buys is paid back exactly where it was taken, in
#: `select`: a change TO one of these files selects every lane, because the
#: edges it would have contributed were the ones dropped here.
ENUMERATOR_MAX_BINDINGS = 3

#: A package file extended (subclassed or patched) by more than this many
#: others defines a base everything inherits, and "X extends it" then says
#: nothing about which lane X belongs to. Measured 2026-09-16: 23 for
#: `_mode.py` against 2 for the next, so the gap is not close.
UNIVERSAL_BASE_MAX_EXTENDERS = 3


#: PER-FILE RESULTS ARE MEMOIZED, because the map asks the same question of
#: the same file once per lane. Without this, deriving the map parsed each
#: Python door three times for every one of the lanes that reach it: measured
#: 2026-09-16 on this tree, 146 s for one `lane_sources()` and 24 minutes for
#: the property tests, which is a poor look on the tool whose whole purpose is
#: verification TIME. Every cache below is keyed by path and holds a pure
#: function of that file's CONTENT; the tree does not change inside one run,
#: and nothing here writes a file. Same answers, 26x less of them.
_CACHES = []
_REGISTERED = {}
_CACHES.append(_REGISTERED)


def registered_functions(text):
    """`mojo_registrations.registered_functions`, memoized by text: every lane
    asks for the same bindings' registrations (read-only results)."""
    hit = _REGISTERED.get(text)
    if hit is None:
        hit = _REGISTERED[text] = _registered_functions_uncached(text)
    return hit


def _by_path(fn):
    cache = {}
    _CACHES.append(cache)

    def wrapped(path):
        if path not in cache:
            cache[path] = fn(path)
        return cache[path]

    wrapped.__name__ = fn.__name__
    wrapped.__doc__ = fn.__doc__
    wrapped.cache = cache          # tests seed this to ask about a file that is not in the tree
    wrapped.uncached = fn          # what the path reads now (`_ls_read_cache_is_the_tree`)
    return wrapped


#: Every module-level memo `reset_caches` sets back to None (the dict and set memos are in `_CACHES`).
_RESET_TO_NONE = ("_TRACKED", "_PYTHON_FILES", "_ENUMERATORS", "_LANE_SOURCES", "_LANE_SEED_CALLS", "_LANE_PRECISION_PATHS", "_LANE_CPU_ROUTE_ONLY", "_LANE_DEVICE_CALLS", "_DISPATCH_VOCAB", "_MOJO_CALLERS", "_BINDING_HELD", "_SOURCE_HASHED", "_CONSTANTS", "_EXTENDERS", "_MOJO_CONFORMANCE", "_MOJO_IMPORTERS", "_PKG_IMPORT_CLOSURE", "_IMPORT_TIME_CLOSURE", "_CORPUS", "_CORPUS_TEXT", "_REVERSE", "_REGISTRIES", "_INCLUDE_ROOTS", "_GRAPH_REVERSE", "_HOST_CLASS_ROUTES", "_CONTEXT_DOORS", "_HOOK_CLASSES")
#: Module-level containers `reset_caches` empties in place.
_RESET_CLEARED = ("_GIT_SHOW", "_HOST_ROUTE_CLASSES", "_DISPATCHER_NAMES", "LANE_OPERATIONS")
_RESET_COUNT = 0


def reset_caches():
    """Drop every memo. Only a caller that edits the tree mid-process needs
    this; no code path in this repository does."""
    global _RESET_COUNT
    _RESET_COUNT += 1
    for cache in _CACHES:
        cache.clear()
    bincache.cache_directory_listings(False)    # a test may have added or removed files
    g = globals()
    for name in _RESET_CLEARED:
        g[name].clear()
    for name in _RESET_TO_NONE:
        g[name] = None
    if "lane_map_import_graph" in sys.modules:
        sys.modules["lane_map_import_graph"]._DERIVED = None
        sys.modules["lane_map_import_graph"]._CLOSURES.clear()
        sys.modules["lane_map_import_graph"]._FILE_IMPORTS.clear()
    _door_routes.reset()


def snapshot_caches():
    """Every memo `reset_caches` drops, as it stands (shallow copies). A test that perturbs one edge,
    resets and re-derives restores this afterwards instead of resetting again, so the next test reads
    the real map without deriving it a second time (2026-11-18: each derivation is minutes; resetting
    in a `finally` doubled the cost of every perturbation test). Valid only while the tree and the
    module's functions are what they were when it was taken."""
    g = globals()
    graph = sys.modules.get("lane_map_import_graph")
    return dict(caches=[c.copy() for c in _CACHES], none={n: g[n] for n in _RESET_TO_NONE},
                cleared={n: g[n].copy() for n in _RESET_CLEARED}, dirs=bincache._DIR_NAMES,
                graph=(graph, graph._DERIVED, dict(graph._CLOSURES)) if graph is not None else None,
                count=_RESET_COUNT)


def restore_caches(snap):
    """Put back what `snapshot_caches` took (the containers in place, so references stay valid)."""
    for cache, saved in zip(_CACHES, snap["caches"]):
        cache.clear()
        cache.update(saved)
    g = globals()
    for name, value in snap["none"].items():
        g[name] = value
    for name, saved in snap["cleared"].items():
        g[name].clear()
        g[name].update(saved)
    bincache._DIR_NAMES = snap["dirs"]
    if snap["graph"] is not None:
        graph, derived, closures = snap["graph"]
        graph._DERIVED = derived
        graph._CLOSURES.clear()
        graph._CLOSURES.update(closures)


@_by_path
def _read(path):
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        # A sparse worktree (tools/lean_worktree.sh) tracks files it does not
        # check out; `git ls-files` still lists them. Read the index blob, the
        # same content a full checkout would hold.
        text = _git_show("", path)
        if text is not None:
            return _door_view(path, text)
    with open(full, encoding="utf-8", errors="replace") as fh:
        # A door that reads through held name keys and integer operation
        # codes (bindings/py_keys.mojo) is read in its by-name form, so the
        # dispatcher branches and the entry names below see the same text
        # as before the door was converted (tools/boundary_keys_plain.py).
        # The classical doors' branches on a leaf code or a route word are
        # then written by operation name (`_door_view`).
        return _door_view(path, _keys_plain(path, fh.read()))


_DOOR_RAW = {}
_CACHES.append(_DOOR_RAW)


def _door_raw(path):
    """The text of a tracked file as written (no by-name form), or None: the working file, else the index blob (a
    sparse worktree). What tools/door_routes.py executes and walks; never `_read`, which calls it."""
    if path not in _DOOR_RAW:
        text = None
        try:
            with open(os.path.join(ROOT, path), encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            try:
                text = subprocess.run(["git", "-C", ROOT, "show", ":" + path], capture_output=True, text=True,
                                      encoding="utf-8", errors="replace", check=True).stdout
            except (subprocess.CalledProcessError, OSError):
                text = None
        _DOOR_RAW[path] = text
    return _DOOR_RAW[path]


def _door_files():
    """The Mojo sources whose references to a door definition count: every tracked file some binding compiles
    that is not a program with its own `main` (the rule `_string_param_admissible` applies to call sites)."""
    return [rel for rel in sorted(tracked_files()) if rel.endswith(".mojo") and _in_some_binding(rel)
            and not _MOJO_MAIN_RE.search(_door_raw(rel) or "")]


def _door_view(path, plain):
    """`plain` (a Mojo file's by-name text) with the classical doors' integer branches written as conditions on
    the operation name (tools/door_routes.py, lane selector-shared-1, 2026-11-28).

    `classical_c` forwards to the tree, family or composition host by tests on a leaf code, and the family door
    switches on a packed route word; neither is a comparison of an operation string, so every lane that called
    `classical_native_call` kept every door and every family owner (about 942 lanes charged with the trees, kernel
    and composition hosts). The view resolves each operation name through the product's own table and range tests
    (executed from the Mojo sources, no number copied) and writes the branch as
    `if selector_door_operation == "..."`, which `dispatch_view` prunes like any dispatcher branch. Any path that
    is not a door file, and any door whose model is not read with certainty, comes back unchanged: every branch
    kept. A text `git show` reads at another commit is NOT viewed: a changed door file then differs in every
    rewritten definition, which selects wide (the safe side)."""
    if path not in _door_routes.DOOR_FILES:
        return plain
    return _door_routes.view(path, plain, _door_raw, _door_files)


def door_route_sources():
    """The files the door view was computed from (the operation table, its name files, the route tests), or ()
    when the view was refused. A lane that reads a door file depends on each of them whole."""
    return _door_routes.sources(_door_raw, _door_files)


def door_route_report():
    """The lines that say what the door view narrowed and what it refused (tools/release_families.py derive)."""
    return _door_routes.report(_door_raw, _door_files)


@_by_path
def _parse(path):
    """One file's AST, or None when it is unreadable or not Python."""
    try:
        return ast.parse(_read(path))
    except (OSError, SyntaxError):
        return None


_MODULES = {}


def _load_module(name, path):
    if name not in _MODULES:
        full = os.path.join(ROOT, path)
        spec = importlib.util.spec_from_file_location(name, full)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _MODULES[name] = mod
    return _MODULES[name]


def identity_break():
    """The harness module, IMPORTED. `LANES` is the registry; reading it any
    other way (a grep over decorators) undercounts the lanes that register by
    call and has already produced four different lane totals in one day."""
    return _load_module("mojolearn_identity_break", HARNESS)


def host_surface():
    return _load_module("mojolearn_host_surface", MANIFEST)


def all_lanes():
    """Every registered lane, in registry order. THE lane set; `--count`
    prints its size and nothing in this repository writes that number down."""
    return list(identity_break().LANES)


# ------------------------------------------------------------------ the map

def _code_names(fn, module_globals, seen=None, funcs=None):
    """Every name a lane function touches, following the module's own helper
    functions transitively. `ml.RandomForestClassifier(...)` leaves
    'RandomForestClassifier' in `co_names`; `_km_probe(...)` leaves the
    helper's name, and the helper's own names come back with it. `funcs`,
    when given, collects every function object visited."""
    if seen is None:
        seen = set()
    if funcs is not None:
        funcs.append(fn)
    out = set()
    stack = [fn.__code__]
    if getattr(fn, "__closure__", None):
        for cell in fn.__closure__:
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if callable(val) and hasattr(val, "__code__") and id(val) not in seen:
                seen.add(id(val))
                out |= _code_names(val, module_globals, seen, funcs)
    own = set()
    while stack:
        code = stack.pop()
        own |= set(code.co_names)
        for const in code.co_consts:
            if hasattr(const, "co_names"):
                stack.append(const)
    out |= own
    # A HELPER IS FOLLOWED ONLY WHEN THE FUNCTION NAMES IT (2026-10-21).
    # `co_names` holds attribute names too, so `program.run(x)` in the
    # sequence-tape-program lane left `run` there, `run` is also the harness's
    # own entry point, and the lane was handed everything the harness's `run`
    # names: the verifier worker and through it `_verify_all.py` and
    # `_verify_par.py`, which no lane runs. An attribute cannot call a module
    # global; only a bare name (or a source that cannot be read) can.
    bare = _bare_names(fn)
    for name in list(out):
        helper = module_globals.get(name)
        if bare is not None and name not in bare:
            continue
        if name == BASE_FIT:
            continue        # it runs exactly the base its caller names (`_lane_subscripts`), followed below
        if callable(helper) and hasattr(helper, "__code__") and id(helper) not in seen:
            seen.add(id(helper))
            out |= _code_names(helper, module_globals, seen, funcs)
    # A LANE THAT RUNS ANOTHER LANE (lane shared-lanes-1, 2026-11-28). The `<base>-score` and `<base>-methods`
    # lanes (tools/identity_lanes/m_score.py, m_predict.py, m_transform.py) fit through their base lane,
    # `LANES["kde"](ml, X, yc, yr, Xh)`, and digest methods of the estimator it returns. `LANES` is a dict, not a
    # function, so the walk above stopped there: kde-score's names were `_m_score_est`, `_fit`, `score`, none of
    # which names a package symbol, it seeded no door, loaded no family binding, and tools/release_families.py
    # derive charged it `shared` (64 such lanes recorded on every change). A lane that runs only part of a
    # base lane is the dangerous direction too: trees-dt-clf-methods resolved its family through `save` alone
    # and missed what its base lane's fit reaches. The registry entry a load-context subscript names is the
    # base lane's function, followed like a helper. A key that is not a literal (or a source that cannot be
    # read) can be any lane, so it follows every lane: never narrower than what can run.
    # Since lane light-fixtures (2026-12-02) they call `_base_fit("kde", ml, X, yc, yr, Xh)`, which runs
    # `LANES["kde"]` or hands back the Fit the base lane's own cell computed in this process: the same reach.
    registry = module_globals.get("LANES")
    runs_lanes = ("LANES" in own and (bare is None or "LANES" in bare)) or \
        (BASE_FIT in own and (bare is None or BASE_FIT in bare))
    if runs_lanes and isinstance(registry, dict):
        keys = _lane_subscripts(fn)
        for key in (registry if keys is None else sorted(keys)):
            base = registry.get(key)
            if callable(base) and hasattr(base, "__code__") and id(base) not in seen and base is not fn:
                seen.add(id(base))
                out |= _code_names(base, module_globals, seen, funcs)
    return out


_LANE_SUBSCRIPT_CACHE = {}

#: the harness helper a lane runs its base lane through: `_base_fit("<base>", ml, X, yc, yr, Xh)` reads
#: `LANES["<base>"]` (tools/identity_break.py, lane light-fixtures 2026-12-02)
BASE_FIT = "_base_fit"


def _lane_subscripts(fn):
    """The literal keys one function's source reads the lane registry with (`LANES["kde"]`), or None when it
    cannot be told which lanes it can run: the source cannot be read, or the registry is read any other way
    (`LANES[name]`, `LANES.get(name)`, `LANES.values()`, `f = LANES`), so any lane can be the one that runs.
    Two uses run nothing and are not counted: a membership test (`name in LANES`) and a store
    (`LANES[name] = fn`, which registers)."""
    key = id(fn.__code__)
    if key not in _LANE_SUBSCRIPT_CACHE:
        import inspect
        import textwrap
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        except (OSError, TypeError, SyntaxError, IndentationError):
            _LANE_SUBSCRIPT_CACHE[key] = None
        else:
            keys, placed = set(), set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == BASE_FIT:
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        keys.add(node.args[0].value)
                    else:
                        keys = None             # a computed base: any lane can be the one that runs
                        break
                if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and \
                        node.value.id == "LANES":
                    if isinstance(node.ctx, ast.Load) and isinstance(node.slice, ast.Constant) and \
                            isinstance(node.slice.value, str):
                        keys.add(node.slice.value)
                        placed.add(id(node.value))
                    elif not isinstance(node.ctx, ast.Load):
                        placed.add(id(node.value))      # a store or a delete: registration, nothing runs
                elif isinstance(node, ast.Compare):
                    for op, right in zip(node.ops, node.comparators):
                        if isinstance(op, (ast.In, ast.NotIn)) and isinstance(right, ast.Name) and \
                                right.id == "LANES":
                            placed.add(id(right))
            unplaced = keys is None or any(isinstance(node, ast.Name) and node.id == "LANES" and id(node) not in placed
                                           for node in ast.walk(tree))
            _LANE_SUBSCRIPT_CACHE[key] = None if unplaced else frozenset(keys)
    return _LANE_SUBSCRIPT_CACHE[key]


_BARE_CACHE = {}


def _bare_names(fn):
    """Every name one function's source uses BARE (`ast.Name`, a decorator, a
    default) that can refer to a module global, or None when the source cannot
    be read (then every name counts).

    A NAME BOUND IN THE FUNCTION IS NOT A GLOBAL (lane cov-audit-all,
    2026-12-01). The sequence-projected-lstm lane defines a local
    `def run(seq, h0, c0)` and calls it bare; `run` is also the harness's own
    entry point, so the lane was handed everything the harness's `run` names
    (the endpoint census credited it with 1,108 endpoints of every family).
    Python's scoping decides it: a name a function binds (a parameter, an
    assignment target, a nested def or class, an import, a loop, `with`,
    `except` or comprehension target) is local in that function unless
    declared `global`, so its bare uses there never reach a module global."""
    key = id(fn.__code__)
    if key not in _BARE_CACHE:
        import inspect
        import textwrap
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        except (OSError, TypeError, SyntaxError, IndentationError):
            _BARE_CACHE[key] = None
        else:
            _BARE_CACHE[key] = _global_bare_names(tree)
    return _BARE_CACHE[key]


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _scope_bound(scope):
    """The names a function or lambda binds locally (its parameters, and every
    binding in its body outside nested functions and classes), less the names
    it declares `global` or `nonlocal`."""
    args = scope.args
    bound = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
    bound |= {a.arg for a in (args.vararg, args.kwarg) if a is not None}
    declared = set()
    body = scope.body if isinstance(scope.body, list) else [scope.body]
    stack = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            # its decorators and defaults are evaluated here; its body is its own scope
            stack.extend(node.decorator_list)
            if not isinstance(node, ast.ClassDef):
                stack.extend(d for d in node.args.defaults + node.args.kw_defaults if d is not None)
            continue
        if isinstance(node, ast.Lambda):
            stack.extend(d for d in node.args.defaults + node.args.kw_defaults if d is not None)
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.alias):
            bound.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            declared.update(node.names)
        stack.extend(ast.iter_child_nodes(node))
    return bound - declared


def _global_bare_names(tree):
    """The bare loads in `tree` not bound by an enclosing function scope (see
    `_bare_names`)."""
    out = set()

    def visit(node, bound):
        if isinstance(node, _SCOPES):
            for d in getattr(node, "decorator_list", ()):
                visit(d, bound)
            for d in node.args.defaults + node.args.kw_defaults:
                if d is not None:
                    visit(d, bound)
            inner = bound | _scope_bound(node)
            for child in (node.body if isinstance(node.body, list) else [node.body]):
                visit(child, inner)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in bound:
            out.add(node.id)
        for child in ast.iter_child_nodes(node):
            visit(child, bound)

    visit(tree, frozenset())
    return out


_FOREIGN_CACHE = {}


def _attribute_roots(fn, module_globals):
    """(foreign, other) for one function's source: `foreign` is every
    attribute name that hangs on a chain rooted at a module-level name bound
    to a module OUTSIDE the package (`hashlib.sha256(raw).digest()` roots at
    hashlib; `np.frombuffer(b).astype` at numpy); `other` is every name used
    any other way (a bare name, an import, an attribute on a local, on a
    parameter, on a call's result, on the package itself)."""
    key = id(fn.__code__)
    if key in _FOREIGN_CACHE:
        return _FOREIGN_CACHE[key]
    import inspect
    import textwrap
    import types
    foreign, other = set(), set()
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, SyntaxError):
        _FOREIGN_CACHE[key] = (foreign, other)
        return foreign, other
    objects = _call_bound_locals(tree)
    rebound = _rebound_text_builtins(tree, module_globals)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if _builtin_text(node.value, rebound):
                # A METHOD OF A BUILTIN STRING (lane-loads-1, 2026-11-28):
                # `str(a.dtype).encode()`, `"|".join(parts).encode()`. See
                # `_builtin_text`.
                foreign.add(node.attr)
                continue
            root = node.value
            while isinstance(root, (ast.Attribute, ast.Call, ast.Subscript)):
                root = root.func if isinstance(root, ast.Call) else root.value
            bound = module_globals.get(root.id) if isinstance(root, ast.Name) else None
            if isinstance(bound, types.ModuleType) and \
                    not (bound.__name__ == "mojolearn" or bound.__name__.startswith("mojolearn.")):
                foreign.add(node.attr)
            elif isinstance(root, ast.Name) and root.id in objects and node.value is root:
                # AN ATTRIBUTE OF AN OBJECT A CALL RETURNED (2026-10-21):
                # `program = s.capture(...)`, `program.run(x)`. It names a
                # method or a field, never a module-level function of a
                # package file, and `run` matched `_verify_worker.run`, which
                # handed sequence-tape-program the verifier (`_verify_all.py`,
                # `_verify_par.py`). The class is reached by the call that made
                # the object. Only the first link of the chain, and only for a
                # local every binding of which is a call.
                foreign.add(node.attr)
            else:
                other.add(node.attr)
        elif isinstance(node, ast.Name):
            other.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                other.add(alias.asname or alias.name)
    _FOREIGN_CACHE[key] = (foreign, other)
    return foreign, other


#: Builtins whose result is always a `str` or a `bytes` object, whatever they are handed.
_TEXT_BUILTINS = frozenset({"str", "repr", "format", "ascii", "hex", "chr", "bytes", "bytearray"})
#: Methods of `str` and `bytes` whose result is again a `str` or a `bytes` object.
_TEXT_METHODS = frozenset({"join", "format", "strip", "lstrip", "rstrip", "lower", "upper", "replace",
                           "encode", "decode"})


def _rebound_text_builtins(tree, module_globals):
    """The names of `_TEXT_BUILTINS` one function's source (or the harness module) binds to something
    of its own: a parameter, an assignment, a loop or `with` target, an import. Such a name is not the
    builtin there, so `_builtin_text` does not trust a call of it."""
    bound = {n for n in _TEXT_BUILTINS if n in module_globals}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound |= set(node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return bound & _TEXT_BUILTINS


def _builtin_text(node, rebound=frozenset()):
    """Is the expression `node` a builtin `str` or `bytes` object BY ITS SYNTAX: a string or bytes
    literal, an f-string, a call of a text builtin the function does not rebind (`str(x)`,
    `repr(x)`), or a text method of one of those (`"|".join(parts)`, `str(x).strip()`).

    AN ATTRIBUTE OF A BUILTIN STRING IS NOT A PACKAGE NAME (lane-loads-1, 2026-11-28). The harness
    hashes with `m.update(str(a.dtype).encode())` (`_h`) and `"|".join(...).encode()`, which leaves
    `encode` in `co_names`; bindings/mojolearn/_verify_api.py defines a top-level `encode`, so 956 of
    1,022 lanes seeded that module, a seed is walked whole, and its `resolve` and `package` import
    `_verify_device` and the package: every one of those lanes was handed the tokenizer, the scalers
    and the metrics (tools/release_families.py derive: `_mojolearn_x_tokenizer` 956 lanes,
    `_mojolearn_x_prep` and `_mojolearn_metrics` 950), none of which a random forest lane runs.
    No lane calls `_verify_api.encode`. `str(x).encode` is `str.encode`: the receiver's type is
    fixed by the language, so the name cannot reach a function of a package file. The same rule as
    `digest` on a hashlib object (`_seed_names`) and a builtin called bare (`_builtin_only_names`).
    Only what the syntax proves: `token.encode()` on a local or a parameter, and
    `v.render_ranks().encode()` on a package object's result, still count as package names."""
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (str, bytes))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _builtin_text(node.left, rebound) and _builtin_text(node.right, rebound)
    if isinstance(node, ast.IfExp):
        return _builtin_text(node.body, rebound) and _builtin_text(node.orelse, rebound)
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name):
            return func.id in _TEXT_BUILTINS and func.id not in rebound
        if isinstance(func, ast.Attribute):
            return func.attr in _TEXT_METHODS and _builtin_text(func.value, rebound)
    return False


def _call_bound_locals(tree):
    """The local names one function binds ONLY to a call's result (`x =
    f(...)`, `with f(...) as x`): objects, never a module or the package. A
    name bound any other way anywhere in the function (a parameter, `x = ml`,
    `x = ml.ops`, a loop target, an import) is left out."""
    calls, other = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    (calls if isinstance(node.value, ast.Call) else other).add(target.id)
                else:
                    other |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            target = node.target
            if isinstance(target, ast.Name):
                other.add(target.id)
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            if isinstance(node.optional_vars, ast.Name) and isinstance(node.context_expr, ast.Call):
                calls.add(node.optional_vars.id)
            else:
                other |= {n.id for n in ast.walk(node.optional_vars) if isinstance(n, ast.Name)}
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            other |= {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            other |= {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
            other |= {a.arg for a in (args.vararg, args.kwarg) if a is not None}
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            other |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            other |= set(node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            other.add(node.name)
    return calls - other


def _seed_names(fn, module_globals):
    """The names of `_code_names` that can name a package symbol.

    A NAME ON A FOREIGN OBJECT IS NOT A PACKAGE NAME (2026-09-23). `co_names`
    holds `digest` for `hashlib.sha256(raw).digest()` in the harness's
    `_hashed_uniform`, and bindings/mojolearn/_verify_causal_lm.py defines a
    top-level `digest`, so 43 lanes with no language model in them (gbdt,
    byte-lm, kde, ols) seeded the causal LM verifier. While its imports of the
    `models/` subpackage did not resolve that cost one file; once they did
    (`_python_files` recursive) it cost each of them the mamba, transformer
    and training trees and the parallel pool, and the median file went from
    40 lanes to 49. A name is dropped only when EVERY use of it across the
    lane and its helpers is an attribute on a chain rooted at a module that
    is not mojolearn; one bare use, one use on a local, keeps it."""
    funcs = []
    names = _code_names(fn, module_globals, funcs=funcs)
    foreign, other = set(), set()
    for f in funcs:
        fo, ot = _attribute_roots(f, module_globals)
        foreign |= fo
        other |= ot
    return names - (foreign - other) - _builtin_only_names(names, funcs, module_globals)


def _builtin_only_names(names, funcs, module_globals):
    """The names of `names` that can only be Python builtins.

    A BUILTIN IS NOT A PACKAGE NAME (2026-10-26). The kmeans spec calls
    `max(...)`, and once bindings/mojolearn/adapters/max.py existed its module
    stem indexed `max` (`_python_symbols`), so every lane whose spec or
    helpers call the builtin `max` seeded the MAX adapter and through it the
    neural, forest and mamba trees: neural_inference.py selected 542 of 571
    lanes and ensemble/forest_inference.mojo 487. A name is dropped only when it is
    a builtin the harness module does not rebind, no visited function uses it
    as an attribute (`ml.adapters.max` keeps it), and every visited function's
    source was read (an unreadable one keeps every name)."""
    import builtins
    candidates = {n for n in names if hasattr(builtins, n) and n not in module_globals}
    if not candidates:
        return set()
    for f in funcs:
        attrs = _attribute_names(f)
        if attrs is None:
            return set()
        candidates -= attrs
    return candidates


_ATTR_CACHE = {}


def _attribute_names(fn):
    """Every attribute name one function's source uses, or None when the
    source cannot be read."""
    key = id(fn.__code__)
    if key not in _ATTR_CACHE:
        import inspect
        import textwrap
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        except (OSError, TypeError, SyntaxError, IndentationError):
            _ATTR_CACHE[key] = None
        else:
            _ATTR_CACHE[key] = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    return _ATTR_CACHE[key]


_PYTHON_FILES = None


def _python_files():
    """Every Python file of the package, SUBPACKAGES INCLUDED, excluding its
    test modules (a test cannot change a lane's bits).

    RECURSIVE SINCE 2026-09-23. This listed the top level of bindings/mojolearn
    only (`os.listdir`), so the whole `models/` subpackage was outside the
    corpus: `models/safetensors.py`, which every checkpoint-loading lane runs,
    was in no lane's map, and the 0.8.16 release check (the safetensors fix
    for Python 3.10 and 3.11) refused with UNATTRIBUTED PATH on the one file
    the release existed to ship. `bindings/mojolearn/tests/` stays out.

    MEMOIZED: `_python_imports` asks for this listing once per package file to
    tell a module name from a class name, and the walk behind it is the whole
    cost of that loop."""
    global _PYTHON_FILES
    if _PYTHON_FILES is not None:
        return _PYTHON_FILES
    out = []
    base = os.path.join(ROOT, PKG)
    ignored = _ignored_package_files()
    for dirpath, dirnames, filenames in os.walk(base):
        rel_dir = os.path.relpath(dirpath, base)
        dirnames[:] = sorted(d for d in dirnames if d not in ("tests", "__pycache__"))
        for name in sorted(filenames):
            if name.endswith(".py"):
                rel = os.path.join(PKG, name) if rel_dir == "." else os.path.join(PKG, rel_dir, name)
                if rel not in ignored:
                    out.append(rel)
    _PYTHON_FILES = sorted(out)
    return _PYTHON_FILES


def _ignored_package_files():
    """The git-IGNORED files under the package: generated copies a release or
    wheel build stages there (`_identity_break.py` and `_identity_lane_*.py`,
    copies of the harness, bindings/.gitignore:51-52). No diff can name them and
    no checkout has them, yet the walk above read them as package modules: in
    a checkout that had built a wheel, the harness copy imports `_buffer` and
    names every helper and estimator, so a helper added to `_buffer.py` or a
    changed `qr` selected all 507 lanes (2026-10-10, the main suite run, red
    there and green in a clean worktree). A new, not yet committed module is
    untracked but NOT ignored and stays in."""
    try:
        res = subprocess.run(["git", "-C", ROOT, "ls-files", "--others", "--ignored",
                              "--exclude-standard", "--", PKG],
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return set()
    return {os.path.normpath(p) for p in res.stdout.split("\n") if p}


def _module_paths(dotted, listing):
    """The package files a dotted path UNDER bindings/mojolearn names: the leaf
    module or the subpackage's `__init__.py`, plus the `__init__.py` of every
    subpackage on the way (Python executes each of them when the leaf is
    imported). Empty when nothing in the listing matches. `dotted` is
    relative to the package root: "models.safetensors", "models", "" (the
    package itself resolves to nothing here; `__init__.py` is a registry)."""
    parts = [p for p in dotted.split(".") if p]
    out = set()
    if not parts:
        return out
    for k in range(1, len(parts)):
        init = os.path.join(PKG, *parts[:k], "__init__.py")
        if init in listing:
            out.add(init)
    leaf = os.path.join(PKG, *parts) + ".py"
    init = os.path.join(PKG, *parts, "__init__.py")
    found = {c for c in (leaf, init) if c in listing}
    if not found:
        return set()                        # a name, not a module: no edge from the dotted part
    return out | found


_REGISTRIES = None


def _reexport_registries():
    """The subpackage `__init__.py` files that are REGISTRIES of their
    package: every top-level statement is a docstring, a relative import or a
    dunder assignment (`__all__`). Such a file binds every public name of its
    package from the module that defines it and computes nothing itself, the
    same shape as the package's own `__init__.py`, which `enumerator_files`
    already treats as a sink. Derived from content, recomputed per run.

    WHY A SINK. `from .models import CausalLM` executes models/__init__.py,
    which imports every module of models/: config, safetensors, causal_lm,
    parallel_causal_lm, tokenizer. Following it wholesale handed every lane
    that touches ONE of those the whole tokenizer tree and the parallel pool
    (measured 2026-09-23: the median file went from 40 lanes to 49). The
    registry is included in the closure, so a change to it selects the lanes
    that import through it, and a NAME imported from it is resolved to the
    module the registry binds it from (`_rebindings`), which is the edge the
    interpreter takes for that name."""
    global _REGISTRIES
    if _REGISTRIES is None:
        out = set()
        for rel in _python_files():
            if os.path.basename(rel) != "__init__.py" or os.path.dirname(rel) == PKG:
                continue
            tree = _parse(rel)
            if tree is None:
                continue
            ok = True
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.level:
                    continue
                if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) \
                        and isinstance(node.value.value, str):
                    continue
                if isinstance(node, ast.Assign) and all(
                        isinstance(t, ast.Name) and t.id.startswith("__") for t in node.targets):
                    continue
                ok = False
                break
            if ok:
                out.add(rel)
        _REGISTRIES = out
    return _REGISTRIES


@_by_path
def _rebindings(init):
    """name -> the package files a registry `__init__.py` binds that name
    from: `from .causal_lm import CausalLM` in models/__init__.py binds
    `CausalLM` from models/causal_lm.py."""
    out = {}
    listing = set(_python_files())
    tree = _parse(init)
    for node in (tree.body if tree is not None else ()):
        if not (isinstance(node, ast.ImportFrom) and node.level):
            continue
        for alias in node.names:
            if alias.name == "*":
                continue
            one = ast.ImportFrom(module=node.module, names=[alias], level=node.level)
            files = _resolve_python_import(init, one, listing) - {init}
            if files:
                out.setdefault(alias.name, set()).update(files)
    return out


def _import_dotted(rel, node):
    """The package-relative dotted module an ImportFrom of `rel` names ("" for
    the package itself), or None when it names something outside the package."""
    if node.level:
        base = os.path.dirname(rel)
        for _ in range(node.level - 1):
            base = os.path.dirname(base)
        if not (base == PKG or base.startswith(PKG + os.sep)):
            return None                     # a relative import that leaves the package
        prefix = os.path.relpath(base, PKG).replace(os.sep, ".")
        prefix = "" if prefix == "." else prefix
        module = node.module or ""
    elif node.module == "mojolearn" or (node.module or "").startswith("mojolearn."):
        prefix = ""
        module = node.module[len("mojolearn"):].lstrip(".")
    else:
        return None
    return ".".join(p for p in (prefix, module) if p)


def _verification_door_imports(rel, tree):
    """ids of the import nodes of `rel` that are VERIFICATION_DOORS edges (never a lane edge)."""
    doors = VERIFICATION_DOORS.get(rel)
    if not doors or tree is None:
        return frozenset()
    found = set()
    for top in tree.body:
        scopes = [("", top)] if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)) else []
        if isinstance(top, ast.ClassDef):
            scopes = [(top.name, n) for n in top.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        for owner, fn in scopes:
            allowed = doors.get((owner, fn.name))
            if not allowed:
                continue
            for sub in ast.walk(fn):
                if not isinstance(sub, ast.ImportFrom):
                    continue
                dotted = _import_dotted(rel, sub)
                if dotted is None:
                    continue
                # `from ._verify_check import check` names the module; `from . import _verify_extended`
                # names the package and the module as an imported name: every name must be allowed.
                named = {".".join(p for p in (dotted, a.name) if p) for a in sub.names}
                if dotted in allowed or (named and named <= set(allowed)):
                    found.add(id(sub))
    return frozenset(found)


@_by_path
def _import_edges(rel):
    """file -> the NAMES `rel` imports from it, or None for the whole module,
    over the whole file (`_region_import_edges` with `wanted` None).

    THE SYMBOL-LEVEL IMPORT GRAPH (2026-09-23). `_hierarchy_impl.py` writes
    `from .linear_model import _check_saved_by, _restore_mode, _saved_mode`:
    three save-format helpers. Reading that edge as "the agglomerative lane
    runs linear_model.py" made the lane a caller of `qn_fit`, and
    glm/host/qn_oracle.mojo selected 187 lanes. What a lane asks of a binding
    through a door it imported BY NAME is what those names do (`_region_nodes`).
    `from . import x`, `import mojolearn.x` and `from .x import *` are the
    whole module (None)."""
    return _region_import_edges(rel, None)


_REGION_EDGES = {}
_CACHES.append(_REGION_EDGES)


@_by_path
def _module_has_dynamic_members(rel):
    tree = _parse(rel)
    if tree is None:
        return True
    # A module can supply undeclared names or replace its own module object.
    # Such files cannot be reduced to ordinary declared members safely.
    return any((isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__getattr__")
               or (isinstance(n, ast.Name) and n.id == "__getattr__")
               or (isinstance(n, ast.Constant) and n.value == "__getattr__")
               or (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id in ("globals", "locals", "vars", "eval", "exec"))
               or (isinstance(n, ast.Attribute) and n.attr == "modules")
               or (isinstance(n, ast.Attribute) and n.attr == "__class__" and isinstance(n.ctx, ast.Store))
               for n in ast.walk(tree))


_TOP_INDEX = {}
_CACHES.append(_TOP_INDEX)


def _top_index(top):
    """(child -> parent, str constants, Name nodes by id, the calls of eval,
    exec, globals, locals and vars) of one statement, in walk order."""
    hit = _TOP_INDEX.get(top)
    if hit is None:
        parents, constants, names, calls = {}, set(), {}, []
        for node in ast.walk(top):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                constants.add(node.value)
            elif isinstance(node, ast.Name):
                names.setdefault(node.id, []).append(node)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                  and node.func.id in ("eval", "exec", "globals", "locals", "vars")):
                calls.append(node)
        hit = _TOP_INDEX[top] = (parents, constants, names, calls)
    return hit


def _module_region_members(local, nodes, wanted):
    """Members a module object supplies, or None when the object escapes.

    Importing a module to read ``bridge.connect`` does not execute all its
    other functions. Keep its import-time statements and the named members;
    passing/re-exporting the object or observing its namespace stays broad.
    This is deliberately syntactic: no assumption about a connector's name
    or behavior is needed to select the member that Python actually reads.
    """
    if wanted is not None and local in wanted:
        return None
    members = set()
    for top in nodes:
        if isinstance(top, (ast.Import, ast.ImportFrom)):
            continue
        # One walk per statement, indexed (`_top_index`): this ran a full
        # walk and parent map per statement for every imported module name.
        parents, constants, names, calls = _top_index(top)
        if local in constants:
            return None  # a reflected reference or an explicit re-export
        for node in names.get(local, []) + calls:
            if isinstance(node, ast.Name):
                parent = parents.get(node)
                if (isinstance(node.ctx, ast.Load) and isinstance(parent, ast.Attribute)
                        and parent.value is node and isinstance(parent.ctx, ast.Load)):
                    if parent.attr in ("__dict__", "__getattribute__", "__getattr__"):
                        return None
                    members.add(parent.attr)
                else:
                    return None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in ("eval", "exec"):
                    return None
                if node.func.id not in ("globals", "locals", "vars"):
                    continue
                parent = parents.get(node)
                key = None
                if isinstance(parent, ast.Subscript) and isinstance(parent.slice, ast.Constant):
                    key = parent.slice.value
                elif isinstance(parent, ast.Attribute) and parent.attr == "get":
                    consumer = parents.get(parent)
                    if (isinstance(consumer, ast.Call) and consumer.func is parent and consumer.args
                            and isinstance(consumer.args[0], ast.Constant)):
                        key = consumer.args[0].value
                if not isinstance(key, str) or key == local:
                    return None
    return members


def _region_import_edges(rel, wanted, narrow_unused=True):
    """`_import_edges` over the REGION of `rel` a lane runs (`_region_nodes`):
    the module-level imports always, a function-local import only when its
    def or class is in the region.

    A FUNCTION-LOCAL IMPORT RUNS WHEN ITS FUNCTION DOES (2026-10-15). The
    LogisticRegression weight helper in linear_model.py imports
    `_trees_x_bind` from `_expansion_trees.py` inside its body (e9608596a).
    Read over the whole file, that edge reached `_expansion_trees.py` for
    every lane that imports linear_model.py for a save-format helper, through
    it `randomforest.py`, whose extender `_expansion_trees.py` then ran whole:
    492 of 517 lanes were declared for the estimators host binding and the
    narrow answers (glm/host/qn_oracle.mojo, ensemble/forest_host_predict.mojo)
    selected nearly every lane. A def outside the region does not run for the
    lane, so neither does the import inside it."""
    key = (rel, None if wanted is None else frozenset(wanted), narrow_unused)
    if key in _REGION_EDGES:
        return _REGION_EDGES[key]
    out = _REGION_EDGES[key] = {}

    def merge(files, names):
        for f in files:
            if f == rel:
                continue
            if names is None or (f in out and out[f] is None):
                out[f] = None
            else:
                out.setdefault(f, set()).update(names)

    if _parse(rel) is None:
        return out
    listing = set(_python_files())
    region = _region_nodes(rel, wanted)

    def module_members(files, local):
        if any(_module_has_dynamic_members(file) for file in files):
            return None
        return _module_region_members(local, region, wanted)
    # A NAME A MODULE-LEVEL IMPORT BINDS IS ASKED FOR ONLY WHEN THE REGION
    # USES IT (2026-10-15). The import statement runs, so the module is still
    # reached, but `_expansion_trees.py` imports RandomForestClassifier and the
    # ExtraTrees classes at module level for its own estimators; reached for
    # `_trees_x_bind` (a one-line binding accessor), those classes entered the
    # region of randomforest.py and extratrees.py and every linear lane became
    # a caller of rf_classifier_fit. A name is used when the region names it
    # (a Name, an attribute, an identifier-shaped string) outside the import
    # statements, or when the lane asked this file for it (a re-export).
    used = None
    if wanted is not None and narrow_unused:
        used = set(wanted)
        for top in region:
            if isinstance(top, (ast.Import, ast.ImportFrom)):
                continue
            for sub in ast.walk(top):
                if isinstance(sub, ast.Name):
                    used.add(sub.id)
                elif isinstance(sub, ast.Attribute):
                    used.add(sub.attr)
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value.isidentifier():
                    used.add(sub.value)
    module_level = {id(top) for top in region if isinstance(top, ast.ImportFrom)}
    doors = _verification_door_imports(rel, _parse(rel))
    # HUB PART LOAD (`_hub_part_table`): the names asked of this door (all of them when it is reached whole)
    # and the names its own region evaluates, each charged to its module, for that name.
    hub_loads = {id(call): table for call, table in _hub_part_loads(rel)}
    if hub_loads:
        evaluated = {sub.id for top in region if not isinstance(top, (ast.Import, ast.ImportFrom))
                     for sub in ast.walk(top) if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)}
    for node in (sub for top in region for sub in ast.walk(top)):
        if id(node) in doors:
            continue
        if id(node) in hub_loads:
            parts = {}
            for name, dotted in hub_loads[id(node)].items():
                if wanted is None or name in wanted or name in evaluated:
                    parts.setdefault(dotted, set()).add(name)
            for dotted, names in parts.items():
                merge(_module_paths(dotted, listing), names)
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("mojolearn."):
                    files = _module_paths(alias.name[len("mojolearn."):], listing)
                    names = module_members(files, alias.asname) if alias.asname else None
                    merge(files, names)
        elif isinstance(node, ast.ImportFrom):
            dotted = _import_dotted(rel, node)
            if dotted is None:
                continue
            mod_files = _module_paths(dotted, listing) if node.module else set()
            registry = os.path.join(PKG, *dotted.split("."), "__init__.py") if dotted else None
            for alias in node.names:
                if alias.name == "*":
                    merge(mod_files, None)
                    continue
                sub = _module_paths(".".join(p for p in (dotted, alias.name) if p), listing)
                if sub:
                    merge(sub, module_members(sub, alias.asname or alias.name))
                    continue
                if used is not None and id(node) in module_level \
                        and (alias.asname or alias.name) not in used:
                    merge(mod_files, set())      # the module runs; the name is unused
                    continue
                merge(mod_files, {alias.name})
                if registry in _reexport_registries() and registry != rel:
                    merge(_rebindings(registry).get(alias.name, set()), {alias.name})
        elif isinstance(node, ast.Call):
            dotted = _dynamic_import_dotted(rel, node)
            if dotted:
                merge(_module_paths(dotted, listing), None)
    # A FAMILY DEPENDENCY (`_family_dependency_paths`): importing `rel` imports these, whatever region is asked.
    merge(_family_dependency_paths(rel, listing), None)
    return out


#: The package's cross-family join table (bindings/mojolearn/_families.py `DEPENDS`).
FAMILIES_FILE = os.path.join(PKG, "_families.py")
_DEPENDS_TABLE = {}
_CACHES.append(_DEPENDS_TABLE)


def _family_dependency_paths(rel, listing):
    """The package files a top-level package module's import makes the
    package import too, read from `_families.DEPENDS`; empty for any other file.

    A FAMILY DEPENDENCY IS AN IMPORT OF THE KEY MODULE (lane hub-reach-1,
    2026-11-28). `DEPENDS` maps a module to the modules that write what its
    native boundary reads: when the key module is loaded, the package's
    connection pass imports each value (`_families._import_dependencies`,
    `importlib.import_module(_PKG + "." + need)`, a name this walk cannot
    resolve). Nothing else named those edges: `_expansion_linear` loads model
    selection at run time, and the map charged model selection to the linear
    lanes only because `import mojolearn` reached model selection through
    `_arena_io` (`package_import_time_closure`). When that path was cut the
    linear lanes would have lost it. Read here, the join is charged to the
    lanes that import the key module, as the whole of each value module
    (`importlib.import_module` runs its top level, and what that names).
    The table must be a literal dict of string tuples; one that is not read
    adds nothing, which is what the walk did before this rule."""
    if "table" not in _DEPENDS_TABLE:
        tree = _parse(FAMILIES_FILE)
        value = None if tree is None else _assigned_literal(tree, "DEPENDS")[0]
        ok = type(value) is dict and all(type(key) is str and type(needs) is tuple
                                         and all(type(need) is str for need in needs)
                                         for key, needs in value.items())
        _DEPENDS_TABLE["table"] = value if ok else None
    table = _DEPENDS_TABLE["table"]
    if not table or os.path.dirname(rel) != PKG or not rel.endswith(".py"):
        return set()
    out = set()
    for need in table.get(os.path.basename(rel)[:-3], ()):
        out |= _module_paths(need, listing)
    out.discard(rel)
    return out


def _package_expr(node):
    """True for an expression that is this module's package name: `__package__`, or
    `__name__.rpartition(".")[0]` (a module's package; an `__init__.py` is handled by the caller)."""
    if isinstance(node, ast.Name) and node.id == "__package__":
        return "package"
    if (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value == 0
            and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "rpartition" and isinstance(node.value.func.value, ast.Name)
            and node.value.func.value.id == "__name__"
            and [getattr(a, "value", None) for a in node.value.args] == ["."]):
        return "name-parent"
    return None


def _dynamic_import_dotted(rel, call):
    """The package-relative dotted module an `importlib.import_module(...)` call of `rel` loads, when
    its argument names it without a runtime value: `"mojolearn.x"`, or the package plus a literal
    suffix (`__package__ + ".x"`, `__name__.rpartition(".")[0] + ".models.causal_lm"`). None
    otherwise (a name built from a variable is not resolved here).

    A MODULE `__getattr__` THAT IMPORTS (lane lazy-import-fix, 76de1ab11d, 2026-11-12):
    `_native_neural_bridge.__getattr__` runs `importlib.import_module(<package> + ".models.causal_lm")`
    at the first read of RUNTIME/CONTEXT, which every Mamba and Transformer block call makes; that
    module imports `neural_inference`. Without this edge the mamba lanes left the map of
    neural_inference.py."""
    func = call.func
    if not ((isinstance(func, ast.Attribute) and func.attr == "import_module")
            or (isinstance(func, ast.Name) and func.id == "import_module")) or not call.args:
        return None
    arg = call.args[0]
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        if arg.value == "mojolearn" or arg.value.startswith("mojolearn."):
            return arg.value[len("mojolearn"):].lstrip(".") or None
        return None
    if not (isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Add)
            and isinstance(arg.right, ast.Constant) and isinstance(arg.right.value, str)
            and arg.right.value.startswith(".") and len(arg.right.value) > 1):
        return None
    kind = _package_expr(arg.left)
    if kind is None:
        return None
    base = os.path.dirname(rel)
    if kind == "name-parent" and os.path.basename(rel) == "__init__.py":
        base = os.path.dirname(base)
    if not (base == PKG or base.startswith(PKG + os.sep)):
        return None
    prefix = os.path.relpath(base, PKG).replace(os.sep, ".")
    prefix = "" if prefix == "." else prefix
    return ".".join(p for p in (prefix, arg.right.value[1:]) if p)


HUB_PART_HELPER = "_hub_parts"   # bindings/mojolearn/_hub_parts.py
HUB_PART_LOAD = "load"


def _hub_part_table(rel, call):
    """{name: package-relative dotted module} of ONE hub part load call of `rel`, else None.

    HUB PART LOAD (lane py-algo-a2, 2026-11-28). A family door that holds the public names of classes defined
    one module per algorithm writes, at its top level, `_hub_parts.load(__name__, {"Name": "_module", ...})`
    with the table as a literal of string constants (bindings/mojolearn/_hub_parts.py). The call imports every
    listed module and binds each name in the door. The rule, read here and nowhere else:
      * a name a lane asks of the door, or that the door's own region evaluates, is charged to the module the
        table maps it to, for that name (`_region_import_edges`);
      * a listed module none of whose names the lane uses is not charged to the lane: its import runs only
        definitions and the allow-listed registrations of its own classes, which `tools/release_families.py
        check` (`hub_part_problems`) enforces on every listed module, so a change to it changes nothing the
        lane computes with;
      * the whole-file walk (`_python_imports`) and the edit narrowing (`_uses_of`) see every listed module,
        as an import of those names.
    Anything else (a table that is not a literal of strings, a call not at the top level, another helper)
    is not this rule and is not resolved: it stays what it was, an edge the selector does not follow, which
    `hub_part_problems` refuses for a package module."""
    func = call.func
    if not (isinstance(func, ast.Attribute) and func.attr == HUB_PART_LOAD
            and isinstance(func.value, ast.Name) and func.value.id == HUB_PART_HELPER):
        return None
    if len(call.args) != 2 or call.keywords or not isinstance(call.args[1], ast.Dict):
        return None
    if not (isinstance(call.args[0], ast.Name) and call.args[0].id == "__name__"):
        return None
    table = call.args[1]
    out = {}
    base = os.path.dirname(rel)
    if not (base == PKG or base.startswith(PKG + os.sep)):
        return None
    prefix = os.path.relpath(base, PKG).replace(os.sep, ".")
    prefix = "" if prefix == "." else prefix
    for key, value in zip(table.keys, table.values):
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)
                and isinstance(value, ast.Constant) and isinstance(value.value, str)
                and value.value.isidentifier()):
            return None
        out[key.value] = ".".join(p for p in (prefix, value.value) if p)
    return out


@_by_path
def _hub_part_loads(rel):
    """[(the load call, its table)] of the top-level hub part loads of `rel` (`_hub_part_table`)."""
    tree = _parse(rel)
    out = []
    for top in (tree.body if tree is not None else ()):
        if isinstance(top, ast.Expr) and isinstance(top.value, ast.Call):
            table = _hub_part_table(rel, top.value)
            if table is not None:
                out.append((top.value, table))
    return out


_REGIONS = {}
_CACHES.append(_REGIONS)


def _region_nodes(rel, wanted):
    """The top-level statements of `rel` that run for a lane which imported
    `wanted` names from it: every module-level statement that is not a def or
    a class (they run at import), the defs and classes named, and the
    file-local defs and classes those name, transitively. `wanted` None is
    the whole file (a seed, a module imported whole, a subclass)."""
    key = (rel, None if wanted is None else frozenset(wanted))
    if key in _REGIONS:
        return _REGIONS[key]
    tree = _parse(rel)
    if tree is None:
        _REGIONS[key] = []
        return []
    if wanted is None:
        _REGIONS[key] = list(tree.body)
        return _REGIONS[key]
    index = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    defs = {id(n) for n in index.values()}
    nodes = [n for n in tree.body if id(n) not in defs]
    seen, stack = set(), [n for n in wanted if n in index]
    # Top-level initializers execute even for an empty selected-name set.
    # A registry may also retain a local callback and expose it as a member;
    # its function body remains a dependency of the module's import region.
    stack.extend(sub.id for top in nodes for sub in ast.walk(top)
                 if isinstance(sub, ast.Name) and sub.id in index
                 and not isinstance(index[sub.id], ast.ClassDef))
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        node = index[name]
        nodes.append(node)
        for sub in ast.walk(node):
            # FILE-LOCAL FUNCTIONS FOLLOW; CLASSES DO NOT. A helper that
            # names a class (`isinstance(est, LinearRegression)`, or builds
            # one) does not call its methods, and it is the methods that hold
            # a class's `_bind` and its export calls. `cluster.py` imports
            # `_check_saved_by` from linear_model.py; following it into the
            # GLM classes made the kmeans lane a caller of `qn_fit`. A class
            # enters a region when it is imported by name, or the file whole.
            if isinstance(sub, ast.Name) and sub.id in index and sub.id not in seen \
                    and not isinstance(index[sub.id], ast.ClassDef):
                stack.append(sub.id)
    _REGIONS[key] = nodes
    return nodes


_STATEMENT_NAMES = {}
_CACHES.append(_STATEMENT_NAMES)


def _statement_names(top):
    """(attribute names and identifier-shaped string constants, loaded names,
    every Name id) of one parsed statement, walked once (the statement is held
    with its entry, so its id cannot be reused while cached)."""
    hit = _STATEMENT_NAMES.get(id(top))
    if hit is None or hit[0] is not top:
        called, loaded, ids = set(), set(), set()
        for sub in ast.walk(top):
            if isinstance(sub, ast.Attribute):
                called.add(sub.attr)
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value.isidentifier():
                called.add(sub.value)
            elif isinstance(sub, ast.Name):
                ids.add(sub.id)
                if isinstance(sub.ctx, ast.Load):
                    loaded.add(sub.id)
        hit = _STATEMENT_NAMES[id(top)] = (top, frozenset(called), frozenset(loaded), frozenset(ids))
    return hit[1:]


def _names_in_nodes(nodes):
    """Attribute names and identifier-shaped string constants in `nodes`
    (`_file_called_names` over a region)."""
    out = set()
    for node in nodes:
        out |= _statement_names(node)[0]
    return out


_DEFERRED_FACTORY_CACHE = {}
_NATIVE_REFERENCE_CACHE = {}
_CACHES.extend((_DEFERRED_FACTORY_CACHE, _NATIVE_REFERENCE_CACHE))


def _deferred_factory_calls(rel, nodes, wanted):
    key = rel, tuple(id(node) for node in nodes), None if wanted is None else frozenset(wanted)
    if key not in _DEFERRED_FACTORY_CACHE:
        _DEFERRED_FACTORY_CACHE[key] = _deferred_factory_calls_uncached(rel, nodes, wanted)
    return _DEFERRED_FACTORY_CACHE[key]


_DEFERRED_TOP = {}
_CACHES.append(_DEFERRED_TOP)


def _deferred_top_facts(rel, top):
    """What `_deferred_factory_calls_uncached` reads from one top-level
    statement, independent of the region's wanted names, computed once per
    parsed statement (2026-10-24: the same statements were re-walked for every
    lane's region). The statement is held with its entry, so its id cannot be
    reused while cached; the resolver is keyed by the `_parse` it was built on."""
    key = (rel, id(top), id(_parse))
    hit = _DEFERRED_TOP.get(key)
    if hit is not None and hit[0] is top and hit[1] is _parse:
        return hit[2]
    from import_metadata_effects import Source
    source = Source(_parse, lambda *args: False)

    def resolved(func):
        target = source.target(rel, func)
        if target and isinstance(target[1], ast.FunctionDef):
            return (target[0], target[1].name)
        return None

    parents = {child: parent for parent in ast.walk(top) for child in ast.iter_child_nodes(parent)}
    needed = set()
    if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        needed.update(n.id for n in ast.walk(top) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))
        needed.update(n.value for n in ast.walk(top) if isinstance(n, ast.Constant)
                      and isinstance(n.value, str) and n.value.isidentifier())
    elif isinstance(top, ast.Assign):
        # A native pointer passed to any setup call could run there,
        # even if that call's result is unused.
        for call in (n for n in ast.walk(top.value) if isinstance(n, ast.Call)):
            for arg in call.args + [kw.value for kw in call.keywords]:
                needed.update(n.id for n in ast.walk(arg) if isinstance(n, ast.Name))
    elif not isinstance(top, (ast.Import, ast.ImportFrom)):
        needed.update(n.id for n in ast.walk(top) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))
    opaque = False
    for call in (n for n in ast.walk(top) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)):
        parent = parents.get(call)
        literal_lookup = (isinstance(parent, ast.Subscript) and isinstance(parent.slice, ast.Constant)
                          and isinstance(parent.slice.value, str))
        if isinstance(parent, ast.Attribute) and parent.attr == "get":
            consumer = parents.get(parent)
            literal_lookup = (isinstance(consumer, ast.Call) and consumer.func is parent and consumer.args
                              and isinstance(consumer.args[0], ast.Constant) and isinstance(consumer.args[0].value, str))
        if (call.func.id in ("globals", "locals", "vars") and not literal_lookup
                or call.func.id in ("eval", "exec")) or (
                call.func.id == "getattr" and len(call.args) >= 2 and not isinstance(call.args[1], ast.Constant)):
            opaque = True
    facts = dict(needed=frozenset(needed), opaque=opaque, assign=isinstance(top, ast.Assign),
                 calls=tuple((id(n), resolved(n.func)) for n in ast.walk(top) if isinstance(n, ast.Call)))
    if facts["assign"]:
        facts["targets"] = frozenset(n.id for t in top.targets for n in ast.walk(t) if isinstance(n, ast.Name))
        facts["values"] = frozenset(n.id for n in ast.walk(top.value) if isinstance(n, ast.Name))
        facts["value_call"] = id(top.value) if isinstance(top.value, ast.Call) else None
        facts["value_target"] = resolved(top.value.func) if isinstance(top.value, ast.Call) else None
    _DEFERRED_TOP[key] = (top, _parse, facts)
    return facts


def _deferred_factory_calls_uncached(rel, nodes, wanted):
    """Factories whose module assignment result this region never consumes.

    This is only a candidate set. `_native_references_only` must separately
    prove the factory stores native pointers without executing or leaking
    them to an unknown consumer. Unknown statements keep the old broad map.
    """
    needed = set(wanted or ())
    facts = [_deferred_top_facts(rel, top) for top in nodes]
    assignments = [f for f in facts if f["assign"]]
    opaque_namespace = False
    for f in facts:
        needed |= f["needed"]
        opaque_namespace = opaque_namespace or f["opaque"]
    if opaque_namespace:
        for f in assignments:
            needed |= f["targets"]
    changed = True
    while changed:
        before = len(needed)
        for f in assignments:
            if f["targets"] & needed:
                needed |= f["values"]
        changed = len(needed) != before
    out, deferred_calls = set(), set()
    for f in assignments:
        if f["targets"] & needed or f["value_call"] is None:
            continue
        if f["value_target"] is not None:
            out.add(f["value_target"])
            deferred_calls.add(f["value_call"])
    live = set()
    for f in facts:
        for call_id, target in f["calls"]:
            if call_id not in deferred_calls and target is not None:
                live.add(target)
    return out, live


def _native_references_only(rel, function, exports):
    key = rel, id(function), frozenset(exports)
    if key not in _NATIVE_REFERENCE_CACHE:
        _NATIVE_REFERENCE_CACHE[key] = _native_references_only_uncached(rel, function, exports)
    return _NATIVE_REFERENCE_CACHE[key]


def _native_references_only_uncached(rel, function, exports):
    """Prove this factory only retains its native export references.

    A pointer call, an escape to an unknown consumer, a store on an unknown
    object, or a global store refuses the proof. Helpers still keep their
    own import/call edges. Names and comments never confer an exemption.
    """
    if (function.decorator_list or function.args.defaults or any(function.args.kw_defaults)
            or function.args.vararg or function.args.kwarg
            or any(isinstance(n, (ast.Global, ast.Nonlocal, ast.AnnAssign, ast.AugAssign,
                                  ast.NamedExpr, ast.comprehension, ast.Match, ast.With,
                                  ast.AsyncWith, ast.Lambda)) for n in ast.walk(function))):
        return False
    from import_metadata_effects import Source
    source = Source(_parse, lambda *args: False)
    tainted = set()
    parameters = {p.arg for p in function.args.posonlyargs + function.args.args + function.args.kwonlyargs}
    parameters.update(n.name for n in ast.walk(function) if isinstance(n, ast.ExceptHandler) and n.name)
    tree = _parse(rel)
    constants = [] if tree is None else [n for n in tree.body if isinstance(n, ast.Assign)]

    def carries(node):
        return any(isinstance(n, ast.Name) and n.id in tainted
                   or isinstance(n, ast.Attribute) and n.attr in exports
                   or isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in exports
                   for n in ast.walk(node))

    def fresh_dict(where, node, body, seen=frozenset()):
        if isinstance(node, ast.Dict):
            return True
        if isinstance(node, ast.Name):
            key = where, node.id, id(body)
            if key in seen:
                return False
            assigned = [n.value for n in body if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == node.id for t in n.targets)]
            # Only an unconditionally assigned local can establish ownership.
            # A helper returning a module registry merely proves dict shape.
            if len(assigned) != 1:
                return False
            for stmt in body:
                for part in ast.walk(stmt):
                    if isinstance(part, ast.Call) and isinstance(part.func, ast.Name) and part.func.id in (
                            "globals", "locals", "vars", "eval", "exec"):
                        return False
                    if isinstance(part, (ast.Global, ast.Nonlocal)) and node.id in part.names:
                        return False
                    if isinstance(part, ast.Call) and any(isinstance(n, ast.Name) and n.id == node.id
                            for arg in part.args + [kw.value for kw in part.keywords] for n in ast.walk(arg)):
                        return False
                    if isinstance(part, ast.Assign) and any(isinstance(n, ast.Name) and n.id == node.id
                            for n in ast.walk(part.value)):
                        return False
            return fresh_dict(where, assigned[0], body, seen | {key})
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and (body is function.body and node.func.id in parameters
                    or any(isinstance(n, ast.ExceptHandler) and n.name == node.func.id
                           for stmt in body for n in ast.walk(stmt))):
                return False
            target = source.target(where, node.func, body)
            if target and isinstance(target[1], ast.FunctionDef):
                fn = target[1]
                key = target[0], fn.name, id(fn)
                if (key in seen or fn.decorator_list or node.args or node.keywords
                        or fn.args.posonlyargs or fn.args.args or fn.args.kwonlyargs
                        or fn.args.vararg or fn.args.kwarg):
                    return False
                returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
                return bool(returns) and all(fresh_dict(target[0], n.value, fn.body, seen | {key}) for n in returns)
        return False

    def plain_dict(node):
        if isinstance(node, ast.Name):
            assigned = [n.value for n in ast.walk(function) if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == node.id for t in n.targets)]
            loop_bound = any(isinstance(n, ast.For) and any(isinstance(t, ast.Name) and t.id == node.id
                             for t in ast.walk(n.target)) for n in ast.walk(function))
            if assigned and not loop_bound:
                return all(fresh_dict(rel, value, function.body) for value in assigned)
        return False

    def stored_names(target):
        if isinstance(target, ast.Subscript):
            return {n.id for n in ast.walk(target.value) if isinstance(n, ast.Name)}
        return {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}

    statements = list(ast.walk(function))
    changed = True
    while changed:
        before = len(tainted)
        for node in constants + statements:
            if isinstance(node, ast.Assign) and carries(node.value):
                for target in node.targets:
                    tainted.update(stored_names(target))
            elif isinstance(node, ast.For) and carries(node.iter):
                tainted.update(n.id for n in ast.walk(node.target) if isinstance(n, ast.Name))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update":
                if any(carries(arg) for arg in node.args + [kw.value for kw in node.keywords]):
                    tainted.update(n.id for n in ast.walk(node.func.value) if isinstance(n, ast.Name))
        changed = len(tainted) != before
    if not tainted:
        return False
    for node in statements:
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in parameters:
                return False
            builtin = (isinstance(node.func, ast.Name) and node.func.id not in parameters
                       and source.lookup(rel, node.func.id, function.body) is None)
            dictionary_method = (isinstance(node.func, ast.Attribute)
                                 and node.func.attr in ("update", "get", "items", "keys", "values")
                                 and plain_dict(node.func.value))
            target = source.target(rel, node.func, function.body)
            if not (dictionary_method or target and isinstance(target[1], ast.FunctionDef)
                    or builtin and node.func.id in ("getattr", "isinstance", "type", "id", "str", "dict", "tuple", "list",
                                                    "TypeError", "ValueError", "RuntimeError", "ImportError")):
                return False
            if carries(node.func):
                # A dict method reads/copies entries; it never invokes them.
                if not dictionary_method:
                    return False
            if any(carries(arg) for arg in node.args + [kw.value for kw in node.keywords]):
                if builtin and node.func.id == "isinstance":
                    if len(node.args) == 2 and source.target(rel, node.args[1], function.body) == ("types", "BuiltinFunctionType"):
                        continue
                    return False
                if builtin and node.func.id == "type" and len(node.args) != 1:
                    return False
                if builtin and node.func.id in ("getattr", "type", "id",
                                                "TypeError", "ValueError", "RuntimeError", "ImportError"):
                    continue
                if isinstance(node.func, ast.Attribute) and node.func.attr == "update" and plain_dict(node.func.value):
                    continue
                return False
        elif isinstance(node, ast.Assign) and carries(node.value):
            for target in node.targets:
                if isinstance(target, ast.Attribute):
                    return False
                if isinstance(target, ast.Subscript) and not plain_dict(target.value):
                    return False
    return True


def _executed_names(rel, nodes, wanted, deferred, exports):
    """The usual name over-approximation, excluding proved deferred pointers."""
    if wanted is None:
        return _names_in_nodes(nodes)
    skipped = {n.name for n in nodes if isinstance(n, ast.FunctionDef)
               and (rel, n.name) in deferred and _native_references_only(rel, n, exports)}
    needed = set()
    for top in nodes:
        if not (isinstance(top, ast.FunctionDef) and top.name in skipped) and not isinstance(top, ast.Assign):
            needed |= _statement_names(top)[1]
    needed.update(wanted)
    assigns = [(frozenset().union(*[_statement_names(t)[2] for t in top.targets]), _statement_names(top.value)[2])
               for top in nodes if isinstance(top, ast.Assign)]
    changed = True
    while changed:
        before = len(needed)
        for targets, values in assigns:
            if targets & needed:
                needed |= values
        changed = len(needed) != before
    out = set()
    for top in nodes:
        names = _names_in_nodes([top])
        if isinstance(top, ast.FunctionDef) and top.name in skipped:
            names -= exports
        elif skipped and isinstance(top, ast.Assign):
            targets = {n.id for target in top.targets for n in ast.walk(target) if isinstance(n, ast.Name)}
            try:
                ast.literal_eval(top.value)
            except (ValueError, TypeError):
                pass
            else:
                if not targets & needed:
                    names -= exports
        out.update(names)
    return out


def _public_seed_members(rel, names):
    """Retain local classes/helpers used by a selected public root.

    Named imports used only as metadata need not run class methods, but a
    lane's actual public root may construct another local class, inherit its
    methods or return it through a helper. Follow those local definitions as
    part of the root; decorated roots and opaque namespace reads stay whole.
    """
    if names is None:
        return None
    tree = _parse(rel)
    if tree is None:
        return None
    index = {n.name: n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    for top in tree.body:
        if isinstance(top, (ast.Assign, ast.AnnAssign)):
            targets = top.targets if isinstance(top, ast.Assign) else [top.target]
            for target in targets:
                for part in ast.walk(target):
                    if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store):
                        if part.id in index:
                            return None  # reassigned public identities stay whole
                        index[part.id] = top
    out, stack = set(names), list(names)
    while stack:
        name = stack.pop()
        node = index.get(name)
        if node is None:
            continue
        if getattr(node, "decorator_list", ()):
            return None
        parents = {child: parent for parent in ast.walk(node) for child in ast.iter_child_nodes(parent)}
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                if sub.func.id in ("eval", "exec"):
                    return None
                if sub.func.id in ("globals", "locals", "vars"):
                    parent = parents.get(sub)
                    key = parent.slice.value if isinstance(parent, ast.Subscript) and isinstance(parent.slice, ast.Constant) else None
                    if isinstance(parent, ast.Attribute) and parent.attr == "get":
                        consumer = parents.get(parent)
                        if (isinstance(consumer, ast.Call) and consumer.func is parent and consumer.args
                                and isinstance(consumer.args[0], ast.Constant)):
                            key = consumer.args[0].value
                    if not isinstance(key, str):
                        return None
                    if key in index and key not in out:
                        out.add(key)
                        stack.append(key)
            if isinstance(sub, ast.Name) and sub.id in index and sub.id not in out:
                out.add(sub.id)
                stack.append(sub.id)
    return out


def _own_walk(seeds, stop, follow=frozenset(), seed_names=None):
    """file -> the names a lane reaches it for (None: whole file), walking
    the symbol-level import graph from `seeds` and entering, not following,
    the files in `stop`. A file that subclasses or patches a class the lane
    reaches runs whole (the backward edge of `_python_closure`,
    `_extender_fires`). Optional `seed_names` preserves a named public root;
    an absent/None root still means the whole module."""
    wanted, stack = {}, [(s, None if seed_names is None else _public_seed_members(s, seed_names.get(s)), None)
                         for s in seeds]
    edges = extenders()
    walked = {}                  # file -> the `wanted` its imports were last read for
    asked = {}                   # file -> {importer: the names it asks for, None whole}
    while True:
        while stack:
            rel, names, src = stack.pop()
            first = rel not in wanted
            if first:
                wanted[rel] = None if names is None else set(names)
            elif wanted[rel] is not None:
                wanted[rel] = None if names is None else wanted[rel] | names
            by = asked.setdefault(rel, {})
            if src in by and by[src] is not None:
                by[src] = None if names is None else by[src] | names
            elif src not in by:
                by[src] = None if names is None else set(names)
            # A LANE'S OWN DOOR IS FOLLOWED EVEN WHEN EVERY LANE REACHES IT
            # (2026-09-28). `_expansion_decomp.py` is in every closure
            # (`_linalg_impl.py` imports its kit), so as a seed it was entered and
            # not followed, and what the lane's own door imports was lost:
            # DictionaryLearning's transform runs the linear lane's Lars, the
            # x_linear binding was never named for x-decomp-dict-learning, and a
            # clean steward Mac never built it (every cell REFUSED, request
            # 1790542293472 on m4pro-a). A registry seed (`__init__.py`) is still
            # entered only: `_own_walk(seeds, stop, follow=seeds - sinks)`.
            if rel in stop and rel not in follow:
                continue
            # THE IMPORTS OF THE REGION THE LANE RUNS (`_region_import_edges`),
            # read again whenever the names it is reached for grow.
            region = None if wanted[rel] is None else frozenset(wanted[rel])
            if not first and walked.get(rel, ()) == region:
                continue
            walked[rel] = region
            for f, n in _region_import_edges(rel, region).items():
                stack.append((f, n, rel))
        # THE EXTENDERS OF WHAT WAS REACHED, to a fixed point: a file reached
        # for more names can wake an extender, which runs whole and reaches more.
        for ext, targets in edges.items():
            if ext in wanted and wanted[ext] is None:
                continue
            for target in targets:
                if target in walked and _extender_fires(ext, target, asked.get(target, {}), wanted):
                    stack.append((ext, None, target))
                    break
        if not stack:
            return wanted


def _extender_fires(ext, target, asked, wanted):
    """Does `ext`, which subclasses or patches classes of `target`, run for a
    lane that reached `target` as `asked` ({importer: names, None whole})?
    `wanted` is the walk so far (file -> names, None whole).

    WHEN THE LANE USES WHAT IT EXTENDS (2026-10-15). It fires for `target`
    reached whole, or for one of the classes `ext` extends there asked for by
    an importer OTHER THAN `ext` itself. Before this any reach fired it: the
    LogisticRegression weight helper in linear_model.py imports
    `_class_weight_rows` from randomforest.py (e9608596a), so every linear lane
    ran `_expansion_trees.py` (which subclasses RandomForestClassifier) whole
    and was declared for the rf, trees and x_trees bindings, and
    ensemble/forest_host_predict.mojo selected ols. And `_expansion_trees.py`
    imports RandomForestClassifier by name to subclass it, so its own import
    woke itself. A helper is a helper: the region rule (`_region_nodes`)
    already says a function naming a class does not run its methods.

    A BASE IMPORTED TO BE SUBCLASSED IS USED ONLY THROUGH THE SUBCLASS.
    randomforest.py and extratrees.py both subclass `ForestProtocol`
    (_forest_protocol.py) and import it to do so; reaching either one woke
    the other through that import. An importer's ask for a class it
    subclasses counts when one of those subclasses is in the importer's
    region (reached whole, or asked for by name), since the subclass then
    inherits whatever `ext` patches on the base."""
    names = _extender_names(ext, target)
    for importer, got in asked.items():
        if importer == ext:
            continue
        if got is None:
            return True
        subclasses = _subclasses_by_base(importer) if importer else {}
        region = wanted.get(importer)
        for name in names & got:
            mine = subclasses.get(name)
            if not mine or region is None or mine & region:
                return True
    return False


@_by_path
def _subclasses_by_base(rel):
    """base name -> the top-level classes of `rel` that subclass it."""
    out = {}
    tree = _parse(rel)
    for node in (tree.body if tree is not None else ()):
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                name = getattr(base, "id", None) or getattr(base, "attr", None)
                if name:
                    out.setdefault(name, set()).add(node.name)
    return out


_EXTENDER_NAMES = {}
_CACHES.append(_EXTENDER_NAMES)


def _extender_names(ext, target):
    """The names `ext` subclasses or patches that resolve to `target`
    (`_extends` through the symbol index `extenders` uses)."""
    key = (ext, target)
    if key not in _EXTENDER_NAMES:
        if None not in _EXTENDER_NAMES:
            _EXTENDER_NAMES[None] = _python_symbols(_python_files())
        symbols = _EXTENDER_NAMES[None]
        _EXTENDER_NAMES[key] = {n for n in _extends(ext) if target in symbols.get(n, ())}
    return _EXTENDER_NAMES[key]


def _resolve_python_import(rel, node, listing):
    """The package files ONE import statement of `rel` names, resolved the
    way the interpreter resolves it and AGAINST THE LISTING (see
    `_python_imports` on why never `os.path.exists`).

      from .x import A           the importer's own package, module x
      from ..x import A          one package up
      from . import x            x is a module or subpackage of the importer's package
      from .pkg.mod import A     the subpackage's __init__.py and pkg/mod.py
      from mojolearn.a.b import A, import mojolearn.a.b
                                 absolute, from the package root

    An imported NAME that is itself a module (`from . import models`,
    `from .models import safetensors`) resolves too. Anything outside the
    package (numpy, the standard library) resolves to nothing."""
    out = set()
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name.startswith("mojolearn."):
                out |= _module_paths(alias.name[len("mojolearn."):], listing)
        return out
    if not isinstance(node, ast.ImportFrom):
        return out
    dotted = _import_dotted(rel, node)
    if dotted is None:
        return out
    if node.module:
        out |= _module_paths(dotted, listing)
    registry = os.path.join(PKG, *dotted.split("."), "__init__.py") if dotted else None
    for alias in node.names:
        if alias.name == "*":
            continue
        found = _module_paths(".".join(p for p in (dotted, alias.name) if p), listing)
        if found:
            out |= found
        elif registry in _reexport_registries() and registry != rel:
            # A NAME THROUGH A REGISTRY: `from .models import CausalLM` is
            # models/causal_lm.py, the module the registry binds it from.
            out |= _rebindings(registry).get(alias.name, set())
    return out


def _public_rebindings(files):
    """name -> the package module `bindings/mojolearn/__init__.py` binds it FROM.

    A lane body writes `ml.UMAP`, and that attribute is bound by
    `__init__.py:147`, `from .umap import UMAP`, which executes
    bindings/mojolearn/umap.py, which is `from ._umap_impl import UMAP` and
    nothing else. Seeding only the file that DEFINES a class walks straight
    past that door: `umap.py`, `neural_network.py` and `language_model.py`
    were in no lane's map, and a change to one of them rebinds the public name
    every lane of that family calls.

    ONLY THROUGH `__init__.py`. Treating every `from .X import N` in the
    package as a binding of N was measured and is far too wide: it took the
    median file from 29 lanes to 60 and `neural_inference.py` from 21 to all
    212, because every impl module imports its neighbours. The package's own
    `__init__` is the one place that says which module the PUBLIC name comes
    from, which is the only rebinding a lane's `ml.<Name>` can go through."""
    out = {}
    listing = set(files)
    init = os.path.join(PKG, "__init__.py")
    tree = _parse(init)
    for node in (tree.body if tree is not None else ()):
        if not (isinstance(node, ast.ImportFrom) and node.level):
            continue
        for alias in node.names:
            if alias.name == "*":
                continue
            # THE MODULE THE NAME IS BOUND FROM, resolved like the interpreter
            # does (`_resolve_python_import`): `from .umap import UMAP` binds
            # from umap.py; `from . import models` binds the `models`
            # subpackage from models/__init__.py; `from .models import
            # CausalLM` binds from models/__init__.py, which is where that
            # name is rebound from models/causal_lm.py.
            one = ast.ImportFrom(module=node.module, names=[alias], level=node.level)
            for rel in _resolve_python_import(init, one, listing) - {init}:
                out.setdefault(alias.name, set()).add(rel)
    # THE LAZY TABLE IS A BINDING TOO (b6aa87e41d, 2026-11-12). Since every family is imported on first touch,
    # `__init__.py` binds most public names through `_LAZY_NAMES = {"UMAP": ".umap", "umap": None, ...}` and
    # its `__getattr__`, not through `from .umap import UMAP`. A name mapped to ".X" is `from .X import name`;
    # a name mapped to None is the submodule itself, `from . import name`. Without this, umap.py,
    # neural_inference.py and every other lazy door were in no lane's map.
    for node in (tree.body if tree is not None else ()):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
                and any(isinstance(t, ast.Name) and t.id == "_LAZY_NAMES" for t in node.targets)):
            continue
        for key, value in zip(node.value.keys, node.value.values):
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)
                    and isinstance(value, ast.Constant) and (value.value is None or isinstance(value.value, str))):
                continue
            where = value.value
            if where is None:
                one = ast.ImportFrom(module=None, names=[ast.alias(name=key.value)], level=1)
            else:
                level = len(where) - len(where.lstrip("."))
                one = ast.ImportFrom(module=where.lstrip(".") or None, names=[ast.alias(name=key.value)],
                                     level=level or 1)
            for rel in _resolve_python_import(init, one, listing) - {init}:
                out.setdefault(key.value, set()).add(rel)
    # A LAZY DOOR'S OWN TABLE IS A BINDING TOO (lane select-jump-1, 2026-11-28). `_LAZY_NAMES` routes
    # "Scrublet" to `_expansion_prep`, whose `__getattr__` imports the module its `_EXPORTS` names for it
    # (`import_module(f"{__package__}.{where}")`, a string this walk cannot resolve). For every other name of
    # those doors that module is the one defining the name, already a seed; Scrublet is defined in
    # `_prep_stateless` and read through `_prep_scrublet`, whose import connects the PCA and k-NN bindings its
    # fit needs (`_scrublet_tables`). Without this the x-prep-scrublet lane never reached that module. One hop,
    # widening only: the door stays a binding of the name.
    for name, rels in out.items():
        for rel in tuple(rels):
            where = _lazy_exports(rel).get(name)
            if where is None:
                continue
            one = ast.ImportFrom(module=where, names=[ast.alias(name=name)], level=1)
            rels.update(_resolve_python_import(rel, one, listing) - {rel})
    return out


#: The table a lazy door's `__getattr__` reads (bindings/mojolearn/_expansion_prep.py and its siblings):
#: name -> the module beside the door that it imports for that name.
LAZY_EXPORT_TABLE = "_EXPORTS"


@_by_path
def _lazy_exports(rel):
    """{name: module} of a LAZY DOOR, else {}: a file whose module-level `def __getattr__` reads
    `_EXPORTS` and calls `import_module`, with `_EXPORTS` assigned at module level a dict whose items
    are each `"name": "module"` or `**dict.fromkeys((<names>), "module")`, every name and module a
    string literal, every module an identifier (a module beside the door). Anything else is not read
    ({}: the edge stays what it was, one this walk does not follow)."""
    tree = _parse(rel)
    if tree is None:
        return {}
    hook = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "__getattr__"]
    if len(hook) != 1:
        return {}
    reads = any(isinstance(n, ast.Name) and n.id == LAZY_EXPORT_TABLE for n in ast.walk(hook[0]))
    imports = any(isinstance(n, ast.Call)
                  and (getattr(n.func, "attr", None) or getattr(n.func, "id", None)) == "import_module"
                  for n in ast.walk(hook[0]))
    tables = [n.value for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
              and isinstance(n.targets[0], ast.Name) and n.targets[0].id == LAZY_EXPORT_TABLE]
    if not (reads and imports) or len(tables) != 1 or not isinstance(tables[0], ast.Dict):
        return {}

    def text(node):
        return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None
    out = {}
    for key, value in zip(tables[0].keys, tables[0].values):
        if key is None:     # `**dict.fromkeys((<names>), "module")`
            if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                    and value.func.attr == "fromkeys" and isinstance(value.func.value, ast.Name)
                    and value.func.value.id == "dict" and len(value.args) == 2 and not value.keywords
                    and isinstance(value.args[0], (ast.Tuple, ast.List))):
                return {}
            names, where = [text(n) for n in value.args[0].elts], text(value.args[1])
        else:
            names, where = [text(key)], text(value)
        if where is None or not where.isidentifier() or None in names:
            return {}
        for name in names:
            out[name] = where
    return out


def _python_symbols(files):
    """symbol -> files that define it: every top-level class and def, plus
    each file's own module name, so `ml.linalg` and `ml.metrics` resolve, plus
    the public door `__init__.py` binds the name from (`_public_rebindings`)."""
    index = {}
    for name, rels in _public_rebindings(files).items():
        index.setdefault(name, set()).update(rels)
    for rel in files:
        tree = _parse(rel)
        if tree is None:
            continue
        stem = os.path.basename(rel)[:-3]
        if stem == "__init__" and os.path.dirname(rel) != PKG:
            # A SUBPACKAGE IS NAMED BY ITS DIRECTORY: `ml.models` is
            # bindings/mojolearn/models/__init__.py, not a module called __init__.
            stem = os.path.basename(os.path.dirname(rel))
        index.setdefault(stem.lstrip("_"), set()).add(rel)
        index.setdefault(stem, set()).add(rel)
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                index.setdefault(node.name, set()).add(rel)
            elif isinstance(node, ast.Assign):
                # THE OPTIONAL-NUMPY GUARD BINDS NUMPY, NOT A PACKAGE SYMBOL
                # (lane/lazy-imports, 2026-10-10). Fourteen `_x_sequence_*.py`
                # files say `np = require_numpy(...)` at module level, the one
                # form bindings/portable_math/wheel.py allows for importing
                # NumPy. Indexed as a definition, the name `np`, which nearly
                # every lane's spec in tools/identity_break.py uses, seeded all
                # fourteen into every lane, and through them `_arima_impl`,
                # `_tsa_impl`, `linear_model` and the decomposition and metrics
                # expansions: 235 files selected every lane. An alias of a
                # third-party module defines nothing a lane can call here.
                if (isinstance(node.value, ast.Call)
                        and getattr(node.value.func, "id", None) == "require_numpy"):
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        index.setdefault(target.id, set()).add(rel)
    return index


@_by_path
def _python_imports(rel):
    """The package's own imports of one file, as file paths."""
    out = set()
    tree = _parse(rel)
    if tree is None:
        return out
    # AGAINST THE LISTING, NEVER `os.path.exists`. This asks whether a name a
    # file imports is itself a package module, and an imported name is often a
    # CLASS. On the macOS checkout the filesystem is case-insensitive, so
    # `from ._umap_impl import UMAP` answered yes to bindings/mojolearn/UMAP.py
    # and `from ._hdbscan_impl import HDBSCAN` to bindings/mojolearn/HDBSCAN.py.
    # Neither path is tracked. The map carried two files that exist only on
    # this laptop, HDBSCAN.py holding 24 lanes, while the real hdbscan.py and
    # umap.py, which are the public doors `__init__.py` binds those names
    # from, were in no lane's map at all. On the Linux boxes that run the CPU
    # column the same map is a different map.
    #
    # SUBPACKAGES RESOLVE (2026-09-23). `from .safetensors import Checkpoint`
    # inside models/causal_lm.py means models/safetensors.py, and `from
    # .models.safetensors import INDEX_NAME, SINGLE_NAME` at the top level means the
    # models package and that module. Resolving every import name to
    # bindings/mojolearn/<name>.py alone made both edges vanish, and with them
    # every file of models/ (see `_python_files`). Function-local imports
    # count like module-level ones: they run when the function does.
    listing = set(_python_files())
    doors = _verification_door_imports(rel, tree)
    for node in ast.walk(tree):
        if id(node) in doors:
            continue
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            out |= _resolve_python_import(rel, node, listing)
        elif isinstance(node, ast.Call):
            dotted = _dynamic_import_dotted(rel, node)     # the same edge `_region_import_edges` reads
            if dotted:
                out |= _module_paths(dotted, listing)
    for _call, table in _hub_part_loads(rel):  # HUB PART LOAD: every listed module runs at the door's import
        for dotted in set(table.values()):
            out |= _module_paths(dotted, listing)
    out |= _family_dependency_paths(rel, listing)  # the same joins `_region_import_edges` reads
    out.discard(rel)
    return out


_ENUMERATORS = None


def enumerator_files():
    """The package's registry files, found by counting rather than named by
    hand: a file that names more than ENUMERATOR_MAX_BINDINGS real bindings
    lists the whole surface and says nothing about one lane. Recomputed from
    the tree on every run, so a new registry file is caught the day it lands
    instead of quietly widening every selection."""
    global _ENUMERATORS
    if _ENUMERATORS is None:
        out = set()
        for rel in _python_files():
            # AN EXPANSION LANE'S DOOR IS NEVER A REGISTRY (trees lane,
            # 2026-09-27): a door that wraps several existing bindings named
            # more than ENUMERATOR_MAX_BINDINGS, became a sink, and hid every
            # binding of that lane from selection. A door is one lane's own
            # file; its bindings are evidence for the lanes that reach it.
            if EXPANSION_DOOR_RE.match(rel.replace(os.sep, "/")):
                continue
            named = {b for b in set(_BINDING_RE.findall(_read(rel)))
                     if os.path.exists(os.path.join(ROOT, "bindings", b + ".mojo"))}
            # A HOST TWIN IS THE SAME SURFACE (2026-10-10). `<b>_host` is the
            # CPU column of binding `<b>`, not another family, so the pair
            # counts once. fe5587bb0 (2026-10-04) gave `_hierarchy_impl.py`
            # (one estimator, AgglomerativeClustering) a fourth name, the
            # x_neighbors zero-row kernel, beside estimators, its host twin
            # and solver; read as a registry it became a sink and the
            # agglomerative lanes lost the cluster, solver and linear files
            # behind it (kmeans_oracle 83 -> 80). The registries keep counts
            # far above the cap with twins collapsed (_backend 27, host_surface
            # 33, _classical_host 22, __init__ 8, the parallel and distributed
            # drivers 4).
            named = {b[:-len("_host")] if b.endswith("_host") else b for b in named}
            if len(named) > ENUMERATOR_MAX_BINDINGS:
                out.add(rel)
        _ENUMERATORS = out
    return _ENUMERATORS


@_by_path
def _extends(rel):
    """The names this file's top-level classes INHERIT from, and the names it
    assigns an attribute on at module level.

    Both are edges that run BACKWARDS along the import graph, and the map
    followed imports forward only. `neural_inference.py` defines
    `Mamba1BlockInference(_RecurrentBlockInference, Mamba1Block)`: it imports
    `_mamba_impl`, so `_mamba_impl` never reaches IT, and the mamba and samba
    lanes were credited with three of the six lanes that file serves. Deleting
    those wrappers' `forward` overrides is about as load-bearing as an edit to
    that file gets, and the map called it none of their business.

    Reported by lane/stateful-cpu-decoding 2026-09-16. An under-attribution is
    silent and reads as a narrow PASS, which is the failure every other rule
    here is written against."""
    tree = _parse(rel)
    out = set()
    for node in (tree.body if tree else []):
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                name = getattr(base, "id", None) or getattr(base, "attr", None)
                if name:
                    out.add(name)
        elif isinstance(node, ast.Assign):
            # MONKEYPATCHING. `SomeClass.method = f` at module level rebinds
            # behaviour on a class defined somewhere else entirely.
            for target in node.targets:
                if isinstance(target, ast.Attribute):
                    owner = getattr(target.value, "id", None)
                    if owner:
                        out.add(owner)
    return out


_EXTENDERS = None


def extenders():
    """file -> the package files it extends, by subclassing or by patching a
    class on. Built once over the package, then used to walk the import graph
    BACKWARDS from a lane's closure."""
    global _EXTENDERS
    if _EXTENDERS is None:
        symbols = _python_symbols(_python_files())
        raw = {}
        for rel in _python_files():
            targets = set()
            for name in _extends(rel):
                for other in symbols.get(name, ()):
                    if other != rel:
                        targets.add(other)
            if targets:
                raw[rel] = targets
        # A BASE EVERYTHING INHERITS IS NOT EVIDENCE ABOUT ONE LANE, the same
        # argument that makes a whole-surface registry a sink. Measured on this
        # tree 2026-09-16: `bindings/mojolearn/_mode.py` is extended by 23
        # package files and the next most-extended is extended by 2, so every
        # lane reached _mode.py, pulled in all 23, and the median file went
        # from 32 lanes to 197. Nothing is lost by dropping it: a change to
        # _mode.py itself still selects everything that imports it, and an
        # extender is attributed by its own ordinary edges.
        fan = {}
        for targets in raw.values():
            for rel in targets:
                fan[rel] = fan.get(rel, 0) + 1
        universal = {rel for rel, n in fan.items() if n > UNIVERSAL_BASE_MAX_EXTENDERS}
        out = {}
        for rel, targets in raw.items():
            kept = targets - universal
            if kept:
                out[rel] = kept
        _EXTENDERS = out
    return _EXTENDERS


def _extending_files(closure):
    """Every package file that extends something in `closure`, transitively."""
    edges = extenders()
    out, changed = set(), True
    while changed:
        changed = False
        for rel, targets in edges.items():
            if rel in out or rel in closure:
                continue
            if targets & (closure | out):
                out.add(rel)
                changed = True
    return out


def _python_closure(seeds, sinks=(), regions=False, entered=None, follow=frozenset(), doors_entered=None,
                    seed_names=None):
    """The package's own import closure of `seeds`. A sink is included but not
    followed: the walk stops at a registry rather than stepping through it into
    every other family.

    `regions` True reads each file only in the REGION its importers ask for
    (`_region_closure`): a lane's map, where a function the lane never runs
    imports nothing for it. False is the whole-file walk (what `import
    mojolearn` can load at all, `_package_import_closure`)."""
    if regions:
        return _region_closure(seeds, sinks, entered=entered, follow=follow, doors_entered=doors_entered,
                               seed_names=seed_names)
    out, stack = set(), list(seeds)
    while True:
        while stack:
            rel = stack.pop()
            if rel in out:
                continue
            out.add(rel)
            if rel not in sinks:
                stack.extend(_python_imports(rel))
        # THE EDGE THAT RUNS BACKWARDS. A file that subclasses or patches a
        # class in this closure can change what the lane computes even though
        # nothing in the closure imports it.
        #
        # ITS IMPORTS ARE FOLLOWED TOO. Leaving them out was tried first and
        # the whole-tree inversion check caught it: `mamba1` reached
        # `neural_inference.py` without reaching the `_samba_impl` and
        # `_transformer_impl` that file imports at module level, so "F imports
        # B, therefore every lane reaching F reaches B" stopped holding. An
        # invariant that holds over the WHOLE TREE is worth more than the few
        # files it costs, and it cost nothing measurable here: the median file
        # is 33 lanes either way.
        fresh = _extending_files(out) - out
        if not fresh:
            return out
        stack.extend(fresh)


def _region_closure(seeds, sinks=(), entered=None, follow=frozenset(), doors_entered=None, seed_names=None):
    """`_python_closure` symbol by symbol: each file is followed only through
    the imports of the REGION its importers ask for (`_region_import_edges`),
    so a function-local import counts when its function can run for the lane,
    the rule `_own_walk` has kept since 2026-10-15. Seeds, modules imported
    whole and extenders run whole. Unlike `_own_walk`, a module-level import
    whose name the region never uses is still followed for that name (the
    statement runs and binds it), and nothing every lane reaches is a stop.

    THE CONNECTORS THAT HANDED EVERY LANE THE WHOLE PACKAGE (2026-10-26). The
    0.8.59 native-owner work gave `_mode.py`, which nearly every estimator
    imports, two module-level imports of `connect` from
    `_native_params_metadata.py` and `_native_mode_metadata.py`. Each file's
    OTHER function, `connect_classes`, is package connection glue that
    `__init__.py` calls (a registry, so a sink), and it imports the forest,
    boosting, linear, model-selection, training and time-series modules
    locally. Read whole, those local imports put `neural_inference.py` in 542
    of 571 lanes and connected the rf, gbdt and trees bindings to every
    lane, whose native owners then made `ensemble/forest_inference.mojo` select
    487 lanes (54 reviewed). `connect` imports none of them.

    `entered`, a dict, receives each sink the walk entered with the names its
    importers asked of it (None: whole), for `sink_region_loads`. A sink in
    `follow` (a lane's own seed: `_followed_seeds`) is followed like a door.
    `doors_entered`, a dict, receives every other file the same way, for
    `door_region_loads`.

    `seed_names` ({seed: the names the lane asks of it}) starts those seeds in that region instead of whole: the
    caller passes it for a HUB DOOR seed only (`_hub_door_seed_names`, lane untangle-loads, 2026-12-02)."""
    seed_names = seed_names or {}
    wanted, walked, stack = {}, {}, [(s, seed_names.get(s)) for s in seeds]
    while True:
        while stack:
            rel, names = stack.pop()
            first = rel not in wanted
            if first:
                wanted[rel] = None if names is None else set(names)
            elif wanted[rel] is not None:
                wanted[rel] = None if names is None else wanted[rel] | names
            if rel in sinks and rel not in follow:
                continue
            region = None if wanted[rel] is None else frozenset(wanted[rel])
            if not first and walked.get(rel, ()) == region:
                continue
            walked[rel] = region
            for f, n in _region_import_edges(rel, region, narrow_unused=False).items():
                stack.append((f, n))
        # THE BACKWARD EDGE, as in `_python_closure`: an extender runs whole.
        fresh = _extending_files(set(wanted)) - set(wanted)
        if not fresh:
            if entered is not None:
                entered.update({rel: names for rel, names in wanted.items() if rel in sinks})
            if doors_entered is not None:
                doors_entered.update({rel: names for rel, names in wanted.items() if rel not in sinks})
            return set(wanted)
        stack.extend((f, None) for f in fresh)


_INCLUDE_ROOTS = None


def _include_roots():
    """The `-I` include roots every `mojo build` line under bindings/ passes,
    read from the build scripts by `bincache.script_plan` (the same reader
    that keys the binding cache), plus the repository root. Measured
    2026-09-23: every one of the 56 scripts passes `-I . -I bindings`."""
    global _INCLUDE_ROOTS
    if _INCLUDE_ROOTS is None:
        import glob
        from pathlib import Path
        roots = {Path(ROOT).resolve()}
        for script in sorted(glob.glob(os.path.join(ROOT, "bindings", "*.sh"))):
            plan = bincache.script_plan(Path(ROOT), Path(script), ["core"])
            if plan is not None:
                roots.update(Path(i).resolve() for i in plan[1])
        _INCLUDE_ROOTS = sorted(roots)
    return _INCLUDE_ROOTS


_MODULE_FILES = {}
_CACHES.append(_MODULE_FILES)


def _mojo_module_files(dotted, rel, names=()):
    """Every repository file one Mojo import could mean, RESOLVED THE WAY THE
    BUILD RESOLVES IT (2026-09-23): `bincache.resolve` over the include roots
    the build scripts pass (`_include_roots`) and the importing file's own
    directory, with the `__init__.mojo` of every package on the way and, for
    `from pkg import name`, `pkg/name.mojo` when that is a module. This is
    the walk `tools/binding_stamps.py` digests after every build, so the
    selector's Mojo closure and a binding's recorded source closure are the
    same set by construction (`tools/lane_map_import_graph.py --check-stamps`).

    An import that names this tree and matches nothing (`resolve` returns
    None) is dropped here; the build widens its key to the whole tree in that
    case, and the graph map reports the binding as WIDE.

    THE IMPORTER'S DIRECTORY IS ON THE INCLUDE PATH. Every binding is built
    with `-I . -I bindings` (bindings/build_rf.sh:123, build_trees.sh:134,
    build_gbdt.sh:268), so `bindings/_mojolearn_rf.mojo` writing
    `from forest_inference_binding import forest_prepare_gpu_binding` means
    `bindings/forest_inference_binding_door.mojo`, which is compiled into the
    shipped `.so`. Resolving against the root alone found no such file and
    dropped the import as one of the toolchain's own, so the whole resident
    forest inference tree (`bindings/forest_inference_binding_door.mojo` ->
    `ensemble/forest_inference_model.mojo` -> `ensemble/forest_inference.mojo`) was in
    no lane's map while being a shipped surface.

    This is not a new rule for this tree: `tools/bincache.py:198`, written for
    the binding cache and against the same compiler, searches
    `list(roots) + [importer.parent]` for exactly this reason.

    `from max.gpu.host import ...` still resolves to nothing under either root
    and is still dropped, which is what makes the toolchain fall out."""
    # resolve() depends on the importing file's directory only, and the tree does not
    # change inside one run (reset_caches clears this with every other memo).
    key = (dotted, os.path.dirname(rel), tuple(names))
    if key not in _MODULE_FILES:
        from pathlib import Path
        if bincache._DIR_NAMES is None:
            bincache.cache_directory_listings()
        found = bincache.resolve(dotted, list(names), Path(ROOT, rel), _include_roots())
        _MODULE_FILES[key] = frozenset(os.path.relpath(Path(f).resolve(), ROOT) for f in found) if found else frozenset()
    return set(_MODULE_FILES[key])


@_by_path
def _mojo_imports(rel):
    """The repository's own Mojo imports of one file. `from cluster.impl.kmeans
    import x` resolves to cluster/impl/kmeans.mojo; `from max.gpu.host import
    ...` resolves to nothing here and is dropped, which is what makes the
    toolchain's own modules fall out."""
    out = set()
    try:
        text = _read(rel)
    except OSError:
        return out
    for module, names in bincache.parse_imports(text):
        # RELATIVE IMPORTS INCLUDED. `gbdt/gpu_lib/gpu_single_worker.mojo`
        # writes `from .tasks_queue.single_host_task_queue import ...`, and
        # `bincache.resolve` walks the dots up from the importer's directory.
        out |= _mojo_module_files(module, rel, names)
    out.discard(rel)
    return out


_MOJO_TRAIT_RE = re.compile(r"^\s*trait\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
_MOJO_STRUCT_RE = re.compile(
    r"^\s*struct\s+[A-Za-z_0-9]+(?:\[[^\]]*\])?\s*\(([^)]*)\)", re.M)
_MOJO_MAIN_RE = re.compile(r"^\s*(?:fn|def)\s+main\s*\(", re.M)


@_by_path
def is_standalone_program(rel):
    """Does this Mojo source define its own `main`. Such a file is compiled on
    its own and linked into no binding, so it cannot change what a lane
    computes however much of the tree it names."""
    return bool(_MOJO_MAIN_RE.search(_read(rel)))


_MOJO_CONFORMANCE = None


def mojo_conformance_edges():
    """(conforming file, trait, declaring file) for every REPO trait.

    THE MOJO ANALOGUE OF THE PYTHON SUBCLASS EDGE, and the reason it does not
    need to be followed. In Python a subclass REPLACES behaviour for anyone who
    constructs it, so the edge runs backwards along imports. In Mojo a struct
    conforming to a trait is reached only when something parametrises on that
    trait AND IS HANDED THAT STRUCT BY NAME, and naming a symbol from another
    file requires importing it. So the dispatcher already imports the
    implementation and the forward walk already has it.

    Two exemptions, both DERIVED and both checked on this tree rather than
    asserted:

      * a file with its own `main` is a standalone program. All five files
        that conform to a repo trait purely to TEST it have one, and none of
        the seven shipped implementations does.
      * the conforming file must actually IMPORT the trait's declaration.
        `core/philox.mojo` and the generated `mamba/host/gen/philox.mojo`
        (deleted 2026-12-03) each declared their OWN `U32Stream` and neither
        imported the other, so matching the trait
        by name alone invented an edge between two unrelated generators and
        claimed 80 missing lanes."""
    global _MOJO_CONFORMANCE, _MOJO_IMPORTERS
    if _MOJO_CONFORMANCE is None:
        mojo = sorted(f for f in tracked_files() if f.endswith(".mojo"))
        declared = {}
        for rel in mojo:
            for m in _MOJO_TRAIT_RE.finditer(_read(rel)):
                declared.setdefault(m.group(1), set()).add(rel)
        out = []
        for rel in mojo:
            if is_standalone_program(rel):
                continue
            imports = _mojo_imports(rel)
            for m in _MOJO_STRUCT_RE.finditer(_read(rel)):
                for base in m.group(1).split(","):
                    name = base.strip().split("[")[0].strip()
                    for decl in declared.get(name, ()):
                        if decl != rel and decl in imports:
                            out.append((rel, name, decl))
        _MOJO_CONFORMANCE = sorted(set(out))
    return _MOJO_CONFORMANCE


def _mojo_closure(seeds):
    out, stack = set(), [s for s in seeds if os.path.exists(os.path.join(ROOT, s))]
    while stack:
        rel = stack.pop()
        if rel in out:
            continue
        out.add(rel)
        stack.extend(_mojo_imports(rel))
    return out


def _mojo_blocks(text):
    """A Mojo source's top-level `fn` and `def` blocks, name -> body text."""
    lines = text.splitlines()
    starts = []
    for i, line in enumerate(lines):
        m = re.match(r"^(?:fn|def)\s+([A-Za-z0-9_]+)", line)
        if m:
            starts.append((i, m.group(1)))
    out = {}
    for k, (i, name) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        out[name] = "\n".join(lines[i:end])
    return out


@_by_path
def _mojo_defs_for(rel):
    """(name -> the text of every top-level definition of that name; the
    file's residue) for one Mojo source, from `_mojo_units`, or None when it
    cannot be read with certainty. A function's overloads are joined; a struct
    or trait carries its header AND every method, since which method a caller
    runs is not read here; a `comptime` value carries its text. The residue
    (top-level statements that define no name) is read as part of every
    definition."""
    try:
        units = _mojo_units(_read(rel))
    except OSError:
        return None
    if units is None:
        return None
    out = {}
    for name, (_kind, texts) in units["top"].items():
        parts = list(texts)
        for mtexts in units["methods"].get(name, {}).values():
            parts.extend(mtexts)
        out[name] = "\n".join(parts)
    return out, "\n".join(units["residue"])


def _mojo_import_statements(text):
    """Import statements with their original line boundaries, outside strings.

    Flattening every parenthesized span in a whole Mojo file lets parentheses
    in comments interrupt an import list. It also turns a mid-list comment
    into a comment covering the remaining imports. The definition scanner
    already tracks strings, comments and continuations; group only imports
    with that scanner, then let _mojo_import_bindings strip comments per line.
    """
    scanned = _mojo_scan(text)
    if scanned is None:
        return None
    statements, current = [], None
    for line, continuation in scanned:
        if not continuation:
            if current is not None:
                statements.append("\n".join(current))
                current = None
            if re.match(r"^\s*(?:from|import)\s", line):
                current = [line]
        elif current is not None:
            current.append(line)
    if current is not None:
        statements.append("\n".join(current))
    return statements


@_by_path
def _mojo_import_targets(rel):
    """(local name -> the (file, name) nodes it is bound to; files to close
    over whole) over EVERY import statement of one Mojo source, the ones
    inside function bodies included, resolved the way the build resolves them
    (`_mojo_module_files` with the imported name, so `from xtrees import
    ops_device_boost as boost_dev` means `xtrees/ops_device_boost.mojo`, not
    only the package's `__init__.mojo`). A MODULE bound to a local (`import
    a.b as c`, or `from pkg import module`) is a node named None: its file is
    closed over whole, since `c.f` is not read here. A star import is closed
    over whole."""
    try:
        text = _read(rel)
    except OSError:
        return {}, set()
    statements = _mojo_import_statements(text)
    if statements is None:
        return {}, _mojo_imports(rel)     # uncertain syntax keeps the full import closure
    names, whole = {}, set()
    for line in statements:
        for local, module, orig, star in _mojo_import_bindings(line) or ():
            files = _mojo_module_files(module, rel, [orig] if orig and not star else [])
            if star:
                whole |= files
                continue
            for f in files:
                base = os.path.basename(f)
                is_module = orig is None or base == orig + ".mojo" or (
                    base == "__init__.mojo" and os.path.basename(os.path.dirname(f)) == orig)
                names.setdefault(local, set()).add((f, None if is_module else orig))
    return names, whole


_SYMBOL_STEPS = {}
_CACHES.append(_SYMBOL_STEPS)
_SYMBOL_NAMES = {}
_CACHES.append(_SYMBOL_NAMES)
_SYMBOL_REFS = {}            # (rel, name) -> the export call sites of those bodies
_CACHES.append(_SYMBOL_REFS)


def _mojo_named_imports(rel, idents):
    """The (file, name) nodes the identifiers `idents`, written in `rel`, are
    imported as, plus every star-imported file whole. Keep the ORIGINAL name
    of an aliased import: adding its local alias as a second unresolved node
    would close the same file over whole and undo the symbol-level walk."""
    out = []
    targets, whole = _mojo_import_targets(rel)
    for local, nodes in targets.items():
        if local in idents:
            out.extend(nodes)
    out.extend((f, None) for f in whole)
    return out


def _mojo_symbol_step(rel, name, ops=None):
    """The (file, name) nodes one top-level definition `name` of `rel` names
    (`_mojo_symbol_reach`), or None when `rel` does not define it (or cannot
    be read with certainty) and must be closed over whole. A node named None
    is a file to close over whole. Memoized: every lane asks for the same
    nodes.

    With `ops` (an `OperationSet`), each body is read through
    `dispatch_view`: a branch of an operation-string dispatcher that no
    operation in `ops` can enter contributes nothing. The memo is then keyed
    by the branches kept, so lanes whose operations open the same branches
    share it."""
    defs = _mojo_defs_for(rel) if rel.endswith(".mojo") else None
    if defs is None or name not in defs[0]:
        _SYMBOL_STEPS[(rel, name)] = None
        return None
    blocks, preamble = defs
    if ops is None:
        key = (rel, name)
        if key in _SYMBOL_STEPS:
            return _SYMBOL_STEPS[key]
        view = lambda text: text  # noqa: E731
    else:
        # Only this file's dispatcher conditions decide its branches.
        asked = ops
        e, w = _file_vocabulary(rel)
        if not e and not w:
            _SYMBOL_KEY[(rel, name, asked)] = (rel, name)
            return _mojo_symbol_step(rel, name, None)
        ops = ops.restricted(_vocab_triple(e, w))
        known = _SYMBOL_KEY.get((rel, name, ops))
        if known is not None and known in _SYMBOL_STEPS:
            _SYMBOL_KEY[(rel, name, asked)] = known
            return _SYMBOL_STEPS[known]
        cache = {}

        def view(text):
            if text not in cache:
                cache[text] = dispatch_view(text, ops)
            return cache[text][0]
    pre_idents = set(_MOJO_IDENT_RE.findall(preamble))
    bodies, local_seen, local = [preamble], set(), [name] + [o for o in blocks if o in pre_idents]
    while local:
        fn_name = local.pop()
        if fn_name in local_seen:
            continue
        local_seen.add(fn_name)
        body = blocks.get(fn_name)
        if body is None:
            continue
        body = view(body)
        bodies.append(body)
        idents = set(_MOJO_IDENT_RE.findall(body))
        local.extend(other for other in blocks if other in idents and other not in local_seen)
    if ops is not None:
        masks = tuple(sorted((t, m) for t, (_v, m) in cache.items() if m))
        key = (rel, name) if not masks else (rel, name, masks)
        _SYMBOL_KEY[(rel, name, ops)] = _SYMBOL_KEY[(rel, name, asked)] = key
        if key in _SYMBOL_STEPS:
            return _SYMBOL_STEPS[key]
    idents = set(_MOJO_IDENT_RE.findall("\n".join(bodies)))
    out = _mojo_named_imports(rel, idents)
    _SYMBOL_STEPS[key] = out
    _SYMBOL_NAMES[key] = idents
    _SYMBOL_REFS[key] = _mojo_export_refs("\n".join(bodies))
    _SYMBOL_PASSED[key] = passed_operations("\n".join(bodies))
    return out


_SYMBOL_KEY = {}             # (rel, name, ops) -> the _SYMBOL_STEPS key that step was stored under
_SYMBOL_PASSED = {}          # step key -> the operations those bodies pass (`passed_operations`)
_CACHES.append(_SYMBOL_PASSED)
_CACHES.append(_SYMBOL_KEY)


# --------------------------------------------- operation-string dispatchers
# THE DISPATCHER'S OPERATIONS PER LANE (lane identity-attribution, 2026-10-31,
# plan POST_0863_RELEASE_TOOLING (git history) item 3). The classical owner's one
# compiled entry, `classical_native_call` (bindings/classical_native_pack.mojo,
# served by `_mojolearn_runtime_classical_host` through HOST_IMPORT_ALIASES on
# every install), selects what it runs from a runtime string:
# `if operation == "ridge_fit"`, `elif operation.startswith("family_")`, then
# `family_operation` (bindings/family_native_door.mojo) again by prefix, and so on
# down to each family's owner. Read as plain text, the entry's body names every
# family's kernels, so every lane that calls it at all (nearly all of them, for
# `vendor_used`, `archive_save` and the like) took every export name those
# owners look up, `kmeans_fit` and `spectral_fit_predict_dataset` among them,
# and a one-definition edit of cluster/host/kmeans_oracle.mojo:host_fit_main
# selected 432 lanes on the CPU column.
#
# The rule: a branch of a DISPATCHER is followed for a lane only when an
# operation the lane can pass can enter it. What it rests on, each held by
# tools/test_lane_select_narrowing.py in both directions:
#   * WHAT A LANE CAN PASS (`OperationSet`). An operation string is a value the
#     lane's own code spells: the identifier-shaped string constants and
#     attribute names of the regions it executes (`_executed_names`, the same
#     over-approximation that decides which exports a lane calls), the files
#     every lane reaches, and every string the native definitions the walk
#     reaches PASS to a dispatcher (`passed_operations`; the fixed point in
#     `lane_sources` adds them, so `var route = "host_infer_predict"` handed to
#     `host_inference_operation` in a kept branch opens the callee's branch
#     for it, while a table that merely spells `family_kmeans_fit` opens
#     nothing). A constant ending in `_` is also a STEM: an f-string or a
#     concatenation (`f"family_{op}"`, `"family_" + op`) can extend it, so it
#     opens every branch a string starting with it could enter.
#   * WHAT A DISPATCHER IS (`_dispatch_vars`). A variable compared with at
#     least two different literals (`==`, `!=`, `.startswith`) that is either
#     `var v = String(t[i])` (a Python argument, never assigned again) or a
#     `String` parameter whose EVERY Mojo call site passes a literal, a
#     variable assigned only literals, a Python argument, or a dispatcher
#     variable of the caller (`_string_param_admissible`, across the tree; a
#     composed or computed argument anywhere leaves the function unnarrowed).
#   * WHICH BRANCHES ARE DEAD (`_branch_live`). An `if`/`elif` whose condition
#     is built only from those comparisons, `and`, `or`, `not` and brackets,
#     and is False for every operation of the set and for any operation the
#     set does not name. Any other condition, `else:` and everything after the
#     chain stay live. A dead branch's body is dropped from the text the walk
#     reads; the literals a condition compares with run nothing and are not
#     read as export names.
_DISPATCH_ATOM_RE = re.compile(
    r'(?P<v1>[A-Za-z_]\w*)\s*(?P<op1>==|!=)\s*"(?P<l1>[^"\\\n]*)"'
    r'|"(?P<l2>[^"\\\n]*)"\s*(?P<op2>==|!=)\s*(?P<v2>[A-Za-z_]\w*)\b'
    r'|(?P<v3>[A-Za-z_]\w*)\.startswith\(\s*"(?P<l3>[^"\\\n]*)"\s*\)')
_DISPATCH_HEAD_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<kw>if|elif)\b(?P<rest>.*)$")


class OperationSet:
    """The operation strings one lane can pass to a dispatcher (see the
    section comment): `names` exactly, and `stems` (the names ending in `_`)
    as prefixes of a longer string. Hashable by its RELEVANT part only
    (`relevant`): names no dispatcher condition can tell apart from an
    unnamed string do not change any branch, so lanes sharing the rest share
    the walks."""

    def __init__(self, names, vocabulary=None):
        vocabulary = vocabulary or _dispatch_vocabulary()
        vocab_eq, vocab_sw, vocab_prefixes = vocabulary
        seen = _RELEVANCE.setdefault(vocabulary, {})
        keep = set()
        for o in names:
            hit = seen.get(o)
            if hit is None:
                hit = seen[o] = isinstance(o, str) and (
                    o in vocab_eq or any(o[:k] in vocab_sw for k in range(len(o) + 1))
                    or (o.endswith("_") and o in vocab_prefixes))
            if hit:
                keep.add(o)
        self.names = frozenset(keep)
        self.stems = frozenset(o for o in keep if o.endswith("_"))
        self._sorted = sorted(self.names)

    def __hash__(self):
        return hash(self.names)

    def __eq__(self, other):
        return isinstance(other, OperationSet) and other.names == self.names

    def __repr__(self):
        return f"OperationSet({sorted(self.names)[:8]}{'...' if len(self.names) > 8 else ''})"

    def restricted(self, vocabulary):
        """The same operations, keyed by what the conditions of `vocabulary`
        (`_closure_vocabulary`) can tell apart: a walk that only reads those
        files decides every branch the same way, and lanes share it."""
        return OperationSet(self.names, vocabulary)

    def starting_with(self, prefix):
        import bisect
        i = bisect.bisect_left(self._sorted, prefix)
        return i < len(self._sorted) and self._sorted[i].startswith(prefix)


_DISPATCH_VOCAB = None
_RELEVANCE = {}              # vocabulary -> name -> can a condition of it tell the name apart
_CACHES.append(_RELEVANCE)


def _dispatch_vocabulary():
    """(every literal a dispatcher condition compares with `==`/`!=`, every
    `.startswith` literal of one, every prefix of either) over the tree's
    Mojo sources (`_file_vocabulary`): the strings a dispatcher can tell
    apart. A superset is harmless (it only makes `OperationSet` keys finer)."""
    global _DISPATCH_VOCAB
    if _DISPATCH_VOCAB is None:
        eq, sw = set(), set()
        for rel in sorted(tracked_files()):
            if rel.endswith(".mojo"):
                e, w = _file_vocabulary(rel)
                eq |= e
                sw |= w
        prefixes = {lit[:k] for lit in eq | sw for k in range(len(lit) + 1)}
        _DISPATCH_VOCAB = (frozenset(eq), frozenset(sw), frozenset(prefixes))
    return _DISPATCH_VOCAB


_CACHES.append(_DISPATCH_PARSE := {})
_CACHES.append(_FILE_VOCAB := {})
_CACHES.append(_CLOSURE_VOCAB := {})


def _file_vocabulary(rel):
    """(`==`/`!=` literals, `.startswith` literals) of the DISPATCHER
    conditions of one Mojo source (`_dispatch_parse` over its definitions;
    an ordinary `metric == "euclidean"` is not one). Empty for a file with
    no dispatcher, so every lane shares the walks through it."""
    if rel not in _FILE_VOCAB:
        eq, sw = set(), set()
        try:
            text = _read(rel)
        except OSError:
            text = ""
        defs = _mojo_defs_for(rel) if ("==" in text or "!=" in text or "startswith" in text) else None
        for name, body in (defs[0].items() if defs else ()):
            parsed = _dispatch_parse(body)
            for row in parsed:
                _cond_vocab(row[4], eq, sw)
            if parsed:
                _DISPATCHER_NAMES.add(name)
        _FILE_VOCAB[rel] = (eq, sw)
    return _FILE_VOCAB[rel]


#: Every Mojo definition that dispatches on an operation string
#: (`_dispatch_parse` non-empty), filled by `_file_vocabulary`.
_DISPATCHER_NAMES = set()


def dispatcher_names():
    """The names of every operation-string dispatcher in the tree."""
    _dispatch_vocabulary()
    return _DISPATCHER_NAMES


_PASSED_CACHE = {}
_CACHES.append(_PASSED_CACHE)


def passed_operations(text):
    """The operation strings one Mojo text actually PASSES to a dispatcher
    (lane identity-attribution-2, 2026-11-01): a string literal that is an
    argument of a call of a dispatcher (`dispatcher_names`:
    `family_operation(model, "family_kmeans_fit", args, context)`), or the
    literal values of a variable that such a call is handed and that the text
    assigns only literals (`var route = "a" if c else "b"`). A literal the
    text merely spells (a table of operation names, an error message, a
    compared value) is not passed, and opens no branch. A text that cannot be
    read with certainty passes every identifier-shaped literal it holds (the
    old reading)."""
    hit = _PASSED_CACHE.get(text)
    if hit is not None:
        return hit
    if _mojo_scan(text) is None:
        out = frozenset(_mojo_export_refs(text))
        _PASSED_CACHE[text] = out
        return out
    code = _mojo_code_text(text)
    names = dispatcher_names()
    out = set()
    for m in re.finditer(r"(?<![\w.])([A-Za-z_]\w*)\s*(?:\[[^\]\n]*\])?\s*\(", code):
        if m.group(1) not in names:
            continue
        before = code[max(0, m.start() - 16):m.start()]
        if re.search(r"\b(?:def|fn)\s+$", before):
            continue
        depth, k = 1, m.end()
        while k < len(code) and depth:
            depth += {"(": 1, ")": -1}.get(code[k], 0)
            k += 1
        for arg in _split_args(code[m.end():k - 1]):
            arg = re.sub(r"^\s*[A-Za-z_]\w*\s*=(?!=)", "", arg).strip()
            lit = re.fullmatch(r'(?:String\(\s*)?"([^"\\\n]*)"(?:\s*\))?', arg)
            if lit:
                out.add(lit.group(1))
            elif re.fullmatch(r"[A-Za-z_]\w*", arg):
                for value in re.findall(r"(?<![\w.])%s\s*(?::\s*String\s*)?=(?!=)\s*([^\n]*)" % re.escape(arg), code):
                    literals = re.findall(r'"([^"\\\n]*)"', value)
                    rest = re.sub(r'"[^"\\\n]*"|\bString\b|\bif\b|\belse\b|[()]', " ", value)
                    if literals and not re.search(r"[+\[]", rest):
                        out.update(literals)
    out = frozenset(o for o in out if _MOJO_FULL_IDENT_RE.match(o))
    _PASSED_CACHE[text] = out
    return out


def _cond_vocab(tree, eq, sw):
    if tree[0] == "atom":
        (sw if tree[1] == "sw" else eq).add(tree[2])
    else:
        for sub in tree[1:]:
            _cond_vocab(sub, eq, sw)


def _vocab_triple(eq, sw):
    return (frozenset(eq), frozenset(sw), frozenset({lit[:k] for lit in eq | sw for k in range(len(lit) + 1)}))


def _closure_vocabulary(src):
    """`_dispatch_vocabulary` restricted to the build's import closure of one
    binding source: every condition a walk from it can read."""
    if src not in _CLOSURE_VOCAB:
        eq, sw = set(), set()
        for rel in _mojo_closure([src]):
            e, w = _file_vocabulary(rel)
            eq |= e
            sw |= w
        prefixes = {lit[:k] for lit in eq | sw for k in range(len(lit) + 1)}
        _CLOSURE_VOCAB[src] = (frozenset(eq), frozenset(sw), frozenset(prefixes))
    return _CLOSURE_VOCAB[src]


def _cond_parse(text, var):
    """The condition `text` as a tree over comparisons of `var`
    (('atom', kind, literal), ('not', t), ('and'|'or', a, b)), or None when it
    holds anything else (then the branch is live)."""
    atoms, out, pos = [], [], 0
    for m in _DISPATCH_ATOM_RE.finditer(text):
        v = m.group("v1") or m.group("v2") or m.group("v3")
        if v != var:
            continue
        out.append(text[pos:m.start()])
        if m.group("l3") is not None:
            atoms.append(("sw", m.group("l3")))
        else:
            atoms.append((m.group("op1") or m.group("op2"), m.group("l1") if m.group("l1") is not None
                          else m.group("l2")))
        out.append(f" @{len(atoms) - 1} ")
        pos = m.end()
    out.append(text[pos:])
    tokens = re.findall(r"@\d+|\(|\)|[A-Za-z_]\w*|\S", "".join(out))
    if not atoms or any(t not in ("(", ")", "and", "or", "not") and not t.startswith("@") for t in tokens):
        return None
    k = [0]

    def expr():
        node = term()
        while k[0] < len(tokens) and tokens[k[0]] == "or":
            k[0] += 1
            node = ("or", node, term())
        return node

    def term():
        node = factor()
        while k[0] < len(tokens) and tokens[k[0]] == "and":
            k[0] += 1
            node = ("and", node, factor())
        return node

    def factor():
        if k[0] >= len(tokens):
            raise ValueError("condition ends early")
        t = tokens[k[0]]
        k[0] += 1
        if t == "not":
            return ("not", factor())
        if t == "(":
            node = expr()
            if k[0] >= len(tokens) or tokens[k[0]] != ")":
                raise ValueError("unbalanced")
            k[0] += 1
            return node
        if t.startswith("@"):
            kind, lit = atoms[int(t[1:])]
            return ("atom", kind, lit)
        raise ValueError(t)
    try:
        tree = expr()
    except ValueError:
        return None
    return tree if k[0] == len(tokens) else None


def _cond_value(tree, value, stem=False):
    """True, False or None (unknown) for `tree` when the variable holds
    `value`, or, with `stem`, some string starting with `value`."""
    kind = tree[0]
    if kind == "atom":
        _, op, lit = tree
        if op == "sw":
            if value.startswith(lit):
                return True
            return None if stem and lit.startswith(value) else False
        if stem:
            eq = None if lit.startswith(value) else False
        else:
            eq = value == lit
        return eq if op == "==" else (None if eq is None else not eq)
    if kind == "not":
        v = _cond_value(tree[1], value, stem)
        return None if v is None else not v
    a, b = _cond_value(tree[1], value, stem), _cond_value(tree[2], value, stem)
    if kind == "and":
        return False if a is False or b is False else (True if a and b else None)
    return True if a is True or b is True else (False if a is False and b is False else None)


def _cond_literals(tree, out):
    if tree[0] == "atom":
        out.add(tree[2])
    else:
        for sub in tree[1:]:
            _cond_literals(sub, out)
    return out


def _branch_live(tree, ops):
    """Can any operation of `ops`, or an operation it does not name, enter a
    branch guarded by `tree`."""
    unnamed = _cond_value(tree, "\0")         # a string no literal of the condition equals or starts
    if unnamed is not False:
        return True
    for lit in _cond_literals(tree, set()):
        for o in ([lit] if lit in ops.names else []):
            if _cond_value(tree, o) is not False:
                return True
        if ops.starting_with(lit) and any(_cond_value(tree, o) is not False
                                          for o in ops.names if o.startswith(lit)):
            return True
    for s in ops.stems:
        if _cond_value(tree, s, stem=True) is not False or _cond_value(tree, s) is not False:
            return True
    return False


_PY_ARG_INIT_RE = r"String\(\s*(?:py\s*=\s*)?[A-Za-z_]\w*\s*\[\s*\d+\s*\]\s*\)"


def _dispatch_parse(text):
    """The dispatch structure of one Mojo definition text (or several joined):
    [(first line, last line + 1, body start, var, condition tree)] for every
    `if`/`elif` over a dispatcher variable (`_dispatch_vars`), or [] when the
    text has none or cannot be read with certainty. Memoized by text."""
    hit = _DISPATCH_PARSE.get(text)
    if hit is not None:
        return hit
    out = []
    code = _mojo_code_text(text)
    scanned = _mojo_scan(code)
    if scanned is not None and ("==" in code or "!=" in code or "startswith" in code):
        dvars = _dispatch_vars(code)
        if dvars:
            lines = [line for line, _ in scanned]
            conts = [c for _, c in scanned]
            n = len(lines)
            for i in range(n):
                if conts[i]:
                    continue
                m = _DISPATCH_HEAD_RE.match(lines[i])
                if not m:
                    continue
                indent = len(m.group("indent").expandtabs())
                j = i + 1
                while j < n and conts[j]:
                    j += 1
                head = " ".join([m.group("rest")] + [lines[t].strip() for t in range(i + 1, j)])
                cond, tail = _split_colon(head)
                if cond is None:
                    continue
                trees = [(v, _cond_parse(cond, v)) for v in dvars if re.search(r"\b%s\b" % re.escape(v), cond)]
                trees = [(v, t) for v, t in trees if t is not None]
                if len(trees) != 1:
                    continue             # no dispatcher variable, or two at once: live
                var, tree = trees[0]
                if tail.strip():
                    end = j              # `if cond: stmt` on one line
                else:
                    end = j
                    while end < n:
                        line = lines[end]
                        if not conts[end] and line.strip() and \
                                len(line) - len(line.lstrip(" \t")) <= indent:
                            break
                        end += 1
                out.append((i, end, j, var, tree, tail.strip()))
    _DISPATCH_PARSE[text] = out
    return out


def _split_colon(head):
    """(condition, text after the statement's colon) of an `if` head, the
    colon at bracket depth zero outside strings; (None, None) when absent."""
    depth, quote = 0, None
    for k, c in enumerate(head):
        if quote:
            if c == quote:
                quote = None
            continue
        if c in "\"'":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == ":" and depth == 0:
            return head[:k], head[k + 1:]
    return None, None


def _dispatch_vars(code):
    """The dispatcher variables of one definition's code text: compared with
    two or more different literals, and either a Python argument read once
    (`var v = String(t[i])`, never assigned again) or a `String` parameter
    every Mojo call site of the function hands an admissible value
    (`_string_param_admissible`)."""
    lits = {}
    for m in _DISPATCH_ATOM_RE.finditer(code):
        v = m.group("v1") or m.group("v2") or m.group("v3")
        lits.setdefault(v, set()).add(m.group("l1") if m.group("l1") is not None else
                                      m.group("l2") if m.group("l2") is not None else "^" + m.group("l3"))
    out = set()
    for v, seen in lits.items():
        if v == _door_routes.DOOR_VAR:
            # The operation name of the door call that reached this text: tools/door_routes.py writes the
            # variable only where it has resolved the branch for every operation (`_door_view`).
            out.add(v)
            continue
        if len(seen) < 2:
            continue
        assigned = re.findall(r"(?<![\w.])%s\s*(?:[+\-*/%%|&^]?=)(?!=)" % re.escape(v), code)
        decl = re.findall(r"\bvar\s+%s\s*(?::\s*String\s*)?=\s*([^\n]*)" % re.escape(v), code)
        if decl:
            if len(decl) == 1 and len(assigned) == 1 and re.fullmatch(_PY_ARG_INIT_RE, decl[0].strip()):
                out.add(v)
            continue
        if assigned:
            continue
        for fn_name, index in _string_params(code, v):
            if _string_param_admissible(fn_name, v, index):
                out.add(v)
    return out


def _string_params(code, var):
    """(function name, positional index) for every `def` in `code` that takes
    `var: String` as a parameter."""
    out = []
    for m in re.finditer(r"^[ \t]*(?:fn|def)\s+([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*\(", code, re.M):
        depth, k = 1, m.end()
        while k < len(code) and depth:
            depth += {"(": 1, ")": -1}.get(code[k], 0)
            k += 1
        params = _split_args(code[m.end():k - 1])
        for index, p in enumerate(params):
            if re.fullmatch(r"(?:var\s+|read\s+|owned\s+)?%s\s*:\s*String\s*" % re.escape(var), p.strip()):
                out.append((m.group(1), index))
    return out


def _split_args(text):
    """Top-level comma split of an argument or parameter list."""
    out, depth, quote, cur = [], 0, None, []
    for c in text:
        if quote:
            cur.append(c)
            if c == quote:
                quote = None
            continue
        if c in "\"'":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            out.append("".join(cur))
            cur = []
            continue
        cur.append(c)
    if "".join(cur).strip():
        out.append("".join(cur))
    return out


_PARAM_ADMISSIBLE = {}
_CACHES.append(_PARAM_ADMISSIBLE)
_MOJO_CALLERS = None


def _mojo_call_sites(fn_name):
    """[(file, caller code text, argument texts)] for every call of
    `fn_name(...)` in the tree's Mojo sources (any file: a name defined twice
    is judged over the call sites of both)."""
    global _MOJO_CALLERS
    if _MOJO_CALLERS is None:
        _MOJO_CALLERS = {}
        for rel in sorted(tracked_files()):
            if rel.endswith(".mojo"):
                try:
                    _MOJO_CALLERS[rel] = _mojo_code_text(_read(rel))
                except OSError:
                    continue
    out = []
    pat = re.compile(r"(?<![\w.])%s\s*\(" % re.escape(fn_name))
    for rel, code in _MOJO_CALLERS.items():
        if fn_name not in code:
            continue
        for m in pat.finditer(code):
            before = code[max(0, m.start() - 16):m.start()]
            if re.search(r"\b(?:def|fn)\s+$", before):
                continue                 # the definition itself
            depth, k = 1, m.end()
            while k < len(code) and depth:
                depth += {"(": 1, ")": -1}.get(code[k], 0)
                k += 1
            start = code.rfind("\ndef ", 0, m.start())
            start2 = code.rfind("\nfn ", 0, m.start())
            caller = code[max(start, start2, 0):k]
            out.append((rel, caller, _split_args(code[m.end():k - 1])))
    return out


def _string_param_admissible(fn_name, var, index, seen=None):
    """Does EVERY Mojo call site of `fn_name` pass, as its `var: String`
    parameter (position `index` or keyword `var`), a value the operation set
    accounts for: a string literal, a variable the caller assigns only
    literals or a Python argument (`String(t[i])`), or a `String` parameter of
    the caller that is itself admissible. Anything else (a concatenation, a
    call's result, a field) is refused, and the function is not narrowed."""
    key = (fn_name, var, index)
    if key in _PARAM_ADMISSIBLE:
        return _PARAM_ADMISSIBLE[key]
    seen = set() if seen is None else seen
    if key in seen:
        return True                      # a cycle passes nothing new
    seen.add(key)
    ok = True
    for _rel, caller, args in _mojo_call_sites(fn_name):
        if _MOJO_MAIN_RE.search(_MOJO_CALLERS.get(_rel, "")) or not _in_some_binding(_rel):
            # A program with its own `main`, or a source no binding's build
            # closure holds (a checks/ compile probe), runs in no lane.
            continue
        arg = None
        for a in args:
            km = re.match(r"\s*%s\s*=(?!=)(.*)$" % re.escape(var), a, re.S)
            if km:
                arg = km.group(1)
        if arg is None:
            positional = [a for a in args if not re.match(r"\s*[A-Za-z_]\w*\s*=(?!=)", a)]
            if any(a.strip().startswith("*") for a in args) or index >= len(positional):
                ok = False
                break
            arg = positional[index]
        arg = arg.strip()
        if re.fullmatch(r'"[^"\\\n]*"', arg) or re.fullmatch(r"String\(\s*\"[^\"\\\n]*\"\s*\)", arg) \
                or re.fullmatch(_PY_ARG_INIT_RE, arg):
            continue
        if not re.fullmatch(r"[A-Za-z_]\w*", arg):
            ok = False
            break
        decls = re.findall(r"\bvar\s+%s\s*(?::\s*String\s*)?=\s*([^\n]*)" % re.escape(arg), caller)
        assigns = re.findall(r"(?<![\w.])%s\s*=(?!=)\s*([^\n]*)" % re.escape(arg), caller)
        values = decls + [a for a in assigns if a not in decls]
        if values:
            literal = r'\s*(?:"[^"\\\n]*"|String\(\s*"[^"\\\n]*"\s*\))\s*'
            if all(re.fullmatch(_PY_ARG_INIT_RE, v.strip()) or re.fullmatch(
                    r"{0}(?:if .+ else{0})*".format(literal), v.strip()) for v in values):
                continue
            ok = False
            break
        params = _string_params(caller, arg)
        if params and all(_string_param_admissible(f, arg, i, seen) for f, i in params):
            continue
        ok = False
        break
    _PARAM_ADMISSIBLE[key] = ok
    return ok


_BINDING_HELD = None


def _in_some_binding(rel):
    """Is `rel` in the compiled closure of some binding build script
    (`tools/lane_map_import_graph.py`, the build's own walk). A path the
    tree does not track is answered True: unknown is never "runs nowhere"."""
    global _BINDING_HELD
    if rel not in tracked_files():
        return True
    if _BINDING_HELD is None:
        import lane_map_import_graph
        held = set()
        for name in lane_map_import_graph.build_scripts():
            closure, _ = lane_map_import_graph.binding_closure(name)
            held |= set(closure or ())
        _BINDING_HELD = frozenset(held)
    return rel in _BINDING_HELD


def dispatch_view(text, ops):
    """(text, kept) for one Mojo definition text read for a lane whose
    operations are `ops`: the text with every dead dispatcher branch's body
    blanked and every dispatcher condition's literals removed, and the tuple
    of branch decisions (empty when the text dispatches on nothing). The
    text is returned unchanged when it has no dispatcher."""
    parsed = _dispatch_parse(text)
    if not parsed:
        return text, ()
    code = _mojo_code_text(text).split("\n")
    kept = []
    for first, end, body, var, tree, inline in parsed:
        live = _branch_live(tree, ops)
        kept.append(live)
        head = re.match(r"^([ \t]*)", code[first]).group(1)
        kw = "if" if code[first].lstrip().startswith("if") else "elif"
        code[first] = f"{head}{kw} True:" + ((" " + inline if live else " pass") if inline else "")
        for t in range(first + 1, body):
            code[t] = ""
        if not live and not inline:
            for t in range(body, end):
                code[t] = ""
            # a dead branch keeps a statement, so the block still parses
            code[first] += " pass"
    return "\n".join(code), tuple(kept)


def _mojo_symbol_reach(pending, names=None, refs=None, ops=None, passed=None):
    """(files reached by name, files to close over whole) for imported
    symbols `pending` [(file, name)], followed DEFINITION BY DEFINITION.

    Native doors can contain several layers of helpers; the old one-hop
    limit made the next layer's unrelated imports dependencies of every
    caller. Follow named definitions to a fixed point instead. Overloads,
    all struct methods and module residue remain included by
    `_mojo_symbol_step`. Unknown definitions, module objects, star imports
    and unreadable syntax retain the whole-file fallback. `lane_sources`
    additionally closes the trait/conformer edges for every file read by
    name, including these deeper helpers."""
    reached, whole, seen = set(), set(), set()
    stack = list(pending)
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        step = None if node[1] is None else _mojo_symbol_step(node[0], node[1], ops)
        if step is None:
            whole.add(node[0])
            continue
        reached.add(node[0])
        key = node if ops is None else _SYMBOL_KEY.get((node[0], node[1], ops), node)
        if names is not None:
            names.update(_SYMBOL_NAMES.get(key, ()))
        if refs is not None:
            refs.update(_SYMBOL_REFS.get(key, ()))
        if passed is not None:
            passed.update(_SYMBOL_PASSED.get(key, ()))
        stack.extend(step)
    return reached, whole


@_by_path
def _mojo_blocks_for(rel):
    """`_mojo_blocks` of one file, memoized: a binding is asked for its blocks
    once per distinct set of exports a lane's door calls."""
    return _mojo_blocks(_read(rel))


@_by_path
def _mojo_import_symbols(rel):
    """symbol -> the file it is imported from, for one Mojo source, including
    the parenthesized multi-line form the bindings use."""
    targets, _whole = _mojo_import_targets(rel)
    # Keep the local alias, which is what callers actually write. The target
    # reader also preserves the original name for per-definition traversal.
    return {local: {file for file, _name in nodes} for local, nodes in targets.items()}


@_by_path
def _binding_exports(rel):
    """export name -> the binding function implementing it, from the
    `module.def_function[impl]("name")` registrations a binding ends with.

    THE IMPL MAY BE PARAMETRIZED. `def_function[forest_prepare_gpu_binding[True]]`
    and `def_function[rf_classifier_fit_binding[False]]` are the ordinary
    spelling in the forest bindings, and requiring a bare identifier dropped 35
    exports across five bindings, among them `rf_classifier_fit`,
    `et_classifier_fit` and `forest_prepare_gpu`. A dropped export is not a
    wide answer: the lane still HITS other exports, so the per-export branch
    runs and the dropped export's whole tree is simply absent."""
    try:
        text = _read(rel)
    except OSError:
        return {}
    return {name: impl for name, (impl, _params) in registered_functions(text).items()}


_PUBLISH_CALL_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*publish[A-Za-z0-9_]*\s*(?:\[([^\]\n]*)\])?\s*\(([^()]*)\)")


@_by_path
def _published_entries(rel):
    """The top-level definitions of a binding that it PUBLISHES FOR NATIVE
    CALLERS: every function or struct of the file named in the parameters or
    arguments of a `<...>publish<...>[...](...)` call, as
    `gbdt_entry_publish["..."]("cpu", gbdt_host_entry_v1)` and
    `gbdt_member_publish_image[_GbdtMemberHostImage]("cpu")` in
    bindings/_mojolearn_gbdt_host.mojo.

    A published entry is an export with no Python name. `_binding_exports`
    reads `def_function` registrations only, so when gradient boosting's
    predict moved from the `gbdt_predict` export to the image's native entry
    (9c65b76827), `gbdt/gbdt_host_predict.mojo` lost every gbdt lane and kept
    only the saved-model route (`hf-checkpoint`). Comments and string literals
    are not read. Only definitions of the binding's OWN file count: a
    publisher the binding imports and calls with no local definition
    (`linear_member_publish(mode, vendor, publisher)`) publishes an entry this
    reader does not follow."""
    defs = _mojo_defs_for(rel)
    if defs is None:
        return frozenset()
    code = "".join(m.group("code") or " " for m in _MOJO_TOKEN_RE.finditer(_read(rel)))
    out = set()
    for match in _PUBLISH_CALL_RE.finditer(code):
        for part in match.groups():
            out.update(n for n in _MOJO_IDENT_RE.findall(part or "") if n in defs[0])
    return frozenset(out)


@_by_path
def _delegated_exports(rel):
    """export name -> (file, impl) for the exports a binding registers through
    a function it IMPORTS: `bindings/_mojolearn_x_trees.mojo` calls
    `bindings.xtrees_api_pyapi_door.register(module)`, which holds 87
    `m.def_function[impl]("name")` lines. `_binding_exports` reads the
    binding's own file only, so those exports were invisible to the per-export
    scan and reached a lane only through the whole closure of whatever else
    the lane called. Read from the registrar's own text; an export the
    binding also registers itself stays the binding's."""
    out = {}
    targets, _ = _mojo_import_targets(rel)
    for nodes in targets.values():
        for f, name in nodes:
            if name is None or not f.endswith(".mojo"):
                continue
            defs = _mojo_defs_for(f)
            if defs is None:
                continue
            for export, (impl, _params) in registered_functions(defs[0].get(name, "")).items():
                out.setdefault(export, (f, impl))
    return out


def _binding_export_params(rel):
    """export name -> the identifiers in its impl's PARAMETER list.

    `def_function[gemm_py[DevExec]]("x_decomp_gemm")` (lane/algos-decomp,
    2026-09-27) registers ONE generic entry point per executor: the
    arithmetic the export runs lives in the struct named in the brackets,
    which the binding imports, while `gemm_py`'s own body names only the
    trait. `_binding_exports` keeps the impl name alone, so without this the
    export reached the trait's declaration (x_decomp/exec_trait.mojo) and
    neither conforming executor (x_decomp/device.mojo, x_decomp/host.mojo),
    and `test_the_mojo_conformance_inversion_holds_over_the_whole_tree` named
    the gap. A literal parameter (`True`, `3`) resolves to no import and adds
    nothing."""
    try:
        text = _read(rel)
    except OSError:
        return {}
    return {name: params for name, (_impl, params) in registered_functions(text).items() if params}


def _is_module_init(name):
    """A binding's module init: `PyInit_*`, or the module body builder
    `build_<binding>` that the merged-bindings layout moved it into (the
    @export PyInit now lives in the build-time entries and merged roots that
    tools/merged_bindings.py writes)."""
    return name.startswith("PyInit_") or name.startswith("build__mojolearn")


def binding_additions(ref, path):
    """The export names a binding source's diff against `ref` ADDS, when the
    diff is ONLY additions; None otherwise.

    Only additions means: the text before the first top-level `fn`/`def` is
    unchanged; every block that existed is byte-identical (trailing blank
    lines aside) except the module init (`PyInit_*`), which may only GAIN
    `module.def_function[<new block>]("<name>")` lines; every added block is a
    new name; and no added name occurs as a word anywhere in the old text (so
    nothing that existed can now resolve to it). A binding that grows exports
    for new lanes (0.8.15: five byte-LM parallel-training exports) then does
    not select every lane that merely loads the binding."""
    old = _git_show(ref, path) if ref else None
    if old is None:
        return None
    try:
        new = _read(path)
    except OSError:
        return None
    ob, nb = _mojo_blocks(old), _mojo_blocks(new)

    def prelude(text):
        # The text before the first def, WITHOUT its prose: a module docstring
        # (a leading triple-quoted string) and `#` comment lines cannot move a
        # bit, and lane/algos-decomp's host binding reworded its docstring in
        # the same diff that added one export.
        m = re.search(r"^(?:fn|def)\s+[A-Za-z0-9_]+", text, re.M)
        head = text[:m.start()] if m else text
        head = re.sub(r'\A(\s*(#[^\n]*)?\n)*\s*("""|\'\'\')(.|\n)*?\3', "", head, count=1)
        return "\n".join(line for line in head.splitlines() if not line.lstrip().startswith("#"))
    if not set(ob) <= set(nb):
        return None
    # THE PRELUDE MAY ONLY GAIN IMPORTED NAMES (2026-09-27). lane/algos-decomp
    # imported `geqrf_py, orgqr_py, als_cg_rows_py` for three new exports and
    # lane/algos-neighbors `gpr_predict_cov_host` for one, each as one more
    # line inside an existing parenthesized `from ... import (...)`. A line of
    # bare NEW names inside an open import list, or a whole
    # `from pkg.mod import a, b` line of new names, binds names nothing old
    # can resolve to; anything else in the prelude is a real change.
    pold, pnew = prelude(old).splitlines(), prelude(new).splitlines()
    imported, open_import, j = set(), False, 0
    one_line = re.compile(r"^from\s+([\w.]+)\s+import\s+(([A-Za-z_]\w*\s*,\s*)*[A-Za-z_]\w*)$")
    for line in pnew:
        stripped = line.strip()
        now = one_line.match(stripped)
        was = one_line.match(pold[j].strip()) if j < len(pold) else None
        now_names = {n.strip() for n in now.group(2).split(",")} if now else set()
        was_names = {n.strip() for n in was.group(2).split(",")} if was else set()
        if j < len(pold) and line == pold[j]:
            j += 1                           # an old line, in order
        elif now and was and now.group(1) == was.group(1) and was_names < now_names:
            # `from m import a` became `from m import b, a`: the same module,
            # every old name kept, the rest new names.
            imported |= now_names - was_names
            j += 1
        elif stripped:
            names_line = re.match(r"^([A-Za-z_]\w*\s*,\s*)*[A-Za-z_]\w*\s*,?$", stripped)
            from_line = re.match(r"^from\s+[\w.]+\s+import\s+(([A-Za-z_]\w*\s*,\s*)*[A-Za-z_]\w*)$",
                                 stripped)
            if open_import and names_line:
                imported |= {n.strip() for n in stripped.rstrip(",").split(",")}
            elif not open_import and from_line:
                imported |= {n.strip() for n in from_line.group(1).split(",")}
            else:
                return None                  # a prelude line that is not new imported names
        if re.match(r"^from\s+[\w.]+\s+import\s*\($", stripped):
            open_import = True
        elif open_import and ")" in stripped:
            open_import = False
    if j != len(pold):
        return None                          # an old prelude line changed or moved
    added = set(nb) - set(ob)
    for name in added | imported:
        if re.search(r"\b%s\b" % re.escape(name), old):
            return None
    def trimmed(body):
        # A block runs to the next top-level def, so the comment banner that
        # FOLLOWED a block moves to whatever block is inserted after it.
        # Trailing blank and comment lines are not the block's code.
        lines = body.rstrip().splitlines()
        while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("#")):
            lines.pop()
        return "\n".join(lines)

    exports = set()
    # the module init last: its new def_function lines may name what an import between blocks gained
    for name, body in sorted(ob.items(), key=lambda kv: _is_module_init(kv[0])):
        if trimmed(nb[name]) == trimmed(body):
            continue
        if not _is_module_init(name):
            # AN IMPORT BETWEEN BLOCKS MAY ONLY GAIN NAMES (2026-10-13). _mojolearn_x_decomp.mojo has import lines
            # after its first def, so they sit inside a block; `from m import a, b` becoming `from m import a, b, c`
            # there binds a new name nothing old can resolve to, exactly the prelude rule above. Every other line of
            # the block must be unchanged and in place.
            olines, nlines = trimmed(body).splitlines(), trimmed(nb[name]).splitlines()
            if len(olines) != len(nlines):
                return None
            for was_l, now_l in zip(olines, nlines):
                if was_l == now_l:
                    continue
                now, was = one_line.match(now_l.strip()), one_line.match(was_l.strip())
                if not (now and was and now.group(1) == was.group(1)):
                    return None
                now_names = {n.strip() for n in now.group(2).split(",")}
                was_names = {n.strip() for n in was.group(2).split(",")}
                if not was_names < now_names:
                    return None
                for new_name in now_names - was_names:
                    if re.search(r"\b%s\b" % re.escape(new_name), old):
                        return None
                    imported.add(new_name)
            continue
        olines = trimmed(body).splitlines()
        nlines = trimmed(nb[name]).splitlines()
        it = iter(nlines)
        if not all(any(line == cand for cand in it) for line in olines):
            return None                      # an old line changed or moved
        extra = list(nlines)
        for line in olines:
            extra.remove(line)
        for line in extra:
            # `module.def_function[f]("x")`, `m.def_function[f]("x")` and the
            # parametric `m.def_function[f[DevExec]]("x")`; `f` must be a
            # block this diff added or a name its prelude newly imported, and
            # "x" must not have been an export already.
            registration = sole_registration(line)
            if not line.strip():
                continue
            if registration is None or registration.impl not in added | imported:
                return None
            if registration.name in registered_functions(old):
                return None
            exports.add(registration.name)
    return exports


#: Calls that RESOLVE a binding by name, and the assignment targets that hold
#: one. `_backend.binding("_mojolearn_rf")`, `self._bind("_mojolearn")`,
#: `load_host_module(basename)`, `_BINDING = "_mojolearn_rf"`.
# ------------------------------------------- Mojo edits, definition by definition
#
# lane/lane-select-mojo (2026-10-12). A changed .mojo file used to select every
# lane whose binding reaches it: lane/apple-holes edited MinCovDet, chi2 and
# GaussianMixture and got 463 of 507 lanes, because x_decomp/kit.mojo,
# device.mojo and exec_trait.mojo are in every x_decomp lane's closure and
# mixture/checks/mstep.mojo in every lane that reaches the mixture tree. A
# function body runs only where it is called, so an edit to one is about the
# lanes whose exports reach it. Python files have had this since 2026-09-27
# (`python_edit_lanes`); this is the Mojo analogue, built the conservative way:
#
#   * WHAT CHANGED is read per top-level definition (fn/def, struct/trait,
#     module comptime/alias/var), and per METHOD inside a struct or trait.
#     Old and new texts are compared unit by unit (comment-only lines aside).
#     Module-level text that is no definition and no import (a `comptime
#     assert`, a stray statement), a change to a module init (`PyInit_*`), a
#     changed star import or anything the scanner cannot read with certainty
#     (an unclosed string or bracket, an odd indent) keeps the whole file.
#   * A CHANGED IMPORT changes what its names mean, so every definition whose
#     text names a local the imports bound differently is changed too.
#   * THE GRAPH is text: an identifier in a definition's text that equals a
#     definition name in its own file or in any file it imports (followed
#     through re-exports and aliases) is an edge. A struct or trait reached
#     reaches its header; a method of it is reached when its name appears in
#     the text of anything reached (dunders and `write_to`/`write_repr_to`
#     always: the language calls them by itself). Over-approximate by design.
#   * THE ROOTS are a lane's exports (`recorded_seeds` in `lane_sources`): the
#     impl `m.def_function[impl]("export")` registers and its parameters. A lane
#     that reaches the file through a binding whose exports it does not call
#     (the whole-closure fallback), through a trait conformer or a build shim,
#     or through an export whose impl cannot be resolved, keeps the old
#     whole-file rule, and the reason says how many lanes did.

MOJO_EDIT_WHY = {}

_MOJO_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MOJO_FULL_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_MOJO_REF_CACHE = {}
_MOJO_TOKEN_RE = re.compile(
    r'(?P<triple>"""(?:\\.|[^\\])*?"""|\'\'\'(?:\\.|[^\\])*?\'\'\')'
    r'|(?P<comment>#[^\n]*)'
    r'|"(?P<str>(?:\\.|[^"\\\n])*)"|\'(?P<sstr>(?:\\.|[^\'\\\n])*)\''
    r'|(?P<code>[^"\'#]+)', re.S)


def _mojo_export_refs(text):
    """The names a Mojo text can RUN as another binding's export (2026-10-24).

    Native owners reach a compiled export by name: an entry table or lookup
    holds the export as a whole string literal (`_need(entries, "qn_sigmoid")`,
    `_kernel_entry("qn_fit", context)`), a module attribute names it
    (`module.qn_fit(...)`), or code calls it (`qn_fit(...)`, `qn_fit[...]`).
    Those are the call sites. A word in a comment or docstring, inside a longer
    message (`"qn_sigmoid: params must contain n_rows"`), a definition's own
    name or a keyword argument runs nothing: matching every identifier of a
    reached file made the fixed point below take any export whose name a
    docstring mentioned, and glm/host/qn_oracle.mojo selected mamba1 and
    transformer through `_mojolearn_estimators_host`'s export list in prose.
    A text the scanner cannot read with certainty keeps every identifier."""
    hit = _MOJO_REF_CACHE.get(text)
    if hit is not None:
        return hit
    refs, code, covered = set(), [], 0
    for match in _MOJO_TOKEN_RE.finditer(text):
        covered += match.end() - match.start()
        literal = match.group("str")
        if literal is None:
            literal = match.group("sstr")
        if literal is not None:
            if _MOJO_FULL_IDENT_RE.match(literal):
                refs.add(literal)
            code.append(" ")
        elif match.group("code") is not None:
            code.append(match.group("code"))
        else:
            code.append(" ")            # a comment or a docstring/block literal: prose
    if covered != len(text):
        # an unterminated string or docstring: not read with certainty
        out = frozenset(_MOJO_IDENT_RE.findall(text))
        _MOJO_REF_CACHE[text] = out
        return out
    flat = "".join(code)
    for match in re.finditer(r"(\.\s*)?\b([A-Za-z_][A-Za-z0-9_]*)\b(\s*[(\[])?", flat):
        dotted, name, called = match.group(1), match.group(2), match.group(3)
        if dotted:
            refs.add(name)
            continue
        if not called:
            continue
        before = flat[max(0, match.start() - 16):match.start()]
        if re.search(r"\b(?:def|fn|struct|trait|comptime|alias)\s+$", before):
            continue
        refs.add(name)
    out = frozenset(refs)
    _MOJO_REF_CACHE[text] = out
    return out
_MOJO_DEF_RE = re.compile(r"^(?:fn|def)\s+([A-Za-z_][A-Za-z0-9_]*)")
_MOJO_TYPE_RE = re.compile(r"^(?:struct|trait)\s+([A-Za-z_][A-Za-z0-9_]*)")
_MOJO_VALUE_RE = re.compile(r"^(?:comptime|alias|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:[:=\[]|$)")
_MOJO_NOT_A_NAME = frozenset({"if", "for", "while", "assert", "elif", "else"})
#: Methods the language calls without the caller writing their name: every
#: dunder (construction, copy, move, destruction, operators, iteration) and
#: the `Writable` pair `print`/`String(...)` call.
_MOJO_IMPLICIT_METHODS = frozenset({"write_to", "write_repr_to"})


def _mojo_scan(text):
    """[(line, cont)] for a Mojo source, `cont` True when the line begins
    inside a string or an open bracket (or after a backslash), so it belongs
    to the statement above it whatever its indent. None when the text cannot
    be read with certainty: a bracket closes below zero, a one-quote string
    runs past its line, or a string or bracket is still open at the end."""
    out, depth, quote, backslash = [], 0, None, False
    for line in text.splitlines():
        out.append((line, depth > 0 or quote is not None or backslash))
        backslash = False
        i, n = 0, len(line)
        while i < n:
            c = line[i]
            if quote:
                if c == "\\":
                    i += 2
                    continue
                if line.startswith(quote, i):
                    i += len(quote)
                    quote = None
                    continue
                i += 1
                continue
            if c == "#":
                break
            if line.startswith('"""', i) or line.startswith("'''", i):
                quote = line[i:i + 3]
                i += 3
                continue
            if c in "\"'":
                quote = c
            elif c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
                if depth < 0:
                    return None
            i += 1
        if quote in ('"', "'"):
            return None
        if quote is None and depth == 0 and line.split("#", 1)[0].rstrip().endswith("\\"):
            backslash = True
    if depth or quote or backslash:
        return None
    return out


def _mojo_statements(scanned, indent):
    """Group scanned lines into statements that begin at exactly `indent`
    columns: [(first line, [(line, cont)])]. Blank lines and comment-only lines that
    do not continue a string or bracket are dropped (they compile to nothing).
    None when a line that starts a statement sits at an indent other than
    `indent` before any statement began, or shallower than `indent`."""
    out = []
    for line, cont in scanned:
        stripped = line.strip()
        if not cont and (not stripped or stripped.startswith("#")):
            continue
        lead = len(line) - len(line.lstrip(" \t"))
        if not cont and lead == indent:
            out.append((stripped, [(line.rstrip(), cont)]))
            continue
        if not cont and lead < indent:
            return None
        if not out:
            return None
        out[-1][1].append((line.rstrip(), cont))
    return out


def _mojo_is_docstring(first):
    """A statement that is a bare string literal (a module or struct
    docstring): it compiles to nothing."""
    return re.match(r'^[rRbBuU]?(?:"""|\'\'\')', first) is not None


def _mojo_code_text(text):
    """`text` (one Mojo definition, or a whole source) with its comments and
    its DOCSTRINGS blanked, or `text` unchanged when it cannot be scanned with
    certainty.

    A NAME IN PROSE IS NOT AN EDGE (lane release-auto-reuse-2, 2026-10-31).
    The definition graph (`_MojoDefGraph`) joined a definition to every name
    its text spelled, so the docstring of
    `spectral/host/spectral_oracle.mojo:host_validate_connectivity_coo`
    ("`host_spectral_fit_predict_coo_keep` names the files") made the
    connectivity check call the spectral clustering fit, and through it
    `cluster/host/kmeans_oracle.mojo:host_fit_main`; a one-line edit to the
    k-means seeding then selected 432 of 513 lanes. A `#` comment and a
    statement-level string literal (a docstring: `_mojo_is_docstring`, which
    compiles to nothing) cannot name a definition: Mojo has no runtime lookup
    of a function by its spelling. Every OTHER string literal keeps its
    identifiers (the safe direction), and a text the scanner cannot read
    (`_mojo_scan` refuses unbalanced quotes or brackets) keeps all of them."""
    if _mojo_scan(text) is None:
        return text
    out, quote, depth, cont, blank = [], None, 0, False, False
    for line in text.splitlines():
        starts_statement = quote is None and depth == 0 and not cont
        cont = False
        chars, i, n = [], 0, len(line)
        while i < n:
            c = line[i]
            if quote:
                if c == "\\":
                    chars.append(" " if blank else line[i:i + 2])
                    i += 2
                    continue
                if line.startswith(quote, i):
                    chars.append(" " * len(quote) if blank else quote)
                    i += len(quote)
                    quote, blank = None, False
                    continue
                chars.append(" " if blank else c)
                i += 1
                continue
            if c == "#":
                break
            if line.startswith('"""', i) or line.startswith("'''", i):
                # a docstring: the first token of a statement, with only a
                # string prefix before it (`_mojo_is_docstring`)
                blank = starts_statement and re.fullmatch(r"\s*[rRbBuU]?", line[:i]) is not None
                quote = line[i:i + 3]
                chars.append(" " * 3 if blank else quote)
                i += 3
                continue
            if c in "\"'":
                quote, blank = c, False
            elif c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            chars.append(c)
            i += 1
        if quote is None and depth == 0 and "".join(chars).rstrip().endswith("\\"):
            cont = True
        out.append("".join(chars))
    return "\n".join(out)


def _mojo_import_bindings(stmt):
    """(local, module, original name or None, star) for one import statement's
    text; None when it is not one. `import a.b` binds `a`, `import a.b as c`
    binds `c`, `from m import x as y` binds `y` to m's `x`."""
    flat = " ".join(part.split("#", 1)[0] for part in stmt.splitlines())
    flat = flat.replace("(", " ").replace(")", " ")
    m = re.match(r"^\s*from\s+(\.*[A-Za-z_][\w.]*|\.+)\s+import\s+(.*)$", flat)
    if m:
        out = []
        for part in m.group(2).split(","):
            bits = part.split()
            if not bits:
                continue
            if bits[0] == "*":
                out.append(("*", m.group(1), None, True))
            elif len(bits) == 3 and bits[1] == "as":
                out.append((bits[2], m.group(1), bits[0], False))
            elif len(bits) == 1:
                out.append((bits[0], m.group(1), bits[0], False))
            else:
                return None
        return out
    m = re.match(r"^\s*import\s+(.*)$", flat)
    if m:
        out = []
        for part in m.group(1).split(","):
            bits = part.split()
            if len(bits) == 3 and bits[1] == "as":
                out.append((bits[2], bits[0], None, False))
            elif len(bits) == 1:
                out.append((bits[0].split(".")[0], bits[0], None, False))
            else:
                return None
        return out
    return None


def _mojo_units(text):
    """The definitions of one Mojo source, or None when it cannot be read
    with certainty.

    dict(top={name: (kind, [texts])}, methods={type: {method: [texts]}},
    residue=[texts], imports={local: set of (module, original)}, stars=set of
    modules). `kind` is "def", "type" (struct or trait: its texts are the
    HEADER, every member that is not a method) or "value". A name defined more
    than once (overloads) keeps every text, in order."""
    scanned = _mojo_scan(text)
    if scanned is None:
        return None
    stmts = _mojo_statements(scanned, 0)
    if stmts is None:
        return None
    top, methods, residue, imports, stars = {}, {}, [], {}, set()
    pending = []
    for first, pairs in stmts:
        lines = [ln for ln, _ in pairs]
        body = "\n".join(lines)
        if _mojo_is_docstring(first) and not pending:
            continue
        if first.startswith("@"):
            pending.append(body)
            continue
        deco, pending = pending, []
        whole = "\n".join(deco + [body])
        if first.startswith(("from ", "import ")) and not deco:
            bound = _mojo_import_bindings(body)
            if bound is None:
                return None
            for local, module, orig, star in bound:
                if star:
                    stars.add(module)
                else:
                    imports.setdefault(local, set()).add((module, orig))
            continue
        m = _MOJO_DEF_RE.match(first)
        if m:
            kind, texts = top.setdefault(m.group(1), ("def", []))
            if kind != "def":
                return None
            texts.append(whole)
            continue
        m = _MOJO_TYPE_RE.match(first)
        if m:
            name = m.group(1)
            if name in top:
                return None
            # The header line(s) are the statement's first line and the lines
            # that continue it; members start at the first non-continuation
            # line, at that line's indent.
            k = 1
            while k < len(pairs) and pairs[k][1]:
                k += 1
            head, rest = lines[:k], pairs[k:]
            header = deco + ["\n".join(head)]
            mine = {}
            starts = [ln for ln, cont in rest
                      if not cont and ln.strip() and not ln.strip().startswith("#")]
            if starts:
                member_indent = len(starts[0]) - len(starts[0].lstrip(" \t"))
                if member_indent == 0:
                    return None
                sub = _mojo_statements(rest, member_indent)
                if sub is None:
                    return None
                mdeco = []
                for mfirst, mpairs in sub:
                    mbody = "\n".join(ln for ln, _ in mpairs)
                    if _mojo_is_docstring(mfirst) and not mdeco:
                        continue
                    if mfirst.startswith("@"):
                        mdeco.append(mbody)
                        continue
                    mm = _MOJO_DEF_RE.match(mfirst)
                    if mm:
                        mine.setdefault(mm.group(1), []).append("\n".join(mdeco + [mbody]))
                    else:
                        header.extend(mdeco + [mbody])
                    mdeco = []
                header.extend(mdeco)
            top[name] = ("type", ["\n".join(header)])
            methods[name] = mine
            continue
        m = _MOJO_VALUE_RE.match(first)
        if m and m.group(1) not in _MOJO_NOT_A_NAME and not deco:
            kind, texts = top.setdefault(m.group(1), ("value", []))
            if kind != "value":
                return None
            texts.append(whole)
            continue
        residue.append(whole)
    if pending:
        residue.extend(pending)
    return dict(top=top, methods=methods, residue=residue, imports=imports, stars=stars)


def _mojo_unit_texts(units):
    """node -> its text, for every unit of a parsed file: ("t", name) for a
    top-level definition (a type's header), ("m", type, method) for a method."""
    out = {}
    for name, (_, texts) in units["top"].items():
        out[("t", name)] = "\n".join(texts)
    for name, ms in units["methods"].items():
        for meth, texts in ms.items():
            out[("m", name, meth)] = "\n".join(texts)
    return out


def mojo_changed_definitions(old_text, new_text):
    """(changed units, why) for one Mojo file's edit; units are ("t", name)
    and ("m", type, method). None for the units when the edit is not confined
    to named definitions, with `why` saying what kept the whole file. A new
    file (`old_text` None) changes every unit it defines."""
    new = _mojo_units(new_text)
    if new is None:
        return None, "the new text could not be read with certainty (a string or bracket left open, an odd indent)"
    old = _mojo_units(old_text) if old_text is not None else dict(
        top={}, methods={}, residue=list(new["residue"]), imports={}, stars=set(new["stars"]))
    if old is None:
        return None, "the old text could not be read with certainty (a string or bracket left open, an odd indent)"
    if old["residue"] != new["residue"]:
        return None, ("module-level text outside any definition or import changed (a comptime assert, "
                      "a decorator with no definition, a stray statement)")
    if old["stars"] != new["stars"]:
        return None, "a star import changed (every name it binds is unknown)"
    old_t, new_t = _mojo_unit_texts(old), _mojo_unit_texts(new)
    changed = {u for u in set(old_t) | set(new_t) if old_t.get(u) != new_t.get(u)}
    # A type whose kind flipped, or a name that moved between a type and a
    # function, is a changed top-level name either way.
    for name in set(old["top"]) | set(new["top"]):
        if old["top"].get(name, (None,))[0] != new["top"].get(name, (None,))[0]:
            changed.add(("t", name))
    rebound = {n for n in set(old["imports"]) | set(new["imports"])
               if old["imports"].get(n) != new["imports"].get(n)}
    # A NAME THAT IS GONE is not in the new graph, so nothing can reach it.
    # A top-level name removed changes what its unchanged users in this file
    # now resolve to (an import of the same name, say): they are rebound. A
    # method removed may leave a trait's default in its place for callers
    # whose text is unchanged: the type's header stands for it, so every
    # lane that reaches the type is selected.
    for unit in [u for u in changed if u not in new_t]:
        if unit[0] == "t":
            rebound.add(unit[1])
        elif ("t", unit[1]) in new_t:
            changed.add(("t", unit[1]))
    if rebound:
        for unit, text in new_t.items():
            if rebound & set(_MOJO_IDENT_RE.findall(text)):
                changed.add(unit)
    for unit in changed:
        if unit[0] == "t" and _is_module_init(unit[1]):
            return None, "the module init (PyInit_*) changed: what it registers reaches every export"
    return changed, ""


class _MojoDefGraph:
    """The name-level reference graph over the tree's Mojo sources, read once
    per `select` (so a test that seeds a file's text sees that text). Nodes
    are ("t", file, name) and ("m", file, type, method), and ("f", file) for a
    whole file `_mojo_units` cannot read: such a file is ONE node, reached by
    any identifier its text carries, so nothing behind it is lost."""

    def __init__(self):
        self._units, self._resolve, self._targets, self._idents = {}, {}, {}, {}
        self._closure, self._bindings, self._exported, self._file_idents = {}, {}, {}, {}

    def file_idents(self, rel):
        if rel not in self._file_idents:
            try:
                self._file_idents[rel] = frozenset(_MOJO_IDENT_RE.findall(_read(rel)))
            except OSError:
                self._file_idents[rel] = frozenset()
        return self._file_idents[rel]

    def units(self, rel):
        if rel not in self._units:
            try:
                self._units[rel] = _mojo_units(_read(rel))
            except OSError:
                self._units[rel] = None
        return self._units[rel]

    def bindings(self, rel):
        """local -> [(module, original)] over EVERY import in the file, the
        ones inside function bodies included."""
        if rel not in self._bindings:
            out = {}
            try:
                text = _read(rel)
            except OSError:
                text = ""
            text = re.sub(r"\(\s*([^()]*?)\s*\)", lambda m: m.group(1).replace("\n", " "), text, flags=re.S)
            for line in text.splitlines():
                bound = _mojo_import_bindings(line) if re.match(r"^\s*(?:from|import)\s", line) else None
                for local, module, orig, star in bound or ():
                    out.setdefault("*" if star else local, []).append((module, orig))
            self._bindings[rel] = out
        return self._bindings[rel]

    def exported(self, rel, name, seen=None):
        """The definitions `name` means when imported from `rel`: its own, or
        followed through `rel`'s imports (a package `__init__.mojo` re-exports)
        and star imports."""
        if seen is None:
            if (rel, name) not in self._exported:
                self._exported[(rel, name)] = self.exported(rel, name, set())
            return self._exported[(rel, name)]
        if (rel, name) in seen:
            return set()
        seen.add((rel, name))
        units = self.units(rel)
        if units is None:
            return {("f", rel)} if name in self.file_idents(rel) else set()
        if name in units["top"]:
            return {("t", rel, name)}
        out = set()
        bound = self.bindings(rel)
        for module, orig in bound.get(name, ()):
            if orig is None:
                continue
            for g in _mojo_module_files(module, rel, [orig]):
                out |= self.exported(g, orig, seen)
        for module, _ in bound.get("*", ()):
            for g in _mojo_module_files(module, rel, ["*"]):
                out |= self.exported(g, name, seen)
        return out

    def resolve(self, rel, ident):
        """The definitions an identifier written in `rel` can name: one of
        `rel`'s own, one any file it imports defines or re-exports, or the
        original of an alias it imported."""
        key = (rel, ident)
        if key not in self._resolve:
            out = set()
            units = self.units(rel)
            if units is None:
                if ident in self.file_idents(rel):
                    out.add(("f", rel))
            elif ident in units["top"]:
                out.add(("t", rel, ident))
            for g in _mojo_imports(rel):
                out |= self.exported(g, ident)
            for module, orig in self.bindings(rel).get(ident, ()):
                if orig is not None and orig != ident:
                    for g in _mojo_module_files(module, rel, [orig]):
                        out |= self.exported(g, orig)
            self._resolve[key] = out
        return self._resolve[key]

    def text(self, node):
        if node[0] == "f":
            try:
                return _read(node[1])
            except OSError:
                return ""
        units = self.units(node[1])
        if units is None:
            return ""
        if node[0] == "t":
            return "\n".join(units["top"].get(node[2], (None, []))[1])
        return "\n".join(units["methods"].get(node[2], {}).get(node[3], []))

    def _ops_for(self, node, ops):
        """`ops` restricted to the dispatcher conditions of `node`'s file, or
        None when the node is a whole file or its file has no dispatcher (the
        lane's operations then change nothing about it)."""
        if ops is None or node[0] == "f":
            return None
        e, w = _file_vocabulary(node[1])
        return ops.restricted(_vocab_triple(e, w)) if (e or w) else None

    def idents(self, node, ops=None):
        ops = self._ops_for(node, ops)
        key = node if ops is None else (node, ops)
        if key not in self._idents:
            text = self.text(node)
            if ops is not None:
                # THE LANE'S OPERATIONS (`dispatch_view`): a dispatcher branch no
                # operation of the lane can enter names nothing for it.
                text = dispatch_view(text, ops)[0]
            # A whole-file node keeps every identifier its text carries (see the
            # class docstring); a definition's edges come from its CODE only.
            code = text if node[0] == "f" else _mojo_code_text(text)
            self._idents[key] = frozenset(_MOJO_IDENT_RE.findall(code))
        return self._idents[key]

    def targets(self, node, ops=None):
        ops = self._ops_for(node, ops)
        key = node if ops is None else (node, ops)
        if key not in self._targets:
            out = set()
            for ident in self.idents(node, ops):
                out |= self.resolve(node[1], ident)
            out.discard(node)
            self._targets[key] = sorted(out)
        return self._targets[key]

    def roots(self, src, export):
        """The nodes one binding export starts from: its impl and the
        identifiers in the impl's parameter list, resolved in the binding
        source. Empty when the impl cannot be resolved."""
        impl = _binding_exports(src).get(export)
        if impl is None:
            return set()
        roots = set(self.resolve(src, impl))
        if not roots:
            return set()
        for name in _binding_export_params(src).get(export, ()):
            roots |= self.resolve(src, name)
        return roots

    def closure(self, src, export, ops=None):
        """node -> the node it was reached from (None for a root), for every
        node one export reaches; None when its roots cannot be resolved.
        With `ops` (the lane's `OperationSet`, `LANE_OPERATIONS`), a
        dispatcher's dead branches are not followed (`dispatch_view`)."""
        key = (src, export) if ops is None else (src, export, ops)
        if key in self._closure:
            return self._closure[key]
        roots = self.roots(src, export)
        if not roots:
            self._closure[key] = None
            return None
        parent, queue, mentioned, waiting = {}, [], set(), {}

        def visit(node, came):
            if node not in parent:
                parent[node] = came
                queue.append(node)

        for r in sorted(roots):
            visit(r, None)
        k = 0
        while k < len(queue):
            node = queue[k]
            k += 1
            if node[0] == "t":
                units = self.units(node[1])
                for meth in sorted((units or {}).get("methods", {}).get(node[2], {})):
                    m = ("m", node[1], node[2], meth)
                    if meth in mentioned or meth in _MOJO_IMPLICIT_METHODS or (
                            meth.startswith("__") and meth.endswith("__")):
                        visit(m, node)
                    else:
                        waiting.setdefault(meth, []).append((m, node))
            fresh = self.idents(node, ops) - mentioned
            mentioned |= fresh
            for ident in sorted(fresh):
                for m, owner in waiting.pop(ident, ()):
                    visit(m, owner)
            for t in self.targets(node, ops):
                visit(t, node)
        self._closure[key] = parent
        return parent


def _mojo_node_label(node):
    if node[0] == "f":
        return f"{node[1]} (whole file)"
    return f"{node[1]}:{node[2]}" if node[0] == "t" else f"{node[1]}:{node[2]}.{node[3]}"


# ------------------------------------------------- pandas-gated Mojo edits
# A GLUE EDIT BEHIND A PANDAS TYPE GATE (lane-select-glue-attribution,
# 2026-11-05). `bindings/classifier_public_lifecycle_door.mojo:_feature_names` runs
# after EVERY estimator fit (the shared public lifecycle providers call it), so
# the definition graph rightly reaches it from all 513 lanes. Its body opens
# with `if py_type(source) is not _pd_class("pandas.core.frame", "DataFrame"):
# return PythonObject(None)`, and everything after that line runs only for a
# pandas DataFrame. The 0.8.66 Arrow feature-name fix changed only code after
# that line, and still owed a re-record of every lane on every column.
#
# THE PROOF HAS TWO HALVES, both read from the tree, never from a diff:
#   1. the edit (`pandas_gated_units`): every changed unit counted out is
#      either a top-level def whose text up to and including such a gate is
#      code-identical before and after, or a top-level def that only those
#      units' gated bodies, or each other, name anywhere in the tree;
#   2. the process (`pandas_free_identity_process`): no identity lane can hold
#      a pandas object. The harness, its fragments, its runtime imports and
#      the package's Python code name no pandas-family module or API in code,
#      and no Mojo source imports one. `_pd_class` reads `sys.modules` and
#      never imports, so without a pandas object the gate's class is either
#      absent (None: `py_type(x) is not None` always holds) or has no instance.
# The one assumption not read from this tree: the third-party modules the
# package imports (numpy, scipy, the sklearn tag classes, torch) never hand
# back a pandas object for the numpy inputs the harness builds unless asked by
# a pandas option, and asking needs a name half 2 refuses.
# Anything else (a gate in a method, a changed gate line, an `else` branch, a
# helper named outside a gated body) stays with the definition graph.

#: The pandas-family names whose appearance in harness or package CODE means a
#: lane might build a pandas object. Docstrings and comments do not count.
_PANDAS_TOKENS_RE = re.compile(r"\b(pandas|pyarrow|polars|DataFrame|as_frame|transform_output|set_output)\b")
#: A Mojo import of a module by a name in the text (`import_module`,
#: `__import__`, the C API).
_MOJO_DYNAMIC_IMPORT_RE = re.compile(r"\b(import_module|__import__|PyImport_Import\w*)\b")
_MOJO_STRING_RE = re.compile(r'"([^"\\]*(?:\\.[^"\\]*)*)"')
#: The gate: the first statement of a def body, a type test of a plain name
#: against a pandas class looked up through `_pd_class`, whose block is one
#: `return` of a constant.
_PANDAS_GATE_RE = re.compile(r'^if\s+py_type\(\s*[A-Za-z_]\w*\s*\)\s+is\s+not\s+'
                             r'_pd_class\(\s*"pandas(?:\.[A-Za-z_]\w*)+"\s*,\s*"[A-Za-z_]\w*"\s*\)\s*:$')
_PANDAS_GATE_EXIT_RE = re.compile(r"^return(?:\s+(?:None|True|False|PythonObject\(None\)))?$")
#: Where the gate's two names must come from (`_pd_class` reads sys.modules and
#: never imports; `py_type` is the exact type).
_PANDAS_GATE_IMPORTS = {"_pd_class": ("bindings.classical_pandas_door", "_pd_class"),
                        "py_type": ("bindings.py_balanced", "py_type")}
_PANDAS_FREE = {}
_CACHES.append(_PANDAS_FREE)
MOJO_GATED_WHY = {}


#: set_output's own files (pandas_free_identity_process) and the tokens of the
#: other package files while no harness file names `set_output`.
_FRAME_OUTPUT_FILES = {os.path.join(PKG, "_frame_output.py"), os.path.join("bindings", "frame_output_pack.mojo")}
_FRAME_FREE_TOKENS_RE = re.compile(r"\b(pandas|pyarrow|polars|DataFrame|as_frame|transform_output|arrow)\b")
_SET_OUTPUT_RE = re.compile(r"\bset_output\b")


def _names_set_output(rel):
    """True when `rel` names `set_output` in code, or cannot be read as Python."""
    try:
        tree = ast.parse(_read(rel))
    except (OSError, SyntaxError, ValueError):
        return True
    return bool(_SET_OUTPUT_RE.search(ast.unparse(_strip_docstrings(tree))))


def _pandas_free_python(rel, tokens=_PANDAS_TOKENS_RE):
    """None for token-free code with locally known import module names,
    else the reason. Unparsed code or computed imports cannot prove absence."""
    try:
        tree = ast.parse(_read(rel))
    except (OSError, SyntaxError, ValueError):
        return f"{rel} cannot be read as Python"
    tree = _strip_docstrings(tree)
    m = tokens.search(ast.unparse(tree))
    if m:
        return f"{rel} names `{m.group(1)}` in code"
    # A missing token is not proof about a computed import name. Include
    # imported aliases, and refuse an importer passed around as a value:
    # the eventual module argument is then outside this local proof.
    loaders = {"__import__", "import_module"}
    loader_modules = {"importlib", "builtins", "__builtins__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            loaders.update(alias.asname or alias.name for alias in node.names
                           if alias.name in {"__import__", "import_module"})
        elif isinstance(node, ast.Import):
            loader_modules.update(alias.asname or alias.name for alias in node.names
                                  if alias.name in {"importlib", "builtins"})
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" \
                and len(node.args) >= 2:
            name = node.args[1]
            reflected_loader = isinstance(name, ast.Constant) and name.value in {"__import__", "import_module"}
            unknown_loader_member = isinstance(node.args[0], ast.Name) and node.args[0].id in loader_modules \
                and not (isinstance(name, ast.Constant) and isinstance(name.value, str))
            if reflected_loader or unknown_loader_member:
                return f"{rel} reflects an importer with an unknown module name at line {node.lineno}"
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) \
                and node.value.attr == "__dict__" and isinstance(node.value.value, ast.Name) \
                and node.value.value.id in loader_modules:
            return f"{rel} indexes an importer module dictionary at line {node.lineno}"
        importer = (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in loaders) or (
            isinstance(node, ast.Attribute) and node.attr in {"__import__", "import_module"})
        if not importer:
            continue
        call = parents.get(node)
        if not isinstance(call, ast.Call) or call.func is not node or not call.args or not (
                isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)):
            return f"{rel} has an importer with an unknown module name at line {node.lineno}"
        if call.args[0].value.startswith("."):
            return f"{rel} imports a relative module with an unproved package at line {node.lineno}"
    return None


def _pandas_free_mojo(rel):
    """None when each Mojo importer has a literal non-pandas module argument.
    An unrelated literal on an import line does not establish that argument."""
    try:
        code = _mojo_code_text(_read(rel))
    except OSError:
        return None                          # listed but absent: nothing compiles it
    for literal in _MOJO_STRING_RE.finditer(code):
        try:
            value = ast.literal_eval(literal.group(0))
        except (SyntaxError, ValueError):
            continue
        if _MOJO_DYNAMIC_IMPORT_RE.fullmatch(value):
            return f"{rel} names an indirect importer `{value}` with no proved module argument"
    # Locate importer identifiers outside strings, then inspect their actual
    # first argument. Another literal on the same line proves nothing about
    # a subscript, concatenation, alias or indirect importer call.
    names = _MOJO_STRING_RE.sub(lambda match: " " * len(match.group(0)), code)
    for match in _MOJO_DYNAMIC_IMPORT_RE.finditer(names):
        tail = code[match.end():].lstrip()
        argument = tail[1:].lstrip() if tail.startswith("(") else ""
        literal = _MOJO_STRING_RE.match(argument)
        if literal is None or not argument[literal.end():].lstrip().startswith((",", ")")):
            return f"{rel} imports a module by an unknown or computed name near `{match.group(0)}`"
        try:
            module = ast.literal_eval(literal.group(0))
        except (SyntaxError, ValueError):
            return f"{rel} has an unproved module string near `{match.group(0)}`"
        if module.startswith("."):
            return f"{rel} imports a relative module with an unproved package"
        if _PANDAS_TOKENS_RE.search(module):
            return f"{rel} imports `{module}`"
    return None


def pandas_free_identity_process():
    """(True, why) when no identity lane's process can hold a pandas object
    (half 2 of the gate proof above), else (False, the first file that breaks
    it). Read once per tree."""
    if "answer" in _PANDAS_FREE:
        return _PANDAS_FREE["answer"]
    python = [HARNESS] + list(HARNESS_RUNTIME_IMPORTS)
    try:
        python += sorted(os.path.join(IDENTITY_FRAGMENTS, n) for n in os.listdir(os.path.join(ROOT, IDENTITY_FRAGMENTS))
                         if n.endswith(".py"))
    except OSError:
        pass
    harness = list(python)
    python += sorted(_python_files())
    # set_output (lane frame-output-1) is the one package path that imports a table
    # library and builds a table: `_frame_output.py` and its PACK, which runs only
    # from a method `set_output(transform=<table name>)` stored on the instance. When
    # no harness file names `set_output` in code, no identity lane makes that call:
    # those two files are passed over, and another package file's bare `set_output`
    # (the installer in _mode.py, verify's default-container fixture) is not a token.
    # A table name in code ("pandas", "polars", and here "arrow") still is.
    frame_free = not any(_names_set_output(rel) for rel in harness)
    answer = None
    for rel in python:
        if frame_free and rel in _FRAME_OUTPUT_FILES:
            continue
        why = _pandas_free_python(rel, _FRAME_FREE_TOKENS_RE if frame_free and rel not in harness
                                  else _PANDAS_TOKENS_RE)
        if why:
            answer = (False, why)
            break
    if answer is None:
        mojo = sorted({p for p in tracked_files() if p.endswith(".mojo")}
                      | {p for p in _read.cache if p.endswith(".mojo")})
        for rel in mojo:
            if frame_free and rel in _FRAME_OUTPUT_FILES:
                continue
            why = _pandas_free_mojo(rel)
            if why:
                answer = (False, why)
                break
    if answer is None:
        answer = (True, f"no pandas object can exist in an identity lane: {len(python)} harness and package "
                        "Python files name no pandas-family module or API in code, and no Mojo source "
                        "imports one")
    _PANDAS_FREE["answer"] = answer
    return answer


def _pandas_gate(text):
    """(gate prefix, its identifiers) for one top-level def's text whose body
    opens with a pandas type gate (`_PANDAS_GATE_RE` with a constant `return`
    as its whole block and no `elif`/`else`), else None. The prefix is the
    signature and the gate, comments and docstrings blanked, whitespace
    collapsed: what must be unchanged for the gate to hold before and after."""
    code = _mojo_code_text(text)
    scanned = _mojo_scan(code)
    if scanned is None:
        return None
    stmts = _mojo_statements(scanned, 0)
    if not stmts or len(stmts) != 1:
        return None                          # a decorator or a second statement
    first, pairs = stmts[0]
    if not _MOJO_DEF_RE.match(first):
        return None
    k = 1
    while k < len(pairs) and pairs[k][1]:
        k += 1
    header = [ln for ln, _ in pairs[:k]]
    if not header[-1].rstrip().endswith(":"):
        return None
    rest = pairs[k:]
    # Module imports do not establish the binding of a formal/comptime
    # parameter or a local name. Refuse all such shadowing conservatively;
    # there is no need to guess Mojo's scope/lifetime for a later assignment.
    trusted = set(_PANDAS_GATE_IMPORTS)
    if trusted & set(_MOJO_IDENT_RE.findall("\n".join(header))):
        return None
    for line, _ in rest:
        declaration = re.search(r"\b(?:var|ref|alias|comptime|param|for|with|def|fn|except)\s+([^:=\n]+)", line)
        if declaration and trusted & set(_MOJO_IDENT_RE.findall(declaration.group(1))):
            return None
        if re.match(r"\s*(?:from\b.*\bimport\b|import\b)", line) and (
                trusted & set(_MOJO_IDENT_RE.findall(line))):
            return None
        assignment = re.match(r"\s*([^=\n]+?)(?<![!<>=:])=(?!=)", line)
        if assignment and trusted & set(_MOJO_IDENT_RE.findall(assignment.group(1))):
            return None
    starts = [ln for ln, cont in rest if not cont and ln.strip()]
    if not starts:
        return None
    indent = len(starts[0]) - len(starts[0].lstrip(" \t"))
    if indent == 0:
        return None
    body = _mojo_statements(rest, indent)
    if not body:
        return None
    gate_first, gate_pairs = body[0]
    if not _PANDAS_GATE_RE.match(gate_first.strip()):
        return None
    block = [ln.strip() for ln, _ in gate_pairs[1:] if ln.strip()]
    if len(block) != 1 or not _PANDAS_GATE_EXIT_RE.match(block[0]):
        return None
    if len(body) > 1 and re.match(r"^(?:elif|else)\b", body[1][0]):
        return None
    prefix = "\n".join(" ".join(ln.split()) for ln in header + [ln for ln, _ in gate_pairs] if ln.strip())
    return prefix, frozenset(_MOJO_IDENT_RE.findall(prefix))


def _mojo_files_naming(name, skip):
    """The Mojo files other than `skip` whose code names `name`."""
    out = set()
    for rel in {p for p in tracked_files() if p.endswith(".mojo")} | {p for p in _read.cache if p.endswith(".mojo")}:
        if rel == skip:
            continue
        try:
            text = _read(rel)
        except OSError:
            continue
        if name in text and name in _MOJO_IDENT_RE.findall(_mojo_code_text(text)):
            out.add(rel)
    return out


def pandas_gated_units(path, old_text, new_text, changed):
    """(units, why): the changed units of one Mojo file (`changed`, from
    `mojo_changed_definitions`) that no identity lane can execute, by the
    pandas-gate proof above, and what it rested on (or why nothing was
    counted out). Empty unless both halves hold."""
    if old_text is None:
        return set(), "a new file"
    old_u, new_u = _mojo_units(old_text), _mojo_units(new_text)
    if old_u is None or new_u is None:
        return set(), "the file cannot be read by definition"
    for units in (old_u, new_u):
        for local, binding in _PANDAS_GATE_IMPORTS.items():
            if local in units["top"] or units["imports"].get(local) != {binding}:
                return set(), f"`{local}` is not imported from {binding[0]} alone"
    # A name the gate prefix spells that now means something else (a changed
    # import, a changed or new top-level name of this file) changes the prefix
    # even when its text is the same.
    moved = {n for n in set(old_u["imports"]) | set(new_u["imports"])
             if old_u["imports"].get(n) != new_u["imports"].get(n)}
    moved |= {u[1] for u in changed if u[0] == "t"}
    gates = {}
    for unit in changed:
        if unit[0] != "t":
            continue
        o, n = old_u["top"].get(unit[1]), new_u["top"].get(unit[1])
        if not o or not n or o[0] != "def" or n[0] != "def" or len(o[1]) != 1 or len(n[1]) != 1:
            continue
        before, after = _pandas_gate(o[1][0]), _pandas_gate(n[1][0])
        if before is not None and after is not None and before[0] == after[0] \
                and not (after[1] & (moved - {unit[1]})):
            gates[unit[1]] = after[1]
    if not gates:
        return set(), "no changed definition opens with an unchanged pandas type gate"
    # Helpers: top-level defs of the new text named only by gated bodies (not
    # their gate prefix) or by each other, here and in no other Mojo file.
    helpers = {u[1] for u in changed if u[0] == "t" and u[1] not in gates
               and new_u["top"].get(u[1], (None,))[0] == "def"}
    texts = _mojo_unit_texts(new_u)
    idents = {unit: frozenset(_MOJO_IDENT_RE.findall(_mojo_code_text(text))) for unit, text in texts.items()}
    # Only helpers reachable from a gated body inherit its exclusion. An
    # independent changed export with no local callers is not a helper merely
    # because the set of other definitions naming it happens to be empty.
    reachable = {h for h in helpers if any(
        h in idents.get(("t", gate), ()) and h not in prefix
        for gate, prefix in gates.items())}
    pending = list(reachable)
    while pending:
        caller = pending.pop()
        discovered = (set(idents.get(("t", caller), ())) & helpers) - reachable
        reachable.update(discovered)
        pending.extend(discovered)
    helpers &= reachable
    residue = frozenset(_MOJO_IDENT_RE.findall(_mojo_code_text("\n".join(new_u["residue"]))))
    elsewhere = {h: _mojo_files_naming(h, path) for h in helpers}
    shrinking = True
    while shrinking:
        shrinking = False
        for h in sorted(helpers):
            ok = not elsewhere[h] and h not in residue
            for unit, words in idents.items():
                if not ok:
                    break
                if h not in words or unit == ("t", h):
                    continue
                if unit[0] == "t" and unit[1] in gates and h not in gates[unit[1]]:
                    continue
                if unit[0] == "t" and unit[1] in helpers:
                    continue
                ok = False
            if not ok:
                helpers.discard(h)
                shrinking = True
    free, why_free = pandas_free_identity_process()
    if not free:
        return set(), why_free
    out = {("t", g) for g in gates} | {("t", h) for h in helpers}
    return out, (f"{', '.join(sorted(gates))} run(s) past a pandas type gate only for a pandas object"
                 + (f" ({', '.join(sorted(helpers))} named only there)" if helpers else "") + "; " + why_free)


def mojo_edit_lanes(ref, path, hit, graph, backend=None):
    """(changed definition labels, selected lanes, lane -> chain, kept lanes)
    for one Mojo source's diff against `ref`, or None (whole file, with the
    reason in MOJO_EDIT_WHY) when the edit is not confined to named
    definitions or the lanes' binding contributions were not recorded.

    A lane in `hit` is SELECTED when an export it calls reaches a changed
    definition (the chain says how), KEPT by the old whole-file rule when it
    reaches the file in a way no export explains (`kept`), and dropped
    otherwise.

    On a device column (`backend` in DEVICE_BACKENDS) a lane's contributions
    are those of an install WITH a GPU set (`_LANE_DEVICE_CALLS`): no CPU-only
    route, and a binding loaded only for `host_model` with the exports its
    route calls (`device_column_lanes`)."""
    key = f"{ref}:{path}"
    MOJO_EDIT_WHY.pop(key, None)
    if _LANE_SEED_CALLS is None:
        MOJO_EDIT_WHY[key] = "no recorded binding contributions for this map"
        return None
    if not os.path.exists(os.path.join(ROOT, path)) and path not in _read.cache:
        MOJO_EDIT_WHY[key] = "the file is gone from the tree"
        return None
    if path in source_hashed_files():
        MOJO_EDIT_WHY[key] = ("its bytes are hashed while the library runs (source_hashed_files), so any "
                              "edit, a comment included, moves a recorded value")
        return None
    old_text = _git_show(ref, path)
    try:
        new_text = _read(path)
    except OSError:
        MOJO_EDIT_WHY[key] = "the new text could not be read"
        return None
    changed, why = mojo_changed_definitions(old_text, new_text)
    if changed is None:
        MOJO_EDIT_WHY[key] = why
        return None
    # UNITS NO IDENTITY LANE CAN EXECUTE (`pandas_gated_units`) are labelled
    # but reach no lane, by the graph or by the whole-file rule: the proof is
    # about every caller, so a lane kept for an unexplained route is not kept
    # for them. Any other changed unit keeps the ordinary rules below.
    MOJO_GATED_WHY.pop(key, None)
    gated, why_gated = pandas_gated_units(path, old_text, new_text, changed) if changed else (set(), "")
    if gated:
        MOJO_GATED_WHY[key] = why_gated
    nodes = {(u[0], path) + u[1:] for u in changed - gated}
    labels = sorted([_mojo_node_label(n) for n in nodes]
                    + [_mojo_node_label((u[0], path) + u[1:]) + " (pandas-gated)" for u in gated])
    if gated and not nodes:
        return labels, set(), {}, set()
    lanes, chains, kept = set(), {}, set()
    device = backend in DEVICE_BACKENDS and _LANE_DEVICE_CALLS is not None
    for lane in sorted(hit):
        calls = _LANE_SEED_CALLS.get(lane)
        if device and calls is not None:
            calls = _LANE_DEVICE_CALLS.get(lane, calls)
        if calls is None:
            lanes.add(lane)                  # kept = still selected: the fallback never drops a lane
            kept.add(lane)
            chains[lane] = [f"kept whole-file: no recorded binding contributions for {lane}"]
            continue
        through = [c for c in calls if path in c[3]]
        if not through:
            lanes.add(lane)
            kept.add(lane)
            chains[lane] = [f"kept whole-file: {path} reaches {lane} outside every binding export "
                            "(a trait conformer or a build shim)"]
            continue
        found, opaque = None, []
        for src, wide, exports, _ in through:
            if not exports:
                opaque.append(f"kept whole-file: {lane} calls no export of {src} (wide={wide})")
                continue
            for export in exports:
                parent = graph.closure(src, export, LANE_OPERATIONS.get(lane))
                if parent is None:
                    opaque.append(f"kept whole-file: export {export} of {src} has an impl this "
                                  "graph cannot resolve")
                    continue
                hits = sorted(n for n in nodes if n in parent)
                if hits:
                    steps, node = [], hits[0]
                    while node is not None:
                        steps.append(_mojo_node_label(node))
                        node = parent[node]
                    found = f"{lane} -> {export} ({src}) -> " + " -> ".join(reversed(steps))
                    break
            if found:
                break
        if found:
            lanes.add(lane)
            chains[lane] = [found]
        elif opaque:
            lanes.add(lane)
            kept.add(lane)
            chains[lane] = opaque[:1]
    return labels, lanes, chains, kept


_BINDING_CALLS = frozenset({"binding", "_bind", "load_host_module", "host_module_path"})
_BINDING_TARGETS = ("_BINDING", "_EXT_NAME", "_EXT", "_MODULE_NAME", "_EXTENSION")


@_by_path
def _binding_names(rel):
    """The bindings a Python file actually RESOLVES, read from its syntax.

    NOT a text search. `_BINDING_RE.findall` over the file matches binding
    names in DOCSTRINGS AND COMMENTS, and this codebase explains itself at
    length: on 2026-09-16 that gave every lane `_mojolearn_forest_host` and
    `_mojolearn_byte_lm_host` because some shared door mentions them in prose,
    every lane then hit those bindings' whole-closure fallback, and
    gbdt/gbdt_host_predict.mojo selected every lane at once. A sentence about a
    binding is not a call into it."""
    tree = _parse(rel)
    return _binding_names_in(rel, list(tree.body) if tree is not None else [])


_BINDING_NAMES_IN = {}
_CACHES.append(_BINDING_NAMES_IN)


def _binding_names_in(rel, nodes):
    """`_binding_names_in_uncached`, memoized: a pure function of the file's
    parsed tree (itself cached) and the region's statements, asked once per
    lane that walks the file (2026-10-24: ~14k calls per lane_sources)."""
    key = (rel, tuple(id(n) for n in nodes))
    hit = _BINDING_NAMES_IN.get(key)
    if hit is None or hit[0] is not nodes and list(hit[0]) != list(nodes):
        hit = _BINDING_NAMES_IN[key] = (list(nodes), frozenset(_binding_names_in_uncached(rel, nodes)))
    return set(hit[1])


def _binding_names_in_uncached(rel, nodes):
    """`_binding_names` over the top-level statements `nodes` of `rel` (the
    module's constants and tables are read from the whole file)."""
    out = set()
    tree = _parse(rel)
    if tree is None:
        return out

    def add(value):
        if isinstance(value, str) and value.startswith("_mojolearn"):
            out.add(value)

    # A TABLE OF BINDINGS, READ AS CODE (2026-09-23). `_classical_host.py`
    # loads `_backend.load_host_module(_HOST_BASENAMES[name])`, a dict of
    # binding basenames assigned at module level, some through a module
    # constant (`_HOST_BASENAME`). The call's argument is a subscript, not a
    # string, so the four inference-only host bindings it names (gp, hdbscan,
    # mixture, estimators for the scalers) were in no door's binding set and
    # reached the map only through the manifest's hand-kept lane lists.
    consts, tables = {}, {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                consts[node.targets[0].id] = node.value.value
            elif isinstance(node.value, ast.Dict):
                tables[node.targets[0].id] = node.value

    def table_values(name):
        for value in tables.get(name, ast.Dict(keys=[], values=[])).values:
            if isinstance(value, ast.Constant):
                add(value.value)
            elif isinstance(value, ast.Name) and value.id in consts:
                add(consts[value.id])

    # A MODULE-LEVEL BINDING CONSTANT (`_BINDING = "_mojolearn_estimators"`)
    # is resolved by whoever READS it. Over a region (a door imported for a
    # few names, `_region_nodes`) it counts only when a def or class of the
    # region names it; over the whole file always. Without this, the gbdt
    # lanes, which import `linear_model.py` for a metric helper, were
    # "declared" for the estimators host binding through a constant only the
    # GLM classes read, called none of its exports, and took its whole tree.
    whole = len(nodes) == len(tree.body)
    referenced = set()
    if not whole:
        for top in nodes:
            if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for node in ast.walk(top):
                    if isinstance(node, ast.Name):
                        referenced.add(node.id)
                    elif isinstance(node, ast.Attribute):
                        referenced.add(node.attr)
    for top in nodes:
        for node in ast.walk(top):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
                if name == "register_basenames":
                    # THE HOST GLUE SPLIT (c979a02a6b): each `_host_<family>.py` enters its rows of the basename
                    # table `load_host_module(_HOST_BASENAMES[name])` reads (`_host_common.register_basenames`); the
                    # table a family module registers is the bindings it loads, as the whole table was when
                    # `_classical_host.py` held it
                    for arg in node.args:
                        if isinstance(arg, ast.Name):
                            table_values(arg.id)
                if name in _BINDING_CALLS:
                    for arg in node.args:
                        if isinstance(arg, ast.Constant):
                            add(arg.value)
                        elif isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name):
                            table_values(arg.value.id)
                        elif isinstance(arg, ast.Name) and arg.id in consts:
                            add(consts[arg.id])
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    label = getattr(target, "id", None) or getattr(target, "attr", None)
                    if label and label.upper().endswith(_BINDING_TARGETS):
                        if isinstance(node.value, ast.Constant) and (
                                whole or top is not node or label in referenced):
                            add(node.value.value)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    add(alias.name)
    return out


def _hub_door_seed_names(members):
    """{seed: the names the lane asks of it} for each seed that is a HUB DOOR (a file with a top-level hub part
    load, `_hub_part_loads`) and that the lane reaches by names, not as the module object: the region the walk
    starts that seed in (`_region_closure`).

    WHY (lane untangle-loads, 2026-12-02). Every seed started WHOLE, so a lane whose class the tree door binds
    (`ml.BaggingClassifier` -> `_expansion_trees.py`) charged every name of the door's part table to itself, and
    with them every part: the explainers (linear model, SVM, model selection), calibration and stacking (the
    default members). That is the opposite of the hub part rule (`_hub_part_table`: a part none of whose names the
    lane uses is not charged to it), which held for a door reached by an import but not for a door reached as a
    seed. A seed started in the names region still runs every module-level statement of the door (its imports,
    the part load, its registrations) and the defs and classes those names reach, as for any file a lane
    imports by name; a door the lane takes as a module (`ml.tree`) stays whole."""
    return {rel: frozenset(names) for rel, names in members.items()
            if names is not None and _hub_part_loads(rel)}


def _followed_seeds(seeds):
    """The seeds a lane's walk FOLLOWS. Every seed, sinks included, except the
    package `__init__.py` and the subpackage re-export registries
    (`_reexport_registries`), which are entered only.

    A SINK CAN BE A LANE'S OWN DOOR (2026-11-05). `neighbors.py` defines
    KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors and
    RadiusNeighbors and names four bindings (one in a comment), and
    `_hierarchy_impl.py` defines AgglomerativeClustering and hands four to
    `connect_bindings`, so the enumerator cap made both sinks and the k-NN and
    agglomerative lanes walked none of what their own door imports (the same
    break as fe5587bb0, 2026-10-04). A file defining the name a lane calls runs
    for that lane with everything it imports, registry or not; what keeps a
    registry from handing every lane every binding is that its binding NAMES
    are not read as a door's (`sink_region_loads` reads its loads only), not
    that its imports are hidden. Widening only."""
    unfollowed = _reexport_registries() | {os.path.join(PKG, "__init__.py")}
    return frozenset(seeds) - unfollowed


_SINK_LOADS = {}
_CACHES.append(_SINK_LOADS)
#: What loads a binding by name inside a registry's region. `connect_bindings`
#: (`_native_family_bridge.py`: "Connect estimator bindings during module
#: import") loads each name it is handed for the native family owners. It is
#: read here and NOT added to `_BINDING_CALLS` for every door: a door's binding
#: may be taken WHOLE when no export of it is named, and that fallback pours
#: the binding's whole closure into the lane's names; a sink's loads are always
#: narrow (no export named: the binding source alone), so here it only widens.
_SINK_LOAD_CALLS = _BINDING_CALLS | frozenset({"connect_bindings"})


def sink_region_loads(rel, wanted):
    """(bindings, names) a REGISTRY (an enumerator sink) LOADS in the region a
    lane runs: every binding a binding call there (`_SINK_LOAD_CALLS`) names by
    a LITERAL argument, and the attribute names that region reads which are
    exports of those bindings. `wanted` is what the lane's importers ask of
    the file (`_region_nodes`; None is the whole file).

    WHY A SINK STILL LOADS (2026-11-05). A registry's binding NAMES are not
    evidence for one lane (`ENUMERATOR_MAX_BINDINGS`), so the map took none of
    them. The native-owner bridges then named a fourth binding:
    `_native_runtime_manifold_bridge.py` hands three numerical bindings to
    `_native_family_bridge.connect_bindings` and loads
    `_mojolearn_runtime_manifold_host` in `connect`, so it became a sink, and
    the umap lane, whose `_umap_impl.py` calls that `connect` at import and
    whose every fit is `manifold_native_call`, lost the manifold owner and with
    it the whole umap/ tree: `umap/*.mojo` mapped to no lane at all. A literal
    load in code the lane runs is not a name in a list, it is a load the lane
    performs, so it counts. So does a `_BINDING`-style constant in a def or
    class of the region (what its `_bind` loads) and `from . import _mojolearn`
    (the binding module itself). The same 4-name cap made
    `_hierarchy_impl.py` (`connect_bindings` of four bindings) and
    `neighbors.py` (three in code, a fourth in a comment) sinks: the
    agglomerative and k-NN lanes' own doors. A table subscript or a variable
    argument (the registry part: `_HOST_BASENAMES[name]`, `binding(name,
    mode)`) still does not count, and the walk still stops at the sink.
    Widening only: this adds bindings and names, never removes one.

    A sink that is a lane's own seed is also followed (`_followed_seeds`), and
    what it loads stays wide for that lane, as any seed's binding does."""
    key = (rel, None if wanted is None else frozenset(wanted))
    if key in _SINK_LOADS:
        return _SINK_LOADS[key]
    if _parse(rel) is None:
        # Unreadable: every binding its text names, the wide answer.
        loads = {b for b in set(_BINDING_RE.findall(_read(rel)))
                 if os.path.exists(os.path.join(ROOT, "bindings", b + ".mojo"))}
        hit = _SINK_LOADS[key] = (frozenset(loads), frozenset())
        return hit
    nodes = _region_nodes(rel, None if wanted is None else frozenset(wanted))
    loads = set()

    def literal(value):
        if isinstance(value, ast.Constant) and isinstance(value.value, str) \
                and value.value.startswith("_mojolearn"):
            loads.add(value.value)
    for top in nodes:
        for node in ast.walk(top):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
                if name in _SINK_LOAD_CALLS:
                    for arg in node.args:
                        literal(arg)
            elif isinstance(node, ast.Assign) and top is not node:
                # `_BINDING = "_mojolearn_x"` inside a def or class of the
                # region: the binding its `_bind` loads (`_BINDING_TARGETS`).
                for target in node.targets:
                    label = getattr(target, "id", None) or getattr(target, "attr", None)
                    if label and label.upper().endswith(_BINDING_TARGETS):
                        literal(node.value)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:     # `from . import _mojolearn`: the module itself
                    if alias.name.startswith("_mojolearn"):
                        loads.add(alias.name)
    loads = {b for b in loads if os.path.exists(os.path.join(ROOT, "bindings", b + ".mojo"))}
    names = set()
    if loads:
        exports = set().union(*[set(_binding_exports(os.path.join("bindings", b + ".mojo")))
                                | set(_delegated_exports(os.path.join("bindings", b + ".mojo")))
                                for b in loads])
        # ATTRIBUTE READS ONLY (`module.manifold_native_call`). A registry's
        # string tables (`_classical_host.py` captures `cd_predict`,
        # `kde_score_samples`, ... by `getattr` at import, for every lane that
        # enters it) are the registry part, not a call this lane makes.
        names = {sub.attr for top in nodes for sub in ast.walk(top) if isinstance(sub, ast.Attribute)} & exports
    hit = _SINK_LOADS[key] = (frozenset(loads), frozenset(names))
    return hit


_DOOR_LOADS = {}
_CACHES.append(_DOOR_LOADS)
#: The load a DOOR (a file that is not a registry) makes by a literal that its
#: syntax (`_binding_names`, `_BINDING_CALLS`) does not read: the import-time
#: `_native_family_bridge.connect_bindings("<binding>", ...)`.
_DOOR_LOAD_CALLS = frozenset({"connect_bindings"})


def door_region_loads(rel, wanted):
    """The bindings a DOOR loads by `connect_bindings` with a LITERAL argument
    in the region a lane runs (`_region_nodes`; `wanted` None is the whole
    file). Read the way `sink_region_loads` reads a registry's: narrow (the
    lane's doors do not take them whole: `_own` does not read them, so "no
    export named" is the binding source alone), widening only.

    WHY (lane select-jump-1, 2026-11-28). `connect_bindings` loads each binding
    it is handed (`_native_family_bridge.py`: "Connect estimator bindings during
    module import"). A registry's call was read since 2026-11-05; a door's was
    not, because `_binding_names` reads `_BINDING_CALLS` only and
    `connect_bindings` was kept out of them so that a door's binding is not
    taken WHOLE when no export of it is named (`_SINK_LOAD_CALLS`). So
    `_scrublet_tables.py`, which Scrublet's fit needs for the PCA table of
    `_mojolearn_decomp` (bindings/prep_scrublet_run.mojo), charged the
    x-prep-scrublet lane nothing: its decomp family came only from the
    `_feature_names` -> `_classical_owner` accident this lane removed. A table
    subscript or a variable argument is still not read (the registry part)."""
    key = (rel, None if wanted is None else frozenset(wanted))
    if key in _DOOR_LOADS:
        return _DOOR_LOADS[key]
    loads = set()
    if _parse(rel) is not None:
        for top in _region_nodes(rel, None if wanted is None else frozenset(wanted)):
            for node in ast.walk(top):
                if isinstance(node, ast.Call):
                    name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
                    if name in _DOOR_LOAD_CALLS:
                        for arg in node.args:
                            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) \
                                    and arg.value.startswith("_mojolearn"):
                                loads.add(arg.value)
    hit = _DOOR_LOADS[key] = frozenset(
        b for b in loads if os.path.exists(os.path.join(ROOT, "bindings", b + ".mojo")))
    return hit


def _import_time_names(rel, operations=False):
    """The attribute names and identifier-shaped string constants of the code
    one Python file runs WHEN IMPORTED: its module-level statements, class
    bodies outside their methods, decorators and defaults, and, to a fixed
    point, the bodies of the file's own functions and methods that code
    names. A file that does not parse keeps every name."""
    tree = _parse(rel)
    if tree is None:
        return _file_called_names(rel)
    funcs, run = {}, []

    def collect(body, prefix=""):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs.setdefault(node.name, []).append(node)
                run.extend(node.decorator_list)
                run.extend(node.args.defaults + [d for d in node.args.kw_defaults if d is not None])
            elif isinstance(node, ast.ClassDef):
                run.extend(node.decorator_list + node.bases + node.keywords)
                collect(node.body)
            else:
                run.append(node)
    collect(tree.body)
    names, done, todo = set(), set(), list(run)
    while todo:
        node = todo.pop()
        got = _names_in_nodes([node]) | {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        if operations:
            # WHAT IMPORT-TIME CODE PASSES AS AN OPERATION: the native owners'
            # calling convention is `entry(model, "operation", args, context)`,
            # so a string in the second position of a call (or `operation=`).
            # A string only stored in a table (a parallel driver's owner
            # operation) runs when a lane calls that driver, which names it in
            # its own walk.
            names |= {c.args[1].value for c in ast.walk(node) if isinstance(c, ast.Call) and len(c.args) > 1
                      and isinstance(c.args[1], ast.Constant) and isinstance(c.args[1].value, str)}
            names |= {k.value.value for c in ast.walk(node) if isinstance(c, ast.Call) for k in c.keywords
                      if k.arg in ("operation", "op") and isinstance(k.value, ast.Constant)
                      and isinstance(k.value.value, str)}
        else:
            names |= _names_in_nodes([node])
        for fname in got & funcs.keys():
            if fname not in done:
                done.add(fname)
                todo.extend(funcs[fname])
    return names


def _import_time_called(rel):
    """The names one Python file CALLS when imported, over the same code `_import_time_names` reads (module
    level, class bodies, decorators, defaults, and the file's own functions that code names, to a fixed point):
    the attribute of a call (`module.entry(...)`), the constant of a called `getattr(x, "entry")`, an attribute
    or `getattr` constant bound to a name that is then called, and an attribute handed to a call as an argument
    (the callee may call it). A name the code only STORES (an entry kept in a connection context, a table of
    entry names) is not one: it runs when a lane's call reaches it, and that lane's own walk names it.
    Every name of the file (`_import_time_names`) when it does not parse, or when it calls the result of a
    `getattr` whose name is not a constant (which entry is not read): the safe side.

    WHY (lane selector-shared-1, 2026-11-28): a lane's map stops at the files every lane reaches, so what
    `import mojolearn` itself runs in a binding is in no lane's call evidence, and tools/release_families.py
    needs it to decide which lanes a rebuilt `shared` binding reaches (`import_called_bindings`)."""
    tree = _parse(rel)
    if tree is None:
        return _import_time_names(rel)
    funcs, run = {}, []

    def collect(body):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs.setdefault(node.name, []).append(node)
                run.extend(node.decorator_list)
                run.extend(node.args.defaults + [d for d in node.args.kw_defaults if d is not None])
            elif isinstance(node, ast.ClassDef):
                run.extend(node.decorator_list + node.bases + node.keywords)
                collect(node.body)
            else:
                run.append(node)
    collect(tree.body)

    def entry_of(node):
        """(the export name an expression reads, whether it is a getattr by a name that is not a constant)."""
        if isinstance(node, ast.Attribute):
            return node.attr, False
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" \
                and len(node.args) >= 2:
            second = node.args[1]
            if isinstance(second, ast.Constant) and isinstance(second.value, str):
                return second.value, False
            return None, True
        return None, False
    called, called_names, bound, opaque_names, opaque = set(), set(), {}, set(), False
    done, todo = set(), list(run)
    while todo:
        top = todo.pop()
        for node in ast.walk(top):
            if isinstance(node, ast.Call):
                name, dynamic = entry_of(node.func)
                if name:
                    called.add(name)
                opaque = opaque or dynamic
                if isinstance(node.func, ast.Name):
                    called_names.add(node.func.id)
                for arg in list(node.args) + [k.value for k in node.keywords]:
                    if isinstance(arg, ast.Starred):
                        arg = arg.value
                    name, _dynamic = entry_of(arg)
                    if name:
                        called.add(name)
            targets, value = (), None
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
                targets, value = [node.target], node.value
            for target in targets:
                if isinstance(target, ast.Name):
                    name, dynamic = entry_of(value)
                    if name:
                        bound.setdefault(target.id, set()).add(name)
                    if dynamic:
                        opaque_names.add(target.id)
        got = _names_in_nodes([top]) | {n.id for n in ast.walk(top) if isinstance(n, ast.Name)}
        for fname in got & funcs.keys():
            if fname not in done:
                done.add(fname)
                todo.extend(funcs[fname])
    if opaque or (opaque_names & called_names):
        return _import_time_names(rel)
    for name in called_names:
        called |= bound.get(name, set())
    return called


def import_called_bindings():
    """The bindings whose compiled code `import mojolearn` itself runs, in every lane's process: a binding with
    an export that the import-time code of the package calls (`_import_time_called` over
    `package_import_time_closure`), closed over the exports those native bodies reach for the operations the
    import passes. Derived with the lane map and kept in every lane's evidence (`why[lane]["import_called"]`);
    a binding that is only loaded or connected at import (HOST_IMPORT_ALIASES retains its entries) is not one,
    the rule `lane_called_bindings` keeps for a lane."""
    _, why = lane_sources()
    for record in why.values():
        return set(record.get("import_called") or ())
    return set()


@_by_path
def _file_called_names(rel):
    """One Python file's attribute names and identifier-shaped string
    constants: `self._bind("_mojolearn").kmeans_fit(` leaves 'kmeans_fit',
    and `getattr(binding, "qn_fit")` leaves 'qn_fit'."""
    out = set()
    tree = _parse(rel)
    if tree is None:
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and node.value.isidentifier():
            out.add(node.value)
    return out


def _called_names(files):
    """The same, over a set of files. Intersected with a binding's exports,
    this is which entry points a lane's door actually calls."""
    out = set()
    for rel in files:
        out |= _file_called_names(rel)
    return out


_CONTEXT_DOORS = None


def context_doors():
    """key -> the names the Python code that FILLS that native context key
    spells (lane identity-attribution, 2026-10-31).

    A native owner reaches another compiled entry through its context:
    `_native_runtime_manifold_bridge.connect` stores the manifold owner's
    `manifold_native_call` as `context["family_mani_door"]`, and
    bindings/family_native_door.mojo calls `py_get(context, "family_mani_door")`
    for every `family_mani_*` operation. The key is all the native text
    names, so the UMAP lane reached no file of the manifold owner and no
    umap/ kernel (tools/test_lane_select.py::test_an_aliased_mojo_import_is_
    recorded_under_the_name_the_body_uses failed on main 2026-10-31). Every
    package function, and every module-level statement, that stores under a
    constant identifier key (`x["k"] = ...`, `x.update(k=...)`,
    `x.setdefault("k", ...)`, `dict(k=...)`) contributes all its names to
    that key.

    NOT APPLIED (measured 2026-11-01): read per function, 71 keys (`entry`,
    `binding`, `backend`, ...) carried `kmeans_fit`, and adding them in
    `lane_sources`' fixed point selected all 513 lanes for the k-means seeding
    edit. Kept for the dataflow version that follows the stored value, which
    the UMAP lane's map still needs."""
    global _CONTEXT_DOORS
    if _CONTEXT_DOORS is not None:
        return _CONTEXT_DOORS
    out = {}
    for rel in _python_files():
        tree = _parse(rel)
        if tree is None:
            continue
        scopes = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        scopes += [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        for scope in scopes:
            keys = set()
            for node in ast.walk(scope):
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) \
                                and isinstance(t.slice.value, str) and t.slice.value.isidentifier():
                            keys.add(t.slice.value)
                elif isinstance(node, ast.Call):
                    fname = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
                    if fname in ("update", "dict", "setdefault"):
                        keys.update(k.arg for k in node.keywords if k.arg)
                        if fname == "setdefault" and node.args and isinstance(node.args[0], ast.Constant) \
                                and isinstance(node.args[0].value, str):
                            keys.add(node.args[0].value)
            if keys:
                names = _names_in_nodes([scope])
                for k in keys:
                    out.setdefault(k, set()).update(names)
    _CONTEXT_DOORS = out
    return out


_HOST_CLASS_ROUTES = None


def host_class_routes():
    """public class name -> the host bindings a saved model of that class
    loads on a CPU-only install, READ FROM CODE (2026-09-23).

    `_probe_fit_host` in the harness saves any lane's estimator and predicts
    through `host_model(path)`, which picks the `Host<Class>` for the file's
    family: `class HostStandardScaler(_HostScaler, StandardScaler)` in
    bindings/mojolearn/_classical_host.py with `_BINDING = "_mojolearn_preprocessing"`
    inherited from `_HostScaler`, resolved through the module's
    `_HOST_BASENAMES` table to `_mojolearn_estimators_host`. So a lane that
    fits a `StandardScaler` reaches the estimators host binding, and the
    manifest's `inference_lanes` used to be the only statement of that. Every
    package file is read: a class whose body (or a base's body in the same
    file) assigns `_BINDING` routes each of its bases defined elsewhere to the
    table's value for that name, or to the name itself when no table maps it."""
    global _HOST_CLASS_ROUTES
    if _HOST_CLASS_ROUTES is not None:
        return _HOST_CLASS_ROUTES
    routes = {}
    symbols = _python_symbols(_python_files())
    for rel in _python_files():
        tree = _parse(rel)
        if tree is None:
            continue
        consts, table, classes = {}, {}, {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    consts[node.targets[0].id] = node.value.value
                elif isinstance(node.value, ast.Dict):
                    for k, v in zip(node.value.keys, node.value.values):
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                                table[k.value] = v.value
                            elif isinstance(v, ast.Name) and v.id in consts:
                                table[k.value] = consts[v.id]
            elif isinstance(node, ast.ClassDef):
                classes[node.name] = node
        if not classes:
            continue

        def own_binding(cls, seen=()):
            for item in cls.body:
                if isinstance(item, ast.Assign) and isinstance(item.value, ast.Constant) \
                        and any(isinstance(t, ast.Name) and t.id == "_BINDING" for t in item.targets):
                    return item.value.value
            for base in cls.bases:
                name = getattr(base, "id", None)
                if name in classes and name not in seen:
                    found = own_binding(classes[name], seen + (name,))
                    if found:
                        return found
            return None

        def base_binding(cls, seen=()):
            """`_BINDING` from a base defined in ANOTHER package file:
            `HostGaussianMixture(_HostBound, GaussianMixture)` assigns none of
            its own, and `_HostBound._bind` reads `self._BINDING`, which is
            `GaussianMixture._BINDING = "_mojolearn_mixture"` in _mixture_impl.py."""
            for base in cls.bases:
                bname = getattr(base, "id", None)
                if not bname or bname in classes or bname in seen:
                    continue
                for other in sorted(symbols.get(bname, ())):
                    tree2 = _parse(other)
                    for node2 in (tree2.body if tree2 else ()):
                        if isinstance(node2, ast.ClassDef) and node2.name == bname:
                            for item in node2.body:
                                if isinstance(item, ast.Assign) and isinstance(item.value, ast.Constant) \
                                        and any(isinstance(t, ast.Name) and t.id == "_BINDING" for t in item.targets):
                                    return item.value.value
            return None

        for name, cls in classes.items():
            binding = own_binding(cls) or base_binding(cls)
            # ONLY A DISPATCH TABLE MAKES A HOST CLASS. An estimator's own
            # `_BINDING = "_mojolearn_arima"` names the binding IT loads, and
            # its bases (`NumericModeMixin`, which every estimator inherits)
            # say nothing about a saved model's host route; reading those
            # handed every lane every binding (measured 2026-09-23: the median
            # file went from 44 lanes to 246). A host class is one whose
            # `_BINDING` the same module maps through a table to the binding
            # `host_model` loads for it.
            if not isinstance(binding, str) or binding not in table:
                continue
            host = table[binding]
            for base in cls.bases:
                bname = getattr(base, "id", None)
                if bname and bname not in classes:
                    routes.setdefault(bname, set()).add(host)
                    _HOST_ROUTE_CLASSES.setdefault(host, set()).add((rel, name, bname))
    _HOST_CLASS_ROUTES = routes
    return routes


#: host binding -> {(file, Host class, public base)} behind `host_class_routes`.
_HOST_ROUTE_CLASSES = {}


def host_route_files(host):
    """The package Python files that can hold the module object of the host
    binding `host` on an install WITH a GPU set, read from code: every file
    whose syntax names it (`_binding_names`: `load_host_module("...")`,
    `_BINDING`, a basename table) and every file defining a `Host<Class>` that
    `host_class_routes` routes to it. `_backend` hands out a host binding
    while a GPU set is loaded only by name (`load_host_module`,
    `host_module_path`); its routing tables are read only by the CPU-only
    selector (`tools/test_lane_select_narrowing.py`
    ::test_cpu_only_route_tables_have_no_reader_but_the_cpu_only_selector)."""
    host_class_routes()
    out = {rel for rel, _cls, _base in _HOST_ROUTE_CLASSES.get(host, ())}
    for rel in _python_files():
        if host in _binding_names(rel):
            out.add(rel)
    return out


def host_route_names(host):
    """What the `host_model` route of `host` can call on it on a GPU install
    (`device_column_lanes`): the attribute names and identifier-shaped string
    constants of `host_route_files(host)`, and of every class body in the MRO
    of a routed public base (within the package) that calls `_bind`, the
    one method a public class uses to reach its binding object, which
    `_HostBound._bind` answers with the host binding."""
    symbols = _python_symbols(_python_files())
    names = set()
    for rel in host_route_files(host):
        names |= _file_called_names(rel)
    seen, todo = set(), [base for _rel, _cls, base in _HOST_ROUTE_CLASSES.get(host, ())]
    while todo:
        cname = todo.pop()
        if cname in seen:
            continue
        seen.add(cname)
        for rel in sorted(symbols.get(cname, ())):
            tree = _parse(rel)
            for node in (tree.body if tree else ()):
                if isinstance(node, ast.ClassDef) and node.name == cname:
                    if any(isinstance(n, ast.Attribute) and n.attr == "_bind" for n in ast.walk(node)):
                        names |= _names_in_nodes([node])
                    todo.extend(getattr(b, "id", None) for b in node.bases if getattr(b, "id", None))
    return names


def resolved_bindings(doors):
    """The bindings a set of Python doors load, from code alone: every
    `_mojolearn_*` name a door resolves by syntax (`_binding_names`) and the
    host bindings a saved model of a class a door defines loads through
    `host_model` (`host_class_routes`). Only names that are a binding source
    under bindings/ count. Shared with `tools/lane_map_import_graph.py`, so
    the narrow map and the graph map load the same bindings for a lane."""
    routes = host_class_routes()
    out = set()
    for rel in doors:
        out |= _binding_names(rel)                   # resolved by syntax, never by prose
        tree = _parse(rel)
        for node in (tree.body if tree else ()):
            if isinstance(node, ast.ClassDef):
                out |= routes.get(node.name, set())
    return {b for b in out if os.path.exists(os.path.join(ROOT, "bindings", b + ".mojo"))}


def host_routes(hs=None):
    """GPU binding -> the host bindings a CPU-only install runs it through:
    `_backend._HOST_MODULES` (`routed_modules`, the reference host binding of
    the family) and `_backend._HOST_INFERENCE_MODULES` (`inference_routes`,
    the inference-only binding a wheel ships when the reference one is not
    built). Both are runtime tables `_backend` reads from the manifest, so
    they are read here as code, not as a lane list."""
    hs = hs or host_surface()
    out = {}
    for table in (hs.routed_modules(), hs.inference_routes()):
        for gpu, host in table.items():
            out.setdefault(gpu, set()).add(host)
    # IMPORT ALIASES ARE ROUTES TOO (2026-10-24). `load_host_module` connects
    # the functions `HOST_IMPORT_ALIASES` lists from their alias binding:
    # since 8188d819d `_mojolearn_tokenizer_host`'s `classical_native_call`
    # is an unavailable stub and `_mojolearn_runtime_classical_host` serves
    # it. Without this edge a lane calling it reached the stub only, and the
    # k-means lane kept `cluster/host/kmeans_oracle.mojo` only because a
    # docstring elsewhere spelled `kmeans_fit`.
    for source, aliases in getattr(hs, "HOST_IMPORT_ALIASES", {}).items():
        for alias in aliases:
            out.setdefault(source, set()).add(alias["binding"])
    return out


#: The columns recorded on a GPU: every one loads a GPU set, so `_backend`'s
#: CPU-only selector (`_select_cpu_only`) never runs there.
DEVICE_BACKENDS = ("cuda", "hip", "metal")


#: The call a family's glue makes at import to connect its own runtime owner
#: (bindings/mojolearn/_host_import_aliases.py), under the two names the package
#: imports it by.
OWNER_CONNECT_CALLS = frozenset({"connect_owners", "_connect_owners"})

_LATE_OWNERS = {}
_OWNER_EVIDENCE = {}
_CACHES.extend((_LATE_OWNERS, _OWNER_EVIDENCE))


def late_alias_owners(hs=None):
    """runtime owner -> the entry names it serves, for the owners of
    `HOST_IMPORT_ALIASES` that the shared host owner's own load does NOT
    connect (lane host-owner-load-1, 2026-11-28): every owner outside
    `HOST_IMPORT_ALIASES_AT_LOAD`. Such an owner is connected by the glue of
    its own family, `connect_owners("<owner>")` at that module's import, so a
    process that imports none of that glue never loads it. A manifest without
    `HOST_IMPORT_ALIASES_AT_LOAD` connects every owner at the load, as before:
    nothing is late and every lane keeps every owner."""
    hs = hs or host_surface()
    key = id(hs)
    if key not in _LATE_OWNERS:
        at_load = getattr(hs, "HOST_IMPORT_ALIASES_AT_LOAD", None)
        late = {}
        if at_load is not None:
            for source, rows in getattr(hs, "HOST_IMPORT_ALIASES", {}).items():
                for row in rows:
                    if row["binding"] not in at_load.get(source, ()):
                        late.setdefault(row["binding"], set()).update(
                            tuple(row.get("functions", ())) + tuple(row.get("types", ())))
        _LATE_OWNERS[key] = (hs, late)
    return _LATE_OWNERS[key][1]


def owner_evidence(rel, late):
    """The late runtime owners (`late_alias_owners`) the Python file `rel`
    gives evidence of, read from its whole parsed text, or None when that
    cannot be read statically (the safe side: every owner).

    Evidence is either of: the file CONNECTS the owner (`connect_owners` with
    the owner's name as a literal), or the file NAMES an entry the owner serves
    (an attribute read `module.pca_native_call`, or the exact string, as a door
    table or a `getattr` spells it). Whole file, never a region: a superset of
    what one importer runs. None when the file does not parse or a connect
    call has an argument that is not a string literal."""
    key = (rel, id(late))
    if key in _OWNER_EVIDENCE and _OWNER_EVIDENCE[key][0] is late:
        return _OWNER_EVIDENCE[key][1]
    tree = _parse(rel)
    found = None
    if tree is not None:
        owner_of = {name: owner for owner, names in late.items() for name in names}
        found = set()
        forwarding = rel in DOOR_FORWARDERS
        # The connector's door table names every door's entry: it is data the
        # callers' families select from (`door_owner_evidence`), not a read.
        table = _door_table_constants(tree) if rel == DOOR_CONNECTOR else frozenset()
        bridge_connect = _family_bridge_connect_names(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
                literal = not node.keywords and all(isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                                                    for arg in node.args)
                if name in OWNER_CONNECT_CALLS:
                    if not literal:
                        if forwarding:
                            continue        # the connector forwards the owners its callers' families name
                        found = None
                        break
                    found.update(arg.value for arg in node.args if arg.value in late)
                elif name in DOOR_CONNECT_CALLS or _is_family_bridge_connect(node, bridge_connect):
                    if not literal:
                        if forwarding:
                            continue        # a definition forwarding its caller's families
                        found = None
                        break
                    families = tuple(arg.value for arg in node.args)
                    if name not in DOOR_CONNECT_CALLS and not families:
                        families = _family_bridge_default()
                    owners = None if families is None else door_owner_evidence(families, late)
                    if owners is None:
                        found = None
                        break
                    found.update(owners)
            elif isinstance(node, ast.Attribute) and node.attr in owner_of:
                found.add(owner_of[node.attr])
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in owner_of \
                    and id(node) not in table:
                found.add(owner_of[node.value])
    _OWNER_EVIDENCE[key] = (late, None if found is None else frozenset(found))
    return _OWNER_EVIDENCE[key][1]


#: The door connection of a family's glue (bindings/mojolearn/_native_classical_bridge.py
#: `connect_doors`, lane family-door-1, 2026-11-28): `connect_doors("<glue family>", ...)`
#: at the family module's import connects the owners behind that family's doors,
#: whose set is the product's native table (core/native_operation_codes.mojo
#: `classical_glue_doors`), read here through tools/door_routes.py. So is
#: `_native_family_bridge.connect("<family>", ...)` (no argument: the bridge's
#: `_DEFAULT_DOORS`).
DOOR_CONNECT_CALLS = frozenset({"connect_doors"})
#: The file holding the door table (`_DOOR_ENTRIES`, in `OP_DOOR_*` order) and
#: `connect_doors`, which forwards the owners it resolves to `connect_owners`.
DOOR_CONNECTOR = os.path.join("bindings", "mojolearn", "_native_classical_bridge.py")
#: The family bridge: its `connect(*families)` forwards to `connect_doors`.
FAMILY_BRIDGE = os.path.join("bindings", "mojolearn", "_native_family_bridge.py")
#: Files whose non-literal connect calls forward names their callers spell
#: (read at the callers), never the safe-side "every owner".
DOOR_FORWARDERS = frozenset({DOOR_CONNECTOR, FAMILY_BRIDGE})

_DOOR_TABLE = {}
_CACHES.append(_DOOR_TABLE)


def _assigned_literal(tree, target):
    """The literal value assigned to the module-level name `target`, and the
    value's node; (None, None) when it is absent or not a literal."""
    for node in getattr(tree, "body", ()):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and getattr(node.targets[0], "id", None) == target:
            try:
                return ast.literal_eval(node.value), node.value
            except ValueError:
                return None, None
    return None, None


def _door_table_constants(tree):
    """ids of the string constants of the connector's `_DOOR_ENTRIES`."""
    _value, node = _assigned_literal(tree, "_DOOR_ENTRIES")
    if node is None:
        return frozenset()
    return frozenset(id(n) for n in ast.walk(node) if isinstance(n, ast.Constant))


def _door_entries():
    """The connector's door table: export name per `OP_DOOR_*` number, or None
    when it cannot be read (every door is then charged)."""
    if "entries" not in _DOOR_TABLE:
        tree = _parse(DOOR_CONNECTOR)
        value = None if tree is None else _assigned_literal(tree, "_DOOR_ENTRIES")[0]
        ok = type(value) is tuple and value and all(type(v) is str for v in value)
        _DOOR_TABLE["entries"] = value if ok else None
    return _DOOR_TABLE["entries"]


def _family_bridge_default():
    """The families `_native_family_bridge.connect()` connects with no argument
    (`_DEFAULT_DOORS`), or None when not read."""
    if "default" not in _DOOR_TABLE:
        tree = _parse(FAMILY_BRIDGE)
        value = None if tree is None else _assigned_literal(tree, "_DEFAULT_DOORS")[0]
        ok = type(value) is tuple and value and all(type(v) is str for v in value)
        _DOOR_TABLE["default"] = value if ok else None
    return _DOOR_TABLE["default"]


def _family_bridge_connect_names(tree):
    """Bare names a file binds to `_native_family_bridge.connect`
    (`from ._native_family_bridge import connect [as x]`)."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] == "_native_family_bridge":
            out.update(alias.asname or alias.name for alias in node.names if alias.name == "connect")
    return frozenset(out)


def _is_family_bridge_connect(call, names):
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr == "connect" and isinstance(func.value, ast.Name) and func.value.id == "_native_family_bridge"
    return isinstance(func, ast.Name) and func.id in names


def door_owner_evidence(families, late):
    """The late runtime owners behind the doors of glue `families`: the native
    table's door numbers (tools/door_routes.py `glue_doors`), the connector's
    export name of each, the owner serving it. None when any of these is not
    read (the caller then keeps every owner: refuses, never widens)."""
    entries = _door_entries()
    if entries is None:
        return None
    owner_of = {name: owner for owner, names in late.items() for name in names}
    out = set()
    for family in families:
        doors = _door_routes.glue_doors(_door_raw, family)
        if doors is None:
            return None
        for door in doors:
            if door >= len(entries):
                return None
            owner = owner_of.get(entries[door])
            if owner is not None:     # an owner the shared host owner's load connects is loaded anyway
                out.add(owner)
    return frozenset(out)


#: The file that defines the connection itself: its own `connect_owners`
#: takes the names as parameters and is no family's glue.
OWNER_CONNECTOR = os.path.join("bindings", "mojolearn", "_host_import_aliases.py")
#: The manifest that lists every owner's entries (`HOST_IMPORT_ALIASES`): the
#: table is data, read by the connector, and names every entry of every owner.
OWNER_MANIFEST = os.path.join("bindings", "mojolearn", "host_surface.py")
#: The runtime's generated copy of that table (lane host-surface-1, 2026-11-28:
#: bindings/mojolearn/_host_routes.py, written by tools/host_routes_table.py),
#: read by the connector the same way; it is data, not a family's glue.
OWNER_TABLE = os.path.join("bindings", "mojolearn", "_host_routes.py")


def lane_unloaded_owners(files, hs=None):
    """The late runtime owners (`late_alias_owners`) a lane does NOT load:
    those no Python file the lane reaches (`files`: its own reach and the
    files every process imports, the caller's union) connects or names an
    entry of (`owner_evidence`). Empty when any reached file cannot be read
    statically, so an unresolved lane keeps every owner.

    WHY (lane host-owner-load-1, 2026-11-28). `host_routes` charged every lane
    that loads the shared host owner with every owner connected into it, which
    was the load until this lane: `import mojolearn` connected all fifteen. A
    family's owner is now connected by that family's import, so a lane is
    charged with the owners its imports load. The evidence is the standard the
    map already holds a lane's exports to: an owner's entry runs only when
    Python names it, and a lane that names none of an owner's entries got
    nothing of that owner but its binding source before."""
    late = late_alias_owners(hs)
    if not late:
        return frozenset()
    loaded = set()
    for rel in files:
        if not rel.endswith(".py") or rel in (OWNER_CONNECTOR, OWNER_MANIFEST, OWNER_TABLE):
            continue
        found = owner_evidence(rel, late)
        if found is None:
            return frozenset()
        loaded |= found
    return frozenset(set(late) - loaded)


def device_loaded_bindings(bindings, hs=None, unloaded=()):
    """The bindings a lane loads on an install WITH a GPU set: the ones its
    doors resolve by name (`resolved_bindings`: a host binding named outright,
    a door host, a `host_model` route of a class it defines, all included),
    closed over `HOST_IMPORT_ALIASES`, which `load_host_module` connects on any
    install, without the runtime owners the lane does not load (`unloaded`:
    `lane_unloaded_owners`; none by default). The CPU-only tables
    (`cpu_only_routes`) are NOT followed."""
    hs = hs or host_surface()
    aliases = {}
    for source, rows in getattr(hs, "HOST_IMPORT_ALIASES", {}).items():
        aliases.setdefault(source, set()).update(row["binding"] for row in rows if row["binding"] not in unloaded)
    out, todo = set(), list(bindings)
    while todo:
        name = todo.pop()
        if name not in out:
            out.add(name)
            todo.extend(aliases.get(name, ()))
    return out


def cpu_only_routes(hs=None):
    """GPU binding -> the host bindings ONLY a CPU-only install loads for it:
    `routed_modules` and `inference_routes` (`_backend._HOST_MODULES` and
    `_HOST_INFERENCE_MODULES`) and the host binding of an `ADAPTED_MODULES`
    family. `_backend` reads those tables in `_select_cpu_only` and
    `_cpu_only_binding` alone, and installs that set only when no GPU set
    loaded (`_CPU_ONLY`): "a box with a GPU never serves host arithmetic under
    a GPU label". `tools/test_lane_select_device_routes.py` pins that the
    tables have no other reader."""
    hs = hs or host_surface()
    out = {}
    for table in (hs.routed_modules(), hs.inference_routes()):
        for gpu, host in table.items():
            out.setdefault(gpu, set()).add(host)
    for gpu, row in hs.ADAPTED_MODULES.items():
        out.setdefault(gpu, set()).add(f"_mojolearn_{row['family']}_host")
    return out


def device_column_lanes(path, lanes, backend):
    """`lanes` without those that reach the Mojo file `path` only through a
    CPU-only route, when `backend` is a device column; `lanes` otherwise.

    A HOST-ONLY CHANGE DOES NOT MOVE A GPU COLUMN (lane release-auto-reuse-2,
    2026-10-31). `cluster/host/kmeans_oracle.mojo` is compiled only into host
    bindings (`_mojolearn_core_host`, `_mojolearn_mixture_host`, ...), and a
    lane reaches it as the CPU-only twin of the GPU binding its door calls
    (`kmeans_fit` of `_mojolearn` is served by `_mojolearn_core_host` on a
    CPU-only install). The map is the union over every install, so its edit
    selected 432 lanes on the NVIDIA, AMD and Apple columns too, none of which
    loads those twins. A lane is dropped only when every binding contribution
    (`_LANE_SEED_CALLS`) carrying `path` is a binding the lane does not load on
    a GPU install (`device_loaded_bindings`), and no binding it does load,
    no conformer the map added, and none of its Python files carries it
    (`_LANE_CPU_ROUTE_ONLY`). A lane that loads a holder by name (a door
    host) is kept, whatever it calls. A holder it loads ONLY for `host_model`
    (a class route no door names by syntax) carries what its route calls
    (`host_route_names`, `lane_sources`' `route_use`), never the export names
    the lane's own code hands the GPU set, and `mojo_edit_lanes` reads it the
    same way (lane identity-attribution, 2026-10-31: 32 lanes per GPU column
    for a k-means seeding edit no GPU install runs)."""
    if backend not in DEVICE_BACKENDS or not path.endswith(".mojo") or _LANE_CPU_ROUTE_ONLY is None:
        return set(lanes)
    return {lane for lane in lanes if path not in _LANE_CPU_ROUTE_ONLY.get(lane, ())}


_LANE_SOURCES = None
_LANE_SEED_CALLS = None
_LANE_PRECISION_PATHS = None
#: lane -> the files that lane reaches ONLY through a CPU-only route
#: (`cpu_only_routes`); see `device_column_lanes`.
_LANE_CPU_ROUTE_ONLY = None
#: lane -> its binding contributions on an install WITH a GPU set: CPU-only
#: routes left out, a binding loaded only for `host_model` read for what its
#: route calls (`lane_sources`, `mojo_edit_lanes`).
_LANE_DEVICE_CALLS = None
#: lane -> the `OperationSet` its dispatcher walks were read with (diagnostics).
LANE_OPERATIONS = {}


@_by_path
def _generic_dispatch_exports(src):
    """Observable runtime string dispatch, for diagnostics only.

    The selector does not prove a factory/context pointer's call arguments.
    Recognize exported owners that read a string from their argument tuple
    and select multiple operations. This reports a known analysis boundary;
    it never drops a branch, export, file or lane.
    """
    found = {}
    exports, delegated = _binding_exports(src), _delegated_exports(src)
    for export in exports.keys() | delegated.keys():
        if export in delegated:
            targets = [delegated[export]]
        else:
            impl = exports[export]
            defs = _mojo_defs_for(src)
            targets = [(src, impl)] if defs is not None and impl in defs[0] else _mojo_named_imports(src, {impl})
        for rel, name in targets:
            defs = _mojo_defs_for(rel) if name is not None else None
            if defs is None or name not in defs[0]:
                continue
            body = defs[0][name]
            variables = re.findall(r'\bvar\s+(\w+)\s*=\s*String\(\s*(?:py\s*=\s*)?\w+\[\s*\d+\s*\]\s*\)', body)
            for variable in variables:
                comparisons = re.findall(r'\b' + re.escape(variable) + r'\s*(?:==|!=)\s*["\']([^"\']+)["\']', body)
                prefixes = re.findall(r'\b' + re.escape(variable) + r'\.startswith\(\s*["\']([^"\']+)["\']', body)
                if len(set(comparisons + prefixes)) > 1:
                    found.setdefault(export, []).append((rel, name, variable))
    return found


_DISPATCH_CANDIDATES = {}
_CACHES.append(_DISPATCH_CANDIDATES)


def _dispatch_candidates(top):
    """(export name, node, role) for every attribute and string constant of one
    top-level statement, computed once per parsed statement (the statement is
    held with its entry, so its id cannot be reused while cached)."""
    hit = _DISPATCH_CANDIDATES.get(id(top))
    if hit is None or hit[0] is not top:
        parents = {child: parent for parent in ast.walk(top) for child in ast.iter_child_nodes(parent)}
        found = []
        for node in ast.walk(top):
            export = (node.attr if isinstance(node, ast.Attribute) else node.value
                      if isinstance(node, ast.Constant) and isinstance(node.value, str) else None)
            if export is None:
                continue
            parent = parents.get(node)
            role = "call" if isinstance(parent, ast.Call) and parent.func is node else "retained-reference"
            found.append((export, node, role))
        hit = _DISPATCH_CANDIDATES[id(top)] = (top, found)
    return hit[1]


def _native_dispatch_references(rel, nodes, used, dispatchers):
    """Source evidence for unresolved dispatcher uses in one Python region."""
    records = {}
    for top in nodes:
        for export, node, role in _dispatch_candidates(top):
            if export not in used or export not in dispatchers:
                continue
            for implementation, function, selector in dispatchers[export]:
                key = (rel, node.lineno, export, implementation, function)
                records[key] = dict(kind="unresolved-native-dispatch", source=rel, line=node.lineno,
                                    scope=getattr(top, "name", "<module>"), export=export, use=role,
                                    implementation=implementation, function=function, selector=selector,
                                    reason="Factory/context call provenance and operation arguments are unresolved; "
                                           "all reachable dispatcher branches remain dependencies.")
    return records


def lane_sources():
    """lane -> the source files it exercises, derived. Also returns the
    per-lane evidence (`why`) so a selection can say what it rested on.

    MEMOIZED for the life of the process. `select()` and the property tests
    each ask for the map several times, and deriving it is the expensive part
    of every command here. Across a reset of an unchanged tree the remembered
    map is handed back (`_reuse_lane_sources`); across PROCESSES the clean
    checkout's map is shared on disk (`_LaneMapDisk`), so the workers of one
    pytest-xdist run, the shards of tools/run_tool_tests.sh and the next
    command derive it once between them instead of once each."""
    if _LANE_SOURCES is not None:
        return _LANE_SOURCES
    if _reuse_lane_sources():
        return _LANE_SOURCES
    with _LaneMapDisk() as disk:
        if not disk.loaded:
            _derive_lane_sources()
            disk.store()
    return _LANE_SOURCES


def lane_called_bindings():
    """lane -> the bindings whose compiled code the lane's calls reach, from the map's own call evidence
    (`_LANE_SEED_CALLS`: one row per binding the lane's doors resolve, per host binding a CPU-only install routes
    it to, and per IMPORT-ALIAS OWNER of those, `host_routes`).

    WHY (lane lane-loads-2, 2026-11-28). `why[lane]["bindings"]` and `["declared"]` are the bindings a lane's Python
    NAMES. A runtime owner (`_mojolearn_runtime_trees_host`, `_mojolearn_runtime_prep_host`, ...) is named by no
    door: its functions are connected into the shared host owner at import
    (bindings/mojolearn/host_surface.py HOST_IMPORT_ALIASES) and a lane runs them by calling `trees_native_call`,
    `labels_native_call`, `family_native_call` on that owner. tools/release_families.py derive read the names
    alone and saw no lane load nine of the twelve runtime owners (`loaders`: 0 lanes), so a lane whose label
    encoding runs in the prep owner had `prep` in its set only by the accident of another name. A release that
    rebuilt one family could then have kept the columns of a lane that runs it: the dangerous direction.

    A binding counts when the lane takes it whole (a door the lane runs whole resolves it), names at least one of
    its exports, or its contribution holds a file beyond the binding source. A binding the lane only connects
    (narrow, no export named: the source alone) is NOT added here; the names in `bindings`/`declared` still carry
    it for the caller. Read-only over the derived map: this adds bindings for a caller to union, it removes none."""
    lane_sources()
    out = {}
    for lane, calls in (_LANE_SEED_CALLS or {}).items():
        names = set()
        for src, wide, exports, got in calls:
            name = os.path.basename(src)[:-len(".mojo")]
            if os.path.dirname(src) != "bindings" or not name.startswith("_mojolearn"):
                continue    # not a binding source (every row is one today; a row that is not names no binding)
            if wide is True or exports or set(got) - {src}:
                names.add(name)
        out[lane] = names
    return out


def _lane_symbol_files(fn, harness, symbols):
    """Python definitions named by a fixture, before following their native bindings."""
    return {name: symbols[name] for name in _seed_names(fn, vars(harness)) if symbols.get(name)}


def lane_public_symbols(harness):
    """The source-selector's matched names without expanding native import closures."""
    symbols = _python_symbols(_python_files())
    return {name: set(_lane_symbol_files(fn, harness, symbols)) for name, fn in harness.LANES.items()}


#: The per-lane function a forked worker of `_lane_map_parallel` runs, and the `_read` cache keys the parent held
#: when it forked (so a worker hands back only the paths it read itself).
_FORK_JOB = None
_FORK_READ_KEYS = frozenset()
LANE_MAP_WORKERS_ENV = "MOJOLEARN_LANE_SELECT_WORKERS"


def lane_map_workers():
    """Workers for the per-lane derivation: the cores this process may run on (affinity, else the CPU count).
    `MOJOLEARN_LANE_SELECT_WORKERS` sets a lower count only where a MEASURED memory limit forces it (AGENTS.md hard
    rules: the worker count comes from the cores and the measured memory per worker)."""
    raw = os.environ.get(LANE_MAP_WORKERS_ENV, "").strip()
    if raw:
        return max(1, int(raw))
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def _fork_lane_chunk(lanes):
    """In a forked worker: (lane, _FORK_JOB(lane)) for each lane, and the `_read` paths this worker read."""
    out = [(lane, _FORK_JOB(lane)) for lane in lanes]
    return out, [path for path in _read.cache if path not in _FORK_READ_KEYS]


def _lane_map_parallel(job, lanes):
    """[(lane, job(lane))] in the order of `lanes`, the lanes split across the cores (tools/release_families.py
    check --loads derived the map on one core of ten for 13.5 min: lane tooling-tests-f, 2026-12-02).

    Each lane's derivation is a pure function of the tree, the lane and the all-lane facts computed before the
    call; the memos it fills are pure too, so a worker that fills its own copy gets the same answer the serial walk
    did (proved equal on a lane subset: tools/ops/lane_map_parallel_equal.py). Workers are FORKED so they inherit
    the closures, the memos and any test-seeded `_read` text. The paths a worker read are read again in the parent,
    so `_read.cache`, which the in-process memo validates against and which some readers list, holds what a serial
    walk would. One worker (or no `fork` on the platform) runs the lanes in this process."""
    global _FORK_JOB, _FORK_READ_KEYS
    lanes = list(lanes)
    workers = min(lane_map_workers(), len(lanes))
    context = None
    if workers > 1:
        import multiprocessing
        try:
            context = multiprocessing.get_context("fork")
        except ValueError:
            context = None
    if context is None:
        return [(lane, job(lane)) for lane in lanes]
    # small chunks, many per worker: lanes differ a lot in cost (a byte-LM lane walks far more than a scaler lane)
    size = max(1, len(lanes) // (workers * 8))
    chunks = [lanes[i:i + size] for i in range(0, len(lanes), size)]
    _FORK_JOB, _FORK_READ_KEYS = job, frozenset(_read.cache)
    got, read = {}, set()
    try:
        with context.Pool(workers) as pool:
            for results, paths in pool.imap_unordered(_fork_lane_chunk, chunks):
                got.update(results)
                read.update(paths)
    finally:
        _FORK_JOB, _FORK_READ_KEYS = None, frozenset()
    for path in sorted(read):
        _read(path)
    return [(lane, got[lane]) for lane in lanes]


def _derive_lane_sources():
    """`lane_sources`' derivation itself (one process, minutes on this tree)."""
    global _LANE_SOURCES
    ib = identity_break()
    hs = host_surface()
    py_files = _python_files()
    symbols = _python_symbols(py_files)
    routed = host_routes(hs)                     # GPU binding -> host bindings, as _backend routes
    alias_targets = {alias["binding"] for aliases in getattr(hs, "HOST_IMPORT_ALIASES", {}).values()
                     for alias in aliases}
    adapted = {k: v["family"] for k, v in hs.ADAPTED_MODULES.items()}
    family_of_binding = {f["binding"]: f["family"] for f in hs.FAMILIES}
    seed_cache = {}
    restricted = {}

    def seed_key(src, used, wide, ops):
        """`binding_seeds`' memo key. The lane's operations decide which
        dispatcher branches its calls can enter (`dispatch_view`); the key
        carries the part the binding's own import closure can tell apart
        (`OperationSet.restricted`), so lanes share the walk."""
        exports = _binding_exports(src)
        delegated = _delegated_exports(src)
        hit = tuple(sorted(e for e in used if e in exports or e in delegated))
        if ops is not None:
            if (ops, src) not in restricted:
                restricted[(ops, src)] = ops.restricted(_closure_vocabulary(src))
            ops = restricted[(ops, src)]
        return (src, hit, wide, ops)
    read_by_name = {}        # seed_cache key -> the files of it read definition by definition
    door_files = frozenset(_door_routes.DOOR_FILES)
    door_sources = frozenset(door_route_sources())   # empty when the door view was refused (nothing was narrowed)
    native_names = {}        # seed_cache key -> names used by the reached native bodies
    native_passed = {}       # seed_cache key -> operations those bodies pass (`passed_operations`)

    def binding_seeds(src, used, wide=True, mark=True, ops=None):
        """The Mojo files ONE binding contributes to a lane whose door calls
        `used`.

        A binding is a multiplexer: bindings/_mojolearn_core_host.mojo carries
        the k-means, DBSCAN, k-NN and scaler oracles at once, so following its
        whole import closure handed every lane of the family every oracle in
        it, and a change to one oracle selected the whole registry (measured
        2026-09-16, when it held 199: glm/host/qn_oracle.mojo selected 163 and
        cluster/host/kmeans_oracle.mojo all 199). Each EXPORT is resolved to
        the imported symbols ITS OWN function body names, and only those
        modules are followed. The binding source itself is always included,
        because a change to it does reach the lane, but its imports are not
        followed wholesale.

        A lane whose door calls none of this binding's exports gets the whole
        closure back. "I could not tell" has to stay wide.

        EXCEPT FOR A BINDING EVERY LANE REACHES (`wide` False). Three doors
        are in EVERY lane's import closure on this tree, through the shared
        buffer helpers: `_forest_host.py`, `_byte_lm_impl.py` and
        `_byte_lm_host.py`. So every lane resolved the forest and byte LM
        bindings, every lane's door called none of THEIR exports, every lane
        took this whole-closure fallback, and `gbdt/gbdt_host_predict.mojo`
        and the whole mamba tree selected all 211 lanes. That is the same
        symptom the syntax rule above was written for, arriving by a second
        road: the prose was one source of the edge and the import closure is
        another. Reaching a binding that everything reaches says nothing about
        one lane, so such a binding contributes its SOURCE only, and a change
        to the binding file still selects every lane."""
        if wide is False:
            if mark:
                narrowed_files.add(src)
            return {src}
        exports = _binding_exports(src)
        delegated = _delegated_exports(src)
        key = seed_key(src, used, wide, ops)
        hit, ops = key[1], key[3]
        if key not in seed_cache:
            if not hit:
                # NO EXPORT OF THIS BINDING IS CALLED. For a binding the lane
                # reaches on its own the answer stays wide (whole closure: "I
                # could not tell"). For a binding EVERY lane reaches through a
                # shared helper and this lane is not declared for (`wide` is
                # "narrow"), no call means the lane does not run it: the source
                # alone, so a change to the binding file still selects the
                # lane. Since 2026-09-23 a declared lane is also PER EXPORT
                # rather than whole: `_mode.py` resolves the core binding for
                # every estimator, and taking `_mojolearn_core_host` entire for
                # each of them handed the k-means oracles to the scaler lanes.
                seed_cache[key] = {src} if wide == "narrow" else _mojo_closure([src])
                read_by_name[key] = {src} if wide == "narrow" else set()
                native_names[key] = set() if wide == "narrow" else set().union(*[
                    _mojo_export_refs(_read(f)) for f in seed_cache[key] if f.endswith(".mojo")])
                native_passed[key] = set() if wide == "narrow" else set().union(*[
                    passed_operations(_read(f)) for f in seed_cache[key] if f.endswith(".mojo")])
            else:
                blocks = _mojo_blocks_for(src)
                syms = _mojo_import_symbols(src)
                params = _binding_export_params(src)
                seeds, pending, named, refs, passed = set(), [], set(), set(), set()
                for export in hit:
                    if export not in exports:
                        # REGISTERED BY A FUNCTION THE BINDING IMPORTS
                        # (`_delegated_exports`): the impl is that file's.
                        pending.append(delegated[export])
                        continue
                    # A PARAMETRIZED IMPL'S PARAMETERS ARE PART OF THE EXPORT:
                    # the executor struct in `gemm_py[DevExec]` is where its
                    # arithmetic lives (`_binding_export_params`).
                    for name in params.get(export, ()):
                        seeds |= syms.get(name, set())
                    # THE EXPORT'S BODY IS NOT ONLY THE FUNCTION NAMED. An
                    # export reaches a Mojo file two ways this scan used to
                    # miss, and both are the ordinary spelling here:
                    #  * the impl is IMPORTED, not defined in the binding file.
                    #    `def_function[forest_prepare_gpu_binding[True]]` names
                    #    a function in bindings/forest_inference_binding_door.mojo,
                    #    so `blocks.get` returned "" and the export
                    #    contributed nothing at all.
                    #  * the impl calls a helper DEFINED IN THE SAME FILE which
                    #    is where the imported symbol appears.
                    #    `rf_predict_proba_gpu_parallel_binding` calls the
                    #    file-local `_rf_predict_gpu_parallel`, and only that
                    #    helper names `forest_predict_gpu`.
                    # Both are closed here: the export's name is resolved as an
                    # imported symbol in its own right, and the bodies are
                    # followed through the file's own functions.
                    bodies, seen, stack = [], set(), [exports[export]]
                    while stack:
                        name = stack.pop()
                        if name in seen:
                            continue
                        seen.add(name)
                        pending.extend(_mojo_named_imports(src, {name}))
                        body = blocks.get(name)
                        if body is None:
                            continue
                        if ops is not None:
                            body = dispatch_view(body, ops)[0]
                        bodies.append(body)
                        # the identifiers of the body, not a regex per block
                        # (same word boundaries; it ran per file-local name)
                        idents = set(_MOJO_IDENT_RE.findall(body))
                        for other in blocks:
                            if other not in seen and other in idents:
                                stack.append(other)
                    body = "\n".join(bodies)
                    named.update(_MOJO_IDENT_RE.findall(body))
                    refs.update(_mojo_export_refs(body))
                    passed.update(passed_operations(body))
                    pending.extend(_mojo_named_imports(src, set(_MOJO_IDENT_RE.findall(body))))
                # PUBLISHED NATIVE ENTRIES (`_published_entries`). A lane that
                # calls an export of this image is connected to it, and its
                # native owners reach the image's other operations through the
                # entry the image publishes, by operation number and with no
                # export name to read. The entry is followed like an export,
                # over the file's exact definitions: the image struct whose
                # static methods it dispatches to is one of them
                # (`_GbdtHostImage`), which the def-to-def blocks above do not
                # hold under its own name.
                published = _published_entries(src)
                if published:
                    units = _mojo_defs_for(src)[0]
                    bodies, seen, stack = [], set(), sorted(published)
                    while stack:
                        name = stack.pop()
                        if name in seen:
                            continue
                        seen.add(name)
                        body = units.get(name)
                        if body is None:
                            continue
                        if ops is not None:
                            body = dispatch_view(body, ops)[0]
                        bodies.append(body)
                        idents = set(_MOJO_IDENT_RE.findall(body))
                        stack.extend(other for other in units if other not in seen and other in idents)
                    body = "\n".join(bodies)
                    idents = set(_MOJO_IDENT_RE.findall(body))
                    named.update(idents)
                    refs.update(_mojo_export_refs(body))
                    passed.update(passed_operations(body))
                    pending.extend(_mojo_named_imports(src, idents))
                # An imported symbol is followed definition by definition
                # into the file defining it (`_mojo_symbol_reach`), so a
                # thin-shell binding's impl module does not hand every
                # export's oracles to every lane.
                reached, whole = _mojo_symbol_reach(pending, named, refs, ops, passed)
                closed = _mojo_closure(seeds | whole)
                seed_cache[key] = closed | reached | {src}
                read_by_name[key] = (reached | {src}) - closed
                # The exports these bodies can run are their call sites
                # (`_mojo_export_refs`), not every word; `named` stays the
                # import-following input above.
                for f in closed:
                    if f.endswith(".mojo"):
                        refs.update(_mojo_export_refs(_read(f)))
                        passed.update(passed_operations(_read(f)))
                native_names[key] = refs
                native_passed[key] = passed
            if door_sources and not door_files.isdisjoint(seed_cache[key]):
                # A CONTRIBUTION THAT READS A CLASSICAL DOOR FILE reads it through the door view (`_door_view`),
                # whose branches were decided from the operation table and the route tests: those files are
                # part of the contribution, whole (never narrowed by definition), so an edit to a leaf number,
                # a name or a range test selects every lane whose door branches it decided.
                seed_cache[key] = set(seed_cache[key]) | door_sources
                read_by_name[key] = set(read_by_name[key]) - door_sources
        if mark and wide is not False:
            narrowed_files.update(read_by_name[key])
        return seed_cache[key]

    sources, why = {}, {}
    sinks = enumerator_files() | _reexport_registries()

    # PASS ONE: each lane's Python doors and the bindings they resolve. Held
    # first because the next pass needs to know which bindings EVERY lane
    # resolves, and that is a measurement over all the lanes, not a list.
    reach, seeds_of, seed_members, syntax_of = {}, {}, {}, {}
    door_bindings = resolved_bindings
    class_routes = host_class_routes()

    def pass_one(lane):
        """PASS ONE for ONE lane (a pure function of the tree and the lane; run across the cores by
        `_lane_map_parallel`): (reach, seeds, members, syntax)."""
        fn = ib.LANES[lane]
        matched = _lane_symbol_files(fn, ib, symbols)
        seeds, members = set(), {}
        for name, paths in matched.items():
            for rel in paths:
                seeds.add(rel)
                stem = os.path.basename(rel)[:-3]
                if stem == "__init__" and os.path.dirname(rel) != PKG:
                    stem = os.path.basename(os.path.dirname(rel))
                if name in (stem, stem.lstrip("_")):
                    members[rel] = None  # the lane reaches the module object
                elif rel not in members or members[rel] is not None:
                    members.setdefault(rel, set()).add(name)
        entered, doors_entered = {}, {}
        files = _python_closure(seeds, sinks, regions=True, entered=entered,
                                follow=_followed_seeds(seeds), doors_entered=doors_entered,
                                seed_names=_hub_door_seed_names(members))
        doors = files - set(sinks)
        # A SINK'S LITERAL LOADS in the region the lane runs (`sink_region_loads`):
        # loads, not names, so they are this lane's bindings by syntax.
        sink_loads = set().union(*[sink_region_loads(rel, names)[0] for rel, names in entered.items()]) \
            if entered else set()
        # A DOOR'S `connect_bindings` LITERALS in the region the lane runs (`door_region_loads`, lane
        # select-jump-1): the same narrow loads, for a file that is not a registry.
        door_loads = set().union(*[door_region_loads(rel, names) for rel, names in doors_entered.items()]) \
            if doors_entered else set()
        bindings = door_bindings(doors) | sink_loads | door_loads
        reach[lane] = (set(matched), files, doors, bindings)
        seeds_of[lane] = seeds
        seed_members[lane] = members
        # The bindings a door names BY SYNTAX, without the `host_model` class
        # routes `resolved_bindings` adds (`route_only` below).
        syntax_of[lane] = ({b for rel in doors for b in _binding_names(rel)} | sink_loads | door_loads) & bindings
        return reach[lane], seeds_of[lane], seed_members[lane], syntax_of[lane]

    for lane, got in _lane_map_parallel(pass_one, list(ib.LANES)):
        reach[lane], seeds_of[lane], seed_members[lane], syntax_of[lane] = got
    ubiquitous = set.intersection(*[b for _, _, _, b in reach.values()]) if reach else set()
    # THE PYTHON FILES EVERY LANE REACHES: the shared helpers (`_buffer.py`,
    # `_array.py`) and the host doors they import for their native helpers.
    ubiquitous_py = set.intersection(*[f for _, f, _, _ in reach.values()]) if reach else set()
    # THE OPERATIONS EVERY LANE CAN PASS (`OperationSet`): what the IMPORT-TIME
    # code of the files every lane reaches spells (`_import_time_names`). The
    # own walk stops at those files and their import-time code runs in every
    # lane's process; a method of a class they define runs only when called,
    # and a lane that calls it names it in its own walk.
    ubiquitous_ops = set().union(*[_import_time_names(rel, operations=True)
                                   for rel in ubiquitous_py if rel.endswith(".py")])

    def door_sinks_of(lane):
        """The sinks that are this lane's OWN door: a followed seed
        (`_followed_seeds`) that not every lane reaches. Read as a door (its
        syntax bindings, its names, "no export named" wide for a seed), the
        treatment `neighbors.py` and `_hierarchy_impl.py` had before the
        four-binding cap made them sinks. Their literal loads beyond that
        syntax (`connect_bindings`) stay narrow. 2026-11-05: taking those
        loads WIDE instead handed the k-NN and agglomerative lanes the whole
        core and x_cluster host closures, and with them
        cluster/host/kmeans_oracle.mojo (102 of 513 lanes on the CPU leg)."""
        return (_followed_seeds(seeds_of[lane]) & sinks) - ubiquitous_py

    for lane in reach:
        own_doors = door_sinks_of(lane)
        if own_doors:
            matched, files, doors, bindings = reach[lane]
            extra = door_bindings(own_doors)
            reach[lane] = (matched, files, doors, bindings | extra)
            syntax_of[lane] |= {b for rel in own_doors for b in _binding_names(rel)} & extra

    connected_names = set().union(*[b for _, _, _, b in reach.values()]) if reach else set()
    for binding in tuple(connected_names):
        connected_names.update(routed.get(binding, ()))
        if binding in adapted:
            connected_names.add(f"_mojolearn_{adapted[binding]}_host")
    native_exports = set().union(*[set(_binding_exports(os.path.join("bindings", b + ".mojo")))
                                  for b in connected_names])
    dispatchers = {}
    for binding in sorted(connected_names):
        for export, implementations in _generic_dispatch_exports(os.path.join("bindings", binding + ".mojo")).items():
            dispatchers.setdefault(export, set()).update(implementations)

    alias_hubs = frozenset(getattr(hs, "HOST_IMPORT_ALIASES", {}))
    every_process_py = frozenset(rel for rel in package_import_time_closure() if rel.endswith(".py"))
    routed_of = {}

    def routed_for(lane):
        """(`routed` for ONE lane, the runtime owners it does not load).
        `routed` hands every lane that loads the shared host owner every owner
        connected into it; since lane host-owner-load-1 a family's owner is
        connected by that family's import, so the owners no file the lane
        reaches connects or names an entry of are left out for it
        (`lane_unloaded_owners`, over the lane's own reach and the files
        `import mojolearn` runs). An unresolved lane keeps every owner, and
        `routed` itself is unchanged for every other reader."""
        if lane not in routed_of:
            unloaded = lane_unloaded_owners(set(reach[lane][1]) | every_process_py, hs)
            table = routed if not unloaded else {
                b: (set(hosts) - unloaded if b in alias_hubs else hosts) for b, hosts in routed.items()}
            routed_of[lane] = (table, unloaded)
        return routed_of[lane]

    own_cache, own_limitations = {}, {}

    def _own(lane):
        """(the bindings this lane is declared for, the names its OWN doors
        call, the bindings a door it runs whole resolves), all from the walk
        WITHOUT PASSING THROUGH A FILE EVERY LANE REACHES (2026-09-23; this was
        the manifest's `training_lanes` and `inference_lanes`, a hand-kept list).

        `_buffer.py` imports `_forest_host` and `_byte_lm_host` for the native
        helpers (`_host_native`), so every lane's closure holds both doors and
        every lane resolves both bindings. The lanes that BELONG to those
        families reach the door another way: `language_model.py`, which a byte
        LM lane names, imports `_byte_lm_host` itself; a CTR-table lane imports
        `_forest_host` by name. So the walk from the lane's seeds is repeated
        with the ubiquitous files as sinks (entered, not followed), symbol by
        symbol (`_own_walk`), each door read only in the REGION the lane
        imported (`_region_nodes`): a door imported for three save-format
        helpers contributes those helpers' calls, not its classes' fits.
        `ols` reaches `_forest_host.py` only through `_buffer.py` and is not
        declared for the forest host; `byte-lm` reaches it from its own door
        and is."""
        if lane not in own_cache:
            # A public class/function is the root, not every class sharing
            # its source file. Module-object roots remain whole. Import-time
            # initializers and opaque module consumers retain their edges.
            walk = _own_walk(seeds_of[lane], sinks | ubiquitous_py,
                             follow=_followed_seeds(seeds_of[lane]), seed_names=seed_members[lane])
            declared, whole, used = set(), set(), set()
            # A SINK THAT IS THIS LANE'S OWN DOOR is read as the door it is
            # (`_door_sinks`), never through its loads alone.
            own_doors = door_sinks_of(lane)
            regions = {rel: _region_nodes(rel, wanted) for rel, wanted in walk.items()
                       if rel not in sinks or rel in own_doors}
            deferred, live = set(), set()
            for rel, nodes in regions.items():
                candidates, consumed = _deferred_factory_calls(rel, nodes, walk[rel])
                deferred.update(candidates)
                live.update(consumed)
            deferred -= live
            limitations = {}
            for rel, wanted in walk.items():
                if rel in own_doors:
                    # its literal loads (`connect_bindings` included) join as
                    # narrow bindings; the door rule below decides the rest
                    declared |= sink_region_loads(rel, wanted)[0]
                if rel in sinks and rel not in own_doors:
                    # A sink is entered, not read as a door; what its region
                    # LOADS by a literal, and the exports of exactly those
                    # loads that region reads, are the lane's own
                    # (`sink_region_loads`). Never whole through a sink.
                    loads, names = sink_region_loads(rel, wanted)
                    declared |= loads
                    if rel not in ubiquitous_py:
                        # a file every lane enters says nothing about this one
                        # (the rule `binding_seeds` keeps for a binding every
                        # lane reaches): its loads stay the source alone
                        used |= names
                    continue
                nodes = regions[rel]
                found = _binding_names_in(rel, nodes)
                for node in nodes:
                    if isinstance(node, ast.ClassDef):
                        found |= class_routes.get(node.name, set())
                declared |= found
                if wanted is None or rel in seeds_of[lane]:
                    # RESOLVED BY A PUBLIC ROOT OR WHOLE DOOR (a seed, a
                    # module imported whole, a subclass): the binding is this lane's
                    # own and "no export named" stays wide. Resolved only inside
                    # a few imported helpers (`_restore_mode` from
                    # linear_model.py loads the estimators binding to read a
                    # saved mode), what those helpers name is all the lane asks
                    # of it, and nothing named is the source alone: the kmeans
                    # lane took the whole GLM host tree through that helper.
                    whole |= found
                region_used = _executed_names(rel, nodes, wanted, deferred, native_exports)
                used |= region_used
                limitations.update(_native_dispatch_references(rel, nodes, region_used, dispatchers))

            def exists(b):
                return os.path.exists(os.path.join(ROOT, "bindings", b + ".mojo"))
            declared, whole = {b for b in declared if exists(b)}, {b for b in whole if exists(b)}
            for group in (declared, whole):
                for b in list(group):
                    # An import ALIAS serves a few named functions of `b`, not
                    # the lane's whole door: never whole through `b`, so a
                    # lane calling none of them takes its source, and one that
                    # calls them takes those exports (tokenizer lanes took
                    # every classical oracle through the alias otherwise).
                    group |= routed_for(lane)[0].get(b, set()) - (alias_targets if group is whole else set())
                    if b in adapted:
                        group.add(f"_mojolearn_{adapted[b]}_host")
            own_cache[lane] = (declared, used, whole)
            own_limitations[lane] = limitations
        return own_cache[lane]

    def _whole(lane, binding):
        """Is `binding` resolved by a door this lane runs whole (see `_own`)."""
        return binding in _own(lane)[2]

    seed_calls, precision_paths, cpu_route_only, device_calls = {}, {}, {}, {}
    route_cache = {}
    alias_sources = sorted(os.path.join("bindings", b + ".mojo") for b in alias_targets)

    def route_use(host):
        """(the exports of `host` its `host_model` route can call, the files
        those calls compile) on a GPU install: `host_route_names`, closed over
        the native definitions the route's own operations reach through the
        host binding and the import-alias owners (`classical_native_call`),
        read for the route's operations alone (`dispatch_view`)."""
        if host not in route_cache:
            src = os.path.join("bindings", host + ".mojo")
            names = set(host_route_names(host))
            op_names = names | ubiquitous_ops
            srcs = [src] + [a for a in alias_sources if a != src]
            exports_of = {a: set(_binding_exports(a)) | set(_delegated_exports(a)) for a in srcs}
            while True:
                ops = OperationSet(op_names)
                spelled = set()
                for a in srcs:
                    binding_seeds(a, names, "narrow", mark=False, ops=ops)
                    spelled |= native_passed[seed_key(a, names, "narrow", ops)]
                opened = set()
                fresh = {n for n in spelled | opened if any(n in e for e in exports_of.values())} - names
                if not fresh and OperationSet(op_names | spelled | opened) == ops:
                    break
                names |= fresh
                op_names |= spelled | fresh | opened
            got = binding_seeds(src, names, "narrow", mark=False, ops=ops)
            route_cache[host] = (tuple(sorted(names & exports_of[src])), frozenset(got))
        return route_cache[host]

    def import_use():
        """The bindings whose code `import mojolearn` runs (`import_called_bindings`): those with an export the
        package's import-time code calls (`_import_time_called`), closed like `route_use` over the exports the
        native bodies of those calls reach for the operations import-time code passes. Read narrow for every
        binding (no export named: nothing of it runs at import), with `mark=False`: no lane's selection changes."""
        closure = sorted(rel for rel in package_import_time_closure() if rel.endswith(".py"))
        names = set().union(*[_import_time_called(rel) for rel in closure]) if closure else set()
        op_names = set(names) | ubiquitous_ops | set().union(*[_import_time_names(rel, operations=True)
                                                               for rel in closure])
        srcs = sorted({os.path.join("bindings", b + ".mojo") for b in connected_names | alias_targets
                       if os.path.exists(os.path.join(ROOT, "bindings", b + ".mojo"))})
        exports_of = {a: set(_binding_exports(a)) | set(_delegated_exports(a)) for a in srcs}
        every = set().union(*exports_of.values()) if exports_of else set()
        names &= every
        while True:
            ops = OperationSet(op_names)
            spelled, found = set(), set()
            for a in srcs:
                binding_seeds(a, names, "narrow", mark=False, ops=ops)
                key = seed_key(a, names, "narrow", ops)
                spelled |= native_passed[key]
                found |= native_names[key] & every
            fresh = found - names
            if not fresh and OperationSet(op_names | spelled) == ops:
                break
            names |= fresh
            op_names |= spelled | fresh
        out = set()
        for a in srcs:
            got = binding_seeds(a, names, "narrow", mark=False, ops=ops)
            if (names & exports_of[a]) or set(got) - {a}:
                out.add(os.path.basename(a)[:-len(".mojo")])
        return sorted(out)
    import_called = import_use()
    narrowed_files = set()     # rebound per lane by one_lane (binding_seeds reads it through this scope)

    def one_lane(lane):
        """The per-lane derivation (a pure function of the tree, the lane and the all-lane facts above; run
        across the cores by `_lane_map_parallel`): what the lane contributes to each of the maps."""
        nonlocal narrowed_files
        matched, files, doors, bindings = reach[lane]
        # THE NAMES THIS LANE'S OWN DOORS CALL (2026-09-23; this was every
        # door in the closure). `_byte_lm_impl.py` is in every closure through
        # `_buffer.py` and calls every byte LM export, so names over ALL doors
        # made every lane a caller of `byte_lm_run` and handed `ols` the mamba
        # modeling tree, and `_glm_impl.py` reached the same way made 187 lanes
        # callers of `qn_fit`. The own walk stops at the files every lane
        # reaches, so its names are what this lane itself asks of a binding:
        # `all_finite_f32` through `_buffer.py`, never `byte_lm_run`.
        used = set(_own(lane)[1])
        limitations = own_limitations[lane]
        limitation_keys = sorted(limitations)
        origins = {}
        limitation_paths = precision_paths[lane] = {}
        # Bitsets avoid duplicating each lane's thousands of source paths
        # once per unresolved reference. This affects reporting only.
        for index, key in enumerate(limitation_keys):
            record, flag = limitations[key], 1 << index
            origins[record["export"]] = origins.get(record["export"], 0) | flag
            limitation_paths[record["source"]] = limitation_paths.get(record["source"], 0) | flag
        mojo = set()
        binding_use = {}
        # EVERY BINDING CONTRIBUTION, RECORDED (lane/lane-select-mojo,
        # 2026-10-12): (binding source, wide, the exports this lane calls in
        # it, the files it contributed). `mojo_edit_lanes` reads it to tell a
        # Mojo file a lane reaches through named exports (the definition graph
        # can narrow it) from one it reaches through a whole-closure fallback
        # (the old whole-file rule stands for that lane).
        calls = seed_calls[lane] = []
        narrowed_files = set()     # files a contribution read per definition, not closed over

        # Public operations now call native owners, which call numerical
        # exports by the names in their ABI tables. Python-only name scanning
        # missed, for example, UMAP's fit exports after fit moved to Mojo.
        # Close the existing binding set over names in the native bodies it
        # actually reaches. Unresolved bodies keep the same whole-file rule.
        connected = set(bindings)
        for binding in bindings:
            connected.update(routed_for(lane)[0].get(binding, ()))
            if binding in adapted:
                connected.add(f"_mojolearn_{adapted[binding]}_host")
        native_sources = [(os.path.join("bindings", b + ".mojo"),
                           True if _whole(lane, b) else "narrow") for b in sorted(connected)]
        exports_available = set().union(*[set(_binding_exports(src)) | set(_delegated_exports(src))
                                         for src, _ in native_sources])
        # THE OPERATIONS THIS LANE CAN PASS to a dispatcher (`OperationSet`,
        # `dispatch_view`): its own names, the files every lane reaches, and
        # every literal the native definitions it reaches spell, to a fixed
        # point together with the exports below.
        op_names = set(used) | ubiquitous_ops
        ops = OperationSet(op_names)
        while True:
            found, origins_grew, spelled = set(), False, set()
            for src, wide in native_sources:
                binding_seeds(src, used, wide, ops=ops)
                exports = set(_binding_exports(src)) | set(_delegated_exports(src))
                key = seed_key(src, used, wide, ops)
                spelled |= native_passed[key]
                reached_exports = native_names[key] & exports_available
                found.update(reached_exports)
                # Reporting follows each export separately. Sharing a native
                # library is not evidence that its unrelated entry executes.
                # `mark=False` leaves the selection's conformance bookkeeping
                # unchanged; these extra cache entries are diagnostics only.
                for name in used & exports:
                    tags = origins.get(name, 0)
                    if not tags:
                        continue
                    binding_seeds(src, {name}, "narrow", mark=False, ops=ops)
                    for reached_name in native_names[seed_key(src, {name}, "narrow", ops)] & exports_available:
                        previous = origins.get(reached_name, 0)
                        if tags & ~previous:
                            origins[reached_name] = previous | tags
                            origins_grew = True
            # CONTEXT DOORS (`context_doors`): a key the native text spells
            # hands over what the Python that filled it names.
            # (`context_doors` is not applied here: read per function it handed
            # every lane every export, measured 2026-11-01; see its docstring.)
            opened = set()
            fresh = found - used
            op_names |= spelled | fresh | opened
            grown = OperationSet(op_names)
            if not fresh and not origins_grew and grown == ops:
                break
            used.update(fresh)
            ops = grown
        LANE_OPERATIONS[lane] = ops

        def recorded_seeds(src, wide=True):
            got = binding_seeds(src, used, wide, ops=ops)
            exports_of = _binding_exports(src)
            calls.append((src, wide, tuple(sorted(e for e in used if e in exports_of)), frozenset(got)))
            for name in used & (exports_of.keys() | _delegated_exports(src).keys()):
                tags = origins.get(name, 0)
                if tags:
                    evidence_files = binding_seeds(src, {name}, "narrow", mark=False, ops=ops)
                    for file in evidence_files & got:
                        limitation_paths[file] = limitation_paths.get(file, 0) | tags
            return got
        source_only_hosts = set()
        for binding in bindings:
            gpu_src = os.path.join("bindings", binding + ".mojo")
            # PER EXPORT FOR EVERY BINDING (2026-09-23). Wide (no export named
            # means the whole closure) only for a binding a door the lane runs
            # whole resolves; narrow (no export named means the source alone)
            # for one reached through a shared helper or inside a few imported
            # helpers. Before this the fallback was whole for every binding a
            # lane's doors named at all, and the manifest's lane lists were
            # what kept the shared ones from handing over their trees.
            wide = True if _whole(lane, binding) else "narrow"
            binding_use[binding] = dict(wide=wide, exports=sorted(e for e in used if e in _binding_exports(gpu_src)))
            mojo |= recorded_seeds(gpu_src, wide)
            for host in sorted(routed_for(lane)[0].get(binding, ())):
                host_src = os.path.join("bindings", host + ".mojo")
                # WHOSE CPU PATH IS THIS. A lane is served by a host binding
                # when it reaches it on its own (`_declared`), so a lane that
                # merely references the GPU family through a shared helper gets
                # only the binding source (a change to the file still selects
                # the lane) rather than its whole oracle
                # closure. Without this rule every lane that merely referenced
                # the GPU family inherited every oracle in its host binding:
                # glm/host/qn_oracle.mojo selected 141 lanes on 2026-09-16,
                # among them agglomerative, dbscan and the gbdt lanes, none of
                # which has a quasi-Newton solver anywhere near it.
                # PER EXPORT, never "whole". A host binding is the multiplexer
                # this rule was written for: taking _mojolearn_core_host entire
                # hands every core lane the k-means, DBSCAN, k-NN and scaler
                # oracles at once. A lane not declared for it (reached through
                # a shared helper only) falls back to the source, not the tree.
                host_seeds = recorded_seeds(host_src, True if _whole(lane, host) else "narrow")
                if host_seeds == {host_src}:
                    source_only_hosts.add(host_src)
                mojo |= host_seeds
        # THE HOST FAMILIES THIS LANE BELONGS TO, from the host bindings it is
        # declared for by code (`_declared`), never from a lane list.
        hosts = set(bindings) | set().union(*[routed_for(lane)[0].get(b, set()) for b in bindings]) \
            | {f"_mojolearn_{adapted[b]}_host" for b in bindings if b in adapted}
        fams = {family_of_binding[b] for b in hosts if b in family_of_binding and _whole(lane, b)}
        for fam in fams:
            src = hs.binding_source(fam)
            # NOTHING FROM THE MANIFEST'S HAND-KEPT LISTS (2026-09-23). This
            # used to add the family's `host_modules` when no export resolved
            # by name, and its `loaded_by` doors always. Both are declarations
            # a person keeps, and the day a kernel moves to a file the list does
            # not name the short selection reads "nothing affected". The
            # binding's own compiled closure (`binding_seeds` with no hit:
            # `_mojo_closure([src])`, the build's walk) is the derived answer
            # and is never narrower than the declaration; the doors are in the
            # lane's Python closure already, or the lane does not load them.
            mojo |= recorded_seeds(src)
            mojo.add(hs.build_shim(fam))
        # THE SOURCE CARRIES ITS EXECUTORS (lane/lazy-imports-2, 2026-10-11).
        # A host binding taken as its source alone (the lane loads the binary on
        # a CPU-only install and calls none of its exports) still links every
        # struct the source imports, among them conformers of a repo trait
        # (`HostExec` in bindings/_mojolearn_x_sequence_host.mojo). A lane that
        # reaches the trait through the GPU twin (`DeviceExec`) then reached the
        # declaration and not the host implementation: embedding and
        # embedding-sort, once the `np` false seed stopped handing every lane
        # the sequence doors. Widened, the safe direction, but only for a trait
        # the lane already reaches (to a fixed point): taking every conformer
        # the sources import handed 40 lanes x_cluster's host ops and with them
        # the ClusterOps trait without its device implementation.
        #
        # THE SAME FOR EVERY FILE READ BY NAME (2026-10-21). A binding read
        # per export, and an impl module read per definition one hop below it
        # (`_mojo_symbol_reach`), are in the map without the closure of what
        # they import: autograd/tape.mojo reached a byte LM host lane through
        # one export and autograd/layers.mojo, which conforms to its
        # BackwardRules, did not. Whether a definition the lane runs hands the
        # trait that struct is not read here, so a conformer such a file
        # imports comes in with its closure whenever the lane reaches the
        # trait: the same fixed point, the safe direction.
        by_name = source_only_hosts | narrowed_files
        before_conformance = set(mojo)
        if by_name:
            imported = set().union(*[_mojo_imports(h) for h in by_name])
            pending = [(f, b) for f, _, b in mojo_conformance_edges() if f in imported]
            grew = True
            while grew:
                grew = False
                for f, b in pending:
                    if b in mojo and f not in mojo:
                        mojo |= _mojo_closure([f])
                        grew = True
        sources[lane] = files | mojo
        # WHAT A DEVICE COLUMN NEVER LOADS for this lane (`device_column_lanes`):
        # files that only CPU-only routes contribute, never a file a binding the
        # lane loads on a GPU install contributes, a conformer the fixed point
        # above added, or a Python file.
        on_device = device_loaded_bindings(bindings, hs, routed_for(lane)[1])
        # A HOST BINDING A GPU INSTALL LOADS ONLY FOR `host_model` (lane
        # identity-attribution, 2026-10-31): reached through a class route
        # (`host_class_routes`: `KMeans` -> `_mojolearn_core_host` through
        # `HostKMeans`) and named by no door's syntax. The lane's own calls of
        # an export name go to the binding `_backend` resolves, which on a GPU
        # install is the GPU set (`estimator_binding`: the mode set, never a
        # host twin, unless `_CPU_ONLY`), so `kmeans_fit` named by the k-means
        # owner runs `_mojolearn.kmeans_fit` there, not the host one. What runs
        # in the host binding is what its route can call (`route_use`).
        route_only = on_device - device_loaded_bindings(syntax_of[lane], hs, routed_for(lane)[1])
        device_got, cpu_got = set(), set()
        dev_calls = device_calls[lane] = []
        for src_path, wide_, exports_, got in calls:
            name = os.path.basename(src_path)[:-len(".mojo")]
            if name not in on_device:
                cpu_got.update(got)
                continue
            if name in route_only:
                r_exports, r_got = route_use(name)
                cpu_got.update(got)
                dev_calls.append((src_path, "narrow", r_exports, r_got))
                device_got.update(r_got)
                continue
            dev_calls.append((src_path, wide_, exports_, got))
            device_got.update(got)
        cpu_route_only[lane] = frozenset(cpu_got - device_got - (mojo - before_conformance) - files)
        declared = {b for b, use in binding_use.items() if use["wide"] is True}
        declared |= {h for b in bindings for h in routed_for(lane)[0].get(b, ()) if _whole(lane, h)}
        declared |= {f"_mojolearn_{fam}_host" for fam in fams}
        why[lane] = dict(symbols=sorted(matched), python=len(files), bindings=sorted(bindings),
                         declared=sorted(declared),
                         families=sorted(fams), mojo=len(mojo), exports=len(used),
                         ubiquitous=sorted(ubiquitous), import_called=import_called, binding_use=binding_use,
                         precision_limitations=[limitations[key] for key in limitation_keys])
        return (sources[lane], why[lane], seed_calls[lane], precision_paths[lane], device_calls[lane],
                cpu_route_only[lane], LANE_OPERATIONS[lane])

    for lane, got in _lane_map_parallel(one_lane, list(reach)):
        (sources[lane], why[lane], seed_calls[lane], precision_paths[lane], device_calls[lane],
         cpu_route_only[lane], LANE_OPERATIONS[lane]) = got
    global _LANE_SEED_CALLS, _LANE_PRECISION_PATHS, _LANE_CPU_ROUTE_ONLY, _LANE_DEVICE_CALLS
    _LANE_SEED_CALLS = seed_calls
    _LANE_DEVICE_CALLS = device_calls
    _LANE_PRECISION_PATHS = precision_paths
    _LANE_CPU_ROUTE_ONLY = cpu_route_only
    _LANE_SOURCES = (sources, why)
    _remember_lane_sources()
    return _LANE_SOURCES


# ------------------------------------------------- lane_sources across resets
# THE MAP OUTLIVES A RESET OF AN UNCHANGED TREE (2026-10-24). Deriving the map
# takes minutes on this tree, and tools/test_lane_select.py resets every memo
# around each probe it writes, so the file ran past its 900 s bound. A reset
# keeps one remembered map with everything it was derived from: the content of
# every file it read (through `_read`), the size and mtime of every file under
# the root (a created, deleted or rewritten file), the git index and HEAD (the
# `_git_show` blobs), and the identity of every function and value of this
# module and of the helper modules it calls (a test that replaces one). Only an
# exact match of all of them hands the remembered map back; anything else, or
# a listing or tracked set a caller injected, derives it again.
_LS_MEMO = None
_LS_HELPER_MODULES = ("bincache", "import_metadata_effects", "mojo_registrations")
_LS_NOT_INPUTS = {"_ENUMERATORS", "_LANE_SOURCES", "_SOURCE_HASHED", "_TRACKED", "_CONSTANTS", "_EXTENDERS",
                  "_MOJO_CONFORMANCE", "_MOJO_IMPORTERS", "_PYTHON_FILES", "_PKG_IMPORT_CLOSURE",
                  "_HOST_CLASS_ROUTES", "_CORPUS", "_CORPUS_TEXT", "_REVERSE", "_REGISTRIES", "_INCLUDE_ROOTS",
                  "_GRAPH_REVERSE", "_LANE_SEED_CALLS", "_LANE_PRECISION_PATHS", "_LANE_CPU_ROUTE_ONLY",
                  "_HOOK_CLASSES", "_LS_MEMO", "_LANE_DEVICE_CALLS", "_DISPATCH_VOCAB", "_MOJO_CALLERS", "_DISPATCHER_NAMES", "_BINDING_HELD",
                  "_CONTEXT_DOORS"} | set(_RESET_TO_NONE) | {"_RESET_COUNT"}
# Every memo `reset_caches` drops and its counter are outputs, not inputs. `_RESET_COUNT` (2026-11-18) and
# `_IMPORT_TIME_CLOSURE` (2026-11-05) were missing: the counter's value (an int, a new object per reset) changed
# `_ls_identities()` on EVERY reset, so no remembered map was ever handed back after one and each probe of a
# clean tree derived the whole map again (minutes each; tools/test_lane_select.py ran 36 min at -n 10).


def _ls_digest(text):
    import hashlib
    return None if text is None else hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()


def _ls_tree_state():
    out = {}
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in (".git", ".pixi", "__pycache__")]
        for name in filenames:
            full = os.path.join(dirpath, name)
            try:
                st = os.stat(full)
            except OSError:
                continue
            out[os.path.relpath(full, ROOT)] = (st.st_size, st.st_mtime_ns)
    return out


def _ls_git_state():
    """HEAD and the CONTENT of the index (every staged path, mode and blob), never the index file's
    size and mtime: `git status` rewrites the index to refresh stat data without changing what is
    staged, and tools/test_lane_select.py runs it (`_refuse_if_manifest_dirty`), which threw the
    remembered map away for nothing."""
    import hashlib
    try:
        head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        staged = subprocess.run(["git", "-C", ROOT, "ls-files", "-s", "-z"],
                                capture_output=True, check=True).stdout
        return head, hashlib.sha256(staged).hexdigest()
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def _ls_identities():
    ids = {name: id(value) for name, value in globals().items() if name not in _LS_NOT_INPUTS}
    for module_name in _LS_HELPER_MODULES:
        module = sys.modules.get(module_name)
        if module is not None:
            ids.update({f"{module_name}.{name}": id(value) for name, value in vars(module).items()
                        if callable(value)})
    return ids


#: How many derived maps are remembered (most recently used last). A test that
#: probes an edited tree derives one map for the edit; the clean tree's map
#: must survive that, or restoring the tree costs a second derivation.
_LS_MEMO_SLOTS = 3


def _remember_lane_sources():
    global _LS_MEMO
    import copy
    git = _ls_git_state()
    if git is None:
        return
    entry = dict(
        result=copy.deepcopy((_LANE_SOURCES, _LANE_SEED_CALLS, _LANE_PRECISION_PATHS, _LANE_CPU_ROUTE_ONLY,
                              _LANE_DEVICE_CALLS, dict(LANE_OPERATIONS))),
        reads={path: _ls_digest(text) for path, text in _read.cache.items()},
        tree=_ls_tree_state(), git=git, ids=_ls_identities(),
        tracked=frozenset(_TRACKED) if _TRACKED is not None else None,
        python_files=list(_PYTHON_FILES) if _PYTHON_FILES is not None else None)
    _LS_MEMO = ((_LS_MEMO or [])[-(_LS_MEMO_SLOTS - 1):] if _LS_MEMO_SLOTS > 1 else []) + [entry]


def _ls_memo_matches(memo, ids, git, tree):
    if _PYTHON_FILES is not None and list(_PYTHON_FILES) != memo["python_files"]:
        return False
    if _TRACKED is not None and frozenset(_TRACKED) != memo["tracked"]:
        return False
    if ids != memo["ids"] or git != memo["git"]:
        return False
    # an entry a caller put into the read cache must be what the map read
    for path, text in _read.cache.items():
        if path not in memo["reads"] or _ls_digest(text) != memo["reads"][path]:
            return False
    if tree.keys() != memo["tree"].keys():
        return False
    for path, stat in tree.items():
        if stat != memo["tree"][path]:
            if path not in memo["reads"]:
                return False
            try:
                text = _read(path)
            except OSError:
                return False
            if _ls_digest(text) != memo["reads"][path]:
                return False
    for path, digest in memo["reads"].items():
        if path in tree and tree[path] == memo["tree"].get(path):
            continue
        try:
            text = _read(path)
        except OSError:
            return False
        if _ls_digest(text) != digest:
            return False
    return True


def _reuse_lane_sources():
    """Restore a remembered map when nothing it was derived from changed."""
    global _LANE_SOURCES, _LANE_SEED_CALLS, _LANE_PRECISION_PATHS, _LANE_CPU_ROUTE_ONLY, _LS_MEMO
    global _LANE_DEVICE_CALLS
    if not _LS_MEMO:
        return False
    ids, git, tree = _ls_identities(), _ls_git_state(), _ls_tree_state()
    for index in range(len(_LS_MEMO) - 1, -1, -1):
        memo = _LS_MEMO[index]
        if _ls_memo_matches(memo, ids, git, tree):
            import copy
            _LANE_SOURCES, _LANE_SEED_CALLS, _LANE_PRECISION_PATHS, _LANE_CPU_ROUTE_ONLY, \
                _LANE_DEVICE_CALLS, operations = copy.deepcopy(memo["result"])
            LANE_OPERATIONS.clear()
            LANE_OPERATIONS.update(operations)
            _LS_MEMO = _LS_MEMO[:index] + _LS_MEMO[index + 1:] + [memo]
            return True
    return False


# ------------------------------------------------- lane_sources across processes
# THE CLEAN CHECKOUT'S MAP IS SHARED ON DISK (tool-reds-2, 2026-11-26). Every process derived the map
# itself: ten pytest-xdist workers of tools/test_lane_select.py derived it ten times over, and each
# shard of tools/run_tool_tests.sh once more. The map of a CLEAN checkout is a function of what
# `select_cache_key` already keys on (HEAD's tree, the digest of every ignored file, every tools/*.py,
# Python, platform), so it is stored under that key beside the selection cache (`<dir>/map/`), as a
# pickle of exactly what `_remember_lane_sources` keeps. A process that finds no entry takes the
# key's lock and derives; the others block on the lock (idle, not deriving) and then load. Bypassed
# (derived, not stored, not served) when the cache is off, the checkout is not clean, a function of
# this module or its helpers is not the one imported (a test's monkeypatch), the read cache holds a
# text that is not the file's (a test's seeded edit), a listing was injected, or the checkout moved
# while the map was derived. Unlike the selection cache it is ON under pytest: the bypasses above
# are what keep a test's perturbation out, and the real map is what every other test reads.
LANE_MAP_CACHE_SCHEMA = 1
_LANE_MAP_CACHE_KEEP = 6                 # entries kept per directory (newest first)
_LS_DISK_BUSY = []                       # non-empty while this process holds a key's lock


def lane_map_cache_dir():
    """The on-disk lane map directory, or None when the cache is off."""
    raw = os.environ.get(SELECT_CACHE_ENV, "").strip()
    if raw.lower() in ("0", "off", "no", "none", "false"):
        return None
    return os.path.join(raw or os.path.join(os.path.expanduser("~"), "mojolearn-evidence", "lane-select-cache"),
                        "map")


def _ls_read_cache_is_the_tree():
    """Every text in `_read`'s cache is what `_read` would read now (no seeded edit, no fake path)."""
    for path, text in list(_read.cache.items()):
        try:
            if _read.uncached(path) != text:
                return False
        except (OSError, TypeError, ValueError):
            return False
    return True


def _ls_listings_are_the_tree():
    """The tracked set and the package listing, where already memoized, are what the tree lists now
    (a test may inject either). Each is listed afresh and the memo put back as it was."""
    for name, fresh in (("_TRACKED", tracked_files), ("_PYTHON_FILES", _python_files)):
        held = globals()[name]
        if held is None:
            continue
        globals()[name] = None
        try:
            now = fresh()
        finally:
            globals()[name] = held
        if now != held:
            return False
    return True


def _ls_disk_key():
    """(key dict, None), or (None, why the disk map is bypassed)."""
    if lane_map_cache_dir() is None:
        return None, "cache off"
    if not _select_cache_genuine():
        return None, "a selection function is not the imported one"
    if not _ls_listings_are_the_tree():
        return None, "a listing was injected"
    if not _ls_read_cache_is_the_tree():
        return None, "the read cache holds a text that is not the file's"
    state, why = _select_tree_state(dirty=True)
    if state is None:
        return None, why
    import platform
    env = {k: v for k, v in os.environ.items()
           if k.startswith("MOJOLEARN_") and k != SELECT_CACHE_ENV}
    return dict(schema=LANE_MAP_CACHE_SCHEMA, module=__name__, tool=_select_tool_digest(), env=env,
                python="%s-%d.%d" % (sys.implementation.name, sys.version_info[0], sys.version_info[1]),
                platform=sys.platform, machine=platform.machine(), **state), None


class _LaneMapDisk:
    """`with _LaneMapDisk() as disk`: `disk.loaded` is True when the map was read from disk (the
    module's map globals are then set); otherwise derive and call `disk.store()`."""

    def __init__(self):
        self.loaded, self.key, self.path, self.fd = False, None, None, None

    def __enter__(self):
        if _LS_DISK_BUSY:
            return self                  # re-entered while deriving: no second lock on the same key
        key, _why = _ls_disk_key()
        if key is None:
            return self
        import hashlib
        token = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:32]
        self.key, self.path = key, os.path.join(lane_map_cache_dir(), token + ".pickle")
        if self._load():
            return self
        try:
            import fcntl
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self.fd = os.open(self.path + ".lock", os.O_RDWR | os.O_CREAT, 0o644)
        except (OSError, ImportError):
            self._unlock()
            return self
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            # Another process is deriving this key: wait for it (idle), then read what it stored.
            # If it stored nothing (it bypassed, or failed), derive WITHOUT the lock, so a key no
            # process can store never serializes the derivations behind one another.
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX)
            except OSError:
                pass
            self._unlock()
            self._load()
            return self
        _LS_DISK_BUSY.append(self)       # this process derives the key; the others wait on the lock
        if self._load():                 # stored between our first look and the lock
            self._unlock()
        return self

    def _load(self):
        import pickle
        try:
            with open(self.path, "rb") as fh:
                body = pickle.load(fh)
        except Exception:  # noqa: BLE001 - absent, partial or foreign: a miss
            return False
        if not isinstance(body, dict) or body.get("key") != self.key:
            return False
        global _LANE_SOURCES, _LANE_SEED_CALLS, _LANE_PRECISION_PATHS, _LANE_CPU_ROUTE_ONLY, _LANE_DEVICE_CALLS
        try:
            (_LANE_SOURCES, _LANE_SEED_CALLS, _LANE_PRECISION_PATHS, _LANE_CPU_ROUTE_ONLY,
             _LANE_DEVICE_CALLS, operations) = body["result"]
        except (KeyError, TypeError, ValueError):
            return False
        LANE_OPERATIONS.clear()
        LANE_OPERATIONS.update(operations)
        self.loaded = True
        _remember_lane_sources()         # a later reset of the same tree reuses it in this process too
        return True

    def store(self):
        if self.key is None or self.loaded or _LANE_SOURCES is None:
            return
        after, _why = _ls_disk_key()     # the checkout must not have moved while the map was derived
        if after != self.key:
            return
        import pickle
        import tempfile
        body = dict(key=self.key, result=(_LANE_SOURCES, _LANE_SEED_CALLS, _LANE_PRECISION_PATHS,
                                          _LANE_CPU_ROUTE_ONLY, _LANE_DEVICE_CALLS, dict(LANE_OPERATIONS)))
        directory = os.path.dirname(self.path)
        try:
            os.makedirs(directory, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=os.path.basename(self.path) + ".", suffix=".tmp", dir=directory)
        except OSError:
            return
        try:
            with os.fdopen(fd, "wb") as out:
                pickle.dump(body, out, protocol=pickle.HIGHEST_PROTOCOL)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, self.path)
        except Exception:  # noqa: BLE001 - best effort: an unpicklable or unwritable map is derived next time
            return
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        try:
            kept = sorted((os.path.join(directory, n) for n in os.listdir(directory) if n.endswith(".pickle")),
                          key=os.path.getmtime, reverse=True)
            for old in kept[_LANE_MAP_CACHE_KEEP:]:
                os.unlink(old)
        except OSError:
            pass

    def _unlock(self):
        if self.fd is not None:
            try:
                os.close(self.fd)        # closing the descriptor releases the flock
            except OSError:
                pass
            self.fd = None

    def __exit__(self, *exc):
        if self in _LS_DISK_BUSY:
            _LS_DISK_BUSY.remove(self)
        self._unlock()
        return False


_REVERSE = None


def reverse_map(sources=None):
    """file -> the lanes that exercise it. The default map's inversion is
    memoized like the map itself (it was rebuilt on every corpus lookup, 30 s
    of the v0.8.8 selection); a caller handing in its own `sources` gets a
    fresh one."""
    global _REVERSE
    if sources is None:
        if _REVERSE is None:
            _REVERSE = reverse_map(lane_sources()[0])
        return _REVERSE
    out = {}
    for lane, files in sources.items():
        for rel in files:
            out.setdefault(rel, set()).add(lane)
    return out


# ------------------------------------------------------------- the selector

def _is_inert(path):
    if path.endswith(INERT_SUFFIXES):
        return True
    return path.startswith(INERT_PREFIXES)


def _strip_docstrings(tree):
    """The same tree with every module, class and function docstring removed.

    Comments never reach an AST at all, and `ast.dump` without attributes
    carries no line numbers, so comparing two stripped dumps compares the CODE
    and nothing else. A body left empty becomes `pass`, which is what a
    function whose only statement was a docstring already did."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
    return tree


def code_dump(text):
    """One Python source as code alone, or None when it does not parse.

    ONLY DOCSTRINGS ARE DROPPED. A string literal that is not the first
    statement of a module, class or function is an ordinary value, appears in
    the dump, and a change to it is a change to the code. That is the line
    between "this edit cannot move a bit" and a diff heuristic on `#` and
    `\"\"\"`, which would call an edited error message inert."""
    try:
        return ast.dump(_strip_docstrings(ast.parse(text)))
    except SyntaxError:
        return None


def _git_show(ref, path):
    key = f"{ref}:{path}"
    if key not in _GIT_SHOW:
        try:
            # errors="replace": a binary path in the diff (a .so, a wheel, a lease file) raised
            # UnicodeDecodeError here, and identity_columns.py changed-lanes turned that into "cannot diff:
            # every lane re-recorded" (the 0.8.44 floor diff, 2026-10-13). Binary text never parses as code.
            _GIT_SHOW[key] = _keys_plain(path, subprocess.run(
                ["git", "-C", ROOT, "show", key], capture_output=True, text=True,
                encoding="utf-8", errors="replace", check=True).stdout)
        except subprocess.CalledProcessError:
            _GIT_SHOW[key] = None
    return _GIT_SHOW[key]


_GIT_SHOW = {}


def git_show_prefetch(ref, paths):
    """Fill `_git_show`'s cache for `ref:<path>` of every path from ONE
    `git cat-file --batch` (2026-10-24).

    select() asks `_git_show(ref, path)` of nearly every changed path (the old
    text a docstring-only or deletion check compares against), and each ask was
    its own `git show`: one subprocess per changed path, thousands on a release
    floor diff. A blob comes back as `git show` would print it (UTF-8 with
    replacement, universal newlines); a missing object caches None as a failed
    `git show` does. Anything else (a tree, a submodule entry) and any batch
    failure are left to the on-demand `git show`, so the answer never changes."""
    keys = [f"{ref}:{path}" for path in dict.fromkeys(paths)
            if path and not re.search(r"\s", path) and f"{ref}:{path}" not in _GIT_SHOW]
    if not keys:
        return 0
    try:
        res = subprocess.run(["git", "-C", ROOT, "cat-file", "--batch"],
                             input=("\n".join(keys) + "\n").encode(), capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return 0
    data, pos, filled = res.stdout, 0, 0
    for key in keys:
        end = data.find(b"\n", pos)
        if end < 0:
            break                         # a short answer: the rest stay on demand
        header = data[pos:end].decode("utf-8", errors="replace").split()
        pos = end + 1
        if len(header) == 2 and header[1] in ("missing", "ambiguous"):
            _GIT_SHOW[key] = None
            filled += 1
            continue
        if len(header) != 3 or not header[2].isdigit():
            break
        size = int(header[2])
        body, pos = data[pos:pos + size], pos + size + 1
        if header[1] == "blob":
            text = body.decode("utf-8", errors="replace")
            _GIT_SHOW[key] = _keys_plain(key.split(":", 1)[1], text.replace("\r\n", "\n").replace("\r", "\n"))
            filled += 1
    return filled


@_by_path
def _hashes_a_file(rel):
    """True when this module builds a digest out of a file: a hashlib digest
    of a file it opens in binary mode, or a call to a binding's Mojo file
    digest (`*_file_sha256`, which streams the file's bytes natively; the byte
    LM moved its `source_sha256` inventory there from hashlib, a4c66f9ff and
    80a40d6be). Its own bytes, and the repository paths it names, are then
    hashed at run time."""
    text = _read(rel)
    if "hashlib" not in text and "file_sha256" not in text:
        return False
    tree = _parse(rel)
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            if name == "open" and "hashlib" in text and any(
                    isinstance(a, ast.Constant) and a.value == "rb" for a in node.args):
                return True
            if isinstance(name, str) and name.endswith("file_sha256"):
                return True
    return False


_SOURCE_HASHED = None
_HASH_CONTEXT_KEY_RE = re.compile(r'context\["(\w+)"\]')


def _native_hashed_context_keys():
    """The operation-context keys a Mojo function that calls `sha256_file` reads: the byte LM's
    `source_sha256` inventory moved from Python into bindings/byte_lm_trainer_native_door.mojo
    (c3cd787c6d), which hashes the paths `_byte_lm_impl.py` hands it as `byte_lm_source_names`,
    `byte_lm_source_root` and `byte_lm_wrapper_file`. Derived per function, so a key the same file reads
    for anything else is not swept in."""
    keys = set()
    for rel in tracked_files():
        if not rel.endswith(".mojo"):
            continue
        try:
            text = _read(rel)
        except OSError:
            continue
        if "sha256_file(" not in text:
            continue
        for body in re.split(r"\n(?=def |fn )", text):
            if "sha256_file(" in body and not body.lstrip().startswith(("def sha256_file", "fn sha256_file")):
                keys.update(_HASH_CONTEXT_KEY_RE.findall(body))
    return keys


def _hands_paths_to_a_native_hash(rel, keys):
    """True when this Python module sets one of the context keys a native file hash reads
    (`context.update(byte_lm_source_names=...)` or `context["byte_lm_source_names"] = ...`)."""
    if not keys:
        return False
    text = _read(rel)
    if not any(k in text for k in keys):
        return False
    tree = _parse(rel)
    for node in ast.walk(tree or ast.Module(body=[], type_ignores=[])):
        if isinstance(node, ast.keyword) and node.arg in keys:
            return True
        if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
                and isinstance(node.slice, ast.Constant) and node.slice.value in keys):
            return True
    return False


def source_hashed_files():
    """Files whose BYTES are read back and hashed while the library runs, so a
    change to a COMMENT in them moves a recorded value even though it moves no
    arithmetic. `bindings/mojolearn/_byte_lm_impl.py` publishes `source_sha256`
    over six named sources and over itself.

    These are the one exception to the docstring rule below, and they are
    DERIVED: the modules that hash a file are found by syntax, and the paths
    each one names by string literal are what it hashes. A hand-kept list here
    would rot exactly like the lane total did."""
    global _SOURCE_HASHED
    if _SOURCE_HASHED is None:
        out = set()
        keys = _native_hashed_context_keys()
        for rel in _python_files():
            if not (_hashes_a_file(rel) or _hands_paths_to_a_native_hash(rel, keys)):
                continue
            out.add(rel)
            tree = _parse(rel)
            for node in ast.walk(tree or ast.Module(body=[], type_ignores=[])):
                if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                        and node.value.endswith((".py", ".mojo", ".sh"))
                        and os.path.isfile(os.path.join(ROOT, node.value))):
                    out.add(node.value)
        _SOURCE_HASHED = out
    return _SOURCE_HASHED


def release_label_only(ref, path):
    """A reason when `path` is `bindings/mojolearn/_version.py` and its diff
    against `ref` is only the release `__version__` literal, read by the SAME
    rule the release ledger admits identity units with
    (`release_requirement_dependencies.version_literal_unconsumed`: the
    literal view is otherwise identical and every reviewed consumer of the
    literal has its reviewed bytes on both sides), else None (lane
    identity-attribution-4, 2026-11-01). One source of truth: a release bump
    no computed output reads moves no lane, here and in the ledger alike."""
    import release_requirement_dependencies as deps
    if path != deps.VERSION_PATH:
        return None

    def old(p):
        text = _git_show(ref, p)
        if text is None:
            raise OSError(p)
        return text.encode("utf-8", "surrogateescape")

    def new(p):
        return _read(p).encode("utf-8", "surrogateescape")
    if not deps.version_literal_unconsumed(old, new):
        return None
    return ("only the release `__version__` literal changed, and every reviewed consumer of it is unchanged "
            "(release_requirement_dependencies.version_literal_unconsumed, the ledger's rule): no lane's "
            "computed output reads it")


def docstring_only(ref, path):
    """Does this path differ from `ref` in docstrings and comments ALONE.

    False for anything this cannot prove: a file that is not Python, one that
    is new or deleted, one that does not parse on either side, and one whose
    bytes are hashed at run time. A Mojo docstring edit is not covered, because
    there is no parser for it here and guessing would be the whole point of the
    failure this avoids.

    THIS WIDENS WHAT RETURNS A NARROW ANSWER, which is the dangerous
    direction. Being wrong here turns a real code change into "nothing
    affected"; being wrong the other way only costs a sweep."""
    if not path.endswith(".py") or path in source_hashed_files():
        return False
    old = _git_show(ref, path)
    if old is None:
        return False
    try:
        new = _read(path)
    except OSError:
        return False
    a, b = code_dump(old), code_dump(new)
    # A DOCSTRING'S PRESENCE IS READ (lane identity-attribution, 2026-10-31):
    # bindings/classical_exceptions_door.mojo admits the NotFittedError bridge's
    # doc (`not_fitted_doc`) only as a str, so deleting or adding a docstring
    # can raise where editing one cannot. Only edits that keep every
    # docstring where it was are docstring-only.
    return a is not None and b is not None and a == b and _docstring_presence(old) == _docstring_presence(new)


def _docstring_presence(text):
    """Which module, class and function bodies open with a docstring, in
    walk order (aligned whenever the code dumps are equal)."""
    out = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            out.append(bool(body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                            and isinstance(body[0].value.value, str)))
    return out


_TRACKED = None


def tracked_files():
    """Every tracked path, once."""
    global _TRACKED
    if _TRACKED is None:
        try:
            res = subprocess.run(["git", "-C", ROOT, "ls-files"],
                                 capture_output=True, text=True, check=True)
            _TRACKED = set(res.stdout.split("\n")) - {""}
        except subprocess.CalledProcessError:
            _TRACKED = set()
    return _TRACKED


TESTS = os.path.join(PKG, "tests") + os.sep

_IMPORT_OF = r"(?:^|\n)[^\S\n]*(?:from[^\S\n]+[.\w]*\b{0}\b|import[^\S\n]+[.\w]*\b{0}\b)"


def test_module_inert(path):
    """Why this test module cannot move a lane's bits, or None.

    `_python_files()` already leaves `bindings/mojolearn/tests/` out of the map,
    on the stated ground that a test cannot change what a lane computes. The
    selector never acted on that, so every file under it read NOT ATTRIBUTABLE
    and sent its lane to the full sweep: lane/kmeans-save ended at 212 partly
    because of `tests/test_host_model_kmeans.py`.

    The ground is only true while nothing outside the tests directory imports
    the module, so that is what is checked, over the whole tracked tree rather
    than over the lane corpus: an import from a build script or a tool would
    still be an import. A test importing another test proves nothing, because
    both are inert by the same argument.

    This is deliberately NOT routed through `unreachable`, which asks a
    different question and answers it conservatively: `bindings/mojolearn/` turns
    up inside an f-string in `_backend.py` (`' needs bindings/mojolearn/'`
    followed by a computed name), which is exactly the constructed-path shape
    that rule must refuse."""
    if not path.startswith(TESTS) or not path.endswith(".py"):
        return None
    module = os.path.basename(path)[:-3]
    if len(module) < 4:
        return None
    # NOT AN IMPORT LINE. Attacked 2026-09-16 with
    # `importlib.import_module('mojolearn.tests.test_host_model_kmeans')`,
    # which an import-statement regex cannot see and which was called inert.
    # The module NAME is searched instead, anywhere outside the tests
    # directory, so a dynamic import, a `python -m` line in a script and a
    # bare mention all count. Over-firing here only costs a sweep.
    #
    # ONLY FILES A LANE REACHES CAN VOTE (2026-09-21), the argument
    # `_reaching_corpus` makes for every other path. A pixi task that runs
    # `python -m mojolearn.tests.test_byte_lm_surface`, a workflow that lists
    # it, or `tools/transformer_transfer_check.py` importing a helper from a
    # test module does not put that module into any lane's process: none of
    # those files is in any lane's closure. Counting them sent 34 of 125 test
    # modules, and with them every release that touched a test, to the full
    # sweep. The search is still by NAME over the code (`_searchable`: every
    # string literal survives, docstrings and comments do not), so a dynamic
    # import from a file a lane does reach still counts.
    importers = []
    for rel in _reaching_corpus():
        if rel.startswith(TESTS) or _is_inert(rel) or rel in _NOT_CORPUS:
            continue
        if module in _searchable(rel):
            importers.append(rel)
    if importers:
        return None
    return ("a test module: it is outside the map by construction, because a test cannot change "
            "what a lane computes, and no file any lane reaches names it in code")


_MOJO_IMPORTERS = None


def _mojo_importers(path):
    """The tracked Mojo files that import `path`, by the same resolution the
    forward walk uses."""
    global _MOJO_IMPORTERS
    if _MOJO_IMPORTERS is None:
        out = {}
        for rel in tracked_files():
            if not rel.endswith(".mojo") or _is_inert(rel):
                continue
            if is_standalone_program(rel):
                # A FILE WITH ITS OWN `main` IS A PROGRAM, and a program is
                # compiled on its own and linked into no binding, so importing
                # something does not put it in any lane's way. The same
                # exemption the conformance edge needed, measured the same way.
                # Without it the three new umap/checks files, which import each
                # other, each made the others look reachable.
                continue
            for target in _mojo_imports(rel):
                out.setdefault(target, set()).add(rel)
        _MOJO_IMPORTERS = out
    return _MOJO_IMPORTERS.get(path, set())


def _reaching_corpus():
    """Every file some lane already reaches, plus the harness and the manifest.

    THIS IS THE WHOLE POINT OF THE NEXT FUNCTION. For a lane to reach a file,
    something IN THAT LANE'S CLOSURE has to name it, directly or through a
    chain. So the only files whose text can extend a lane's reach are the ones
    the map already contains. `pixi.toml` naming `umap/checks` does not put a
    check into any lane, and neither does a build task, a CI workflow or a
    contribution gate: none of them is in any lane's closure.

    PLUS EVERY BUILD SCRIPT UNDER bindings/ (2026-09-21). A lane runs the
    binary those scripts compile, so what a build script names (a helper it
    execs, a generator it runs, a define file it reads) reaches the lane at
    build time even though no lane's Python or Mojo closure contains the
    script. The host shims were already in the map; the GPU build scripts and
    `build_host_family.sh` were not, which was harmless only while every file
    under tools/ read as reachable through a directory join. Adding them here
    keeps `tools/with_build_lock.sh` and `tokenizer/tools/gen_unicode_table.sh`
    reachable now that a literal `join(base, "tools", "x.py")` no longer
    counts as walking tools/."""
    global _CORPUS
    if _CORPUS is None:
        builds = {rel for rel in tracked_files()
                  if rel.startswith("bindings" + os.sep) and rel.endswith(".sh")}
        _CORPUS = sorted(set(reverse_map()) | {HARNESS, MANIFEST} | builds)
    return _CORPUS


_CORPUS = None
_CORPUS_TEXT = None


def _corpus_text():
    """Every searchable corpus file's code, joined, so a token that occurs
    NOWHERE is dismissed with one substring test instead of one regex per
    file. Measured 2026-09-21 on the 2,329-path v0.8.8 diff: the per-file
    search was 74 s of a 139 s selection. A token that does occur is still
    searched file by file with its exact pattern, so the answer is unchanged."""
    global _CORPUS_TEXT
    if _CORPUS_TEXT is None:
        _CORPUS_TEXT = "\n\0\n".join(_searchable(rel) for rel in _reaching_corpus()
                                     if not _is_inert(rel) and rel not in _NOT_CORPUS)
    return _CORPUS_TEXT


@_by_path
def _searchable(rel):
    """One corpus file with its DOCSTRINGS AND COMMENTS removed, because a
    path written in prose is not a reference to it.

    Measured 2026-09-16: `umap/` appears in `bindings/_mojolearn_metrics.mojo`
    ("recorded in umap/README.md"), in a 1,600-line ROUTING docstring in
    `checks/kernel_matrix.mojo`, and in a comment in `_backend.py`. All three
    are sentences. Counting them made three new files under `umap/checks/`
    look reachable and sent a diff that changed no product code to all 212
    lanes.

    Python goes through the same AST dump the docstring rule uses, so every
    string that is NOT a docstring survives and a path held in a constant
    still counts. Mojo has no parser here, so a triple-quoted block is dropped
    only when it OPENS a line, which is the docstring shape; a triple-quoted
    string on an assignment is left alone, because stripping too much here
    would call a reachable file unreachable, and that is the direction that
    costs a defect."""
    try:
        text = _read(rel)
    except OSError:
        return ""
    if rel.endswith(".py"):
        return code_dump(text) or text
    if rel.endswith(".mojo"):
        out, in_doc = [], False
        for line in text.splitlines():
            stripped = line.lstrip()
            if in_doc:
                if '"""' in line:
                    in_doc = False
                continue
            if stripped.startswith('"""'):
                if not (stripped.rstrip().endswith('"""') and len(stripped.rstrip()) > 5):
                    in_doc = True
                continue
            out.append(line.split("#", 1)[0])
        return "\n".join(out)
    if rel.endswith(".sh"):
        # A FULL-LINE SHELL COMMENT is prose. Only whole lines are dropped:
        # `#` inside a line is also `${x#y}` and `"#"`, which are code.
        return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    return text


def _named_by_the_corpus(token, skip=(), whole=False, name_end=False):
    """The files a lane reaches that name `token` in CODE, as PATHS, never a
    count: a grep that prints a number cannot be told from one that failed.

    `whole` is for a DIRECTORY token, where a bare substring search is the
    wrong question. `umap/` occurs in every reference to every file under
    `umap/`, so searching for it asks "does anything use this tree", which is
    always yes. What matters is whether anything names the DIRECTORY ITSELF,
    which is the shape a glob or a directory walk takes: `umap/` followed by a
    quote, a star or a bracket rather than by another path component."""
    # A DIRECTORY TOKEN IS ANCHORED ON THE LEFT TOO (2026-09-21): `checks/`
    # inside "(mamba/checks/)" names mamba/checks/, a different directory, and
    # was what kept every new file under the top-level checks/ reachable. A
    # token preceded by `<word>/` is a subdirectory of something else and does
    # not count; one preceded by `/` alone (ROOT + "/checks/") or `../` does.
    # `name_end` is for a FILE STEM (2026-10-31): the stem must END there.
    # `gpu-b` inside "--expansion-gpu-bindings" is a different word, and that
    # substring hit made an experiments/ partition file `gpu-b.lanes`
    # unattributable, which re-recorded every lane. Any way code can spell
    # `gpu-b.lanes` from a literal keeps a non-word character (a quote, `.`,
    # `{`, `%`, `/`, `-`, a backslash) after the stem, so only a literal that
    # continues the stem with a letter, digit or underscore is no longer a hit.
    if token not in _corpus_text():
        return []
    pattern = re.compile((r"(?<![A-Za-z0-9_-]/)" if whole else "") + re.escape(token)
                         + (r"(?![A-Za-z0-9_.])" if whole else r"(?![A-Za-z0-9_])" if name_end else ""))
    out = []
    for rel in _reaching_corpus():
        if rel in skip or _is_inert(rel) or rel in _NOT_CORPUS:
            continue
        if pattern.search(_searchable(rel)):
            out.append(rel)
    return out


_JOINERS = frozenset({"join", "Path", "PurePosixPath", "open", "glob", "iglob", "rglob"})


@_by_path
def _path_join_roots(rel):
    """String constants this Python file hands to a path-building call as its
    FIRST argument: `os.path.join('bench', name)` yields 'bench'. A directory
    named this way is being walked or built on, even though its name never
    appears with a slash.

    A CALL THAT SPELLS ONE FILE WALKS NOTHING (2026-09-21). In
    `os.path.join(base, "tools", "identity_break.py")` every argument from the
    first constant on is a constant and the last one is a file name, so the
    call names exactly `tools/identity_break.py`. That file is still found by
    its basename, which the token search reads; what is dropped is the claim
    that the call walks `tools/`. Counting it as a walk made every one of the
    ~250 files under tools/ reachable from `_identity.py` and `_verify.py`,
    and every leg script, benchmark and test there sent a release to all
    lanes. A join whose tail is a variable (`join('armprobedir', name)`) still
    counts: that one really does build paths under the directory."""
    tree = _parse(rel)
    out = set()
    for node in ast.walk(tree or ast.Module(body=[], type_ignores=[])):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        if name not in _JOINERS:
            continue
        consts = [k for k, a in enumerate(node.args)
                  if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        if consts and len(node.args) > 1 and all(
                isinstance(a, ast.Constant) and isinstance(a.value, str)
                for a in node.args[consts[0]:]) \
                and re.search(r"[A-Za-z0-9_]\.[A-Za-z0-9]{1,5}$", node.args[-1].value):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                out.add(arg.value.strip("/"))
            elif isinstance(arg, ast.BinOp) and isinstance(arg.left, ast.Constant) \
                    and isinstance(arg.left.value, str):
                out.add(arg.left.value.strip("/"))
    return out


def _joined_with(directory, skip=()):
    """The corpus files that hand `directory` to a path-building call."""
    return [rel for rel in _reaching_corpus()
            if rel.endswith(".py") and rel not in skip and not _is_inert(rel)
            and rel not in _NOT_CORPUS and directory in _path_join_roots(rel)]


def unreachable(path):
    """Why NOTHING can reach `path`, or None when something might.

    Two halves, and both are needed. The map alone is not proof, because the
    map is a model and an unattributable path falls back precisely because a
    model can be incomplete. The second half closes that: it searches the files
    the map DOES contain for this path, for its stem, and for EVERY ANCESTOR
    DIRECTORY in both path and dotted form. A fixture read by a glob is not
    named by its own name, but the directory the glob walks is, and that
    directory would have to be named by something a lane reaches.

    Refused for anything in the Python package or under `bindings/`, which are
    resolved by name at load time, and for the harness, the manifest, the
    registries and the selection machinery, each of which has its own rule.

    There is no need to exclude the rest of the same change: the corpus is the
    files a lane ALREADY reaches, so two new files cannot make each other
    reachable, and a MODIFIED file that a lane does reach must keep its vote.
    An earlier spelling passed the whole changed list as a skip set, which
    would have hidden exactly the case that matters: a new source added
    together with the import that pulls it in."""
    if path in (HARNESS, MANIFEST) or path in _NOT_CORPUS or path in enumerator_files():
        return None
    if path in reverse_map():
        return None
    if path.startswith(PKG + os.sep):
        return _package_file_unreachable(path)
    if path.startswith("bindings" + os.sep):
        return None
    if path.endswith(".mojo"):
        why = _precompiled_package_only(path)
        if why:
            return why
    if path.endswith(".mojo") and not _mojo_importers(path):
        why = _unimported_mojo_unreachable(path)
        if why:
            return why
    if path.endswith(".py"):
        return _outside_python_unreachable(path)
    if path.endswith(".mojo") and _mojo_importers(path):
        why = _imported_only_by_unreachable(path)
        if why:
            return why
        # IMPORTED BY SOMETHING, EVEN SOMETHING THE MAP DOES NOT HAVE. The
        # corpus is what a lane reaches, and a chain of files the map is
        # missing votes nowhere: `ensemble/forest_inference_model.mojo` is
        # imported by `bindings/forest_inference_binding_door.mojo`, which is
        # itself outside the map, so nothing in the corpus named either and
        # the model file read "nothing reaches it". A Mojo import is a
        # compile-time fact and does not need the corpus to be believed.
        return None
    stem = os.path.basename(path)
    tokens = [(path, False), (stem, False)]
    if "." in stem:
        tokens.append((stem.rsplit(".", 1)[0], "stem"))
    generic = _generic_data_name(path)
    if generic:
        # A SHARED DATA FILE NAME IS NOT AN ADDRESS. `manifest.json` names
        # a file beside whatever path a reader is handed (lm_corpus opens
        # `path.with_name("manifest.json")`); it names this one only if the
        # reader is handed THIS directory, and then the directory, or the full
        # path, is named in code somewhere a lane reaches. Those tokens are
        # still searched below; only the bare name and stem are not.
        tokens = [(path, False)]
    parts = path.split(os.sep)[:-1]
    for k in range(len(parts)):
        d = os.sep.join(parts[:k + 1])
        tokens.append((d + os.sep, True))
        if k:
            # The DOTTED form only from the second level down. A one-word
            # top-level directory is not a path, it is a word: `umap` matches
            # `from . import umap`, the package module of the same name, and a
            # `Constant(value='umap')` in a family table. `umap.checks` is a
            # module path and means what it says.
            tokens.append((d.replace(os.sep, "."), True))
    tokens = [(t, w) for t, w in dict.fromkeys(tokens) if len(t) >= 4]
    if (path, False) not in tokens:
        return None                      # too short a path to search for honestly
    for token, whole in tokens:
        hits = _named_by_the_corpus(token, skip={path}, whole=whole is True, name_end=whole == "stem")
        if hits:
            return None
    for part in dict.fromkeys(parts):
        # A DIRECTORY NAMED WITHOUT ITS SLASH, as a bare string handed to a
        # path join. Attacked 2026-09-16 with
        # `os.path.join('armprobedir', name + '.bin')`: the slash tokens above
        # see nothing and the file was called unreachable. Searched
        # STRUCTURALLY rather than as text, because the bare word `umap` is
        # also the name of a package module and of a family-table entry, and
        # matching those would send every new file under umap/ to a sweep.
        if _joined_with(part, skip={path}):
            return None
    if generic:
        return (f"nothing reaches it: a data file whose name {stem!r} is shared by {generic} tracked "
                "files, and nothing a lane reaches names this file's path or any directory above it, "
                "so no reader of a file by that name is ever handed this one")
    return ("nothing reaches it: no lane's derived source set contains this path, and no file "
            "that any lane DOES reach names it, its stem or any directory above it")


#: Suffixes of files that are READ, never run or compiled.
DATA_SUFFIXES = (".json", ".jsonl", ".csv", ".npz", ".npy", ".bin", ".f32", ".i32", ".u8", ".yaml", ".yml")


def _generic_data_name(path):
    """How many tracked files share this data file's basename, when that is
    two or more in different directories (so the name alone cannot say which
    one a reader opens); 0 otherwise, and always 0 for code."""
    if not path.endswith(DATA_SUFFIXES):
        return 0
    base = os.path.basename(path)
    dirs = {os.path.dirname(rel) for rel in tracked_files() if os.path.basename(rel) == base}
    dirs.add(os.path.dirname(path))
    return len(dirs) if len(dirs) >= 2 else 0


def _named_in_code(patterns, skip=(), literals=()):
    """Corpus files whose searchable text matches any of `patterns`, a dict
    of corpus-file suffix -> compiled regex list ("" is the default). When
    every pattern can only match text containing one of `literals`, a
    literal absent from the whole corpus answers at once."""
    if literals and not any(lit in _corpus_text() for lit in literals):
        return []
    out = []
    for rel in _reaching_corpus():
        if rel in skip or _is_inert(rel) or rel in _NOT_CORPUS:
            continue
        kind = os.path.splitext(rel)[1]
        text = _searchable(rel)
        if any(p.search(text) for p in patterns.get(kind, patterns[""])):
            out.append(rel)
    return out


def _module_patterns(stem, dotted=()):
    """How a Python module is named when something LOADS it, per corpus kind.

    In a Python corpus file (read as its code dump, docstrings gone) an import
    of `stem` is `alias(name='stem')` or `ImportFrom(module='x.stem')` and a
    dynamic import is `Constant(value='stem')`: a quoted string that IS the
    name or ends in `.stem`. A Mojo file can only reach a Python module through
    `Python.import_module("stem")`, a quoted name again. A shell script runs it
    as `-m x.stem`, by path, or imports it in a heredoc, so there `-m`,
    `import` and `from` followed by the dotted name count. What does NOT
    count is the stem inside a longer word or a sentence: `stage` in "no stage
    the card records", `setup` in "trainer_setup", `wheel` in an error message.
    Those were the hits that kept bindings/portable_math/stage.py and
    bindings/setup.py in every release's full sweep."""
    word = re.escape(stem)
    # A Python corpus file is read as its AST DUMP, where a def or a keyword
    # argument named like the module is `FunctionDef(name='release'` or
    # `keyword(arg='release'`: that is not a load. Only an import alias, an
    # ImportFrom module and a string constant (a dynamic import, a `-m`
    # argument) are (2026-09-22: `def release(self)` in _buffer.py kept
    # tools/release.py in every release's full sweep).
    dumped = re.compile(r"""(?:alias\(name=|module=)['"](?:[\w.]*\.)?%s['"]""" % word)
    # A BARE STRING IS A LOAD ONLY WHERE A LOADER TAKES IT (2026-09-23). A
    # dotted string ending in `.stem` is a module address wherever it sits,
    # but the bare word is also a method name handed to a dispatcher:
    # `pool.call("release", ...)` in models/parallel_causal_lm.py kept
    # tools/release.py in the 0.8.16 release check as NOT ATTRIBUTABLE the
    # moment the models/ subpackage entered the corpus. So the bare word
    # counts as the first argument of `import_module`, `__import__`,
    # `run_module`, `run_path` or `spec_from_file_location`, and nowhere else.
    dotted_string = re.compile(r"""Constant\(value=['"][\w.]*\.%s['"]""" % word)
    loaders = "__import__|import_module|run_module|run_path|spec_from_file_location"
    loaded = re.compile(r"""Call\(func=(?:Name\(id='(?:%s)'|Attribute\(value=.*?attr='(?:%s)'), ctx=Load\(\)\), """
                        r"""args=\[Constant\(value=['"]%s['"]""" % (loaders, loaders, word))
    run = re.compile(r"(?:-m|import|from)\s+(?:\w+\.)*%s(?![\w])" % word)
    # THE SAME RULE IN MOJO (2026-10-24): a bare quoted word there is as often an
    # operation name (`operation == "release"` in bindings/parallel_causal_native_door.mojo
    # kept tools/release.py NOT ATTRIBUTABLE). A dotted `"x.stem"` is a module address
    # wherever it sits; the bare word counts only as the first argument of a loader
    # (`Python.import_module`, `native_loaded_module`, `__import__`).
    mojo_dotted = re.compile(r"""['"][\w.]*\.%s['"]""" % word)
    mojo_loaded = re.compile(r"""(?:import_module|native_loaded_module|__import__)\(\s*['"]%s['"]""" % word)
    out = {"": [run], ".py": [dumped, dotted_string, loaded, run], ".mojo": [mojo_dotted, mojo_loaded]}
    for d in dotted:
        out[""].append(re.compile(re.escape(d)))
        out[".py"].append(re.compile(re.escape(d)))
    return out


def _outside_python_unreachable(path):
    """A Python file outside the package (a tool, a check, a packaging script)
    that no lane reaches.

    The same corpus search as `unreachable`, with ONE difference: the bare
    module stem counts only where something could LOAD the module
    (`_module_patterns`), not wherever the word occurs. The path, the basename
    `stem.py`, every ancestor directory and every structural directory join
    are searched exactly as before."""
    stem = os.path.basename(path)[:-3]
    dotted = path[:-3].replace(os.sep, ".")
    tokens = [(path, False), (os.path.basename(path), False)]
    parts = path.split(os.sep)[:-1]
    for k in range(len(parts)):
        d = os.sep.join(parts[:k + 1])
        tokens.append((d + os.sep, True))
        if k:
            tokens.append((d.replace(os.sep, "."), True))
    for token, whole in dict.fromkeys(tokens):
        if len(token) >= 4 and _named_by_the_corpus(token, skip={path}, whole=whole):
            return None
    if len(stem) < 3 or _named_in_code(_module_patterns(stem, (dotted,)), skip={path}, literals=(stem,)):
        return None
    for part in dict.fromkeys(parts):
        if _joined_with(part, skip={path}):
            return None
    return ("nothing reaches it: a Python file outside the package that no lane's source set "
            "contains, that nothing a lane reaches imports or names by path, and whose "
            "directory nothing a lane reaches walks")


def _mojo_packages_built():
    """Do any build scripts compile a whole DIRECTORY (`mojo package`)? Then a
    Mojo file nobody imports can still be in a binary, and the rule below must
    not fire."""
    return any("mojo package" in _read(rel) for rel in _reaching_corpus()
               if rel.startswith("bindings" + os.sep) and rel.endswith(".sh"))


def _unimported_mojo_unreachable(path):
    """A Mojo source that no other tracked Mojo source imports.

    A Mojo file reaches a lane only by being compiled into a binding: named on
    a `mojo build` line (every such line is in a bindings/ build script, which
    is in the corpus) or imported by something that is. Nothing imports this
    one (`_mojo_importers` is a compile-time fact over the whole tree, the same
    resolution the forward walk uses), so the only way in is by NAME: its path,
    its basename, its stem or its dotted module path, in a file a lane reaches.

    The DIRECTORY tokens `unreachable` also tries are not used here. They find
    sentences in string literals ("defines are for the lane gates
    (transformer/checks/)") and an unrelated `join(tmp, "llama")`, and a
    directory cannot pull an unimported Mojo file into a binary unless a build
    compiles the whole directory, which `_mojo_packages_built` rules out.
    This is what keeps a new benchmark or check program under */checks/ or
    tools/ from sending a release to every lane."""
    if _mojo_packages_built() or _mojo_named(path):
        return None
    return ("nothing reaches it: a Mojo source that no tracked Mojo source imports, so it is in no "
            "binding, and that nothing a lane reaches names by path, basename, stem or module path")


_PRECOMPILE_RE = re.compile(r"\bmojo\s+precompile\b(?P<args>[^\n]*)")


def _precompiled_packages():
    """[(script, package directory, output basename)] for every tracked shell
    script outside bindings/ that compiles a whole directory into a Mojo
    package (`mojo precompile DIR -o OUT`), read literally: DIR a tracked
    directory, OUT a literal basename or a variable the same script assigns
    one (`MOJOC="$OUT/mojolearn_ops.mojoc"`). A line that cannot be read so
    is left out, and its files keep the other rules."""
    out = []
    for rel in sorted(tracked_files()):
        if not rel.endswith(".sh") or rel.startswith("bindings" + os.sep):
            continue
        try:
            text = _read(rel)
        except OSError:
            continue
        if "precompile" not in text:
            continue
        for m in _PRECOMPILE_RE.finditer(text.replace("\\\n", " ")):
            words = [w.strip("\"'()") for w in m.group("args").split()]
            if "-o" not in words:
                continue
            k = words.index("-o")
            target = words[k + 1] if k + 1 < len(words) else ""
            dirs = [w for w in words[:k] if not w.startswith("-") and "$" not in w
                    and os.path.isdir(os.path.join(ROOT, w)) and not w.startswith("/")]
            if len(dirs) != 1:
                continue
            var = re.fullmatch(r"\$\{?([A-Za-z_]\w*)\}?", target)
            if var:
                assigned = re.findall(r"^\s*%s=([^\s;]+)" % re.escape(var.group(1)), text, re.M)
                target = assigned[0].strip("\"'") if len(assigned) == 1 else ""
            base = os.path.basename(target)
            if not base or "$" in base:
                continue
            out.append((rel, dirs[0].rstrip("/"), base))
    return out


def _precompiled_package_only(path):
    """A Mojo source compiled ONLY into a Mojo package that no lane loads
    (lane identity-attribution, 2026-10-31: adapters/max_ops/__init__.mojo,
    which packaging/adapters/build.sh precompiles into the MAX custom-op
    package `mojolearn_ops.mojoc`).

    Reached only when the path is under a directory a script outside
    bindings/ precompiles (`_precompiled_packages`), every tracked Mojo source
    importing a file of that directory is itself in it (no binding compiles
    any of it), and nothing a lane reaches names the package's output file,
    its stem, the directory or its dotted module path. The stem test of
    `_mojo_named` is not used for a package `__init__.mojo`: `__init__` is in
    every Python file. Anything else returns None and the other rules
    decide."""
    for script, pkg, base in _precompiled_packages():
        if not path.startswith(pkg + os.sep):
            continue
        members = {rel for rel in tracked_files() if rel.startswith(pkg + os.sep) and rel.endswith(".mojo")}
        if path not in members:
            continue
        if any(not set(_mojo_importers(m)) <= members for m in members):
            return None
        stem = base.rsplit(".", 1)[0]
        for token in (base, stem, pkg + os.sep, pkg.replace(os.sep, ".")):
            if len(token) >= 4 and _named_by_the_corpus(token, skip=members):
                return None
        return (f"nothing a lane runs compiles it: it is in the Mojo package {pkg}/, which only {script} "
                f"builds (`mojo precompile` into {base}), no binding imports any file of it, and nothing a "
                "lane reaches names that package or its output")
    return None


def _mojo_named(path):
    """Does a file a lane reaches name this Mojo source where a build could
    take it: its path, its dotted module path, its basename, or its bare stem.

    TWO READINGS THAT NAMED THE WRONG FILE (2026-09-22). The basename counts
    only when no other tracked file shares it: `checks/forest_inference_model.mojo`
    shares its name with `ensemble/forest_inference_model.mojo`, which a binding
    imports, and was read as reached. And the bare stem counts only as a word
    that is neither the tail of ANOTHER dotted module path
    (`ensemble.forest_inference_model`) nor an identifier being called or
    parametrized (`def forest_ordered_resident_policy[`) nor the stem of a
    file with another suffix (the CatBoost reference
    `oblivious_tree_structure_searcher.cpp` a docstring cites); these are
    what kept two check programs and two unbuilt GBDT sources in the 0.8.14
    release's every-lane answer."""
    stem = os.path.basename(path)[:-5]
    base = os.path.basename(path)
    dotted = path[:-5].replace(os.sep, ".")
    shared = sum(1 for rel in tracked_files() if os.path.basename(rel) == base) > 1
    for token in dict.fromkeys((path, dotted) + (() if shared else (base,))):
        if _named_by_the_corpus(token, skip={path}):
            return True
    if len(stem) < 4:
        return True
    return bool(_named_in_code({"": [re.compile(r"(?<![\w.])%s(?![\w(\[]|\.(?!mojo\b))" % re.escape(stem))]},
                               skip={path}, literals=(stem,)))


def _imported_only_by_unreachable(path, seen=None):
    """A Mojo source that IS imported, but only by sources that are
    themselves reached by nothing: not in any lane's map, not a binding, not
    named where a build could take them, and imported (if at all) only by
    such sources, followed to the end. `gbdt/methods/oblivious_tree_bin_builder.mojo`
    is imported by the structure searcher, which only check programs import:
    it is in no binding. A reason string, or None when anything on the way
    could be built into a lane's binary."""
    seen = set() if seen is None else seen
    if path in seen:
        return "a cycle of sources nothing else imports"
    seen.add(path)
    if (path in reverse_map() or path.startswith("bindings" + os.sep) or _mojo_packages_built()
            or _mojo_named(path)):
        return None
    for importer in _mojo_importers(path):
        if _imported_only_by_unreachable(importer, seen) is None:
            return None
    return ("nothing reaches it: every Mojo source that imports it (followed to the end) is itself in no "
            "lane's map, no binding and no build line, so it is compiled into no binary a lane runs")


_SHELL_CALLS = frozenset({"system", "popen", "getoutput", "getstatusoutput"})


@_by_path
def _runs_shell_strings(rel):
    tree = _parse(rel)
    for node in ast.walk(tree or ast.Module(body=[], type_ignores=[])):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            if name in _SHELL_CALLS:
                return True
            for kw in node.keywords:
                if kw.arg == "shell" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                    return True
    return False


@_by_path
def _shell_command_strings(rel):
    """The string constants (and f-string parts) a Python file hands to a
    shell as a COMMAND: an argument of `os.system`, `os.popen`,
    `subprocess.getoutput`/`getstatusoutput`, or of any call made with
    `shell=True`. A usage line printed in a message is not one."""
    tree = _parse(rel)
    out = []
    for node in ast.walk(tree or ast.Module(body=[], type_ignores=[])):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        shell = name in _SHELL_CALLS or any(
            kw.arg == "shell" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False)
            for kw in node.keywords)
        if not shell:
            continue
        for arg in list(node.args) + [kw.value for kw in node.keywords]:
            for n in ast.walk(arg):
                if isinstance(n, ast.Constant) and isinstance(n.value, str):
                    out.append(n.value)
    return out


def _corpus_runs_shell_strings():
    """Does any Python file a lane reaches hand a command STRING to a shell
    (`shell=True`, `os.system`, `os.popen`, `subprocess.getoutput`)? If none
    does, a command written inside a Python string cannot be executed, and
    the string is a message."""
    return any(_runs_shell_strings(rel) for rel in _reaching_corpus() if rel.endswith(".py"))


_PKG_IMPORT_CLOSURE = None


def _package_import_closure():
    """Every package module the reaching corpus can IMPORT, walking straight
    through the registries (`__init__.py` included) that the lane map stops
    at. A module `import mojolearn` executes is in here even when no lane's
    door calls into it, because its top-level code runs in every lane's
    process."""
    global _PKG_IMPORT_CLOSURE
    if _PKG_IMPORT_CLOSURE is None:
        seeds = [rel for rel in _reaching_corpus() if rel.startswith(PKG + os.sep) and rel.endswith(".py")]
        seeds.append(os.path.join(PKG, "__init__.py"))
        _PKG_IMPORT_CLOSURE = _python_closure(seeds, sinks=())
    return _PKG_IMPORT_CLOSURE


_IMPORT_TIME_CLOSURE = None


def package_import_time_closure():
    """The package files whose IMPORT-TIME code `import mojolearn` runs, so
    every lane runs it: `__init__.py`'s module-level statements, then each
    imported file read in the region its importers ask for
    (`_region_import_edges`: module-level statements, the defs they call, a
    function-local import only when its def runs), to a fixed point, walking
    straight through the registries the lane map stops at. `__init__.py`'s
    own defs (`__getattr__`, the lazy doors) run on first touch, not at
    import, so its walk starts from its module-level statements alone.
    Derived from the import graph, never a list (2026-11-05: 160 files by
    module-level imports alone, of 309 package files outside tests).

    WHY. The lane map is door reach: what a lane's own calls run. Import-time
    code runs in every lane's process whatever the lane calls:
    `__init__.py:357` imports `_samba_impl.py`, whose module level calls
    `_native_samba_bridge.connect`, which imports `neural_inference.py`; that
    file's map said 427 of 513."""
    global _IMPORT_TIME_CLOSURE
    if _IMPORT_TIME_CLOSURE is None:
        init = os.path.join(PKG, "__init__.py")
        wanted, walked, stack = {}, {}, [(init, set())]
        while stack:
            rel, names = stack.pop()
            first = rel not in wanted
            if first:
                wanted[rel] = None if names is None else set(names)
            elif wanted[rel] is not None:
                wanted[rel] = None if names is None else wanted[rel] | names
            region = None if wanted[rel] is None else frozenset(wanted[rel])
            if not first and walked.get(rel, ()) == region:
                continue
            walked[rel] = region
            for f, n in _region_import_edges(rel, region, narrow_unused=False).items():
                stack.append((f, n))
        _IMPORT_TIME_CLOSURE = frozenset(wanted)
    return _IMPORT_TIME_CLOSURE


def _import_time_shape(tree):
    """What of a module runs at import: every module-level statement, the
    header of every def (decorators, defaults, annotations), and of every
    class its header and its class-body statements (they run when the class
    statement does), method headers included; never a def's or method's
    body. Compared as dumps of a docstring-stripped tree."""
    import copy

    def header(node):
        bare = copy.copy(node)
        bare.body = [ast.Pass()]
        return ast.dump(bare)

    def shape(body):
        out = []
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append(("def", header(node)))
            elif isinstance(node, ast.ClassDef):
                out.append(("class", header(node), tuple(shape(node.body))))
            else:
                out.append(("stmt", ast.dump(node)))
        return out
    return tuple(shape(tree.body))


def import_time_code_changed(ref, path):
    """True when `path`'s diff against `ref` can change what runs at import
    (`_import_time_shape`), or cannot be read: no old revision (a new file's
    top level is all new), a file gone, a text that does not parse."""
    old_text = _git_show(ref, path)
    if old_text is None:
        return True
    try:
        new_text = _read(path)
    except OSError:
        return True
    try:
        old = _import_time_shape(_strip_docstrings(ast.parse(old_text)))
        new = _import_time_shape(_strip_docstrings(ast.parse(new_text)))
    except SyntaxError:
        return True
    return old != new


def _package_file_unreachable(path):
    """A file inside bindings/mojolearn/ that no lane can load.

    The package used to be refused outright because its modules are resolved
    by name at load time. That stays true for everything the rule below does
    not prove, and it proves little:

      * a TOP-LEVEL MODULE (bindings/mojolearn/X.py) is unreachable when no
        lane's closure has it, the corpus cannot import it even through the
        registries (`_package_import_closure`), and no corpus file names it
        where a loader would (`_module_patterns`). `__main__.py` is searched
        as `mojolearn.__main__`, `-m mojolearn` and `run_module`, because the bare
        `__main__` is in every script guard. These are the verifier's own
        modules (`_verify_par.py`, `_verify_reference.py`, `cross_vendor.py`):
        they run from `python -m mojolearn verify`, never inside a lane.
      * a PACKAGE DATA FILE that is not code (.json, .pdf, .csv) is
        unreachable when no corpus file names its basename or its path under
        the package and no corpus file walks its own directory. The package
        root itself (`python`, `mojolearn`) is joined by every file that puts
        the package on sys.path, so those two parts are not read as walks.
        `verify_reference/table.json` is the case: the reference table the
        verifier compares a finished column with, which no lane reads.

    Subpackages (`models/`, `tests/`) are left to the rules that already
    handle them, because `_python_imports` does not resolve a dotted relative
    import into a subpackage and this rule would then be guessing."""
    rel = path[len(PKG) + 1:]
    if os.sep in rel:
        if rel.startswith("tests" + os.sep) or not path.endswith((".json", ".pdf", ".csv")):
            return None
    if path.endswith(".py"):
        if path in _package_import_closure() or path == os.path.join(PKG, "__init__.py"):
            return None
        stem = os.path.basename(path)[:-3]
        if stem == "__main__":
            # `python -m mojolearn` in a Python file is a usage string in a
            # message unless something runs command STRINGS. So in Python the
            # list form (`[sys.executable, "-m", "mojolearn", ...]`) counts,
            # and the string form counts only if some corpus file runs shell
            # strings at all (`_corpus_runs_shell_strings`).
            pats = [re.compile(re.escape(t)) for t in ("mojolearn.__main__", "run_module", "__main__.py")]
            listed = re.compile(r"Constant\(value='-m'\), Constant\(value='mojolearn'\)")
            string = re.compile(r"-m\s+mojolearn(?![\w.])")
            patterns = {"": pats + [string], ".py": pats + [listed], ".mojo": pats + [string]}
            # A `-m mojolearn` STRING in Python runs only when that string is
            # handed to a shell (`_shell_command_strings`); `_verify.py` and
            # `_identity.py` carry it in usage lines they print, which kept
            # __main__.py in the 0.8.14 release's every-lane answer.
            if any(string.search(cmd) for rel in _reaching_corpus()
                   if rel.endswith(".py") and rel != path and not _is_inert(rel) and rel not in _NOT_CORPUS
                   for cmd in _shell_command_strings(rel)):
                return None
        else:
            patterns = _module_patterns(stem, ("mojolearn." + stem,))
        if _named_in_code(patterns, skip={path}, literals=(stem,) if stem != "__main__" else ()):
            return None
        return ("nothing reaches it: a package module that no lane's closure contains, that "
                "nothing a lane reaches can import (even through __init__ and the registries), "
                "and that nothing a lane reaches names where a loader would")
    if not path.endswith((".json", ".pdf", ".csv")):
        return None
    for token in dict.fromkeys((path, rel, os.path.basename(path))):
        if len(token) >= 5 and _named_by_the_corpus(token, skip={path}):
            return None
    for part in rel.split(os.sep)[:-1]:
        if _named_by_the_corpus(part + os.sep, skip={path}, whole=True) or _joined_with(part, skip={path}):
            return None
    return ("nothing reaches it: package data that no file a lane reaches names by basename or "
            "path, in a directory no file a lane reaches walks")


def _imported_only_by_unreachable_modules(path):
    """A package module (not the harness, the manifest, the plugin table or
    the loader) that no lane's map holds and whose every importer in the tree
    is a test or a package module `unreachable` proves no lane runs (lane
    identity-attribution, 2026-10-31: `_verification_light_reference.py`, the
    light verifier's generated reference DATA, imported only by
    `_verify_public.py` and `_verification_coverage.py`, the verifier's own
    modules, and tools/test_light_verifier_command.py). It reads as a
    registry (`enumerator_files`: it names every binding), and a registry's
    diff that is not an addition was refused even though nothing a lane runs
    imports it. Importers are found by the module's name in any tracked Python
    file's code (`import`, `from ... import`, a string), so an importer this
    cannot classify keeps the old rules."""
    if not (path.startswith(PKG + os.sep) and path.endswith(".py")) or path in GLOBAL_PATHS \
            or os.sep in path[len(PKG) + 1:]:
        return None
    stem = os.path.basename(path)[:-3]
    word = re.compile(r"(?<![\w])%s(?![\w])" % re.escape(stem))
    importers = []
    for rel in sorted(tracked_files()):
        if not rel.endswith(".py") or rel == path:
            continue
        try:
            text = _read(rel)
        except OSError:
            continue
        if stem in text and word.search(text):
            importers.append(rel)
    if not importers:
        return None
    for rel in importers:
        base = os.path.basename(rel)
        if rel.startswith(TESTS) or (rel.startswith("tools" + os.sep) and base.startswith("test_")) \
                or rel in SELECTION_MACHINERY:
            continue
        if rel.startswith(PKG + os.sep) and rel not in _NOT_CORPUS and unreachable(rel):
            continue
        return None
    return ("nothing a lane runs imports it: every file naming it is a test or a package module no lane "
            f"reaches ({', '.join(importers[:4])})")


_CONSTANTS = None


def module_constants():
    """Module-level `NAME = "literal"` bindings across the package, so a key
    written as `_KMEANS_FORMAT` can be compared with one written as
    `"mojolearn-kmeans-1"`. Best effort: a name that does not resolve is left
    unresolved and simply has to be new."""
    global _CONSTANTS
    if _CONSTANTS is None:
        out = {}
        for rel in _python_files():
            tree = _parse(rel)
            for node in (tree.body if tree else []):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            out.setdefault(target.id, node.value.value)
        _CONSTANTS = out
    return _CONSTANTS


def _key_value(node):
    """What a dict key resolves to, or None when it cannot be resolved."""
    if isinstance(node, ast.Constant):
        return ("const", node.value)
    if isinstance(node, ast.Name):
        value = module_constants().get(node.id)
        return ("const", value) if value is not None else ("name", node.id)
    return None


def _stmt_key(node):
    """A statement's IDENTITY, so two revisions can be aligned without using
    line numbers. An assignment is keyed by the name it binds, so a registry
    table that GREW is the same statement rather than a different one."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1 \
            and isinstance(node.targets[0], ast.Name):
        return ("assign", node.targets[0].id)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return ("def", node.name)
    return ("stmt", ast.dump(node))


def _occurrence_keys(body):
    """`_stmt_key` of each statement plus its occurrence number, so a name
    bound twice at top level has two distinct, ordered keys."""
    seen, out = {}, []
    for node in body:
        key = _stmt_key(node)
        seen[key] = seen.get(key, -1) + 1
        out.append(key + (seen[key],))
    return out


def _container_delta(old, new):
    """The elements ADDED to, and CHANGED in, a container literal, or None when
    the change is not of that shape.

    Every old element must still be there, IN ORDER. A removal, a reorder or a
    replaced key is not an addition and gets nothing from this."""
    if type(old) is not type(new):
        return None
    if isinstance(old, ast.Dict):
        okeys = [ast.dump(k) for k in old.keys]
        nkeys = [ast.dump(k) for k in new.keys]
        kept = [k for k in nkeys if k in okeys]
        if kept != okeys or len(set(okeys)) != len(okeys):
            return None
        # TWO KEYS CAN BE DIFFERENT EXPRESSIONS AND THE SAME VALUE, and then
        # the later one OVERRIDES the earlier and an existing lane's dispatch
        # moves. Attacked 2026-09-16 with `"mojolearn-dbscan-" + "1"` beside
        # `"mojolearn-dbscan-1"`, which was admitted as an addition. A key must
        # be a literal or a bare name, and the values they resolve to must be
        # distinct.
        if any(not isinstance(k, (ast.Constant, ast.Name)) for k in new.keys):
            return None
        resolved = [_key_value(k) for k in new.keys]
        seen = [v for v in resolved if v is not None]
        if len(set(seen)) != len(seen):
            return None
        oval = dict(zip(okeys, old.values))
        added, changed = [], []
        for key, value in zip(nkeys, new.values):
            if key not in oval:
                added.append((key, value))
            elif ast.dump(oval[key]) != ast.dump(value):
                changed.append((key, value))
        return added, changed
    if isinstance(old, (ast.Tuple, ast.List, ast.Set)):
        odumps = [ast.dump(e) for e in old.elts]
        ndumps = [ast.dump(e) for e in new.elts]
        kept = [d for d in ndumps if d in odumps]
        if kept != odumps:
            return None
        return [(None, e) for e, d in zip(new.elts, ndumps) if d not in odumps], []
    return None


def _admissible_addition(node, old_keys, corpus):
    """May this brand-new top-level statement be admitted.

    An added statement at module level can mutate a registry, shadow a name or
    run a decorator, so only three shapes are allowed: an import of a module
    some lane ALREADY reaches, so nothing new is pulled into the process; an
    undecorated def with a new name; and an undecorated class with a new name
    whose body is only a docstring, defs and assignments of names. A class body
    executes when it is defined, which is why its contents are checked rather
    than assumed."""
    if isinstance(node, ast.ImportFrom):
        if not node.module:
            return False
        init = os.path.join(PKG, "__init__.py")
        files = _resolve_python_import(init, node, set(_python_files()))
        return bool(files) and files <= set(corpus)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return not node.decorator_list and ("def", node.name) not in old_keys
    if isinstance(node, ast.ClassDef):
        if node.decorator_list or ("def", node.name) in old_keys:
            return False
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Pass)):
                continue
            if isinstance(item, ast.Assign) and all(isinstance(t, ast.Name) for t in item.targets):
                continue
            return False
        return True
    return False


def _lanes_named_by(nodes, sources, rev):
    """The lanes the added or changed material can reach: the lanes that reach
    the file defining each identifier it names, plus any lane it names outright,
    plus any lane whose name occurs inside a string it carries.

    Returns None when a name cannot be placed at all, because an addition this
    cannot attribute is an addition this must not narrow."""
    # A NAME DEFINED IN A REGISTRY SAYS NOTHING ABOUT ONE LANE. `_HostBound` is
    # defined in `_classical_host.py` itself, and that file is reached by every
    # lane by construction, so resolving the new class's base through it
    # attributed the addition to all 212. Registries are dropped from this
    # resolution for exactly the reason their edges are dropped from the map.
    sinks = enumerator_files() | {MANIFEST}
    symbols = {name: files - sinks for name, files in
               _python_symbols(_python_files()).items()}
    every = set(sources)
    lanes, unknown = set(), []
    for node in nodes:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) or isinstance(sub, ast.Attribute):
                name = getattr(sub, "id", None) or getattr(sub, "attr", None)
                if name in every:
                    lanes.add(name)
                    continue
                files = symbols.get(name)
                if files:
                    for rel in files:
                        lanes |= rev.get(rel, set())
                elif name and not name.startswith("__"):
                    unknown.append(name)
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                text = sub.value
                if text in every:
                    lanes.add(text)
                    continue
                hit = {n for n in every if n in text}
                if hit:
                    lanes |= hit
                elif os.path.isfile(os.path.join(ROOT, text)):
                    lanes |= rev.get(text, set())
    return sorted(lanes) if lanes else None


def registry_lanes(ref, path, sources=None):
    """The lanes an ADDITIVE change to a whole-surface registry can reach, or
    None for every lane.

    `host_surface.py` and `_classical_host.py` name the entire binding surface,
    so the map drops their per-lane edges and any change to them selects
    everything. That is right for an arbitrary edit and wrong for an addition
    that names one estimator: lane/kmeans-save added an import, a `HostKMeans`
    class and one `_FORMATS` entry, and got 212 of 212.

    ADDITIVE IS VERIFIED. Every old top-level statement must still be present
    and in order, either byte for byte or as the same assignment whose
    container literal only GREW or whose value changed under an unchanged key.
    Everything else, including a removal, a reorder, an edited function body or
    a new bare statement, returns None.

    PER ROW SINCE 2026-09-27: an edit to an existing row of a keyed table
    (`FAMILIES`) and a membership change of a lane list are attributed too
    (`_row_table_lanes`, `_membership_delta`). A None leaves its reason in
    `REGISTRY_WHY[f"{ref}:{path}"]`, and `select` refuses the path by name."""
    if sources is None:
        sources, _ = lane_sources()
    rev = reverse_map(sources)
    every = set(sources)
    why_key = f"{ref}:{path}"
    REGISTRY_WHY.pop(why_key, None)

    def refuse(why):
        REGISTRY_WHY[why_key] = why
        return None

    old_text = _git_show(ref, path)
    if old_text is None:
        return refuse(f"{path} does not exist at {ref}")
    try:
        old_tree = _strip_docstrings(ast.parse(old_text))
        new_tree = _strip_docstrings(ast.parse(_read(path)))
    except (OSError, SyntaxError):
        return refuse("it does not parse at one of the two revisions")
    # A NAME BOUND MORE THAN ONCE is aligned by occurrence: host_surface binds
    # `FAMILIES = (...)` and then `FAMILIES = _merge_expansion("FAMILIES",
    # FAMILIES)`. A rebinding inserted or removed shifts the occurrences, so
    # the statements compared no longer match and the diff refuses; it never
    # pairs two different statements into a narrower answer.
    old_keys = _occurrence_keys(old_tree.body)
    new_keys = _occurrence_keys(new_tree.body)
    kept = [k for k in new_keys if k in set(old_keys)]
    if kept != old_keys:
        gone = [k[1] for k in old_keys if k not in set(new_keys)]
        return refuse("top-level statements were removed or reordered"
                      + (f" ({', '.join(str(g)[:60] for g in gone[:3])})" if gone else ""))
    old_by_key = dict(zip(old_keys, old_tree.body))
    touched, direct, placed = [], set(), False
    retired = retired_lanes(ref)
    for key, node in zip(new_keys, new_tree.body):
        if key not in old_by_key:
            if not _admissible_addition(node, {k[:2] for k in old_keys}, set(rev)) \
                    or getattr(node, "name", None) in _module_bound_names(old_tree):
                return refuse(f"a new top-level statement at line {node.lineno} is not a plain "
                              "def, class or import of reached code")
            touched.append(node)
            continue
        before = old_by_key[key]
        if ast.dump(before) == ast.dump(node):
            continue
        if key[0] != "assign":
            # An edited body reaches anything.
            return refuse(f"the body of `{key[1]}` changed (line {node.lineno})")
        # A TABLE OF KEYED ROWS is attributed row by row (see REGISTRY_ROW_KEYS).
        rows, why_rows = _row_table_lanes(before.value, node.value, every, rev, retired)
        if rows is not None:
            direct |= rows
            placed = True
            continue
        # A PLAIN LANE LIST that gained or lost lane names selects those lanes.
        members = _membership_delta(before.value, node.value)
        if members is not None and (members[0] or members[1]) \
                and set(members[0]) <= every and set(members[1]) <= every | retired:
            direct |= (set(members[0]) | set(members[1])) & every
            placed = True
            continue
        # A TABLE KEYED BY LANE NAME that lost only RETIRED lanes' entries
        # (`_entries_minus`): those lanes are gone, so it selects nothing.
        # A key may also be a lane-name PREFIX (`PUBLIC_INAPPLICABLE_PREFIX_REASONS`):
        # one that no registered lane starts with and some retired lane did
        # names retired lanes only.
        old_keys_here = [k for k, _ in (_keyed_entries(before.value) or [])]
        gone = retired | {k for k in old_keys_here if not any(lane.startswith(k) for lane in every)
                          and any(r.startswith(k) for r in retired)}
        if retired and _entries_minus(before.value, node.value, gone):
            placed = True
            continue
        delta = _container_delta(before.value, node.value)
        if delta is None:
            detail = f": {why_rows}" if _row_table(before.value) is not None else ""
            return refuse(f"`{key[1]}` (line {node.lineno}) changed other than by an addition, a "
                          f"per-row edit or a lane-list membership change{detail}")
        added, changed = delta
        for element_key, value in added + changed:
            touched.append(value)
            if element_key is not None:
                # THE KEY IS ATTRIBUTION TOO. A registry keyed by lane name
                # says which lane an entry is about more directly than its
                # value does.
                touched.append(_key_node(before, node, element_key))
    named = set()
    touched = [t for t in touched if t is not None]
    if touched:
        named = _lanes_named_by(touched, sources, rev)
        if named is None:
            return refuse("an addition names nothing a lane reaches")
    lanes = set(named) | direct
    if not lanes and not placed:
        return refuse("the diff changed code and names no lane")
    return sorted(lanes)


def _key_node(before, after, dumped_key):
    """The key expression matching `dumped_key`, so the key of a changed entry
    is attributed as well as its value. A table keyed by lane name is the
    common case and the key is the whole of the attribution."""
    for node in (after.value, before.value):
        for k in getattr(node, "keys", []) or []:
            if ast.dump(k) == dumped_key:
                return k
    return None


# ------------------------------------------------- registry entries, per row
#
# A REGISTRY IS A TABLE OF ROWS, AND AN EDIT TO ONE ROW IS ABOUT THAT ROW
# (2026-09-27). `host_surface.FAMILIES` is a tuple of `dict(family=..., ...)`
# rows, one per binding family. Until this date any edit to an existing row
# failed the "additions only" test and selected every lane: lane/algos-ann-b
# put "ivf-filter" into the ivf family's two lane lists and got 484 of 484,
# lane/algos-neighbors added one export name to the gp family and got 487 of
# 487. Both edits say exactly which rows moved. Old and new are now aligned
# row by row by the row's own key (`family=`), and each changed row is
# attributed by what changed in it:
#   * a lane-name list that only gained or lost lane names (order of the rest
#     kept) selects exactly those lane names: the other lanes of the row read
#     the same row they read before;
#   * any other field change selects the row's lanes: every lane the row
#     names, and every lane that loads a binding the row names;
#   * a row that names no lane and no binding a lane loads is NOT placed, and
#     the registry refuses by name (`REGISTRY_WHY` says which row), never
#     every lane.

#: Keys that identify a registry row, in the order they are tried.
REGISTRY_ROW_KEYS = ("family", "name", "binding", "lane")

#: Fields of a row whose string values are binding names (bindings/<v>.mojo).
REGISTRY_BINDING_FIELDS = ("binding", "routes")

#: Row fields that list NAMES CODE CALLS (a binding's exports). A membership
#: change there selects the lanes reaching a package file that names the moved
#: name (`_lanes_reaching_a_file_naming`), not the whole row. Nothing at run
#: time reads `exports`; the package tests do.
REGISTRY_NAME_FIELDS = ("exports",)


def import_bound_definitions(ref, path):
    """The names a Python module's diff against `ref` affects when the diff is
    confined to top-level definitions whose import-time use is ONLY to bind
    module globals (`_WORKER_BINDINGS = {...: _connect_binding(...)}`), closed
    over the module: a changed def, a global whose assignment names an
    affected name, and a def whose body names one. None when any other
    top-level statement changed, or an affected name is evaluated at import
    by anything but such an assignment (an expression statement, a header,
    a decorator, a default).

    What it rests on: an import-time call's effect reaches a lane through the
    value it binds, which `unused_registry_definitions` then follows to every
    reader, or through what it calls; for the case it was written for
    (`_native_parallel_shard.py::_connect_binding`) that is `_backend`'s own
    binding loaders, which load the binaries every lane already loads."""
    old_text = _git_show(ref, path)
    try:
        new_text = _read(path)
    except OSError:
        return None
    if old_text is None:
        return None
    a, b = _top_level_units(old_text), _top_level_units(new_text)
    if a is None or b is None or a[1] != b[1] or set(a[0]) != set(b[0]):
        return None
    changed = {n for n in a[0] if a[0][n] != b[0][n]}
    if not changed:
        return None
    tree = ast.parse(new_text)
    affected = set(changed)
    grew = True
    while grew:
        grew = False
        for node in tree.body:
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                header = node.decorator_list + ([] if isinstance(node, ast.ClassDef) else
                                                node.args.defaults + [d for d in node.args.kw_defaults if d])
                if {n.id for h in header for n in ast.walk(h) if isinstance(n, ast.Name)} & affected:
                    return None
                if node.name not in affected and used & affected:
                    affected.add(node.name)
                    grew = True
            elif used & affected:
                if not (isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets)):
                    return None
                for t in node.targets:
                    if t.id not in affected:
                        affected.add(t.id)
                        grew = True
    return sorted(affected)


def registry_definition_lanes(path, names, rev):
    """(lanes, reason) for a registry edit whose affected definitions are
    `names`: the lanes whose maps hold a file naming one
    (`unused_registry_definitions` with the namers' lanes kept), or None when
    the harness names one. `_native_parallel_public.connect`, which a module
    runs at its import, calls `_native_parallel_shard.register`, so the lanes
    reaching it (bootstrap, monte-carlo, permutation-test, ...) run the edited
    `_connect_binding` and are selected; no other lane does."""
    return unused_registry_definitions(path, names, rev, keep_lanes=True)


def unused_registry_definitions(path, names, rev, keep_lanes=False):
    """A reason when the changed named definitions `names` of the registry
    `path` (`python_edit_lanes`: the closure over the module's own callers)
    are named by NO file any lane reaches, else None (lane
    identity-attribution-3, 2026-11-01).

    `python_edit_lanes` answers an empty lane set when no lane-reached package
    file and no harness seed names an affected definition; the registry branch
    of `select` refused that empty answer, because a registry is read
    dynamically. This rule re-derives it and accepts it only on proof: every
    tracked Python file (package, tools, harness) whose code names one of the
    affected definitions, other than `path` itself and tests, is in no lane's
    map, and the harness names none. `_native_parallel_shard.py::_connect_binding`
    is the case: only the multi-GPU drivers (`_native_parallel_public.py`'s
    sharded routes, `parallel_*.py`, the shard worker) name it, the single-device
    public routes the identity lanes call never do, and the multi-GPU
    verification lanes are retired. A namer any lane reaches returns None."""
    if not names:
        return None
    words = [re.compile(r"(?<![\w])%s(?![\w])" % re.escape(n)) for n in names]
    # A public-looking name (`register`) is another module's own unless the
    # file names THIS module; a private one is matched anywhere.
    module = re.compile(r"(?<![\w])%s(?![\w])" % re.escape(os.path.basename(path)[:-3]))
    namers = []
    for rel in sorted(tracked_files()):
        if rel == path or not rel.endswith(".py") or rel.startswith(TESTS) \
                or (rel.startswith("tools" + os.sep) and os.path.basename(rel).startswith("test_")):
            continue
        try:
            text = _searchable(rel) if rel.startswith(PKG + os.sep) or rel == HARNESS else _read(rel)
        except OSError:
            continue
        imports = module.search(text) is not None
        if any(w.search(text) for n, w in zip(names, words) if n.startswith("_") or imports):
            if rel == HARNESS or (rev.get(rel) and not keep_lanes):
                return None
            namers.append(rel)
    users = set().union(*[rev.get(rel, set()) for rel in namers]) if keep_lanes else set()
    if users:
        return users, (f"a registry's named definitions changed ({', '.join(sorted(names)[:6])}): the "
                       f"{len(users)} lane(s) reaching a file that names them "
                       f"({', '.join(r for r in namers if rev.get(r))[:200]})")
    why = (f"a registry's named definitions changed ({', '.join(sorted(names)[:6])}), and every file "
           f"naming them is in no lane's map ({', '.join(namers[:4]) or 'none'}"
           f"{' and more' if len(namers) > 4 else ''}): no lane runs them")
    return (set(), why) if keep_lanes else why


def _lanes_reaching_a_file_naming(names, rev, skip=()):
    """The lanes that reach a package Python file whose text names any of
    `names` as a whole word. Text, not syntax, so a getattr by string counts."""
    words = [re.compile(r"\b%s\b" % re.escape(n)) for n in names]
    out = set()
    for rel in _python_files():
        if rel in skip or not rev.get(rel):
            continue
        try:
            text = _read(rel)
        except OSError:
            continue
        if any(w.search(text) for w in words):
            out |= rev[rel]
    return out


#: `f"{ref}:{path}"` -> why `registry_lanes` could not place the change.
REGISTRY_WHY = {}


def _row_fields(node):
    """A registry row's fields as {name: value node}, for `dict(k=v, ...)` and
    `{"k": v, ...}`; None for anything else (a `**spread` hides its fields)."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict" \
            and not node.args and all(kw.arg is not None for kw in node.keywords):
        names = [kw.arg for kw in node.keywords]
        return None if len(set(names)) != len(names) else {kw.arg: kw.value for kw in node.keywords}
    if isinstance(node, ast.Dict) and all(isinstance(k, ast.Constant) and isinstance(k.value, str)
                                          for k in node.keys):
        names = [k.value for k in node.keys]
        return None if len(set(names)) != len(names) else dict(zip(names, node.values))
    return None


def _row_key(fields):
    for key in REGISTRY_ROW_KEYS:
        value = fields.get(key)
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return (key, value.value)
    return None


def _row_table(node):
    """[(row key, fields, row node)] for a tuple or list whose every element is
    a keyed row with a distinct key, else None."""
    if not isinstance(node, (ast.Tuple, ast.List)) or not node.elts:
        return None
    rows = []
    for elt in node.elts:
        fields = _row_fields(elt)
        key = _row_key(fields) if fields is not None else None
        if key is None:
            return None
        rows.append((key, fields, elt))
    keys = [k for k, _, _ in rows]
    return rows if len(set(keys)) == len(keys) else None


def _string_elts(node):
    """The strings of a tuple/list/set of string literals, in order, else None."""
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)) and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts):
        return [e.value for e in node.elts]
    return None


def _membership_delta(old, new):
    """(gained, lost) strings of a string list whose surviving members kept
    their order and did not repeat; None when the change is not that shape."""
    o, n = _string_elts(old), _string_elts(new)
    if o is None or n is None or len(set(o)) != len(o) or len(set(n)) != len(n):
        return None
    if [x for x in n if x in o] != [x for x in o if x in n]:
        return None                              # a reorder is not a membership change
    return [x for x in n if x not in o], [x for x in o if x not in n]


def binding_users(name, exports=None):
    """The lanes that RUN binding `name` (a basename under bindings/): a lane
    declared for it, a lane whose door runs it whole, and a lane that calls
    one of `exports` through it (any export at all when `exports` is None).

    A HOST BINDING has no `binding_use` row of its own: a lane records the GPU
    binding its door resolves, and `_backend` routes that to the host one on a
    CPU-only install. So a host binding is judged through every GPU binding
    routed to it. Before 2026-09-27 a host binding's users were read under its
    own name, found nothing, and a grown host binding selected NO lane."""
    _, why_map = lane_sources()
    via = {name} | {g for g, hosts in host_routes().items() if name in hosts}
    out = set()
    for lane, ev in why_map.items():
        if name in ev.get("declared", ()):
            out.add(lane)
            continue
        for b in via:
            use = ev.get("binding_use", {}).get(b)
            if not use:
                continue
            called = set(use.get("exports", ()))
            if use.get("wide") in (True, "whole") or (called if exports is None else called & set(exports)):
                out.add(lane)
                break
    return out


def _row_lanes(fields_list, every, rev):
    """The lanes one registry row is about: every lane name any of its string
    literals spells exactly, every lane that RUNS a binding it names
    (`binding_users`; the binding SOURCE is in every lane's map, so its reach
    would be every lane), and every lane that reaches a file it names by
    path."""
    lanes = set()
    for fields in fields_list:
        for field, value in fields.items():
            for sub in ast.walk(value):
                if not (isinstance(sub, ast.Constant) and isinstance(sub.value, str)):
                    continue
                text = sub.value
                if text in every:
                    lanes.add(text)
                if field in REGISTRY_BINDING_FIELDS and \
                        os.path.isfile(os.path.join(ROOT, "bindings", text + ".mojo")):
                    lanes |= binding_users(text)
                if os.sep in text and os.path.isfile(os.path.join(ROOT, text)):
                    lanes |= rev.get(text, set())
    return lanes & set(every)


def _changed_row_lanes(old_fields, new_fields, every, rev, retired=frozenset()):
    """The lanes an edit to one existing row selects, or None when it cannot be
    placed. Membership edits of lane lists select the lanes that moved; any
    other field edit selects the whole row's lanes."""
    lanes, whole = set(), False
    for field in sorted(set(old_fields) | set(new_fields)):
        old, new = old_fields.get(field), new_fields.get(field)
        if old is not None and new is not None and ast.dump(old) == ast.dump(new):
            continue
        delta = _membership_delta(old, new) if old is not None and new is not None else None
        if delta is not None and (delta[0] or delta[1]) and set(delta[0]) <= set(every) \
                and set(delta[1]) <= set(every) | set(retired):
            # a lost name of a RETIRED lane (`retired_lanes`) selects nothing
            lanes |= (set(delta[0]) | set(delta[1])) & set(every)
            continue
        if delta is not None and field in REGISTRY_NAME_FIELDS and (delta[0] or delta[1]):
            # AN EXPORT NAME IS A DECLARATION (only tests read `exports`); the
            # lanes it concerns are the lanes whose code calls that export.
            lanes |= _lanes_reaching_a_file_naming(
                delta[0] + delta[1], rev, skip=enumerator_files() | {MANIFEST}) & set(every)
            continue
        whole = True
    if whole:
        row = _row_lanes([old_fields, new_fields], every, rev)
        if not row:
            return None
        lanes |= row
    return lanes


def _row_table_lanes(before, after, every, rev, retired=frozenset()):
    """(lanes, None) for an edit to a table of keyed rows that kept every old
    row in order, or (None, why) when it cannot be placed. A removed or
    reordered row, or a row that names nothing a lane loads, is not placed."""
    old_rows, new_rows = _row_table(before), _row_table(after)
    if old_rows is None or new_rows is None:
        return None, "not a table of keyed rows"
    old_keys = [k for k, _, _ in old_rows]
    new_keys = [k for k, _, _ in new_rows]
    if [k for k in new_keys if k in old_keys] != old_keys:
        return None, "a row was removed or the rows were reordered"
    old_by_key = {k: f for k, f, _ in old_rows}
    lanes = set()
    for key, fields, _ in new_rows:
        if key not in old_by_key:
            row = _row_lanes([fields], every, rev)
            if not row:
                return None, f"the added row {key[0]}={key[1]!r} names no lane and no binding a lane loads"
            lanes |= row
            continue
        got = _changed_row_lanes(old_by_key[key], fields, every, rev, retired)
        if got is None:
            return None, (f"the row {key[0]}={key[1]!r} changed and names no lane and no binding "
                          "a lane loads")
        lanes |= got
    return lanes, None


def _module_bound_names(tree):
    """Every name a module binds at top level (defs, classes, assignments,
    imports, loop and with targets), for telling a NEW name from a shadowing one."""
    out = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                out.add((alias.asname or alias.name).split(".")[0])
        else:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    out.add(sub.id)
                elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    out.add(sub.name)
    return out


#: Builtins a new class body may call at definition (`Q = property(lambda
#: self: self[0])`): they wrap or build a value and run none of the package.
PURE_DEFINITION_BUILTINS = frozenset({"property", "staticmethod", "classmethod", "tuple", "frozenset"})


def _calls_only_pure_builtins(node):
    """True when every call this expression makes AT EVALUATION is one of
    PURE_DEFINITION_BUILTINS with plain arguments. A lambda's body does not run
    when the lambda is made, so calls inside one do not count."""
    lambdas = [sub for sub in ast.walk(node) if isinstance(sub, ast.Lambda)]
    inside = {id(x) for lam in lambdas for x in ast.walk(lam.body)}
    for sub in ast.walk(node):
        if id(sub) in inside:
            continue
        if isinstance(sub, (ast.Await, ast.Yield, ast.NamedExpr)):
            return False
        if isinstance(sub, ast.Call) and not (isinstance(sub.func, ast.Name)
                                              and sub.func.id in PURE_DEFINITION_BUILTINS):
            return False
    return True


def _runs_nothing_when_defined(node):
    """True for an undecorated def or class whose DEFINITION executes no call:
    default values, annotations and class bases are evaluated at import, and a
    class body runs, so none of them may contain a call."""
    if node.decorator_list:
        return False
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        a = node.args
        evaluated = list(a.defaults) + [d for d in a.kw_defaults if d is not None] + [node.returns]
        evaluated += [x.annotation for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg]
                      if x is not None]
        return not any(isinstance(sub, (ast.Call, ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield))
                       for e in evaluated if e is not None for sub in ast.walk(e))
    if isinstance(node, ast.ClassDef):
        for e in node.bases + [k.value for k in node.keywords]:
            if any(isinstance(sub, ast.Call) for sub in ast.walk(e)):
                return False
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not _runs_nothing_when_defined(item):
                    return False
            elif isinstance(item, ast.Pass):
                continue
            elif isinstance(item, ast.Assign) and all(isinstance(t, ast.Name) for t in item.targets) \
                    and _calls_only_pure_builtins(item.value):
                continue
            else:
                return False
        return True
    return False


def _py_row_key(node):
    """A top-level statement's identity for `python_edit_lanes`: defs and
    classes by name, a single-name assignment by its target, a `from m import`
    by its module (so an import that gained a name is the same statement),
    anything else by its code."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return ("def", node.name)
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if len(targets) == 1 and isinstance(targets[0], ast.Name):
            return ("assign", targets[0].id)
    if isinstance(node, ast.ImportFrom) and not any(a.name == "*" for a in node.names):
        return ("from", node.level, node.module or "")
    return ("stmt", ast.dump(node))


def _runs_code(node):
    """True when evaluating this expression can call something. Arithmetic
    and subscripts on literals alone (`2.0 ** -20`) run nothing; on a name
    they may run an overloaded operator."""
    if node is None:
        return False
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Call, ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield, ast.ListComp,
                            ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return True
        if isinstance(sub, (ast.Subscript, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp)) and any(
                isinstance(x, (ast.Name, ast.Attribute)) for x in ast.walk(sub)):
            return True
    return False


def _header_change_is_inert(old, new):
    """A changed def header that runs nothing new at import: the decorators
    are identical, and for a class the bases and keywords too (a new base runs
    its `__init_subclass__`); a function's new defaults and annotations call
    nothing but PURE_DEFINITION_BUILTINS. `qr(a, mode="r")` becoming
    `qr(a, mode="reduced")` is about qr's callers, not about import."""
    dump = lambda parts: [ast.dump(p) for p in parts]          # noqa: E731
    if dump(old.decorator_list) != dump(new.decorator_list):
        return False
    if isinstance(new, ast.ClassDef):
        return dump(old.bases) == dump(new.bases) and dump(k.value for k in old.keywords) == \
            dump(k.value for k in new.keywords) and [k.arg for k in old.keywords] == \
            [k.arg for k in new.keywords]
    a = new.args
    parts = list(a.defaults) + [d for d in a.kw_defaults if d is not None] + [new.returns]
    parts += [x.annotation for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg]
              if x is not None]
    return all(_calls_only_pure_builtins(p) for p in parts if p is not None)


def _header_runs(node, affected, runs, classes):
    """The affected name a def or class header RUNS at import, or None.
    Decorators run; a base runs its `__init_subclass__`; a metaclass or class
    keyword runs; a default or annotation runs only what it calls."""
    def loads(expr):
        return [sub.id for sub in ast.walk(expr)
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in affected]
    for dec in node.decorator_list:
        hit = loads(dec)
        if hit:
            return hit[0]
    if isinstance(node, ast.ClassDef):
        for k in node.keywords:
            hit = loads(k.value)
            if hit:
                return hit[0]
        for base in node.bases:
            for name in loads(base):
                cls = classes.get(name)
                if cls is None:
                    # IMPORTED: defining a subclass runs the base's hook, if
                    # it has one (`_subclass_hook_classes`), and nothing else.
                    if name in _subclass_hook_classes():
                        return name
                    continue
                defines = {m.name for m in cls.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
                if "__init_subclass__" in defines and name in runs:
                    return name
        return None
    a = node.args
    parts = list(a.defaults) + [d for d in a.kw_defaults if d is not None] + [node.returns]
    parts += [x.annotation for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg]
              if x is not None]
    for part in parts:
        if part is not None and not _calls_only_pure_builtins(part) and loads(part):
            return loads(part)[0]
    return None


def _import_names(node):
    return [(a.asname or a.name) for a in node.names]


#: `f"{ref}:{path}"` -> why `python_edit_lanes` kept the module's whole map.
PYTHON_EDIT_WHY = {}


def python_edit_lanes(ref, path, sources=None, rev=None, why_map=None):
    """(affected names, lanes) when a package module's diff against `ref` is
    confined to NAMED DEFINITIONS, else None (the file's whole map stands).

    A module every lane reaches (`_buffer.py`, and everything `__init__.py`
    imports such as `linalg.py` and `_expansion_decomp.py`) is in every lane's
    map, so any edit to it selected every lane: lane/algos-neighbors added one
    helper to `_buffer.py` and got 487 of 487; lane/algos-decomp edited
    `svd`, `qr`, `Isomap` and friends and got 481 of 481. A function body
    runs only where it is called, so an edit to one is about its callers.

    ROWS. Old and new top-level statements are aligned by `_py_row_key` and
    must keep their order. Allowed, each naming what it affects:
      * a def or class that was added, removed, or whose BODY changed (its
        header, the decorators, defaults, annotations and bases, runs at
        import and must be unchanged, and a new one must run nothing);
      * a single-name assignment added or changed whose value runs no code
        (`_TOL = 1e-6`, `__all__ = [...]`; for a string list the names that
        moved in or out are what it affects);
      * a `from m import ...` of a module the old file already imported from,
        that gained or lost names.
    Anything else (a changed bare statement, an import of a new module, a
    value that calls something) keeps the whole map.

    CALLERS. The affected set is closed over the module: a def whose source
    names an affected name is affected; a top-level statement that EVALUATES
    one (a Name, not a string) at import keeps the whole map. The lanes are
    the lanes that reach any other package file whose text names an affected
    name (`_lanes_reaching_a_file_naming`; text, so a getattr string counts),
    plus the lanes whose harness seeds name one. A name the harness text
    carries that no lane's seeds hold cannot be placed and keeps the whole map,
    as does a package file that star-imports the module or a registry that
    names an affected name."""
    key = f"{ref}:{path}"
    PYTHON_EDIT_WHY.pop(key, None)

    def keep(why):
        PYTHON_EDIT_WHY[key] = why
        return None

    if sources is None or why_map is None:
        sources, why_map = lane_sources()
    if rev is None:
        rev = reverse_map(sources)
    old_text = _git_show(ref, path)
    if old_text is None:
        return keep("no old revision")
    try:
        old_tree = _strip_docstrings(ast.parse(old_text))
        new_tree = _strip_docstrings(ast.parse(_read(path)))
    except (OSError, SyntaxError):
        return keep("does not parse")
    old_keys, new_keys = _occurrence_keys_by(old_tree.body), _occurrence_keys_by(new_tree.body)
    old_by = dict(zip(old_keys, old_tree.body))
    new_by = dict(zip(new_keys, new_tree.body))
    if [k for k in new_keys if k in old_by] != [k for k in old_keys if k in new_by]:
        return keep("top-level statements were reordered")
    old_modules = {(n.level, n.module) for n in old_tree.body if isinstance(n, ast.ImportFrom)}
    affected = set()
    metadata_stable = True
    for k in old_keys:
        if k in new_by:
            continue
        node = old_by[k]
        if k[0] == "def":
            metadata_stable &= isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            affected.add(node.name)               # removed: its callers break
        else:
            return keep(f"a top-level statement was removed (line {node.lineno})")
    for k in new_keys:
        node = new_by[k]
        old = old_by.get(k)
        if old is not None and ast.dump(old) == ast.dump(node):
            continue
        metadata_stable &= isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        if k[0] == "def":
            if old is None:
                if not _runs_nothing_when_defined(node):
                    return keep(f"the new `{node.name}` runs code when it is defined")
            elif type(old) is not type(node) or not _header_change_is_inert(old, node):
                return keep(f"the header of `{node.name}` (decorators, defaults, bases) changed")
            affected.add(node.name)
        elif k[0] == "assign":
            if _runs_code(node.value):
                return keep(f"`{k[1]}` (line {node.lineno}) is assigned a value that runs code")
            if k[1] == "__all__":
                # `__init__.py` binds `mojolearn.<name>` for each name a door's
                # `__all__` lists, so a membership change is about the names
                # that moved; any other change to `__all__` is not placed.
                moved = _membership_delta(old.value, node.value) if old is not None else None
                if moved is None:
                    return keep("`__all__` changed other than by names moving in or out")
                affected |= set(moved[0]) | set(moved[1])
            else:
                affected.add(k[1])
        elif k[0] == "from":
            if (node.level, node.module) not in old_modules:
                return keep(f"line {node.lineno} imports from a module the old file did not")
            before = set(_import_names(old)) if old is not None else set()
            after = set(_import_names(node))
            affected |= before ^ after
        else:
            return keep(f"a bare top-level statement changed (line {node.lineno})")
    if not affected:
        return keep("nothing named changed")
    # CLOSE OVER THE MODULE, then over every file that takes an affected name
    # from it (`_module_closure`, `_uses_of`), and stop at the harness: the
    # lanes are the lanes whose seeds name an affected name anywhere on the
    # way, plus the whole reach of any file whose import-time code runs one.
    stem = os.path.splitext(os.path.basename(path))[0]
    star = re.compile(r"from\s+[.\w]*\b%s\s+import\s+\*" % re.escape(stem))
    for rel in _python_files():
        if rel != path and star.search(_read(rel)):
            return keep(f"{rel} star-imports it")
    closed = _module_closure(path, new_tree, affected, metadata_stable=metadata_stable)
    if isinstance(closed, str):
        return keep(closed)
    closed, runs = closed
    lanes, all_names, why_wide = set(), set(closed), []
    done = {path: set(closed)}
    queue = [(path, set(closed), set(runs))]
    while queue:
        rel, names, rel_runs = queue.pop()
        for user in _python_files():
            if user == rel or rel not in _python_imports(user):
                continue
            used = _uses_of(user, {rel}, names)
            if not used:
                continue
            tree = _parse(user)
            got = _module_closure(user, _strip_docstrings(tree) if tree else None, used,
                                  runs=used & rel_runs, metadata_stable=metadata_stable)
            if isinstance(got, str):
                # Its import-time code runs changed code: every lane that
                # loads it, by the map.
                lanes |= rev.get(user, set())
                why_wide.append(f"{user}: {got}")
                continue
            got, got_runs = got
            all_names |= got
            if got - done.get(user, set()):
                done.setdefault(user, set()).update(got)
                queue.append((user, set(got), set(got_runs)))
    lanes |= {n for n in sources if all_names & set(why_map.get(n, {}).get("symbols", ()))}
    PYTHON_EDIT_WHY[key] = "; ".join(why_wide)
    # NEVER WIDER THAN THE MAP: a lane that does not reach this file cannot
    # run its code, whatever the walk above met on the way.
    return sorted(affected), lanes & set(sources) & rev.get(path, set())


def _module_names_changed(rel, node, names, words):
    """Keep unknown attributes conservative; resolve known foreign globals.

    `_forest_host._FORMATS` is not the local `_FORMATS`. Treating both as
    the same registry tainted the unrelated forest metadata provider and
    prevented the class-registry storage proof from being used.
    """
    from import_metadata_effects import Source
    source = Source(_parse, lambda *args: False)
    body = node.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else None
    for part in ast.walk(node):
        if isinstance(part, ast.Name) and part.id in names:
            return True
        if isinstance(part, ast.Constant) and isinstance(part.value, str) and words.search(part.value):
            return True
        if isinstance(part, ast.Attribute) and part.attr in names:
            local = source.target(rel, ast.Name(id=part.attr, ctx=ast.Load()))
            remote = source.target(rel, part, body)
            definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Dict,
                           ast.Tuple, ast.List, ast.Constant)
            if (not local or not remote or local == remote
                    or not isinstance(local[1], definitions) or not isinstance(remote[1], definitions)):
                return True
    return False


def _module_closure(rel, tree, names, runs=None, metadata_stable=False):
    """The names of file `rel` that reach `names`: the names themselves, every
    top-level def or class whose source names one, every top-level assignment
    whose value names one (an alias or a table holding it), to a fixpoint.

    A string instead, when import-time code RUNS changed code: then every lane
    that loads the file is reached. Running is tracked apart from naming
    (`_run_closure`): `_classical_host.py` calls `_merge_expansion_doors()` at
    import, which NAMES the decomp host classes and runs none of their
    changed methods. `runs` is the subset of `names` whose execution can run
    changed code (all of them when None)."""
    if tree is None:
        return f"{rel} does not parse"
    affected = set(names)
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    changed = True
    while changed:
        changed = False
        words = re.compile(r"\b(%s)\b" % "|".join(re.escape(n) for n in sorted(affected)))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name in affected:
                    continue
                # The caller supplies an AST with docstrings removed. Reading
                # the original source span here brought nested docstrings and
                # comments back: _HostBound's documentation names host_model,
                # which made every host class appear to call an edited model
                # route. The import-time ABI connection then widened an
                # unrelated qr/helper edit to every lane. Read code from the
                # stripped AST; ordinary string literals still count for
                # getattr and table dispatch.
                if _module_names_changed(rel, node, affected, words):
                    affected.add(node.name)
                    changed = True
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)) or _is_main_guard(node):
                continue
            # `__all__` names what `__init__.py` re-exports as strings; the
            # re-exported objects' users are found through the harness seeds.
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__"
                                                    for t in node.targets):
                continue
            seg = ast.unparse(node)
            if words.search(seg):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store) \
                            and sub.id not in affected:
                        affected.add(sub.id)
                        changed = True
    run_names, run_methods = _run_closure(tree, set(names) if runs is None else set(runs), classes)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bad = _header_runs(node, affected, run_names, classes)
            if bad:
                return f"the header of `{node.name}` runs `{bad}` at import"
        elif not isinstance(node, (ast.Import, ast.ImportFrom)):
            bad = _import_time_hits(node, affected, run_names, run_methods,
                                    rel=rel if metadata_stable else None)
            if bad:
                return f"line {node.lineno} runs `{bad}` at import"
    return affected, run_names


def _calls_in(node):
    """(called names, called attribute names, string literals) in a subtree."""
    names, attrs, strings = set(), set(), set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                names.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                attrs.add(sub.func.attr)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            strings.add(sub.value)
    return names, attrs, strings


def _run_closure(tree, runs, classes):
    """(names whose execution can run changed code, method names likewise).

    Seeded with `runs`. A def joins when its body CALLS one (`f(...)`,
    `x.f(...)`) or carries it as a string (a getattr dispatch); a class
    joins when a base is in the set or its `__init__`/`__new__`/class body
    does; a method that calls one puts its NAME in the method set, and a call
    of an attribute of that name anywhere counts. A class in the seed puts all
    its method names in the method set (which method changed is not known
    here). An alias assignment (`_f = f`) joins too. Over-approximate on
    purpose: this decides only when import-time code keeps a file's whole map."""
    run_names, run_methods = set(runs), set()
    for name in runs:
        if name in classes:
            run_methods |= {m.name for m in classes[name].body
                            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
    changed = True
    while changed:
        changed = False
        hot = run_names | run_methods

        def calls_hot(node):
            names, attrs, strings = _calls_in(node)
            return bool(names & run_names or attrs & hot or strings & hot)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name not in run_names and calls_hot(node):
                    run_names.add(node.name)
                    changed = True
            elif isinstance(node, ast.ClassDef):
                for m in node.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name not in run_methods \
                            and calls_hot(m):
                        run_methods.add(m.name)
                        changed = True
                if node.name in run_names:
                    continue
                bases = {b.id for b in node.bases if isinstance(b, ast.Name)}
                ctor = [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and m.name in ("__init__", "__new__", "__post_init__", "__call__")]
                body = [m for m in node.body if not isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
                if bases & run_names or any(calls_hot(m) for m in ctor + body):
                    run_names.add(node.name)
                    changed = True
            elif isinstance(node, ast.Assign) and not _is_main_guard(node):
                loads = {x.id for x in ast.walk(node.value)
                         if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)}
                if loads & run_names:
                    for t in node.targets:
                        for x in ast.walk(t):
                            if isinstance(x, ast.Name) and x.id not in run_names:
                                run_names.add(x.id)
                                changed = True
    return run_names, run_methods


def _expansion_import_effects(tree):
    """Source fingerprint of the reviewed expansion import execution.

    Preserve executable statements, definition headers and class setup. A
    method body is deferred, except construction/lifetime hooks; `_holders`
    is the one local helper executed by the decomp lifetime probe at import.
    Every new call (including a newly imported installer) changes this shape.
    """
    import copy
    import hashlib
    tree = _strip_docstrings(copy.deepcopy(tree))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name not in (
                '_holders', '__init__', '__new__', '__del__', '__init_subclass__', '__set_name__'):
            node.body = [ast.Pass()]
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()


def _metadata_registry_guard(rel, name, mutators):
    """Prove the current optional expansion step adds no unknown classes.

    A future expansion provider or a different module getter invalidates this
    proof and retains broad selection. The docstring examples of providers
    are not definitions. Neither the connector name nor a glue comment is a
    permission to assume a registry still has its literal initial contents.

    Since lanes host-glue-split-1 and host-glue-finish-1 (2026-11-28) the
    registry `_FORMATS` is `_host_common.py`'s and starts EMPTY: each family's
    `_host_<family>.py` enters its own classes at its import
    (`_host_common.register_formats`), and `_classical_host.py` only holds the
    name and `_merge_expansion_doors`. "Its literal initial contents" is
    therefore no longer what the registry holds, whatever the doors do, and
    this proof does not apply: it answers False (broad selection) before the
    shape checks below, which are kept for the day the proof is rewritten for
    the per-family registry. (It already answered False: the reviewed import
    hashes below have been stale since 2026-10-24,
    tools/test_import_metadata_effects.py.)
    """
    if rel in ('bindings/mojolearn/_classical_host.py', 'bindings/mojolearn/_host_common.py') and name == '_FORMATS':
        return False
    if rel != 'bindings/mojolearn/_classical_host.py' or name != '_FORMATS' or len(mutators) != 1:
        return False
    expected = '''def _merge_expansion_doors():
    import importlib
    from . import host_surface
    for lane in host_surface.EXPANSION_LANES:
        door = importlib.import_module(f"{__package__}._expansion_{lane}")
        for family, basename in getattr(door, "CLASSICAL_HOST_BASENAMES", {}).items():
            if family in _HOST_BASENAMES:
                raise RuntimeError(f"mojolearn: {door.__name__} reroutes {family}")
            _HOST_BASENAMES[family] = basename
        formats = getattr(door, "classical_host_formats", None)
        for fmt, estimators in (formats() if formats else {}).items():
            if fmt in _FORMATS:
                raise RuntimeError(f"mojolearn: {door.__name__} redeclares the saved format {fmt!r}")
            _FORMATS[fmt] = dict(estimators)
    '''
    if ast.dump(_strip_docstrings(mutators[0])) != ast.dump(ast.parse(expected).body[0]):
        return False
    surface = _parse('bindings/mojolearn/host_surface.py')
    rows = [node.value for node in surface.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == 'EXPANSION_LANES' for target in node.targets)]
    if len(rows) != 1:
        return False
    try:
        lanes = ast.literal_eval(rows[0])
    except (ValueError, TypeError):
        return False
    if not isinstance(lanes, tuple) or any(not isinstance(lane, str) for lane in lanes):
        return False
    # The scaler connectors called by these modules are imported, so their
    # executable sources must remain the reviewed native ABI connections.
    # Changes in its called helpers are independently followed by the normal
    # import/caller walk; this check never exempts a changed executing callee.
    import hashlib
    # MaxAbs/Robust retain fixed native run/store entries, mmap/thread-local
    # owner metadata and native class dictionary descriptors. Their methods
    # are never called during this connection; future source changes still
    # invalidate the proof, including metadata-dependent global side effects.
    reviewed_bridges = {
        '_native_maxabs_bridge': 'ac2f029d69224f3b4491c692c9021e1b97a60f0365eb2c97e20ba8e57d43f84c',
        '_native_robust_bridge': '84d93b34a016b6c50edb1e0ba930b8cc14ffcf62be3aed420c28fed3057e5689',
    }
    for bridge_name, expected_bridge in reviewed_bridges.items():
        bridge = _parse('bindings/mojolearn/' + bridge_name + '.py')
        if bridge is None or hashlib.sha256(ast.dump(_strip_docstrings(bridge)).encode()).hexdigest() != expected_bridge:
            return False
    for lane in lanes:
        door_path = 'bindings/mojolearn/_expansion_' + lane + '.py'
        tree = _parse(door_path)
        if tree is None:
            return False
        tree = _strip_docstrings(tree)
        # These anchors are deliberately source-specific, not permission for
        # a call name. They bind the already-reviewed import setup (literal
        # containers/environment reads, decomp lifetime probe, array/thread
        # primitives and the scaler fixed ABI connections). A new installer or
        # changed import execution must retain broad selection until reviewed.
        # Re-reviewed 2026-10-24 (lane testfix-tools, over 9b39c40eb..cb1d47fcd):
        # the new import-time calls are the fixed native ABI connections
        # (_native_{family,linear_score,decomp,archive,trees,xcnn}_bridge.connect,
        # .tables, .register*) on each door's OWN public classes; none of those
        # bridges imports _classical_host or writes _FORMATS, and the doors still
        # define no classical_host_formats (checked below).
        reviewed_imports = {
            'linear': '5440a8c7f6d25b711aa1bab7cf6929f88d456fbd6f3d7003ca738650c1e24851',
            'cluster': '437572b775ae405257f77963b1ceea86c47af0751c13eff902a038687d18f4a7',
            'neighbors': 'a308bd2c623bf0a501642bed809364ce7103a56a53a079bf522121ed4cc43812',
            'decomp': 'c063cfbf4f67d1014336ff4f668dd51a4e5b8faa722e518bdf0052de3bea53e6',
            'prep': '9bb53e0b87af4556c42d4dfaab0e5620c954a013800dc9809cef127ac203e8a2',
            'sequence': 'e0bec9187e5784b4d1251bbbfee02214bc2ad92f8dde3d99647ad4b37a3a537f',
            'trees': '98abc10df4d103ede2e0a669d50a0d1d021fbcbda33cbf8f63ccc7acae47dce0',
            'cnn': '4ee391e4adb3b5bd736ba78738aef22ac495fba15c822fd29e2840b908615027',
            'ann': '4dca3783705105fcfd4ecf4207285df1e3498ba6007575de51cd0316e1dfda49',
            'metrics': '8684352d54041fd8679576e2f7eff77fedffd1bdb0d9e7891e6eb709a036c18c',
        }
        if _expansion_import_effects(tree) != reviewed_imports.get(lane):
            return False
        from import_metadata_effects import Source
        source = Source(_parse, lambda *args: False)
        if source.lookup(door_path, 'classical_host_formats') is not None:
            return False
        # Unknown providers, star imports and dynamic module writes require a
        # new proof. Class/instance methods do not execute when this getter
        # asks the already imported module for one fixed name.
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and any(alias.name == '*' for alias in node.names):
                return False
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name == 'classical_host_formats':
                    return False
                continue
            for part in ast.walk(node):
                if isinstance(part, ast.Name) and part.id in ('classical_host_formats', '__getattr__'):
                    return False
                if isinstance(part, ast.Call) and isinstance(part.func, ast.Name) and part.func.id in (
                        'exec', 'eval', 'globals', 'locals', 'setattr'):
                    return False
        getters = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '__getattr__']
        getter_binding = source.lookup(door_path, '__getattr__')
        if not getters:
            if getter_binding is not None:
                return False
            continue
        if len(getters) != 1 or getters[0].decorator_list or len(getters[0].args.args) != 1:
            return False
        getter = getters[0]
        if getter_binding != (door_path, getter) or source.lookup(door_path, 'AttributeError') is not None:
            return False
        first = getter.body[0]
        if not (isinstance(first, ast.If) and isinstance(first.test, ast.Compare)
                and isinstance(first.test.left, ast.Name) and first.test.left.id == getter.args.args[0].arg
                and len(first.test.ops) == 1 and isinstance(first.test.ops[0], ast.NotIn)
                and isinstance(first.test.comparators[0], ast.Name)
                and len(first.body) == 1 and isinstance(first.body[0], ast.Raise)):
            return False
        table_name = first.test.comparators[0].id
        if not source.registry_unchanged(door_path, table_name):
            return False
        tables = [node.value for node in tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == table_name for target in node.targets)]
        if len(tables) != 1:
            return False
        try:
            table = ast.literal_eval(tables[0])
        except (ValueError, TypeError):
            return False
        if not isinstance(table, (dict, tuple, list, set)) or 'classical_host_formats' in table:
            return False
        # The rejected-name arm must only construct the normal AttributeError,
        # with no hook-bearing formatting or helper invocation before raising.
        error = first.body[0].exc
        if not (isinstance(error, ast.Call) and isinstance(error.func, ast.Name)
                and error.func.id == 'AttributeError' and len(error.args) == 1 and not error.keywords):
            return False
        for part in ast.walk(error.args[0]):
            if isinstance(part, (ast.Call, ast.Attribute, ast.Subscript)):
                return False
            if isinstance(part, ast.Name) and part.id not in ('__name__', getter.args.args[0].arg):
                return False
    return True


def _native_metadata_factory(rel, call, function):
    """A connected native factory proved to wrap, without calling, its entry.

    PyInstanceMethod_New is the documented CPython lazy descriptor factory.
    Resolve the real export and inspect its body; a name or glue comment alone
    cannot exempt a Python callback or an altered native implementation.
    """
    if not isinstance(call, ast.Attribute) or not isinstance(call.value, ast.Name):
        return False
    assignments = [node.value for node in ast.walk(function) if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == call.value.id for t in node.targets)]
    if len(assignments) != 1:
        return False
    value = assignments[0]
    if not (isinstance(value, ast.Attribute) and value.attr == '_module'
            and isinstance(value.value, ast.Call) and isinstance(value.value.func, ast.Name)):
        return False
    from import_metadata_effects import Source
    source = Source(_parse, lambda *args: False)
    target = source.target(rel, value.value.func, function.body)
    if not target or target[0] != 'bindings/mojolearn/_native_host_owner.py' or getattr(target[1], 'name', None) != '_binding':
        return False
    src = 'bindings/_mojolearn_tokenizer_host.mojo'
    implementation = _binding_exports(src).get(call.attr)
    if implementation is None:
        return False
    graph = _MojoDefGraph()
    roots = graph.resolve(src, implementation)
    if len(roots) != 1:
        return False
    text = '\n'.join(line.split('#', 1)[0] for line in graph.text(next(iter(roots))).splitlines())
    # Deliberately prove this small complete recipe, not a list of approved
    # call names: an allowed local function variable could otherwise be
    # rebound to PyObject_Call and execute the supplied function. An altered
    # body stays wide until its effects have been reviewed here as well.
    recipe = f'''def {implementation}(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
        try:
            ref cpy = Python().cpython()
            var function = cpy.PyTuple_GetItem(args_ptr, 0)
            if not function:
                raise cpy.unsafe_get_error()
            var value = PythonObject(from_borrowed=function)
            var b = native_loaded_module("builtins")
            var types = native_loaded_module("types")
            if py_type(value) is not types.MethodType or py_type(value.__func__) is not types.BuiltinFunctionType:
                raise Error("native attribute descriptor requires a bound compiled entry")
            var make_descriptor = cpy.lib.get_function[PyObjectPtr]("PyInstanceMethod_New")
            var descriptor = make_descriptor(function)
            if not descriptor:
                raise cpy.unsafe_get_error()
            return descriptor
        except error:
            return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    '''
    if ' '.join(text.split()) != ' '.join(recipe.split()):
        return False
    # b3baa9840: the recipe reads builtins/types through native_loaded_module, which
    # reads the loaded-module registry and never runs __import__, a finder or a
    # loader. The name must resolve to that reviewed helper, not a local rebinding.
    owner = next(iter(roots))[1]
    return graph.resolve(owner, 'native_loaded_module') == {
        ('t', 'bindings/native_loaded_module_door.mojo', 'native_loaded_module')}


def _import_time_hits(node, affected, runs, run_methods, rel=None):
    """For a top-level statement that is not a def or class: what it RUNS at
    import that can run changed code, or None.

    Only a CALL runs code. Counted: a call of a name in `runs` (`f(...)`,
    `Cls(...)`), a call of an attribute in `run_methods` or of a `runs` name's
    attribute (`Cls.of(...)`), and an AFFECTED name handed to a call other than
    a pure builtin (the callee may call what it is given; `tuple(_FORMATS)`
    does not). Inside a compound statement (a module-level loop can call what
    it iterates) any affected name next to any non-builtin call counts. A
    plain load that stores or reads (`_ALIASES = (f, g)`, `_M._one = ...`)
    runs nothing. The `if __name__ == "__main__":` block does not run on
    import at all."""
    if _is_main_guard(node):
        return None
    hot_names = runs
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name) and sub.func.id in hot_names:
                return sub.func.id
            if isinstance(sub.func, ast.Attribute) and (
                    sub.func.attr in run_methods or sub.func.attr in hot_names
                    or isinstance(sub.func.value, ast.Name) and sub.func.value.id in hot_names):
                return sub.func.attr
            pure = isinstance(sub.func, ast.Name) and sub.func.id in PURE_CALL_BUILTINS
            if not pure:
                argument_hits = []
                for arg in list(sub.args) + [k.value for k in sub.keywords]:
                    for x in ast.walk(arg):
                        if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and x.id in affected:
                            argument_hits.append(x.id)
                if argument_hits:
                    if rel is not None and metadata_only_call(
                            rel, sub, affected, _parse, _native_metadata_factory, _metadata_registry_guard):
                        continue
                    return argument_hits[0]
    if isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.If, ast.With, ast.AsyncWith, ast.Try)):
        loads = {x.id for x in ast.walk(node) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)}
        calls = [c for c in ast.walk(node) if isinstance(c, ast.Call) and not (
            isinstance(c.func, ast.Name) and c.func.id in PURE_CALL_BUILTINS)]
        if loads & affected and calls:
            return sorted(loads & affected)[0]
    return None


#: Builtins that, handed a value at import, run none of its code: they build
#: or measure a container (`CLASSICAL_FORMATS = tuple(_FORMATS)`).
PURE_CALL_BUILTINS = PURE_DEFINITION_BUILTINS | frozenset(
    {"len", "sorted", "list", "dict", "set", "isinstance", "issubclass", "id", "type", "repr", "str"})


_HOOK_CLASSES = None


def _subclass_hook_classes():
    """Names of package classes whose DEFINITION runs code in their
    subclasses' definitions: they define `__init_subclass__` or take a
    metaclass. Today that is `_mode.py`'s estimator base alone, and its hook
    wraps the subclass's own methods, so a class is a hazard as a BASE only
    when it is one of these and is itself affected."""
    global _HOOK_CLASSES
    if _HOOK_CLASSES is None:
        out = set()
        for rel in _python_files():
            tree = _parse(rel)
            for node in ast.walk(tree) if tree else ():
                if isinstance(node, ast.ClassDef) and (
                        any(isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name in (
                            "__init_subclass__", "__set_name__") for m in node.body)
                        or any(k.arg == "metaclass" for k in node.keywords)):
                    out.add(node.name)
        _HOOK_CLASSES = out
    return _HOOK_CLASSES


def _uses_of(rel, exposing, names):
    """The set of `names` file `rel` takes FROM a module in `exposing`. Read
    by syntax: `from .E import N` (function-local imports too), `A.N` where
    `A` is bound to E by `import`/`from . import E as A`, and a string literal
    "N" in a file that imports E at all (`getattr(E, "N")`). A bare word does
    not count: `state.solve(...)` on some object and `for _door in ...`
    binding a variable of the same spelling are not uses of the module's
    `solve` or `_door`."""
    tree = _parse(rel)
    if tree is None:
        return set()
    found = set()
    listing = set(_python_files())
    aliases, imports_it = set(), False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            dotted = _import_dotted(rel, node)
            if dotted is None:
                continue
            from_exposing = bool(node.module) and bool(_module_paths(dotted, listing) & exposing)
            for alias in node.names:
                sub = _module_paths(".".join(p for p in (dotted, alias.name) if p), listing)
                if sub & exposing:
                    aliases.add(alias.asname or alias.name)
                    imports_it = True
                elif from_exposing:
                    imports_it = True
                    if alias.name in names:
                        found.add(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("mojolearn.") and \
                        _module_paths(alias.name[len("mojolearn."):], listing) & exposing:
                    aliases.add(alias.asname or alias.name)
                    imports_it = True
    # HUB PART LOAD (`_hub_part_table`): a door takes each listed name from the module its table maps it to.
    for _call, table in _hub_part_loads(rel):
        for name, dotted in table.items():
            if name in names and _module_paths(dotted, listing) & exposing:
                found.add(name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in names:
            base, dotted = node.value, []
            while isinstance(base, ast.Attribute):
                dotted.append(base.attr)
                base = base.value
            if isinstance(base, ast.Name) and (base.id in aliases
                                               or ".".join([base.id] + dotted[::-1]) in aliases):
                found.add(node.attr)
        elif imports_it and isinstance(node, ast.Constant) and node.value in names:
            found.add(node.value)
    return found


def _occurrence_keys_by(body):
    """`_py_row_key` plus occurrence number, as `_occurrence_keys`."""
    seen, out = {}, []
    for node in body:
        key = _py_row_key(node)
        seen[key] = seen.get(key, -1) + 1
        out.append(key + (seen[key],))
    return out


def _harness_segments(text):
    """`identity_break.py` as (lane -> its dumped definition) and the dumped
    list of every OTHER top-level statement.

    Positions are out by construction, and that is the point. The first
    spelling of this keyed a bare statement by its LINE NUMBER, so inserting
    one new lane renumbered every statement below it, every key changed, and a
    diff that touched no existing lane body answered "every lane". Measured
    2026-09-16 by lane/data-ordering-determinism: one additive hunk, true blast
    radius three lanes, selector said 212.

    Every `@lane(...)` name on a definition is recorded, not just the last, so
    a stacked registration cannot hide one."""
    tree = _strip_docstrings(ast.parse(text))
    lanes, others = {}, []
    for node in tree.body:
        decorators = getattr(node, "decorator_list", [])
        names = [dec.args[0].value for dec in decorators
                 if (isinstance(dec, ast.Call) and getattr(dec.func, "id", None) == "lane"
                     and dec.args and isinstance(dec.args[0], ast.Constant))]
        dump = ast.dump(node)
        if names and len(names) == len(decorators):
            for name in names:
                lanes[name] = dump
        elif names:
            # A LANE CARRYING A SECOND DECORATOR IS NOT A LANE BODY. The other
            # decorator RUNS at import and can touch anything: a fixture table,
            # a registry, another lane's defaults. Attacked 2026-09-16 with
            # `@mutate_everything` above `@lane("beta")`, which was admitted as
            # the one new lane. It goes to `others` now, so any change around
            # it answers every lane.
            others.append((getattr(node, "name", None), node, dump))
        else:
            others.append((getattr(node, "name", None), node, dump))
    return lanes, others


def _only_new_functions(old_others, new_others, old_lanes):
    """Is `new_others` `old_others` plus definitions that cannot touch what was
    already there.

    ADDITIVE IS NOT "THE DIFF HAS NO MINUS LINES". An added statement at module
    level can mutate a registry, shadow a name an existing lane resolves, or
    run a decorator. So the old statements must be present UNCHANGED and IN
    ORDER, and each addition must be an undecorated `def` whose name is new,
    whose defaults are constants (defaults are evaluated at definition time)
    and which no existing lane's code names. A class body executes when it is
    defined, so a class is not admitted."""
    old_dumps = [d for _, _, d in old_others]
    new_dumps = [d for _, _, d in new_others]
    kept = [d for d in new_dumps if d in old_dumps]
    if kept != old_dumps:
        return False
    seen = set()
    extra = []
    for name, node, dump in new_others:
        if dump in old_dumps and dump not in seen:
            seen.add(dump)
            continue
        extra.append((name, node))
    old_names = {n for n, _, _ in old_others if n}
    for name, node in extra:
        if not isinstance(node, ast.FunctionDef) or node.decorator_list or not name:
            return False
        if name in old_names or name in old_lanes:
            return False
        defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
        if any(not isinstance(d, ast.Constant) for d in defaults):
            return False
        if any(re.search(r"'%s'" % re.escape(name), dump) for dump in old_lanes.values()):
            return False
    return True


# ------------------------------------------------------- retired lanes
#: Why the last `retired_lane_subtraction` call answered as it did.
RETIRED_WHY = {}


def _per_name_declarer(node):
    """True for `def f(spec, *names, kw=None, ...)` whose body is one loop
    `for n in names:` that only refuses a repeat (`if n in T: raise ...`) and
    stores PARAMETERS under `n` (`T[n] = spec`, optionally under
    `if <param> is not None:`). Each name it is called with gets the same
    entries whatever the other names are, so removing one name from a call
    changes that name's entries and nothing else."""
    if not isinstance(node, ast.FunctionDef) or node.decorator_list or not node.args.vararg:
        return False
    names = node.args.vararg.arg
    params = {a.arg for a in node.args.args + node.args.kwonlyargs}
    body = _strip_docstrings(ast.Module(body=[node], type_ignores=[])).body[0].body
    if len(body) != 1 or not isinstance(body[0], ast.For) or body[0].orelse:
        return False
    loop = body[0]
    if not (isinstance(loop.iter, ast.Name) and loop.iter.id == names and isinstance(loop.target, ast.Name)):
        return False
    var = loop.target.id

    def store(stmt):
        return (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Subscript) and isinstance(stmt.targets[0].value, ast.Name)
                and isinstance(stmt.targets[0].slice, ast.Name) and stmt.targets[0].slice.id == var
                and isinstance(stmt.value, ast.Name) and stmt.value.id in params)

    for stmt in loop.body:
        if store(stmt):
            continue
        if isinstance(stmt, ast.If) and not stmt.orelse:
            t = stmt.test
            if (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id == var
                    and len(t.ops) == 1 and isinstance(t.ops[0], ast.In) and isinstance(t.comparators[0], ast.Name)
                    and len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Raise)):
                continue
            if (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id in params
                    and len(t.ops) == 1 and isinstance(t.ops[0], ast.IsNot)
                    and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value is None
                    and all(store(s) for s in stmt.body)):
                continue
        return False
    return True


def _pure_factory(node):
    """True for a def whose body (docstring aside) only defines undecorated
    nested functions and returns one of them: calling it runs nothing but
    making a closure."""
    if not isinstance(node, ast.FunctionDef) or node.decorator_list:
        return False
    if any(not _inert_to_evaluate(d, ()) for d in node.args.defaults + [d for d in node.args.kw_defaults if d]):
        return False
    body = _strip_docstrings(ast.Module(body=[node], type_ignores=[])).body[0].body
    if not body or not isinstance(body[-1], ast.Return) or not isinstance(body[-1].value, ast.Name):
        return False
    inner = set()
    for stmt in body[:-1]:
        if not isinstance(stmt, ast.FunctionDef) or stmt.decorator_list or not all(
                _inert_to_evaluate(d, ()) for d in stmt.args.defaults + [d for d in stmt.args.kw_defaults if d]):
            return False
        inner.add(stmt.name)
    return body[-1].value.id in inner


#: Builtins that build a value and touch nothing else.
_INERT_CALLS = PURE_DEFINITION_BUILTINS | {"slice", "range", "dict", "list", "set", "str", "int", "float", "bool"}


def _inert_to_evaluate(expr, factories):
    """True when evaluating `expr` can change nothing: no call except a pure
    builtin, a lambda (not run when made), or a call of a pure factory
    (`_pure_factory`) with arguments of the same kind."""
    lambdas = [sub for sub in ast.walk(expr) if isinstance(sub, ast.Lambda)]
    inside = {id(x) for lam in lambdas for x in ast.walk(lam.body)}
    for sub in ast.walk(expr):
        if id(sub) in inside:
            continue
        if isinstance(sub, (ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr)):
            return False
        if isinstance(sub, ast.Call):
            fname = getattr(sub.func, "id", None) if isinstance(sub.func, ast.Name) else None
            if fname not in _INERT_CALLS and fname not in factories:
                return False
    return True


def _keyed_entries(value):
    """[(key, value dump)] of a dict literal with string keys, or of a dict
    comprehension `{x: V for x in (<string constants>)}` (no condition), so the
    two spellings of one table compare equal; None for anything else."""
    if isinstance(value, ast.Dict):
        if not all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in value.keys):
            return None
        return [(k.value, ast.dump(v)) for k, v in zip(value.keys, value.values)]
    if isinstance(value, ast.DictComp) and len(value.generators) == 1:
        g = value.generators[0]
        if g.ifs or g.is_async or not isinstance(g.target, ast.Name) or not isinstance(value.key, ast.Name) \
                or value.key.id != g.target.id or _string_elts(g.iter) is None:
            return None
        if any(isinstance(n, ast.Name) and n.id == g.target.id for n in ast.walk(value.value)):
            return None
        return [(k, ast.dump(value.value)) for k in _string_elts(g.iter)]
    return None


def _entries_minus(old_value, new_value, retired):
    """True when the table `new_value` is `old_value` without entries keyed by
    retired lanes, in order, every removed value inert to evaluate."""
    a, b = _keyed_entries(old_value), _keyed_entries(new_value)
    if a is None or b is None or len({k for k, _ in a}) != len(a):
        return False
    if [e for e in a if e[0] not in retired] != b or len(a) == len(b):
        return False
    if isinstance(old_value, ast.Dict):
        removed = [v for k, v in zip(old_value.keys, old_value.values) if k.value in retired]
        return all(_calls_only_pure_builtins(v) for v in removed)
    return _calls_only_pure_builtins(old_value.value)


#: `_names_used`'s mark for a getattr-like call whose name is computed.
_COMPUTED = ("computed-name",)


def _names_used(trees, strings=True):
    """Every identifier, attribute name and string constant in `trees`. With
    `strings` False a string counts only as the name argument of
    `getattr`/`hasattr`/`setattr`/`delattr`: the module reads the harness by
    attribute, and its other strings are not lookups."""
    out = set()
    for tree in trees:
        for n in ast.walk(tree):
            if isinstance(n, ast.Name):
                out.add(n.id)
            elif isinstance(n, ast.Attribute):
                out.add(n.attr)
            elif strings and isinstance(n, ast.Constant) and isinstance(n.value, str):
                out.add(n.value)
            elif not strings and isinstance(n, ast.Call) and getattr(n.func, "id", None) in (
                    "getattr", "hasattr", "setattr", "delattr") and len(n.args) >= 2:
                arg = n.args[1]
                out.add(arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else _COMPUTED)
    return out


def retired_lanes(ref):
    """The lanes registered by decorator in the harness at `ref` and in no
    registry now: RETIRED. A table entry or list member naming one can only
    concern that lane, which no column records any more; `registry_lanes`
    and `_changed_row_lanes` let such a removal select nothing. Empty
    without a ref or a readable old harness."""
    old = _git_show(ref, HARNESS) if ref else None
    if old is None:
        return frozenset()
    try:
        old_lanes, _ = _harness_segments(old)
    except SyntaxError:
        return frozenset()
    return frozenset(set(old_lanes) - set(all_lanes()))


def retired_lane_subtraction(old, new, path=HARNESS):
    """The surviving lanes a harness diff selects when it only RETIRES lanes
    (and edits lane bodies), or None.

    RETIRING A LANE MOVES NO OTHER LANE (lane release-auto-reuse-2, 2026-10-31).
    The par-* lanes were removed from tools/identity_break.py with their
    helpers and their entries in the shared tables, and the call graph read
    `LANE_REVISIONS` (shared by the recorder) as changed: every lane. A lane
    runs the same code in a process that registers fewer lanes; every
    incremental record (`LANES=`, `SHARD=`, `ONLY_CHANGED`) rests on that, and
    cross-vendor admission checks it. Accepted only when the new harness is
    the old one with, in order, nothing but:
      * lane bodies of retired lanes (registered at the old revision, gone now)
        removed, and lane bodies of surviving lanes edited (selected);
      * a call of a per-name declarer (`_per_name_declarer`) with some retired
        names dropped, or removed when every name it declares is retired and
        its other arguments are inert to evaluate (`_inert_to_evaluate`);
      * a table `NAME = {...}` keyed by lane name with the retired lanes'
        entries removed (`_entries_minus`; a dict comprehension over a literal
        tuple of names reads as the table it builds), or a list of lane names
        that lost retired names;
      * a definition (def, or `NAME = <inert value>`) removed that nothing in
        the new harness, its lane fragments or its runtime imports names.
    Everything else returns None and the call-graph rule decides."""
    key = f"{path}"
    RETIRED_WHY.pop(key, None)
    try:
        old_lanes, old_others = _harness_segments(old)
        new_lanes, new_others = _harness_segments(new)
        old_model = _HarnessModel(old)
    except SyntaxError:
        RETIRED_WHY[key] = "a side does not parse"
        return None
    retired = set(old_lanes) - set(new_lanes)
    if not retired or set(new_lanes) - set(old_lanes):
        RETIRED_WHY[key] = "no lane retired, or a lane added"
        return None
    declarers = {n.name for n in old_model.stmts if _per_name_declarer(n)}
    factories = {n.name for n in old_model.stmts if _pure_factory(n)}
    # The new harness and its lane fragments (exec'd into its globals) name a
    # helper by identifier or by string (`_HarnessModel.refs`); a runtime
    # import reads the harness module by attribute and its SOURCE by AST
    # (lane_applicability's `RAISING_COMPARE` matches call names in lane
    # bodies, which no surviving code makes to a removed name), so for it only
    # identifiers and the name argument of getattr-like calls count; a
    # computed one (_COMPUTED) refuses every removal.
    corpus, imports = [ast.parse(new)], []
    for rel in sorted(os.path.join("tools", "identity_lanes", f)
                      for f in os.listdir(os.path.join(ROOT, "tools", "identity_lanes")) if f.endswith(".py")) \
            + list(HARNESS_RUNTIME_IMPORTS):
        tree = _parse(rel)
        if tree is None:
            RETIRED_WHY[key] = f"{rel} does not parse"
            return None
        (imports if rel in HARNESS_RUNTIME_IMPORTS else corpus).append(tree)
    used = _names_used(corpus) | _names_used(imports, strings=False)
    if _COMPUTED in used:
        RETIRED_WHY[key] = "a runtime import reads a harness attribute by a computed name"
        return None
    selected = {n for n in set(old_lanes) & set(new_lanes) if old_lanes[n] != new_lanes[n]}

    def decl_call(node):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) \
                and isinstance(node.value.func, ast.Name) and node.value.func.id in declarers:
            return node.value
        return None

    def lane_args(call):
        out = []
        for a in call.args[1:]:
            if not (isinstance(a, ast.Constant) and isinstance(a.value, str)):
                return None
            out.append(a.value)
        return out

    def shrunk(o, n):
        """True when `n` is `o` with retired lanes taken out."""
        co, cn = decl_call(o), decl_call(n)
        if co is not None and cn is not None:
            lo, ln = lane_args(co), lane_args(cn)
            return (lo is not None and ln is not None and co.func.id == cn.func.id and co.args[:1] and cn.args[:1]
                    and ast.dump(co.args[0]) == ast.dump(cn.args[0])
                    and [ast.dump(k) for k in co.keywords] == [ast.dump(k) for k in cn.keywords]
                    and [x for x in lo if x not in retired] == ln and len(ln) < len(lo))
        if isinstance(o, ast.Assign) and isinstance(n, ast.Assign) and len(o.targets) == 1 \
                and ast.dump(o.targets[0]) == ast.dump(n.targets[0]) and isinstance(o.targets[0], ast.Name):
            if _entries_minus(o.value, n.value, retired):
                return True
            members = _membership_delta(o.value, n.value)
            return members is not None and not members[0] and members[1] and set(members[1]) <= retired
        return False

    def deletable(o):
        call = decl_call(o)
        if call is not None:
            names = lane_args(call)
            return (names is not None and names and set(names) <= retired
                    and all(_inert_to_evaluate(a, factories) for a in call.args[:1])
                    and all(_inert_to_evaluate(k.value, factories) for k in call.keywords))
        bound = set(_stmt_names(o))
        if not bound or bound & used:
            return False
        if isinstance(o, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return not o.decorator_list and all(_inert_to_evaluate(d, ()) for d in
                                                o.args.defaults + [d for d in o.args.kw_defaults if d])
        if isinstance(o, ast.Assign):
            return all(isinstance(t, ast.Name) for t in o.targets) and _inert_to_evaluate(o.value, ())
        return False

    j = 0
    for _name, o, od in old_others:
        if j < len(new_others) and new_others[j][2] == od:
            j += 1
            continue
        if j < len(new_others) and shrunk(o, new_others[j][1]):
            j += 1
            continue
        if deletable(o):
            continue
        RETIRED_WHY[key] = (f"a statement at old line {getattr(o, 'lineno', '?')} changed other than by "
                            "retiring a lane: " + ast.unparse(o)[:100].replace("\n", " "))
        return None
    if j != len(new_others):
        RETIRED_WHY[key] = f"a statement was added at line {getattr(new_others[j][1], 'lineno', '?')}"
        return None
    RETIRED_WHY[key] = (f"{len(retired)} lane(s) retired ({', '.join(sorted(retired)[:4])}"
                        f"{', ...' if len(retired) > 4 else ''}) and their declarations, table entries and "
                        f"helpers removed; {len(selected)} surviving lane body(ies) edited")
    return sorted(selected)


def harness_lanes(ref, path=HARNESS):
    """The lanes a diff of `tools/identity_break.py` can reach, or None when
    it can reach all of them.

    A lane commit usually edits ONE lane body in this file, or adds one. Both
    are narrowed here, and everything else returns None, which the caller reads
    as every lane: a helper, a fixture, a constant or one of the registration
    loops that build the kde, knn, radius, gp and gmm lanes can reach any
    lane at all."""
    key = f"{ref}:{path}"
    old = _git_show(ref, path)
    if old is None:
        HARNESS_WHY[key] = "no copy of the harness at " + str(ref)
        return None
    try:
        new = _read(path)
        old_lanes, old_others = _harness_segments(old)
        new_lanes, new_others = _harness_segments(new)
    except (OSError, SyntaxError):
        HARNESS_WHY[key] = "the harness could not be read or parsed"
        return None
    prose = set()
    if [d for _, _, d in old_others] != [d for _, _, d in new_others] \
            and not _only_new_functions(old_others, new_others, old_lanes):
        prose = _lane_keyed_prose(old_others, new_others, set(old_lanes) | set(new_lanes))
        if prose is None:
            retired = retired_lane_subtraction(old, new, path)
            if retired is not None:
                HARNESS_WHY[key] = RETIRED_WHY.get(path, "lanes retired")
                # a lane that runs an edited surviving lane moves with it (`with_lane_runners`)
                return sorted(with_lane_runners(retired))
            # A shared statement moved. Before answering every lane, ask the
            # call graph WHICH lanes reach what moved (2026-09-22).
            lanes, why = harness_closure_lanes(old, new, path)
            HARNESS_WHY[key] = why
            if lanes is None or lanes == EVERY_LANE:
                return lanes
            # a lane that runs a selected lane (`LANES["kde"]`) moves with it (`with_lane_runners`)
            return sorted(with_lane_runners(lanes))
    HARNESS_WHY[key] = "lane bodies, additions and lane-keyed prose only"
    # a lane that runs an edited lane (`LANES["kde"]`) moves with it (`with_lane_runners`)
    return sorted(with_lane_runners(prose | {n for n in set(old_lanes) | set(new_lanes)
                                             if old_lanes.get(n) != new_lanes.get(n)}))


def _lane_keyed_prose(old_others, new_others, lane_names):
    """The lanes named by the keys of a LANE-KEYED TABLE OF PROSE whose
    entries were added or reworded, or None when any other shared statement
    moved.

    `NON_SIZE_REVISIONS = {"par-arima": "why ...", ...}` records, per lane,
    why a lane's revision changed. Rewording the "par-arima" sentence is a
    change to a module-level statement, which `harness_lanes` must read as
    every lane; on 2026-09-21 it was one of the two edits that sent the 0.8.12
    release to all 273. The narrowing is allowed only when ALL of these hold:
    the statements line up one to one by name and order; every one that
    differs is a plain `NAME = {...}` dict literal; the change is additions or
    changed values under unchanged keys (`_container_delta`); every added or
    changed key is a string constant naming a lane; and every added or changed
    VALUE is a string constant. A string cannot compute anything, so the most
    it can move is that lane's own record; the lanes its keys name are
    selected."""
    if [n for n, _, _ in old_others] != [n for n, _, _ in new_others] or len(old_others) != len(new_others):
        return None
    out = set()
    for (name, old, od), (_, new, nd) in zip(old_others, new_others):
        if od == nd:
            continue
        if not (isinstance(old, ast.Assign) and isinstance(new, ast.Assign) and len(new.targets) == 1
                and isinstance(new.targets[0], ast.Name) and ast.dump(old.targets[0]) == ast.dump(new.targets[0])
                and isinstance(old.value, ast.Dict) and isinstance(new.value, ast.Dict)):
            return None
        delta = _container_delta(old.value, new.value)
        if delta is None:
            return None
        added, changed = delta
        for dumped_key, value in added + changed:
            key = _key_node(old, new, dumped_key)
            if not (isinstance(key, ast.Constant) and key.value in lane_names):
                return None
            if not (isinstance(value, ast.Constant) and isinstance(value.value, str)):
                return None
            out.add(key.value)
    return out


# ------------------------------------------------ the harness, by call graph
#: THE COLUMN RECORDER'S ENTRY POINTS. `run` records a column in one process,
#: `run_jobs` in several, `merge` joins parts into the column a release keeps.
#: Everything these reach is shared by every lane, and a change to it selects
#: every lane. `main` is the CLI that dispatches to them and to `diff`; a
#: change to `main` itself selects every lane, while code reached ONLY through
#: `main` (the `--diff` comparison) records nothing and selects no lane.
HARNESS_DRIVERS = ("run", "run_jobs", "merge")
HARNESS_CLI = "main"

#: Container methods that change a module-level object in place. A top-level
#: function that calls one of these on a module-level name, assigns into one,
#: or declares `global`, is a MUTATOR: calling it can change what any lane
#: reads, so it is treated as shared by every lane.
_MUTATING_METHODS = frozenset({"append", "extend", "update", "setdefault", "add", "insert", "pop",
                               "popitem", "clear", "remove", "discard", "__setitem__", "sort",
                               "reverse"})

#: Why the last `harness_lanes` call answered as it did, keyed by
#: "<ref>:<path>", so `select` can print the reason next to the answer.
HARNESS_WHY = {}


def _stmt_names(node):
    """The module-level names one top-level statement binds. `_` is not a
    name: every decorated lane is `def _(...)`, and `_` is the throwaway
    variable in every loop, so it would join every lane to every other."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return (node.name,) if node.name != "_" else ()
    targets = []
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        targets = [node.target]
    names = []
    for t in targets:
        for n in ast.walk(t):
            if isinstance(n, ast.Name):
                names.append(n.id)
            elif not isinstance(n, (ast.Tuple, ast.List, ast.Load, ast.Store)):
                return ()          # a subscript or attribute target mutates, it does not bind
    return tuple(sorted(set(names) - {"_"}))


def _lane_decorators(node):
    """The lane names a def's decorators register, or None when any decorator
    is something other than `lane("<const>")` or `floor(...)`."""
    names = []
    for dec in getattr(node, "decorator_list", []):
        if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Name):
            return None
        if dec.func.id == "lane" and len(dec.args) == 1 and isinstance(dec.args[0], ast.Constant) \
                and isinstance(dec.args[0].value, str) and not dec.keywords:
            names.append(dec.args[0].value)
        elif dec.func.id != "floor":
            return None
    return names


def _decl_lanes(node, known):
    """(declarer name, keyed lanes) for a top-level lane-keyed DECLARATION, or
    None. Two shapes: `_x_decl(spec, "lane-a", "lane-b")` (the probe tables)
    and `lane("name")(factory(...))` (a lane registered by call). A lane name
    is a string constant that is a registered lane; `known` is that set."""
    if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
        return None
    call = node.value
    if isinstance(call.func, ast.Name) and call.func.id.endswith("_decl"):
        if any(isinstance(a, ast.Starred) for a in call.args) or call.keywords:
            return None
        lanes = [a.value for a in call.args
                 if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value in known]
        return (call.func.id, lanes) if lanes else None
    inner = call.func
    if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id == "lane" \
            and len(inner.args) == 1 and isinstance(inner.args[0], ast.Constant) \
            and isinstance(inner.args[0].value, str) and not inner.keywords:
        return ("lane", [inner.args[0].value])
    return None


def _registers_lanes_opaquely(node):
    """A loop or block that calls `lane(<not a constant>)`: it registers lanes
    whose names cannot be read from the text."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return False
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "lane" \
                and not (len(n.args) == 1 and isinstance(n.args[0], ast.Constant)):
            return True
    return False


def _target_base(t):
    """The module-level NAME an assignment target writes into, through any
    chain of subscripts and attributes (`X[k].y = v` writes into X), or None
    for a bare name (a local binding) and anything else."""
    if not isinstance(t, (ast.Subscript, ast.Attribute)):
        return None
    while isinstance(t, (ast.Subscript, ast.Attribute)):
        t = t.value
    return t.id if isinstance(t, ast.Name) else None


def _is_main_guard(node):
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__")


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _scope_stores(body):
    """Names a function body binds, without descending into nested scopes
    (a nested def or class binds its own NAME here, nothing else)."""
    out, todo = set(), list(body)
    while todo:
        n = todo.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
            todo.extend(getattr(n, "decorator_list", []))
            continue
        if isinstance(n, (ast.Lambda,) + _COMPREHENSIONS):
            continue
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            out.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in n.names}
        todo.extend(ast.iter_child_nodes(n))
    return out


def _scope_globals(body):
    out, todo = set(), list(body)
    while todo:
        n = todo.pop()
        if isinstance(n, _SCOPES + (ast.ClassDef,)):
            continue
        if isinstance(n, (ast.Global, ast.Nonlocal)):
            out |= set(n.names)
        todo.extend(ast.iter_child_nodes(n))
    return out


def _module_refs(node, top):
    """Module-level names `node` reads, with function scoping (see
    `_HarnessModel.refs`)."""
    out = set()

    def visit(n, local):
        if isinstance(n, _SCOPES):
            for d in getattr(n, "decorator_list", []):
                visit(d, local)
            for d in list(n.args.defaults) + [x for x in n.args.kw_defaults if x is not None]:
                visit(d, local)
            params = {a.arg for a in n.args.args + n.args.posonlyargs + n.args.kwonlyargs}
            params |= {a.arg for a in (n.args.vararg, n.args.kwarg) if a is not None}
            body = n.body if isinstance(n.body, list) else [n.body]
            glob = _scope_globals(body)
            out.update(glob & top)
            inner = (local | params | _scope_stores(body)) - glob
            for b in body:
                visit(b, inner)
            return
        if isinstance(n, _COMPREHENSIONS):
            gens = n.generators
            visit(gens[0].iter, local)
            inner = set(local)
            for g in gens:
                inner |= {x.id for x in ast.walk(g.target) if isinstance(x, ast.Name)}
            for k2, g in enumerate(gens):
                if k2:
                    visit(g.iter, inner)
                for cond in g.ifs:
                    visit(cond, inner)
            for part in ((n.key, n.value) if isinstance(n, ast.DictComp) else (n.elt,)):
                visit(part, inner)
            return
        if isinstance(n, ast.Name):
            if n.id in top and n.id not in local:
                out.add(n.id)
            return
        if isinstance(n, ast.Constant):
            if isinstance(n.value, str) and n.value in top and n.value.startswith("_") \
                    and len(n.value) >= 4 and not n.value.startswith("__"):
                out.add(n.value)
            return
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) \
                and n.func.id in ("getattr", "hasattr", "setattr", "delattr") and len(n.args) >= 2 \
                and isinstance(n.args[1], ast.Constant) and n.args[1].value in top:
            out.add(n.args[1].value)
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Call) \
                and isinstance(n.value.func, ast.Name) and n.value.func.id in ("globals", "vars") \
                and isinstance(n.slice, ast.Constant) and n.slice.value in top:
            out.add(n.slice.value)
        if isinstance(n, (ast.Global, ast.Nonlocal)):
            out.update(set(n.names) & top)
        for child in ast.iter_child_nodes(n):
            visit(child, local)

    visit(node, set())
    return out


def _cli_without_diff(model, name):
    """`main` with every `if args.diff...:` block and every `--diff`-only
    argument removed, dumped, or None when there is no single `main`. Two
    revisions equal under this differ only in the comparison code."""
    import copy
    ks = model.defs.get(name, [])
    if len(ks) != 1:
        return None
    node = copy.deepcopy(model.stmts[ks[0]])

    def diff_only(stmt):
        if isinstance(stmt, ast.If):
            return any(isinstance(n, ast.Attribute) and n.attr in ("diff", "require_columns", "owed_json")
                       for n in ast.walk(stmt.test))
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) \
                and getattr(stmt.value.func, "attr", None) == "add_argument":
            flags = [a.value for a in stmt.value.args if isinstance(a, ast.Constant)]
            return bool(flags) and all(f in ("--diff", "--require-columns", "--owed-json") for f in flags)
        return False

    for n in ast.walk(node):
        for field in ("body", "orelse"):
            body = getattr(n, field, None)
            if isinstance(body, list) and body and isinstance(body[0], ast.stmt):
                kept = [b for b in body if not diff_only(b)]
                setattr(n, field, kept or [ast.Pass()])
    return ast.dump(node)


class _HarnessModel:
    """One revision of the harness as a graph of top-level statements.

    Every statement is one of: a LANE DEF (`@lane(...)` def), a DECLARATION
    keyed by lane names (`_batch_decl(..., "kmeans")`, `lane("x")(f(...))`), an
    OPAQUE REGISTRATION (a loop registering lanes by computed name), a NAMED
    definition (def, class, assignment), an import, or other IMPORT-TIME CODE.
    `refs` of a statement are the module-level names it mentions, as a Name or
    as a string constant equal to one (so `getattr(mod, "x")` counts)."""

    def __init__(self, text, known_lanes=(), runtime_roots=None):
        self.tree = _strip_docstrings(ast.parse(text))
        self.stmts = list(self.tree.body)
        self.defs = {}
        for k, node in enumerate(self.stmts):
            for name in _stmt_names(node):
                self.defs.setdefault(name, []).append(k)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    self.defs.setdefault((a.asname or a.name).split(".")[0], []).append(k)
        self.top = set(self.defs)
        self.static_lanes = {}
        for k, node in enumerate(self.stmts):
            names = _lane_decorators(node) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else None
            if names:
                for n in names:
                    self.static_lanes.setdefault(n, []).append(k)
        self.known = set(known_lanes) | set(self.static_lanes)
        self.kind, self.decl = {}, {}
        for k, node in enumerate(self.stmts):
            if k in {i for v in self.static_lanes.values() for i in v}:
                self.kind[k] = "lanedef"
            elif _decl_lanes(node, self.known):
                self.kind[k] = "decl"
                self.decl[k] = _decl_lanes(node, self.known)
            elif _registers_lanes_opaquely(node):
                self.kind[k] = "loop"
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                self.kind[k] = "import"
            elif _stmt_names(node):
                self.kind[k] = "named"
            elif _is_main_guard(node):
                self.kind[k] = "guard"
            else:
                self.kind[k] = "exec"
        self._refs = {}
        self.runtime_roots = runtime_roots

    def refs(self, k):
        """Module-level names statement k mentions, honouring Python's
        scoping: a name a function binds (a parameter, an assignment, a loop
        or `with` target) is LOCAL in that whole function and is not a
        reference to the module-level name it shadows. `_radius_for` binds a
        local `diff`, and reading that as the CLI's `diff` joined every radius
        lane to the comparison code. A STRING counts as a name where Python
        looks names up by string (`getattr(m, "x")`, `globals()["x"]`), and
        anywhere when it is a private helper's name (`"_x..."`), the shape a
        dispatch table keyed by function name takes."""
        if k not in self._refs:
            self._refs[k] = _module_refs(self.stmts[k], self.top)
        return self._refs[k]

    def closure(self, names):
        seen, todo = set(), [n for n in names if n in self.top]
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            for k in self.defs.get(n, ()):
                todo.extend(r for r in self.refs(k) if r not in seen)
        return seen

    def mutators(self):
        """Top-level defs and classes that change module-level state when called."""
        out = set()
        # A name bound only by an import is a module (`np`), not module-level
        # state: `np.add(a, b, out=a)` is a ufunc call, not `set.add`. Reading
        # it as a mutation made the eigh lane's fixture helper a driver root
        # and selected every lane (2026-10-13).
        imported = {n for n, ks in self.defs.items()
                    if all(isinstance(self.stmts[i], (ast.Import, ast.ImportFrom)) for i in ks)}
        for k, node in enumerate(self.stmts):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for n in ast.walk(node):
                hit = False
                if isinstance(n, ast.Global):
                    hit = True
                elif isinstance(n, (ast.Assign, ast.AugAssign, ast.Delete)):
                    targets = n.targets if isinstance(n, (ast.Assign, ast.Delete)) else [n.target]
                    for t in targets:
                        base = _target_base(t)
                        if base is not None and base in self.top:
                            hit = True
                elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                        and n.func.attr in _MUTATING_METHODS and isinstance(n.func.value, ast.Name) \
                        and n.func.value.id in self.top and n.func.value.id not in imported:
                    hit = True
                if hit:
                    out.add(node.name)
                    break
        return out

    def driver_roots(self, extra=()):
        roots = set(HARNESS_DRIVERS) | set(extra) | self.mutators()
        for k, node in enumerate(self.stmts):
            kind = self.kind[k]
            if kind in ("exec", "import"):
                roots |= self.refs(k)
            elif kind == "decl":
                roots.add(self.decl[k][0])
            elif kind in ("lanedef", "named") and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for dec in node.decorator_list:
                    roots |= {n.id for n in ast.walk(dec) if isinstance(n, ast.Name) and n.id in self.top}
                if isinstance(node, ast.ClassDef):
                    for item in node.body:
                        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            roots |= {n.id for n in ast.walk(item) if isinstance(n, ast.Name) and n.id in self.top}
                    for b in node.bases + [kw.value for kw in node.keywords]:
                        roots |= {n.id for n in ast.walk(b) if isinstance(n, ast.Name) and n.id in self.top}
        return roots & self.top

    def lane_roots(self):
        """lane -> set of statement indices that define or declare it, and the
        set of loop statements whose lanes could not be placed."""
        roots = {n: set(ks) for n, ks in self.static_lanes.items()}
        for k, (_, lanes) in self.decl.items():
            for n in lanes:
                roots.setdefault(n, set()).add(k)
        loops = [k for k, kind in self.kind.items() if kind == "loop"]
        opaque = set(loops)
        if self.runtime_roots is not None and loops:
            # A lane registered by a loop: its function's code sits in some
            # top-level statement (a factory def, or the loop itself). Placed
            # when that statement is the loop, or a def the loop reaches.
            placed = set()
            for k in loops:
                reach = self.closure(self.refs(k))
                for lane_name, where in self.runtime_roots.items():
                    if lane_name in self.static_lanes:
                        continue
                    if where == k or (where is not None and set(_stmt_names(self.stmts[where])) & reach):
                        roots.setdefault(lane_name, set()).update({k} | ({where} if where is not None else set()))
                        placed.add(lane_name)
            unplaced = [n for n in self.runtime_roots if n not in roots and n not in placed]
            if not unplaced:
                opaque = set()
        return roots, opaque


def _runtime_lane_roots(model, path):
    """lane -> index of the top-level statement holding its function's code,
    from the IMPORTED harness, or None when the file on disk is not the text
    being analysed or a lane has no code object to place."""
    if path != HARNESS:
        return None
    try:
        ib = identity_break()
        lanes = dict(ib.LANES)
    except Exception:
        return None
    spans = []
    for k, node in enumerate(model.stmts):
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        spans.append((start, node.end_lineno, k))
    out = {}
    fragment_lanes = {n for lanes_ in getattr(ib, "LANE_FRAGMENTS", {}).values() for n in lanes_}
    for name, fn in lanes.items():
        if name in fragment_lanes:
            continue  # its code is in tools/identity_lanes/, not in this text (`_fragment_refs`)
        code = getattr(fn, "__code__", None)
        if code is None:
            return None
        line = code.co_firstlineno
        hits = [k for a, b, k in spans if a <= line <= b]
        out[name] = hits[0] if len(hits) == 1 else None
        if out[name] is None:
            return None
    return out


def _runtime_import_roots(model):
    """Harness names the files the harness imports while it records a column
    (HARNESS_RUNTIME_IMPORTS) read off the module object it hands them."""
    out = set()
    for rel in HARNESS_RUNTIME_IMPORTS:
        tree = _parse(rel)
        for n in ast.walk(tree or ast.Module(body=[], type_ignores=[])):
            if isinstance(n, ast.Attribute) and n.attr in model.top:
                out.add(n.attr)
    return out


# ------------------------------------------------ the classical host gate
#: THE CLASSICAL HOST GATE (2026-09-28). tools/classical_host_gate.py is a
#: table of per-lane entries (`LANES`, `PROBE_NAMES`, `LANE_PROBE_ROWS`,
#: `LOCAL_FITS`, `KIND_PROBES`) beside the machinery that runs them, and the
#: digest it prints for a lane is that lane's `infer` cell. The lane-selector
#: rewrite of 2026-09-27 left it NOT ATTRIBUTABLE: nothing a lane reaches
#: imports it, and the manifest's `gate=` strings name it, so it was neither
#: in a lane's map nor unreachable, and lane/algos-ann-b (one new entry,
#: `ivf-filter`, and its probe helper) was refused by name. Now its diff is
#: read entry by entry, the way `registry_lanes` reads host_surface.py:
#:   * a lane-keyed entry that was added, removed or edited selects that lane;
#:   * any other top-level definition that changed selects the lanes whose
#:     entries reach it through the module's own names (the helper a probe
#:     calls, the extras table an entry carries), in this file and in every
#:     gate fragment (tools/classical_host_lanes/<id>.py runs in a copy of
#:     this module's namespace, so its probes may call these helpers);
#:   * a change that reaches the gate's machinery (`main` and what it runs)
#:     moves every lane the gate checks, and selects exactly those: the keys
#:     of its LANES, fragments included, never the whole registry;
#:   * a change it cannot read (an entry for no registered lane, a key it
#:     cannot evaluate) is refused by name (`GATE_WHY`).
CLASSICAL_GATE = os.path.join("tools", "classical_host_gate.py")

#: The gate's tables keyed BY LANE: an entry is about its key's lane alone.
GATE_LANE_TABLES = ("LANES", "PROBE_NAMES", "LANE_PROBE_ROWS", "LOCAL_FITS")

#: The gate's tuples OF LANES: a membership change is about the lanes that moved.
GATE_LANE_TUPLES = ("KIND_PROBES",)

#: The gate's entry points: what runs whenever the gate runs, for every lane.
GATE_ROOTS = ("main",)

#: `f"{ref}:{path}"` -> why `gate_lanes` could not place the change.
GATE_WHY = {}

#: AST nodes a gate key expression may contain to be evaluated here: literals,
#: names of literal module constants, f-strings, `+`, and comprehensions.
_GATE_EVAL_NODES = (ast.Expression, ast.Constant, ast.Name, ast.Load, ast.Store, ast.Tuple,
                    ast.List, ast.Set, ast.JoinedStr, ast.FormattedValue, ast.BinOp, ast.Add,
                    ast.ListComp, ast.comprehension, ast.Call)
_GATE_EVAL_CALLS = {"tuple": tuple, "list": list, "sorted": sorted}


def _gate_eval(node, consts):
    """The value of a small literal expression, or raise ValueError. Only
    `_GATE_EVAL_NODES` are admitted and the only calls are `_GATE_EVAL_CALLS`
    on a bare name, so nothing in the repository runs."""
    expr = ast.Expression(body=node)
    for sub in ast.walk(expr):
        if not isinstance(sub, _GATE_EVAL_NODES):
            raise ValueError(f"cannot evaluate {type(sub).__name__}")
        if isinstance(sub, ast.Call) and not (isinstance(sub.func, ast.Name)
                                              and sub.func.id in _GATE_EVAL_CALLS and not sub.keywords):
            raise ValueError("a call that is not tuple/list/sorted")
    ast.fix_missing_locations(expr)
    return eval(compile(expr, "<gate key>", "eval"),  # noqa: S307 (whitelisted nodes above)
                {"__builtins__": {}, **_GATE_EVAL_CALLS}, dict(consts))


def _gate_consts(tree):
    """Module-level `NAME = <literal expression>` values (`_KMEANS_LANES`,
    `KIND_PROBES`), later bindings winning, as far as they evaluate."""
    consts = {}
    for node in tree.body if tree else ():
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = _gate_eval(node.value, consts)
            except Exception:                                   # noqa: BLE001
                consts.pop(node.targets[0].id, None)
    return consts


def _gate_spread_keys(node, consts):
    """The keys a `**spread` or a computed key contributes, as strings."""
    if isinstance(node, ast.Dict):
        out = []
        for k, v in zip(node.keys, node.values):
            out += _gate_spread_keys(v, consts) if k is None else [_gate_eval(k, consts)]
        return [str(k) for k in out]
    if isinstance(node, ast.DictComp):
        return [str(k) for k in _gate_eval(ast.ListComp(elt=node.key, generators=node.generators), consts)]
    raise ValueError(f"a {type(node).__name__} spread")


def _gate_units(tree):
    """{unit key: (node, kind, table)} for one revision of the gate or a gate
    fragment. A dict literal bound at top level is split into its ENTRIES
    (`("entry", (table, occurrence), key)`) and its spreads; every other
    top-level statement is one unit keyed like `_occurrence_keys`."""
    units, seen = {}, {}
    for node in tree.body if tree else ():
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Dict):
            name = node.targets[0].id
            seen[("table", name)] = seen.get(("table", name), -1) + 1
            table = (name, seen[("table", name)])
            units[("table", table)] = (node, "table", name)
            spread_seen = {}
            for k, v in zip(node.value.keys, node.value.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    units[("entry", table, k.value)] = (v, "entry", name)
                else:
                    carrier = ast.Dict(keys=[k], values=[v]) if k is not None else v
                    d = ast.dump(carrier)
                    spread_seen[d] = spread_seen.get(d, -1) + 1
                    units[("spread", table, d, spread_seen[d])] = (carrier, "spread", name)
            continue
        key = _stmt_key(node)
        seen[key] = seen.get(key, -1) + 1
        units[key + (seen[key],)] = (node, "stmt", None)
    return units


def _gate_unit_dump(unit):
    node, kind, _ = unit
    if kind == "table":
        return "table"         # its entries are units of their own
    return ast.dump(node)


def _gate_bound(node):
    """The module names one top-level statement binds or mutates in place."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {(a.asname or a.name).split(".")[0] for a in node.names}
    out = {t.id for t in ast.walk(node) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)
           and not _inside_function(node, t)}
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) \
            and isinstance(node.value.func, ast.Attribute) and isinstance(node.value.func.value, ast.Name):
        out.add(node.value.func.value.id)           # `TABLE.update(...)` mutates TABLE
    return out


def _inside_function(stmt, target):
    for sub in ast.walk(stmt):
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ListComp,
                            ast.DictComp, ast.SetComp, ast.GeneratorExp)) and sub is not stmt:
            if any(x is target for x in ast.walk(sub)):
                return True
    return False


def _gate_refs(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def gate_lane_set(ref=None, path=CLASSICAL_GATE):
    """Every lane name the gate checks: the keys of its LANES (spreads
    evaluated), at `ref` too when given, and of every gate fragment's LANES."""
    out = set()
    texts = [_read(path)] + ([_git_show(ref, path)] if ref else [])
    for text in texts:
        if not text:
            continue
        tree = ast.parse(text)
        consts = _gate_consts(tree)
        for key, (node, kind, table) in _gate_units(tree).items():
            if table == "LANES" and kind == "entry":
                out.add(key[2])
            elif table == "LANES" and kind == "spread":
                out |= set(_gate_spread_keys(node, consts))
    for rel, tree in _gate_fragment_trees(ref):
        for key, (node, kind, table) in _gate_units(tree).items():
            if table == "LANES" and kind == "entry":
                out.add(key[2])
    return out


def _gate_fragment_trees(ref):
    """[(path, stripped tree)] for every gate fragment now and at `ref`."""
    out = []
    root = os.path.join(ROOT, GATE_FRAGMENTS)
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else ():
        if not name.endswith(".py"):
            continue
        rel = os.path.join(GATE_FRAGMENTS, name)
        for text in (_read(rel), _git_show(ref, rel) if ref else None):
            if text:
                out.append((rel, _strip_docstrings(ast.parse(text))))
    return out


def gate_lanes(ref, path=CLASSICAL_GATE, every=None):
    """(lanes, why) for a change to the classical host gate against `ref`, or
    (None, why) when it cannot be placed (the caller refuses it by name). See
    CLASSICAL_GATE for the rules."""
    every = set(lane_sources()[0] if every is None else every)
    old_text = _git_show(ref, path) if ref else None
    if old_text is None:
        return None, f"{path} has no revision at {ref} to diff against"
    try:
        old_tree = _strip_docstrings(ast.parse(old_text))
        new_tree = _strip_docstrings(ast.parse(_read(path)))
        frag_units = [(rel, _gate_units(t)) for rel, t in _gate_fragment_trees(ref)]
    except (OSError, SyntaxError) as exc:
        return None, f"the gate or a gate fragment does not parse ({exc})"
    olds, news = _gate_units(old_tree), _gate_units(new_tree)
    consts = {"old": _gate_consts(old_tree), "new": _gate_consts(new_tree), "frag": _gate_consts(new_tree)}
    tuples, tables = set(GATE_LANE_TUPLES), set(GATE_LANE_TABLES)
    lanes, dirty, wide, unknown = set(), set(), [], []

    def keys_of(key, unit, side):
        return [key[2]] if unit[1] == "entry" else _gate_spread_keys(unit[0], consts[side])

    def take(keys, where, strict):
        for k in keys:
            if k in every:
                lanes.add(k)
            elif strict:
                unknown.append(f"{where}[{k!r}]")

    def changed(key, unit, side):
        node, kind, table = unit
        if kind in ("entry", "spread"):
            if table in tables:
                # An entry REMOVED for a lane no longer registered leaves
                # nothing to run; any other entry edit must name a lane.
                take(keys_of(key, unit, side), table, strict=not (side == "old" and key not in news))
            else:
                dirty.add(table)
            return
        bound = _gate_bound(node)
        if bound & tuples:
            return                     # read by membership below
        if not bound or bound & tables:
            wide.append(f"the top-level statement at line {node.lineno}")
        dirty.update(bound)

    try:
        for key in set(olds) | set(news):
            o, n = olds.get(key), news.get(key)
            if o is not None and n is not None and _gate_unit_dump(o) == _gate_unit_dump(n):
                continue
            if n is not None and n[1] != "table":
                changed(key, n, "new")
            if o is not None and o[1] != "table":
                changed(key, o, "old")
        # A NAME THAT CHANGED reaches whatever names it, to a fixed point:
        # a lane-keyed entry or spread naming one selects its lanes, any other
        # statement naming one is changed itself. Gate fragments run in a
        # copy of this module's namespace, so their entries count too.
        grew = True
        while grew:
            grew = False
            for side, units in [("old", olds), ("new", news)] + [("frag", u) for _, u in frag_units]:
                for key, unit in units.items():
                    node, kind, table = unit
                    if kind == "table" or not (_gate_refs(node) & dirty):
                        continue
                    if kind in ("entry", "spread"):
                        if table in tables:
                            take(keys_of(key, unit, side), table, strict=False)
                        elif table not in dirty:
                            dirty.add(table)
                            grew = True
                        continue
                    bound = _gate_bound(node)
                    if bound & tuples:
                        continue
                    if not bound:
                        wide.append(f"the statement at line {node.lineno}"
                                    + (" of a gate fragment" if side == "frag" else ""))
                    if bound - dirty:
                        dirty |= bound
                        grew = True
        # THE LANE TUPLES are read by membership: the lanes that joined or left.
        for name in tuples:
            touched = any(
                _gate_bound(u[0]) & {name} and (k not in olds or k not in news or _gate_refs(u[0]) & dirty
                                                or _gate_unit_dump(olds[k]) != _gate_unit_dump(news[k]))
                for units in (olds, news) for k, u in units.items() if u[1] == "stmt")
            if not touched:
                continue
            ov, nv = consts["old"].get(name), consts["new"].get(name)
            if not isinstance(ov, (tuple, list)) or not isinstance(nv, (tuple, list)):
                return None, f"`{name}` changed and does not evaluate to a tuple of lane names"
            take(sorted(set(ov) ^ set(nv)), name, strict=True)
    except (ValueError, TypeError, NameError, SyntaxError) as exc:
        return None, f"a key of a lane table cannot be evaluated here ({exc})"
    # THE MACHINERY: what the gate runs for every lane, from `main`, the bare
    # statements and the `__main__` guard, through every top-level name but
    # the per-lane part (lane-keyed entries and the lane tuples).
    by_name = {}
    for units in (olds, news):
        for unit in units.values():
            node, kind, table = unit
            if kind == "stmt":
                bound = _gate_bound(node)
                if not bound & tuples:
                    for b in bound or {None}:
                        by_name.setdefault(b, []).append(node)
            elif kind in ("entry", "spread") and table not in tables:
                by_name.setdefault(table, []).append(node)
    todo = list(GATE_ROOTS) + [r for node in by_name.get(None, ()) for r in _gate_refs(node)]
    reach = set()
    while todo:
        name = todo.pop()
        if name not in reach:
            reach.add(name)
            todo += [r for node in by_name.get(name, ()) for r in _gate_refs(node)]
    machinery = sorted(dirty & reach)
    if machinery or wide:
        try:
            gate = gate_lane_set(ref, path)
        except (ValueError, TypeError, NameError, SyntaxError) as exc:
            return None, f"the gate's LANES keys cannot be evaluated here ({exc})"
        what = ", ".join(([f"`{m}`" for m in machinery] + wide)[:4])
        return sorted(lanes | (gate & every)), (
            f"the gate's machinery changed ({what}), which runs for every lane the gate checks: "
            f"its {len(gate & every)} LANES keys that are registered lanes, never the whole registry")
    if unknown:
        return None, "an entry names no registered lane: " + ", ".join(sorted(set(unknown))[:4])
    if not lanes:
        if dirty:
            return [], ("only definitions that no entry and no machinery names changed ("
                        + ", ".join(sorted(dirty)[:4]) + ")")
        return None, "the diff changed and names no lane"
    return sorted(lanes), "the lane entries that changed, and the entries that reach a changed helper"


# ------------------------------------------------ the expansion fragments
#: THE ALGORITHM EXPANSION'S PER-LANE FILES (lane/algos-prep, 2026-09-27). Each of the nine lanes owns one
#: file in each shared registry, and a change to one selects THAT expansion
#: lane's identity lanes, never every lane:
#:   tools/identity_lanes/<id>.py            its identity lanes, executed by the
#:                                           harness in its own namespace
#:   bindings/mojolearn/_surface_<id>.py       its host family, merged by the manifest
#:   tools/classical_host_lanes/<id>.py      its classical gate probes
#:   tools/identity_lanes/<id>.checks        its seam check drivers (tools/algos_lane_check.py)
#: That is sound because the loaders refuse a fragment that touches anything
#: but its own names (identity_break._load_lane_fragments,
#: host_surface._read_expansion_fragment, classical_host_gate._merge_gate_fragments).
#: The door, bindings/mojolearn/_expansion_<id>.py, is an ordinary package module
#: and is attributed like one.
IDENTITY_FRAGMENTS = os.path.join("tools", "identity_lanes")
SURFACE_FRAGMENT_RE = re.compile(r"^bindings/mojolearn/_surface_([a-z]+)\.py$")
GATE_FRAGMENTS = os.path.join("tools", "classical_host_lanes")
EXPANSION_DOOR_RE = re.compile(r"^bindings/mojolearn/_expansion_([a-z]+)\.py$")
_FRAGMENT_LANE_RE = re.compile(r'''(?:^@lane|\blane)\(\s*["']([a-z0-9][a-z0-9-]*)["']\s*\)''', re.M)


def expansion_fragment(path):
    """(kind, expansion lane id) for a per-lane fragment path, else None."""
    for kind, root in (("identity", IDENTITY_FRAGMENTS), ("gate", GATE_FRAGMENTS)):
        head, name = os.path.split(path)
        if head == root and name.endswith(".py") and not name.startswith("_"):
            return kind, name[:-3]
        if head == root == IDENTITY_FRAGMENTS and name.endswith(".checks"):
            return "checks", name[:-len(".checks")]   # the lane's seam check drivers
        if head == root == IDENTITY_FRAGMENTS and name.endswith(".core"):
            return "core", name[:-len(".core")]       # the family's EXISTING lanes those drivers cover
    m = SURFACE_FRAGMENT_RE.match(path.replace(os.sep, "/"))
    return ("surface", m.group(1)) if m else None


def seam_check_lanes(path):
    """(lanes, why) when `path` is a per-seam check driver an expansion lane's
    `tools/identity_lanes/<id>.checks` lists, or in the Mojo import closure of
    one (its host oracles, its fixture helpers); else None. tools/algos_lane_check.py
    runs those drivers, PASS, FAIL under each arm, PASS after reversal, before it
    diffs that expansion lane's identity lanes, so a change to one moves exactly
    that lane's verdicts. Before this rule (2026-09-27) an oracle a driver
    imports read NOT ATTRIBUTABLE and stopped the neighbors lane's option work."""
    hits, drivers = set(), []
    root = os.path.join(ROOT, IDENTITY_FRAGMENTS)
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else ():
        if not name.endswith(".checks"):
            continue
        fid = name[:-len(".checks")]
        owned = set(expansion_fragment_lanes(fid)) | set(core_listing_lanes(fid))
        if not owned:
            # A listing no fragment owns (tools/identity_lanes/native_faults.checks, lane faults 2026-12-07: native
            # fault arms run by `algos_lane_check.py --native-faults`, no identity lane) credits nothing: a product
            # file in its drivers' import closure still falls through to the rules below (unreachable, NOT
            # ATTRIBUTABLE), never "0 lane(s): a seam check driver".
            continue
        listed = []
        for line in _read(os.path.join(IDENTITY_FRAGMENTS, name)).splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                listed.append(line.split("\t")[0].strip())
        if path in _mojo_closure(listed):
            hits |= owned
            drivers.append(name)
    if not drivers:
        return None
    return hits, f"a seam check driver or what one imports, run by the lane check for {', '.join(drivers)}"


def _generated_marker(text, path):
    """A standalone generated-output comment, outside quoted source examples.

    A test or generator may mention the marker in prose or embed it in a
    template. Neither is an output. Unknown string syntax retains the old
    conservative textual match rather than dropping a possible output.
    """
    marker = f"GENERATED by {path}"
    scanned = _mojo_scan(text)
    if scanned is None:
        return marker in text
    comment = re.compile(r"^\s*#\s*" + re.escape(marker) + r"(?=$|[\s:;,])")
    return any(not continuation and comment.match(line) for line, continuation in scanned)


# Trees that never hold a generated lane source: evidence, removed-experiment
# patches and prose. A `GENERATED by` line there is a quoted diff or a record,
# never an output a lane compiles or imports.
GENERATED_MARKER_EXCLUDES = ("experiments", "bench/results", "verification/records", "docs")
_GENERATED_FILES = {}
_CACHES.append(_GENERATED_FILES)


def generated_marker_files():
    """Every tracked file outside GENERATED_MARKER_EXCLUDES that names a
    generator (`GENERATED by `), from ONE `git grep` per process.

    Before 2026-10-24 generator_lanes ran one whole-repository `git grep` per
    changed path no lane's source set holds; a diff with thousands of
    experiments/ paths on a full checkout ran for 86 minutes."""
    if "files" not in _GENERATED_FILES:
        spec = ["--", "."] + [f":(exclude){d}" for d in GENERATED_MARKER_EXCLUDES]
        try:
            out = subprocess.run(["git", "-C", ROOT, "grep", "-l", "-F", "GENERATED by ", *spec],
                                 check=False, capture_output=True, text=True).stdout.split()
        except OSError:
            out = None
        _GENERATED_FILES["files"] = None if out is None else tuple(out)
    return _GENERATED_FILES["files"]


def generator_lanes(path, rev):
    """(lanes, outputs) when tracked files carry `GENERATED by <path>` in their
    header: a generator moves a bit only through the outputs it writes, which
    are committed beside it and attributed on their own, so it selects the
    lanes those outputs reach; else None."""
    files = generated_marker_files()
    if files is None:
        return None
    marker = f"GENERATED by {path}"
    outs = [o for o in files if o != path and marker in (_read(o) or "") and _generated_marker(_read(o), path)]
    if not outs:
        return None
    return set().union(*[rev.get(o, set()) for o in outs]), outs


def core_listing_lanes(fid):
    """The lanes `tools/identity_lanes/<fid>.core` lists (one name per line,
    tools/algos_lane_check.core_lanes, same rule): a family whose EXISTING
    identity lanes live in the harness itself runs its seam drivers before
    them, so a driver or what it imports moves them too."""
    try:
        text = _read(os.path.join(IDENTITY_FRAGMENTS, fid + ".core"))
    except OSError:
        return ()
    return tuple(n for n in (ln.split("#", 1)[0].strip() for ln in text.splitlines()) if n)


def expansion_fragment_lanes(fid):
    """The lanes expansion lane `fid`'s identity fragment registers, as the
    IMPORTED harness records them (`LANE_FRAGMENTS`)."""
    return tuple(getattr(identity_break(), "LANE_FRAGMENTS", {}).get(fid, ()))


def _fragment_refs(top):
    """fragment id -> the harness module-level names its text mentions."""
    out = {}
    for fid in getattr(identity_break(), "LANE_FRAGMENTS", {}):
        rel = os.path.join(IDENTITY_FRAGMENTS, fid + ".py")
        tree = _parse(rel)
        refs = set()
        for node in (tree.body if tree else ()):
            refs |= _module_refs(node, top)
        out[fid] = refs
    return out


_LANE_RUNS = {}
_CACHES.append(_LANE_RUNS)


def lane_runs():
    """{lane: the other lanes its code runs through the registry (`LANES["kde"](ml, ...)`), transitively}, from
    the IMPORTED harness, by the same walk that seeds the lane (`_code_names`, which follows the registry)."""
    if not _LANE_RUNS:
        ib = identity_break()
        registry = ib.LANES
        name_of = {id(fn): name for name, fn in registry.items()}
        for lane, fn in registry.items():
            funcs = []
            _code_names(fn, vars(ib), funcs=funcs)
            _LANE_RUNS[lane] = frozenset(name_of[id(f)] for f in funcs if id(f) in name_of) - {lane}
    return _LANE_RUNS


def with_lane_runners(lanes):
    """`lanes` plus every lane that RUNS one of them (`lane_runs`). A harness or fragment edit to the body of
    `kde`, or to a helper only `kde` calls, moves `kde-score` too: kde-score fits by calling `LANES["kde"]`
    (lane shared-lanes-1, 2026-11-28; the harness call graph and the fragment rule placed such an edit on
    the edited lane alone)."""
    lanes = set(lanes)
    return lanes | {n for n, runs in lane_runs().items() if runs & lanes}


def fragment_lanes(path, ref, every):
    """The lanes a change to expansion fragment `path` can move: the lanes
    its expansion lane's identity fragment registers now, the lanes any
    revision of `path` itself names (at `ref` too, so a removed lane is still
    seen), within the registry."""
    kind, fid = expansion_fragment(path)
    named = set(expansion_fragment_lanes(fid))
    texts = []
    try:
        texts.append(_read(path))
    except OSError:
        pass
    if ref:
        old = _git_show(ref, path)
        if old is not None:
            texts.append(old)
    for text in texts:
        named |= set(_FRAGMENT_LANE_RE.findall(text))
        if kind != "identity":
            named |= set(re.findall(r"[\"']([a-z0-9][a-z0-9-]*)[\"']", text))
    if kind in ("checks", "core"):
        # tools/identity_lanes/<fid>.core lists the family's EXISTING lanes
        # (one name per line), whose lane check runs <fid>.checks too
        # (tools/algos_lane_check.py::core_lanes): a change to either file
        # moves them, now and at `ref`.
        core = os.path.join(IDENTITY_FRAGMENTS, fid + ".core")
        core_texts = []
        try:
            core_texts.append(_read(core))
        except OSError:
            pass
        if ref:
            old = _git_show(ref, core)
            if old is not None:
                core_texts.append(old)
        for text in core_texts:
            named |= {ln.split("#", 1)[0].strip() for ln in text.splitlines()} - {""}
    return sorted(n for n in with_lane_runners(named) if n in every)


def harness_closure_lanes(old_text, new_text, path=HARNESS):
    """The lanes a harness diff reaches BY CALL GRAPH, with the reason:
    (lanes, why), (EVERY_LANE, why) for a change every column runs, or
    (None, why) when the change cannot be placed (the caller refuses).

    The line-level rule above (`harness_lanes`) narrows only when the diff is
    lane bodies, additions and lane-keyed prose, and answers every lane for
    anything else, including a helper one lane calls. On 2026-09-22 that sent
    the 0.8.14 release to every lane. This reads the harness as a graph:

      * each lane's CLOSURE is every module-level name its def (or its
        declarations: `_batch_decl(..., "lane")`, `lane("x")(factory())`)
        reaches, transitively through the harness's own functions, classes
        and assignments. A string constant equal to a module-level name
        counts as a reference, so `getattr(module, "name")` is not missed;
      * the SHARED part is everything the column recorder reaches (`run`,
        `run_jobs`, `merge`), everything executed at import that is not a
        lane-keyed declaration, every declarer (`_batch_decl` itself), every
        decorator, every MUTATOR (a function that writes module-level state)
        and every name the harness's run-time imports read off it;
      * a changed name in the shared part selects every lane, and says which
        name; a changed name only lanes reach selects exactly those lanes; a
        name reached only through `main`'s `--diff` branch selects none; a
        name reached by NOTHING selects every lane, because being unsure is
        a reason to widen, never to narrow.

    Lanes registered by a loop over computed names are placed by the imported
    harness (the statement their function's code sits in). Without that, a
    change their loop reaches selects every lane."""
    try:
        runtime = None
        probe = _HarnessModel(new_text)
        runtime = _runtime_lane_roots(probe, path)
        known = set(runtime or ()) | set(probe.static_lanes)
        new = _HarnessModel(new_text, known, runtime)
        old = _HarnessModel(old_text, known)
    except SyntaxError:
        return None, "the harness does not parse"
    lanes, why = set(), []

    # 1. What changed, statement by statement.
    def keyed(model):
        named, other = {}, []
        for k, node in enumerate(model.stmts):
            kind = model.kind[k]
            names = _stmt_names(node) if kind == "named" else ()
            if kind == "lanedef":
                names = ("@lane",) + tuple(_lane_decorators(node))
            if names:
                named.setdefault(names, []).append(k)
            else:
                other.append(k)
        return named, other
    onamed, oother = keyed(old)
    nnamed, nother = keyed(new)
    changed_names, removed_names = set(), set()
    for key in set(onamed) | set(nnamed):
        ok, nk = onamed.get(key, []), nnamed.get(key, [])
        if len(ok) > 1 or len(nk) > 1:
            return None, f"{'/'.join(key)} is defined more than once at module level"
        od = ast.dump(old.stmts[ok[0]]) if ok else None
        nd = ast.dump(new.stmts[nk[0]]) if nk else None
        if od == nd:
            continue
        if ok and nk and new.kind[nk[0]] == "named" and old.kind[ok[0]] == "named":
            prose = _lane_keyed_prose([(key, old.stmts[ok[0]], od)], [(key, new.stmts[nk[0]], nd)], known)
            if prose is not None:
                lanes |= prose
                why.append(f"{'/'.join(key)}: lane-keyed prose for {','.join(sorted(prose)) or 'no lane'}")
                continue
        for side, model, ks in ((old, old, ok), (new, new, nk)):
            for k in ks:
                if model.kind[k] == "lanedef":
                    hit = {n for n in (_lane_decorators(model.stmts[k]) or []) if n in known}
                    lanes |= hit
                    why.append(f"lane body {'/'.join(key)}: {','.join(sorted(hit))}")
        if key[0] == "@lane":
            key = _stmt_names((new.stmts[nk[0]] if nk else old.stmts[ok[0]]))
        changed_names |= set(key)
        if not nk:
            removed_names |= set(key)
    ocount, ncount = {}, {}
    for k in oother:
        ocount.setdefault(ast.dump(old.stmts[k]), []).append(k)
    for k in nother:
        ncount.setdefault(ast.dump(new.stmts[k]), []).append(k)
    roots, opaque = new.lane_roots()
    for dump in set(ocount) | set(ncount):
        if len(ocount.get(dump, [])) == len(ncount.get(dump, [])):
            continue
        for model, ks in ((old, ocount.get(dump, [])), (new, ncount.get(dump, []))):
            for k in ks:
                kind = model.kind[k]
                if kind == "decl":
                    hit = set(model.decl[k][1])
                    lanes |= hit
                    why.append(f"a {model.decl[k][0]} declaration: {','.join(sorted(hit))}")
                elif kind == "loop" and model is new and k not in opaque:
                    hit = {n for n, ks2 in roots.items() if k in ks2}
                    lanes |= hit
                    why.append(f"a lane registration loop (line {model.stmts[k].lineno}): {len(hit)} lane(s)")
                elif kind == "loop":
                    return None, (f"a loop that registers lanes by computed name changed (line "
                                  f"{model.stmts[k].lineno}) and its lanes could not be placed: every lane")
                elif kind == "guard":
                    return EVERY_LANE, "the `if __name__ == '__main__'` guard changed"
                else:
                    return EVERY_LANE, (f"import-time code changed (line {model.stmts[k].lineno}, "
                                        f"{type(model.stmts[k]).__name__}); it runs before every lane")

    # 2. Who reaches each changed name.
    names = changed_names
    if not names:
        return sorted(lanes), "; ".join(why) or "no code change"
    driver = new.closure(new.driver_roots(_runtime_import_roots(new)))
    cli = new.closure({HARNESS_CLI})
    closures = {n: new.closure(set().union(*[new.refs(k) | set(_stmt_names(new.stmts[k])) for k in ks]))
                for n, ks in roots.items()}
    # THE EXPANSION LANES (tools/identity_lanes/, lane/algos-prep 2026-09-27):
    # their bodies are in the fragments, executed in this module's namespace,
    # so each reaches every harness name its fragment names, transitively.
    if path == HARNESS:
        for fid, refs in _fragment_refs(new.top).items():
            reach = new.closure(refs)
            for n in expansion_fragment_lanes(fid):
                closures[n] = reach
                known.add(n)
    opaque_reach = new.closure(set().union(*[new.refs(k) for k in opaque])) if opaque else set()
    for name in sorted(names):
        if name == HARNESS_CLI:
            if _cli_without_diff(old, name) is not None and \
                    _cli_without_diff(old, name) == _cli_without_diff(new, name):
                why.append("`main`: only its `if args.diff:` branch changed, which records no cell")
                continue
            return EVERY_LANE, "`main`, the CLI that starts every column, changed outside its --diff branch"
        if name in driver:
            return EVERY_LANE, (f"`{name}` is shared: the column recorder (run, run_jobs, merge), import-time "
                          "code, a declarer, a decorator or a mutator reaches it, so every lane")
        if name in opaque_reach:
            return None, (f"`{name}` is reached by a loop that registers lanes by computed name, which "
                          "the imported harness could not place")
        hit = {n for n, c in closures.items() if name in c}
        if hit:
            lanes |= hit
            why.append(f"`{name}`: reached by {len(hit)} lane(s)")
            continue
        if name in cli:
            why.append(f"`{name}`: reached only through main's --diff comparison, which records no cell")
            continue
        if name in removed_names and name not in new.top:
            why.append(f"`{name}`: removed, and nothing left in the harness names it")
            continue
        return None, (f"`{name}` is reached by nothing this reader can see (no lane, no column recorder, "
                      "no import-time code), so which lanes it moves is unknown")
    return sorted(lanes & (set(roots) | known)), "; ".join(why)


def pixi_toml_build_part(text):
    """pixi.toml without its task tables and comment lines: the same reading
    tools/bincache.py keys a binary on (it is copied here rather than
    imported so the selector does not depend on the cache). A task is a
    command line; dependencies, channels, environments and the workspace stay
    in."""
    out, in_tasks, in_string = [], False, False
    for line in text.splitlines():
        s = line.strip()
        if in_tasks and (s.count('"""') + s.count("'''")) % 2 == 1:
            in_string = not in_string
            continue
        if in_string:
            continue
        if s.startswith("[") and not s.startswith("[["):
            in_tasks = s.rstrip().endswith("tasks]")
            if in_tasks:
                continue
        if in_tasks or not s or s.startswith("#"):
            continue
        out.append(line.rstrip())
    return "\n".join(out) + "\n"


def pixi_tasks_only(ref, path="pixi.toml"):
    """True when pixi.toml differs from `ref` in task tables and comments
    alone. A task names a command to run later; it does not change the
    environment a binding is compiled or a lane is run in. Everything else in
    the file (a dependency, a channel, an environment, a platform) still
    selects every lane, and so does pixi.lock, which is the solved toolchain."""
    old = _git_show(ref, path)
    if old is None:
        return False
    try:
        new = _read(path)
    except OSError:
        return False
    return pixi_toml_build_part(old) == pixi_toml_build_part(new)


_MOJO_BUILD_SRC = re.compile(r"(\S+\.mojo)\b")


def build_script_roots(path, seen=None):
    """The binding sources a bindings/ build script compiles, or None when
    they cannot be read literally.

    Read from the script's own `mojo build` lines (continuations joined), the
    same reading tools/bincache.py uses to key a binary. A script that execs
    or runs ANOTHER build script by name inherits that script's roots.
    `build_host_family.sh` builds the host binding of whichever family it is
    handed, so its roots are every family's host binding. A `mojo build` line
    whose source is not a literal path returns None: every lane.

    A script SOURCED or run by another that compiles nothing adds no root
    (an empty set, not None). 82aa73532 (2026-10-07) made every device script
    source `bindings/build_defines.sh` (`. ".../build_defines.sh"`), which
    builds nothing; read as None it made every build script NOT ATTRIBUTABLE.
    A changed build_defines.sh itself still compiles nothing of its own and
    stays None at the top level."""
    nested = seen is not None
    seen = set() if seen is None else seen
    if path in seen:
        return set()
    seen.add(path)
    try:
        text = _read(path)
    except OSError:
        return None
    if os.path.basename(path) == "build_host_family.sh":
        hs = host_surface()
        return {hs.binding_source(f["family"]) for f in hs.FAMILIES}
    roots = set()
    joined = text.replace("\\\n", " ")
    for line in joined.splitlines():
        s = line.strip()
        if s.startswith("#"):
            continue
        for other in re.findall(r"(?:bindings/|/)(build[\w]*\.sh)\b", s):
            rel = os.path.join("bindings", other)
            if rel != path and os.path.isfile(os.path.join(ROOT, rel)) and \
                    re.search(r"(?:^|[\s;&|(])(?:exec|sh|bash|\.)\s", s):
                more = build_script_roots(rel, seen)
                if more is None:
                    return None
                roots |= more
        if "mojo build" not in s:
            continue
        srcs = _MOJO_BUILD_SRC.findall(s)
        if len(srcs) != 1 or "$" in srcs[0]:
            return None
        src = srcs[0].strip("\"'")
        if src.startswith("build/entry/entry_"):
            # the per-binding entry is written at build time (tools/merged_bindings.py
            # entry, 2026-12-03) and imports only the module body: that body is the root
            src = "bindings/%s.mojo" % src[len("build/entry/entry_"):-len(".mojo")]
        if not os.path.isfile(os.path.join(ROOT, src)):
            return None
        roots.add(src)
        # THE ENTRY CARRIES NO BODY (be1b6e817, 2026-10-20). A device script
        # compiles `bindings/entry/entry_<binding>.mojo`, which only exports
        # the PyInit and imports `build_<binding>()` from the module body.
        # No lane's map holds the entry, so the script selected nothing; the
        # body it imports is the binding source a lane reaches.
        if os.path.dirname(src) == os.path.join("bindings", "entry"):
            roots |= {f for f in _mojo_imports(src)
                      if os.path.dirname(f) == "bindings" and os.path.basename(f).startswith("_mojolearn")}
    if nested:
        return roots
    return roots or None


#: NATIVE CODE THE PACKAGE LOADS BY PATH. bindings/portable_math/ builds
#: libMojolearnMath (stage.py compiles portable_math.c with its own flags) and
#: bindings/mojolearn/_portable_math.py loads it with ctypes. A change to any of
#: the three reaches exactly the lanes that reach the loader. The pairing is
#: CHECKED, not trusted: the loader and the builder must both still name the
#: library, or the rule is off and the path selects every lane.
# ------------------------------------------- narrow rules for build and audit inputs
#: Why the last `rootdir_only_builder_edit` / `audit_only_native_edit` /
#: `runtime_import_unreached` / `default_only_specialization` call answered as
#: it did, keyed by "<ref>:<path>".
NARROW_WHY = {}

#: The builder `--rootdir` reaches (bindings/merged_build.sh) and the only
#: shapes in which it may read the variable for `rootdir_only_builder_edit`.
MERGED_BUILD = os.path.join("bindings", "merged_build.sh")
_ROOTDIR_USES = (
    re.compile(r'^rootdir=""$'),
    re.compile(r'^--rootdir\) \[ \$# -ge 2 \] \|\| \{ usage; exit 2; \}; rootdir=\$2; shift ;;$'),
    re.compile(r'^if \[ -n "\$rootdir" \]; then$'),
    re.compile(r'^mkdir -p "\$rootdir"$'),
    re.compile(r'^root="\$rootdir/\$stem\.mojo"$'),
)
_ROOT_USES = (
    re.compile(r'^root="\$tmpdir/\$stem\.mojo"$'),
    re.compile(r'^root="\$rootdir/\$stem\.mojo"$'),
    re.compile(r'^"\$PY" tools/merged_bindings\.py root --stem "\$stem" --members "\$members" --out "\$root" < /dev/null$'),
    re.compile(r'^"\$root" -o "\$tmpdir/\$stem\.so" < /dev/null$'),
)


def _shell_code_lines(text):
    """The lines of a shell script, stripped, without blank lines and without
    comment lines OUTSIDE heredocs (a heredoc body is data: its lines are kept
    whatever they start with). None when a heredoc never ends."""
    out, end, strip_tabs = [], None, False
    for line in text.splitlines():
        if end is not None:
            out.append(line)
            if (line.lstrip("\t") if strip_tabs else line) == end:
                end = None
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        out.append(stripped)
        m = re.search(r"<<(-?)\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2", line.split(" #", 1)[0])
        if m:
            end, strip_tabs = m.group(3), m.group(1) == "-"
    return None if end is not None else out


def _merged_root_is_location_free():
    """None when `--rootdir` can only move WHERE merged_build.sh writes the
    generated root file, else why not.

    Three facts, each read from the code: merged_build.sh reads `$rootdir` only
    to pick the directory of `$root` (`_ROOTDIR_USES`); it uses `$root` only as
    the file `merged_bindings.py root` writes and the file `mojo build`
    compiles (`_ROOT_USES`); and the text `merged_bindings.py root` writes is
    `root_text(stem, names)`, which takes no path."""
    try:
        lines = _shell_code_lines(_read(MERGED_BUILD))
    except OSError:
        return f"{MERGED_BUILD} cannot be read"
    if lines is None:
        return f"{MERGED_BUILD} holds a heredoc"
    for line in lines:
        if re.search(r"\$\{?rootdir\b|\brootdir=", line) and not any(p.match(line) for p in _ROOTDIR_USES):
            return f"{MERGED_BUILD} reads --rootdir in a way this rule does not know: {line[:120]}"
        if re.search(r"\$\{?root\b", line) and not any(p.match(line) for p in _ROOT_USES):
            return f"{MERGED_BUILD} uses the root file in a way this rule does not know: {line[:120]}"
    tree = _parse(os.path.join("tools", "merged_bindings.py"))
    funcs = {n.name: n for n in (tree.body if tree else ()) if isinstance(n, ast.FunctionDef)}
    rt, cr = funcs.get("root_text"), funcs.get("cmd_root")
    # root_text may take a trailing defaulted `repo` (bincache closure-v2, f573b8d285): it only picks
    # the tree whose binding names validate the members, never the text. cmd_root must then call it
    # with the stem and members alone (two positional arguments, no keywords), so the default holds.
    params = [a.arg for a in rt.args.args] if rt is not None else None
    if cr is None or params not in (["stem", "names"], ["stem", "names", "repo"]) or (
            len(params) == 3 and len(rt.args.defaults) != 1):
        return "tools/merged_bindings.py has no root_text(stem, names) or cmd_root"
    calls = [n for n in ast.walk(cr) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "root_text"]
    if (len(calls) != 1 or len(calls[0].args) != 2 or calls[0].keywords
            or any("out" in ast.dump(a) for a in calls[0].args)):
        return "cmd_root does not write root_text of the stem and members alone"
    return None


def rootdir_only_builder_edit(ref, path):
    """A reason when the diff of the Linux set builder `path` since `ref` only
    adds or changes a `--rootdir <dir>` argument (and comments), else None
    (the every-lane rule of LINUX_SET_BUILDERS stands).

    A FIXED ROOT PATH IS NOT A BIT (lane release-auto-reuse-2, 2026-10-31).
    build_sets.sh began passing `--rootdir /tmp/mojolearn-merged-roots/<tier>`
    to merged_build.sh so that the host libraries of two legs are byte
    identical: the compiler embeds the root file's path in the image, and the
    default root directory was a fresh `mktemp -d` per build, so every
    recorded column already ran merged binaries built from an arbitrary root
    path, and the columns agree. The edit moves only that directory: the root
    file's text, the members, the flags and the outputs are the same
    (`_merged_root_is_location_free` checks how merged_build.sh uses it). Any
    other changed character refuses this rule."""
    key = f"{ref}:{path}"
    NARROW_WHY.pop(key, None)
    if path not in LINUX_SET_BUILDERS or not path.endswith(".sh") or not ref:
        return None
    old = _git_show(ref, path)
    try:
        new = _read(path)
    except OSError:
        new = None
    if old is None or new is None:
        NARROW_WHY[key] = "no readable diff"
        return None
    a, b = _shell_code_lines(old), _shell_code_lines(new)
    if a is None or b is None:
        NARROW_WHY[key] = "a heredoc: its lines cannot be told from comments"
        return None
    strip = re.compile(r"\s--rootdir\s+[^\s\"')]+")
    if [strip.sub("", x) for x in a] != [strip.sub("", x) for x in b]:
        NARROW_WHY[key] = "a changed line differs by more than a --rootdir argument"
        return None
    if a == b:
        return "comments only: the builder's commands are unchanged since " + str(ref)
    why = _merged_root_is_location_free()
    if why:
        NARROW_WHY[key] = why
        return None
    return ("only a --rootdir argument changed: it moves where merged_build.sh writes the generated root "
            "file, whose text takes no path; the recorded columns were built from mktemp roots, so the "
            "root location was already arbitrary")


def _named_units(text):
    """{(kind, name): dump} for every top-level def, class and single-name
    assignment, and [dump] of every other top-level statement; None when the
    text does not parse."""
    try:
        tree = _strip_docstrings(ast.parse(text))
    except SyntaxError:
        return None
    named, others = {}, []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            named[("def", node.name)] = ast.dump(node)
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)) \
                or (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if ("assign", target.id) in named:
                return None                    # a rebinding: occurrences cannot be told apart here
            named[("assign", target.id)] = ast.dump(node)
        else:
            others.append(ast.dump(node))
    return named, others


def _changed_names(ref, path):
    """(changed top-level names, why) for a Python file's diff since `ref`,
    or (None, why) when the diff is not confined to named top-level units."""
    old = _git_show(ref, path)
    try:
        new = _read(path)
    except OSError:
        new = None
    if old is None or new is None:
        return None, "no readable diff"
    a, b = _named_units(old), _named_units(new)
    if a is None or b is None:
        return None, "a side does not parse or rebinds a top-level name"
    if a[1] != b[1]:
        return None, "a module-level statement other than a definition changed"
    names = {k[1] for k in set(a[0]) | set(b[0]) if a[0].get(k) != b[0].get(k)}
    return names, ""


def _reach_avoiding(model, roots, sinks):
    """Module-level names reachable from `roots` in `model` without entering
    a name in `sinks`."""
    seen, todo = set(), [n for n in roots if n in model.top and n not in sinks]
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        for k in model.defs.get(n, ()):
            todo.extend(r for r in model.refs(k) if r not in seen and r not in sinks)
    return seen


#: NATIVE INPUTS WHOSE AUDIT WRITES ONLY ITS OWN REPORT. `finalize` in
#: wheel.py stages the runtime libraries (`stage`, NATIVE_INPUTS on its own)
#: and then runs `audit_tree`, whose result either raises (no wheel) or is
#: written to `<dist-info>/portable-math.json`. Value: the audit function and
#: the report file. `audit_only_native_edit` checks both facts in code.
NATIVE_AUDITS = {"bindings/portable_math/wheel.py": ("audit_tree", "portable-math.json")}


def audit_only_native_edit(ref, path):
    """A reason when every top-level unit the diff of the native input `path`
    changed is reached only through its audit (NATIVE_AUDITS), else None.

    AN AUDIT LIST IS NOT A RUNTIME BYTE (lane release-auto-reuse-2, 2026-10-31).
    Retiring `_verify_par.py` removed its name from wheel.py's NUMPY_ORACLES,
    the files the platform-math audit lets import NumPy, and the NATIVE_INPUTS
    rule selected the 485 lanes that load libMojolearnMath. The audit decides
    whether the wheel is refused and what portable-math.json says; no lane
    reads that file (checked: no package or harness file names it) and a
    refused wheel records nothing. Derived: (1) the changed names are outside
    what `finalize` and the CLI reach when `audit_tree` is a sink; (2) in
    `finalize`, the audit's result is only stored, serialized into the report
    file and returned; (3) no file a lane reaches, and not the harness, names
    the report file. Anything else keeps the NATIVE_INPUTS rule."""
    key = f"{ref}:{path}"
    NARROW_WHY.pop(key, None)
    if path not in NATIVE_AUDITS or not ref:
        return None
    audit, report = NATIVE_AUDITS[path]
    names, why = _changed_names(ref, path)
    if names is None:
        NARROW_WHY[key] = why
        return None
    if not names:
        return "no top-level unit changed"
    try:
        model = _HarnessModel(_read(path))
    except (OSError, SyntaxError):
        NARROW_WHY[key] = "it does not parse"
        return None
    if audit not in model.top or "finalize" not in model.top:
        NARROW_WHY[key] = f"no {audit} or finalize in {path}"
        return None
    import_time = set()
    for k, node in enumerate(model.stmts):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)) \
                and not _is_main_guard(node):
            import_time |= model.refs(k) - set(_stmt_names(node))
    bytes_side = _reach_avoiding(model, {"finalize", "main"} | import_time, {audit})
    hit = sorted(names & bytes_side)
    if hit:
        NARROW_WHY[key] = "changed outside the audit: " + ", ".join(hit[:6])
        return None
    fin = model.stmts[model.defs["finalize"][0]]
    bound = set()
    for node in ast.walk(fin):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) \
                and getattr(node.value.func, "id", None) == audit:
            bound |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    if len(bound) != 1:
        NARROW_WHY[key] = f"finalize does not keep the {audit} result in one name"
        return None
    var = next(iter(bound))
    parents = {id(c): p for p in ast.walk(fin) for c in ast.iter_child_nodes(p)}
    for node in ast.walk(fin):
        if not (isinstance(node, ast.Name) and node.id == var and isinstance(node.ctx, ast.Load)):
            continue
        up = parents.get(id(node))
        stmt = up
        while stmt is not None and not isinstance(stmt, ast.stmt):
            stmt = parents.get(id(stmt))
        ok = (isinstance(up, ast.Return)
              or (isinstance(up, ast.Subscript) and isinstance(stmt, ast.Assign) and up in stmt.targets)
              # `(<dist-info> / "portable-math.json").write_text(json.dumps(report, ...))`
              or (isinstance(up, ast.Call) and getattr(up.func, "attr", None) == "dumps"
                  and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                  and getattr(stmt.value.func, "attr", None) == "write_text"
                  and report in ast.unparse(stmt.value.func.value)))
        if not ok:
            NARROW_WHY[key] = f"the {audit} result flows somewhere other than {report}: line {node.lineno}"
            return None
    readers = [rel for rel in _python_files() + [HARNESS] if report in (_read(rel) if os.path.exists(
        os.path.join(ROOT, rel)) else "")]
    if readers:
        NARROW_WHY[key] = f"{report} is named by {readers[0]}"
        return None
    return (f"audit only ({', '.join(sorted(names)[:6])}): reached only through {audit}, whose result is "
            f"the refusal or {report}, which nothing a lane runs reads")


def runtime_import_unreached(ref, path):
    """A reason when the diff of a harness runtime import (HARNESS_RUNTIME_IMPORTS)
    since `ref` is confined to top-level definitions the harness cannot run,
    else None (every lane, by the HARNESS_RUNTIME_IMPORTS rule).

    THE HARNESS RUNS WHAT IT CALLS (lane release-auto-reuse-2, 2026-10-31).
    The harness imports tools/lane_applicability.py while it records a column
    and calls a few of its names (`_la.use_harness`, `_la.degenerate`). The
    retirement of the par-* lanes rewrote that module's `_selfcheck`, which only
    its own `--selfcheck` CLI runs, and the import rule selected every lane.
    Derived: the names the harness (and every lane fragment) reads off the
    module, as `<alias>.<name>` with the alias used for nothing else, plus every
    name the module's import-time code reads (its `__main__` guard excluded:
    an import does not run it), closed over the module's own references; a
    changed name outside that closure never runs in a recording process."""
    key = f"{ref}:{path}"
    NARROW_WHY.pop(key, None)
    if path not in HARNESS_RUNTIME_IMPORTS or not ref:
        return None
    names, why = _changed_names(ref, path)
    if names is None:
        NARROW_WHY[key] = why
        return None
    stem = os.path.basename(path)[:-3]
    used = set()
    users = [HARNESS] + sorted(os.path.join("tools", "identity_lanes", f)
                               for f in os.listdir(os.path.join(ROOT, "tools", "identity_lanes"))
                               if f.endswith(".py"))
    for rel in users:
        tree = _parse(rel)
        if tree is None:
            NARROW_WHY[key] = f"{rel} does not parse"
            return None
        aliases = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                aliases |= {a.asname or a.name for a in node.names if a.name == stem}
            elif isinstance(node, ast.ImportFrom) and node.module == stem:
                used |= {a.name for a in node.names}
                if any(a.name == "*" for a in node.names):
                    NARROW_WHY[key] = f"{rel} star-imports {stem}"
                    return None
        parents = {id(c): p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in aliases and isinstance(node.ctx, ast.Load):
                up = parents.get(id(node))
                if not (isinstance(up, ast.Attribute) and up.value is node):
                    NARROW_WHY[key] = f"{rel} hands the module {stem} on as a value (line {node.lineno})"
                    return None
                used.add(up.attr)
        if stem in _read(rel) and not aliases and not used:
            # named in some way that is neither an import nor an attribute
            if re.search(r"\b%s\b" % re.escape(stem), "".join(
                    s.value for s in ast.walk(tree) if isinstance(s, ast.Constant) and isinstance(s.value, str))):
                NARROW_WHY[key] = f"{rel} names {stem} in a string"
                return None
    try:
        model = _HarnessModel(_read(path))
    except (OSError, SyntaxError):
        NARROW_WHY[key] = "it does not parse"
        return None
    roots = set(used)
    for k, node in enumerate(model.stmts):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for part in node.decorator_list + node.args.defaults + [d for d in node.args.kw_defaults if d]:
                roots |= {n.id for n in ast.walk(part) if isinstance(n, ast.Name)}
        elif not _is_main_guard(node):
            roots |= model.refs(k)
    # A mutator a reached name calls changes module state; it is in the closure like any callee.
    reached = model.closure(roots)
    hit = sorted(names & (reached | (roots & names)))
    if hit:
        NARROW_WHY[key] = "the harness can run changed definitions: " + ", ".join(hit[:6])
        return None
    return (f"only definitions the harness never runs changed ({', '.join(sorted(names)[:6])}): it reads "
            f"{', '.join(sorted(used)) or 'nothing'} off {stem}")


def default_only_specialization(old_def, new_def, callers):
    """True when `new_def` is `old_def` with one keyword parameter removed
    whose default is a falsy constant, the parameter read nowhere but as the
    whole test of `if <param>:` blocks without an `else` (which the default
    never enters), and no call in `callers` (call nodes of this function
    anywhere in the tree) passes that parameter.

    REMOVING A DEFAULTED SWITCH NOBODY PASSES IS NOT A CHANGE (lane
    release-auto-reuse-2, 2026-10-31): `load_harness(path=None, par_axis=False)`
    lost `par_axis` with `verify --par`, its one caller that passed it. For
    every remaining call the old function, with par_axis at its default, ran
    exactly the new body."""
    if not (isinstance(old_def, ast.FunctionDef) and isinstance(new_def, ast.FunctionDef)
            and old_def.name == new_def.name and not old_def.decorator_list and not new_def.decorator_list):
        return False
    oa, na = old_def.args, new_def.args
    if oa.vararg or oa.kwarg or oa.posonlyargs or oa.kwonlyargs:
        return False
    old_names = [a.arg for a in oa.args]
    new_names = [a.arg for a in na.args]
    gone = [n for n in old_names if n not in new_names]
    if len(gone) != 1 or [n for n in old_names if n != gone[0]] != new_names:
        return False
    param = gone[0]
    idx = old_names.index(param)
    first_default = len(old_names) - len(oa.defaults)
    if idx < first_default:
        return False
    default = oa.defaults[idx - first_default]
    if not (isinstance(default, ast.Constant) and not default.value):
        return False
    if idx != len(old_names) - 1:
        return False                         # positional callers past it would shift
    import copy
    spec = copy.deepcopy(old_def)
    spec.args.args = [a for a in spec.args.args if a.arg != param]
    spec.args.defaults = spec.args.defaults[:len(spec.args.defaults) - 1]

    class Fold(ast.NodeTransformer):
        bad = False

        def visit_If(self, node):
            if isinstance(node.test, ast.Name) and node.test.id == param:
                if node.orelse:
                    self.bad = True
                return None
            return self.generic_visit(node)

        def visit_Name(self, node):
            if node.id == param:
                self.bad = True
            return node

    fold = Fold()
    spec = fold.visit(spec)
    if fold.bad:
        return False
    for stmt in ast.walk(spec):
        if isinstance(getattr(stmt, "body", None), list) and not stmt.body:
            return False                     # an `if` emptied a block; not a plain removal
    if ast.dump(_strip_docstrings(ast.Module(body=[spec], type_ignores=[]))) != \
            ast.dump(_strip_docstrings(ast.Module(body=[copy.deepcopy(new_def)], type_ignores=[]))):
        return False
    for call in callers:
        if any(k.arg == param or k.arg is None for k in call.keywords):
            return False
        if any(isinstance(a, ast.Starred) for a in call.args) or len(call.args) > len(new_names):
            return False
    return True


def _calls_named(name, module):
    """Every call that can reach `module`'s top-level function `name`, in the
    tracked Python tree outside prose and evidence (`_is_inert`): a bare
    `name(...)` in `module` itself or in a file that imports `name` from it,
    and `<x>.name(...)` in any file that names the module's stem (an alias of
    it may be `<x>`). A file that defines its own `name` and does not import
    it calls its own. None in the list: a file that does not parse."""
    stem = os.path.basename(module)[:-3]
    out = []
    for rel in sorted(f for f in tracked_files() if f.endswith(".py") and not _is_inert(f)):
        try:
            text = _read(rel)
        except OSError:
            continue
        if name not in text:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            out.append(None)
            continue
        imports_it = any(isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[-1] == stem
                         and any(a.name in (name, "*") for a in n.names) for n in ast.walk(tree))
        bare = rel == module or imports_it
        dotted = stem in text
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if (bare and getattr(node.func, "id", None) == name) or \
                    (dotted and getattr(node.func, "attr", None) == name):
                out.append(node)
    return out


NATIVE_INPUTS = {
    "bindings/portable_math/portable_math.c": "bindings/mojolearn/_portable_math.py",
    "bindings/portable_math/powers_of_ten.h": "bindings/mojolearn/_portable_math.py",
    "bindings/portable_math/stage.py": "bindings/mojolearn/_portable_math.py",
    # wheel.py finalizes every wheel through stage.py (the import rewrite) and
    # audits it; it shapes the same shipped bytes stage.py does.
    "bindings/portable_math/wheel.py": "bindings/mojolearn/_portable_math.py",
}
NATIVE_LIBRARY = "libMojolearnMath"


def native_input_lanes(path, rev):
    loader = NATIVE_INPUTS.get(path)
    if loader is None:
        return None
    try:
        if NATIVE_LIBRARY not in _read(loader) or \
                NATIVE_LIBRARY not in _read("bindings/portable_math/stage.py"):
            return None
    except OSError:
        return None
    return rev.get(loader, set())


def changed_paths(ref):
    """Paths that differ from `ref`, including uncommitted work: a change you
    have not committed is still a change this run has to cover.

    BOTH DIFFS, two-dot and three-dot (2026-09-21). `ref...HEAD` is what HEAD
    changed since the merge base, which misses a file the REF side changed
    when ref is not an ancestor (a release cut on its own branch, as 0.8.10 and
    0.8.11 were). `ref HEAD` is every file whose bytes differ between the two
    trees, which is the question when ref is the last verified state. For an
    ancestor the two agree; otherwise their union is the safe answer."""
    out = set()
    for args in (["diff", "--name-only", f"{ref}...HEAD"], ["diff", "--name-only", ref, "HEAD"],
                 ["diff", "--name-only", "HEAD"],
                 ["ls-files", "--others", "--exclude-standard"]):
        try:
            res = subprocess.run(["git", "-C", ROOT] + args, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:
            # A diff that could not be taken is not an empty diff. Skipping it
            # quietly could hand the selector nothing and a pass nothing to run.
            raise SystemExit(f"REFUSING: git {' '.join(args)} failed ({exc.returncode}): "
                             f"{(exc.stderr or '').strip()[:200]}")
        out |= {line.strip() for line in res.stdout.splitlines() if line.strip()}
    return sorted(out)


#: BUILD INPUTS OF ONE PLATFORM'S WHEEL. A column is recorded from binaries
#: built where it runs: the CPU and Apple passes from this Mac's own builds,
#: the NVIDIA and AMD columns from the Linux release sets. A Linux packaging
#: input cannot reach a binary built on the Mac, nor a macOS one a Linux set,
#: so for a `backend` given to `select`, the OTHER platform's packaging tree
#: is inert. Without a backend nothing changes: it widens as before.
PLATFORM_BUILD_TREES = {"linux": "bindings/linux/", "macos": "bindings/macos/"}


#: FILES THAT ONLY ROUTE THE CPU (HOST) BINDINGS. A device column (cuda, hip)
#: never imports them, so their edits cannot move its bits; for those columns
#: they are inert. Every other selection (no backend, cpu, metal) keeps the
#: ordinary rules. Value: who loads the file, checked by grep of its importers.
HOST_BINDING_ONLY = {
    os.path.join("bindings", "mojolearn", "_classical_host.py"):
        "imported only by _forest_host.py (the host model loader) and the expansion doors' host "
        "subclasses, all of which bind *_host binaries",
}
# Lane host-glue-split-1 (2026-11-28) moved that file's classes to one module per family over the
# family-neutral `_host_common.py`; lane host-glue-finish-1 lists them here, where the one file was.
# Each declares only CPU saved-model classes (subclasses of `_HostBound` / `_NativeArchiveLoad`) and
# their registration, and binds *_host binaries; `_host_common.py` holds their base, the saved-model
# contexts and the `host_model` loaders. (`_classical_owner.py` is NOT one: `linear_model.py` imports it.)
HOST_BINDING_ONLY.update({
    os.path.join("bindings", "mojolearn", name + ".py"):
        "the CPU saved-model classes of one family (moved whole from _classical_host.py): loaded by the "
        "host model loaders and by code that names a Host* class, all of which bind *_host binaries"
    for name in ("_host_common", "_host_linear", "_host_solver", "_host_decomp", "_host_cluster", "_host_kernel",
                 "_host_trees", "_host_neighbors", "_host_series", "_host_manifold", "_host_prep", "_host_linalg",
                 "_host_neural")
})


def _other_platform_tree(path, backend):
    if backend in ("cuda", "hip"):
        own = "linux"
    elif backend == "metal" or (backend == "cpu" and sys.platform == "darwin"):
        own = "macos"
    else:
        return None
    for plat, tree in PLATFORM_BUILD_TREES.items():
        if plat != own and path.startswith(tree):
            return plat
    return None


#: THE TOOLCHAIN EVERY BINDING IS COMPILED WITH AND EVERY LANE RUNS UNDER.
#: A change here is ATTRIBUTED to every lane by rule, and says so; it is not a
#: fallback. pixi.toml counts only outside its task tables and comments
#: (`pixi_tasks_only`).
TOOLCHAIN_PATHS = ("pixi.lock", "pixi.toml")

#: THE LINUX RELEASE SET BUILDERS. The NVIDIA and AMD columns run the binaries
#: these build and stage (every binding of a set, with its RUNPATHs), so for
#: those columns, and for a selection that names no backend, a change selects
#: every lane by rule. On the Mac passes they are the other platform's tree
#: (`_other_platform_tree`) and are inert. The rest of bindings/linux/ packs,
#: audits and publishes a wheel no column runs from.
#: ptx_contract.py rewrites every IDENTICAL CUDA binary of a set in place
#: (build_sets.sh runs it before the manifest hashes the set), and
#: cubin_contract.py then replaces their PTX with fatbins, in place too.
LINUX_SET_BUILDERS = ("bindings/linux/build_sets.sh", "bindings/linux/stage_libs.py",
                      # sourced by build_sets.sh: the per-binding time bound
                      "bindings/linux/binding_timeout.sh",
                      "bindings/linux/ptx_contract.py",
                      # compiles the same IDENTICAL binaries to fatbins in place
                      "bindings/linux/cubin_contract.py")

#: THE LINUX WHEEL AUDIT. `auditwheel repair` rewrites the packed wheel the
#: NVIDIA and AMD columns install, and whatever its --exclude list leaves out
#: it grafts beside the bindings and patches their RPATH, so a change to it can
#: move how every binding of a set loads: every lane by rule for those columns
#: (on the Mac passes it is the other platform's tree and inert).
LINUX_WHEEL_AUDIT = ("bindings/linux/audit.sh",)

#: What a caller must print for every unattributed path, and then stop.
UNATTRIBUTED_HINT = ("no lane's derived source set contains it and no rule in tools/lane_select.py places "
                     "it; attribute it (a rule with a reason) or make it inert, then rerun")

#: The value harness_lanes returns for a change that is SHARED by every lane
#: (attributed by the call graph, with its reason in HARNESS_WHY).
EVERY_LANE = "every-lane"


_GRAPH_REVERSE = None


def compiled_into(path):
    """The lanes a file reaches BY IMPORT ALONE: the bindings whose compiled
    closure holds `path` (`tools/lane_map_import_graph.py`, the build's own
    walk), then the lanes DECLARED for one of them (`lane_sources`: the lane
    reaches the binding on its own, not only through a shared helper). When no
    lane is declared for any of them, every lane that loads one. Empty when
    no binding compiles the file."""
    global _GRAPH_REVERSE
    if _GRAPH_REVERSE is None:
        import lane_map_import_graph
        graph, _ = lane_map_import_graph.derive()
        holders = {}
        for name in lane_map_import_graph.build_scripts():
            closure, _ = lane_map_import_graph.binding_closure(name)
            for rel in closure or ():
                holders.setdefault(rel, set()).add(name)
        _GRAPH_REVERSE = (lane_map_import_graph.reverse(graph), holders)
    loaders, holders = _GRAPH_REVERSE
    if not path.endswith(".mojo"):
        return set()                         # a build script is the build-script rule's, not compiled
    bindings = holders.get(path, set())
    if not bindings:
        return set()
    _, why = lane_sources()
    declared = {lane for lane, ev in why.items() if bindings & set(ev.get("declared", ()))}
    return declared or set(loaders.get(path, ()))


def _deleted(path, ref):
    """True when `path` existed at `ref` and is gone from the tree now (not
    tracked, not readable)."""
    if path in tracked_files() or _git_show(ref, path) is None:
        return False
    try:
        _read(path)
        return False
    except OSError:
        return True


def refuse_unattributed(sel, out=print):
    """THE SELECTOR NEVER WIDENS AND NEVER GUESSES (2026-09-22). A path
    it cannot attribute is printed by name and nothing runs: the caller exits
    non-zero until the mapping is fixed. Returns True when it refused."""
    if not sel.get("unattributed"):
        return False
    for path in sel["unattributed"]:
        out(f"UNATTRIBUTED PATH: {path}: {sel['reasons'].get(path, '')}")
        out(f"  hint: {UNATTRIBUTED_HINT}")
    out(f"NOTHING IS VERIFIED: {len(sel['unattributed'])} changed path(s) could not be attributed to lanes, "
        "and the selector neither widens to every lane nor drops them. `--all` is the explicit full sweep.")
    return True


def selection_precision_limitations(lanes, by_path, sources, generated_outputs=None):
    """Report unresolved native provenance on paths kept by this selection.

    Reporting never supplies exclusions. A custom source map has no native
    provenance record and is not retrospectively treated as the cached map.
    """
    if _LANE_SOURCES is None or sources is not _LANE_SOURCES[0] or _LANE_PRECISION_PATHS is None:
        return []
    records = []
    generated_outputs = generated_outputs or {}
    for lane in sorted(lanes):
        affected = _LANE_PRECISION_PATHS.get(lane, {})
        for index, record in enumerate(_LANE_SOURCES[1][lane].get("precision_limitations", ())):
            flag = 1 << index
            via_outputs = {path: sorted(output for output in generated_outputs.get(path, ())
                                        if affected.get(output, 0) & flag)
                           for path, selected in by_path.items() if lane in selected}
            via_outputs = {path: outputs for path, outputs in via_outputs.items() if outputs}
            paths = sorted(path for path, selected in by_path.items()
                           if lane in selected and (affected.get(path, 0) & flag or path in via_outputs))
            if paths:
                row = dict(record, lane=lane, paths=paths,
                           provenance="conservative export closure; possible path, not an execution trace")
                if via_outputs:
                    row["generated_outputs"] = via_outputs
                records.append(row)
    return records


def merged_group_lanes(ref, path, rev):
    """Place a group-layout edit by the members of the changed link units.

    A renamed/split unit changes loading/linking for its members. It does
    not name unrelated bindings, and comments do not change a unit. Unknown
    schema/target policy changes still refuse rather than guessing a scope.
    """
    try:
        old = json.loads(_git_show(ref, path))
        new = json.loads(_read(path))
        allowed = {"_doc", "index_file", "dirs", "darwin_metal1", "darwin_metal1_suffix"}
        if set(old) - allowed or set(new) - allowed:
            return None
        if any(old.get(k) != new.get(k) for k in allowed - {"_doc", "dirs"}):
            return None
        if set(old["dirs"]) != set(new["dirs"]):
            return None
        affected = set()
        for mode in old["dirs"]:
            before, after = old["dirs"][mode], new["dirs"][mode]
            if set(before) - {"path", "groups", "optional"} or set(after) - {"path", "groups", "optional"}:
                return None
            if before.get("path") != after.get("path"):
                return None
            groups = []
            for entry in (before, after):
                units = {name: list(members) for name, members in entry["groups"].items()}
                if any(not isinstance(members, list) or not all(isinstance(m, str) for m in members)
                       for members in entry["groups"].values()):
                    return None
                for member, optional in entry.get("optional", {}).items():
                    # The previous single-unit schema used a platform list;
                    # its owner is unambiguous only when exactly one group exists.
                    if isinstance(optional, list) and len(units) == 1:
                        owner = next(iter(units))
                    elif (isinstance(optional, dict) and set(optional) == {"group", "platforms"}
                          and optional["group"] in units and isinstance(optional["platforms"], list)):
                        owner = optional["group"]
                    else:
                        return None
                    units[owner].append(member)
                groups.append(units)
            for unit in groups[0].keys() | groups[1].keys():
                if groups[0].get(unit) != groups[1].get(unit):
                    affected.update(groups[0].get(unit, ()))
                    affected.update(groups[1].get(unit, ()))
            for member in before.get("optional", {}).keys() | after.get("optional", {}).keys():
                if before.get("optional", {}).get(member) != after.get("optional", {}).get(member):
                    # Platform admission changes the bytes linked alongside
                    # every member of the optional binding's old/new unit.
                    for units in groups:
                        for members in units.values():
                            if member in members:
                                affected.update(members)
        # Every changed member needs a known reverse-map scope. An unknown
        # binding is not evidence of zero callers.
        paths = {"bindings/" + name + ".mojo" for name in affected}
        if paths - rev.keys():
            return None
        users = set().union(*(rev[name] for name in paths))
        return users, affected
    except (TypeError, KeyError, ValueError, AttributeError):
        return None


# ---------------------------------------------- the identical view (lane tier-sep-classical, 2026-12-03)
def _read_or_none(rel):
    try:
        return _read(rel)
    except OSError:
        return None


_IDN_READERS = {}


def _idn_reader(ref):
    """A dotted-module reader of the tree at `ref` (None: the working tree), for fast_only_modules."""
    if ref not in _IDN_READERS:
        _IDN_READERS[ref] = _fast_only_modules.dotted_text_reader(
            _read_or_none if ref is None else (lambda rel: _git_show(ref, rel)))
    return _IDN_READERS[ref]


def _idn_view(text, ref, rel=""):
    return _fast_only_modules.identical_view(text, _fast_only_modules.false_names_for(text, _idn_reader(ref)),
                                             drop_imports=not rel.endswith("__init__.mojo"))


def _imports_from(rel, names, incs):
    """True when some tracked Mojo file imports one of `names` from `rel`'s module, the module itself, or
    everything in it (`*`): a re-export a dropped import would hide."""
    stem = os.path.basename(rel)[:-len(".mojo")]
    target = os.path.normpath(os.path.join(ROOT, rel))
    words = sorted(set(names) | {stem})
    res = subprocess.run(["git", "-C", ROOT, "grep", "-l", "-w"] + sum((["-e", w] for w in words), [])
                         + ["--", "*.mojo"], capture_output=True, text=True)
    if res.returncode not in (0, 1):
        return True
    for other in res.stdout.split():
        if other == rel:
            continue
        text = _read_or_none(other)
        if text is None:
            return True
        for module, got_names in bincache.parse_imports(text):
            got = bincache.resolve(module, got_names, Path(ROOT) / other, incs)
            if got is None:
                return True
            if not any(os.path.normpath(str(g)) == target for g in got):
                continue
            if "*" in got_names or set(got_names) & set(names):
                return True
            if (not got_names or stem in got_names) and any(re.search(r"\.%s\b" % re.escape(n), text)
                                                            for n in names):
                return True
    return False


def _raw_import_closure(starts, read, limit=6000):
    """{rel} of the Mojo files reachable from `starts` ([(module, names, importer rel)]) by raw imports, or None
    when an import cannot be resolved or the walk passes `limit`."""
    incs = [Path(ROOT), Path(ROOT) / "bindings"]
    seen, todo = set(), list(starts)
    while todo:
        module, names, importer = todo.pop()
        got = bincache.resolve(module, names, Path(ROOT) / importer, incs)
        if got is None:
            return None
        for g in got:
            rel = os.path.relpath(g, ROOT)
            if rel in seen:
                continue
            seen.add(rel)
            if len(seen) > limit:
                return None
            text = read(rel)
            if text is None:
                return None
            todo.extend((m, n, rel) for m, n in bincache.parse_imports(text))
    return seen


def _left_behind_inert(path, view, ref):
    """True when every module `view` stopped importing, and everything only it brought, is inert when unused."""
    read = _read_or_none if ref is None else (lambda rel: _git_show(ref, rel))
    kept_mods = {m for m, _ in view[1]}
    dropped = sorted({d[0] for d in view[2]} - kept_mods)
    if not dropped:
        return True
    behind = _raw_import_closure([(m, [], path) for m in dropped], read)
    kept = _raw_import_closure([(m, n, path) for m, n in bincache.parse_imports(view[0])], read)
    if behind is None or kept is None:
        return False
    return all(_fast_only_modules.inert_text(read(rel) or "") for rel in behind - kept)


def identical_view_unchanged(ref, path, new_text):
    """Why a Mojo edit cannot move an identical build, or None: the file's identical view
    (tools/fast_only_modules.py: comptime branches and constants False when FAST_BUILD is False, and the imports
    only they used, left out) is the same before and after, and what each side stopped importing is inert."""
    old_text = _git_show(ref, path)
    if old_text is None or new_text is None:
        return None
    old, new = _idn_view(old_text, ref, path), _idn_view(new_text, None, path)
    if old is None or new is None or old[0] != new[0]:
        return None
    if not (_left_behind_inert(path, old, ref) and _left_behind_inert(path, new, None)):
        return None
    return ("its identical view is unchanged (tools/fast_only_modules.py identical_view: the edit is confined to "
            "comptime branches and terms that are False when FAST_BUILD is False, and the imports only they use), "
            "so no identity lane can move")


def identical_unreached(path):
    """Why no identical build reaches a Mojo file now, or None: no file that names its module imports it in its
    identical view (a fast-only file imported only under comptime branches that are False in identical)."""
    if path.startswith("bindings/") and path.count("/") == 1:
        return None                                   # a build root
    if not path.endswith(".mojo"):
        return None
    stem = os.path.basename(path)[:-len(".mojo")]
    if stem == "__init__":
        return None
    res = subprocess.run(["git", "-C", ROOT, "grep", "-l", "-F", "-w", stem, "--", "*.mojo"],
                         capture_output=True, text=True)
    if res.returncode not in (0, 1):
        return None
    incs = [Path(ROOT), Path(ROOT) / "bindings"]
    target = os.path.normpath(os.path.join(ROOT, path))
    for rel in res.stdout.split():
        if rel == path:
            continue
        text = _read_or_none(rel)
        if text is None:
            return None
        view = _idn_view(text, None, rel)
        for module, names in bincache.parse_imports(view[0] if view else text):
            if stem not in module.split(".") and stem not in names:
                continue
            got = bincache.resolve(module, names, Path(ROOT) / rel, incs)
            if got is None or any(os.path.normpath(str(g)) == target for g in got):
                return None
        # what this file stopped importing from it must not be re-exported to a third file through it
        hidden = sorted({d[1] for d in (view[2] if view else []) if not d[2]
                         and (stem in d[0].split(".") or d[1] == stem)})
        if hidden and _imports_from(rel, hidden, incs):
            return None
    return ("no identical build reaches it: every file that names its module imports it only under comptime "
            "branches that are False when FAST_BUILD is False (tools/fast_only_modules.py identical_view)")


def select(paths, ref=None, sources=None, backend=None, stop_when=None):
    """The lanes `paths` can affect.

    Returns a dict: `lanes` (sorted), `reasons` (path -> why it selected
    what it did), `by_path` (path -> exactly the lanes it selected),
    `every_rules` (path -> the RULE by which it selects every lane, e.g. the
    pinned toolchain or a harness function every column runs) and
    `unattributed` (paths nothing can place), and `precision_limitations`
    (unresolved native dispatch provenance that retains extra dependencies).

    NO FALLBACK (2026-09-22). An unattributed path used to widen the answer to
    every lane, which made "the lanes this change reaches" silently mean "all
    of them" (the 0.8.14 release-check: 645 cells, eleven minutes). Now it
    selects nothing and is REPORTED: `unattributed` is non-empty and every
    caller refuses to run (`refuse_unattributed`). `fallback` stays in the
    record, always False, for callers that still read it.

    `stop_when` (a set of lanes): stop reading paths once every one of them is
    selected or a path is unattributed, and set `stopped_early`. Only for a
    caller that asks about those lanes alone and treats an unattributed path as
    selecting all of them (identity_columns.py changed-lanes); the remaining
    paths cannot change its answer, so `reasons` and `by_path` are partial."""
    if sources is None:
        sources, _ = lane_sources()
    every = sorted(sources)
    rev = reverse_map(sources)
    lanes, reasons, unattributed, inert = set(), {}, [], []
    by_path, every_rules, generated_outputs = {}, {}, {}
    chains, mojo_graph = {}, None        # lane -> how a Mojo definition edit reached it

    def all_lanes_by_rule(path, why):
        lanes.update(every)
        by_path[path] = set(every)
        every_rules[path] = why
        reasons[path] = "EVERY LANE, by rule: " + why

    stopped_early, wanted = False, None if stop_when is None else set(stop_when)
    if ref:
        # ONE `git cat-file --batch` for the old text of every changed path,
        # instead of one `git show` per path inside the loop below.
        git_show_prefetch(ref, [p.strip() for p in paths if p.strip() and not _is_inert(p.strip())])
    for path in paths:
        if wanted is not None and (unattributed or wanted <= lanes):
            stopped_early = True
            break
        path = path.strip()
        if not path:
            continue
        if re.search(r"\s", path):
            # SEVERAL PATHS IN ONE ARGUMENT. zsh does not word-split an
            # unquoted variable, so `--lanes-for-paths $files` arrives as a
            # single string. On 2026-09-16 that string began with CHANGELOG.md,
            # matched the inert prefix rule, and a twelve-file commit selected
            # ZERO lanes without a word of complaint. An argument that is not
            # one path is never inert.
            unattributed.append(path)
            reasons[path] = ("NOT A SINGLE PATH (whitespace inside it, so this is several paths "
                             "in one argument; quote it or pass them separately)")
            continue
        if _is_inert(path):
            inert.append(path)
            reasons[path] = "inert (prose or evidence)"
            continue
        door = EXPANSION_DOOR_RE.match(path.replace(os.sep, "/"))
        if door and path not in rev:
            # AN EXPANSION DOOR NO LANE'S SYMBOLS REACH YET: it belongs to its
            # expansion lane, so it selects that lane's identity lanes, or
            # nothing while the lane has none (the empty door of prep time).
            hit = sorted(n for n in expansion_fragment_lanes(door.group(1)) if n in every)
            if hit:
                lanes.update(hit)
                by_path[path] = set(hit)
                reasons[path] = f"the {door.group(1)} expansion lane's door: that lane's {len(hit)} lane(s)"
            else:
                inert.append(path)
                reasons[path] = f"the {door.group(1)} expansion lane's door, which no lane reaches yet"
            continue
        if expansion_fragment(path):
            kind, fid = expansion_fragment(path)
            hit = fragment_lanes(path, ref, every)
            if hit:
                lanes.update(hit)
                by_path[path] = set(hit)
                reasons[path] = (f"the {fid} expansion lane's {kind} fragment: only that lane's "
                                 f"{len(hit)} lane(s), which its loader holds it to")
            else:
                inert.append(path)
                reasons[path] = (f"the {fid} expansion lane's {kind} fragment, which registers and "
                                 "names no lane yet")
            continue
        if backend in ("cuda", "hip") and path in HOST_BINDING_ONLY:
            inert.append(path)
            reasons[path] = (f"host-binding routing only: {HOST_BINDING_ONLY[path]}; a {backend} device "
                             "column never loads it")
            continue
        build_only = release_build_only()
        why_reused = build_only_inert(path, build_only) if build_only else None
        if why_reused:
            inert.append(path)
            reasons[path] = why_reused
            continue
        other = _other_platform_tree(path, backend)
        if other:
            inert.append(path)
            reasons[path] = (f"a {other} wheel build input: no binary a {backend} column runs on is built "
                             f"from it (the {backend} column's binaries are built elsewhere)")
            continue
        if ref and _deleted(path, ref):
            inert.append(path)
            reasons[path] = ("deleted since " + str(ref) + ": nothing can load a file that is gone, and "
                             "whatever imported it changed too and is attributed on its own")
            continue
        why_label = release_label_only(ref, path) if ref else None
        if why_label:
            inert.append(path)
            reasons[path] = why_label
            continue
        if ref and docstring_only(ref, path):
            inert.append(path)
            reasons[path] = ("docstrings and comments only: the module's code is IDENTICAL to "
                             f"{ref} once docstrings are stripped, so it cannot move a lane body")
            continue
        if ref and path.endswith(".mojo"):
            # FAST-ONLY DECISION MODULES (lane tier-sep-classical, 2026-12-02): every lane records an identical
            # build (FAST_BUILD False), where each constant of a proven module is False before and after the
            # edit. The proof fails closed (tools/fast_only_modules.py); a shared file that changed its gate
            # beside it is attributed on its own.
            try:
                new_text = _read(path)
            except OSError:
                new_text = None
            why_fast = (_fast_only_modules.fast_only_change(_git_show(ref, path), new_text)
                        or identical_view_unchanged(ref, path, new_text)
                        or identical_unreached(path))
            if why_fast:
                inert.append(path)
                reasons[path] = why_fast
                continue
        if ref and path == "bindings/merged_groups.json":
            grouped = merged_group_lanes(ref, path, rev)
            if grouped is not None:
                users, members = grouped
                lanes.update(users)
                by_path[path] = set(users)
                reasons[path] = (f"merged link-unit membership changed for {len(members)} binding(s): "
                                 f"{len(users)} lane(s) reach those members; affected loader/link boundaries "
                                 "also require artifact smokes")
                continue
        if path == HARNESS:
            touched = harness_lanes(ref) if ref else None
            detail = HARNESS_WHY.get(f"{ref}:{HARNESS}", "") if ref else \
                "no ref to diff the harness against; name one (--changed-since)"
            if touched == EVERY_LANE:
                all_lanes_by_rule(path, f"the harness changed in code every column runs ({detail})")
            elif touched is None:
                unattributed.append(path)
                reasons[path] = f"the harness changed and its call graph cannot place the change: {detail}"
            else:
                lanes.update(set(touched) & set(every))
                by_path[path] = set(touched) & set(every)
                reasons[path] = (f"harness diff reaches only these lanes: {','.join(touched) or 'none'} "
                                 f"({detail})")
            continue
        if path == CLASSICAL_GATE:
            # ENTRY BY ENTRY (2026-09-28): see CLASSICAL_GATE. Without a ref
            # there is no diff, and the answer is every lane the gate checks.
            if ref:
                hit, why = gate_lanes(ref, path, every)
            else:
                try:
                    hit, why = sorted(gate_lane_set()), "no ref to diff against: every lane the gate checks"
                except (ValueError, TypeError, NameError, SyntaxError) as exc:
                    hit, why = None, f"its LANES keys cannot be evaluated here ({exc})"
            if hit is None:
                unattributed.append(path)
                reasons[path] = f"the classical host gate changed in a way that cannot be placed: {why}"
            elif not hit:
                inert.append(path)
                reasons[path] = f"the classical host gate: {why}"
            else:
                hit = set(hit) & set(every)
                lanes.update(hit)
                by_path[path] = hit
                reasons[path] = f"the classical host gate, {len(hit)} lane(s): {why}"
            continue
        if path in NATIVE_INPUTS:
            # BEFORE `unreachable`: stage.py is a Python file outside the
            # package that no lane imports, and it still decides the bits of a
            # library the package loads.
            why_audit = audit_only_native_edit(ref, path) if ref else None
            if why_audit:
                inert.append(path)
                reasons[path] = "a native input's audit: " + why_audit
                continue
            native = native_input_lanes(path, rev)
            if native is not None:
                lanes.update(native)
                by_path[path] = set(native)
                reasons[path] = (f"native code the package loads by path ({NATIVE_LIBRARY}, "
                                 f"through {NATIVE_INPUTS[path]}): {len(native)} lane(s)")
                continue
        if path in TOOLCHAIN_PATHS:
            if path == "pixi.toml" and ref and pixi_tasks_only(ref, path):
                inert.append(path)
                reasons[path] = ("pixi.toml task tables and comments only: the environment, "
                                 "dependencies and channels are identical to " + ref)
                continue
            all_lanes_by_rule(path, "the pinned toolchain and environment (Mojo, MAX, Python) every binding "
                                    "is compiled with and every lane runs under")
            continue
        if path in LINUX_SET_BUILDERS:
            why_root = rootdir_only_builder_edit(ref, path) if ref else None
            if why_root:
                inert.append(path)
                reasons[path] = "a Linux set builder, " + why_root
                continue
            all_lanes_by_rule(path, "it builds or stages every binding of the Linux release sets the NVIDIA "
                                    "and AMD columns run")
            continue
        if path in LINUX_WHEEL_AUDIT:
            all_lanes_by_rule(path, "it repairs the wheel the NVIDIA and AMD columns install; what its "
                                    "--exclude list leaves out is grafted beside every binding")
            continue
        if path in HARNESS_RUNTIME_IMPORTS:
            # BEFORE the test-module and unreachable rules: nothing a lane
            # reaches names it, and the harness still runs it on every column.
            why_unrun = runtime_import_unreached(ref, path) if ref else None
            if why_unrun:
                inert.append(path)
                reasons[path] = "a harness runtime import, " + why_unrun
                continue
            all_lanes_by_rule(path, "imported by the harness while it records every column; what it writes "
                                    "there (degenerate_lanes) is derived over every lane")
            continue
        if path in VERIFY_ORCHESTRATION_FILES or path == VERIFY_ALL:
            # BEFORE `unreachable`: no lane's closure holds the verifier, and its byte-feeding code still
            # decides what every lane's verify cell compares. See VERIFY_ALL_ORCHESTRATION.
            kind = verify_harness_change(ref, path)
            why = VERIFY_HARNESS_WHY.get(f"{ref}:{path}", "")
            if kind == "inert":
                inert.append(path)
                reasons[path] = "the installed verifier's orchestration: no lane computes through it (" + why + ")"
            else:
                all_lanes_by_rule(path, "the installed verifier's fixture bytes or hashing every lane's verify "
                                        "cell compares (" + why + ")")
            continue
        why_test = test_module_inert(path)
        if why_test:
            inert.append(path)
            reasons[path] = why_test
            continue
        compiled = compiled_into(path) if path not in rev else None
        if compiled:
            # REACHED BY IMPORT, NOT BY ANY EXPORT A LANE CALLS (2026-09-23).
            # The file is in the compiled closure of a binding some lanes load
            # (`tools/lane_map_import_graph.py`, the build's own walk), yet the
            # per-export narrowing above credits it to none of them: a package
            # `__init__.mojo`, or an oracle a multiplexer binding imports that
            # no door's export names yet. Before this rule such a path read
            # NOT ATTRIBUTABLE and stopped a release; it is attributed to the
            # lanes that load those bindings, by the graph, never to every lane
            # unless every lane loads one.
            hit = compiled
            lanes.update(hit)
            by_path[path] = set(hit)
            reasons[path] = (f"{len(hit)} lane(s), by the import graph: compiled into a binding they "
                             f"load, though no export they call names it")
            continue
        # Only for a path no lane's source set holds: one that does is
        # attributed by `rev` below to EVERY lane that reaches it.
        seam = seam_check_lanes(path) if path not in rev else None
        if seam is not None:
            hit = set(seam[0]) & set(every)
            lanes.update(hit)
            by_path[path] = hit
            reasons[path] = f"{len(hit)} lane(s): {seam[1]}"
            continue
        gen = generator_lanes(path, rev) if path not in rev else None
        if gen is not None:
            hit = set(gen[0]) & set(every)
            lanes.update(hit)
            by_path[path] = hit
            generated_outputs[path] = gen[1]
            reasons[path] = (f"{len(hit)} lane(s): a generator; it moves bits only through the committed "
                             f"outputs it writes ({', '.join(gen[1][:3])}{'...' if len(gen[1]) > 3 else ''})")
            continue
        why_unreachable = unreachable(path)
        if why_unreachable:
            inert.append(path)
            reasons[path] = why_unreachable
            continue
        if path in SELECTION_MACHINERY:
            inert.append(path)
            reasons[path] = ("the selection machinery itself: it decides which lanes run and "
                             "cannot move a lane's bits (tools/test_lane_select.py covers it)")
            continue
        if path.startswith(MEASUREMENT_TOOLING_PREFIXES):
            inert.append(path)
            reasons[path] = ("rental measurement tooling: a leg body, session script or probe that runs "
                             "on a rented box to build and time a binding and replay recorded steps; no "
                             "lane computes through it (MEASUREMENT_TOOLING_PREFIXES)")
            continue
        if ref and path.endswith(".py") and path in package_import_time_closure() \
                and import_time_code_changed(ref, path):
            # IMPORT-TIME CODE OF A MODULE EVERY LANE IMPORTS (2026-11-05,
            # `package_import_time_closure`): `import mojolearn` runs it in
            # every lane's process, so the edit selects every lane, never
            # fewer, whatever the door map says. A diff confined to def and
            # method bodies falls through to the per-definition rules below.
            lanes.update(every)
            by_path[path] = set(every)
            reasons[path] = (f"{len(every)} lane(s): import-time code changed in a module `import mojolearn` "
                             f"runs in every lane (package_import_time_closure)")
            continue
        why_only = _imported_only_by_unreachable_modules(path) if path not in rev else None
        if why_only:
            inert.append(path)
            reasons[path] = why_only
            continue
        if path in GLOBAL_PATHS or path in enumerator_files():
            added = registry_lanes(ref, path, sources) if ref else None
            # A registry may also own executable helpers. Its table-delta
            # proof cannot place a changed function body, but the ordinary
            # named-definition analysis can follow that body's callers.
            # Keep MANIFEST's table policy and refuse an empty/unproved
            # result; this is not a whole-file or all-lanes fallback.
            if added is None and ref and path != MANIFEST and path in rev:
                edited = python_edit_lanes(ref, path, sources, rev)
                if edited is not None and edited[1]:
                    names, users = edited
                    lanes.update(users)
                    by_path[path] = set(users)
                    reasons[path] = ("a registry's named executable definitions changed ("
                                     + ", ".join(names) + "): "
                                     + str(len(users)) + " lane(s) reached through their callers")
                    continue
            if added is None and ref and path != MANIFEST and path.endswith(".py") \
                    and path.startswith(PKG + os.sep):
                # A registry is a sink of every lane's walk, so its own map
                # entry can be empty while lanes run it: place an edit by the
                # files that name what it changed (`registry_definition_lanes`).
                edited = python_edit_lanes(ref, path, sources, rev) if path in rev else None
                names = edited[0] if edited is not None else import_bound_definitions(ref, path)
                if names:
                    placed = registry_definition_lanes(path, names, rev)
                    if placed is not None:
                        users, why_placed = placed
                        if users:
                            lanes.update(users)
                            by_path[path] = set(users)
                        else:
                            inert.append(path)
                        reasons[path] = why_placed
                        continue
            if added is not None:
                lanes.update(added)
                by_path[path] = set(added)
                reasons[path] = (f"a whole-surface registry, but the diff only adds to it or edits "
                                 f"named rows (every existing statement is present and in order): "
                                 f"what was added or edited names {len(added)} lane(s)")
                continue
            if ref:
                # NEVER EVERY LANE FOR A DIFF (2026-09-27). With a ref the
                # change is readable, and one this cannot place is refused by
                # name like any other unattributed path.
                unattributed.append(path)
                reasons[path] = ("a registry of the whole binding surface changed in a way that cannot "
                                 "be attributed to named rows or lanes: "
                                 + REGISTRY_WHY.get(f"{ref}:{path}", "no reason recorded"))
                continue
            all_lanes_by_rule(path, "a registry of the whole binding surface (it loads, lists or dispatches "
                                    "every family); with no ref an addition cannot be read")
            continue
        hit = rev.get(path)
        if hit and backend in DEVICE_BACKENDS and sources is lane_sources()[0]:
            on_device = device_column_lanes(path, hit, backend)
            if not on_device:
                inert.append(path)
                reasons[path] = (f"a CPU-only route on a {backend} column: every one of the {len(hit)} lane(s) "
                                 "that compile it reaches it only through a host binding a GPU install never "
                                 "loads (device_column_lanes)")
                continue
            hit = on_device
        if hit and ref and path.startswith("bindings" + os.sep) and path.endswith(".mojo"):
            added = binding_additions(ref, path)
            if added is not None:
                name = os.path.basename(path)[:-5]
                _, why_map = lane_sources()
                # A HOST BINDING has no `binding_use` row of its own: a lane
                # records the GPU binding its door resolves, and `_backend`
                # routes that to the host one on a CPU-only install. So a host
                # binding is judged through every GPU binding routed to it, and
                # a lane declared for it (`declared`) always counts. Before
                # 2026-09-27 a host binding's users were read under its own
                # name, found nothing, and a grown host binding selected NO lane.
                users = binding_users(name, exports=added) & set(hit)
                lanes.update(users)
                by_path[path] = set(users)
                reasons[path] = (f"a binding that only GAINED exports ({', '.join(sorted(added)) or 'none'}): "
                                 f"the {len(users)} lane(s) that really use it, of the {len(hit)} that load it")
                continue
        if hit and ref and path.endswith(".mojo") and sources is lane_sources()[0]:
            if mojo_graph is None:
                mojo_graph = _MojoDefGraph()
            edited = mojo_edit_lanes(ref, path, hit, mojo_graph, backend)
            if edited is not None:
                labels, users, lane_chains, kept = edited
                lanes.update(users)
                by_path[path] = set(users)
                for lane, chain in lane_chains.items():
                    if lane in users:
                        chains.setdefault(lane, []).extend(chain)
                shown = ", ".join(labels[:6]) + (f" and {len(labels) - 6} more" if len(labels) > 6 else "")
                shown = shown or "none, comments only"
                reasons[path] = (f"a Mojo source whose diff is confined to named definitions ({shown}): "
                                 f"the {len(users) - len(kept)} lane(s) whose binding exports "
                                 f"reach one through the definition graph, plus {len(kept)} kept by the "
                                 f"whole-file rule (reached outside any export they call), of the {len(hit)} "
                                 f"that compile it")
                if f"{ref}:{path}" in MOJO_GATED_WHY:
                    reasons[path] += ("; the pandas-gated definitions select no lane: "
                                      + MOJO_GATED_WHY[f"{ref}:{path}"])
                continue
        if hit and ref and path.endswith(".py") and path.startswith(PKG + os.sep):
            edited = python_edit_lanes(ref, path, sources, rev)
            if edited is not None:
                names, users = edited
                lanes.update(users)
                by_path[path] = set(users)
                shown = ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")
                reasons[path] = (f"a module whose diff is confined to named definitions ({shown}): the "
                                 f"{len(users)} lane(s) that reach a file or harness seed naming them, of "
                                 f"the {len(hit)} that reach it")
                continue
        if hit:
            lanes.update(hit)
            by_path[path] = set(hit)
            reasons[path] = f"{len(hit)} lane(s)"
            if path.endswith(".mojo") and f"{ref}:{path}" in MOJO_EDIT_WHY:
                reasons[path] += (" (whole file, every lane that compiles it: "
                                  + MOJO_EDIT_WHY[f"{ref}:{path}"] + ")")
            continue
        if path.startswith("bindings" + os.sep) and path.endswith(".sh"):
            roots = build_script_roots(path)
            if roots is not None:
                built = set().union(*[rev.get(r, set()) for r in roots])
                lanes.update(built)
                by_path[path] = set(built)
                reasons[path] = (f"a build script: it compiles {len(roots)} binding source(s) "
                                 f"({','.join(sorted(roots)[:3])}{'...' if len(roots) > 3 else ''}), "
                                 f"which {len(built)} lane(s) reach")
                continue
        unattributed.append(path)
        reasons[path] = ("NOT ATTRIBUTABLE: no lane's derived source set names it, yet something a lane "
                         "reaches names it or its directory")
    return dict(lanes=sorted(lanes, key=every.index), fallback=False, reasons=reasons,
                unattributed=sorted(unattributed), inert=sorted(inert), total=len(every),
                every_rules=every_rules, chains=chains, stopped_early=stopped_early,
                precision_limitations=selection_precision_limitations(lanes, by_path, sources, generated_outputs),
                by_path={p: sorted(v, key=every.index) for p, v in by_path.items()})


# ------------------------------------------------- the on-disk selection cache
# ONE SELECTION PER (COMMIT, COLUMN), ON DISK (2026-11-05, finding 2 of
# the 0.8.66 release handoff, deleted 2026-12-04, in git history). `tools/release.py <v> --plan`,
# `tools/reference_refresh.py --plan` and the refresh run each ran
# `tools/identity_columns.py changed-lanes` per column, and each spent ~20 min
# per column in `lane_sources()` + `select()` for the same commit: three times
# ~1.5 h on the Mac. All three (and record_identity_column.sh) reach the
# closure through `select_cached` below, so the second and third callers read
# the first one's answer.
#
# THE KEY is everything the answer depends on: HEAD and its tree id, the
# resolved ref, the changed-path list, backend, stop_when, the content of every
# tools/*.py beside this file (the tool's own hash), the environment this
# module reads (RELEASE_BUILD_ONLY_ENV), Python major.minor (the AST), the
# platform and machine, and the path + content digest of every git-IGNORED
# file the checkout holds outside .git/.pixi/__pycache__ (a generated Mojo
# file or a staged harness copy is read by the walk without being in the tree;
# `_ls_tree_state` prunes the same three names).
#
# NEVER STALE. Bypassed (computed, not stored, not served) when: the checkout
# has a tracked edit, a staged change or an untracked file (`git status`), the
# ref does not resolve to a commit, the checkout changed while the selection
# ran, any function of this module or its helper modules is not the one it
# was imported as (a test's monkeypatch), or the process runs under pytest
# without MOJOLEARN_LANE_SELECT_CACHE set. Only the fields the callers read are
# stored (SELECT_CACHE_FIELDS); a hit returns those and `cache="hit"`.
# Atomic write (mkstemp in the cache dir + os.replace), so two pipelines
# (macOS and Linux) racing on one key both leave a complete file and a reader
# never sees a partial one; an unreadable or mismatching file is a miss.
SELECT_CACHE_ENV = "MOJOLEARN_LANE_SELECT_CACHE"      # a directory, or off/0/no to disable
SELECT_CACHE_SCHEMA = 1
SELECT_CACHE_FIELDS = ("lanes", "unattributed", "stopped_early", "total")
_SELECT_CACHE_ENV_INPUTS = (RELEASE_BUILD_ONLY_ENV,)
_SELECT_CACHE_PRUNE = (".git", ".pixi", "__pycache__")
_SELECT_TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
_SELECT_TOOL_DIGEST = {}            # tool dir -> digest, once per process
_SELECT_FILE_DIGESTS = {}           # (path, size, mtime_ns, ino) -> sha256, once per process
_SELECT_CACHE_GENUINE = None        # name -> object at import end (set at the bottom of this module)
_SELECT_CACHE_HELPERS = ("bincache", "import_metadata_effects", "mojo_registrations", "lane_map_import_graph")


def select_cache_dir():
    """The cache directory, or None when the cache is off."""
    raw = os.environ.get(SELECT_CACHE_ENV, "").strip()
    if raw.lower() in ("0", "off", "no", "none", "false"):
        return None
    if not raw and os.environ.get("PYTEST_CURRENT_TEST"):
        return None     # a test's mocked selection never reaches the real cache
    return raw or os.path.join(os.path.expanduser("~"), "mojolearn-evidence", "lane-select-cache")


def _select_cache_callables():
    out = {name: value for name, value in globals().items()
           if callable(value) and not name.startswith("__")}
    for module_name in _SELECT_CACHE_HELPERS:
        module = sys.modules.get(module_name)
        if module is not None:
            out.update({f"{module_name}.{name}": value for name, value in vars(module).items()
                        if callable(value) and not name.startswith("__")})
    return out


def _select_cache_genuine():
    """Every function this selection can call is the one imported (no monkeypatch)."""
    if _SELECT_CACHE_GENUINE is None:
        return False
    now = _select_cache_callables()
    return all(now.get(name) is value for name, value in _SELECT_CACHE_GENUINE.items())


def _sha256_file(full):
    st = os.lstat(full)
    memo = (full, st.st_size, st.st_mtime_ns, st.st_ino)
    if memo not in _SELECT_FILE_DIGESTS:
        import hashlib
        h = hashlib.sha256()
        if os.path.islink(full):
            h.update(b"link:" + os.readlink(full).encode("utf-8", "surrogateescape"))
        else:
            with open(full, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
        _SELECT_FILE_DIGESTS[memo] = h.hexdigest()
    return _SELECT_FILE_DIGESTS[memo]


def _select_tool_digest():
    """sha256 over every tools/*.py beside this module (name + bytes)."""
    tool_dir = _SELECT_TOOL_DIR
    if tool_dir not in _SELECT_TOOL_DIGEST:
        import hashlib
        h = hashlib.sha256()
        for name in sorted(os.listdir(tool_dir)):
            full = os.path.join(tool_dir, name)
            if name.endswith(".py") and os.path.isfile(full):
                h.update(name.encode() + b"\0" + _sha256_file(full).encode() + b"\n")
        _SELECT_TOOL_DIGEST[tool_dir] = h.hexdigest()
    return _SELECT_TOOL_DIGEST[tool_dir]


def _select_git(*args):
    res = subprocess.run(["git", "-C", ROOT] + list(args), capture_output=True, text=True)
    return res.stdout if res.returncode == 0 else None


def _select_tree_state(dirty=False):
    """(state dict, None) for a clean checkout, or (None, why) to bypass the cache. With `dirty`
    (the lane map's key, `_ls_disk_key`) a checkout with tracked edits, staged changes or untracked
    files is keyed too: every path `git status` lists, with the digest of its content (or "absent")."""
    status = _select_git("status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignore-submodules=none")
    if status is None:
        return None, "git status failed"
    edits = None
    if status.strip("\0").strip():
        if not dirty:
            return None, "the checkout has tracked edits, staged changes or untracked files"
        import hashlib
        h = hashlib.sha256(status.encode("utf-8", "surrogateescape"))
        for entry in status.split("\0"):
            rel = entry[3:] if len(entry) > 3 and entry[2] == " " else ""
            full = os.path.join(ROOT, rel)
            if not rel or os.path.isdir(full):
                continue
            try:
                h.update(rel.encode("utf-8", "surrogateescape") + b"\0" + _sha256_file(full).encode() + b"\n")
            except OSError:
                h.update(rel.encode("utf-8", "surrogateescape") + b"\0absent\n")
        edits = h.hexdigest()
    head = (_select_git("rev-parse", "--verify", "--quiet", "HEAD^{commit}") or "").strip()
    tree = (_select_git("rev-parse", "--verify", "--quiet", "HEAD^{tree}") or "").strip()
    if not head or not tree:
        return None, "HEAD does not resolve"
    listing = _select_git("ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory")
    if listing is None:
        return None, "listing the ignored files failed"
    import hashlib
    ignored = hashlib.sha256()
    count = 0
    for entry in sorted(e for e in listing.split("\0") if e):
        rel = entry.rstrip("/")
        if any(part in _SELECT_CACHE_PRUNE for part in rel.split("/")):
            continue
        full = os.path.join(ROOT, rel)
        files = []
        if os.path.isdir(full) and not os.path.islink(full):
            for dirpath, dirnames, filenames in os.walk(full):
                dirnames[:] = sorted(d for d in dirnames if d not in _SELECT_CACHE_PRUNE)
                files += [os.path.join(dirpath, f) for f in filenames]
                # os.walk does not descend into a linked directory: key the link itself
                files += [os.path.join(dirpath, d) for d in dirnames if os.path.islink(os.path.join(dirpath, d))]
        elif os.path.lexists(full):
            files.append(full)
        for f in sorted(files):
            try:
                digest = _sha256_file(f)
            except OSError:
                return None, "an ignored file could not be read: " + os.path.relpath(f, ROOT)
            ignored.update(os.path.relpath(f, ROOT).encode("utf-8", "surrogateescape") + b"\0"
                           + digest.encode() + b"\n")
            count += 1
    state = dict(head=head, tree=tree, ignored=ignored.hexdigest(), ignored_files=count)
    if edits is not None:
        state["edits"] = edits
    return state, None


def _select_cache_write(path, body):
    """Atomic: a reader or a racing writer never sees a partial file. Best effort."""
    import tempfile
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=os.path.dirname(path))
    except OSError:
        return False
    try:
        with os.fdopen(fd, "w") as out:
            out.write(json.dumps(body, sort_keys=True) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
        return True
    except OSError:
        return False
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def select_cache_key(paths, ref, backend=None, stop_when=None):
    """(key, None), or (None, why the cache is bypassed)."""
    if select_cache_dir() is None:
        return None, "cache off"
    if not ref:
        return None, "no ref"
    if not _select_cache_genuine():
        return None, "a selection function is not the imported one"
    commit = (_select_git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}") or "").strip()
    if not commit:
        return None, f"ref {ref} does not resolve to a commit"
    state, why = _select_tree_state()
    if state is None:
        return None, why
    import hashlib
    import platform
    listed = "\n".join(sorted({p.strip() for p in paths if p.strip()}))
    key = dict(schema=SELECT_CACHE_SCHEMA, ref=commit, backend=backend or None,
               stop_when=sorted(stop_when) if stop_when is not None else None,
               paths=hashlib.sha256(listed.encode("utf-8", "surrogateescape")).hexdigest(),
               tool=_select_tool_digest(),
               env={k: os.environ.get(k) for k in _SELECT_CACHE_ENV_INPUTS},
               python="%s-%d.%d" % (sys.implementation.name, sys.version_info[0], sys.version_info[1]),
               platform=sys.platform, machine=platform.machine(), **state)
    return key, None


class LaneMapFailed(RuntimeError):
    """Deriving the lane map failed. Not a diff that could not be taken: a
    caller that treats a failed diff as "re-record every lane" re-raises this
    (before select_cached the map was derived outside that handler)."""


def _derive_lane_map():
    try:
        lane_sources()
    except BaseException as exc:  # noqa: BLE001 - re-raised, named
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise LaneMapFailed(f"deriving the lane map failed: {type(exc).__name__}: {exc}") from exc


def select_cached(paths, ref=None, backend=None, stop_when=None):
    """`select(paths, ref=ref, backend=backend, stop_when=stop_when)` with the
    default lane map, through the on-disk cache above. Returns at least
    SELECT_CACHE_FIELDS plus `cache` ("hit", "miss" or "bypass: <why>"). The
    lane map is derived only on a miss."""
    key, why = select_cache_key(paths, ref, backend, stop_when)
    if key is None:
        _derive_lane_map()
        out = select(paths, ref=ref, backend=backend, stop_when=stop_when)
        return dict(out, cache="bypass: " + why)
    import hashlib
    token = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:32]
    path = os.path.join(select_cache_dir(), token + ".json")
    try:
        with open(path) as fh:
            body = json.load(fh)
        if body.get("key") == key and all(f in body.get("result", {}) for f in SELECT_CACHE_FIELDS):
            return dict({f: body["result"][f] for f in SELECT_CACHE_FIELDS}, cache="hit")
    except (OSError, ValueError, AttributeError, TypeError):
        pass            # absent, partial or foreign: a miss
    _derive_lane_map()
    out = select(paths, ref=ref, backend=backend, stop_when=stop_when)
    # Store only an answer the key still describes: the checkout must not have
    # moved while the selection read it.
    after, _ = select_cache_key(paths, ref, backend, stop_when)
    if after == key:
        import datetime
        _select_cache_write(path, dict(key=key, result={f: out.get(f) for f in SELECT_CACHE_FIELDS},
                                       written=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                       pid=os.getpid()))
        return dict(out, cache="miss")
    return dict(out, cache="bypass: the checkout changed during the selection")


# --------------------------------------------------------------- sharding

def shard(lanes, shards):
    """`lanes` split into at most `shards` deterministic lists. The split is
    tools/cpu_identity_gate_check.py's, so the two agree on balance and on
    order, and the same lane set always produces the same shards. The union
    is asserted here and again at merge time."""
    path = os.path.join(ROOT, "tools", "cpu_identity_gate_check.py")
    spec = importlib.util.spec_from_file_location("mojolearn_cpu_gate_check", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    out, load = mod.shard_lanes(list(lanes), shards)
    union = sorted(sum(out, []))
    if union != sorted(lanes):
        raise SystemExit(f"REFUSING: the shards are not the lane set ({len(union)} vs {len(set(lanes))})")
    return out, load


# ------------------------------------------------------------------- CLI

def selfcheck():
    """Every lane maps to at least one Python file and one Mojo file. A lane
    whose map is empty would select nothing for a change to its own code,
    which is the silent-pass this whole file exists to prevent."""
    sources, why = lane_sources()
    bad = []
    for lane in sorted(sources):
        files = sources[lane]
        mojo = [f for f in files if f.endswith(".mojo")]
        py = [f for f in files if f.endswith(".py")]
        if not mojo or not py:
            bad.append((lane, len(py), len(mojo), why[lane]))
    print(f"lanes {len(sources)}")
    print(f"files mapped {len(reverse_map(sources))}")
    for rel in sorted(enumerator_files()):
        named = len({b for b in set(_BINDING_RE.findall(_read(rel)))
                     if os.path.exists(os.path.join(ROOT, "bindings", b + ".mojo"))})
        print(f"registry {rel}: names {named} bindings, so a change to it selects every lane")
    for lane, npy, nmojo, ev in bad:
        print(f"UNMAPPED {lane}: {npy} python, {nmojo} mojo, symbols={ev['symbols'][:6]}")
    print(f"selfcheck {'OK' if not bad else 'FAIL'}: {len(bad)} lane(s) with an empty side")
    return 1 if bad else 0


def census(limit):
    """The files the map credits with FEW lanes, which is where a missing edge
    hides. A file serving six lanes that the map credits with three is the
    shape to look for; that is exactly what `neural_inference.py` was on
    2026-09-16, credited with mlp and the two transformer lanes while also
    serving four mamba and two samba lanes through subclasses.

    The two inversion checks in `tools/test_lane_select.py` are the
    mechanical half of this and run over the whole tree. This is the half a
    person reads."""
    sources, _ = lane_sources()
    rev = reverse_map(sources)
    rows = sorted(((len(lanes), rel) for rel, lanes in rev.items() if len(lanes) <= limit),
                  key=lambda r: (r[0], r[1]))
    print(f"# {len(rows)} file(s) attributed to {limit} lane(s) or fewer, of {len(rev)} mapped")
    for n, rel in rows:
        defines = ""
        if rel.endswith(".py"):
            tree = _parse(rel)
            names = [x.name for x in (tree.body if tree else [])
                     if isinstance(x, (ast.ClassDef, ast.FunctionDef))]
            defines = " defines " + ",".join(names[:6]) + ("..." if len(names) > 6 else "")
        print(f"#   {n:>3} {rel}{defines}")
    print(f"# {len(rows)} file(s); a file here that serves more lanes than this is a missing edge")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--changed-since", metavar="REF",
                    help="select the lanes the diff against REF can affect (origin/main is the usual one)")
    ap.add_argument("--lanes-for-paths", nargs="+", metavar="PATH",
                    help="select the lanes these paths can affect")
    ap.add_argument("--lane", action="append", default=[], metavar="NAME",
                    help="name a lane explicitly; repeatable")
    ap.add_argument("--all", action="store_true", help="every registered lane")
    ap.add_argument("--why", action="store_true", help="print what each selected lane rested on")
    ap.add_argument("--files", action="store_true", help="print the selected lanes' source files")
    ap.add_argument("--shards", type=int, default=0, metavar="N", help="also print a deterministic N-way split")
    ap.add_argument("--json", default="", metavar="PATH", help="write the selection as JSON")
    ap.add_argument("--selfcheck", action="store_true", help="every lane maps to real files")
    ap.add_argument("--count", action="store_true", help="print the registry's lane count and exit")
    ap.add_argument("--census", type=int, default=0, metavar="N",
                    help="list the files the map attributes to N lanes or fewer, with what each "
                         "file defines; a missing edge hides in a file credited with too few")
    args = ap.parse_args(argv)

    if args.count:
        print(len(all_lanes()))
        return 0
    if args.selfcheck:
        return selfcheck()
    if args.census:
        return census(args.census)

    sources, why = lane_sources()
    every = sorted(sources, key=list(sources).index)
    if args.all:
        sel = dict(lanes=list(sources), fallback=False, reasons={"--all": "asked for every lane"},
                   unattributed=[], inert=[], total=len(sources))
    elif args.lane:
        unknown = [n for n in args.lane if n not in sources]
        if unknown:
            raise SystemExit(f"REFUSING: --lane names no lane: {unknown}")
        sel = dict(lanes=[n for n in every if n in set(args.lane)], fallback=False,
                   reasons={n: "named" for n in args.lane}, unattributed=[], inert=[], total=len(sources))
    elif args.lanes_for_paths:
        # An explicit path scope may still need definition-level attribution
        # against a prior release. Ignoring its ref silently loses that proof.
        sel = select(args.lanes_for_paths, ref=args.changed_since, sources=sources)
    elif args.changed_since:
        paths = changed_paths(args.changed_since)
        sel = select(paths, ref=args.changed_since, sources=sources)
        sel["changed"] = paths
        print(f"# {len(paths)} changed path(s) against {args.changed_since}")
    else:
        ap.error("one of --all, --lane, --lanes-for-paths, --changed-since, --selfcheck, --count")

    for path, reason in sorted(sel["reasons"].items()):
        print(f"# {path}: {reason}")
    # Keep the full diagnostic attribution even when a path is unresolved.
    # Consumers must still honor exit 3 / unattributed; this is not a run plan.
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(sel, fh, indent=1)
    if refuse_unattributed(sel):
        return 3
    print(f"# {len(sel['lanes'])} of {sel['total']} lanes selected")
    limited = {row["lane"] for row in sel.get("precision_limitations", ())}
    if limited:
        print(f"# Precision limitation: {len(limited)} selected lane(s) retain unresolved native dispatch dependencies; "
              "extra verification work, not a numerical failure (details: --why or --json)")
    if args.why:
        for lane in sel["lanes"]:
            ev = why[lane]
            print(f"#   {lane}: bindings={','.join(ev['bindings']) or '-'} "
                  f"families={','.join(ev['families']) or '-'} "
                  f"python={ev['python']} mojo={ev['mojo']}")
            for chain in sel.get("chains", {}).get(lane, ()):
                print(f"#     via {chain}")
            for row in sel.get("precision_limitations", ()):
                if row["lane"] == lane:
                    print(f"#     unresolved {row['export']} at {row['source']}:{row['line']} -> "
                          f"{row['implementation']}::{row['function']}; retained {','.join(row['paths'])}")
    if args.files:
        files = sorted(set().union(*[sources[n] for n in sel["lanes"]])) if sel["lanes"] else []
        for rel in files:
            print(f"#   file {rel}")
    if args.shards:
        groups, load = shard(sel["lanes"], args.shards)
        for k, group in enumerate(groups):
            print(f"# shard {k} weight {load[k]} s: {','.join(group)}")
    print(",".join(sel["lanes"]))
    return 0


# What `select_cached` compares against: every function as imported (see the
# on-disk selection cache above). Keep this the last definition of the module.
_SELECT_CACHE_GENUINE = _select_cache_callables()


if __name__ == "__main__":
    sys.exit(main())
