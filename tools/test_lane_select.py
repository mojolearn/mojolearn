#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What `tools/lane_select.py` must never do (lane/lane-selector, 2026-09-16).

A selector is only worth having if it fails LOUDLY. The failure that would
matter here is the quiet one: an empty or narrow selection for a change that
really does move a lane, which makes every change look verified while
checking nothing. Every test below is written so that it FAILS if the
selector goes quiet, not merely if it errors.

    .pixi/envs/test/bin/python -m pytest tools/test_lane_select.py -q -n <cores> --dist worksteal
    python3 tools/test_lane_select.py          # same checks, no pytest

PARALLEL (2026-11-26). Every test is an independent unit for pytest-xdist. The real map is derived
ONCE per clean checkout and shared on disk between the workers (`lane_select._LaneMapDisk`; the
others wait on its lock, idle), and a reset of an unchanged tree hands the remembered map back in
each worker (`_reuse_lane_sources`). What is left per worker is the tests that derive a map of an
EDITED tree, one derivation each; `--dist worksteal` spreads them over idle workers.
"""
import ast
import os
import re
import sys
import subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_select                                              # noqa: E402

try:
    import pytest
except ImportError:                  # the standalone runner below needs no fixture
    pytest = None

if pytest is not None:
    @pytest.fixture(autouse=True)
    def _keep_the_real_map():
        """A test that perturbs an edge resets the memos and re-derives; it then resets again in a
        `finally`, which made the NEXT test derive the real map from scratch as well (minutes each;
        test_lane_select.py took 43 minutes). The real map as it stood before the test is restored
        instead whenever the test reset anything, so each perturbation costs one derivation."""
        snap = lane_select.snapshot_caches()
        yield
        if lane_select._RESET_COUNT != snap["count"]:
            lane_select.restore_caches(snap)
else:
    _keep_the_real_map = None


class _UnprovedPrecision(AssertionError):
    """Only an explicitly retained exclusion may be an expected failure."""


def _pending_precision(reason):
    """Visible, strict precision debt in pytest and the standalone runner."""
    def decorate(function):
        function._pending_precision = reason
        try:
            import pytest
        except ImportError:
            return function
        return pytest.mark.xfail(reason=reason, strict=True, raises=_UnprovedPrecision)(function)
    return decorate


def _reported_native_limitation(selection, path, lane):
    records = [row for row in selection.get("precision_limitations", ())
               if row["lane"] == lane and path in row["paths"]]
    assert records, f"{path} selects {lane} without reporting its unresolved native provenance"
    for row in records:
        assert row["kind"] == "unresolved-native-dispatch" and row["reason"]
        assert row["source"].endswith(".py") and row["line"] > 0
        assert row["implementation"].endswith(".mojo") and row["function"] and row["export"]
        assert "not an execution trace" in row["provenance"]


_NUMERICAL_PRECISION_COUNTS = (
    ("cluster/host/kmeans_oracle.mojo", 84, "kmeans"),
    ("gbdt/gbdt_host_predict.mojo", 55, "gbdt-rmse"),
    ("ensemble/forest_host_predict.mojo", 93, "rf-clf"),
)


def _required_numerical_selection(path, desired_count, required):
    selection = lane_select.select([path])
    assert not selection["unattributed"] and not selection["every_rules"], selection["reasons"]
    assert required in selection["lanes"], f"{path} no longer selects {required}"
    selected = set(selection["lanes"])
    assert len(selected) >= desired_count, f"{path} lost coverage: {len(selected)} < {desired_count}"
    if len(selected) > desired_count:
        limited = {row["lane"] for row in selection["precision_limitations"] if path in row["paths"]}
        assert len(selected - limited) <= desired_count, \
            f"{path} has unexplained widening: {len(selected - limited)} lanes without native provenance"
        for lane in limited:
            _reported_native_limitation(selection, path, lane)
    return selection


@_pending_precision("The three numerical count targets require the same unresolved generic-owner proof as "
                    "the family exclusions; see tools/LANE_SELECTOR_PRECISION.md. Exact targets remain 84/55/93.")
def test_pending_precision_numerical_counts_return_to_the_reviewed_targets():
    mismatches = []
    for path, target, required in _NUMERICAL_PRECISION_COUNTS:
        selection = _required_numerical_selection(path, target, required)
        if len(selection["lanes"]) != target:
            mismatches.append(f"{path}: {len(selection['lanes'])} != {target}")
    if mismatches:
        raise _UnprovedPrecision("; ".join(mismatches))


#: The reviewed lane registry and the lanes reviewed as reaching a few
#: independently measured files (tools/lane_select_reviewed.json).
_REVIEWED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lane_select_reviewed.json")


def _assert_reviewed_membership(rev, rel, *, allow_import_time_growth=False):
    """`rel`'s lanes against the reviewed record, by NAME. Every reviewed member
    must still reach it; a lane that is not a member may reach it only if it was
    not in the registry when the record was made (a lane added since). Re-record
    the file when a change of membership is reviewed, naming the cause."""
    import json
    with open(_REVIEWED, encoding="utf-8") as fh:
        record = json.load(fh)
    registry, members = set(record["registry"]), set(record["members"][rel])
    got = set(rev.get(rel, set()))
    lost = sorted(members - got)
    assert not lost, f"{rel} no longer reaches reviewed lanes {lost}"
    widened = sorted((got - members) & registry)
    if widened and allow_import_time_growth:
        # A newly proved package-initialization dependency legitimately reaches
        # callers outside its old public-door membership. Keep the lost-edge
        # check above; growth is allowed only with that explicit import proof.
        assert rel in lane_select.package_import_time_closure(), \
            f"{rel} widened without a package import-time dependency"
    else:
        assert not widened, f"{rel} newly reaches existing lanes {widened}; review and re-record {_REVIEWED}"
    assert members & set(lane_select.all_lanes()) == members, \
        f"reviewed lanes left the registry: {sorted(members - set(lane_select.all_lanes()))}; re-record"


def _refuse_if_manifest_dirty():
    """REFUSE TO RUN OVER SOMEBODY ELSE'S UNCOMMITTED WORK (2026-09-16).

    Three tests in this file WRITE the manifest in the tree and restore it in
    a `finally`. That is safe in a private worktree and unsafe in the shared
    checkout, where several lanes edited this exact file on one afternoon: a
    crash between the write and the restore, or a concurrent editor, loses
    work that was never committed. This repository has already lost a lane's
    uncommitted change that way once. A dirty manifest means somebody is
    mid-edit, so stop rather than race.
    """
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", lane_select.MANIFEST],
        cwd=lane_select.ROOT, capture_output=True, text=True,
    ).stdout.strip()
    if dirty and not os.environ.get("MOJOLEARN_LANE_SELECT_TEST_FORCE"):
        raise AssertionError(
            "REFUSING: " + lane_select.MANIFEST + " has uncommitted changes (" + dirty + ").\n"
            "  These tests rewrite that file and would race whoever is editing it.\n"
            "  Run them in your own worktree, or commit first. "
            "MOJOLEARN_LANE_SELECT_TEST_FORCE=1 overrides."
        )


def _manifest_reads(extra):
    """THE MANIFEST AS THE SELECTOR READS IT, with `extra` appended, and nothing
    written (2026-10-24). These probes used to rewrite the manifest in the tree
    and restore it in a `finally`, which fails on a read-only checkout and races
    whoever edits it. The selector reads every file through `_read`, so the
    edited text is handed to it there; a reset first, so nothing derived from
    the real text survives."""
    lane_select.reset_caches()
    # THE CLEAN TREE'S MAP IS KEPT (2026-10-24). Every `extra` here is a module
    # constant that nothing reads, so no lane computes anything different; what
    # these probes test is what the corpus NAMES. Re-deriving the whole map for
    # each probe (a minute or more apiece) is what ran this file past its time
    # bound. The map comes from the remembered clean derivation; every other
    # memo is dropped so the edited text is what the corpus and parsers read.
    kept = (lane_select.lane_sources(), lane_select._LANE_SEED_CALLS, lane_select._LANE_PRECISION_PATHS)
    lane_select.reset_caches()
    path = os.path.join(lane_select.ROOT, lane_select.MANIFEST)
    with open(path, encoding="utf-8") as fh:
        lane_select._read.cache[lane_select.MANIFEST] = fh.read() + extra
    lane_select._LANE_SOURCES, lane_select._LANE_SEED_CALLS, lane_select._LANE_PRECISION_PATHS = kept


#: A path every lane in the family depends on, and a lane that must NOT be
#: selected by it. The second half is the half that catches a selector which
#: has quietly widened to "everything" and so looks right by accident.
#:
#: EVERY ENTRY MUST BE A FILE THAT EXISTS. The third case read `mamba/impl`
#: until 2026-09-16, which is a DIRECTORY: the map could not attribute it, the
#: selection fell back to every lane, `must in lanes` passed for that reason
#: alone and the narrowing half was skipped. The case asserted nothing. Both
#: guards below exist because of it: the paths are checked against the tree,
#: and a fallback now FAILS the case instead of satisfying it.
FAMILY_CASES = (
    ("glm/host/qn_oracle.mojo", "logistic", ("mamba1", "transformer", "tokenizer")),
    ("cluster/host/kmeans_oracle.mojo", "kmeans", ("mamba1", "transformer", "arima")),
    ("mamba/impl/modeling/modeling_mamba.mojo", "mamba1", ("ols", "kmeans", "tokenizer")),
)


def test_every_family_case_names_a_file_that_exists():
    """A case pointed at a directory or a deleted file falls back to every
    lane and then passes vacuously, which is the shape of a check that cannot
    fail."""
    for path, _, _ in FAMILY_CASES:
        full = os.path.join(lane_select.ROOT, path)
        assert os.path.isfile(full), f"FAMILY_CASES names {path}, which is not a file"


#: The families whose lanes are built by a registration LOOP rather than by a
#: `@lane(...)` decorator. They are why `grep -c '@lane('` undercounts, and
#: naming them here is what lets the next test fail when the undercount stops
#: being the one we think it is.
REGISTERED_BY_CALL = ("kde-", "knn-", "radius-", "gp-", "gmm-")


def test_registry_count_comes_from_the_import():
    """THE COUNT IS NOT A NUMBER TO MAINTAIN. One afternoon produced four lane
    totals (176, 192, 199, 210) that each claimed to be it, so this test pins
    the PROPERTY instead: the registry read by import is strictly larger than
    the decorator grep, and every lane in the gap belongs to a family that
    registers by call.

    A hard-coded total would rot the first time a lane landed. It already did:
    this file was written when the answer was 199 against 176, and four
    commits later it is 211 against 188, with the SAME 23 lanes in the gap."""
    lanes = lane_select.all_lanes()
    assert len(lanes) == len(set(lanes)), "a lane name is registered twice"

    harness = os.path.join(lane_select.ROOT, lane_select.HARNESS)
    text = open(harness, encoding="utf-8").read()
    # The expansion lanes' fragments (tools/identity_lanes/, lane/algos-prep)
    # are the harness's own lanes, executed in its namespace.
    fragments = os.path.join(lane_select.ROOT, lane_select.IDENTITY_FRAGMENTS)
    for name in sorted(os.listdir(fragments)) if os.path.isdir(fragments) else ():
        if name.endswith(".py") and not name.startswith("_"):
            text += "\n" + open(os.path.join(fragments, name), encoding="utf-8").read()
    by_decorator = set(re.findall(r'@lane\(\s*"([A-Za-z0-9_.\-]+)"', text))
    assert by_decorator, "the decorator regex matched nothing: it, not the registry, is broken"

    gap = [n for n in lanes if n not in by_decorator]
    assert gap, ("no lane registers by call any more. If the kde/knn/radius/gp/gmm loops were "
                 "rewritten as decorators that is fine, but this test and the docs that quote "
                 "it must be rewritten with them.")
    assert len(lanes) > len(by_decorator), (
        f"the import found {len(lanes)} lanes and the grep {len(by_decorator)}: "
        "the registry was read by grep, not by import")
    stray = [n for n in gap if not n.startswith(REGISTERED_BY_CALL)]
    assert not stray, (f"{len(stray)} lane(s) are missing from the decorator grep and are not in a "
                       f"family known to register by call: {stray[:10]}")


def test_every_lane_maps_to_real_source():
    """A lane with an empty map selects nothing for a change to its own code."""
    sources, _ = lane_select.lane_sources()
    empty = [lane for lane, files in sources.items()
             if not any(f.endswith(".mojo") for f in files)
             or not any(f.endswith(".py") for f in files)]
    assert not empty, f"lanes with an empty side of the map: {empty[:10]}"


def test_a_lane_is_selected_by_its_own_dependencies():
    """THE ROUND TRIP. Every file the map gives a lane must select that lane
    back. This is the property that would break first if the map drifted."""
    sources, _ = lane_select.lane_sources()
    rev = lane_select.reverse_map(sources)
    for lane in sorted(sources)[::17]:                  # a spread across the registry
        for rel in sorted(sources[lane])[:40]:
            assert lane in rev.get(rel, ()), f"{rel} does not select {lane} back"


def test_family_path_selects_required_lane_and_reports_unresolved_provenance():
    for path, must, must_not in FAMILY_CASES:
        sel = lane_select.select([path])
        assert not sel["unattributed"] and not sel["every_rules"], \
            f"{path} was not attributed to its lanes, so this case proves nothing: {sel['reasons'][path]}"
        assert must in sel["lanes"], f"{path} did not select {must}"
        for other in must_not:
            if other in sel["lanes"]:
                _reported_native_limitation(sel, path, other)


@_pending_precision("Shared native owners need per-call factory/context argument provenance; "
                    "see tools/LANE_SELECTOR_PRECISION.md (Mamba lowbit/linalg -> generic classical owner).")
def test_pending_precision_family_paths_exclude_unrelated_lanes():
    # Preserve the original desired exclusions separately from the required
    # safe-selection contract. XPASS is strict: remove the debt marker when
    # a sound proof restores these guarantees.
    for path, _, must_not in FAMILY_CASES:
        selected = lane_select.select([path])["lanes"]
        for other in must_not:
            if other in selected:
                raise _UnprovedPrecision(f"{path} selected unrelated {other}")


def test_inert_paths_select_nothing_and_do_not_pretend_otherwise():
    sel = lane_select.select(["docs/START_HERE.md", "CHANGELOG.md", "docs-site/api/boosting.rst"])
    assert sel["lanes"] == [], "a prose change selected lanes"
    assert not sel["unattributed"], "a prose change was refused"


def test_several_paths_in_one_argument_are_never_inert():
    """THE SILENT ZERO, caught on 2026-09-16. zsh does not word-split an
    unquoted variable, so a whole commit's file list arrived as ONE argument;
    it began with CHANGELOG.md, matched the inert prefix rule, and twelve
    changed files selected no lanes at all and said nothing. An argument that
    is not a single path is REFUSED by name (2026-09-22: never widened)."""
    blob = "CHANGELOG.md cluster/host/kmeans_oracle.mojo tools/identity_break.py"
    sel = lane_select.select([blob])
    assert sel["unattributed"] == [blob], "a multi-path argument was not refused"
    assert sel["lanes"] == [], "a refused path selected lanes"
    assert "NOT A SINGLE PATH" in sel["reasons"][blob]


#: A file that MENTIONS a binding without calling into it, in the two ways
#: this codebase mentions things: a docstring and a comment. It is fed to
#: `_binding_names` through the read cache, so the check does not depend on
#: which file in the tree happens to be written this way today.
PROSE_ONLY_SOURCE = '''"""This door explains itself at length.

It talks about _mojolearn_forest_host, because the forest host binding is
what the reader will ask about next. It does not load it.
"""
# _mojolearn_byte_lm_host lives next door and is not called here either.
from ._array import Array


def fit(x):
    return Array(x)
'''

#: The same names, RESOLVED, in each of the four shapes the selector reads.
RESOLVING_SOURCE = '''from . import _mojolearn_tokenizer_host
_BINDING = "_mojolearn_forest_host"


def go(be):
    be.binding("_mojolearn_byte_lm_host")
    return _backend.load_host_module("_mojolearn_core_host")
'''


def test_binding_edges_do_not_come_from_prose():
    """A SENTENCE ABOUT A BINDING IS NOT A CALL INTO IT.

    Harvesting `_mojolearn_*` by text search matched docstrings and comments,
    every lane picked up the forest and byte LM host bindings, hit their
    whole-closure fallback, and one oracle selected every lane. Edges come
    from syntax now.

    Both arms run. The text search is asked the same question FIRST and must
    FIND the names, because a check whose fixture no longer contains the thing
    it is looking for passes for the wrong reason and is indistinguishable
    from a real pass."""
    lane_select._read.cache["<prose only>"] = PROSE_ONLY_SOURCE
    lane_select._read.cache["<resolving>"] = RESOLVING_SOURCE
    try:
        lane_select._binding_names.cache.pop("<prose only>", None)
        lane_select._binding_names.cache.pop("<resolving>", None)
        lane_select._parse.cache.pop("<prose only>", None)
        lane_select._parse.cache.pop("<resolving>", None)

        # THE ARM THAT MUST FIND THEM. If this is empty the fixture is broken,
        # not the selector.
        by_text = sorted(set(lane_select._BINDING_RE.findall(PROSE_ONLY_SOURCE)))
        assert by_text == ["_mojolearn_byte_lm_host", "_mojolearn_forest_host"], (
            f"the prose fixture no longer mentions the bindings by text ({by_text}), "
            "so the next assertion would pass for the wrong reason")

        from_prose = sorted(lane_select._binding_names("<prose only>"))
        assert from_prose == [], f"a docstring and a comment produced binding edges: {from_prose}"

        resolved = sorted(lane_select._binding_names("<resolving>"))
        assert resolved == ["_mojolearn_byte_lm_host", "_mojolearn_core_host",
                            "_mojolearn_forest_host", "_mojolearn_tokenizer_host"], (
            f"a binding that IS resolved was missed: {resolved}. An empty answer for every "
            "file would satisfy the assertion above while making the whole map blind.")
    finally:
        for cache in (lane_select._read.cache, lane_select._parse.cache,
                      lane_select._binding_names.cache):
            cache.pop("<prose only>", None)
            cache.pop("<resolving>", None)


def test_a_binding_every_lane_reaches_does_not_hand_over_its_tree():
    """THE SECOND ROAD INTO THE SAME DEFECT, found 2026-09-16 on the merged
    tree. Making binding edges come from syntax stopped PROSE giving every
    lane the forest and byte LM bindings. It did not stop the IMPORT CLOSURE
    doing it: `_bufcheck.py` -> `_buffer.py` is in every lane's closure and
    reaches `_forest_host.py`, `_byte_lm_impl.py` and `_byte_lm_host.py`, so
    all three bindings landed on all 211 lanes and each handed over its whole
    Mojo tree. `ensemble/forest_host_predict.mojo` and the mamba modeling file
    still selected every lane, which is the symptom the earlier fix was
    written to remove.

    A binding everything reaches is not evidence about one lane, so it
    contributes its SOURCE to a lane that reaches it only through the shared
    helpers and calls none of its exports, and its export trees to a lane
    whose doors call them. Since 2026-09-23 who belongs is derived from code
    (`_declared`: reached without passing through a file every lane reaches)
    rather than read from the manifest's lane lists; this test pins the
    consequence by the exports a lane's doors call, listing no lanes here."""
    sources, why = lane_select.lane_sources()
    rel, binding = "training/byte_lm.mojo", "_mojolearn_byte_lm"
    carriers = {lane for lane, files in sources.items() if rel in files}
    assert carriers, f"{rel} is carried by no lane at all, which is the opposite failure"
    callers = {lane for lane, ev in why.items() if binding in ev["declared"]
               or ev["binding_use"].get(binding, {}).get("exports")}
    assert callers and "byte-lm" in callers, "no lane calls a byte LM export; the evidence is gone"
    assert len(callers) < len(sources) // 4, f"{len(callers)} lanes call {binding}; the rule is loose"
    strays = sorted(carriers - callers)
    assert not strays, (f"{rel} is compiled into {binding}, but {len(strays)} lane(s) whose own doors "
                        f"call none of its exports carry it: {strays[:10]}")
    assert not {"ols", "kmeans", "arima"} & carriers, sorted(carriers)[:10]

    # The two files that still selected every lane after the syntax fix. They
    # are shared across families (`ensemble/forest_host_predict.mojo` serves the
    # extratrees lanes as well as the forest ones), so the check is the one
    # FAMILY_CASES uses: a lane with no relationship to them at all.
    for path in ("ensemble/forest_host_predict.mojo", "mamba/impl/modeling/modeling_mamba.mojo",
                 "gbdt/gbdt_host_predict.mojo"):
        sel = lane_select.select([path])
        assert not sel["unattributed"], f"{path} is no longer attributable: {sel['reasons'][path]}"
        for other in ("ols", "kmeans", "arima"):
            if other in sel["lanes"]:
                _reported_native_limitation(sel, path, other)


# Strict precision debt again (w3-integrate-22, main 15dcbc6176: modeling_mamba.mojo selects kmeans). It XPASSed
# on the 2026-11-15 and 2026-11-18 runs. The required half held in the same run:
# test_a_binding_every_lane_reaches_does_not_hand_over_its_tree passed, so every such lane carries its
# unresolved-native-dispatch record. A wider answer skips no lane; strict, so it fails again once it passes.
@_pending_precision("modeling_mamba.mojo selects kmeans through the generic classical dispatcher (unresolved "
                    "native dispatch, reported per lane); see tools/LANE_SELECTOR_PRECISION.md")
def test_shared_binding_paths_exclude_unrelated_lanes():
    # DEBT AGAIN (2026-10-24). This passed after 8188d819d only because the
    # selector lost the edge to the classical owner: tokenizer_host's
    # classical_native_call became an unavailable stub and nothing followed
    # load_host_module's alias to _mojolearn_runtime_classical_host. With
    # the alias routed, ols, kmeans and arima reach the generic classical
    # dispatcher, whose tree branches cannot be excluded yet; the required
    # half (every such lane carries a native-dispatch record) is checked in
    # test_a_binding_every_lane_reaches_does_not_hand_over_its_tree.
    for path in ("ensemble/forest_host_predict.mojo", "mamba/impl/modeling/modeling_mamba.mojo",
                 "gbdt/gbdt_host_predict.mojo"):
        selected = lane_select.select([path])["lanes"]
        for other in ("ols", "kmeans", "arima"):
            if other in selected:
                raise _UnprovedPrecision(f"{path} selected unrelated {other}")


def test_a_bindings_edge_always_has_a_door_that_resolves_it():
    """THE ROUND TRIP FOR BINDINGS. Every binding the map gives a lane must be
    resolved, by syntax, by one of that lane's own non-registry doors. A
    binding that appears without such a door came from somewhere this file
    does not know about, which is how the text search got in.

    This replaces an assertion that `tokenizer` never sees the forest host
    binding. Until lane-loads-1 (2026-11-28) it did see it: `_bufcheck.py` -> `_buffer.py`,
    which named it (`_FOREST_HOST_EXTENSION`, for `_host_native`; until
    lane/lazy-imports it imported `_forest_host` itself). `_buffer.py` names no family
    binary now (the doors offer their own: `_buffer.register_host_native`). The
    narrowing this file has to protect is covered by FAMILY_CASES."""
    sources, why = lane_select.lane_sources()
    sinks = lane_select.enumerator_files() | lane_select._reexport_registries()
    for lane in sorted(sources)[::13]:
        doors = [f for f in sources[lane] if f.endswith(".py") and f not in sinks]
        # by syntax, plus the `host_model` route of a class a door defines
        # (`resolved_bindings`, 2026-09-23): still this lane's own doors
        resolved = lane_select.resolved_bindings(doors)
        # ...or a registry the lane enters LOADS it by a literal argument
        # (`sink_region_loads`, 2026-11-05). Read whole here: a superset of
        # the region the map read, still syntax and never prose.
        for rel in sources[lane]:
            if rel in sinks and rel.endswith(".py"):
                resolved |= set(lane_select.sink_region_loads(rel, None)[0])
        # ...or a sink that is the lane's own seed, read as its door
        # (`door_sinks_of` in lane_sources, 2026-11-05)
        symbols = lane_select._python_symbols(lane_select._python_files())
        own = {rel for name in why[lane]["symbols"] for rel in symbols.get(name, ())} & sinks
        resolved |= lane_select.resolved_bindings(lane_select._followed_seeds(own))
        for binding in why[lane]["bindings"]:
            assert binding in resolved, \
                f"{lane} carries {binding} but no door of its own resolves it"


def test_failed_selection_retains_json_without_emitting_a_run_list():
    import contextlib
    import io
    import json
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    selection = dict(lanes=['alpha'], total=1, fallback=False, inert=[],
                     unattributed=['unmapped.mojo'], reasons={'unmapped.mojo': 'unresolved'})
    with tempfile.TemporaryDirectory() as directory, \
            patch.object(lane_select, 'lane_sources', return_value=({'alpha': set()}, {})), \
            patch.object(lane_select, 'select', return_value=selection):
        output = io.StringIO()
        target = Path(directory) / 'selection.json'
        with contextlib.redirect_stdout(output):
            status = lane_select.main(['--lanes-for-paths', 'unmapped.mojo', '--json', str(target)])
        assert status == 3
        assert json.loads(target.read_text()) == selection
        assert 'alpha' not in output.getvalue().splitlines()


def test_an_unattributable_path_is_refused_by_name_and_selects_nothing():
    """NO FALLBACK (2026-09-22). A path the map cannot place selects
    NOTHING, is named in `unattributed`, and every caller refuses to run: the
    CLI exits non-zero printing UNATTRIBUTED PATH. It used to widen to every
    lane, which made a narrow run and a full sweep look alike."""
    # The harness with no ref to diff against cannot be placed by its call
    # graph: the plainest unattributable path the tree has.
    sel = lane_select.select(["tools/identity_break.py"], ref=None)
    assert sel["unattributed"] == ["tools/identity_break.py"], sel["reasons"]
    assert sel["lanes"] == [] and not sel["fallback"]
    lines = []
    assert lane_select.refuse_unattributed(sel, out=lines.append)
    assert lines[0].startswith("UNATTRIBUTED PATH: tools/identity_break.py")
    assert any(ln.startswith("NOTHING IS VERIFIED") for ln in lines)
    # The CLI, in this process (`main` is what `python3 tools/lane_select.py` runs): a subprocess re-derived
    # the whole map from scratch, ten minutes of this file's run for one exit code.
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = lane_select.main(["--lanes-for-paths", "tools/identity_break.py"])
    assert rc and "UNATTRIBUTED PATH: tools/identity_break.py" in buf.getvalue(), buf.getvalue()[-800:]


def test_the_pinned_toolchain_selects_every_lane_by_rule_not_by_fallback():
    sel = lane_select.select(["pixi.lock"])
    assert not sel["unattributed"]
    assert len(sel["lanes"]) == len(lane_select.all_lanes())
    assert "pixi.lock" in sel["every_rules"] and "toolchain" in sel["every_rules"]["pixi.lock"]


def test_a_registry_change_selects_every_lane():
    """`_backend.py` and `host_surface.py` name the whole binding surface, so
    the map drops their per-lane edges. That debt is paid here: changing one
    selects everything."""
    for path in ("python/mojolearn/_backend.py", "python/mojolearn/host_surface.py"):
        sel = lane_select.select([path])
        assert path in sel["every_rules"], f"{path} did not select every lane by rule"
        assert len(sel["lanes"]) == len(lane_select.all_lanes())


def test_the_selector_is_not_imported_by_what_it_selects():
    """SELECTION_MACHINERY is only safe while nothing under test imports it.
    The moment `identity_break.py` or the package imports one of these files,
    a change to it CAN move a lane's bits and calling it inert would be the
    silent pass this whole file is about."""
    watched = [os.path.join(lane_select.ROOT, lane_select.HARNESS)]
    pkg = os.path.join(lane_select.ROOT, lane_select.PKG)
    watched += [os.path.join(pkg, n) for n in sorted(os.listdir(pkg)) if n.endswith(".py")]
    stems = [os.path.basename(p)[:-3] for p in lane_select.SELECTION_MACHINERY]
    for path in watched:
        text = open(path, encoding="utf-8", errors="replace").read()
        for stem in stems:
            hits = [line.strip() for line in text.splitlines()
                    if re.search(r"^\s*(import|from)\s+%s\b" % re.escape(stem), line)]
            assert not hits, f"{path} imports {stem}: {hits[:3]}"


def test_the_runner_refuses_an_empty_selection():
    """THE REFUSAL, RUN. An empty selection must not exit 0. This calls
    `verify_lanes.main` rather than reading it, and the second arm runs the
    SAME command on a path that does select lanes, so a refusal that fired for
    an unrelated reason (a bad argument, a missing file) would show up as both
    arms refusing."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import verify_lanes

    empty = verify_lanes.main(["--lanes-for-paths", "CHANGELOG.md", "--plan"])
    assert empty == 2, f"an empty selection exited {empty}, not the refusal"

    narrow = verify_lanes.main(["--lanes-for-paths", "cluster/host/kmeans_oracle.mojo", "--plan"])
    assert narrow == 0, (f"a non-empty selection also exited {narrow}: the refusal above did not "
                         "come from the selection being empty")


def test_shards_are_the_lane_set_and_are_deterministic():
    lanes = lane_select.all_lanes()
    first, _ = lane_select.shard(lanes, 8)
    second, _ = lane_select.shard(lanes, 8)
    assert first == second, "the same lane set produced different shards"
    assert sorted(sum(first, [])) == sorted(lanes), "the shards are not the lane set"
    assert len(first) == 8


def test_shard_count_never_exceeds_the_lane_count():
    groups, _ = lane_select.shard(["ols", "ridge"], 16)
    assert sorted(sum(groups, [])) == ["ols", "ridge"]


#: Pairs that differ in DOCSTRINGS AND COMMENTS ONLY. `code_dump` must call
#: these equal.
SAME_CODE = (
    ("a comment", '# one\nx = 1\n', '# two\nx = 1\n'),
    ("a module docstring", '"""old."""\nx = 1\n', '"""new, and longer."""\nx = 1\n'),
    ("a docstring added", 'def f():\n    return 1\n', 'def f():\n    """added."""\n    return 1\n'),
    ("a class docstring", 'class C:\n    """a."""\n    x = 1\n', 'class C:\n    """b."""\n    x = 1\n'),
    ("blank lines", 'x = 1\ny = 2\n', 'x = 1\n\n\ny = 2\n'),
    ("a docstring that was the whole body",
     'def f():\n    """only this."""\n', 'def f():\n    pass\n'),
)

#: Pairs that differ in CODE. `code_dump` must call these different. This is
#: the half that matters: a stripper that is subtly too greedy turns a real
#: change into "nothing affected", which is far worse than an extra sweep.
DIFFERENT_CODE = (
    ("a string that is not a docstring",
     'def f():\n    """d."""\n    raise ValueError("old message")\n',
     'def f():\n    """d."""\n    raise ValueError("new message")\n'),
    ("a constant", 'TOL = 1\n', 'TOL = 2\n'),
    ("an operator", 'def f(a, b):\n    return a + b\n', 'def f(a, b):\n    return a - b\n'),
    ("a docstring AND an operator",
     'def f(a, b):\n    """old."""\n    return a + b\n',
     'def f(a, b):\n    """new."""\n    return a - b\n'),
    ("a string moved out of the docstring position",
     'def f():\n    """d."""\n    x = 1\n', 'def f():\n    x = 1\n    """d."""\n'),
    ("a bare string used as a value",
     'MESSAGE = "old"\n', 'MESSAGE = "new"\n'),
    ("an f-string opening a function, which is not a docstring",
     'def f(n):\n    f"{n}"\n    return n\n', 'def f(n):\n    f"{n}!"\n    return n\n'),
)


def test_docstring_stripping_keeps_every_real_change():
    """BOTH ARMS, and the different-code arm first. A comparison that called
    everything equal would satisfy the same-code arm on its own."""
    for label, old, new in DIFFERENT_CODE:
        a, b = lane_select.code_dump(old), lane_select.code_dump(new)
        assert a is not None and b is not None, f"{label}: a fixture does not parse"
        assert a != b, f"{label}: a CODE change was called docstring-only"
    for label, old, new in SAME_CODE:
        a, b = lane_select.code_dump(old), lane_select.code_dump(new)
        assert a is not None and b is not None, f"{label}: a fixture does not parse"
        assert a == b, f"{label}: a docstring or comment change was called a code change"
    assert lane_select.code_dump("def f(:\n") is None, "a file that does not parse must not compare"


def test_a_source_that_is_hashed_at_runtime_is_never_docstring_only():
    """`_byte_lm_impl.py` publishes `source_sha256` over six named sources and
    over itself, so a COMMENT in one of them moves a recorded value. Those
    files are derived from the modules that hash a file, not listed."""
    hashed = lane_select.source_hashed_files()
    assert "python/mojolearn/_byte_lm_impl.py" in hashed, "the module that hashes was not found"
    for rel in ("python/mojolearn/language_model.py", "bindings/_mojolearn_byte_lm.mojo",
                "training/byte_lm.mojo", "python/mojolearn/_byte_lm_config.py"):
        assert rel in hashed, f"{rel} is hashed by _binding_metadata but is not in the derived set"
    for rel in hashed:
        assert not lane_select.docstring_only("HEAD", rel), \
            f"{rel} is hashed at run time and must never be exempt"
    # and a module that hashes ARRAYS, not files, is not swept in
    assert "python/mojolearn/model_selection.py" not in hashed


#: A miniature `identity_break.py`: a constant, a helper, two lanes, and a
#: registration loop, in that order.
HARNESS_BASE = '''TOL = 1


def helper(x):
    return x + TOL


@lane("alpha")
def _alpha():
    return helper(1)


@lane("beta")
def _beta():
    return helper(2)


for name in ("gamma-1", "gamma-2"):
    lane(name)(lambda: helper(3))
'''

NEW_LANE_IN_THE_MIDDLE = HARNESS_BASE.replace(
    '@lane("beta")', '@lane("delta")\ndef _delta():\n    return helper(9)\n\n\n@lane("beta")')

#: Each must return None, meaning every lane. Ordered failure first.
HARNESS_MUST_FALL_BACK = (
    ("the helper changed", HARNESS_BASE.replace("return x + TOL", "return x - TOL")),
    ("a constant changed", HARNESS_BASE.replace("TOL = 1", "TOL = 2")),
    ("the registration loop changed", HARNESS_BASE.replace('"gamma-2"', '"gamma-3"')),
    ("a helper was deleted", HARNESS_BASE.replace("def helper(x):\n    return x + TOL", "pass")),
    ("a new lane AND a new module-level assignment",
     NEW_LANE_IN_THE_MIDDLE.replace("TOL = 1", "TOL = 1\nEXTRA = 2")),
    ("a new lane AND a new helper that shadows a name an existing lane calls",
     NEW_LANE_IN_THE_MIDDLE.replace("TOL = 1", "TOL = 1\n\n\ndef helper(x):\n    return 0")),
    ("a new lane AND a new class, whose body runs when it is defined",
     NEW_LANE_IN_THE_MIDDLE.replace("TOL = 1", "TOL = 1\n\n\nclass Extra:\n    v = 1")),
    ("a new lane AND a new helper with a non-constant default",
     NEW_LANE_IN_THE_MIDDLE.replace(
         "TOL = 1", "TOL = 1\n\n\ndef fresh(x=helper(1)):\n    return x")),
)


def _harness_answer(new_text, old_text=HARNESS_BASE):
    """`harness_lanes` over two texts, with no file and no commit involved."""
    ref, path = "<fake ref>", "<fake harness>"
    lane_select._GIT_SHOW[f"{ref}:{path}"] = old_text
    lane_select._read.cache[path] = new_text
    try:
        return lane_select.harness_lanes(ref, path)
    finally:
        lane_select._GIT_SHOW.pop(f"{ref}:{path}", None)
        lane_select._read.cache.pop(path, None)


def test_the_harness_falls_back_on_anything_that_is_not_a_lane_body():
    """THE ARM THAT MUST FAIL, run first. Every one of these reaches beyond
    the lane it looks like it edits, so none may be narrowed: each answers
    every lane BY RULE (EVERY_LANE, a change every column runs) or is REFUSED
    (None: the miniature's registration loop cannot be placed without the
    imported harness)."""
    for label, text in HARNESS_MUST_FALL_BACK:
        assert _harness_answer(text) in (None, lane_select.EVERY_LANE), \
            f"{label}: the harness narrowed a change that can reach any lane"


def test_an_added_lane_selects_only_that_lane():
    """The defect lane/data-ordering-determinism hit on 2026-09-16: ONE
    additive hunk, no existing lane body touched, and the selector answered
    212 of 212. The old spelling keyed a bare top-level statement by its LINE
    NUMBER, so inserting a lane renumbered everything below it and every key
    changed. The keys are AST dumps now, which have no positions."""
    assert _harness_answer(NEW_LANE_IN_THE_MIDDLE) == ["delta"]

    # the same insertion with a helper that nothing existing names
    with_helper = NEW_LANE_IN_THE_MIDDLE.replace(
        "TOL = 1", "TOL = 1\n\n\ndef fresh(x):\n    return x")
    assert _harness_answer(with_helper) == ["delta"]

    # one existing body edited
    assert _harness_answer(HARNESS_BASE.replace("return helper(1)", "return helper(11)")) == ["alpha"]

    # a comment and a docstring in the harness reach no lane at all
    commented = HARNESS_BASE.replace("def _alpha():", 'def _alpha():\n    """what alpha does."""')
    assert _harness_answer("# a new comment\n" + commented) == []


def test_the_new_narrow_answers_are_narrow_for_the_right_reason():
    """A narrow answer has to name what made it narrow. These two rules are
    the only ones that may call a non-prose path inert, and each prints its
    own sentence."""
    ref = "HEAD"
    sel = lane_select.select(["tools/identity_break.py"], ref=ref)
    assert "harness diff reaches only these lanes" in sel["reasons"]["tools/identity_break.py"] \
        or "docstrings and comments only" in sel["reasons"]["tools/identity_break.py"], \
        f"unexpected reason: {sel['reasons']['tools/identity_break.py']}"
    assert not sel["unattributed"], "the harness against its own HEAD was refused"


#: A path whose blast radius is empty, and the one thing that would change
#: that. `unreachable` is the rule that saved lane/umap-batch-determinism and
#: lane/discarded-atomic-audit from a 212-lane sweep.
def test_a_path_nothing_reaches_selects_nothing():
    """A file no lane's map contains and that nothing a lane reaches NAMES
    cannot move a cell. Written in a temporary directory inside the tree so
    both halves are exercised for real."""
    # The probe paths are asked about without being created: nothing in the
    # tree names them, which is the property tested (the checkout may be read-only).
    src = "armprobedir/armprobesource.mojo"
    fixture = "armprobedir/armprobefixture.bin"
    try:
        lane_select.reset_caches()
        for rel in (src, fixture):
            assert lane_select.unreachable(rel), f"{rel} should be unreachable and is not"

        # THE ARM THAT MUST FALL BACK. A file the map DOES contain now names the
        # source by path and the DIRECTORY by a glob. The fixture is named by
        # nothing but that glob, which is the case a data file a lane reads
        # sits in.
        _manifest_reads(f"\n_ARM_PROBE_SOURCE = {src!r}\n_ARM_PROBE_GLOB = 'armprobedir/' + '*'\n")
        for rel in (src, fixture):
            assert not lane_select.unreachable(rel), \
                f"{rel} is named by a file every lane reaches and was still called unreachable"
    finally:
        lane_select.reset_caches()


def test_a_test_module_is_inert_unless_something_a_lane_reaches_names_it():
    """A test cannot change what a lane computes, which is why
    `_python_files()` leaves `python/mojolearn/tests/` out of the map. The
    selector never acted on that, so every test file read NOT ATTRIBUTABLE and
    sent its lane to the full sweep.

    ONLY FILES A LANE REACHES VOTE (2026-09-21). A pixi task or a tool under
    tools/ that imports a test module does not put it into any lane's process,
    so `tools/transformer_transfer_check.py` importing
    `test_transformer_surface._weights` no longer keeps that module out. THE
    ARM THAT MUST DECLINE is synthesised in a file every lane reaches (the
    manifest), both as a plain name and as a dynamic import string, and in the
    tree `test_tokenizer_surface` is named by the manifest's own gate text."""
    tests = os.path.join(lane_select.ROOT, "python", "mojolearn", "tests")
    names = sorted(n for n in os.listdir(tests) if n.endswith(".py"))
    assert len(names) > 50, "the tests directory is not where this test thinks it is"

    assert lane_select.test_module_inert("python/mojolearn/tests/test_tokenizer_surface.py") is None, \
        "host_surface.py names test_tokenizer_surface in code and it must not be called inert"
    probe = "python/mojolearn/tests/test_host_model_kmeans.py"
    assert lane_select.test_module_inert(probe), f"{probe} should be inert to begin with"
    try:
        # Strings only: the manifest is imported by the selector, and a real
        # import_module call here would run the test module.
        for line in ("_ARM = ('import_module', 'mojolearn.tests.test_host_model_kmeans')",
                     "_ARM = 'test_host_model_kmeans'"):
            _manifest_reads("\n" + line + "\n")
            assert lane_select.test_module_inert(probe) is None, \
                f"a file every lane reaches names {probe} ({line}) and it was still called inert"
    finally:
        lane_select.reset_caches()

    inert = [n for n in names if lane_select.test_module_inert("python/mojolearn/tests/" + n)]
    assert len(inert) > len(names) // 2, \
        f"only {len(inert)} of {len(names)} test modules read inert; the rule stopped firing"

    for rel in ("python/mojolearn/cluster.py", "python/mojolearn/host_surface.py",
                "tools/identity_break.py", "pixi.toml"):
        assert lane_select.test_module_inert(rel) is None, \
            f"{rel} is not a test module and this rule must not touch it"


def test_a_registry_with_no_ref_to_diff_against_selects_every_lane_by_rule():
    """The narrow answer for a registry is read out of a DIFF. With no ref
    there is no diff, so `--lanes-for-paths` on a registry must say every lane
    and say why, rather than looking like the rule failed."""
    sel = lane_select.select(["python/mojolearn/host_surface.py"])
    assert len(sel["lanes"]) == len(lane_select.all_lanes())
    assert "with no ref an addition cannot be read" in sel["reasons"]["python/mojolearn/host_surface.py"]


def test_the_things_a_lane_does_reach_are_never_called_unreachable():
    """The controls. Every one of these is in some lane's closure or is
    resolved by name at load, and calling any of them unreachable would turn a
    real change into nothing affected."""
    for rel in ("cluster/host/kmeans_oracle.mojo", "python/mojolearn/cluster.py",
                "bindings/_mojolearn.mojo", "gemm/host/gemm_oracle.mojo",
                "tools/identity_break.py", "python/mojolearn/host_surface.py",
                "mamba/checks/mamba_fixture.mojo", "embedding/checks/embedding_oracle.mojo",
                "umap/impl/umap.mojo", "core/step_glue.mojo", "bench/oracle.txt",
                "ensemble/decisiontree/batched_levelalgo/split.mojo", "training/byte_lm.mojo"):
        assert not lane_select.unreachable(rel), f"{rel} was called unreachable"


#: A miniature whole-surface registry, and the changes to it that must and
#: must not narrow.
REGISTRY_BASE = '''from .cluster import KMeans
from .density import DBSCAN


class Base:
    pass


class HostDBSCAN(Base):
    _ARRAYS = ("labels_",)


def binary_path():
    return "x"


FORMATS = {
    "mojolearn-dbscan-1": {"DBSCAN": HostDBSCAN},
}
'''

REGISTRY_ADDITIVE = '''from .cluster import KMeans
from .density import DBSCAN


class Base:
    pass


class HostDBSCAN(Base):
    _ARRAYS = ("labels_",)


class HostKMeans(Base, KMeans):
    _ARRAYS = ("cluster_centers_",)


def binary_path():
    return "x"


FORMATS = {
    "mojolearn-dbscan-1": {"DBSCAN": HostDBSCAN},
    "mojolearn-kmeans-1": {"KMeans": HostKMeans},
}
'''

#: Each must answer every lane. Ordered so the failing arm runs first.
REGISTRY_MUST_FALL_BACK = (
    ("an entry removed",
     REGISTRY_ADDITIVE.replace('    "mojolearn-dbscan-1": {"DBSCAN": HostDBSCAN},\n', "")),
    ("an existing function body edited",
     REGISTRY_ADDITIVE.replace('    return "x"', '    return "y"')),
    ("an existing class edited",
     REGISTRY_ADDITIVE.replace('    _ARRAYS = ("labels_",)', '    _ARRAYS = ("labels_", "core_")')),
    ("a new bare module-level statement beside the addition",
     REGISTRY_ADDITIVE.replace("FORMATS = {", "SIDE_EFFECT = [n for n in ()]\n\nFORMATS = {")),
    ("a decorated new class",
     REGISTRY_ADDITIVE.replace("class HostKMeans(", "@staticmethod\nclass HostKMeans(")),
    ("a new class whose body runs something",
     REGISTRY_ADDITIVE.replace('    _ARRAYS = ("cluster_centers_",)',
                               "    for _ in range(1):\n        pass")),
    ("an existing key pointed at something else",
     REGISTRY_ADDITIVE.replace('"mojolearn-dbscan-1": {"DBSCAN": HostDBSCAN}',
                               '"mojolearn-dbscan-2": {"DBSCAN": HostDBSCAN}')),
)


def _registry_answer(new_text, old_text=REGISTRY_BASE):
    ref, path = "<fake ref>", "<fake registry>"
    lane_select._GIT_SHOW[f"{ref}:{path}"] = old_text
    lane_select._read.cache[path] = new_text
    try:
        return lane_select.registry_lanes(ref, path)
    finally:
        lane_select._GIT_SHOW.pop(f"{ref}:{path}", None)
        lane_select._read.cache.pop(path, None)


def test_a_registry_change_that_is_not_purely_additive_still_selects_every_lane():
    """THE ARM THAT MUST FAIL, first. A registry names the whole binding
    surface, so anything but a verified addition has to stay wide."""
    for label, text in REGISTRY_MUST_FALL_BACK:
        assert _registry_answer(text) is None, \
            f"{label}: a registry change that is not an addition was narrowed"


def test_an_additive_registry_entry_selects_what_it_names():
    """lane/kmeans-save added an import, a Host class and one FORMATS entry to
    two whole-surface registries and got 212 of 212. An addition is attributed
    through the files that define the names it mentions."""
    answer = _registry_answer(REGISTRY_ADDITIVE)
    assert answer, "a purely additive registry entry was not narrowed at all"
    assert "kmeans" in answer, f"the addition names KMeans and did not select kmeans: {answer[:8]}"
    for unrelated in ("mamba1", "transformer", "tokenizer", "gbdt-rmse"):
        assert unrelated not in answer, \
            f"an addition naming KMeans selected {unrelated}; it is not narrowing"


def test_the_source_hygiene_patterns_still_fire():
    """The discarded-atomic grep lives next door and its own self-test is what
    makes it worth running; a pattern that matches nothing reads exactly like a
    clean tree. `git grep -E` is POSIX ERE and has no `\\s`, which is how the
    first spelling of it passed while checking nothing."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import source_hygiene_check

    assert source_hygiene_check.self_test() == 0, "a source hygiene pattern no longer fires"


# --------------------------------------------------------------------------
# THE INVERSION CHECKS. Everything else here asks whether the map NARROWS
# correctly. These ask whether it can narrow WRONGLY, which is the failure
# that reads as a pass: a lane whose map is missing a file gets a green run
# for a change that moved its bits. They are run over the WHOLE TREE rather
# than against a case list, because the case list is what missed
# `neural_inference.py` for eight months.
# --------------------------------------------------------------------------

def _lane_sets():
    sources, _ = lane_select.lane_sources()
    return sources, lane_select.reverse_map(sources)


def test_every_lane_that_reaches_an_importer_reaches_what_it_imports():
    """INVERSION 1. If F's import-time region imports B then a lane reaching
    F executes B, so lanes(F) must be a subset of lanes(B). A break here means
    the import walk stopped somewhere it should not have.

    THE IMPORT-TIME REGION, NOT THE WHOLE FILE (2026-10-26). The lane map
    reads each file in the region its importers ask for
    (`lane_select._region_closure`), so an import inside a function counts
    for the lanes whose region holds that function, as `_own_walk` has done
    since 2026-10-15. Every lane reaching F runs F's module-level statements
    and the functions they call, and that is the edge set checked here."""
    sources, rev = _lane_sets()
    # A subpackage registry (`models/__init__.py`) is included and not
    # followed, like the enumerators: a name imported from it resolves to the
    # module it is bound from, so the edge is F -> that module, not F -> init.
    sinks = lane_select.enumerator_files() | lane_select._reexport_registries()
    bad = []
    for f in lane_select._python_files():
        if f in sinks:
            continue
        for b in lane_select._region_import_edges(f, frozenset(), narrow_unused=False):
            if b in sinks:
                continue
            missing = rev.get(f, set()) - rev.get(b, set())
            if missing:
                bad.append(f"{f} imports {b}, but {len(missing)} lane(s) reach the importer and "
                           f"not the import, e.g. {sorted(missing)[:4]}")
    assert not bad, "\n  ".join([""] + bad[:6])


def test_every_lane_that_reaches_a_base_reaches_what_extends_it():
    """INVERSION 2, and the one that was broken. If F subclasses or patches a
    class in B then a lane reaching B can run F's override, so lanes(B) must
    be a subset of lanes(F).

    `python/mojolearn/neural_inference.py` defines
    `Mamba1BlockInference(_RecurrentBlockInference, Mamba1Block)`. It IMPORTS
    `_mamba_impl`, so following imports forward never reached it from a mamba
    lane, and the map credited it with `mlp`, `transformer` and
    `transformer-window` while it also serves four mamba and two samba lanes.
    Deleting those wrappers' `forward` overrides is about as load-bearing as
    an edit to that file gets. Reported by lane/stateful-cpu-decoding."""
    sources, rev = _lane_sets()
    bad = []
    for f, targets in lane_select.extenders().items():
        for b in targets:
            missing = rev.get(b, set()) - rev.get(f, set())
            if missing:
                bad.append(f"{f} extends {b}, but {len(missing)} lane(s) reach the base and not "
                           f"the extender, e.g. {sorted(missing)[:4]}")
    assert not bad, "\n  ".join([""] + bad[:6])


def test_the_six_lanes_the_report_named_are_attributed():
    """The worked example, kept as itself. `neural_inference.py` serves the
    mamba and samba lanes and the map must say so."""
    sources, rev = _lane_sets()
    got = rev.get("python/mojolearn/neural_inference.py", set())
    # The mamba lanes left this list on 2026-11-18 (re-recorded in
    # tools/lane_select_reviewed.json): since 76de1ab11d their only edge is the
    # causal connection in `_native_neural_bridge.__getattr__`, through the
    # models/causal_lm.py registry, and this file's import-time code reaches them
    # through `package_import_time_closure`, asserted here instead.
    for lane in ("transformer", "transformer-window"):  # mlp and samba left with MLPInference and SambaInference (2026-12-01)
        assert lane in got, f"neural_inference.py serves {lane} and the map does not say so"
    assert "python/mojolearn/neural_inference.py" in lane_select.package_import_time_closure()
    # BOUND DROPPED 2026-11-05 (was `len(got) < len(sources) // 2`). The file's
    # IMPORT-TIME code runs in every lane: `import mojolearn` imports
    # `_samba_impl.py` (__init__.py), whose module level calls
    # `_native_samba_bridge.connect`, whose `_connect_admission` imports
    # `SambaInference` from this file. The map (427 of 513 on the 2026-11-05
    # CPU leg, through `_training_impl.py` -> `_native_samba_bridge`) is
    # below the truth, not above it; a function-body edit is narrowed per
    # definition by `python_edit_lanes`, not by this file's map.


def test_a_base_everything_inherits_is_not_evidence():
    """The backward edge needs the same sink rule the forward one has.
    `python/mojolearn/_mode.py` is extended by 23 package files against 2 for
    the next most extended, and without excluding it every lane pulled in all
    23: the median file went from 32 lanes to 197."""
    # Counted per EXTENDING FILE, not per base NAME. `_classical_host.py`
    # subclasses four different neighbors classes and is still one file;
    # counting names made this test call `neighbors.py` universal while the
    # implementation, correctly, did not.
    counts = {}
    symbols = lane_select._python_symbols(lane_select._python_files())
    for rel in lane_select._python_files():
        targets = {other for name in lane_select._extends(rel)
                   for other in symbols.get(name, ()) if other != rel}
        for other in targets:
            counts[other] = counts.get(other, 0) + 1
    universal = sorted(r for r, n in counts.items() if n > lane_select.UNIVERSAL_BASE_MAX_EXTENDERS)
    assert universal, "no universal base was found at all; the threshold or the walk is broken"
    edges = lane_select.extenders()
    for rel, targets in edges.items():
        for u in universal:
            assert u not in targets, f"{rel} kept an edge to the universal base {u}"


def test_the_mojo_conformance_inversion_holds_over_the_whole_tree():
    """INVERSION 3, the Mojo side, and the answer is that there is no backward
    edge to follow.

    A Mojo under-attribution is worse than a Python one: a Python miss means a
    lane's door was missed, a Mojo miss means the ARITHMETIC changed and no
    cell was asked about it. The feared shape was a struct conforming to a
    trait that a kernel dispatches on. Measured on this tree: 10 repo traits,
    9 real conformance edges, and lanes(B) == lanes(F) on every one of them,
    23 against 23 and 35 against 35. Mojo conformance is not Python
    subclassing: a conforming struct is reached only when something
    parametrises on the trait AND IS HANDED THAT STRUCT BY NAME, and naming a
    symbol from another file requires importing it, so the forward walk
    already has it.

    PER EXPORT, THE LANE MUST ALSO REACH AN IMPORTER (2026-10-21). The map
    reads a binding per export and the impl module below a thin shell per
    definition, so a lane can reach the declaration B through one export while
    NO file in its map imports the implementation F: autograd/tape.mojo
    reaches the byte LM host lanes through one `_mojolearn_byte_lm` export, and
    nothing those lanes reach imports autograd/layers.mojo, so nothing they run
    can hand BackwardRules a layers struct. The argument above is about the
    lanes that reach a file importing F, and that is what is held: each of
    them reaches F."""
    sources, rev = _lane_sets()
    edges = lane_select.mojo_conformance_edges()
    assert len(edges) >= 5, f"only {len(edges)} conformance edges found; the scan is broken"
    bad = _conformance_misses(sources, rev, edges, lane_select._mojo_imports)
    assert not bad, "\n  ".join([""] + bad[:6])


def _conformance_misses(sources, rev, edges, imports):
    """For each conformance edge (F conforms to a trait declared in B), the
    lanes that reach B and a file importing F (`imports`: file -> the files it
    imports) and not F itself."""
    bad = []
    for f, trait, b in edges:
        missing = {lane for lane in rev.get(b, set()) - rev.get(f, set())
                   if any(f in imports(x) for x in sources[lane] if x.endswith(".mojo"))}
        if missing:
            bad.append(f"{f} conforms to {trait} declared in {b}, but {len(missing)} lane(s) "
                       f"reach the declaration and an importer of the implementation and not the "
                       f"implementation, e.g. {sorted(missing)[:4]}")
    return bad


def test_the_two_mojo_exemptions_are_the_ones_that_were_measured():
    """Both exemptions on the conformance edge are derived, and both split this
    tree exactly. A file with its own `main` is a standalone program; all the
    files that conform to a repo trait purely to TEST it have one and none of
    the shipped implementations does. And the conforming file must actually
    IMPORT the declaration: `core/philox.mojo` and `mamba/host/gen/philox.mojo`
    each declare their OWN `U32Stream` and neither imports the other, so
    matching by trait name alone invented an edge and claimed 80 missing
    lanes."""
    # Three checks/ mains became registered `run_checks` modules (d670f88186) and then, on purpose,
    # standalone `TestSuite` programs again (ts-b9 915d27f92c: each has `def main()` running
    # `TestSuite.discover_tests`), so they are back under the exemption, and they must still reach no
    # lane: a test that conforms to a trait is not an implementation of it.
    _, rev = _lane_sets()
    for rel in ("ensemble/checks/core_primitives_check.mojo", "ensemble/checks/philox_check.mojo",
                "checks/feature_tensor_check.mojo", "checks/newton_walker_check.mojo",
                "checks/pointwise_loop_check.mojo"):
        assert lane_select.is_standalone_program(rel), \
            f"{rel} was a standalone program and is not any more; the exemption needs re-deriving"
        if rel.startswith("checks/"):
            assert not rev.get(rel), f"{rel} is a standalone check and reaches lanes {sorted(rev[rel])[:5]}"
    for rel in ("gbdt/methods/kernel/pointwise_hist2_one_byte_7bit.mojo",
                "gbdt/methods/leaves_estimation/pointwise_oracle.mojo",
                "core/philox.mojo", "mamba/host/gen/philox.mojo"):
        assert not lane_select.is_standalone_program(rel), \
            f"{rel} became a standalone program; it would now be exempted wrongly"
    a, b = "core/philox.mojo", "mamba/host/gen/philox.mojo"
    assert b not in lane_select._mojo_imports(a) and a not in lane_select._mojo_imports(b), \
        "the two philox files now import each other, so the name collision is a real edge"
    pairs = {(f, b) for f, _t, b in lane_select.mojo_conformance_edges()}
    assert (a, b) not in pairs and (b, a) not in pairs, \
        "the philox name collision is back in the conformance graph"


def test_a_mojo_file_something_imports_is_never_unreachable():
    """A Mojo import is a compile-time fact and does not need the corpus to be
    believed. `ensemble/forest_inference_model.mojo` is imported by
    `bindings/forest_inference_binding_door.mojo`, which is ITSELF outside the map,
    so nothing in the corpus named either and the model file read "nothing
    reaches it" while being part of a shipped binding's tree. An importer that
    is a standalone program still does not count, which is what keeps three
    new check files that import each other unreachable."""
    for rel in ("ensemble/forest_inference_model.mojo", "ensemble/forest_inference_pool.mojo"):
        assert lane_select._mojo_importers(rel), f"{rel} is imported by nothing; pick a new case"
        assert lane_select.unreachable(rel) is None, \
            f"{rel} is imported by a non-program and was still called unreachable"


# --------------------------------------------------------------------------
# THE ADVERSARIAL PASS, 2026-09-16. Everything above asks whether a rule
# narrows when it should. These ask the question that costs a defect rather
# than an afternoon: can a rule be made to report a NARROW answer for a change
# that genuinely moves a cell. Four could. Each attack is kept beside the
# control it must not break, because a fix that refuses everything passes the
# attack and destroys the rule.
# --------------------------------------------------------------------------

def _harness_answer_pair(old, new):
    ref, path = "<fake ref>", "<fake harness>"
    lane_select._GIT_SHOW[f"{ref}:{path}"] = old
    lane_select._read.cache[path] = new
    try:
        return lane_select.harness_lanes(ref, path)
    finally:
        lane_select._GIT_SHOW.pop(f"{ref}:{path}", None)
        lane_select._read.cache.pop(path, None)


def test_a_lane_carrying_a_second_decorator_is_not_a_lane_body():
    """ATTACK. `@mutate_everything` above `@lane("beta")` was admitted as one
    new lane. The other decorator RUNS at import and can touch a fixture
    table, a registry or another lane's defaults."""
    base = '@lane("alpha")\ndef _alpha():\n    return 1\n'
    attacked = base + '\n\n@mutate_everything\n@lane("beta")\ndef _beta():\n    return 2\n'
    assert _harness_answer_pair(base, attacked) is None, \
        "a new lane carrying a second decorator was narrowed"
    plain = base + '\n\n@lane("beta")\ndef _beta():\n    return 2\n'
    assert _harness_answer_pair(base, plain) == ["beta"], \
        "the fix broke the ordinary added lane, which is the whole point of the rule"


def test_two_registry_keys_that_are_the_same_value_are_not_an_addition():
    """ATTACK. `"mojolearn-dbscan-" + "1"` beside `"mojolearn-dbscan-1"` is a
    different EXPRESSION and the same VALUE, so the later entry overrides the
    earlier one and an existing lane's dispatch moves. It was admitted as an
    addition."""
    base = 'FORMATS = {\n    "mojolearn-dbscan-1": {"DBSCAN": HostDBSCAN},\n}\n'
    attacked = base.replace("}\n", '    "mojolearn-dbscan-" + "1": {"DBSCAN": HostOther},\n}\n')
    assert _registry_answer(attacked, base) is None, \
        "a key equal in value to an existing one was admitted as an addition"
    genuine = base.replace("}\n", '    "mojolearn-kmeans-1": {"KMeans": HostKMeans},\n}\n')
    answer = _registry_answer(genuine, base)
    assert answer and "kmeans" in answer, \
        "the fix broke the ordinary additive entry, which is the whole point of the rule"


def test_a_test_module_named_any_way_at_all_is_not_inert():
    """ATTACK. `importlib.import_module('mojolearn.tests.test_host_model_kmeans')`
    is invisible to an import-statement regex, and the module was called
    inert. The NAME is searched now, anywhere outside the tests directory, so
    a dynamic import, a `python -m` line and a bare mention all count. That
    cost 33 modules of narrowing (124 of 125 down to 91 of 125) and is the
    right trade: over-firing here costs a sweep, under-firing costs a defect."""
    target = "python/mojolearn/tests/test_host_model_kmeans.py"
    try:
        lane_select.reset_caches()
        assert lane_select.test_module_inert(target), f"{target} should be inert to begin with"
        _manifest_reads("\n_DYN = __import__('importlib').import_module("
                        "'mojolearn.tests.test_host_model_kmeans')\n")
        assert lane_select.test_module_inert(target) is None, \
            "a test module imported dynamically by string was still called inert"
    finally:
        lane_select.reset_caches()


def test_a_directory_named_without_its_slash_still_counts():
    """ATTACK. `os.path.join('armprobedir', name + '.bin')` names the
    directory without ever writing a slash, so the path tokens saw nothing and
    a file in it was called unreachable. Path-building calls are read
    STRUCTURALLY, not as text, because the bare word `umap` is also a package
    module and a family-table entry and matching those would send every new
    file under `umap/` to a sweep."""
    rel = "armprobedir/armprobefixture.bin"     # asked about, never created
    try:
        lane_select.reset_caches()
        assert lane_select.unreachable(rel), f"{rel} should be unreachable to begin with"
        _manifest_reads("\nimport os as _o\n_ARM = _o.path.join('armprobedir', 'x' + '.bin')\n")
        assert lane_select.unreachable(rel) is None, \
            "a directory handed to os.path.join without a slash did not count as naming it"
    finally:
        lane_select.reset_caches()


def test_no_docstring_is_read_back_at_run_time():
    """The docstring rule rests on nothing consuming a docstring as a VALUE.
    That is an absence claim, so it is checked rather than assumed: the only
    `__doc__` in the package and the harness are ASSIGNMENTS in the kde, knn,
    radius, gp and gmm registration loops, which are code and survive the
    strip, plus argparse help. A docstring copied straight into another
    docstring (exceptions.py builds the scikit-learn NotFittedError bridge
    with `type(..., {"__doc__": NotFittedError.__doc__})`, f436729ea) stays
    documentation: it is read only to become a `__doc__`, never a value.
    Since 81a34c4e5 the bridge class is built natively: the doc rides in the
    native context as a keyword (`not_fitted_doc=NotFittedError.__doc__`) and
    bindings/classical_exceptions_door.mojo stores it as the class's `__doc__`. A
    keyword is a doc copy only when every native read of that context key is
    such a store."""
    from boundary_keys_plain import plain
    mojo_texts = []
    for d in ("bindings", "core"):
        for root, _dirs, files in os.walk(os.path.join(lane_select.ROOT, d)):
            # The by-name form (tools/boundary_keys_plain.py): a converted door
            # reads `py_item(context, nk[].k_<key>)` where it read `context["<key>"]`.
            mojo_texts += [plain(os.path.join(root, f), open(os.path.join(root, f), errors="replace").read())
                           for f in files if f.endswith(".mojo")]

    def native_doc_key(key):
        # A store as `__doc__`, or an admission that the doc is a str: the
        # second reads the docstring's PRESENCE, which `docstring_only` holds
        # fixed (a deleted or added docstring is never docstring-only), so
        # its text still reaches nothing but a `__doc__`.
        reads = [m.group(0) for text in mojo_texts
                 for m in re.finditer(r'[^\n]*context\["%s"\][^\n]*' % re.escape(key), text)]
        store = r'py_setitem\(\s*\w+\s*,\s*"__doc__"\s*,\s*context\["%s"\]\s*\)' % re.escape(key)
        admit = r'py_type\(\s*context\["%s"\]\s*\)\s+is\s+not\s+\w+\.str\b' % re.escape(key)
        return bool(reads) and any(re.search(store, r) for r in reads) and all(
            re.search(store, r) or re.search(admit, r) for r in reads)

    def doc_to_doc(node, parents):
        parent = parents.get(node)
        if isinstance(parent, ast.keyword) and parent.value is node and parent.arg:
            return native_doc_key(parent.arg)
        if isinstance(parent, ast.Dict):
            return any(v is node and isinstance(k, ast.Constant) and k.value == "__doc__"
                       for k, v in zip(parent.keys, parent.values))
        if isinstance(parent, ast.Assign) and parent.value is node:
            return all(isinstance(t, ast.Attribute) and t.attr == "__doc__" for t in parent.targets)
        return False

    bad = []
    pkg = os.path.join(lane_select.ROOT, lane_select.PKG)
    paths = [os.path.join(pkg, n) for n in sorted(os.listdir(pkg)) if n.endswith(".py")]
    paths.append(os.path.join(lane_select.ROOT, lane_select.HARNESS))
    for path in paths:
        tree = lane_select._parse(os.path.relpath(path, lane_select.ROOT))
        tree = tree or ast.Module(body=[], type_ignores=[])
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "__doc__" \
                    and isinstance(node.ctx, ast.Load) and not doc_to_doc(node, parents):
                bad.append(f"{os.path.relpath(path, lane_select.ROOT)}:{node.lineno}")
    assert not bad, ("a docstring is READ as a value, so a docstring-only change can reach it: "
                     f"{bad[:5]}")


# ---------------------------------------------------------------- 2026-09-21
# The rules that took the 0.8.12 Apple pass's 148 NOT ATTRIBUTABLE paths down
# to a handful. Each is tested twice: once where it narrows, and once where a
# path that CAN reach lane arithmetic must still widen.

def _with_fake(path, new_text, old_text=None, ref="<fake ref>"):
    lane_select._read.cache[path] = new_text
    if old_text is not None:
        lane_select._GIT_SHOW[f"{ref}:{path}"] = old_text
    return ref


def _drop_fake(path, ref="<fake ref>"):
    lane_select._read.cache.pop(path, None)
    lane_select._GIT_SHOW.pop(f"{ref}:{path}", None)


def test_a_build_script_selects_the_lanes_of_the_binding_it_compiles():
    """bindings/build_svm.sh compiles bindings/_mojolearn_svm.mojo, so it
    selects exactly the lanes that reach that source, not every lane."""
    sources, _ = lane_select.lane_sources()
    rev = lane_select.reverse_map(sources)
    sel = lane_select.select(["bindings/build_svm.sh"], ref="HEAD")
    assert not sel["unattributed"], sel["reasons"]
    want = rev["bindings/_mojolearn_svm.mojo"]
    assert want and set(sel["lanes"]) == want, "the build script did not select its binding's lanes"
    assert len(want) < len(sources), "the svm binding is reached by every lane; the case proves nothing"


def test_a_build_script_whose_source_is_not_literal_is_refused():
    """THE ARM THAT MUST NOT NARROW. A `mojo build` line whose source is a
    variable cannot be attributed, and a build script is lane arithmetic: the
    path is refused by name (never widened, never dropped)."""
    path = "bindings/build_armprobe.sh"
    _with_fake(path, 'src=bindings/_mojolearn_svm.mojo\npixi run mojo build "$src" -o x.so\n')
    try:
        assert lane_select.build_script_roots(path) is None
        sel = lane_select.select([path], ref="HEAD")
        assert path in sel["unattributed"] and not sel["lanes"], sel["reasons"]
    finally:
        _drop_fake(path)


def test_pixi_tasks_are_inert_and_a_dependency_is_every_lane():
    base = '[workspace]\nname = "x"\n\n[tasks]\na = "echo a"\n\n[dependencies]\nmax = "==26.5.0"\n'
    tasks = base.replace('a = "echo a"', 'a = "echo a"\nb = "echo b"  # a new task')
    dep = base.replace("26.5.0", "26.6.0")
    try:
        ref = _with_fake("pixi.toml", tasks, base)
        sel = lane_select.select(["pixi.toml"], ref=ref)
        assert not sel["unattributed"] and not sel["lanes"], sel["reasons"]
        assert "task tables" in sel["reasons"]["pixi.toml"]
        ref = _with_fake("pixi.toml", dep, base)
        sel = lane_select.select(["pixi.toml"], ref=ref)
        assert "pixi.toml" in sel["every_rules"], "a dependency change in pixi.toml must select every lane"
        assert len(sel["lanes"]) == len(lane_select.all_lanes())
    finally:
        _drop_fake("pixi.toml")


def test_native_code_the_package_loads_selects_the_loaders_lanes():
    """stage.py is a Python file outside the package that no lane imports, and
    it still compiles the library `_portable_math.py` loads. It must never be
    called unreachable."""
    sources, _ = lane_select.lane_sources()
    rev = lane_select.reverse_map(sources)
    for path in ("packaging/portable_math/stage.py", "packaging/portable_math/portable_math.c"):
        # No ref: against HEAD an unchanged file is "docstrings only" first.
        sel = lane_select.select([path])
        assert not sel["unattributed"] and set(sel["lanes"]) == rev["python/mojolearn/_portable_math.py"], \
            f"{path}: {sel['reasons']}"
        assert "native code" in sel["reasons"][path]


def test_a_tool_named_only_by_a_literal_join_is_unreachable():
    """`join(base, "tools", "identity_break.py")` names one file; it does not
    walk tools/. A leg script nothing names is unreachable, a helper a build
    script runs is not, and a tool a lane's file imports is not."""
    assert lane_select.unreachable("tools/gemm_remote_leg.sh"), "a rental leg script should be unreachable"
    assert lane_select.unreachable("tools/with_build_lock.sh") is None, \
        "bindings/build_preprocessing.sh execs tools/with_build_lock.sh; it is a build input"
    assert lane_select.unreachable("tools/identity_trace_diff.py") is None, \
        "the package names identity_trace_diff.py and it must stay reachable"


def test_a_directory_walk_under_tools_still_widens():
    """THE ARM THAT MUST WIDEN: a join whose tail is a variable walks the
    directory, so everything in it stays reachable."""
    try:
        _manifest_reads("\nimport os as _o\n_ARM = lambda n: _o.path.join('tools', n)\n")
        assert lane_select.unreachable("tools/gemm_remote_leg.sh") is None, \
            "a variable join under tools/ did not count as walking it"
    finally:
        lane_select.reset_caches()


def test_a_mojo_program_nothing_imports_is_unreachable_and_an_imported_one_is_not():
    # attention_v2_forward_bench.mojo was the example until MOJOLEARN_IDN_ATTN_SOFTMAX=2 was deleted 2026-10-10.
    assert lane_select.unreachable("gemm/checks/gemm_wide_split_probe.mojo"), \
        "a probe program no Mojo file imports should be unreachable"
    assert lane_select.unreachable("mamba/checks/mamba_fixture.mojo") is None, \
        "mamba_fixture.mojo is in lanes' closures and must never be unreachable"
    assert lane_select.unreachable("glm/host/qn_oracle.mojo") is None


def test_package_modules_the_verifier_alone_uses_are_unreachable():
    """`_verify_graph.py` runs from `python -m mojolearn verify-graph`, never in a lane.
    The controls: `_mode.py`, which every lane imports, and a package module
    that only `__init__.py` imports, whose top level runs in every lane."""
    # The verifier's extended captures are imported by the cell worker's "extended" action and by
    # `verify --all`'s driver and report (VERIFICATION_DOORS, 2026-11-26); the worker's other imports stay.
    worker, extended = (os.path.join(lane_select.PKG, n) for n in ("_verify_worker.py", "_verify_extended.py"))
    assert extended not in lane_select._python_imports(worker)
    assert os.path.join(lane_select.PKG, "_verify_all.py") in lane_select._python_imports(worker), \
        "the door dropped another import of execute"
    assert lane_select.unreachable("python/mojolearn/_verify_graph.py")
    # verify_reference/table.json is reachable: the verifier's reference reader names it (below), and lanes reach
    # that reader. Pinned to its namers; another namer, or a new walker of the directory, fails here.
    table = "python/mojolearn/verify_reference/table.json"
    # two files a lane reaches do name it, and are pinned: python/mojolearn/_identity.py writes the path as the
    # `record` label of the identity comparison's evidence (extra = dict(record="verify_reference/table.json")),
    # and python/mojolearn/_verify_reference.py reads it (TABLE_NAME = "table.json", line 334). Any other namer
    # fails here.
    known = {"python/mojolearn/_identity.py", "python/mojolearn/_verify_reference.py"}
    for token in (table, "verify_reference/table.json", "table.json"):
        namers = set(lane_select._named_by_the_corpus(token, skip={table}) or ())
        assert namers <= known, f"a file a lane reaches names {token}: {sorted(namers - known)}"
    # so the table stays reachable through its reader, not through a walked directory: no file a lane reaches
    # joins verify_reference with a variable tail (w3-integrate-24 read _joined_with as []; the composed_cases.py
    # walker tool-reds-2 named is not one)
    assert lane_select.unreachable(table) is None
    assert sorted(lane_select._joined_with("verify_reference", skip={table})) == []
    assert lane_select.unreachable("python/mojolearn/_mode.py") is None
    closure = lane_select._package_import_closure()
    only_init = sorted(f for f in lane_select._python_imports(os.path.join(lane_select.PKG, "__init__.py"))
                       if f in closure)
    assert only_init, "__init__.py imports nothing the closure holds; the control is gone"
    for rel in only_init:
        assert lane_select.unreachable(rel) is None, f"{rel} runs at `import mojolearn` and was called unreachable"


def test_the_check_method_is_a_verification_door_and_nothing_else():
    """`estimator.check(X)` (`CheckMixin.check`, a base of every estimator) imports the verifier
    (`_verify_check` -> `_check_both` -> `_verify_all`) in its body. No lane runs it, so that one
    import is not a lane edge (lane_select.VERIFICATION_DOORS); before the rule every lane reached the
    verifier and the harness, and five tests of this file failed on 2874db9898.
    THE ARM THAT MUST WIDEN: any other import added to the same def is still an edge."""
    mode = os.path.join(lane_select.PKG, "_mode.py")
    door = os.path.join(lane_select.PKG, "_verify_check.py")
    harness = os.path.join(lane_select.PKG, "_verify_all.py")
    text = lane_select._read(mode)
    anchor = "        from ._verify_check import check, format_check\n"
    assert text.count(anchor) == 1, "CheckMixin.check no longer imports the door this rule names; update it"
    lane_select.reset_caches()
    try:
        assert door not in lane_select._python_imports(mode)
        assert door not in lane_select._region_import_edges(mode, {"CheckMixin"}, narrow_unused=False)
        lane_select.reset_caches()
        lane_select._read.cache[mode] = text.replace(anchor, anchor + "        from ._verify_all import load_harness\n")
        assert harness in lane_select._python_imports(mode), "another import in the door was dropped"
        assert harness in lane_select._region_import_edges(mode, {"CheckMixin"}, narrow_unused=False)
        lane_select.reset_caches()
        saved = lane_select.VERIFICATION_DOORS.pop(mode)
        try:
            assert door in lane_select._python_imports(mode), "the rule is not what removed the edge"
        finally:
            lane_select.VERIFICATION_DOORS[mode] = saved
    finally:
        lane_select.reset_caches()


def test_a_package_module_named_by_a_lane_file_stays_reachable():
    """THE ARM THAT MUST WIDEN for the package rule: a dynamic import string in
    a file every lane reaches."""
    probe = "python/mojolearn/_verify_graph.py"
    assert lane_select.unreachable(probe), "the probe must start unreachable"
    try:
        _manifest_reads("\n_ARM = 'mojolearn._verify_graph'\n")
        assert lane_select.unreachable(probe) is None
    finally:
        lane_select.reset_caches()


LANE_PROSE_BASE = HARNESS_BASE.replace(
    "TOL = 1", 'TOL = 1\nNOTES = {\n    "alpha": "why alpha changed",\n    "beta": "why beta changed",\n}')


def test_a_lane_keyed_prose_table_selects_the_lanes_it_names():
    reworded = LANE_PROSE_BASE.replace("why alpha changed", "why alpha changed, said better")
    assert _harness_answer(reworded, LANE_PROSE_BASE) == ["alpha"]
    only_beta = LANE_PROSE_BASE.replace('    "alpha": "why alpha changed",\n', "")
    assert _harness_answer(LANE_PROSE_BASE, only_beta) == ["alpha"], "an added entry names its lane"
    # A lane registered by a loop (gamma-1) is not a lane body the harness
    # reader can see, so a key naming it widens rather than guessing.
    looped = LANE_PROSE_BASE.replace('    "beta": "why beta changed",\n',
                                     '    "beta": "why beta changed",\n    "gamma-1": "new",\n')
    assert _harness_answer(looped, LANE_PROSE_BASE) is None


def test_a_lane_keyed_table_that_is_not_prose_still_widens():
    """THE ARMS THAT MUST WIDEN: a value that computes, a key that is not a
    lane, and a removed entry."""
    computed = LANE_PROSE_BASE.replace('"why alpha changed"', "helper(1)")
    assert _harness_answer(computed, LANE_PROSE_BASE) is None
    stray = LANE_PROSE_BASE.replace('    "beta": "why beta changed",\n',
                                    '    "beta": "why beta changed",\n    "not-a-lane": "x",\n')
    assert _harness_answer(stray, LANE_PROSE_BASE) is None
    removed = LANE_PROSE_BASE.replace('    "beta": "why beta changed",\n', "")
    assert _harness_answer(removed, LANE_PROSE_BASE) is None
    both = LANE_PROSE_BASE.replace("why alpha changed", "x").replace("return x + TOL", "return x - TOL")
    assert _harness_answer(both, LANE_PROSE_BASE) is None


def test_a_failed_diff_refuses_instead_of_selecting_nothing():
    try:
        lane_select.changed_paths("no-such-ref-armprobe")
    except SystemExit as exc:
        assert "REFUSING" in str(exc)
    else:
        raise AssertionError("a diff against a missing ref returned a path list")


def _main():
    failures, pending = 0, 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                if getattr(fn, "_pending_precision", None):
                    failures += 1
                    print(f"XPASS (strict) {name}: remove the resolved precision-debt marker")
                else:
                    print(f"PASS {name}")
            except AssertionError as exc:
                reason = getattr(fn, "_pending_precision", None)
                if reason and isinstance(exc, _UnprovedPrecision):
                    pending += 1
                    print(f"XFAIL precision {name}: {reason}; {exc}")
                else:
                    failures += 1
                    print(f"FAIL {name}: {exc}")
    print(f"{'OK' if not failures else 'FAILED'}: {failures} failure(s), {pending} expected precision failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_main())


# --------------------------------------------------------------------------
# THE FORWARD WALK LOST A SHIPPED SURFACE, 2026-09-16 (lane/lane-map-census).
# `ensemble/forest_inference.mojo` is imported by `bindings/_mojolearn_rf.mojo`
# and `bindings/_mojolearn_trees.mojo` and was in NO lane's map. It is not a
# backward edge and it is not correct as is: the shipped `_mojolearn_rf.so`
# carries that file's Metal kernels as the AIR blobs
# `core_forest_inference_forest_g...` and `core_forest_inference_forest_v...`
# (over python/mojolearn/identical/, where all 17 bindings exist, they are in
# _mojolearn_rf.so and _mojolearn_trees.so and in NEITHER of the other 15; the
# first control named three .so that do not exist, so `strings` failed and its
# empty output read exactly like a clean probe),
# and a `RandomForestClassifier(..., inference_engine="parallel_groves")`,
# which is exactly what `@lane("rf-clf-balanced-parallel")` builds, was
# measured calling `forest_prepare_gpu`, `forest_predict_resident_reuse_gpu`
# and `forest_release_gpu` on Metal while the sequential control called
# `rf_predict_proba` and none of the three. Three separate rules each hid it,
# and each is pinned below beside the case that must STAY narrow.
# --------------------------------------------------------------------------

FOREST_INFERENCE_LANES = ("rf-clf", "rf-clf-balanced-parallel", "rf-reg",
                          "et-clf", "et-reg", "et-reg-bootstrap-parallel")


def test_a_shipped_inference_file_is_in_the_map_of_the_lanes_that_run_it():
    """`ensemble/forest_inference.mojo` carries the forest prediction kernels the
    rf and trees bindings launch. A change to it can move those lanes' bits,
    so they must be named. THE FAILING SIDE: before the three fixes below the
    reverse map held this file under NO lane at all."""
    rev = lane_select.reverse_map()
    for rel in ("ensemble/forest_inference.mojo", "ensemble/forest_inference_model.mojo",
                "bindings/forest_inference_binding_door.mojo"):
        lanes = rev.get(rel, set())
        assert lanes, f"{rel} is a shipped forest inference source and is in no lane's map"
        missing = [lane for lane in FOREST_INFERENCE_LANES if lane not in lanes]
        assert not missing, f"{rel} does not name the lanes that run it: {missing}"


def test_a_mojo_import_resolves_against_the_importing_files_own_directory():
    """Every binding is built `-I . -I bindings` (bindings/build_rf.sh:123),
    so `bindings/_mojolearn_rf.mojo` writing `from forest_inference_binding
    import ...` means `bindings/forest_inference_binding_door.mojo`.

    THE FAILING SIDE, run here rather than asserted: resolving against the
    repository root ALONE finds no such file, and the import is dropped as one
    of the toolchain's own."""
    rel = "bindings/_mojolearn_rf.mojo"
    assert "bindings/forest_inference_binding_door.mojo" in lane_select._mojo_imports(rel), \
        "the sibling import the build's -I bindings resolves is not in the map"

    def root_only(dotted, _rel, _names=()):
        parts = dotted.split(".")
        return {c for c in (os.path.join(*parts) + ".mojo",
                            os.path.join(*parts, "__init__.mojo"))
                if os.path.exists(os.path.join(lane_select.ROOT, c))}

    keep = lane_select._mojo_module_files
    lane_select._mojo_module_files = root_only
    try:
        lane_select.reset_caches()
        blind = lane_select._mojo_imports(rel)
        assert "bindings/forest_inference_binding_door.mojo" not in blind, \
            ("root-only resolution still found the sibling import, so this test "
             "cannot fail and is not a check")
        assert "core/hostptr.mojo" in blind, \
            "root-only resolution lost an ordinary root import too; the arm is not clean"
    finally:
        lane_select._mojo_module_files = keep
        lane_select.reset_caches()

    # ... and it must not invent an edge out of the toolchain's own modules.
    assert not [c for c in lane_select._mojo_module_files("max.gpu.host", rel)], \
        "a toolchain module resolved to a file in this tree"


def test_a_parametrized_def_function_is_still_an_export():
    """`def_function[forest_prepare_gpu_binding[True]]("forest_prepare_gpu")`
    is the ordinary spelling in the forest bindings. Requiring a bare
    identifier dropped 35 exports across five bindings, among them the FIT
    entry points `rf_classifier_fit_export` and `et_classifier_fit`.

    A dropped export is not a wide answer. The lane still HITS other exports,
    so the per-export branch runs and the dropped export's whole tree is
    simply absent."""
    rf = lane_select._binding_exports("bindings/_mojolearn_rf.mojo")
    trees = lane_select._binding_exports("bindings/_mojolearn_trees.mojo")
    for name in ("rf_classifier_fit_export", "rf_regressor_fit_export", "forest_prepare_gpu",
                 "forest_predict_resident_reuse_gpu", "forest_release_gpu"):
        assert name in rf, f"{name} is registered in _mojolearn_rf.mojo and is not an export"
    for name in ("et_classifier_fit", "et_regressor_fit", "forest_prepare_gpu"):
        assert name in trees, f"{name} is registered in _mojolearn_trees.mojo and is not an export"
    # THE FAILING SIDE: the old pattern, run here, must miss them.
    text = lane_select._read("bindings/_mojolearn_rf.mojo")
    old = {m.group(2) for m in re.finditer(
        r"def_function\[\s*([A-Za-z0-9_]+)\s*\]\s*\(\s*\"([A-Za-z0-9_]+)\"", text)}
    assert "rf_classifier_fit_export" not in old, \
        "the old pattern already found the parametrized export; this test cannot fail"
    # It must still be an export NAME, never the impl, that lands in the map.
    assert "forest_prepare_gpu_binding" not in rf, "the impl name leaked in as an export"


def test_an_export_reaches_what_its_impl_reaches():
    """An export reaches a Mojo file two ways the body scan used to miss, and
    both are the ordinary spelling here:

    * the impl is IMPORTED, not defined in the binding. `forest_prepare_gpu`
      is `forest_prepare_gpu_binding` from bindings/forest_inference_binding_door.mojo,
      so `blocks.get` returned "" and the export contributed nothing;
    * the impl calls a file-local helper which is where the imported symbol
      appears. `rf_classifier_fit_shard_binding` calls `_rf_classifier_fit`,
      and only that helper names `upload_forest_x`.
    """
    src = "bindings/_mojolearn_rf.mojo"
    blocks = lane_select._mojo_blocks_for(src)
    syms = lane_select._mojo_import_symbols(src)
    exports = lane_select._binding_exports(src)

    # the imported impl
    assert exports["forest_prepare_gpu"] not in blocks, \
        "forest_prepare_gpu's impl is defined in the binding now; pick a new case"
    assert "bindings/forest_inference_binding_door.mojo" in syms.get(exports["forest_prepare_gpu"], set()), \
        "the imported impl does not resolve to the file that defines it"

    # the file-local helper (the case moved with the fit boundary split: the shard export now calls the
    # parametric helper `_rf_fit_py[...]`, and only that helper names the imported `forest_fit_args_py`)
    impl = exports["rf_classifier_fit_shard"]
    assert "forest_fit_args_py" not in blocks[impl], \
        "the export's own body names it now; pick a new case"
    assert "_rf_fit_py[" in blocks[impl], "the helper call moved; pick a new case"
    assert "forest_fit_args_py" in blocks["_rf_fit_py"], "the helper moved"
    assert "bindings/forest_fit_boundary_unpack.mojo" in syms["forest_fit_args_py"]


def test_native_door_walk_preserves_required_dependencies():
    """Check required edges and named membership, not a historical global
    ceiling on files shared by every lane. Native owners added real shared
    imports; a file-count ceiling cannot distinguish those from parser bugs.
    Synthetic caller/non-caller controls below test narrowing independently.
    """
    rev = lane_select.reverse_map()
    for path, target, required in _NUMERICAL_PRECISION_COUNTS:
        _required_numerical_selection(path, target, required)
    _assert_reviewed_membership(rev, "ensemble/forest_inference.mojo")
    # __init__ imports _samba_impl, whose import-time native connection imports
    # neural_inference. The new import-region attribution sees those additional
    # callers; they are not numerical call-graph widening.
    _assert_reviewed_membership(rev, "python/mojolearn/neural_inference.py",
                               allow_import_time_growth=True)
    # Every lane's Array/user-object setup retains these actual native owners.
    exports = lane_select._binding_exports("bindings/_mojolearn_tokenizer_host.mojo")
    assert {"array_native_call", "user_objects_native_call"} <= set(exports)
    assert "array_native_call" in lane_select._read("python/mojolearn/_array.py")
    assert "user_objects_native_call" in lane_select._read("python/mojolearn/_user_objects.py")
    expected = {"bindings/array_native_door.mojo", "bindings/native_buffer_owner_pack.mojo",
                "bindings/native_loaded_module_door.mojo", "bindings/py_typed_call.mojo",
                "bindings/user_objects_native_door.mojo", "bindings/py_attr.mojo"}
    assert expected <= lane_select._mojo_closure(["bindings/array_native_door.mojo",
                                                "bindings/user_objects_native_door.mojo"])


# --------------------------------------------------------------------------
# THE CENSUS AT 3, READ BY A PERSON (lane/lane-map-census, 2026-09-16). Two of
# the 60 entries were not narrow files. They were a case-insensitive
# filesystem and a public door that no lane walked through.
# --------------------------------------------------------------------------

def test_a_package_module_is_resolved_from_the_listing_not_the_filesystem():
    """`_python_imports` asks whether a name a file imports is itself a
    package module, and an imported name is often a CLASS. On a
    case-insensitive checkout `os.path.exists` answers yes to
    python/mojolearn/UMAP.py for `from ._umap_impl import UMAP` and to
    python/mojolearn/HDBSCAN.py for `HDBSCAN`. Neither path is tracked; the
    map carried two files that exist only on that laptop, HDBSCAN.py holding
    24 lanes, and on a Linux box the same map is a different map."""
    tracked = set(lane_select.tracked_files())
    rev = lane_select.reverse_map()
    for phantom, real in (("python/mojolearn/UMAP.py", "python/mojolearn/umap.py"),
                          ("python/mojolearn/HDBSCAN.py", "python/mojolearn/hdbscan.py")):
        assert real in tracked, f"{real} is the tracked spelling; pick a new case"
        assert phantom not in tracked, f"{phantom} is tracked now; pick a new case"
        assert phantom not in rev, \
            f"{phantom} is in the map and is not a file this repository has"
        assert rev.get(real), f"{real} is the real public door and is in no lane's map"
    # THE FAILING SIDE, only where the filesystem can produce it.
    if os.path.exists(os.path.join(lane_select.ROOT, "python/mojolearn/UMAP.py")):
        assert os.path.join(lane_select.PKG, "UMAP.py") not in lane_select._python_files(), \
            "the listing itself is case-folding, so this test cannot fail"


def test_an_aliased_mojo_import_is_recorded_under_the_name_the_body_uses():
    """`bindings/_mojolearn_metrics.mojo:56` is
    `from umap.estimator import fit_transform as umap_fit_transform`, and
    `umap_fit_transform_binding` calls `umap_fit_transform`. Recording the
    ORIGINAL name made the per-export body scan search for
    `\\bfit_transform\\b`, which does not match inside `umap_fit_transform`
    because the underscore before `fit` is a word character. The whole umap
    tree was therefore invisible to the scan, and reached the `umap` lane only
    because the metrics HOST family happens to list umap/graph.mojo among its
    host modules. `par-graph-umap`, which runs the same fit across devices and
    is not in that family, was credited with none of it.

    THE CASE MOVED: the UMAP export now takes typed native words and imports
    no umap alias. The same shape today is bindings/_mojolearn_svm.mojo,
    `from svm.estimator import _family_ctx as _sg_family_ctx`, called by
    `svm_scale_gamma_limbs_binding`."""
    syms = lane_select._mojo_import_symbols("bindings/_mojolearn_svm.mojo")
    body = lane_select._mojo_blocks_for("bindings/_mojolearn_svm.mojo")["svm_scale_gamma_limbs_binding"]
    assert "_sg_family_ctx(" in body, "the export stopped calling the alias; pick a new case"
    assert "svm/estimator.mojo" in syms.get("_sg_family_ctx", set()), \
        "the alias the body uses is not in the import table"
    assert not re.search(r"\b_family_ctx\b", body), \
        "the ORIGINAL name matches the body after all, so this test cannot fail"

    rev = lane_select.reverse_map()
    for rel in ("umap/graph.mojo", "umap/sparse_graph.mojo", "umap/estimator.mojo"):
        lanes = rev.get(rel, set())
        assert "umap" in lanes, f"{rel} is run by the umap lane and the map names {sorted(lanes)}"


def test_native_helpers_keep_symbol_reach_across_multiple_dispatch_layers():
    """Adding a helper layer must not make its unused imports executable.

    The unrelated function deliberately shares the second helper module.
    A cycle and a missing implementation exercise termination and the
    conservative fallback; neither can silently erase a dependency.
    """
    files = {
        "<door>.mojo": ({"entry": "def entry():\n    first()"}, ""),
        "<first>.mojo": ({"first": "def first():\n    chosen()"}, ""),
        "<hub>.mojo": ({
            "chosen": 'def chosen():\n    arithmetic()\n    first()\n    entries["numerical_export"]()',
            "unrelated": 'def unrelated():\n    other_arithmetic()\n    entries["unused_export"]()',
        }, ""),
        "<kernel>.mojo": ({"arithmetic": "def arithmetic():\n    pass"}, ""),
    }
    imports = {
        "<door>.mojo": ({"first": {("<first>.mojo", "first")}}, set()),
        "<first>.mojo": ({"chosen": {("<hub>.mojo", "chosen")}}, set()),
        "<hub>.mojo": ({
            "arithmetic": {("<kernel>.mojo", "arithmetic")},
            "first": {("<first>.mojo", "first")},
            "other_arithmetic": {("<unrelated>.mojo", "other_arithmetic")},
        }, set()),
        "<kernel>.mojo": ({}, set()),
    }
    defs, targets = lane_select._mojo_defs_for, lane_select._mojo_import_targets
    saved_steps = dict(lane_select._SYMBOL_STEPS)
    saved_names = dict(lane_select._SYMBOL_NAMES)
    try:
        lane_select._mojo_defs_for = files.get
        lane_select._mojo_import_targets = lambda rel: imports.get(rel, ({}, set()))
        lane_select._SYMBOL_STEPS.clear()
        names = set()
        reached, whole = lane_select._mojo_symbol_reach([("<door>.mojo", "entry")], names)
        assert reached == set(files) and not whole, (reached, whole)
        assert "<unrelated>.mojo" not in reached | whole
        assert "numerical_export" in names and "unused_export" not in names
        _, whole = lane_select._mojo_symbol_reach([("<hub>.mojo", "unknown")])
        assert whole == {"<hub>.mojo"}, "unknown call targets must keep the whole module"
        _, whole = lane_select._mojo_symbol_reach([("<hub>.mojo", None)])
        assert whole == {"<hub>.mojo"}, "module objects must keep the whole module"
    finally:
        lane_select._mojo_defs_for, lane_select._mojo_import_targets = defs, targets
        lane_select._SYMBOL_STEPS.clear()
        lane_select._SYMBOL_STEPS.update(saved_steps)
        lane_select._SYMBOL_NAMES.clear()
        lane_select._SYMBOL_NAMES.update(saved_names)


def test_native_alias_reach_does_not_add_an_unresolvable_local_name():
    """The local alias is usable in its importer, not in the target module."""
    path = "<aliased native door>.mojo"
    cache = lane_select._mojo_import_targets.cache
    previous = cache.get(path)
    cache[path] = ({"local_alias": {("<native impl>.mojo", "original")}}, set())
    try:
        assert lane_select._mojo_named_imports(path, {"local_alias"}) == [
            ("<native impl>.mojo", "original")]
        assert lane_select._mojo_named_imports(path, {"original"}) == []
    finally:
        if previous is None:
            cache.pop(path, None)
        else:
            cache[path] = previous


def test_native_dispatch_limitations_report_source_evidence_without_excluding_paths():
    src, implementation = "<dispatch door>.mojo", "<dispatch owner>.mojo"
    body = '''def owner(args_ptr: PyObjectPtr):
    var call = PythonObject(from_borrowed=args_ptr)
    var operation = String(call[1])
    if operation == "fit":
        return fit()
    if operation.startswith("archive_"):
        return archive()
'''
    old_imports = lane_select._mojo_named_imports
    old_sources, old_paths = lane_select._LANE_SOURCES, lane_select._LANE_PRECISION_PATHS
    try:
        lane_select._binding_exports.cache[src] = {"native_owner": "imported_owner"}
        lane_select._delegated_exports.cache[src] = {}
        lane_select._mojo_defs_for.cache[src] = ({}, "")
        lane_select._mojo_defs_for.cache[implementation] = ({"owner": body}, "")
        lane_select._mojo_named_imports = lambda rel, names: [(implementation, "owner")]
        found = lane_select._generic_dispatch_exports(src)
        assert found == {"native_owner": [(implementation, "owner", "operation")]}
        tree = ast.parse("entry = binding.native_owner\nbinding.native_owner(None, 'fit', ())")
        records = lane_select._native_dispatch_references("<caller>.py", tree.body, {"native_owner"}, found)
        assert {record["use"] for record in records.values()} == {"call", "retained-reference"}
        sources = {"example": {"kernel.mojo", "unrelated.mojo"}}
        lane_select._LANE_SOURCES = (sources, {"example": {"precision_limitations": list(records.values())}})
        lane_select._LANE_PRECISION_PATHS = {"example": {"kernel.mojo": (1 << len(records)) - 1}}
        by_path = {"kernel.mojo": {"example"}, "unrelated.mojo": {"example"}}
        report = lane_select.selection_precision_limitations({"example"}, by_path, sources)
        assert len(report) == 2 and all(row["paths"] == ["kernel.mojo"] for row in report)
        generated = lane_select.selection_precision_limitations(
            {"example"}, {"gen.py": {"example"}, "other_gen.py": {"example"}}, sources,
            {"gen.py": {"kernel.mojo", "unrelated.mojo"}, "other_gen.py": {"unrelated.mojo"}})
        assert len(generated) == 2
        assert all(row["paths"] == ["gen.py"] and row["generated_outputs"] == {"gen.py": ["kernel.mojo"]}
                   for row in generated)
        assert sources == {"example": {"kernel.mojo", "unrelated.mojo"}}
        assert by_path == {"kernel.mojo": {"example"}, "unrelated.mojo": {"example"}}
        assert lane_select.selection_precision_limitations({"example"}, by_path, dict(sources)) == []
        assert lane_select._native_dispatch_references("<caller>.py", tree.body, set(), found) == {}
    finally:
        lane_select._mojo_named_imports = old_imports
        for function in (lane_select._binding_exports, lane_select._delegated_exports,
                         lane_select._mojo_defs_for, lane_select._generic_dispatch_exports):
            function.cache.pop(src, None)
            function.cache.pop(implementation, None)
        lane_select._LANE_SOURCES, lane_select._LANE_PRECISION_PATHS = old_sources, old_paths


def test_module_member_reach_keeps_opaque_consumers_and_reflection_broad():
    def members(source):
        return lane_select._module_region_members("bridge", ast.parse(source).body, {"run"})

    assert members("from . import bridge\ndef run(): return bridge.connect()") == {"connect"}
    assert members("from . import bridge\ndef run(): return bridge.connect, bridge.table") == {"connect", "table"}
    assert members("from . import bridge\ndef run(): return consume(bridge)") is None
    assert members("from . import bridge\ndef run(): return getattr(bridge, name)()") is None
    assert members("from . import bridge\ndef run(): return bridge.__dict__[name]()") is None
    assert members("from . import bridge\ndef run(): return globals()[name].connect()") is None
    assert members("from . import bridge\ndef run(): return globals().get('bridge')") is None
    assert members("from . import bridge\ndef run():\n    globals().get('_OTHER')\n    return bridge.connect()") == {"connect"}
    assert members("from . import bridge\ndef run():\n    bridge = other\n    return bridge.connect()") is None


def test_named_module_region_retains_initializers_and_registry_callbacks():
    source = ast.parse('''
def initializer():
    native_setup()
def callback():
    numerical_kernel()
def unused():
    unrelated_kernel()
initialized = initializer()
callbacks = {"fit": callback}
''')
    path = "<module member initializers>.py"
    original = lane_select._parse
    saved = dict(lane_select._REGIONS)
    try:
        lane_select._parse = lambda rel: source if rel == path else original(rel)
        lane_select._REGIONS.clear()
        nodes = lane_select._region_nodes(path, {"callbacks"})
        functions = {node.name for node in nodes if isinstance(node, ast.FunctionDef)}
        assert functions == {"initializer", "callback"}, functions
        assert {"native_setup", "numerical_kernel"} <= {
            node.id for top in nodes for node in ast.walk(top) if isinstance(node, ast.Name)}
    finally:
        lane_select._parse = original
        lane_select._REGIONS.clear()
        lane_select._REGIONS.update(saved)


def test_named_public_seed_avoids_other_classes_but_keeps_import_effects():
    prefix = lane_select.PKG + "/_selector_seed_"
    files = {
        prefix + "door.py": '''
from ._selector_seed_setup import initialize
ready = initialize()
class Base:
    def inherited(self):
        from ._selector_seed_inherited import compute
        return compute()
class Chosen(Base):
    def fit(self):
        from ._selector_seed_selected import compute
        return compute()
class Unrelated:
    def fit(self):
        from ._selector_seed_unrelated import compute
        return compute()
Chosen.fit = Chosen.fit
''',
        prefix + "setup.py": "def initialize(): return 1\n",
        prefix + "selected.py": "def compute(): return 2\n",
        prefix + "inherited.py": "def compute(): return 4\n",
        prefix + "unrelated.py": "def compute(): return 3\n",
    }
    listing, extenders = lane_select._PYTHON_FILES, lane_select.extenders
    try:
        lane_select.reset_caches()
        lane_select._PYTHON_FILES = list(files)
        lane_select._read.cache.update(files)
        lane_select.extenders = lambda: {}
        door = prefix + "door.py"
        reached = lane_select._own_walk({door}, set(), seed_names={door: {"Chosen"}})
        assert reached[door] == {"Chosen", "Base"}
        assert prefix + "setup.py" in reached and prefix + "selected.py" in reached
        assert prefix + "inherited.py" in reached
        assert prefix + "unrelated.py" not in reached
        whole = lane_select._own_walk({door}, set())
        assert prefix + "unrelated.py" in whole
    finally:
        lane_select.extenders = extenders
        lane_select.reset_caches()
        lane_select._PYTHON_FILES = listing


def test_unused_native_factory_result_is_not_a_call_but_consumed_result_is():
    path = "<native factory use>.py"
    code = '''
def connect():
    module = binding()
    entry = module.native_fit
    return entry, {}

_CALL, _CONTEXT = connect()

def unrelated():
    return 3

def fit(x):
    return _CALL(x, _CONTEXT)
'''
    lane_select._read.cache[path] = code
    try:
        nodes = lane_select._region_nodes(path, {"unrelated"})
        deferred, live = lane_select._deferred_factory_calls(path, nodes, {"unrelated"})
        assert (path, "connect") in deferred - live
        nodes = lane_select._region_nodes(path, {"fit"})
        deferred, live = lane_select._deferred_factory_calls(path, nodes, {"fit"})
        assert (path, "connect") in live and (path, "connect") not in deferred
    finally:
        lane_select.reset_caches()

    for lookup, deferred_result in (("globals().get('_CONNECTION_METADATA')", True),
                                    ("globals()['_CONNECTION_METADATA']", True),
                                    ("globals().get('_CALL')", False),
                                    ("globals().get(name)", False),
                                    ("globals()", False)):
        lane_select._read.cache[path] = code.replace("return 3", "return " + lookup)
        try:
            nodes = lane_select._region_nodes(path, {"unrelated"})
            deferred, live = lane_select._deferred_factory_calls(path, nodes, {"unrelated"})
            assert ((path, "connect") in deferred - live) is deferred_result, lookup
        finally:
            lane_select.reset_caches()


def test_native_pointer_factory_proof_refuses_calls_and_unknown_escapes():
    path = "<native pointer factory>.py"
    safe = '''
from types import BuiltinFunctionType
NAMES = ("native_fit",)
REGISTRY = dict()
def binding():
    return None
def registry():
    return REGISTRY
def make(dict):
    return dict()
def escaped_local():
    cache = {}
    REGISTRY.update(locals())
    return cache
def connect():
    module = binding()
    entries = {}
    for name in NAMES:
        entry = getattr(module, name)
        if not isinstance(entry, BuiltinFunctionType):
            raise TypeError("native entry required")
        entries[name] = entry
    call = module.native_owner
    context = {}
    context.update(entries=entries)
    return call, context
'''
    exports = {"native_fit", "native_owner"}
    for extra, expected in (("", True), ("    entry()\n", False),
                            ("    unknown(entries)\n", False),
                            ("    owner.cache = entries\n", False),
                            ("    module.native_fit()\n", False),
                            ("    REGISTRY['call'] = entry\n", False),
                            ("    REGISTRY.update(entries)\n", False),
                            ("    shared = registry()\n    shared['call'] = entry\n", False),
                            ("    shared = make(registry)\n    shared['call'] = entry\n", False),
                            ("    shared = escaped_local()\n    shared['call'] = entry\n", False),
                            ("    [value() for value in [entry]]\n", False),
                            ("    isinstance(entry, check)\n", False),
                            ("    alias: object = entry\n    alias()\n", False)):
        text = safe.replace("    return call, context", extra + "    return call, context")
        lane_select._read.cache[path] = text
        lane_select._parse.cache.pop(path, None)
        tree = lane_select._parse(path)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "connect")
        try:
            assert lane_select._native_references_only(path, fn, exports) is expected, extra
            got = lane_select._executed_names(path, tree.body, {"connect"}, {(path, "connect")}, exports)
            assert bool(got & exports) is (not expected), (extra, got & exports)
        finally:
            lane_select.reset_caches()


def test_runtime_controls_do_not_trigger_numerical_sweep():
    paths = ["tools/identity_iterate.py", "tools/mac_slot.py"]
    selected = lane_select.select(paths)
    assert selected["lanes"] == []
    assert not selected["unattributed"]


def test_a_file_the_harness_imports_at_run_time_selects_every_lane():
    """`tools/lane_applicability.py` was a runtime control until 2026-09-19,
    when `identity_break.py` began importing it to write `degenerate_lanes`
    into every column it records. A change to it now changes what every
    column says, over the whole registry, so it must select every lane and
    never read as inert."""
    selected = lane_select.select(["tools/lane_applicability.py"])
    assert "tools/lane_applicability.py" in selected["every_rules"], selected["reasons"]
    assert not selected["unattributed"]
    assert len(selected["lanes"]) == selected["total"] > 0


def test_a_subpackage_module_is_attributed_to_the_lanes_that_load_it():
    """THE 0.8.16 BLOCKER (2026-09-23). `release-check --plan` at 0a89e39cb
    refused with UNATTRIBUTED PATH on python/mojolearn/models/safetensors.py,
    the one file that release existed to ship: `_python_files` listed the top
    level of the package only, and `_python_imports` resolved an import name
    to python/mojolearn/<name>.py alone, so the whole models/ subpackage was
    outside the corpus and no relative import inside it resolved. The changed
    path list is handed to the selector directly, as the plan does."""
    sel = lane_select.select(["python/mojolearn/models/safetensors.py"])
    assert not sel["unattributed"] and not sel["every_rules"], sel["reasons"]
    assert {"hf-checkpoint", "hf-causal-lm"} <= set(sel["lanes"]), sel["lanes"]
    # `import mojolearn` no longer imports models eagerly (b6aa87e41d). The
    # import-time closure still holds it, conservatively: `_native_neural_bridge`
    # is imported at import time and its module `__getattr__` imports
    # models.causal_lm on first use (76de1ab11d), and a whole-module import is
    # read with all its defs. So no claim is made here about lanes that never
    # touch a checkpoint; the two that do are required above.
    # every file of the subpackage is in the corpus and in some lane's map
    rev = lane_select.reverse_map()
    for name in ("__init__", "causal_lm", "config", "parallel_causal_lm", "safetensors", "tokenizer"):
        rel = os.path.join(lane_select.PKG, "models", name + ".py")
        assert rel in lane_select._python_files(), rel
        assert rev.get(rel), f"{rel} is in no lane's map"
    # the four import forms resolve against the importer's own directory
    listing = set(lane_select._python_files())
    models = os.path.join(lane_select.PKG, "models")
    tree = ast.parse("from .safetensors import Checkpoint\nfrom .. import lowbit\n"
                     "from .._array import Array\nimport mojolearn.models.config\n")
    got = set()
    for node in tree.body:
        got |= lane_select._resolve_python_import(os.path.join(models, "causal_lm.py"), node, listing)
    assert os.path.join(models, "safetensors.py") in got, got
    assert os.path.join(lane_select.PKG, "lowbit.py") in got, got
    assert os.path.join(lane_select.PKG, "_array.py") in got, got
    assert os.path.join(models, "config.py") in got and os.path.join(models, "__init__.py") in got, got
    # `from .models.safetensors import INDEX_NAME, SINGLE_NAME` at the top level
    assert os.path.join(models, "safetensors.py") in lane_select._python_imports(
        os.path.join(lane_select.PKG, "_causal_lm_fixtures.py"))


def test_a_name_on_a_foreign_object_does_not_seed_a_package_file():
    """`hashlib.sha256(raw).digest()` in the harness's `_hashed_uniform` left
    `digest` in 43 lanes' names, and python/mojolearn/_verify_causal_lm.py
    defines a top-level `digest`, so gbdt, kde and ols lanes seeded the causal
    LM verifier. Once models/ resolved (the test above) that handed each of
    them the mamba, transformer and training trees. A name used only on a
    chain rooted at a module outside the package is not a package name."""
    rev = lane_select.reverse_map()
    lanes = rev.get("python/mojolearn/_verify_causal_lm.py", set())
    assert "hf-checkpoint" in lanes, lanes           # it imports the module by name
    assert not lanes & {"gbdt-rmse", "kde", "ols", "kmeans"}, sorted(lanes)
    ib = lane_select.identity_break()
    names = lane_select._seed_names(ib.LANES["gbdt-binary-columns"], vars(ib))
    assert "digest" not in names
    assert "digest" in lane_select._code_names(ib.LANES["gbdt-binary-columns"], vars(ib))


def test_a_seam_check_oracle_and_a_generator_select_their_expansion_lane():
    """x_neighbors/checks/oracles.mojo (imported only by the seam drivers
    tools/identity_lanes/neighbors.checks lists) and x_neighbors/gen.py (whose
    outputs carry `GENERATED by x_neighbors/gen.py`) read NOT ATTRIBUTABLE until
    2026-09-27 and stopped the neighbors lane. Each selects exactly the lanes
    its expansion lane registers, never every lane. The generator selects
    the lanes its outputs reach: the fragment's lanes that run the
    x_neighbors binding (its option lanes for SVC / SVR / RBFSampler do not)."""
    want = set(lane_select.expansion_fragment_lanes("neighbors"))
    assert want and all(n.startswith("x-neighbors-") for n in want), sorted(want)
    # STALE PIN FIXED 2026-10-10: the seam drivers also run before the family's
    # EXISTING lanes, which tools/identity_lanes/neighbors.core lists (8cecb1f24,
    # 2026-09-28; the .core rule is `core_listing_lanes`, ab1e07728/77e7272db),
    # so those lanes (gp, svc, kernel-ridge, kde, ...) are selected too. Still
    # never every lane.
    core = set(lane_select.core_listing_lanes("neighbors"))
    assert core and not (core & want), sorted(core & want)[:5]
    got = lane_select.seam_check_lanes("x_neighbors/checks/oracles.mojo")
    assert got is not None and set(got[0]) == want | core, got
    assert len(got[0]) < len(lane_select.lane_sources()[0]) // 2, len(got[0])
    assert lane_select.seam_check_lanes("python/mojolearn/_array.py") is None
    rev = lane_select.reverse_map()
    reach = set(rev.get("x_neighbors/device_ops.mojo", set())) & want
    assert "x-neighbors-lof" in reach and "x-neighbors-svgp" in reach, sorted(reach)
    gen = lane_select.generator_lanes("x_neighbors/gen.py", rev)
    # STALE PIN FIXED 2026-10-10: the generator's outputs are no longer run by
    # expansion lanes alone. The existing knn / radius / par-queries lanes run
    # x_neighbors kernels (on main by 05cd07fbbf, 2026-10-03; not on
    # 736b123930) and agglomerative does since fe5587bb0 (the cosine zero-row
    # kernel), so the generator selects every lane that reaches its outputs,
    # the fragment's among them, and never every lane.
    assert gen is not None and reach <= set(gen[0]), gen
    # The generator writes the two bindings as well as the two drivers
    # (x_neighbors/gen.py's four write_text calls). A lane that only uses a
    # binding's metadata or separately imported operation is affected by an
    # edit to that generated binding even if it never reaches either driver.
    # Keep the independently checked output set: prose quoting the marker in
    # this test is not a fifth generated file.
    outputs = {"x_neighbors/device_ops.mojo", "x_neighbors/host_ops.mojo",
               "bindings/_mojolearn_x_neighbors.mojo",
               "bindings/_mojolearn_x_neighbors_host.mojo"}
    assert set(gen[1]) == outputs, gen[1]
    assert set(gen[0]) == set().union(*(rev.get(output, set()) for output in outputs)), gen
    selection = lane_select.select(["x_neighbors/gen.py"])
    assert not selection["unattributed"] and not selection["every_rules"], selection["reasons"]
    assert set(selection["lanes"]) == set(gen[0])
    if len(gen[0]) >= len(lane_select.lane_sources()[0]) // 2:
        records = selection["precision_limitations"]
        limited = {row["lane"] for row in records if "x_neighbors/gen.py" in row["paths"]}
        assert len(set(gen[0]) - limited) < len(lane_select.lane_sources()[0]) // 2, \
            "the generator widened without an unresolved native-output explanation"
        for lane in limited:
            _reported_native_limitation(selection, "x_neighbors/gen.py", lane)
        assert all(set(row["generated_outputs"]["x_neighbors/gen.py"]) <= outputs for row in records)
    assert "x_neighbors/device_ops.mojo" in gen[1], gen[1]


def test_neighbors_generator_selects_fewer_than_half_the_lanes():
    # The precise callers remain narrow. Shared native archive/estimator
    # dispatch adds conservative dependencies, which must be explicitly
    # reported rather than silently dropped to satisfy an old size bound.
    selection = lane_select.select(["x_neighbors/gen.py"])
    assert not selection["unattributed"] and not selection["every_rules"], selection["reasons"]
    limited = {row["lane"] for row in selection.get("precision_limitations", ())
               if "x_neighbors/gen.py" in row["paths"]}
    for lane in limited:
        _reported_native_limitation(selection, "x_neighbors/gen.py", lane)
    assert len(set(selection["lanes"]) - limited) < len(lane_select.lane_sources()[0]) // 2


def test_generated_output_markers_exclude_prose_and_quoted_templates():
    """Only output comments claim a generator; quoted examples do not."""
    marker = "# GENERATED by example/gen.py from the operation table."
    assert lane_select._generated_marker(marker + "\nfrom core import helper\n", "example/gen.py")
    assert lane_select._generated_marker('"""Output module."""\n' + marker, "example/gen.py")
    for text in ('"""An example: GENERATED by example/gen.py"""',
                 'TEMPLATE = """\n' + marker + '\n"""',
                 '# See the phrase GENERATED by example/gen.py in the documentation.',
                 '# GENERATED by example/gen.py.other'):
        assert not lane_select._generated_marker(text, "example/gen.py"), text
    # Incomplete syntax is uncertain, so a possible output remains selected.
    assert lane_select._generated_marker('"""\n' + marker, "example/gen.py")


def test_the_pinned_product_has_one_definition():
    """lane/dedupe-pinned-mul (DEVIATION 5904): `identical_mul` is defined ONCE,
    in checks/numerics.mojo, and no `pinned_mul` exists anywhere. Fifteen
    copies once stood beside it (nine by hand, six generated into
    mamba/host/gen/), of which three were compared with anything; a copy that
    drifted would have sent a card diff hunting through fifteen files. Every
    tracked Mojo file is read, generated ones included."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = subprocess.check_output(
        ["git", "ls-files", "*.mojo", "*.🔥"], cwd=repo, text=True).split()
    pat = re.compile(r"^\s*(?:@\w+\s+)*(?:def|fn)\s+(pinned_mul|identical_mul)\s*[\[(]",
                     re.M)
    found = {}
    for rel in files:
        try:
            with open(os.path.join(repo, rel), encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except FileNotFoundError:
            continue
        for m in pat.finditer(text):
            found.setdefault(m.group(1), []).append(rel)
    assert "pinned_mul" not in found, (
        "a `pinned_mul` definition came back; call checks.numerics.identical_mul: "
        + ", ".join(found["pinned_mul"]))
    assert found.get("identical_mul") == ["checks/numerics.mojo"], (
        "identical_mul must be defined once, in checks/numerics.mojo: "
        + repr(found.get("identical_mul")))


# --------------------------------------------------------------------------
# REGISTRY ROWS, MODULE DEFINITIONS AND GROWN BINDINGS ARE ATTRIBUTED BY WHAT
# CHANGED (2026-09-27). Three branches selected every lane for edits that say
# exactly what they touch:
#   lane/algos-ann-b      put "ivf-filter" into the ivf family's two lane
#                         lists in host_surface.FAMILIES             (484/484)
#   lane/algos-neighbors  added one export name to the gp family's row, one
#                         helper to _buffer.py, one export to the gp
#                         bindings                                   (487/487)
#   lane/algos-decomp     added export names to two rows, three exports to the
#                         x_decomp bindings (imported names, `m.def_function`,
#                         a parametric `geqrf_py[DevExec]`), and edited named
#                         functions of modules __init__.py imports    (481/481)
# Every narrowing below sits beside arms that MUST NOT narrow, and beside a
# perturbation that disables the rule and watches the narrow answer go away.
# --------------------------------------------------------------------------

_FAKE_REF = "<fake ref 2026-09-27>"


class _Seeded:
    """Old text at `_FAKE_REF` and new text in the tree, for any paths, held in
    the selector's own caches and restored afterwards. Writes no file."""

    def __init__(self, old=None, new=None):
        self.old, self.new = old or {}, new or {}

    def __enter__(self):
        lane_select.lane_sources()                  # the map is built from the REAL tree first
        self.saved = {}
        for path, text in self.old.items():
            lane_select._GIT_SHOW[f"{_FAKE_REF}:{path}"] = text
        for path, text in self.new.items():
            # `_python_imports` is memoized per path too: a seeded text that adds an import (the
            # NearestNeighbors probe below imports `_buffer`, which neighbors.py itself no longer does)
            # must be read from the seeded text, not the real file's memo.
            self.saved[path] = (lane_select._read.cache.get(path), lane_select._parse.cache.get(path),
                                lane_select._python_imports.cache.get(path))
            lane_select._read.cache[path] = text
            lane_select._parse.cache.pop(path, None)
            lane_select._python_imports.cache.pop(path, None)
        return self

    def __exit__(self, *exc):
        for path in self.old:
            lane_select._GIT_SHOW.pop(f"{_FAKE_REF}:{path}", None)
        for path, (read, parsed, imports) in self.saved.items():
            for cache, value in ((lane_select._read.cache, read), (lane_select._parse.cache, parsed),
                                 (lane_select._python_imports.cache, imports)):
                if value is None:
                    cache.pop(path, None)
                else:
                    cache[path] = value
        return False


def _registry(new_text, old_text, path="<fake registry>"):
    with _Seeded({path: old_text}, {path: new_text}):
        return lane_select.registry_lanes(_FAKE_REF, path)


MINI_FAMILIES = '''
def _merge(key, base):
    return base


FAMILIES = (
    dict(
        family="ivf",
        binding="_mojolearn_ivf_host",
        training_lanes=("ivf", "ivf-euclidean"),
        inference_lanes=("ivf",),
        exports=("ivf_build", "ivf_search"),
        display="IVF",
    ),
    dict(
        family="gp",
        binding="_mojolearn_gp_host",
        training_lanes=("gp", "gpc"),
        inference_lanes=(),
        exports=("gpr_fit", "gpr_predict"),
        display="GP",
    ),
    dict(
        family="ghost",
        binding="_mojolearn_no_such_binding",
        training_lanes=(),
        inference_lanes=(),
        exports=(),
        display="nothing loads this",
    ),
)
FAMILIES = _merge("FAMILIES", FAMILIES)
'''

#: Each must be refused (None), and say why. Checked before any narrowing.
FAMILIES_MUST_REFUSE = (
    ("a row removed", MINI_FAMILIES.replace(MINI_FAMILIES[MINI_FAMILIES.index("    dict(\n        family=\"gp\""):
                                                          MINI_FAMILIES.index("    dict(\n        family=\"ghost\"")], "")),
    ("rows reordered", MINI_FAMILIES.replace('family="ivf"', 'family="tmp"').replace(
        'family="gp"', 'family="ivf"').replace('family="tmp"', 'family="gp"')),
    ("a row that names no lane and no loaded binding edited",
     MINI_FAMILIES.replace('display="nothing loads this"', 'display="still nothing"')),
    ("a function body edited", MINI_FAMILIES.replace("    return base", "    return base + ()")),
    ("the rebinding changed", MINI_FAMILIES.replace('_merge("FAMILIES", FAMILIES)', '_merge("OTHER", FAMILIES)')),
    ("a new bare statement", MINI_FAMILIES + "\nFAMILIES[0].clear()\n"),
    ("a non-lane joined the list of a row that names no lane and no loaded binding",
     MINI_FAMILIES.replace('binding="_mojolearn_no_such_binding",\n        training_lanes=(),',
                           'binding="_mojolearn_no_such_binding",\n        training_lanes=("zz-not-a-lane",),')),
)


def test_a_registry_row_edit_that_cannot_be_placed_is_refused_with_a_reason():
    """THE ARMS THAT MUST NOT NARROW, first: each answers None and leaves its
    reason in REGISTRY_WHY, which `select` prints when it refuses."""
    for label, text in FAMILIES_MUST_REFUSE:
        assert text != MINI_FAMILIES, f"{label}: the arm did not change the text"
        assert _registry(text, MINI_FAMILIES) is None, f"{label}: was narrowed"
        assert lane_select.REGISTRY_WHY.get(f"{_FAKE_REF}:<fake registry>"), f"{label}: no reason recorded"


def test_a_lane_joining_a_rows_lane_lists_selects_that_lane_alone():
    """The lane/algos-ann-b shape: one lane added to two lane lists of one row
    selects that lane, not the row's other lanes and not every lane."""
    added = MINI_FAMILIES.replace('training_lanes=("ivf", "ivf-euclidean")',
                                  'training_lanes=("ivf", "ivf-euclidean", "kmeans")').replace(
        'inference_lanes=("ivf",)', 'inference_lanes=("ivf", "kmeans")')
    assert _registry(added, MINI_FAMILIES) == ["kmeans"]
    removed = MINI_FAMILIES.replace('training_lanes=("ivf", "ivf-euclidean")', 'training_lanes=("ivf",)')
    assert _registry(removed, MINI_FAMILIES) == ["ivf-euclidean"], "a lane leaving a list is that lane"

    # THE PERTURBATION: with the per-row rule off the same edit is refused.
    real = lane_select._row_table_lanes
    lane_select._row_table_lanes = lambda *a: (None, "disabled by the test")
    try:
        assert _registry(added, MINI_FAMILIES) is None, "the row rule is not what narrowed this"
    finally:
        lane_select._row_table_lanes = real


def test_an_export_name_joining_a_row_selects_the_lanes_that_call_it():
    """The lane/algos-neighbors and lane/algos-decomp shape: a row's `exports`
    gained a name. Only tests read `exports`; the lanes it concerns are the
    lanes whose code names the export."""
    grown = MINI_FAMILIES.replace('exports=("gpr_fit", "gpr_predict")',
                                  'exports=("gpr_fit", "gpr_predict", "kmeans_fit")')
    answer = _registry(grown, MINI_FAMILIES)
    assert answer is not None and "kmeans" in answer, answer
    # The neural and sequence lanes are the open precision debt below (one family, never name by name).
    assert "gp" not in answer, "an export named kmeans_fit selected gp"
    assert len(answer) < len(lane_select.all_lanes()) // 2, len(answer)


#: Lanes of the neural and sequence families (mamba1/2/3, transformer, samba, the byte and causal LMs,
#: Sequential and its optimizers): no classical export reaches them except through the generic dispatcher.
_NEURAL_LANE = re.compile(r"^(mamba|transformer|samba|sequence-|byte-lm|causal|lm-|nn-|rnn)")


@_pending_precision("A classical export joining a row selects neural/sequence lanes (mamba1 at w3-integrate-22, "
                    "transformer at w3-integrate-23): their maps reach the generic classical dispatcher, whose "
                    "native branches the selector cannot resolve statically (the same unresolved-native-dispatch "
                    "edge as modeling_mamba.mojo selecting kmeans). A WIDER answer; it skips no lane. "
                    "tools/LANE_SELECTOR_PRECISION.md.")
def test_pending_precision_a_classical_export_selects_no_neural_lane():
    grown = MINI_FAMILIES.replace('exports=("gpr_fit", "gpr_predict")',
                                  'exports=("gpr_fit", "gpr_predict", "kmeans_fit")')
    answer = _registry(grown, MINI_FAMILIES) or []
    neural = sorted(lane for lane in answer if _NEURAL_LANE.match(lane))
    if neural:
        raise _UnprovedPrecision(f"an export named kmeans_fit selected {len(neural)} neural lane(s): {neural[:8]}")


def test_any_other_row_field_edit_selects_the_rows_lanes():
    """A field that is not a lane list or an export list moves the whole row:
    the lanes it names and the lanes that load the binding it names."""
    edited = MINI_FAMILIES.replace('display="GP"', 'display="Gaussian processes"')
    answer = _registry(edited, MINI_FAMILIES)
    assert answer and {"gp", "gpc"} <= set(answer), answer
    sources, _ = _lane_sets()
    assert set(answer) == ({"gp", "gpc"} | lane_select.binding_users("_mojolearn_gp_host")) & set(sources)
    assert "kmeans" not in answer and "mamba1" not in answer
    assert len(answer) < len(sources) // 2, len(answer)


def test_the_real_manifest_edits_of_the_three_branches_are_placed():
    """The three branches' host_surface.py edits, replayed on the manifest in
    this tree (a lane that exists here stands in for ivf-filter). The IVF
    family's training lanes gained ivf-short-fill on 2026-10-21 (354b8049a)."""
    old = lane_select._read(lane_select.MANIFEST)
    anchors = ('training_lanes=("ivf", "ivf-euclidean", "ivf-extend", "ivf-filter", "ivf-short-fill", "ivf-distributed")',
               'inference_lanes=("ivf", "ivf-euclidean", "ivf-extend", "ivf-filter")',
               '"gpr_fit", "gpr_predict", "gpr_sample_y", "gpr_lml_grad"',
               '"pca_fit", "pca_fit_full", "tsvd_fit"')
    for a in anchors:
        assert old.count(a) == 1, f"the manifest no longer carries {a}; update this replay"
    ann = old.replace(anchors[0], anchors[0].replace('"ivf-short-fill"', '"kmeans-random", "ivf-short-fill"')) \
             .replace(anchors[1], anchors[1][:-1] + ', "kmeans-random")')
    assert _registry(ann, old, lane_select.MANIFEST + ".replay") == ["kmeans-random"]
    nb = old.replace(anchors[2], anchors[2].replace('"gpr_sample_y",', '"gpr_sample_y", "kmeans_fit",'))
    got = _registry(nb, old, lane_select.MANIFEST + ".replay")
    assert got is not None and "kmeans" in got and len(got) < len(lane_select.all_lanes()) // 2, got
    dc = old.replace(anchors[3], anchors[3] + ', "ols_predict_probe_not_called"')
    assert _registry(dc, old, lane_select.MANIFEST + ".replay") == [], \
        "an export name no code calls concerns no lane, and is placed, not refused"


def test_an_unplaceable_registry_diff_is_refused_by_name_never_every_lane():
    """`select` with a ref: a registry edit that cannot be placed is
    UNATTRIBUTED (the caller refuses and prints why), never every lane."""
    path = lane_select.MANIFEST
    old = lane_select._read(path)
    assert "def family(name):\n" in old
    new = old.replace("def family(name):\n", "def family(name):\n    _ = 1\n", 1)
    with _Seeded({path: old}, {path: new}):
        sel = lane_select.select([path], ref=_FAKE_REF)
    assert path in sel["unattributed"], sel["reasons"]
    assert path not in sel["every_rules"] and not sel["lanes"], sel["reasons"]
    assert "`family`" in sel["reasons"][path], sel["reasons"][path]


def test_registry_executable_helper_edits_follow_proved_callers():
    path = lane_select.BACKEND
    old = lane_select._read(path)
    new = old.replace("def _layout():\n", "def _layout():\n    raise RuntimeError('changed loader')\n", 1)
    assert new != old
    with _Seeded({path: old}, {path: new}):
        result = lane_select.select([path], ref=_FAKE_REF)
    assert not result["unattributed"], result["reasons"]
    assert result["lanes"] and "named executable definitions" in result["reasons"][path]
    assert not result["every_rules"], "a caller proof must not be replaced by an all-lanes rule"
    with _Seeded({path: old}, {path: old + "\n_UNPLACED = unknown_side_effect()\n"}):
        result = lane_select.select([path], ref=_FAKE_REF)
    # The import-time rule added with this tooling batch proves that every
    # lane imports this module. A new top-level side effect therefore selects
    # all lanes; only the named helper edit above uses caller narrowing.
    assert not result["unattributed"], result["reasons"]
    assert len(result["lanes"]) == result["total"], result["reasons"]
    assert "import-time code changed" in result["reasons"][path]


def test_merged_layout_changes_select_members_of_changed_link_units():
    import json
    from unittest.mock import patch
    path = "bindings/merged_groups.json"
    old = {"index_file": "_merged.json", "dirs": {"identical": {
        "path": "identical", "groups": {"one": ["_a", "_b"], "other": ["_c"]},
        "optional": {"_d": {"group": "one", "platforms": ["darwin"]}}}}}
    new = json.loads(json.dumps(old))
    new["dirs"]["identical"]["groups"] = {"one": ["_a"], "two": ["_b"], "other": ["_c"]}
    reverse = {"bindings/_" + name + ".mojo": {name} for name in "abcd"}
    with patch.object(lane_select, "_git_show", return_value=json.dumps(old)), \
            patch.object(lane_select, "_read", return_value=json.dumps(new)):
        users, members = lane_select.merged_group_lanes("base", path, reverse)
    assert users == {"a", "b", "d"} and members == {"_a", "_b", "_d"}
    # A newly named unknown binding cannot be called unexecuted merely
    # because the reverse map has no entry for it.
    with patch.object(lane_select, "_git_show", return_value=json.dumps(old)), \
            patch.object(lane_select, "_read", return_value=json.dumps(new)):
        assert lane_select.merged_group_lanes("base", path, {k: v for k, v in reverse.items()
                                                            if "_b.mojo" not in k}) is None
    # The previous one-group format gave optional members just platform
    # lists. Splitting that unit must still retain those optional members.
    before = json.loads(json.dumps(old))
    before["dirs"]["identical"]["groups"] = {"one": ["_a", "_b", "_c"]}
    before["dirs"]["identical"]["optional"]["_d"] = ["darwin"]
    with patch.object(lane_select, "_git_show", return_value=json.dumps(before)), \
            patch.object(lane_select, "_read", return_value=json.dumps(new)):
        users, members = lane_select.merged_group_lanes("base", path, reverse)
    assert users == set("abcd") and members == {"_" + name for name in "abcd"}
    platform = json.loads(json.dumps(old))
    platform["dirs"]["identical"]["optional"]["_d"]["platforms"] = ["linux"]
    with patch.object(lane_select, "_git_show", return_value=json.dumps(old)), \
            patch.object(lane_select, "_read", return_value=json.dumps(platform)):
        users, members = lane_select.merged_group_lanes("base", path, reverse)
    assert users == {"a", "b", "d"}, "optional platform admission affects its entire link unit"
    new["index_file"] = "unmodeled-index-policy.json"
    with patch.object(lane_select, "_git_show", return_value=json.dumps(old)), \
            patch.object(lane_select, "_read", return_value=json.dumps(new)):
        assert lane_select.merged_group_lanes("base", path, reverse) is None


def test_explicit_path_selection_preserves_the_comparison_ref():
    from unittest.mock import patch
    sources = {"example": {"bindings/changed.mojo"}}
    answer = {"lanes": [], "total": 1, "reasons": {}, "unattributed": []}
    with patch.object(lane_select, "lane_sources", return_value=(sources, {})), \
            patch.object(lane_select, "select", return_value=answer) as select:
        assert lane_select.main(["--lanes-for-paths", "bindings/changed.mojo",
                                 "--changed-since", "previous-release"]) == 0
    select.assert_called_once_with(["bindings/changed.mojo"], ref="previous-release", sources=sources)


# ------------------------------------------------ module definitions (Python)

PY_BASE = '''import array


class _Kit:
    def ew(self, x):
        return x


class _M:
    def __init__(self, s):
        self.s = s

    def neg(self):
        return _Kit().ew(self.s)


_M._one = _M(array.array("f", [0.0]))


def solve(a, mode="r"):
    return _Kit().ew(a)


__all__ = ["solve"]
'''

PY_PLACED = (
    ("a helper's body (the _Kit shape)", PY_BASE.replace("        return x\n", "        return x + 0\n", 1)),
    ("a new unused def (the _buffer.py shape)", PY_BASE + "\n\ndef as_dense(obj):\n    return obj\n"),
    ("a constant default changed (the qr shape)", PY_BASE.replace('mode="r"', 'mode="reduced"')),
    ("a new def exported", PY_BASE.replace('__all__ = ["solve"]', '__all__ = ["solve", "svd"]')
     + "\n\ndef svd(a):\n    return a\n"),
    ("a new literal constant", PY_BASE + "\n_TOL = 2.0 ** -20\n"),
)

PY_REFUSED = (
    ("changed code run at import", PY_BASE.replace("        return x\n", "        return x + 0\n", 1)
     + "\n_DEFAULT = solve(1)\n"),
    ("a decorated new def", PY_BASE + "\n\n@staticmethod\ndef h():\n    return 1\n"),
    ("a module-level statement removed", PY_BASE.replace('_M._one = _M(array.array("f", [0.0]))\n', "")),
    ("a new def whose default calls", PY_BASE + "\n\ndef h(x=_Kit()):\n    return x\n"),
    ("an import from a new module", "from os import path\n" + PY_BASE),
    ("__all__ computed rather than listed", PY_BASE.replace('["solve"]', '["solve"] + []')),
    ("a changed constructor that a module-level call runs", PY_BASE.replace(
        "        self.s = s\n", "        self.s = _Kit().ew(s)\n")),
)


def _py(new_text, old_text=PY_BASE, path="python/mojolearn/_probe_fake_module.py"):
    with _Seeded({path: old_text}, {path: new_text}):
        return lane_select.python_edit_lanes(_FAKE_REF, path)


def test_a_module_edit_that_runs_at_import_keeps_the_whole_map():
    """THE ARMS THAT MUST NOT NARROW, first."""
    for label, text in PY_REFUSED:
        assert text != PY_BASE, label
        assert _py(text) is None, f"{label}: was narrowed"


def test_a_module_edit_confined_to_named_definitions_is_placed():
    for label, text in PY_PLACED:
        got = _py(text)
        assert got is not None, (label, lane_select.PYTHON_EDIT_WHY)
    names, _ = _py(PY_PLACED[0][1])
    assert names == ["_Kit"], f"the edit is to _Kit alone: {names}"
    path = "python/mojolearn/_probe_fake_module.py"
    with _Seeded({}, {path: PY_BASE}):
        closed, runs = lane_select._module_closure(
            path, lane_select._strip_docstrings(ast.parse(PY_BASE)), {"_Kit"})
    assert {"_Kit", "_M", "solve"} <= closed, f"the closure missed a caller: {closed}"
    assert "_M" not in runs, "constructing _M runs no changed code; only _M.neg does"


def test_python_caller_closure_ignores_documentation_but_keeps_string_dispatch():
    """Nested docstrings used to re-enter the stripped tree through source
    spans and connect every host class to host_model. Real getattr strings
    and direct calls must still propagate an edit."""
    path = "python/mojolearn/_probe_fake_module.py"
    text = '''
def changed():
    return 1

class Documented:
    def method(self):
        """The changed function is documented here, never called."""
        # changed is not executed here either.
        return 2

def direct():
    return changed()

def dispatched(module):
    return getattr(module, "changed")()
'''
    saved = lane_select._read.cache.get(path)
    lane_select._read.cache[path] = text
    try:
        closed, runs = lane_select._module_closure(
            path, lane_select._strip_docstrings(ast.parse(text)), {"changed"})
    finally:
        if saved is None:
            lane_select._read.cache.pop(path, None)
        else:
            lane_select._read.cache[path] = saved
    assert "Documented" not in closed, closed
    assert {"changed", "direct", "dispatched"} <= closed, closed
    assert {"changed", "direct", "dispatched"} <= runs, runs


def test_mojo_import_lists_ignore_comment_parentheses_and_keep_aliases():
    path = "bindings/_probe_import_layout.mojo"
    text = '''"""Documentation only:
from bindings.hotpath_helpers_door import not_a_real_import
"""
from bindings.hotpath_device_door import (
    # A comment (with parentheses) must not end the import statement.
    equal_elements_binding,
    cast_elements_binding as cast_alias,  # another comment (after an alias)
    reduce_stat_binding,
)
def nested():
    from core import input_device as input_alias
'''
    caches = (lane_select._read.cache, lane_select._mojo_import_targets.cache,
              lane_select._mojo_import_symbols.cache)
    saved = [cache.get(path) for cache in caches]
    lane_select._read.cache[path] = text
    for cache in caches[1:]:
        cache.pop(path, None)
    try:
        targets, _ = lane_select._mojo_import_targets(path)
        symbols = lane_select._mojo_import_symbols(path)
        for local, original in (("equal_elements_binding", "equal_elements_binding"),
                                ("cast_alias", "cast_elements_binding"),
                                ("reduce_stat_binding", "reduce_stat_binding")):
            assert ("bindings/hotpath_device_door.mojo", original) in targets.get(local, ()), targets
            assert "bindings/hotpath_device_door.mojo" in symbols.get(local, ()), symbols
        assert ("core/input_device.mojo", None) in targets.get("input_alias", ()), targets
        assert "not_a_real_import" not in targets, targets
    finally:
        for cache, old in zip(caches, saved):
            if old is None:
                cache.pop(path, None)
            else:
                cache[path] = old


def test_a_helper_added_to_a_module_every_lane_reaches_selects_its_callers():
    """The lane/algos-neighbors `_buffer.py` shape, on the real files: a new
    helper, and a real estimator (neighbors.NearestNeighbors) that calls it.
    The answer is the lanes that seed NearestNeighbors, not every lane."""
    buf, nb = "python/mojolearn/_buffer.py", "python/mojolearn/neighbors.py"
    old_buf, old_nb = lane_select._read(buf), lane_select._read(nb)
    new_buf = old_buf + "\n\ndef as_f32_dense_probe(obj, *, name):\n    return obj\n"
    head = re.search(r"^class NearestNeighbors\b[^\n]*:\n", old_nb, re.M)
    assert head, "neighbors.py no longer defines NearestNeighbors; pick another caller"
    new_nb = (old_nb[:head.end()] + "    def _probe(self, x):\n        from ._buffer import as_f32_dense_probe\n"
              "        return as_f32_dense_probe(x, name='x')\n\n" + old_nb[head.end():])
    sources, rev = _lane_sets()
    _, why = lane_select.lane_sources()
    seeded = {n for n in sources if "NearestNeighbors" in why[n]["symbols"]}
    assert seeded, "no lane seeds NearestNeighbors; the fixture needs another caller"
    assert len(rev.get(buf, ())) == len(sources), "_buffer.py is no longer reached by every lane"

    unused = _py(new_buf, old_buf, buf)
    assert unused == (["as_f32_dense_probe"], set()), f"an uncalled helper selected {unused}"

    with _Seeded({buf: old_buf, nb: old_nb}, {buf: new_buf, nb: new_nb}):
        names, lanes = lane_select.python_edit_lanes(_FAKE_REF, buf)
        # THE PERTURBATION: without the use walk the callers vanish.
        real = lane_select._uses_of
        lane_select._uses_of = lambda *a: set()
        try:
            _, blind = lane_select.python_edit_lanes(_FAKE_REF, buf)
        finally:
            lane_select._uses_of = real
    assert seeded <= lanes, f"callers of NearestNeighbors missing: {sorted(seeded - lanes)[:5]}"
    assert len(lanes) < len(sources) // 2, f"{len(lanes)} lanes for one helper"
    assert not (seeded & blind), "the use walk is not what found the callers"


def test_a_changed_function_in_a_module_init_imports_selects_its_callers():
    """The lane/algos-decomp `_linalg_impl.py` shape: `qr`'s default changed
    in a module `__init__.py` imports (so every lane reaches it)."""
    path = "python/mojolearn/_linalg_impl.py"
    old = lane_select._read(path)
    # af7c1b0b4b (2026-11-24) gave the computing functions of mojolearn.linalg `device=`.
    sig = 'def qr(a, mode="r", *, device=None):'
    assert sig in old, "qr's signature moved; update this replay"
    got = _py(old.replace(sig, 'def qr(a, mode="reduced", *, device=None):'), old, path)
    assert got is not None, lane_select.PYTHON_EDIT_WHY
    sources, rev = _lane_sets()
    assert "qr" in got[0]
    assert len(got[1]) < len(rev.get(path, ())) // 2, f"{len(got[1])} of {len(rev.get(path, ()))}"
    assert "mamba1" not in got[1] and "kmeans" not in got[1]


# ------------------------------------------------ bindings that grew exports

BIND_OLD = '''"""A probe binding."""
from std.python import PythonObject
from pkg.api import (
    a_py, b_py,
)
from pkg.other import c_impl


def a_binding(x: PythonObject) raises -> PythonObject:
    return c_impl(x)


# ===== a banner the next block drags along
def PyInit__probe() abi("C") -> PythonObject:
    var m = PythonModuleBuilder("_probe")
    m.def_function[a_binding]("a")
    m.def_function[a_py[DevExec]]("a_dev")
    return m.finalize()
'''

BIND_NEW = (BIND_OLD.replace('"""A probe binding."""', '"""A probe binding, reworded."""')
            .replace("    a_py, b_py,\n", "    a_py, b_py,\n    geqrf_py, orgqr_py,\n")
            .replace("from pkg.other import c_impl", "from pkg.other import d_impl, c_impl")
            .replace("\n\n# ===== a banner", "\n\ndef d_binding(x: PythonObject) raises -> PythonObject:\n"
                     "    return d_impl(x)\n\n\n# ===== a banner")
            .replace('    m.def_function[a_py[DevExec]]("a_dev")\n',
                     '    m.def_function[a_py[DevExec]]("a_dev")\n'
                     '    m.def_function[geqrf_py[DevExec]]("geqrf")\n'
                     '    m.def_function[d_binding]("d")\n'))

BIND_MUST_REFUSE = (
    ("an import's module changed", BIND_NEW.replace("from pkg.api import (", "from pkg.api2 import (")),
    ("a one-line import's module changed", BIND_NEW.replace("from pkg.other import d_impl, c_impl",
                                                             "from pkg.other2 import d_impl, c_impl")),
    ("an old function registered under a new name", BIND_NEW.replace(
        'm.def_function[d_binding]("d")', 'm.def_function[a_binding]("d")')),
    ("an existing export name registered again", BIND_NEW.replace('("d")', '("a")')),
    ("an old block edited", BIND_NEW.replace("return c_impl(x)", "return c_impl(x + 1)")),
    ("a newly imported name the old text already used",
     BIND_NEW.replace("    geqrf_py, orgqr_py,\n", "    geqrf_py, orgqr_py, c_impl,\n")),
)


def _bind(new, old=BIND_OLD, path="bindings/_probe_fake.mojo"):
    with _Seeded({path: old}, {path: new}):
        return lane_select.binding_additions(_FAKE_REF, path)


def test_a_binding_edit_that_is_not_only_new_exports_is_refused():
    for label, text in BIND_MUST_REFUSE:
        assert _bind(text) is None, f"{label}: was read as additions"


def test_a_binding_that_gained_imported_and_parametric_exports_is_read_as_additions():
    """The x_decomp and gp binding shapes: new names inside an existing import
    list, a one-line import that gained a name, `m.def_function`, a parametric
    impl, a banner comment that moved, a reworded module docstring."""
    assert _bind(BIND_NEW) == {"geqrf", "d"}


def test_a_grown_host_binding_selects_the_lanes_that_run_it():
    """A host binding has no `binding_use` row of its own; before 2026-09-27 a
    grown host binding selected NO lane. Replayed on the gp host builder:
    since be1b6e817 the entry shim owns PyInit and calls this registration
    function, so new exports belong in the builder's body."""
    path = "bindings/_mojolearn_gp_host.mojo"
    old = lane_select._read(path)
    init = re.search(r"^def build__mojolearn_gp_host\b", old, re.M)
    assert init, "the gp host builder changed shape; update this replay"
    first = re.search(r"^(\s*)(\w+)\.def_function\[[^\n]*\n", old[init.start():], re.M)
    assert first, "the gp host builder no longer registers exports; update this replay"
    at = init.start() + first.end()
    new = (old[:init.start()] + "def probe_export_binding(x: PythonObject) raises -> PythonObject:\n"
           "    return x\n\n\n" + old[init.start():at]
           + f'{first.group(1)}{first.group(2)}.def_function[probe_export_binding]("probe_export")\n'
           + old[at:])
    _, why = lane_select.lane_sources()
    declared = {n for n, ev in why.items() if "_mojolearn_gp_host" in ev.get("declared", ())}
    assert declared, "no lane is declared for the gp host binding; the fixture is wrong"
    with _Seeded({path: old}, {path: new}):
        sel = lane_select.select([path], ref=_FAKE_REF)
    assert "GAINED exports (probe_export)" in sel["reasons"][path], sel["reasons"][path]
    assert declared <= set(sel["lanes"]), sorted(declared - set(sel["lanes"]))[:5]
    assert len(sel["lanes"]) < sel["total"] // 2, len(sel["lanes"])


# ---------------------------------------------------------------- 2026-09-28
# THE CLASSICAL HOST GATE, ENTRY BY ENTRY. After the rewrite of 2026-09-27,
# `--changed-since origin/main` on lane/algos-ann-b (92313095a) refused with
# `UNATTRIBUTED PATH: tools/classical_host_gate.py`: that branch added one
# LANES entry (`ivf-filter`), its PROBE_NAMES entry and the probe helper they
# call. The gate is now read like the manifest: an entry edit selects the lane
# whose entry changed, a helper edit the lanes whose entries reach it, a
# machinery edit the gate's own lanes (never the whole registry), and an edit
# it cannot read is refused by name.

_GATE = os.path.join("tools", "classical_host_gate.py")


def _gate_text():
    return lane_select._read(_GATE)


def _gate_edit(*pairs):
    text = _gate_text()
    for old, new in pairs:
        assert text.count(old) == 1, f"the gate changed shape; update this replay ({old[:60]!r})"
        text = text.replace(old, new)
    return text


def _gate_answer(new, every=None):
    """(lanes, why) for the gate edited to `new`, against the tree's gate."""
    every = set(lane_select.lane_sources()[0]) if every is None else every
    with _Seeded({_GATE: _gate_text()}, {_GATE: new}):
        return lane_select.gate_lanes(_FAKE_REF, _GATE, every)


#: lane/algos-ann-b's edit of the gate (be0049af0), REPLAYED BACKWARDS since
#: 2026-10-10. 825042e59 (2026-09-27) merged that edit into the tree's gate,
#: so applying it again only added a duplicate `_ivf_filter_probe` and
#: duplicate dict keys: the entries read as unchanged, the answer came from the
#: helper path alone, and the unregistered case answered [] instead of a
#: refusal. The "before" gate is now the tree's gate with the branch's three
#: additions taken out; the "after" gate is the tree's.
ANN_B_GATE_ADDITIONS = (
    ("\n\n\ndef _ivf_filter_probe(e, Q):\n"
     '    """identity_break\'s ivf-filter infer probe: `search(filter=)` with every\n'
     '    third indexed row removed, then `n_candidates_` (DEVIATION 5863)."""\n'
     "    import numpy as np\n"
     "    keep = (np.arange(len(e.list_indices_)) % 3) != 0\n"
     "    d, i = e.search(Q, filter=keep)\n"
     "    return (d, i, e.n_candidates_)\n", "\n"),
    ("    # lane/algos-ann-b (2026-09-28): the sample filter over the same saved index.\n"
     "    'ivf-filter': ('IVFIndex', lambda e, X: _ivf_filter_probe(e, X[:64]), {}),\n", ""),
    ("               'ivf-filter': 'search_distances',\n", ""),
)


def _ann_b_answer(every):
    """(lanes, why) for the gate going from before the ann-b edit to the tree's."""
    before = _gate_edit(*ANN_B_GATE_ADDITIONS)
    assert "ivf-filter" not in before, "the gate names ivf-filter elsewhere now; update this replay"
    with _Seeded({_GATE: before}, {_GATE: _gate_text()}):
        return lane_select.gate_lanes(_FAKE_REF, _GATE, every)


def test_the_ann_b_gate_edit_selects_ivf_filter_alone():
    """The branch's own edit, where `ivf-filter` is a registered lane (it is
    on that branch and in this tree): exactly that lane, not the other IVF
    lanes, not all."""
    every = set(lane_select.lane_sources()[0]) | {"ivf-filter"}
    lanes, why = _ann_b_answer(every)
    assert lanes == ["ivf-filter"], (lanes, why)
    assert "entries that changed" in why, why


def test_a_gate_entry_for_no_registered_lane_is_refused_by_name():
    """The same edit where `ivf-filter` is NOT registered: refused, naming the
    entry, never read as selecting nothing. 2d23b2f07 registered `ivf-filter`
    in this tree (tools/identity_lanes/ann.py), so the registry is handed in
    without it, the mirror of the test above."""
    every = set(lane_select.lane_sources()[0]) - {"ivf-filter"}
    lanes, why = _ann_b_answer(every)
    assert lanes is None and "ivf-filter" in why, (lanes, why)


def test_a_gate_entry_edit_is_selected_through_select_by_its_lane():
    new = _gate_edit(("    'ivf-euclidean': ('IVFIndex', lambda e, X: _ivf_probe(e, X[:64]), _IVF_EXTRAS),\n",
                      "    'ivf-euclidean': ('IVFIndex', lambda e, X: _ivf_probe(e, X[:32]), _IVF_EXTRAS),\n"))
    with _Seeded({_GATE: _gate_text()}, {_GATE: new}):
        sel = lane_select.select([_GATE], ref=_FAKE_REF)
    assert not sel["unattributed"], sel["reasons"][_GATE]
    assert sel["by_path"][_GATE] == ["ivf-euclidean"], (sel["by_path"].get(_GATE), sel["reasons"][_GATE])


def test_a_gate_helper_edit_selects_the_lanes_whose_entries_call_it():
    lanes, why = _gate_answer(_gate_edit(("    d, i = e.search(Q)\n    return (d, i, e.n_candidates_)",
                                          "    d, i = e.search(Q[:])\n    return (d, i, e.n_candidates_)")))
    assert lanes and {"ivf", "ivf-euclidean", "ivf-extend"} <= set(lanes), (lanes, why)
    assert all(n.startswith("ivf") for n in lanes), (lanes, why)
    extras, why = _gate_answer(_gate_edit(("'list_data': lambda e, X: e.list_data_,",
                                           "'list_data': lambda e, X: e.list_data_[:],")))
    assert extras and {"ivf", "ivf-euclidean"} <= set(extras), (extras, why)
    assert all(n.startswith("ivf") for n in extras), (extras, why)


def test_a_gate_lane_tuple_edit_selects_the_lanes_it_builds():
    """`_KMEANS_LANES` feeds KIND_PROBES and three spreads: the k-means lanes."""
    lanes, why = _gate_answer(_gate_edit(("'kmeans-sqrt', 'kmeans-classic-pp')", "'kmeans-classic-pp')")))
    assert lanes and "kmeans-sqrt" in lanes, (lanes, why)
    assert all(n.startswith("kmeans") for n in lanes), (lanes, why)


def test_a_gate_machinery_edit_selects_the_gates_lanes_never_every_lane():
    every = set(lane_select.lane_sources()[0])
    lanes, why = _gate_answer(_gate_edit(("    out['seconds'] = round(time.perf_counter() - started, 6)",
                                          "    out['seconds'] = round(time.perf_counter() - started, 3)")))
    gate = lane_select.gate_lane_set() & every
    assert lanes is not None and set(lanes) == gate, (len(lanes or ()), len(gate), why)
    assert len(lanes) < len(every) and "mamba1" not in lanes, (len(lanes), len(every))


def test_a_gate_helper_nothing_names_is_inert_and_says_so():
    lanes, why = _gate_answer(_gate_edit(("\n\n_IVF_EXTRAS = {",
                                          "\n\n\ndef _unused_probe(e, Q):\n    return Q\n\n\n_IVF_EXTRAS = {")))
    assert lanes == [] and "_unused_probe" in why, (lanes, why)


# ---------------------------------------------------------------- 2026-10-12
# MOJO EDITS, DEFINITION BY DEFINITION (lane/lane-select-mojo). lane/apple-holes
# edited MinCovDet, chi2 and GaussianMixture and selected 463 of 507 lanes: a
# changed .mojo file selected every lane whose binding reaches it. The edit is
# now read per definition and per struct method, and a lane is selected when
# an export it calls reaches a changed one through the name graph.

MOJO_BASE = '''"""A probe module."""
from pkg.a import helper, other
from pkg.b import Thing as T

comptime LIMIT = 4


@always_inline
def alpha(x: Int) -> Int:
    # a comment
    return helper(x) + LIMIT


def beta(x: Int) -> Int:
    return other(x)


struct Box[E: AnyType](Movable):
    """A box."""
    var n: Int

    def __init__(out self):
        self.n = 0

    def grow(mut self, k: Int):
        self.n += alpha(k)

    @staticmethod
    def shrink(k: Int) -> Int:
        return T.go(k)


def PyInit__probe() abi("C") -> PythonObject:
    var m = PythonModuleBuilder("_probe")
    m.def_function[beta]("beta")
    return m.finalize()
'''


def _mojo_changed(new, old=MOJO_BASE):
    return lane_select.mojo_changed_definitions(old, new)


def test_a_mojo_edit_is_read_definition_by_definition():
    def one(old, new):
        assert old in MOJO_BASE, old
        return _mojo_changed(MOJO_BASE.replace(old, new, 1))

    assert _mojo_changed(MOJO_BASE) == (set(), "")
    assert one("    # a comment\n", "    # another comment\n")[0] == set(), "a comment compiles to nothing"
    assert one('"""A probe module."""', '"""A probe module, reworded."""')[0] == set()
    assert one("return other(x)", "return other(x + 1)")[0] == {("t", "beta")}
    assert one("self.n += alpha(k)", "self.n += alpha(k) * 2")[0] == {("m", "Box", "grow")}
    assert one("        return T.go(k)", "        return T.go(k + 1)")[0] == {("m", "Box", "shrink")}
    assert one("    var n: Int\n", "    var n: Int\n    var m: Int\n")[0] == {("t", "Box")}, \
        "a field is the struct's header"
    assert one("comptime LIMIT = 4", "comptime LIMIT = 5")[0] == {("t", "LIMIT")}
    # An import that binds a name differently changes every definition naming it.
    got = one("from pkg.b import Thing as T", "from pkg.c import Thing as T")[0]
    assert got == {("m", "Box", "shrink")}, got
    # A new method on a struct is that method, not the struct.
    got = one("    @staticmethod\n", "    def extra(self) -> Int:\n        return 1\n\n    @staticmethod\n")[0]
    assert got == {("m", "Box", "extra")}, got
    # A removed method may leave a trait default behind: the header stands for it.
    got = one("    def grow(mut self, k: Int):\n        self.n += alpha(k)\n\n", "")[0]
    assert ("t", "Box") in got and ("m", "Box", "grow") in got, got


def test_a_mojo_edit_outside_named_definitions_keeps_the_whole_file():
    for label, old, new in (
            ("a module-level statement", "comptime LIMIT = 4\n", "comptime LIMIT = 4\ncomptime assert LIMIT > 0\n"),
            ("a star import", "from pkg.a import helper, other\n", "from pkg.a import *\n"),
            ("the module init", '    m.def_function[beta]("beta")\n',
             '    m.def_function[beta]("beta")\n    m.def_function[alpha]("alpha")\n'),
            ("an unclosed bracket", "return other(x)", "return other(x"),
    ):
        assert old in MOJO_BASE, label
        changed, why = _mojo_changed(MOJO_BASE.replace(old, new, 1))
        assert changed is None and why, f"{label}: was narrowed to {changed}"


def _insert_after_signature(text, head, line):
    """`text` with `line` inserted as the first body line of the definition
    whose header starts with `head` (its signature may span lines)."""
    at = text.index(head)
    end = at
    while True:
        nl = text.index("\n", end)
        if text[end:nl].split("#", 1)[0].rstrip().endswith(":"):
            return text[:nl + 1] + line + text[nl + 1:]
        end = nl + 1


def _mojo_select(path, new):
    with _Seeded({path: lane_select._read(path)}, {path: new}):
        return lane_select.select([path], ref=_FAKE_REF)


def test_a_hunk_inside_one_mojo_def_selects_only_the_lanes_reaching_it():
    """The apple-holes chi2 shape: a body edit to `chi2_quantile` selects the
    lanes whose exports reach it, not every lane that compiles x_decomp."""
    path = "x_decomp/chi2.mojo"
    old = lane_select._read(path)
    new = _insert_after_signature(old, "def chi2_quantile(", "    var _lane_select_probe = 0\n")
    _, rev = _lane_sets()
    hit = rev.get(path, set())
    assert len(hit) > 20, "x_decomp/chi2.mojo is reached by few lanes; the case proves nothing"
    sel = _mojo_select(path, new)
    reason = sel["reasons"][path]
    assert reason.startswith("a Mojo source whose diff is confined to named definitions "
                             "(x_decomp/chi2.mojo:chi2_quantile)"), reason
    got = set(sel["lanes"])
    # 2026-10-24: lanes that reach x_decomp's exports through the shared classical
    # owner (decomp_native_call and the other aliased runtime-classical entries,
    # routed since host_routes follows HOST_IMPORT_ALIASES) select the hunk too;
    # each carries an unresolved-native-dispatch record (Mac at d3f7b7fdb: 124 of
    # 176, all recorded). The narrow bound applies to the lanes WITHOUT a record.
    limited = {row["lane"] for row in sel.get("precision_limitations", ()) if path in row["paths"]}
    assert got <= hit and len(got - limited) < len(hit) // 2, (len(got), len(got - limited), len(hit))
    for lane in got & limited:
        _reported_native_limitation(sel, path, lane)
    for lane in got:
        chain = " ".join(sel["chains"][lane])
        assert chain.endswith("x_decomp/chi2.mojo:chi2_quantile") or "kept whole-file" in chain, chain


def test_a_mojo_struct_method_hunk_selects_the_callers_of_that_method():
    """A body edit to `Kit.lda_bound` selects the lanes that reach Kit AND
    name `lda_bound`; an edit to Kit's header selects every lane reaching Kit."""
    path = "x_decomp/kit.mojo"
    old = lane_select._read(path)
    meth = _insert_after_signature(old, "    def lda_bound(", "        var _lane_select_probe = 0\n")
    assert "struct Kit[E: Exec](Movable):\n    var one: Mat\n" in old, "Kit's header moved; update this replay"
    head = old.replace("struct Kit[E: Exec](Movable):\n    var one: Mat\n",
                       "struct Kit[E: Exec](Movable):\n    var one: Mat\n    var _lane_select_probe: Int\n", 1)
    _, rev = _lane_sets()
    hit = rev.get(path, set())
    m_sel, h_sel = _mojo_select(path, meth), _mojo_select(path, head)
    assert "(x_decomp/kit.mojo:Kit.lda_bound)" in m_sel["reasons"][path], m_sel["reasons"][path]
    assert "(x_decomp/kit.mojo:Kit)" in h_sel["reasons"][path], h_sel["reasons"][path]
    m_lanes, h_lanes = set(m_sel["lanes"]), set(h_sel["lanes"])
    assert m_lanes <= h_lanes <= hit, (len(m_lanes), len(h_lanes), len(hit))
    if m_lanes == h_lanes:
        # The current shared owner cannot prove a narrower operation set.
        # Require a limitation/opaque-route record for EVERY retained lane;
        # the independent proved-caller control below must still narrow.
        limited = {row["lane"] for row in m_sel.get("precision_limitations", ()) if path in row["paths"]}
        kept = {n for n, c in m_sel["chains"].items() if "kept whole-file" in " ".join(c)}
        assert m_lanes <= limited | kept, "unexplained method-graph widening"
        for lane in limited:
            _reported_native_limitation(m_sel, path, lane)
    for lane in m_lanes - {n for n, c in m_sel["chains"].items() if "kept whole-file" in " ".join(c)}:
        assert m_sel["chains"][lane][0].endswith("x_decomp/kit.mojo:Kit.lda_bound"), m_sel["chains"][lane]


def test_method_edits_narrow_proved_callers(monkeypatch):
    path = "selector_fixture/methods.mojo"
    old = ("struct Box(Movable):\n    var value: Int\n"
           "    def changed(self) -> Int:\n        return 1\n"
           "    def other(self) -> Int:\n        return 2\n")
    monkeypatch.setitem(lane_select._GIT_SHOW, f"{_FAKE_REF}:{path}", old)
    monkeypatch.setattr(lane_select, "_LANE_DEVICE_CALLS", None)
    monkeypatch.setattr(lane_select, "_LANE_SEED_CALLS", {
        name: [("fixture.mojo", False, (name,), {path})] for name in ("changed", "other")})

    class Graph:
        def closure(self, src, export, operations=None):
            return {("t", path, "Box"): None, ("m", path, "Box", export): None}

    monkeypatch.setitem(lane_select._read.cache, path, old.replace("return 1", "return 3"))
    method = lane_select.mojo_edit_lanes(_FAKE_REF, path, {"changed", "other"}, Graph())
    monkeypatch.setitem(lane_select._read.cache, path,
                        old.replace("var value: Int", "var value: Int\n    var extra: Int"))
    header = lane_select.mojo_edit_lanes(_FAKE_REF, path, {"changed", "other"}, Graph())
    assert method is not None and header is not None
    assert method[1] == {"changed"} and header[1] == {"changed", "other"}
    assert not method[3] and not header[3]


def test_a_mojo_module_level_hunk_keeps_every_lane_that_compiles_the_file():
    path = "x_decomp/chi2.mojo"
    old = lane_select._read(path)
    assert "comptime CHI2_BISECT = 80\n" in old, "chi2.mojo changed shape; update this replay"
    new = old.replace("comptime CHI2_BISECT = 80\n", "comptime CHI2_BISECT = 80\ncomptime assert CHI2_BISECT > 0\n", 1)
    _, rev = _lane_sets()
    sel = _mojo_select(path, new)
    assert set(sel["lanes"]) == rev[path], (len(sel["lanes"]), len(rev[path]))
    assert "whole file" in sel["reasons"][path] and "module-level text" in sel["reasons"][path], \
        sel["reasons"][path]


def test_a_lane_whose_export_mapping_is_unknown_keeps_the_whole_file_rule(monkeypatch):
    """A lane with no recorded binding contributions, or one that reaches the
    file through a binding whose exports it does not call, is kept."""
    # A synthetic caller graph tests this fallback independently of whether
    # today's shared native owners leave any real chi2 callers narrowable.
    # Include a proved caller and a proved non-caller as positive/negative
    # controls; unknown and opaque contributions must retain the file.
    path = "selector_fixture/ops.mojo"
    old = "def changed() -> Int:\n    return 1\n"
    new = old.replace("return 1", "return 2")
    monkeypatch.setitem(lane_select._read.cache, path, new)
    monkeypatch.setitem(lane_select._GIT_SHOW, f"{_FAKE_REF}:{path}", old)
    monkeypatch.setattr(lane_select, "_LANE_DEVICE_CALLS", None)
    monkeypatch.setattr(lane_select, "_LANE_SEED_CALLS", {
        "caller": [("fixture.mojo", False, ("changed",), {path})],
        "noncaller": [("fixture.mojo", False, ("unrelated",), {path})],
        "opaque": [("fixture.mojo", True, (), {path})],
    })

    class Graph:
        def closure(self, src, export, operations=None):
            return {("t", path, "changed"): None} if export == "changed" else {}

    result = lane_select.mojo_edit_lanes(_FAKE_REF, path,
        {"caller", "noncaller", "unknown", "opaque"}, Graph())
    assert result is not None
    _, selected, chains, kept = result
    assert selected == {"caller", "unknown", "opaque"}
    assert kept == {"unknown", "opaque"}
    assert "no recorded binding contributions" in chains["unknown"][0]
    assert "calls no export" in chains["opaque"][0]


# --------------------------------------------------------------------------
# THE VERIFIER'S ORCHESTRATION IS INERT; ITS BYTES ARE EVERY LANE (Andrew, 2026-10-13).
# A crash-handling edit of `cmd_verify_all` (0d7052751) must not re-record every lane; an edit
# of `run_cell`, which builds the hashed parts every verify cell compares, still must.

def test_verify_harness_orchestration_is_inert_and_bytes_are_every_lane():
    path = lane_select.VERIFY_ALL
    base = lane_select._read(path)
    every = len(lane_select.all_lanes())
    driver = base.replace("crash_streak_limit = 3", "crash_streak_limit = 4", 1)
    assert driver != base, "the cmd_verify_all anchor moved; pick another orchestration line"
    feeding = base.replace("    X, yc, yr = data\n    parts = tuple(vref.PARTS)",
                           "    X, yc, yr = data\n    X = X[::-1]\n    parts = tuple(vref.PARTS)", 1)
    assert feeding != base, "the run_cell anchor moved; pick another byte-feeding line"
    module = base + "\nPARTS_OVERRIDE = 1\n"
    added = base + "\n\ndef _a_new_report_helper():\n    return 1\n"
    try:
        for text in (driver, added):
            ref = _with_fake(path, text, base)
            sel = lane_select.select([path], ref=ref)
            assert not sel["lanes"] and not sel["unattributed"] and path in sel["inert"], sel["reasons"]
            assert "orchestration" in sel["reasons"][path]
        for text, word in ((feeding, "run_cell"), (module, "module-level")):
            ref = _with_fake(path, text, base)
            sel = lane_select.select([path], ref=ref)
            assert path in sel["every_rules"] and len(sel["lanes"]) == every, sel["reasons"]
            assert word in sel["reasons"][path], sel["reasons"][path]
        # no ref: nothing can be read, so it is bytes
        assert path in lane_select.select([path])["every_rules"] or \
            "docstrings" in lane_select.select([path])["reasons"][path]
    finally:
        _drop_fake(path)
    worker = lane_select.VERIFY_ORCHESTRATION_FILES[0]
    sel = lane_select.select([worker], ref="HEAD~1")
    assert not sel["lanes"] and not sel["unattributed"], sel["reasons"]


def test_release_build_only_keeps_the_lanes_whose_bindings_build():
    """MOJOLEARN_RELEASE_BUILD_ONLY=svm: the svm binding's own source still
    selects its lanes; a Mojo source only another binding compiles is inert,
    because the published bytes of that binding ship (tools/release_reuse.py)."""
    import lane_map_import_graph
    svm = lane_map_import_graph.mojo_closure(os.path.join("bindings", "build_svm.sh"))[0]
    gbdt = lane_map_import_graph.mojo_closure(os.path.join("bindings", "build_gbdt.sh"))[0]
    only_gbdt = sorted(p for p in gbdt - svm if p.endswith(".mojo"))
    assert only_gbdt, "no Mojo source is gbdt's alone; the case proves nothing"
    own = os.path.join("bindings", "_mojolearn_svm.mojo")
    assert own in svm
    saved = os.environ.get(lane_select.RELEASE_BUILD_ONLY_ENV)
    os.environ[lane_select.RELEASE_BUILD_ONLY_ENV] = "svm"
    try:
        sel = lane_select.select([only_gbdt[0]])
        assert not sel["lanes"] and only_gbdt[0] in sel["inert"], sel["reasons"]
        assert lane_select.RELEASE_BUILD_ONLY_ENV in sel["reasons"][only_gbdt[0]]
        assert lane_select.build_only_inert(own, frozenset({"svm"})) is None
        assert lane_select.build_only_inert("python/mojolearn/_backend.py", frozenset({"svm"})) is None
        # a list naming no build script never makes a path inert
        assert lane_select.build_only_inert(only_gbdt[0], frozenset({"no_such_binding"})) is None
    finally:
        if saved is None:
            os.environ.pop(lane_select.RELEASE_BUILD_ONLY_ENV, None)
        else:
            os.environ[lane_select.RELEASE_BUILD_ONLY_ENV] = saved


def _import_time_case():
    """A real module every lane imports (`package_import_time_closure`) with a
    top-level def whose body can take one more statement."""
    path = "python/mojolearn/neural_inference.py"
    assert path in lane_select.package_import_time_closure(), "pick a module `import mojolearn` runs"
    old = lane_select._read(path)
    fn = next(n for n in ast.parse(old).body if isinstance(n, ast.FunctionDef))
    lines = old.split("\n")
    last = fn.body[0]
    indent = " " * last.col_offset
    body = "\n".join(lines[:last.end_lineno] + [indent + "_lane_select_probe = 0"] + lines[last.end_lineno:])
    top = old + "\n_LANE_SELECT_PROBE = 0\n"
    return path, old, body, top


def test_an_import_time_edit_of_a_module_every_lane_imports_selects_every_lane():
    """2026-11-05: `import mojolearn` runs this file's top level in every lane
    (`__init__.py` -> `_samba_impl.py` -> `_native_samba_bridge.connect` ->
    `_connect_admission`), whatever its door map says."""
    path, old, _body, top = _import_time_case()
    with _Seeded({path: old}, {path: top}):
        sel = lane_select.select([path], ref=_FAKE_REF)
    assert set(sel["lanes"]) == set(lane_select.lane_sources()[0]), (len(sel["lanes"]), sel["reasons"][path])
    assert "import-time code changed" in sel["reasons"][path], sel["reasons"][path]


def test_a_body_only_edit_of_the_same_module_keeps_todays_selection():
    """THE OTHER SIDE: a def-body edit runs nothing at import, so the
    per-definition rule decides exactly as it did without the import-time
    rule; and that rule fires again for the top-level edit (the arm that
    must change)."""
    path, old, body, top = _import_time_case()
    with _Seeded({path: old}, {path: body}):
        assert not lane_select.import_time_code_changed(_FAKE_REF, path)
        got = lane_select.select([path], ref=_FAKE_REF)
        real = lane_select.import_time_code_changed
        lane_select.import_time_code_changed = lambda ref, p: False
        try:
            before = lane_select.select([path], ref=_FAKE_REF)
        finally:
            lane_select.import_time_code_changed = real
    assert got["lanes"] == before["lanes"], (len(got["lanes"]), len(before["lanes"]))
    with _Seeded({path: old}, {path: top}):
        assert lane_select.import_time_code_changed(_FAKE_REF, path)


# ------------------------------------------- glue attribution (2026-11-05)
def test_an_import_time_glue_edit_keeps_every_lane_that_runs_it_and_an_uncalled_helper_none():
    """lane-select-glue-attribution, finding 1: `_distributed_program.py`'s
    `_connect_owned_programs` is RUN at import by `ops.py` (module level, `_connect_owned_programs(dict(_SESSION_CONNECTIONS, ...))`),
    so a change to its body reaches every lane that loads `ops.py`. It
    registers providers in a process-wide native registry and can raise at
    import (the fca4c4773e fix was exactly that on Apple), and no rule proves
    which lanes read that registry, so it stays broad: SELECTED. A new helper
    nothing calls in the same file selects no lane: NOT SELECTED."""
    path, ops = "python/mojolearn/_distributed_program.py", "python/mojolearn/ops.py"
    old = lane_select._read(path)
    # 59e717f2e5 (2026-11-25): the call still runs at import, over the mode connections plus the
    # CPU connection of a GPU set (`_connect_owned_programs(dict(_SESSION_CONNECTIONS, ...))`).
    assert re.search(r"^_connect_owned_programs\((dict\()?_SESSION_CONNECTIONS\b", lane_select._read(ops), re.M), \
        "ops.py no longer runs _connect_owned_programs at import; re-derive the case"
    anchor = "    from types import SimpleNamespace\n"
    assert anchor in old
    sources, rev = _lane_sets()
    loaders = rev.get(path, set()) & rev.get(ops, set())
    assert loaders, "no lane loads ops.py; the case proves nothing"

    changed = old.replace(anchor, anchor + "    _probe_unused = len(connections)\n", 1)
    with _Seeded({path: old}, {path: changed}):
        got = lane_select.python_edit_lanes(_FAKE_REF, path)
        why = lane_select.PYTHON_EDIT_WHY.get(f"{_FAKE_REF}:{path}", "")
    assert got is not None and "_connect_owned_programs" in got[0], got
    assert loaders <= got[1], f"{len(loaders - got[1])} lane(s) that run the import-time edit were dropped"
    assert ops in why and "_connect_owned_programs" in why, why

    helper = old + "\n\ndef _probe_glue_helper(x):\n    return x\n"
    assert _py(helper, old, path) == (["_probe_glue_helper"], set())


# ------------------------------------- the remembered map across resets and processes (2026-11-26)
def test_a_reset_does_not_change_what_the_remembered_map_is_keyed_on():
    """`_ls_identities()` is the remembered map's key on the module's own functions and values. The
    memos a reset drops and the reset counter are outputs: `_RESET_COUNT` (a new int per reset) and
    `_IMPORT_TIME_CLOSURE` were keyed on, so no map was ever handed back after a reset and every probe
    of a clean tree derived the whole map again (this file: 36 min at -n 10). No derivation here."""
    before = lane_select._ls_identities()
    lane_select.reset_caches()
    lane_select.reset_caches()
    after = lane_select._ls_identities()
    assert after == before, sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    # THE ARM THAT MUST CHANGE: a replaced function is still a different key.
    real = lane_select.harness_lanes
    lane_select.harness_lanes = lambda *a, **k: None
    try:
        assert lane_select._ls_identities() != before
    finally:
        lane_select.harness_lanes = real


def test_the_disk_map_round_trips_and_is_bypassed_for_a_seeded_edit():
    """`_LaneMapDisk` stores the map a clean checkout derived and hands it to the next process; a
    seeded read-cache text, a replaced function or a cache turned off bypasses it. The tree state
    and the genuine-function check are stood in for, and a tiny map replaces the real one; the real
    map is put back by the reset below and the autouse fixture."""
    import tempfile
    names = ("_LANE_SOURCES", "_LANE_SEED_CALLS", "_LANE_PRECISION_PATHS", "_LANE_CPU_ROUTE_ONLY",
             "_LANE_DEVICE_CALLS", "_LS_MEMO")
    saved = {n: getattr(lane_select, n) for n in names}
    saved_ops = dict(lane_select.LANE_OPERATIONS)
    real_state, real_genuine = lane_select._select_tree_state, lane_select._select_cache_genuine
    env = os.environ.get(lane_select.SELECT_CACHE_ENV)
    tiny = ({"alpha": {"core/a.mojo"}}, {"alpha": {"declared": []}})
    with tempfile.TemporaryDirectory() as cache:
        try:
            os.environ[lane_select.SELECT_CACHE_ENV] = cache
            lane_select._select_tree_state = lambda dirty=False: (dict(head="h", tree="t", ignored="i", ignored_files=0), None)
            lane_select._select_cache_genuine = lambda: True
            lane_select._read.cache.clear()
            lane_select._LANE_SOURCES, lane_select._LANE_SEED_CALLS = tiny, {"alpha": {}}
            lane_select._LANE_PRECISION_PATHS, lane_select._LANE_CPU_ROUTE_ONLY = {}, {}
            lane_select._LANE_DEVICE_CALLS = {}
            lane_select.LANE_OPERATIONS.clear()
            with lane_select._LaneMapDisk() as disk:
                assert disk.key is not None and not disk.loaded
                disk.store()
            assert os.listdir(os.path.join(cache, "map")), "nothing was stored"
            lane_select._LANE_SOURCES = None
            with lane_select._LaneMapDisk() as disk:
                assert disk.loaded and lane_select._LANE_SOURCES == tiny
            # THE ARMS THAT MUST BYPASS: a seeded text, a replaced function, the cache off.
            lane_select._read.cache["<seeded>"] = "not a file"
            assert lane_select._ls_disk_key()[0] is None
            lane_select._read.cache.pop("<seeded>")
            lane_select._select_cache_genuine = lambda: False
            assert lane_select._ls_disk_key()[0] is None
            lane_select._select_cache_genuine = lambda: True
            os.environ[lane_select.SELECT_CACHE_ENV] = "off"
            assert lane_select._ls_disk_key()[0] is None
        finally:
            lane_select._select_tree_state, lane_select._select_cache_genuine = real_state, real_genuine
            if env is None:
                os.environ.pop(lane_select.SELECT_CACHE_ENV, None)
            else:
                os.environ[lane_select.SELECT_CACHE_ENV] = env
            for n, v in saved.items():
                setattr(lane_select, n, v)
            lane_select.LANE_OPERATIONS.clear()
            lane_select.LANE_OPERATIONS.update(saved_ops)
            lane_select.reset_caches()      # the autouse fixture restores the real map's memos


def test_a_name_bound_in_the_lane_is_not_a_harness_global():
    """Lane cov-audit-all (2026-12-01): sequence-projected-lstm defines `def run(...)` and calls it bare, and calls
    `program.run(...)`; neither is the harness's entry point `run`. A bound name (parameter, assignment, nested def,
    import, loop target) is local; a name declared `global` is not."""
    tree = ast.parse(
        "def lane(ml, X):\n"
        "    def run(seq):\n"
        "        return helper(seq)\n"
        "    y = run(X)\n"
        "    for k in range(2):\n"
        "        y = y + k\n"
        "    import os as osmod\n"
        "    program.run(y)\n"
        "    return _fit(y, osmod)\n"
        "def other():\n"
        "    global run\n"
        "    run = 1\n"
        "    return run\n")
    names = lane_select._global_bare_names(tree.body[0])
    assert "run" not in names and "y" not in names and "k" not in names and "osmod" not in names
    assert {"helper", "program", "_fit", "range"} <= names
    assert "run" in lane_select._global_bare_names(tree.body[1])
