#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A RELEASE REBUILDS AND RE-RECORDS ONLY THE FAMILIES THAT CHANGED (AGENTS.md part 4, Andrew 2026-11-28).

    python3 tools/release_families.py check [--lanes-file F] [--loads] [--records DIR]
                                                                         every binding and lane has one family; with
                                                                         --records, each declared lane loaded only its own
    python3 tools/release_families.py derive [--write]                   the lanes' families, from what they load
    python3 tools/release_families.py plan [--commit HEAD] [--json OUT]  the per-family REUSE/BUILD table
    python3 tools/release_families.py loaders [--bindings a,b]            per binding, the lanes that load it
    python3 tools/release_families.py records DIR                         each declared lane loaded only its own families
    python3 tools/release_families.py lanes --plan PLAN.json [--lanes-file F | --families a,b]
                                                                         the lanes a plan records, one csv line

THE MAP is bindings/release_families.json: every binding the release ships belongs to exactly one family, plus
`shared`, and every verify lane to THE SET of families it loads (one family, or a list of several; `shared` for a lane
whose loads are unknown). `check` refuses a binding or lane with no family (and, with --loads, a lane that loads a
binding outside its set and shared), a merged file of bindings/merged_groups.json that holds
bindings of two families (merged_span_problems), and a Python glue file with no family or with a family another
family's code imports (python_problems).

THE PYTHON GLUE (`python.rules` in the map) is in a family's identity too: no binary reads a Python file, so a family
whose Python files changed since the previous release keeps its binaries and RECORDS its lanes (python_glue, apply).
Verification tooling is not product glue and is in no family (the map's `_doc` says where the line is).

THE DECISION is code, from the binding identities tools/release_reuse.py computes (never an agent's reading of a
diff). `apply` turns its per-binding REUSE/BUILD rows into whole families:
  * a family BUILDS when any of its bindings has a changed identity, on any target or set (the reason names the
    binding and what changed: closure files, flags, toolchain, builders);
  * a family that shares a merged file (bindings/merged_groups.json: one `mojo build`, one .so) with a BUILD family
    builds too, because that file's bytes are rebuilt and no longer the bytes its columns were recorded from;
  * `shared` builds when the Linux runtime closure (.libs) builds;
  * --rebuild-all builds every family;
  * every row of a BUILD family becomes BUILD; a REUSE family ships the previous release's bytes.
A family RECORDS on every device when it builds. A LANE records when any family of its set records (lanes_to_record):
a lane that loads linear and trees keeps its columns through a release that changed only neural. `shared`'s own lanes
(unknown loads) record whenever any family records.

`shared` IS DECIDED PER BINDING (lane selector-shared-1, 2026-11-28). `shared` holds hosts whose closures carry code
of every family (`_mojolearn_runtime_composition_host`, `_mojolearn_runtime_parallel_host`), so an edit in one
family's code changes their identity; when that recorded every family, the family rule saved nothing. The map names,
per lane, the shared ITEMS the lane loads (`lane_shared`, written by `derive --write`): the shared bindings among
what it loads (lane_loads) and what `import mojolearn` itself runs (lane_select.import_called_bindings), and the
shared `python.rules` patterns that match a Python file it runs. Then:
  * a changed shared binding builds alone, with the members of its merged file (the other shared rows stay REUSE);
  * a lane records for a shared change only when a changed item is in its set (`shared_changed` in the plan); when a
    host's identity changes because of a file that also belongs to a family's own bindings, the lanes are the union
    of that family's lanes and the host's loaders, nothing more;
  * unknown is every lane: a lane with no set, an item the map did not know when the sets were written
    (`shared_items`), the Linux runtime closure (.libs), --rebuild-all, a changed Python file no rule matches.
A map with no `lane_shared` at all behaves as before: a shared change records every family.

THE HARNESS IS IN THE DECISION TOO (audit finding 3, 2026-11-28). A lane records, whatever its families' verdict,
when its fixture revision in the harness (tools/identity_break.py LANE_REVISIONS, and the `revision=` of its
`_batch_decl`) differs from the revision the reference table holds for it, and every lane records when the harness
code itself (HARNESS_PATHS, compared as syntax trees without the revision values, comments and docstrings) differs
from the harness at the commit a kept cell was recorded at (harness_owed, folded in by settle): a change to a shared
harness function is not expressed per lane, so nothing says which lane it left alone.
`settle` then refuses to keep a family whose recorded columns do not rest on the bytes shipped (`kept_refusals`): every cell of every lane of a kept
family must come from a record that ran installed release wheels, taken at a commit where each of the family's
bindings had today's identity. Anything else records.

A LANE MAY DECLARE WHAT IT TESTS (lane post090-verify-split-1, 2026-12-01). `derive` reads a lane's families from
tools/lane_select.py, a static closure over every name the lane's Python can reach; on the round 14 tree 879 of
1,107 lanes came out with two to seventeen families (docs/plans/VERIFY_FAMILY_SPLIT_2026-12-01.md), so a change to
one family recorded most lanes. `lane_tests` in the map names, per lane, the families the lane TESTS; a declared lane
takes that set instead of the derived one (`Families.lane_families`). The declaration is checked against what the
lane's process actually loaded, never trusted:
  * the identity harness records, per record, the bindings and the package's Python modules its process loaded
    (`package.bindings`, `package.loaded_python`, `package.loads_protocol` = lane-loads-v1; the provenance no longer
    imports `_verify`, whose import loads every family);
  * `record_problems` (check --records DIR) refuses a record of a declared lane that loaded a binding or a Python
    glue file of a family outside the declaration and `shared`, or that carries no lane-loads-v1 loads; a process
    that ran several lanes is judged whole against each lane's own declaration, which can only refuse more (the
    smoke and the recorder group lanes by declared set so that it does not);
  * `kept_refusals` keeps a declared lane's columns only when the record behind every cell passes the same test.
A lane that starts loading another family therefore fails its check at the next smoke and records at the next
release: the declaration cannot rot. `check --loads` no longer judges a declared lane by its static loads (they are
the over-approximation the declaration replaces).

Nothing here builds, rents or records. Tests: tools/test_release_reuse_families.py.
"""
import argparse
import ast
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

MAP = ROOT / "bindings" / "release_families.json"
#: the declarations (`lane_tests`), one file per group of families so that lanes of different families edit
#: different files: {lane: family or [families]}, a `_doc` key ignored
LANE_TESTS = "bindings/lane_tests"
MERGED = ROOT / "bindings" / "merged_groups.json"
SCHEMA = "mojolearn.release-families.v1"
PLAN_SCHEMA = "mojolearn.release-family-plan.v1"
SHARED = "shared"
#: the `python.rules` family of a file that is not product glue (verification tooling, tests, documents)
PY_NOT_GLUE = "-"
TABLE = "bindings/mojolearn/verify_reference/table.json"
RECORDS = "verification/records/identity"
#: identity column class -> the published wheel (release_reuse.previous_release key) its device bytes ship in
CLASS_WHEEL = {"nvidia": "nvidia", "ptx": "nvidia", "amd": "amd", "apple": "macos", "cpu": "linux"}
#: a shared item that is a `python.rules` pattern is written with this prefix; a shared binding is its own name
SHARED_PY = "py:"
#: the shared item of a changed Python file that no rule of the map matches: no lane's set holds it (every lane records)
SHARED_PY_UNMATCHED = "py:<no rule>"
#: the verification harness: the file, the lane fragments and, under python.root, the verifier modules
HARNESS = "tools/identity_break.py"
HARNESS_PATHS = (HARNESS, "tools/identity_lanes")
HARNESS_PY = "_verify*.py"


class Families:
    """bindings/release_families.json, validated: every name in one family, every family named."""

    def __init__(self, doc, metal1_suffix="_m1"):
        if doc.get("schema") != SCHEMA:
            raise SystemExit("release_families: %s is not %s" % (doc.get("schema"), SCHEMA))
        self.doc = doc
        self.families = dict(doc.get("families") or {})
        if SHARED not in self.families:
            raise SystemExit("release_families: the map has no %r family" % SHARED)
        self.by_binding = {}
        for fam, names in self.families.items():
            for name in names:
                if name in self.by_binding:
                    raise SystemExit("release_families: %s is in two families (%s, %s)"
                                     % (name, self.by_binding[name], fam))
                self.by_binding[name] = fam
        #: lane -> ONE family (a string; `shared`: its loads are unknown, it records whenever any family does) or
        #: THE SET of families it loads (a list of two or more, none of them `shared`)
        self.lanes = dict(doc.get("lanes") or {})
        self.rules = [tuple(r) for r in (doc.get("lane_rules") or [])]
        for lane, value in list(self.lanes.items()) + [(p, f) for p, f in self.rules]:
            if not isinstance(value, (str, list, tuple)) or not all(isinstance(f, str) for f in _as_set(value)):
                raise SystemExit("release_families: %s must name a family or a list of families, not %r"
                                 % (lane, value))
            for fam in _as_set(value):
                if fam not in self.families:
                    raise SystemExit("release_families: %s names the unknown family %r" % (lane, fam))
        self.metal1_suffix = metal1_suffix
        #: bindings/merged_groups.json as loaded with the map (load, load_at); None: apply reads the tooling's
        self.merged = None
        #: THE PYTHON GLUE: `python.rules` are [pattern, family] over the tracked files under `python.root`
        py = doc.get("python") or {}
        self.py_root = str(py.get("root") or "bindings/mojolearn").strip("/")
        self.py_rules = [tuple(r) for r in (py.get("rules") or [])]
        #: lane -> the frozenset of `shared` items it loads (`derive --write`: `lane_shared` names a list of
        #: `shared_sets`, or holds the list). A lane it does not name, or names badly, is unknown: it records on any
        #: shared change.
        sets = doc.get("shared_sets") or {}
        self.lane_shared = {}
        for lane, ref in (doc.get("lane_shared") or {}).items():
            items = sets.get(ref) if isinstance(ref, str) else ref
            if isinstance(items, (list, tuple)) and all(isinstance(i, str) for i in items):
                self.lane_shared[lane] = frozenset(items)
        #: the shared items the map knew when the sets were written; any other item is loaded by every lane
        self.shared_known = frozenset(i for i in (doc.get("shared_items") or []) if isinstance(i, str))
        #: lane -> THE DECLARED SET of families the lane tests (`lane_tests`, written by hand, checked against the
        #: records: record_problems, kept_refusals). It wins over the derived `lanes` entry.
        self.lane_tests = {}
        for lane, value in (doc.get("lane_tests") or {}).items():
            if lane.startswith("_"):
                continue        # a `_doc` key
            fams = sorted(set(_as_set(value))) if isinstance(value, (str, list, tuple)) else []
            if not fams or not all(isinstance(f, str) for f in fams):
                raise SystemExit("release_families: lane_tests %s must name a family or a list of families, not %r"
                                 % (lane, value))
            for f in fams:
                if f == SHARED or f not in self.families:
                    raise SystemExit("release_families: lane_tests %s names %r: a declaration names the families "
                                     "the lane tests, never shared or an unknown family" % (lane, f))
            self.lane_tests[lane] = tuple(fams)

    def base(self, name):
        """The binding NAME without the Metal 1 suffix, when only the suffixed form is not in the map."""
        if name not in self.by_binding and self.metal1_suffix and name.endswith(self.metal1_suffix):
            return name[:-len(self.metal1_suffix)]
        return name

    def shared_items(self, lane):
        """The frozenset of shared items the lane loads, or None when the map does not say (unknown)."""
        return self.lane_shared.get(lane)

    def python_rule(self, rel):
        """(pattern, family) of the first `python.rules` rule that matches REL, or None."""
        for pattern, fam in self.py_rules:
            if fnmatch.fnmatchcase(rel, pattern):
                return pattern, fam
        return None

    def current_shared_items(self):
        """Every shared item of this map: the bindings of `shared` and its `python.rules` patterns."""
        return {self.base(b) for b in self.families[SHARED]} | {
            SHARED_PY + pattern for pattern, fam in self.py_rules if fam == SHARED}

    def names(self):
        """The families, shared first, the rest in map order."""
        return [SHARED] + [f for f in self.families if f != SHARED]

    def binding(self, name):
        fam = self.by_binding.get(name)
        if fam is None and self.metal1_suffix and name.endswith(self.metal1_suffix):
            fam = self.by_binding.get(name[:-len(self.metal1_suffix)])
        return fam

    def declared(self, name):
        """The families the lane NAME declares it tests (`lane_tests`), a sorted tuple, or None."""
        return self.lane_tests.get(name)

    def lane_families(self, name):
        """THE SET of families the lane NAME loads, as a sorted tuple: one family, or several; `(shared,)` for a
        lane whose loads are unknown (it records whenever any family records); None for a lane the map does not
        have. A list that is empty or names `shared` is read as unknown, the safe side. A lane with a declaration
        (`lane_tests`) has the declared set: what its records show it loads (record_problems)."""
        if name in self.lane_tests:
            return self.lane_tests[name]
        value = self.lanes.get(name)
        if value is None:
            for pattern, fam in self.rules:
                if fnmatch.fnmatchcase(name, pattern):
                    value = fam
                    break
        if value is None:
            return None
        fams = tuple(sorted(set(_as_set(value))))
        return fams if fams and SHARED not in fams else (SHARED,)

    def lane(self, name):
        """The lane's one family; `shared` for a lane of several families or of unknown loads (read alone, that
        is the safe answer: record on any change). `lane_families` is what the plan decides from."""
        fams = self.lane_families(name)
        if fams is None:
            return None
        return fams[0] if len(fams) == 1 else SHARED

    def python(self, rel):
        """The family of the file REL (a path under python.root) by the first rule that matches it: a family,
        PY_NOT_GLUE for a file that is not product glue, None when no rule matches."""
        for pattern, fam in self.py_rules:
            if fnmatch.fnmatchcase(rel, pattern):
                return fam
        return None


def _as_set(value):
    """A lane's map value as a list of family names: a string is one family, a list is itself."""
    return [value] if isinstance(value, str) else list(value)


def merge_lane_tests(doc, files):
    """DOC with `lane_tests` holding its own entries and those of FILES ([(name, json)] of bindings/lane_tests/*.json).
    A lane declared twice is refused: one declaration per lane."""
    out = {k: v for k, v in (doc.get("lane_tests") or {}).items() if not k.startswith("_")}
    for name, part in files:
        if not isinstance(part, dict):
            raise SystemExit("release_families: %s/%s is not a JSON object" % (LANE_TESTS, name))
        for lane, value in part.items():
            if lane.startswith("_"):
                continue
            if lane in out:
                raise SystemExit("release_families: lane %s is declared twice (%s/%s)" % (lane, LANE_TESTS, name))
            out[lane] = value
    return dict(doc, lane_tests=out) if out else doc


def lane_test_files(root=ROOT):
    """[(name, json)] of every bindings/lane_tests/*.json of the working tree."""
    d = Path(root) / LANE_TESTS
    return [(p.name, read_json(p)) for p in sorted(d.glob("*.json"))] if d.is_dir() else []


def load(path=None, merged_path=None):
    merged = read_json(merged_path or MERGED) or {}
    doc = read_json(path or MAP) or {}
    if path is None:
        doc = merge_lane_tests(doc, lane_test_files())
    fam = Families(doc, merged.get("darwin_metal1_suffix") or "_m1")
    fam.merged = merged
    return fam


def load_at(commit, root=ROOT):
    """The map and the merged groups AT COMMIT (`git show`, never a working tree), as the plan of that commit reads
    them; the tooling's own copies when the commit predates the map."""
    def show(rel):
        p = subprocess.run(["git", "-C", str(root), "show", "%s:%s" % (commit, rel)], capture_output=True, text=True)
        if p.returncode != 0:
            return None
        try:
            return json.loads(p.stdout)
        except ValueError:
            return None
    doc, merged = show("bindings/release_families.json"), show("bindings/merged_groups.json")
    if doc is None:
        return load()
    p = subprocess.run(["git", "-C", str(root), "ls-tree", "--name-only", commit, LANE_TESTS + "/"],
                       capture_output=True, text=True)
    names = [n for n in (p.stdout or "").split() if n.endswith(".json")] if p.returncode == 0 else []
    doc = merge_lane_tests(doc, [(Path(n).name, show(n)) for n in names])
    merged = merged if merged is not None else (read_json(MERGED) or {})
    fam = Families(doc, merged.get("darwin_metal1_suffix") or "_m1")
    fam.merged = merged
    return fam


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- what must have a family
def merged_files(merged=None):
    """[(dir/stem, [members])] of bindings/merged_groups.json: one entry per physical merged file, with the
    optional members (byte LM) in the group they join."""
    merged = merged if merged is not None else (read_json(MERGED) or {})
    out = []
    for dname, d in sorted((merged.get("dirs") or {}).items()):
        groups = {stem: list(members) for stem, members in (d.get("groups") or {}).items()}
        for name, opt in (d.get("optional") or {}).items():
            if opt.get("group") in groups:
                groups[opt["group"]].append(name)
        out += [("%s/%s" % (dname, stem), members) for stem, members in sorted(groups.items())]
    return out


def known_bindings(root=ROOT):
    """Every binding name the release and the builds know: the development groups, the merged groups' members and
    the release rows of tools/release_reuse.py (both targets, every tier and the host bindings)."""
    names = set()
    dev = read_json(Path(root) / "bindings" / "development_groups.json") or {}
    for tier in (dev.get("groups") or {}).values():
        for members in tier.values():
            names.update(members)
    merged = read_json(Path(root) / "bindings" / "merged_groups.json") or {}
    for _, members in merged_files(merged):
        names.update(members)
    names.update(merged.get("darwin_metal1") or [])
    import release_reuse
    for target in (release_reuse.LINUX, release_reuse.MACOS):
        names.update(b.name for b in release_reuse.bindings(target))
    return sorted(names)


def all_lanes(root=ROOT, python=None):
    """Every verify lane (tools/identity_columns.py lanes --scope all), the list every column records from."""
    p = subprocess.run([python or sys.executable, "tools/identity_columns.py", "lanes", "--scope", "all"],
                       cwd=str(root), capture_output=True, text=True)
    text = (p.stdout or "").strip()
    if p.returncode != 0 or not text:
        raise SystemExit("release_families: could not list the lanes (rc %s): %s"
                         % (p.returncode, (p.stderr or "").strip()[-400:]))
    return [x for x in text.splitlines()[-1].split(",") if x]


def check(fam, bindings, lanes, lane_bindings=None, lane_shared=None):
    """[problem] for every binding or lane with no family; with lane_bindings ({lane: [binding]}) also every
    lane that loads a binding outside its set of families and shared (a lane mapped to `shared`, whose loads are
    unknown, may load any). That is the dangerous direction: such a lane would keep its columns when the family
    it loads and is not mapped to changes.

    THE SHARED SETS (only for a map that has them): a shared item of the map that was not known when the sets were
    written (it is then loaded by every lane, so the sets save nothing until `derive --write` runs again); and,
    with lane_shared ({lane: [shared item] or None}, lane_shared_loads), every lane whose map set lacks a shared
    item it loads, or whose loads are not known although the map gives it a set: the same dangerous direction."""
    problems = ["binding %s has no family (bindings/release_families.json)" % b for b in bindings
                if fam.binding(b) is None]
    problems += ["lane %s has no family (bindings/release_families.json; tools/release_families.py derive --write)"
                 % lane for lane in lanes if fam.lane_families(lane) is None]
    if fam.lane_shared:
        new = sorted(fam.current_shared_items() - fam.shared_known)
        if new:
            problems.append("shared item(s) %s are not in the map's shared_items: every lane records when one "
                            "changes (tools/release_families.py derive --write)" % ", ".join(new[:8]))
    for lane, loaded in sorted((lane_shared or {}).items()):
        own = fam.shared_items(lane)
        if own is None:
            continue
        if loaded is None:
            problems.append("lane %s has a shared set in the map but its shared loads are not known "
                            "(tools/release_families.py derive --write)" % lane)
            continue
        outside = sorted(set(loaded) - own)
        if outside:
            problems.append("lane %s loads shared item(s) outside its shared set: %s" % (lane, ", ".join(outside[:6])))
    for lane, loaded in sorted((lane_bindings or {}).items()):
        own = fam.lane_families(lane)
        if own is None or SHARED in own or fam.declared(lane) is not None:
            continue        # a declared lane is judged by what its records show it loaded (record_problems)
        outside = sorted(b for b in loaded if fam.binding(b) not in own + (SHARED,))
        if outside:
            problems.append("lane %s is in family %s but loads %s" % (
                lane, "+".join(own), ", ".join("%s (%s)" % (b, fam.binding(b)) for b in outside[:6])))
    return problems


def lane_loads(lanes=None):
    """{lane: [binding]} each lane loads, from tools/lane_select.py lane_sources: the bindings its doors name, the
    declared host routes, AND the bindings its calls reach (lane_select.lane_called_bindings: the runtime owners a
    lane runs through the shared host owner's import aliases, `trees_native_call`, `labels_native_call`, ...,
    which no door names). The names alone left nine runtime owners with no lane at all, so a lane could keep its
    columns through a rebuild of an owner it runs (lane lane-loads-2, 2026-11-28); the union only adds bindings.
    The expensive derivation (minutes, memoized on disk by lane_select)."""
    import lane_select
    _, why = lane_select.lane_sources()
    called = lane_select.lane_called_bindings()
    out = {}
    for lane, w in why.items():
        if lanes is None or lane in lanes:
            out[lane] = sorted(set(w.get("bindings") or ()) | set(w.get("declared") or ())
                               | set(called.get(lane) or ()))
    return out


def lane_shared_loads(fam, lanes=None):
    """{lane: sorted [shared item] the lane loads, or None when that is not known}, from tools/lane_select.py:

      * the shared bindings among what the lane loads (the bindings of lane_loads) and among what `import mojolearn`
        itself runs in every lane's process (lane_select.import_called_bindings: derived from the package's
        import-time code, not a list);
      * `py:<pattern>` for every shared `python.rules` pattern that matches a Python file the lane runs: the files
        of its derived sources under python.root and the files `import mojolearn` executes
        (lane_select.package_import_time_closure).
    None (unknown: the lane records on any shared change) when a file it runs is shared's because no rule matches
    it. The expensive derivation, shared with lane_loads (memoized by lane_select)."""
    import lane_select
    sources, why = lane_select.lane_sources()
    called = lane_select.lane_called_bindings()
    at_import = set(lane_select.import_called_bindings())
    prefix = fam.py_root + "/"
    always = {p.replace(os.sep, "/") for p in lane_select.package_import_time_closure()}
    rule_of = {}

    def item(path):
        """The shared item of one Python path: None (not shared's), a `py:` item, or False (shared's by no rule)."""
        if path not in rule_of:
            rel = path[len(prefix):]
            if python_owner(fam, rel) != SHARED:
                rule_of[path] = None
            else:
                rule = fam.python_rule(rel)
                rule_of[path] = SHARED_PY + rule[0] if rule and rule[1] == SHARED else False
        return rule_of[path]
    out = {}
    for lane, w in why.items():
        if lanes is not None and lane not in lanes:
            continue
        loaded = set(w.get("bindings") or ()) | set(w.get("declared") or ()) | set(called.get(lane) or ()) | at_import
        items = {fam.base(b) for b in loaded if fam.binding(b) == SHARED}
        known = True
        for path in {p.replace(os.sep, "/") for p in sources.get(lane) or ()} | always:
            if not path.startswith(prefix):
                continue
            got = item(path)
            if got is False:
                known = False
                break
            if got:
                items.add(got)
        out[lane] = sorted(items) if known else None
    return out


def shared_sets(shared):
    """(shared_sets, lane_shared) as `derive --write` stores {lane: [item] or None}: each distinct list once, under
    a name, and each lane with a known list naming it. A lane whose loads are not known is left out (unknown)."""
    names, sets, lanes = {}, {}, {}
    for lane, items in sorted(shared.items()):
        if items is None:
            continue
        key = tuple(sorted(items))
        if key not in names:
            names[key] = "s%03d" % len(names)
            sets[names[key]] = list(key)
        lanes[lane] = names[key]
    return sets, lanes


def derive_shared_table(fam, shared):
    """The lines `derive` prints about the shared sets: per shared item, the lanes that record when it alone
    changes (the lanes that load it and the lanes whose shared loads are not known)."""
    unknown = sorted(lane for lane, items in shared.items() if items is None)
    out = ["DERIVED-SHARED-SETS %d lane(s) with a known set, %d unknown (they record on any shared change)" % (
        len(shared) - len(unknown), len(unknown))]
    for it in sorted(fam.current_shared_items()):
        own = sum(1 for items in shared.values() if items is not None and it in items)
        out.append("DERIVED-SHARED %-44s records %4d of %d lane(s) when it alone changes (%d load it, %d unknown)" % (
            it, own + len(unknown), len(shared), own, len(unknown)))
    return out


def derive(fam, loads):
    """({lane: family or [families]}, [problem]): THE SET of non-shared families of what each lane loads: the
    one family as a string, several as a sorted list. `shared` (record whenever any family records) only for a
    lane whose set is not known: it loads no family's binding at all (nothing ties it to a family, so nothing
    says which change it is safe from), or it loads a binding with no family, which is a problem, never guessed."""
    lanes, problems = {}, []
    for lane, loaded in sorted(loads.items()):
        unknown = [b for b in loaded if fam.binding(b) is None]
        if unknown:
            problems.append("lane %s loads binding(s) with no family: %s" % (lane, ", ".join(unknown)))
        own = sorted({fam.binding(b) for b in loaded} - {None, SHARED})
        if unknown or not own:
            lanes[lane] = SHARED
        else:
            lanes[lane] = own[0] if len(own) == 1 else own
    return lanes, problems


def derive_table(fam, lanes):
    """The lines `derive` prints about a {lane: family or [families]} map: the lanes by the number of families
    they load, and per family the lanes that record when ONLY that family changed (the lanes whose set holds it,
    plus the `shared` lanes, which record on any change). The second column is what the family split saves."""
    sets = {lane: tuple(sorted(set(_as_set(v)))) for lane, v in lanes.items()}
    unknown = sorted(lane for lane, s in sets.items() if SHARED in s or not s)
    sizes = {}
    for lane, s in sets.items():
        if lane not in unknown:
            sizes[len(s)] = sizes.get(len(s), 0) + 1
    out = ["DERIVED-SETS %d lane(s): %s; shared (unknown loads, record on any change) %d" % (
        len(sets), ", ".join("%d famil%s %d" % (n, "y" if n == 1 else "ies", c) for n, c in sorted(sizes.items()))
        or "none with a family", len(unknown))]
    for name in fam.names():
        if name == SHARED:
            continue
        own = sum(1 for lane, s in sets.items() if lane not in unknown and name in s)
        out.append("DERIVED-FAMILY %-10s records %4d of %d lane(s) when it alone changes (%d load it, %d shared)" % (
            name, own + len(unknown), len(sets), own, len(unknown)))
    return out


def unknown_lines(fam, loads, lanes):
    """The lines `derive --list-unknown` prints: one per lane derive maps to `shared` (unknown loads, it records on
    any change), with every binding the lane loads and that binding's family (`shared`, or `NO-FAMILY` for a
    binding the map does not have, which is why derive refuses the lane), so the reason is on the line: a lane
    that loads shared bindings only names no family, and a lane with a NO-FAMILY binding needs that binding mapped."""
    out = []
    for lane in sorted(lane for lane, v in lanes.items() if SHARED in _as_set(v) or not _as_set(v)):
        loaded = sorted(loads.get(lane) or ())
        out.append("UNKNOWN %s: %s" % (lane, ", ".join(
            "%s (%s)" % (b, fam.binding(b) or "NO-FAMILY") for b in loaded) or "loads no binding"))
    return out


def binding_lines(fam, loads, lanes, names):
    """The lines `derive --list-binding` prints: per named binding, the lanes that load it, each with the set of
    families derive gives it (to find which lanes carry a family through one binding)."""
    out = []
    for name in names:
        users = sorted(lane for lane, loaded in loads.items() if name in loaded)
        out.append("BINDING %s (%s): %d lane(s)" % (name, fam.binding(name) or "NO-FAMILY", len(users)))
        for lane in users:
            out.append("BINDING-LANE %s %s: %s" % (name, lane, "+".join(_as_set(lanes.get(lane, SHARED)))))
    return out


def loaders(fam, loads, bindings):
    """What moving each of BINDINGS into a family of its own would do to the lanes, from what the lanes load (the
    `loads` of lane_loads): [dict(binding, family, lanes, alone, by_family, mixed)] where `lanes` load the binding,
    `alone` of them load no binding of any family but shared and the binding's own, `by_family` counts those that
    load exactly one OTHER family besides, and `mixed` those that load several. In a family of its own (`meta`) the
    binding makes every `by_family` lane a `shared` lane under derive's one-family rule (it then records whenever
    any family records), and its `alone` lanes are all that the new family would hold."""
    rows = []
    for b in bindings:
        own = fam.binding(b)
        row = dict(binding=b, family=own, lanes=0, alone=0, by_family={}, mixed=0)
        for lane, loaded in sorted(loads.items()):
            if b not in loaded:
                continue
            row["lanes"] += 1
            others = {fam.binding(x) for x in loaded if x != b} - {None, SHARED, own}
            if not others:
                row["alone"] += 1
            elif len(others) == 1:
                name = next(iter(others))
                row["by_family"][name] = row["by_family"].get(name, 0) + 1
            else:
                row["mixed"] += 1
        rows.append(row)
    return rows


# ---------------------------------------------------------------- what a declared lane's process loaded
#: the `package.loads_protocol` of a record whose `bindings` and `loaded_python` are the loads of its own process
#: (tools/identity_break.py; lane post090-verify-split-1, 2026-12-01)
LOADS_PROTOCOL = "lane-loads-v1"


def record_lanes(doc):
    """The lanes one identity record covers: the lane part of each `cells` key (`<lane>/<fixture>`)."""
    cells = doc.get("cells") if isinstance(doc, dict) else None
    return sorted({str(key).split("/", 1)[0] for key in (cells or {})})


def _python_rel(module):
    """The paths under python.root a loaded module name can be: `mojolearn.a.b` -> a/b.py or a/b/__init__.py."""
    parts = module.split(".")[1:]
    if not parts:
        return ["__init__.py"]
    return ["/".join(parts) + ".py", "/".join(parts + ["__init__.py"])]


def record_loads(fam, doc):
    """({family: [what of it was loaded]}, problem or None) of one identity record: the family of every binding in
    `package.bindings` (by module name: `mojolearn._host._mojolearn_x_host` is `_mojolearn_x_host`) and of every
    Python glue file in `package.loaded_python` (python_owner: `-` files are not glue and count for nothing). A
    record without lane-loads-v1 loads, with a provenance error, or with a binding the map does not have is a
    problem: its loads are not known, so it proves nothing."""
    pkg = (doc or {}).get("package") or {}
    if pkg.get("loads_protocol") != LOADS_PROTOCOL:
        return {}, "it carries no %s loads (a record taken before the harness recorded them, or by another tool)" \
            % LOADS_PROTOCOL
    for key in ("bindings_error", "loaded_python_error"):
        if pkg.get(key):
            return {}, "its loads are incomplete (%s: %s)" % (key, str(pkg[key])[:160])
    out = {}
    for b in pkg.get("bindings") or ():
        name = str((b or {}).get("module") or "").rsplit(".", 1)[-1]
        own = fam.binding(name)
        if own is None:
            return {}, "it loaded the binding %s, which has no family (bindings/release_families.json)" % name
        out.setdefault(own, []).append(name)
    for module in pkg.get("loaded_python") or ():
        rels = _python_rel(str(module))
        owners = [python_owner(fam, rel) for rel in rels if fam.python(rel) is not None]
        own = owners[0] if owners else SHARED       # no rule matches: shared's, the safe side
        if own is not None:
            out.setdefault(own, []).append(str(module))
    return {f: sorted(set(v)) for f, v in out.items()}, None


def declared_load_problem(fam, lane, doc, loads=None):
    """Why one record does not show the declared lane LANE loading only its declared families and `shared`, or None.
    LOADS is record_loads(fam, doc) when the caller has it. A record of several lanes is the loads of one process
    that ran them all: judged whole against this lane's declaration, which can only refuse more than the lane alone."""
    own = fam.declared(lane)
    if own is None:
        return None
    loaded, why = loads if loads is not None else record_loads(fam, doc)
    if why:
        return "lane %s: %s" % (lane, why)
    outside = sorted(set(loaded) - set(own) - {SHARED})
    if outside:
        return "lane %s declares %s but its process loaded %s" % (lane, "+".join(own), "; ".join(
            "%s (%s)" % (f, ", ".join(loaded[f][:4]) + (" and %d more" % (len(loaded[f]) - 4) if len(loaded[f]) > 4
                                                       else "")) for f in outside))
    return None


def record_files(path):
    """The identity record JSON files at PATH (a file, or every *.json under a directory)."""
    path = Path(path)
    return [path] if path.is_file() else sorted(path.rglob("*.json"))


def record_problems(fam, paths):
    """([problem], lanes checked, records read): every record among PATHS (record_files) that covers a declared lane
    whose process loaded a family outside its declaration and shared (declared_load_problem). A JSON file that is
    not an identity record (no `cells`, no `package`) is skipped. A declared lane that no record covers is not a
    problem here: the smoke's own coverage check says when a lane did not run."""
    problems, checked, read = [], set(), 0
    for path in paths:
        doc = read_json(path)
        if not isinstance(doc, dict) or "cells" not in doc or "package" not in doc:
            continue
        read += 1
        lanes = [lane for lane in record_lanes(doc) if fam.declared(lane) is not None]
        if not lanes:
            continue
        loads = record_loads(fam, doc)
        for lane in lanes:
            checked.add(lane)
            why = declared_load_problem(fam, lane, doc, loads)
            if why:
                problems.append("%s (%s)" % (why, Path(path).name))
    return problems, sorted(checked), read


# ---------------------------------------------------------------- one family per merged file
def merged_span_problems(fam, merged=None):
    """[problem] for every merged file of bindings/merged_groups.json whose members belong to two families.

    A merged file is one `mojo build` and one .so: when it holds two families, a build of either rebuilds the other's
    bytes and `apply` must build both, so the family rule saves nothing. On macOS a group is written as <stem> and
    <stem>_m1 (tools/merged_bindings.py plan); both are subsets of the group checked here. A member with no family is
    `check`'s report, not this one's."""
    problems = []
    for key, members in merged_files(merged if merged is not None else getattr(fam, "merged", None)):
        here = {}
        for m in members:
            here.setdefault(fam.binding(m), []).append(m)
        here.pop(None, None)
        if len(here) > 1:
            problems.append("merged file %s holds bindings of %d families (%s): one family per merged file "
                            "(bindings/merged_groups.json)" % (key, len(here), "; ".join(
                                "%s: %s" % (f, ", ".join(sorted(ms))) for f, ms in sorted(here.items()))))
    return problems


# ---------------------------------------------------------------- the Python glue of a family
_PY_FROM = re.compile(r"^[ \t]*from[ \t]+(\.+[\w.]*|mojolearn[\w.]*)[ \t]+import[ \t]+(\([^)]*\)|[^\n#]+)", re.M)
_PY_IMPORT = re.compile(r"^[ \t]*import[ \t]+mojolearn\.([\w.]+)", re.M)
_PY_BINDING = re.compile(r"_mojolearn(?:_[a-z0-9]+)*")


def python_tree(commit, root=ROOT, py_root="bindings/mojolearn"):
    """{path under py_root: blob sha} of every file tracked there at COMMIT: one `git ls-tree -r`, no file is read."""
    p = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "-z", commit, "--", py_root],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise ValueError("git ls-tree %s -- %s: %s" % (commit, py_root, (p.stderr or "").strip()[-200:]))
    out = {}
    for ent in p.stdout.split("\0"):
        meta, _, path = ent.partition("\t")
        parts = meta.split()
        if len(parts) == 3 and parts[1] == "blob" and path.startswith(py_root + "/"):
            out[path[len(py_root) + 1:]] = parts[2]
    return out


def python_owner(fam, rel):
    """The family whose identity a file under python.root is in: its rule's family, SHARED for a file no rule
    matches (the safe side; `check` refuses such a file), None for a file that is not product glue."""
    own = fam.python(rel)
    if own is None or (own != PY_NOT_GLUE and own not in fam.families):
        return SHARED
    return None if own == PY_NOT_GLUE else own


def python_digests(fam, tree):
    """{family: sha256} of each family's Python glue in a python_tree (path and blob of every file, sorted)."""
    lines = {name: [] for name in fam.names()}
    for rel, blob in sorted(tree.items()):
        own = python_owner(fam, rel)
        if own is not None:
            lines[own].append("%s\0%s\n" % (rel, blob))
    return {name: hashlib.sha256("".join(rows).encode()).hexdigest() for name, rows in lines.items()}


def python_rule_digests(fam, tree):
    """{shared item: sha256} of the shared Python glue of a python_tree, per `python.rules` pattern (`py:<pattern>`:
    path and blob of every file the rule gives to shared, sorted); the shared files no rule matches are under
    SHARED_PY_UNMATCHED. What a lane with a known shared set is compared on (kept_refusals)."""
    lines = {}
    for rel, blob in sorted(tree.items()):
        if python_owner(fam, rel) != SHARED:
            continue
        rule = fam.python_rule(rel)
        key = SHARED_PY + rule[0] if rule and rule[1] == SHARED else SHARED_PY_UNMATCHED
        lines.setdefault(key, []).append("%s\0%s\n" % (rel, blob))
    return {key: hashlib.sha256("".join(rows).encode()).hexdigest() for key, rows in lines.items()}


def python_glue(fam, commit, prev_commit, root=ROOT):
    """The Python glue facts `apply` takes: dict(changed={family: [files]}, digests={family: sha256},
    rule_digests={shared item: sha256}).

    `changed` names, per family, the glue files added, removed or edited between PREV_COMMIT (the source commit of the
    release whose bytes are reused) and COMMIT, both read with the map of COMMIT. With no previous commit, or one this
    clone cannot read, the glue is not known to be unchanged: `shared` is marked changed, so every lane records."""
    now = python_tree(commit, root, fam.py_root)
    out = dict(changed={}, digests=python_digests(fam, now), rule_digests=python_rule_digests(fam, now))
    try:
        if not prev_commit:
            raise ValueError("the previous release names no source commit")
        before = python_tree(prev_commit, root, fam.py_root)
    except ValueError as exc:
        out["changed"][SHARED] = ["<unknown: %s>" % str(exc)[:160]]
        return out
    for rel in sorted(set(now) | set(before)):
        if now.get(rel) != before.get(rel):
            own = python_owner(fam, rel)
            if own is not None:
                out["changed"].setdefault(own, []).append(rel)
    return out


def _python_scan(path):
    """(import candidates, binding names) of one Python file, by text: the modules its `from ... import` and
    `import mojolearn...` statements can name, as (dots, dotted module, [imported names]), and every
    `_mojolearn_*` word. Runs in a worker process (python_problems)."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], []
    found = []
    for mod, names in _PY_FROM.findall(text):
        dots = len(mod) - len(mod.lstrip("."))
        mod = mod.lstrip(".")
        if not dots:
            mod = mod[len("mojolearn"):].lstrip(".")
        picked = [n.split(" as ")[0].strip() for n in names.strip("()").replace("\n", " ").split(",")]
        found.append((dots, mod, [n for n in picked if n.isidentifier()]))
    found += [(0, mod, []) for mod in _PY_IMPORT.findall(text)]
    return found, sorted(set(_PY_BINDING.findall(text)))


def python_problems(fam, root=ROOT, files=None, workers=None):
    """[problem] of the Python glue map over the tracked files under python.root of ROOT's working tree:

      * a file no rule matches (a runtime file with no family is refused, like a binding);
      * a rule that names a family the map does not have;
      * a file given a family (not `shared`) that a file of another family or of `shared` imports: a lane of that
        other family then runs it, and would keep its columns when the file changes;
      * a file given a family that names a binding of another family.

    Verification tooling (`-`) may import anything. The imports are read as text (`from . import x`,
    `from .x import y`, `from mojolearn.x import y`, `import mojolearn.x`); a module loaded by a name in a string is
    not seen, which is why a file gets a family only when its public names each load a binding of that family.

    One unit per glue file, scanned across the cores (workers = cpu count, capped by the file count; a scan holds
    one small source file in memory)."""
    root = Path(root)
    base = root / fam.py_root
    if files is None:
        p = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--", fam.py_root], capture_output=True, text=True)
        files = [f[len(fam.py_root) + 1:] for f in p.stdout.split("\0") if f.startswith(fam.py_root + "/")]
    files = sorted(files)
    known = set(files)
    problems = ["python rule %s names the unknown family %r" % (pattern, own) for pattern, own in fam.py_rules
                if own != PY_NOT_GLUE and own not in fam.families]
    problems += ["python file %s/%s has no family (bindings/release_families.json python.rules)" % (fam.py_root, rel)
                 for rel in files if fam.python(rel) is None]
    glue = [rel for rel in files if rel.endswith(".py") and fam.python(rel) not in (None, PY_NOT_GLUE)]
    workers = max(1, min(len(glue), int(workers or os.cpu_count() or 1)))
    paths = [str(base / rel) for rel in glue]
    if workers == 1:
        scans = [_python_scan(p) for p in paths]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            scans = list(pool.map(_python_scan, paths, chunksize=max(1, len(paths) // (workers * 4))))
    for rel, (imports, words) in zip(glue, scans):
        own = fam.python(rel)
        package = rel.split("/")[:-1]
        targets = set()
        for dots, mod, names in imports:
            if dots > len(package) + 1:
                continue
            stem = (package[:len(package) - (dots - 1)] if dots else []) + [p for p in mod.split(".") if p]
            for parts in [stem] + [stem + [n] for n in names]:
                for cand in ("/".join(parts) + ".py", "/".join(parts + ["__init__.py"])):
                    if parts and cand in known and cand != rel:
                        targets.add(cand)
        for target in sorted(targets):
            theirs = fam.python(target)
            if theirs not in (None, PY_NOT_GLUE, SHARED, own):
                problems.append("python glue %s is in family %s but %s (%s) imports it: make it shared or cut the "
                                "import" % (target, theirs, rel, own))
        if own != SHARED:
            other = sorted({"%s (%s)" % (w, fam.binding(w)) for w in words
                            if fam.binding(w) not in (None, SHARED, own)})
            if other:
                problems.append("python glue %s is in family %s but names %s" % (rel, own, ", ".join(other[:6])))
    return problems


#: HUB PART LOAD (bindings/mojolearn/_hub_parts.py; tools/lane_select.py `_hub_part_table`). The import-time calls a
#: listed part module may make at its top level: registrations and connections of its OWN classes and owner, each
#: written once per class or once per module, read by the native owners through the class (a dict keyed by the
#: class, or a family table that only the part's classes reach). Nothing on this list runs an estimator, reads
#: user data or calls back into another part. A new kind of top-level call is added here, by name, with its reason.
HUB_PART_CALLS = frozenset((
    "_native_trees_bridge.register", "_native_trees_bridge.register_boost", "_native_trees_bridge.register_meta",
    "_native_archive_bridge.register", "_native_archive_bridge.lifetime", "_digest_fields.schema",
    "_native_family_bridge.tables", "_native_family_bridge.connect", "_native_family_bridge.connect_bindings",
    "_native_decomp_bridge.connect_public", "_native_runtime_manifold_bridge.connect", "_connect_native_init",
    "_connect_explainers", "_enter_cluster_class",
    # lane untangle-loads (2026-12-02): `_after_constructors(_connect_estimator_defaults)` in the three tree parts
    # whose native owner reads `native_estimator_defaults` (stacking, calibration, multioutput); the defaults are
    # read by those owners only, so a lane that uses no name of the part computes nothing with them
    "_after_constructors",
))
#: The class decorators a listed part may put on its own top-level classes: each marks that class only
#: (`_forest_protocol.forest_estimator`: the forest protocol's estimator kind on DecisionTreeClassifier/Regressor).
HUB_PART_DECORATORS = frozenset(("forest_estimator",))
#: builtins a literal value may be built with (no code of the package runs)
_HUB_LITERAL_CALLS = frozenset(("dict", "frozenset", "tuple", "set", "list"))


def _hub_literal(node):
    """A value whose evaluation runs no package code: constants, containers of literals, names and attributes
    (already bound objects), and the builtin containers over literals."""
    if isinstance(node, (ast.Constant, ast.Name)):
        return True
    if isinstance(node, ast.Attribute):
        return _hub_literal(node.value)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_hub_literal(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(k is None or _hub_literal(k) for k in node.keys) and all(_hub_literal(v) for v in node.values)
    if isinstance(node, ast.Starred):
        return _hub_literal(node.value)
    if isinstance(node, ast.BinOp):
        return _hub_literal(node.left) and _hub_literal(node.right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _HUB_LITERAL_CALLS:
        return all(_hub_literal(a) for a in node.args) and all(_hub_literal(k.value) for k in node.keywords)
    return False


def _hub_call_name(call):
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return func.value.id + "." + func.attr
    return None


def _hub_part_statement(top):
    """None when one top-level statement of a listed part is allowed, else why not."""
    if isinstance(top, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        for deco in getattr(top, "decorator_list", ()):
            head = deco.func if isinstance(deco, ast.Call) else deco
            if not (isinstance(top, ast.ClassDef) and isinstance(head, ast.Name) and head.id in HUB_PART_DECORATORS
                    and (not isinstance(deco, ast.Call) or all(_hub_literal(a) for a in deco.args))):
                return "a decorated top-level definition (`%s`)" % top.name
        if isinstance(top, ast.ClassDef) and (top.keywords or not all(_hub_literal(b) for b in top.bases)):
            return "a class statement with a metaclass, keywords or computed bases (`%s`)" % top.name
        return None
    if isinstance(top, ast.Delete) or (isinstance(top, ast.Expr) and isinstance(top.value, ast.Constant)):
        return None
    value = top.value if isinstance(top, (ast.Assign, ast.AnnAssign, ast.Expr)) else None
    if value is None:
        return "a %s statement" % type(top).__name__
    if isinstance(top, (ast.Assign, ast.AnnAssign)):
        targets = top.targets if isinstance(top, ast.Assign) else [top.target]
        for target in targets:
            if not all(isinstance(n, (ast.Name, ast.Tuple, ast.List, ast.Store)) for n in ast.walk(target)):
                return "an assignment to something other than a module name"
    if _hub_literal(value):
        return None
    if isinstance(value, ast.Call) and _hub_call_name(value) in HUB_PART_CALLS:
        return None
    return "a call or computed value at import (%s)" % (_hub_call_name(value) if isinstance(value, ast.Call)
                                                       else type(value).__name__)


def hub_part_problems(root=ROOT, py_root="bindings/mojolearn"):
    """[problem] of every hub part load in the package (lane py-algo-a2, 2026-11-28): the door's table must be a
    literal of string constants naming package modules that define each name at their top level, and each listed
    module's top level must hold only what `_hub_part_statement` allows. This is the premise of the selector's rule
    (a part none of whose names a lane uses is not charged to it); a statement outside it is refused here, so the
    rule cannot silently under-select."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lane_select
    base = Path(root) / py_root
    problems = []
    for door in sorted(base.glob("*.py")):
        text = door.read_text(encoding="utf-8", errors="replace")
        if "_hub_parts.load(" not in text:
            continue
        rel = "%s/%s" % (py_root, door.name)
        tree = ast.parse(text)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "load" and isinstance(n.func.value, ast.Name) and n.func.value.id == "_hub_parts"]
        tables = []
        for call in calls:
            table = lane_select._hub_part_table(rel, call)
            on_top = any(isinstance(t, ast.Expr) and t.value is call for t in tree.body)
            if table is None or not on_top:
                problems.append("hub part load in %s:%d is not a top-level `_hub_parts.load(__name__, {literal})`"
                                % (rel, call.lineno))
                continue
            tables.append(table)
        for table in tables:
            for module in sorted(set(table.values())):
                path = base.joinpath(*module.split(".")).with_suffix(".py")
                if not path.is_file():
                    problems.append("hub part load in %s names %s, which is not a package module" % (rel, module))
                    continue
                part = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
                defined = set()
                for top in part.body:
                    why = _hub_part_statement(top)
                    if why is not None:
                        problems.append("hub part %s (listed by %s) line %d: %s; only imports, definitions, literal "
                                        "assignments and HUB_PART_CALLS may run at its import"
                                        % (path.name, rel, top.lineno, why))
                    if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        defined.add(top.name)
                    elif isinstance(top, (ast.Assign, ast.AnnAssign)):
                        for target in (top.targets if isinstance(top, ast.Assign) else [top.target]):
                            defined.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
                    elif isinstance(top, ast.ImportFrom):
                        defined.update(a.asname or a.name for a in top.names)
                for name, where in table.items():
                    if where == module and name not in defined:
                        problems.append("hub part load in %s maps %s to %s, which does not bind it at its top level"
                                        % (rel, name, module))
    return problems


# ---------------------------------------------------------------- the family plan
def _new(name):
    return dict(family=name, decision="REUSE", reason="every binding identity unchanged", bindings=0, built=0,
                record=False, record_reason="")


def apply(plan, fam=None, merged=None, rebuild_all=False, python=None):
    """Make the REUSE/BUILD rows of a tools/release_reuse.py plan whole per family (in place) and return the family
    plan, also stored as plan["families"]. SystemExit for a row whose binding has no family.

    PYTHON (python_glue: the glue files that changed since the release whose bytes are reused, and today's digest per
    family): a family whose Python glue changed RECORDS its lanes; its binaries stay REUSE, because no binary reads
    a Python file. Changed `shared` glue records every family. The digests are kept in the plan for kept_refusals."""
    fam = fam or load()
    rows = plan["rows"]
    fams = {f: _new(f) for f in fam.names()}
    unmapped = sorted({r["name"] for r in rows if fam.binding(r["name"]) is None})
    if unmapped:
        raise SystemExit("release_families: no family for binding(s) %s (bindings/release_families.json)"
                         % ", ".join(unmapped))
    for r in rows:
        f = fams[fam.binding(r["name"])]
        r["family"] = f["family"]
        f["bindings"] += 1
        if r["decision"] == "BUILD":
            f["built"] += 1
            if f["decision"] == "REUSE":
                f.update(decision="BUILD", reason="%s: %s" % (r["key"], r["reason"]))
    if rebuild_all:
        for f in fams.values():
            f.update(decision="BUILD", reason="--rebuild-all")
    rt = plan.get("runtime") or {}
    if rt.get("decision") == "BUILD" and fams[SHARED]["decision"] == "REUSE":
        fams[SHARED].update(decision="BUILD", reason="runtime .libs: " + str(rt.get("reason")))
    # A MERGED FILE IS ONE BUILD: when one of its members builds, the leg builds the whole file and its other members'
    # bytes are the leg's (release_reuse.place_merged), so their families' recorded columns no longer hold.
    files_merged = merged_files(merged if merged is not None else getattr(fam, "merged", None))
    moved = True
    while moved:
        moved = False
        for key, members in files_merged:
            here = sorted({fam.binding(m) for m in members} - {None})
            building = [f for f in here if fams[f]["decision"] == "BUILD"]
            for f in here:
                if building and fams[f]["decision"] == "REUSE":
                    fams[f].update(decision="BUILD", reason="shares the merged file %s with family %s (BUILD)"
                                   % (key, building[0]))
                    moved = True
    any_build = any(f["decision"] == "BUILD" for f in fams.values())
    glue = {}
    for name, files in sorted(((python or {}).get("changed") or {}).items()):
        # a family the map does not have (a plan of another map) is shared's: the safe side
        glue.setdefault(name if name in fams else SHARED, []).extend(files)

    def named(files):
        return ", ".join(sorted(files)[:4]) + (" and %d more" % (len(files) - 4) if len(files) > 4 else "")

    for name, files in glue.items():
        fams[name]["python_changed"] = sorted(files)
    # WHAT OF `shared` CHANGED, PER ITEM (the module docstring): the bindings with a BUILD row, closed over their
    # merged files, and the `python.rules` patterns of the changed shared files. `whole` (a reason) when no item
    # list says it: --rebuild-all, the runtime closure, shared built only through a merged file of another
    # family (a layout `check` refuses), a changed file of unknown state.
    changed = dict(whole="", bindings={}, python={})
    if rebuild_all:
        changed["whole"] = "--rebuild-all"
    elif rt.get("decision") == "BUILD":
        changed["whole"] = "runtime .libs: " + str(rt.get("reason"))
    else:
        for r in rows:
            if r["family"] == SHARED and r["decision"] == "BUILD":
                changed["bindings"].setdefault(fam.base(r["name"]), "%s: %s" % (r["key"], r["reason"]))
        if fams[SHARED]["decision"] == "BUILD" and not changed["bindings"]:
            changed["whole"] = str(fams[SHARED]["reason"])
        moved = bool(changed["bindings"])
        while moved:
            moved = False
            for key, members in files_merged:
                here = [fam.base(m) for m in members if fam.binding(m) == SHARED]
                built = [m for m in here if m in changed["bindings"]]
                for m in here:
                    if built and m not in changed["bindings"]:
                        changed["bindings"][m] = "shares the merged file %s with %s (BUILD)" % (key, built[0])
                        moved = True
        for rel in glue.get(SHARED) or ():
            rule = None if rel.startswith("<") else fam.python_rule(rel)
            if rel.startswith("<"):
                changed["whole"] = changed["whole"] or "the Python glue is not known to be unchanged (%s)" % rel
            elif rule is None or rule[1] != SHARED:
                changed["python"].setdefault(SHARED_PY_UNMATCHED[len(SHARED_PY):], []).append(rel)
            else:
                changed["python"].setdefault(rule[0], []).append(rel)
    # PER ITEM ONLY WHEN THE MAP NAMES THE LANES' SHARED LOADS (`lane_shared`, derive --write). Without them every
    # lane's shared loads are unknown, so a shared change records every family, as it always did.
    per_item = bool(fam.lane_shared) and not changed["whole"]
    shared_moved = bool(changed["whole"] or changed["bindings"] or changed["python"])
    for f in fams.values():
        own = f["family"]
        if f["decision"] == "BUILD":
            f.update(record=True, record_reason="it builds")
        elif shared_moved and not per_item and fams[SHARED]["decision"] == "BUILD":
            f.update(record=True, record_reason="shared builds (every family loads it)")
        elif shared_moved and not per_item and glue.get(SHARED):
            f.update(record=True, record_reason="the shared Python glue changed (%s); every family runs it"
                     % named(glue[SHARED]))
        elif own != SHARED and glue.get(own):
            f.update(record=True, record_reason="its Python glue changed (%s); its binaries are reused"
                     % named(glue[own]))
        elif own == SHARED and glue.get(SHARED):
            f.update(record=True, record_reason="the shared Python glue changed (%s); the lanes that run it, and "
                     "the lanes of unknown loads, record" % named(glue[SHARED]))
        elif own == SHARED and any_build:
            f.update(record=True, record_reason="its lanes' loads are unknown, and one builds")
    if not fams[SHARED]["record"] and any(f["record"] for f in fams.values()):
        fams[SHARED].update(record=True, record_reason="its lanes' loads are unknown, and one records")
    for r in rows:
        f = fams[r["family"]]
        if f["decision"] == "BUILD" and r["decision"] == "REUSE":
            if per_item and r["family"] == SHARED:
                # a shared binding builds alone (with its merged file): the others ship the bytes their loaders'
                # columns were recorded from
                why = changed["bindings"].get(fam.base(r["name"]))
                if why is None:
                    continue
                r.update(decision="BUILD", reason="shared binding %s builds on every target: %s" % (
                    fam.base(r["name"]), why), reuse_from=None)
                continue
            r.update(decision="BUILD", reason="family %s builds whole: %s" % (f["family"], f["reason"]),
                     reuse_from=None)
    if rebuild_all and rt:
        rt.update(decision="BUILD", reason="--rebuild-all", reuse_from=None)
    out = dict(schema=PLAN_SCHEMA, rebuild_all=bool(rebuild_all), families=[fams[n] for n in fam.names()],
               shared_changed=dict(changed, per_item=per_item))
    if (python or {}).get("digests"):
        out["python_digests"] = dict(python["digests"])
    if (python or {}).get("rule_digests"):
        out["python_rule_digests"] = dict(python["rule_digests"])
    plan["families"] = out
    return out


def by_name(fplan):
    return {f["family"]: f for f in (fplan or {}).get("families") or []}


def lanes_to_record(fplan, lanes, fam=None):
    """The lanes (in the given order) that record: a lane records when ANY family of its set records
    (`Families.lane_families`). A lane mapped to `shared` (unknown loads) records when `shared` records, which
    `apply` and `settle` make true whenever any family records. When the shared core changes whole (or the map
    names no lane's shared loads), `apply` marks every family, so every lane of every set records.

    A LANE ALSO RECORDS FOR A CHANGED SHARED ITEM IT LOADS (`shared_changed` of the plan, `Families.shared_items`),
    or whose loads it does not know, and when the harness owes it (`harness_owed` of a settled plan).
    `lane_reasons` is the same decision with its reason per lane."""
    return [lane for lane, _group, _why in lane_reasons(fplan, lanes, fam) if _group != "kept"]


def shared_changed_items(fplan):
    """(the shared items a plan says changed, the reason `shared` changed whole or "")."""
    sc = (fplan or {}).get("shared_changed") or {}
    items = set(sc.get("bindings") or ()) | {SHARED_PY + p for p in (sc.get("python") or ())}
    return items, str(sc.get("whole") or "")


def lane_reasons(fplan, lanes, fam=None):
    """[(lane, group, reason)] for LANES in order: why each records, or ("kept", ...). The groups, first match:

      harness   its fixture revision, or the harness code, differs from what its recorded cells ran (harness_owed)
      family    a family of its set records (the reason names the family and why it records)
      unknown   its loads are unknown (`shared`): it records because something else does
      shared    a changed shared item is in its shared set, or is not known to the map, or the lane has no set
      kept      nothing it loads changed
    SystemExit for a lane the map does not have."""
    fam = fam or load()
    fams = by_name(fplan)
    rec = {n for n, f in fams.items() if f.get("record")}
    unmapped = [lane for lane in lanes if fam.lane_families(lane) is None]
    if unmapped:
        raise SystemExit("release_families: lane(s) with no family: %s (tools/release_families.py derive --write)"
                         % ", ".join(unmapped[:20]))
    items, whole = shared_changed_items(fplan)
    harness = (fplan or {}).get("harness_owed") or {}
    harness_all = harness.get("all") or ""
    harness_lanes = harness.get("lanes") or {}
    new = sorted(items - fam.shared_known)
    out = []
    for lane in lanes:
        own = fam.lane_families(lane)
        hit = sorted(rec.intersection(own))
        if harness_all or lane in harness_lanes:
            out.append((lane, "harness", harness_all or harness_lanes[lane]))
        elif hit and hit != [SHARED]:
            f = fams[[n for n in hit if n != SHARED][0]]
            out.append((lane, "family", "family %s records: %s" % (f["family"], f.get("record_reason") or "")))
        elif hit:
            out.append((lane, "unknown", "its loads are unknown (shared): %s" % (
                fams[SHARED].get("record_reason") or "")))
        elif items or whole:
            mine = fam.shared_items(lane)
            if whole:
                why = "shared changed whole (%s)" % whole
            elif new:
                why = "shared item %s is not in the map's shared_items: every lane is taken to load it" % new[0]
            elif mine is None:
                why = "its shared loads are unknown, and %s changed" % sorted(items)[0]
            elif mine & items:
                why = "it loads the changed shared item %s" % ", ".join(sorted(mine & items)[:3])
            else:
                why = None
            out.append((lane, "kept", "no changed shared item is in its set") if why is None
                       else (lane, "shared", why))
        else:
            out.append((lane, "kept", "nothing it loads changed"))
    return out


def selection_lines(fplan, lanes, fam=None, limit=12):
    """The lines that explain a selection: per group and reason, the number of lanes and the first LIMIT of them;
    then, per changed shared item, why it changed and how many lanes it brings."""
    fam = fam or load()
    groups = {}
    for lane, group, why in lane_reasons(fplan, lanes, fam):
        groups.setdefault((group, why), []).append(lane)
    order = {"harness": 0, "family": 1, "unknown": 2, "shared": 3, "kept": 4}
    n_rec = sum(len(v) for (g, _), v in groups.items() if g != "kept")
    out = ["SELECTED %d of %d lane(s) record" % (n_rec, len(lanes))]
    for (group, why), names in sorted(groups.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[0][1])):
        out.append("SELECTED-GROUP %-7s %4d lane(s): %s [%s%s]" % (
            group, len(names), why[:300], ", ".join(names[:limit]),
            "" if len(names) <= limit else ", and %d more" % (len(names) - limit)))
    sc = (fplan or {}).get("shared_changed") or {}
    for name, why in sorted((sc.get("bindings") or {}).items()):
        loaders = [lane for lane in lanes if fam.shared_items(lane) is not None and name in fam.shared_items(lane)]
        unknown = sum(1 for lane in lanes if fam.shared_items(lane) is None)
        out.append("SHARED-CHANGED %s: %s; %d lane(s) load it, %d lane(s) have no shared set%s" % (
            name, str(why)[:300], len(loaders), unknown,
            "" if name in fam.shared_known else "; NOT in the map's shared_items: every lane records"))
    for pattern, files in sorted((sc.get("python") or {}).items()):
        it = SHARED_PY + pattern
        loaders = [lane for lane in lanes if fam.shared_items(lane) is not None and it in fam.shared_items(lane)]
        out.append("SHARED-CHANGED %s: %s; %d lane(s) run a file of it%s" % (
            it, ", ".join(sorted(files)[:4]) + (" and %d more" % (len(files) - 4) if len(files) > 4 else ""),
            len(loaders), "" if it in fam.shared_known else "; NOT in the map's shared_items: every lane records"))
    if sc.get("whole"):
        out.append("SHARED-CHANGED whole: %s; every lane records" % sc["whole"])
    return out


def record_tokens(fplan, lanes=None):
    """The --record-families value of a plan, as a list: the families that record, `shared.<binding>` and
    `sharedpy.<token>` for each changed shared item, and `lane.<name>` for each lane the harness owes; ["all"] when
    the harness owes every lane. tools/identity_wheel_record.py reads it back with plan_of_tokens, over the same
    map, so the Mac and every box select the same lanes."""
    harness = (fplan or {}).get("harness_owed") or {}
    if harness.get("all"):
        return ["all"]
    items, _whole = shared_changed_items(fplan)
    out = list(recording(fplan))
    out += sorted("shared." + i for i in items if not i.startswith(SHARED_PY))
    out += sorted("sharedpy." + _py_token(i[len(SHARED_PY):]) for i in items if i.startswith(SHARED_PY))
    out += ["lane." + lane for lane in sorted(harness.get("lanes") or {})]
    return out


def _py_token(pattern):
    """A `python.rules` pattern as a word safe in a command line and a workflow field."""
    return hashlib.sha256(pattern.encode()).hexdigest()[:12]


def plan_of_tokens(tokens, fam):
    """The family plan a --record-families list names (record_tokens): the families, the changed shared items and
    the lanes the harness owes. SystemExit for a family the map does not have. A `sharedpy.` token no shared rule
    of this map has is read as the unmatched item, which every lane records for (the safe side)."""
    names = [t for t in tokens if "." not in t]
    unknown = [f for f in names if f not in fam.families]
    if unknown:
        raise SystemExit("release_families: unknown famil(y/ies) %s" % ", ".join(unknown))
    by_token = {_py_token(p): p for p, own in fam.py_rules if own == SHARED}
    changed = dict(whole="", bindings={}, python={})
    owed = {}
    for t in tokens:
        kind, _, rest = t.partition(".")
        if not rest:
            continue
        if kind == "shared":
            changed["bindings"][rest] = "named by --record-families"
        elif kind == "sharedpy":
            changed["python"].setdefault(by_token.get(rest, SHARED_PY_UNMATCHED[len(SHARED_PY):]), [])
        elif kind == "lane":
            owed[rest] = "named by --record-families (the harness owes it)"
        else:
            raise SystemExit("release_families: unknown --record-families entry %r" % t)
    plan = dict(families=[dict(family=f, record=f in names) for f in fam.names()], shared_changed=changed)
    if owed:
        plan["harness_owed"] = dict(all="", lanes=owed)
    return plan


def recording(fplan):
    return [n for n, f in by_name(fplan).items() if f.get("record")]


def render(fplan):
    fs = (fplan or {}).get("families") or []
    n_b = sum(f.get("decision") == "BUILD" for f in fs)
    out = ["== release families: %d REUSE / %d BUILD; %d record their lanes on every device%s" % (
        len(fs) - n_b, n_b, sum(bool(f.get("record")) for f in fs),
        " (--rebuild-all)" if (fplan or {}).get("rebuild_all") else "")]
    out.append("   %-10s %-6s %-7s %8s  %s" % ("family", "bytes", "lanes", "built", "reason"))
    for f in fs:
        out.append("   %-10s %-6s %-7s %8s  %s%s" % (
            f["family"], f.get("decision", "-"), "RECORD" if f.get("record") else "KEEP",
            "%d/%d" % (f.get("built", 0), f.get("bindings", 0)), str(f.get("reason", ""))[:220],
            "" if not f.get("record") or f.get("decision") == "BUILD"
            else "; records: " + str(f.get("record_reason", ""))[:220]))
    sc = (fplan or {}).get("shared_changed") or {}
    if sc.get("whole"):
        out.append("   shared changed whole (%s): every lane records" % str(sc["whole"])[:220])
    elif sc.get("bindings") or sc.get("python"):
        out.append("   shared changed in %s: %s" % (
            "these items; a lane records when one is in its shared set" if sc.get("per_item")
            else "these items; the map names no lane's shared loads, so every family records",
            ", ".join(sorted(sc.get("bindings") or ()) + [SHARED_PY + p for p in sorted(sc.get("python") or ())])[:600]))
    harness = (fplan or {}).get("harness_owed") or {}
    if harness.get("all") or harness.get("lanes"):
        out += ["   " + line for line in harness_lines(harness, limit=6)]
    return out


# ---------------------------------------------------------------- the harness is in the decision
_REVISION_MUTATORS = ("update", "setdefault", "pop", "popitem", "clear", "__setitem__", "__delitem__")


def _is_name(node, name):
    return isinstance(node, ast.Name) and node.id == name


def harness_revisions(root=ROOT):
    """(lane revisions, batch revisions, None) of the harness under ROOT, read from its source without running it:
    the literal `LANE_REVISIONS = {...}` of tools/identity_break.py, and `{lane: revision}` of every
    `_batch_decl(spec, "lane", ..., revision="...")` there and in tools/identity_lanes/*.py (what fills
    BATCH_REVISIONS). (None, None, why) when either cannot be read with certainty: LANE_REVISIONS not one literal
    dict of strings, or changed by code; a `_batch_decl` with a revision whose lane names or revision are not
    string constants; BATCH_REVISIONS written anywhere but in `_batch_decl`."""
    root = Path(root)
    paths = [root / HARNESS] + sorted((root / "tools" / "identity_lanes").glob("*.py"))
    lane_revs, batch, batch_writes = None, {}, 0
    for path in paths:
        rel = str(path.relative_to(root))
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError) as exc:
            return None, None, "%s is not read (%s)" % (rel, type(exc).__name__)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(_is_name(t, "LANE_REVISIONS") for t in targets):
                    if rel != HARNESS or lane_revs is not None or not isinstance(node, ast.Assign):
                        return None, None, "LANE_REVISIONS is assigned more than once (%s)" % rel
                    try:
                        lane_revs = ast.literal_eval(node.value)
                    except (ValueError, SyntaxError):
                        return None, None, "LANE_REVISIONS is not a literal"
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if _is_name(node.value, "LANE_REVISIONS"):
                    return None, None, "LANE_REVISIONS is changed by code (%s)" % rel
                if _is_name(node.value, "BATCH_REVISIONS"):
                    batch_writes += 1
            if isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Attribute) and f.attr in _REVISION_MUTATORS and (
                        _is_name(f.value, "LANE_REVISIONS") or _is_name(f.value, "BATCH_REVISIONS")):
                    return None, None, "%s is changed by code (%s)" % (f.value.id, rel)
                if _is_name(f, "_batch_decl"):
                    rev = [k.value for k in node.keywords if k.arg == "revision"]
                    if any(k.arg is None for k in node.keywords):
                        return None, None, "a _batch_decl takes ** arguments (%s)" % rel
                    if not rev or (isinstance(rev[0], ast.Constant) and rev[0].value is None):
                        continue
                    names = node.args[1:]
                    if not (isinstance(rev[0], ast.Constant) and isinstance(rev[0].value, str)) or not all(
                            isinstance(n, ast.Constant) and isinstance(n.value, str) for n in names):
                        return None, None, "a _batch_decl revision or lane name is not a string constant (%s line %d)" % (
                            rel, node.lineno)
                    for n in names:
                        batch[n.value] = rev[0].value
    if not isinstance(lane_revs, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                  for k, v in lane_revs.items()):
        return None, None, "LANE_REVISIONS is not a dict of strings"
    if batch_writes != 1:
        return None, None, "BATCH_REVISIONS is written in %d places (one expected, in _batch_decl)" % batch_writes
    return lane_revs, batch, None


def _harness_code(text):
    """sha256 of a harness Python text as code: its syntax tree without docstrings, without the LANE_REVISIONS
    value and without the `revision=` of a `_batch_decl` (those are compared per lane, harness_revisions).
    Comments and layout are not in a syntax tree. The sha256 of the bytes for a text that does not parse."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return "bytes:" + hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body \
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
        if isinstance(node, ast.Assign) and any(_is_name(t, "LANE_REVISIONS") for t in node.targets):
            node.value = ast.Constant(value=None)
        if isinstance(node, ast.Call) and _is_name(node.func, "_batch_decl"):
            for k in node.keywords:
                if k.arg == "revision":
                    k.value = ast.Constant(value=None)
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()


def _harness_blob_code(job):
    """(blob, _harness_code of the blob's text) for one (root, path, blob) unit; runs in a worker process."""
    root, path, blob = job
    p = subprocess.run(["git", "-C", root, "cat-file", "blob", blob], capture_output=True)
    if p.returncode != 0:
        return blob, None
    data = p.stdout
    if not path.endswith(".py"):
        return blob, "bytes:" + hashlib.sha256(data).hexdigest()
    return blob, _harness_code(data.decode("utf-8", "replace"))


def _is_harness_path(fam, path):
    if path == HARNESS or path.startswith("tools/identity_lanes/"):
        return True
    prefix = fam.py_root + "/"
    return path.startswith(prefix) and fnmatch.fnmatchcase(path[len(prefix):], HARNESS_PY)


def harness_tree(fam, commit, root=ROOT):
    """{path: blob sha} of the harness files (HARNESS_PATHS, and HARNESS_PY under python.root) tracked at COMMIT."""
    p = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "-z", commit, "--", HARNESS_PATHS[0],
                        HARNESS_PATHS[1], fam.py_root], capture_output=True, text=True)
    if p.returncode != 0:
        raise ValueError("git ls-tree %s: %s" % (commit, (p.stderr or "").strip()[-200:]))
    out = {}
    for ent in p.stdout.split("\0"):
        meta, _, path = ent.partition("\t")
        parts = meta.split()
        if len(parts) == 3 and parts[1] == "blob" and _is_harness_path(fam, path):
            out[path] = parts[2]
    return out


def harness_today(fam, root=ROOT):
    """{path: (git blob sha, bytes)} of the harness files in ROOT's working tree (the tracked ones, as they are on
    disk: a harness edit counts before it is committed)."""
    p = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--", HARNESS_PATHS[0], HARNESS_PATHS[1],
                        fam.py_root], capture_output=True, text=True)
    if p.returncode != 0:
        raise ValueError("git ls-files: %s" % (p.stderr or "").strip()[-200:])
    out = {}
    for path in p.stdout.split("\0"):
        if path and _is_harness_path(fam, path):
            data = (Path(root) / path).read_bytes()
            out[path] = (hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(), data)
    return out


def harness_owed(lanes, fam=None, source_root=ROOT, table=None, workers=None):
    """dict(all=reason or "", lanes={lane: reason}): the LANES that record because of the harness, whatever their
    families' verdict (audit finding 3, 2026-11-28). Over SOURCE_ROOT's harness, reference table and git history.

      * PER LANE: the lane's revision in the harness (LANE_REVISIONS, and its `_batch_decl` revision) differs from
        the one the reference table holds for it (`lane_revisions`, `batch_revisions`): its recorded cells hashed
        another fixture.
      * HARNESS CODE: a harness file differs, as code (_harness_code), from the same file at the commit a cell of
        the lane was recorded at. A shared harness function is not expressed as a per-lane revision, so nothing
        says which lanes such a change left alone: every lane with a cell from that commit records.
      * `all` when the harness revisions cannot be read (harness_revisions): every lane records.
    Unreadable history (a commit this clone lacks) records the lane. A lane with no cell is kept_refusals' to
    refuse. One unit per distinct old harness blob, hashed across the cores (workers = cpu count, capped by the
    unit count; a unit holds one source file)."""
    fam = fam or load()
    root = Path(source_root)
    out = dict(all="", lanes={})
    table = table if table is not None else read_json(root / TABLE)
    if not table or not lanes:
        return out
    if not (root / HARNESS).is_file():
        # a tree that holds no harness records no lane and has no fixture to compare (a synthetic source root)
        return out
    lane_revs, batch_revs, why = harness_revisions(root)
    if why:
        out["all"] = "the harness revisions are not read (%s): every lane records" % why
        return out
    t_lane, t_batch = table.get("lane_revisions") or {}, table.get("batch_revisions") or {}
    for lane in lanes:
        if lane_revs.get(lane) != t_lane.get(lane):
            out["lanes"][lane] = "fixture revision changed: the harness says %r, its recorded cells %r" % (
                lane_revs.get(lane), t_lane.get(lane))
        elif batch_revs.get(lane) != t_batch.get(lane):
            out["lanes"][lane] = "batch revision changed: the harness says %r, its recorded cells %r" % (
                batch_revs.get(lane), t_batch.get(lane))
    rest = [lane for lane in lanes if lane not in out["lanes"]]
    records = table.get("records") or []
    commits_of = {}
    for lane, cells in _cell_commits(table, rest).items():
        commits_of[lane] = sorted({str((records[idx] or {}).get("commit") or "") for _cls, idx in cells
                                   if 0 <= idx < len(records)})
    try:
        today = harness_today(fam, root)
    except (OSError, ValueError) as exc:
        for lane in rest:
            out["lanes"][lane] = "the harness is not read (%s)" % str(exc)[:160]
        return out
    trees = {}
    for commit in sorted({c for cs in commits_of.values() for c in cs}):
        try:
            trees[commit] = harness_tree(fam, commit, root) if commit else None
        except (ValueError, OSError):
            trees[commit] = None
    # the old blobs that are not today's bytes: hashed as code, once each
    jobs = sorted({(str(root), path, blob) for tree in trees.values() if tree for path, blob in tree.items()
                   if path in today and today[path][0] != blob})
    codes = {}
    if jobs:
        n = max(1, min(len(jobs), int(workers or os.cpu_count() or 1)))
        if n == 1:
            codes = dict(_harness_blob_code(j) for j in jobs)
        else:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=n) as pool:
                codes = dict(pool.map(_harness_blob_code, jobs))
    now_code = {}

    def differs(commit):
        """The first harness path whose code at COMMIT is not today's, "" when none, or a reason it is not known."""
        tree = trees.get(commit)
        if tree is None:
            return "the harness at %s is not readable" % (commit[:12] or "an unnamed commit")
        for path in sorted(set(tree) | set(today)):
            if path not in tree or path not in today:
                return "%s was %s" % (path, "added since" if path in today else "removed since")
            if tree[path] == today[path][0]:
                continue
            if path not in now_code:
                data = today[path][1]
                now_code[path] = _harness_code(data.decode("utf-8", "replace")) if path.endswith(".py") \
                    else "bytes:" + hashlib.sha256(data).hexdigest()
            if codes.get(tree[path]) != now_code[path]:
                return path
        return ""
    verdict = {commit: differs(commit) for commit in trees}
    for lane in rest:
        for commit in commits_of.get(lane) or ():
            if verdict[commit]:
                out["lanes"][lane] = "the harness code differs from the harness at %s, where its cells were " \
                    "recorded (%s): a change not expressed as a per-lane revision records" % (
                        commit[:12] or "?", verdict[commit])
                break
    return out


def harness_lines(owed, limit=12):
    """The lines a command prints about harness_owed."""
    if not owed or not (owed.get("all") or owed.get("lanes")):
        return ["HARNESS ok: every lane's fixture revision and harness code are those of its recorded cells"]
    if owed.get("all"):
        return ["HARNESS every lane records: %s" % owed["all"]]
    groups = {}
    for lane, why in sorted(owed["lanes"].items()):
        kind = why.split(":", 1)[0] if why.startswith(("fixture", "batch")) else why
        groups.setdefault(kind, []).append(lane)
    return ["HARNESS %d lane(s) record: %s [%s%s]" % (
        len(names), kind[:260], ", ".join(names[:limit]),
        "" if len(names) <= limit else ", and %d more" % (len(names) - limit)) for kind, names in sorted(groups.items())]


# ---------------------------------------------------------------- a kept family's columns rest on the shipped bytes
def _cell_commits(table, lanes):
    """{lane: {(class, record index)}} of every cell part of each lane in the reference table."""
    out = {lane: set() for lane in lanes}
    for key, parts in (table.get("cells") or {}).items():
        lane = key.split("/", 1)[0]
        if lane not in out:
            continue
        for ent in (parts or {}).values():
            for cls, ref in ((ent or {}).get("cols") or {}).items():
                out[lane].add((cls, ref if isinstance(ref, int) else ref[0]))
    return out


def _family_digests(plan_rows, commit, cache_dir, root, host_toolchain):
    """{row key: identity digest} of plan_rows at COMMIT (release_reuse.identity over that commit's facts)."""
    import release_reuse as RR
    facts = RR.facts_for_commit(commit, cache_dir, root)
    out = {}
    for r in plan_rows:
        b = RR.Binding(r["target"], r["vendor"], r["arch"], r["tier"], r["name"])
        ident = RR.identity(b, facts, host_toolchain)
        out[r["key"]] = RR.digest_of(ident) if ident else None
    return out


def kept_refusals(plan, lanes, fam=None, source_root=ROOT, cache_dir=None):
    """{family: reason} for every family the plan keeps (no RECORD) whose recorded columns do not rest on the bytes
    it ships. Read from the reference table at SOURCE_ROOT and the records it indexes.

    Each cell part of each lane of a kept family names a record (class, commit). The record must exist and have run
    installed release wheels (_record_refusal), and every binding of the family (every target and set) must have
    today's identity at the record's commit, and so must the family's Python glue and the shared glue
    (python_digests at that commit against the plan's). A lane with no cell at all, a record that names no wheels,
    a commit this clone lacks: refused, so the family records.

    The commits are evaluated one after another, each through release_reuse.facts_for_commit, which is cached by
    commit and walks its build scripts' closures across every core (tree_facts); a second process pool over commits
    would nest pools inside it."""
    fam = fam or load()
    source_root = Path(source_root)
    cache_dir = cache_dir or (source_root / ".release-family-facts")
    table = read_json(source_root / TABLE)
    kept = [n for n, f in by_name(plan.get("families")).items() if not f.get("record")]
    if not kept:
        return {}
    if not table:
        return {n: "no reference table at %s" % TABLE for n in kept}
    rows_of = {n: [r for r in plan["rows"] if r.get("family") == n] for n in kept}
    # A LANE OF SEVERAL FAMILIES IS CHECKED UNDER EACH OF THEM: it keeps its columns only when every family of
    # its set is kept, and each kept one must find the lane's cells resting on its own bindings and glue.
    # A LANE THAT ALREADY RECORDS FOR A CHANGED SHARED ITEM (lane_reasons, group `shared`) is not what keeps a
    # family: its old cells rest on the old bytes of that item by definition and are recorded again anyway.
    try:
        shared_owed = {lane for lane, group, _why in lane_reasons(plan.get("families"), lanes, fam)
                       if group == "shared"}
    except SystemExit:
        shared_owed = set()         # a lane with no family: lanes_to_record refuses it; nothing is skipped here
    lanes_of = {n: [lane for lane in lanes if n in (fam.lane_families(lane) or ()) and lane not in shared_owed]
                for n in kept}
    # A LANE WITH A KNOWN SHARED SET rests on the shared bindings of that set too: their identity at the record's
    # commit must be today's (a shared binding outside its set may have changed since; that is the per-binding rule).
    rows_shared = [r for r in plan["rows"] if r.get("family") == SHARED] if fam.lane_shared else []
    rule_today = (plan.get("families") or {}).get("python_rule_digests") or {}
    rules_at = {}
    cells = _cell_commits(table, [lane for n in kept for lane in lanes_of[n]])
    records = table.get("records") or []
    refusals, digests, glue_at = {}, {}, {}
    host_toolchain = plan.get("host_toolchain")
    # today's Python glue digest per family (apply stores python_glue's); a plan without it checks the bindings only
    today_glue = (plan.get("families") or {}).get("python_digests") or {}
    for n in kept:
        why = None
        for lane in lanes_of[n]:
            if not cells[lane]:
                why = "lane %s has no recorded cell" % lane
                break
            for cls, idx in sorted(cells[lane]):
                rec = records[idx] if 0 <= idx < len(records) else None
                if rec is None:
                    why = "lane %s: cell names record %s, not in the table" % (lane, idx)
                    break
                why = _record_refusal(rec, cls, source_root)
                if why is None and fam.declared(lane) is not None:
                    # A DECLARED LANE keeps its columns only on a record that shows its process loaded nothing
                    # outside its declaration and shared (lane post090-verify-split-1): the declaration replaces the
                    # derived set, so the record is what proves it.
                    why = declared_load_problem(fam, lane, _record_doc(rec, source_root))
                if why is None:
                    commit = rec.get("commit") or ""
                    want = {r["key"]: r.get("identity_digest") for r in rows_of[n]}
                    mine = fam.shared_items(lane)
                    if mine is not None and n != SHARED:
                        want.update((r["key"], r.get("identity_digest")) for r in rows_shared
                                    if fam.base(r["name"]) in mine)
                    if commit not in digests:
                        try:
                            digests[commit] = _family_digests(
                                [r for k in kept for r in rows_of[k]] + [r for r in rows_shared if SHARED not in kept],
                                commit, cache_dir, source_root, host_toolchain)
                        except (SystemExit, OSError, ValueError, subprocess.CalledProcessError) as exc:
                            digests[commit] = "%s: %s" % (type(exc).__name__, exc)
                    got = digests[commit]
                    if isinstance(got, str):
                        why = "lane %s: the identities at %s are unreadable (%s)" % (lane, commit[:12], got[:160])
                    else:
                        moved = [k for k, d in want.items() if got.get(k) != d]
                        if moved:
                            why = "lane %s: its %s cells rest on %s, where %s had another identity" % (
                                lane, cls, commit[:12], moved[0])
                    if why is None and today_glue:
                        if commit not in glue_at:
                            try:
                                tree_then = python_tree(commit, source_root, fam.py_root)
                                glue_at[commit] = python_digests(fam, tree_then)
                                rules_at[commit] = python_rule_digests(fam, tree_then)
                            except (OSError, ValueError) as exc:
                                glue_at[commit] = "%s: %s" % (type(exc).__name__, exc)
                        then = glue_at[commit]
                        if isinstance(then, str):
                            why = "lane %s: the Python glue at %s is unreadable (%s)" % (lane, commit[:12], then[:160])
                        else:
                            off = [f for f in (n,) if then.get(f) != today_glue.get(f)]
                            if mine is not None and rule_today and n != SHARED:
                                # per item: the shared Python the lane runs (its `py:` items; the files no rule
                                # matches count for every lane), not the whole of shared's glue
                                then_rules = rules_at.get(commit) or {}
                                moved_rules = [i for i in sorted(set(rule_today) | set(then_rules))
                                               if (i in mine or i == SHARED_PY_UNMATCHED)
                                               and then_rules.get(i) != rule_today.get(i)]
                                if moved_rules:
                                    off.append("%s (%s)" % (SHARED, moved_rules[0]))
                            elif then.get(SHARED) != today_glue.get(SHARED):
                                off.append(SHARED)
                            if off:
                                why = "lane %s: its %s cells rest on %s, where the Python glue of %s was different" % (
                                    lane, cls, commit[:12], off[0])
                if why:
                    why = why if why.startswith("lane ") else "lane %s: %s" % (lane, why)
                    break
            if why:
                break
        if why:
            refusals[n] = why
    return refusals


_RECORD_DOCS = {}


def _record_doc(rec, source_root):
    """The JSON of one table record (read once per process), or None."""
    path = Path(source_root) / RECORDS / str(rec.get("dir") or "") / str(rec.get("file") or "")
    if path not in _RECORD_DOCS:
        _RECORD_DOCS[path] = read_json(path)
    return _RECORD_DOCS[path]


def _record_refusal(rec, cls, source_root):
    """Why one table record cannot stand for the shipped bytes of its class, or None.

    WHY THE INSTALLED WHEELS AND NOT A VERSION OR A WHEEL SHA. A kept family's bytes are the bytes of the release
    that last built it (each later release reused them, sha256-verified by release_reuse), and that release recorded
    its lanes from its installed wheels (a build always records); the newest record wins per cell, so a cell rests on
    that release's record or a later one of the same bytes. Every release's wheels have their own version and sha256
    (the version is in the metadata, the core and macOS wheels are repacked with the table), so neither names the
    bytes; the identity at the record's commit (kept_refusals) and the fact that the record ran installed release
    wheels do. A record that ran a source tree (no run.wheels: development records) never stands for shipped bytes."""
    if CLASS_WHEEL.get(cls) is None:
        return "unknown column class %s" % cls
    doc = _record_doc(rec, source_root)
    if doc is None:
        return "record %s/%s is not in %s" % (rec.get("dir"), rec.get("file"), RECORDS)
    wheels = [w for w in ((doc.get("run") or {}).get("wheels") or []) if isinstance(w, dict) and w.get("sha256")]
    if not wheels:
        return "record %s/%s names no installed wheels (not taken from a release wheel)" % (rec.get("dir"), rec.get("file"))
    return None


def settle(plan, lanes, fam=None, source_root=ROOT, cache_dir=None):
    """apply's record flags with kept_refusals folded in (in place): a refused kept family records, with the reason.
    Returns the lanes to record."""
    fam = fam or load()
    refusals = kept_refusals(plan, lanes, fam, source_root, cache_dir)
    fams = by_name(plan.get("families"))
    for n, why in refusals.items():
        fams[n].update(record=True, record_reason="its kept columns do not rest on the shipped bytes: " + why)
    if refusals and not fams[SHARED].get("record"):
        fams[SHARED].update(record=True, record_reason="its lanes' loads are unknown, and one records")
    plan["families"]["kept_refusals"] = refusals
    # THE HARNESS (harness_owed): asked only of the lanes that would otherwise keep their columns.
    plan["families"].pop("harness_owed", None)
    recording_now = set(lanes_to_record(plan["families"], lanes, fam))
    owed = harness_owed([lane for lane in lanes if lane not in recording_now], fam, source_root)
    if owed["all"] or owed["lanes"]:
        plan["families"]["harness_owed"] = owed
    return lanes_to_record(plan["families"], lanes, fam)


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--lanes-file", default="", help="a comma or newline list of lanes (default: identity_columns lanes)")
    c.add_argument("--loads", action="store_true", help="also check each explicit lane against what it loads")
    c.add_argument("--records", default="", help="a record file or directory (a smoke's lanes/json, a record "
                                                 "outdir): also check each declared lane against what its process "
                                                 "loaded (record_problems)")
    d = sub.add_parser("derive")
    d.add_argument("--write", action="store_true", help="write the lanes into bindings/release_families.json")
    d.add_argument("--list-unknown", action="store_true",
                   help="also print one UNKNOWN line per lane mapped to shared, with the bindings it loads")
    d.add_argument("--list-binding", default="",
                   help="comma list of bindings: also print the lanes that load each, with their family sets")
    p = sub.add_parser("plan")
    p.add_argument("--commit", default="HEAD")
    p.add_argument("--json", default="")
    p.add_argument("--rebuild-all", action="store_true")
    p.add_argument("--cache-dir", default=str(ROOT / ".release-family-facts"))
    lanes_p = sub.add_parser("lanes")
    lanes_p.add_argument("--plan", default="", help="a plan JSON carrying `families` (release_reuse plan or this plan)")
    lanes_p.add_argument("--families", default="", help="comma list of families to record (`none`: no family), "
                                                         "instead of --plan")
    lanes_p.add_argument("--settle", action="store_true",
                         help="with a release_reuse --plan: also move the kept families whose columns do not rest "
                              "on the shipped bytes to RECORD (kept_refusals, over this tree's reference table)")
    lanes_p.add_argument("--lanes-file", default="")
    rc = sub.add_parser("records", help="each declared lane's records against its declaration (record_problems)")
    rc.add_argument("path", help="a record file or a directory of records (a smoke's lanes/json, a record outdir)")
    lo = sub.add_parser("loaders", help="per binding, the lanes that load it and the other families they load")
    lo.add_argument("--bindings", default="", help="comma list (default: every _mojolearn_runtime_*_host and "
                                                   "_mojolearn_tokenizer_host)")
    a = ap.parse_args(argv)
    fam = load()
    if a.cmd == "records":
        found, checked, read = record_problems(fam, record_files(a.path))
        for line in found:
            print("REFUSED " + line)
        print("FAMILIES-RECORDS %s: %d record(s) read under %s, %d declared lane(s) of %d checked, %d problem(s)" % (
            "ok" if not found else "REFUSED", read, a.path, len(checked), len(fam.lane_tests), len(found)))
        return 0 if not found else 1
    if a.cmd == "loaders":
        names = [b for b in a.bindings.split(",") if b] or sorted(
            b for b in fam.by_binding if b.startswith("_mojolearn_runtime_") or b == "_mojolearn_tokenizer_host")
        for r in loaders(fam, lane_loads(), names):
            print("LOADERS %-44s family %-9s lanes %4d  alone %4d  mixed %4d  with one other family: %s" % (
                r["binding"], r["family"], r["lanes"], r["alone"], r["mixed"],
                ", ".join("%s %d" % kv for kv in sorted(r["by_family"].items())) or "-"))
        return 0

    def given_lanes(path):
        if not path:
            return all_lanes()
        text = Path(path).read_text()
        return [x for x in text.replace("\n", ",").split(",") if x.strip()]

    if a.cmd == "check":
        lanes = given_lanes(a.lanes_file)
        problems = check(fam, known_bindings(), lanes, lane_loads(set(lanes)) if a.loads else None,
                         lane_shared_loads(fam, set(lanes)) if a.loads else None)
        problems += merged_span_problems(fam)
        problems += python_problems(fam)
        problems += hub_part_problems()
        if a.records:
            found, checked, read = record_problems(fam, record_files(a.records))
            problems += found
            print("FAMILIES-RECORDS %d record(s) read under %s, %d declared lane(s) of %d checked, %d problem(s)" % (
                read, a.records, len(checked), len(fam.lane_tests), len(found)))
        # THE HARNESS (shown, not a map problem): the lanes whose recorded cells ran another fixture revision or
        # another harness; a release records them whatever their family's verdict (settle).
        for line in harness_lines(harness_owed(lanes, fam)):
            print(line)
        for line in problems:
            print("REFUSED " + line)
        print("FAMILIES-CHECK %s: %d binding(s), %d lane(s), %d merged file(s), %d python rule(s), %d problem(s)" % (
            "ok" if not problems else "REFUSED", len(known_bindings()), len(lanes), len(merged_files(fam.merged)),
            len(fam.py_rules), len(problems)))
        return 0 if not problems else 1
    if a.cmd == "derive":
        loads = lane_loads()
        lanes, problems = derive(fam, loads)
        counts = {}
        for f in lanes.values():
            key = f if isinstance(f, str) else "+".join(f)
            counts[key] = counts.get(key, 0) + 1
        print("DERIVED %d lane(s): %s" % (len(lanes), ", ".join("%s %d" % kv for kv in sorted(counts.items()))))
        for line in derive_table(fam, lanes):
            print(line)
        if fam.lane_tests:
            # WHAT THE PLAN DECIDES FROM: the declared lanes take their declaration (lane_tests), the rest the derived
            # set; the declared lanes are checked against their records (check --records, kept_refusals)
            effective = {lane: (list(fam.declared(lane)) if fam.declared(lane) else v) for lane, v in lanes.items()}
            narrowed = sum(1 for lane in lanes if fam.declared(lane) and
                           set(fam.declared(lane)) != set(_as_set(lanes[lane])) - {SHARED})
            print("DECLARED %d lane(s) declare what they test (lane_tests), %d narrower than derived" % (
                len([lane for lane in lanes if fam.declared(lane)]), narrowed))
            for line in derive_table(fam, effective):
                print("DECLARED-" + line)
        # THE SHARED SETS and what they rest on: the door view of the selector (which classical door an operation
        # enters; refused means every door is charged to every lane) and, per runtime owner, the lanes that load it.
        shared = lane_shared_loads(fam)
        for line in derive_shared_table(fam, shared):
            print(line)
        import lane_select
        for line in lane_select.door_route_report():
            print(line)
        for name in sorted(b for b in fam.by_binding if b.startswith("_mojolearn_runtime_")
                           or b == "_mojolearn_tokenizer_host"):
            print("DERIVED-BINDING %-44s (%s): %4d of %d lane(s) load it" % (
                name, fam.binding(name), sum(1 for loaded in loads.values() if name in loaded), len(loads)))
        if a.list_unknown:
            for line in unknown_lines(fam, loads, lanes):
                print(line)
        if a.list_binding:
            for line in binding_lines(fam, loads, lanes, [b.strip() for b in a.list_binding.split(",") if b.strip()]):
                print(line)
        for line in problems:
            print("REFUSED " + line)
        if a.write and not problems:
            # NO CATCH-ALL RULE ONCE THE LANES ARE WRITTEN: a lane the map does not name is refused (check,
            # lanes_to_record), never silently kept or silently shared.
            sets, lane_sets = shared_sets(shared)
            doc = dict(fam.doc, lanes=lanes, lane_rules=[], shared_items=sorted(fam.current_shared_items()),
                       shared_sets=sets, lane_shared=lane_sets)
            # the declarations stay in their own files (bindings/lane_tests/*.json); the map's own key, if any, stays
            doc.pop("lane_tests", None)
            own = (read_json(MAP) or {}).get("lane_tests")
            if own:
                doc["lane_tests"] = own
            MAP.write_text(json.dumps(doc, indent=1) + "\n")
            print("wrote %s" % MAP)
        return 0 if not problems else 1
    if a.cmd == "plan":
        import release_reuse as RR
        plan = RR.make_plan(a.commit, a.cache_dir, rebuild_all=a.rebuild_all)
        print(RR.render(plan))
        # WHICH LANES, AND WHY (before the kept-column and harness checks, which `lanes --settle` adds): per group
        # the reason, and per changed shared binding the file that changed its identity and the lanes it brings.
        if isinstance(plan.get("families"), dict):
            try:
                listed = all_lanes()
                for line in selection_lines(plan["families"], listed, load_at(a.commit)):
                    print(line)
            except SystemExit as exc:
                print("SELECTED not listed: %s" % exc)
        if a.json:
            RR.atomic_write_text(a.json, json.dumps(plan, indent=1, sort_keys=True) + "\n")
        return 0
    if a.cmd == "lanes":
        lanes = given_lanes(a.lanes_file)
        if a.families:
            # families, and the `shared.<binding>`, `sharedpy.<token>` and `lane.<name>` entries of record_tokens
            want = [] if a.families == "none" else [f for f in a.families.split(",") if f]
            fplan = plan_of_tokens(want, fam)
        else:
            doc = read_json(a.plan) if a.plan else None
            if not doc:
                raise SystemExit("release_families: lanes needs --families or a readable --plan")
            if a.settle:
                if not doc.get("rows") or not isinstance(doc.get("families"), dict):
                    raise SystemExit("release_families: --settle needs a release_reuse plan with families")
                settle(doc, lanes, fam)
            fplan = doc.get("families") if isinstance(doc.get("families"), dict) else doc
        for line in render(fplan):
            print("FAMILY " + line.strip(), file=sys.stderr)
        for line in selection_lines(fplan, lanes, fam):
            print(line, file=sys.stderr)
        print(",".join(lanes_to_record(fplan, lanes, fam)))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
