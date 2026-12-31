#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The experiment-define guard modules: where they are, who imports them, and the permanent-record check.

    python3 tools/experiment_guards.py check     # layout + roots + permanent record against the pre-split file
    python3 tools/experiment_guards.py roots     # layout + roots: every guard is asserted by a compiled C root
    python3 tools/experiment_guards.py files     # the guard modules, one per line

The guards (`comptime assert` refusals of illegal or removed `-D MOJOLEARN_*` sets, with their TOMBSTONE
markers) were one file, core/six_lane_experiment_guards.mojo, that every binding read through
checks/numerics.mojo: 203 commits since 2026-10-04 each rebuilt every merged group. Since 2026-11-04 that file
keeps only the guards whose defines are read in code by bindings of more than one family; each family's guards
live in core/experiment_guards_<family>.mojo (docs/build/HOT_GROUPS.md). Since 2026-12-09 (lane lost-mechanisms) the
C library asserts them: capi/mojolearn_core_capi.mojo asserts every module's constant in mojolearn_core_abi_version,
and each split unit root (capi/split/unit_*.mojo) asserts the shared one and its families' in its mjunit_* entry
(`roots`). Tools that read "the guard file" read GUARD_FILES.

Build tooling only; never compiles.
"""
import collections
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
#: the Mojo import root under a repository root (2026-12-09): SHARED, the family modules, CAPI_ROOT and the unit
#: roots are named relative to it (base_text reads SPLIT_BASE, which predates the move, at the old path)
SRC_DIR = "src"
SHARED = "core/six_lane_experiment_guards.mojo"
FAMILY_PREFIX = "core/experiment_guards_"
#: The commit whose core/six_lane_experiment_guards.mojo was split (integ/tooling-20261104 head).
SPLIT_BASE = "9ee5208756e69c518660c387c84fd54fdc317da4"


def family_files(root=ROOT):
    src = Path(root) / SRC_DIR
    return sorted(str(p.relative_to(src)) for p in src.glob(FAMILY_PREFIX + "*.mojo"))


def guard_files(root=ROOT):
    """The shared guard file first, then every family module (sorted)."""
    return [SHARED] + family_files(root)


def is_guard_file(rel):
    rel = str(rel)
    return rel == SHARED or (rel.startswith(FAMILY_PREFIX) and rel.endswith(".mojo") and "/" not in rel[len("core/"):])


def family_of(rel):
    """'neural' for core/experiment_guards_neural.mojo, 'shared' for the shared file, else None."""
    rel = str(rel)
    if rel == SHARED:
        return "shared"
    if is_guard_file(rel):
        return rel[len(FAMILY_PREFIX):-len(".mojo")]
    return None


def guard_texts(root=ROOT):
    """[(rel, text)] in guard_files order."""
    return [(rel, (Path(root) / SRC_DIR / rel).read_text()) for rel in guard_files(root)]


_REMOVED_RE = re.compile(r'comptime assert not is_defined\["(MOJOLEARN_\w+)"\]\(\)\s*,')


def removed_defines(root=ROOT):
    """Every define a guard module refuses outright (`comptime assert not is_defined["D"](), ...`): the deleted
    experiments. Planning tools drop controls and arms that name one of these."""
    out = set()
    for _, text in guard_texts(root):
        out.update(_REMOVED_RE.findall(text))
    return out


def body_lines(text):
    """The lines of _check_configuration's body (between its def line and `return True`)."""
    lines = text.split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith("def _check_configuration"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == "return True")
    return lines[start + 1:end]


def layout_problems(root=ROOT):
    """Why the layout is wrong, or []: each guard module is a leaf (std imports only) defining
    _check_configuration and its constant. (The per-binding check, one family module imported and asserted first
    in build_<name>(), went with the old Python package's bindings, old-python-core r3.)"""
    out = []
    for rel, text in guard_texts(root):
        for line in text.split("\n"):
            if re.match(r"(from|import) ", line) and not re.match(r"(from|import) std\.", line):
                out.append("%s imports %r: a guard module is a leaf (std only)" % (rel, line))
        const = "SIX_LANE_CONFIGURATION_OK" if rel == SHARED else family_of(rel).upper() + "_GUARDS_OK"
        if "comptime %s = _check_configuration()" % const not in text:
            out.append("%s does not define %s" % (rel, const))
        try:
            body_lines(text)
        except StopIteration:
            out.append("%s has no _check_configuration body" % rel)
    return out


def _is_code(line):
    s = line.strip()
    return bool(s) and not s.startswith("#")


def record_problems(before_text, after_texts):
    """Why the split broke the permanent record, or []. BEFORE_TEXT is the pre-split guard file, AFTER_TEXTS
    {rel: text} the modules now. Every code line of the old body appears exactly once across the modules;
    every comment line (TOMBSTONE, Restore, provenance) appears at least once; inside each module the old
    lines keep their old relative order. Lines added after the split are not judged."""
    old = body_lines(before_text)
    pos = collections.defaultdict(list)
    for i, l in enumerate(old):
        pos[l].append(i)
    want = collections.Counter(l for l in old if _is_code(l))
    have = collections.Counter()
    seen_comments = set()
    out = []
    for rel, text in after_texts.items():
        last = -1
        here = set()
        for l in body_lines(text):
            if l not in pos:
                continue
            if _is_code(l):
                have[l] += 1
            else:
                seen_comments.add(l)
                # A comment repeated later in the same module is a later addition with the same text (deletion
                # lanes append generic provenance lines such as "# docs/apple-fast/EXPERIMENTS.md, ..."), not a
                # moved record line; it is not judged for order.
                if l in here:
                    continue
                here.add(l)
            nxt = [p for p in pos[l] if p > last]
            if not nxt:
                out.append("%s: %r is out of its original order" % (rel, l.strip()[:80]))
            else:
                last = nxt[0] if _is_code(l) else min(nxt)
    for l, n in want.items():
        if have[l] != n:
            out.append("code line %s %d times (was %d): %r" % ("kept" if have[l] else "dropped", have[l], n, l.strip()[:100]))
    for l in old:
        if l.strip() and not _is_code(l) and l not in seen_comments:
            out.append("comment line dropped: %r" % l.strip()[:100])
    return out


#: The C library's root (the single library, and the front of a split build) and the split unit map.
CAPI_ROOT = "capi/mojolearn_core_capi.mojo"
CAPI_UNITS = "tools/ops/capi_units.json"


def guard_constant(rel):
    """SIX_LANE_CONFIGURATION_OK for the shared file, <FAMILY>_GUARDS_OK for a family module."""
    return "SIX_LANE_CONFIGURATION_OK" if str(rel) == SHARED else family_of(rel).upper() + "_GUARDS_OK"


def _asserts(text, rel):
    """True when TEXT imports REL's constant from REL's module and asserts it (`comptime assert CONST`)."""
    const = guard_constant(rel)
    mod = str(rel)[:-len(".mojo")].replace("/", ".")
    return (re.search(r"^from %s import .*\b%s\b" % (re.escape(mod), const), text, re.M) is not None
            and re.search(r"^\s+comptime assert %s\b" % const, text, re.M) is not None)


#: THE FAMILIES' CONSTANTS AS ONE (lane w1185, audit w1185a, 2026-12-30): core/guards_gathered.mojo, which the C root may
#: assert in the place of each family module. Its single form imports every family's constant; a split build stages a
#: form that imports none (capi/split/front/core/guards_gathered.mojo), where each unit root asserts its own families'.
GATHERED = "core/guards_gathered.mojo"
GATHERED_CONSTANT = "FAMILY_GUARDS_OK"


def _gathered(root, capi):
    """The family modules the C root asserts through GATHERED: those whose constant its single form imports and names
    in GATHERED_CONSTANT; none when the root does not import and assert that constant."""
    path = Path(root) / SRC_DIR / GATHERED
    mod = GATHERED[:-len(".mojo")].replace("/", ".")
    if not path.exists() or (
            re.search(r"^from %s import .*\b%s\b" % (re.escape(mod), GATHERED_CONSTANT), capi, re.M) is None
            or re.search(r"^\s+comptime assert %s\b" % GATHERED_CONSTANT, capi, re.M) is None):
        return set()
    text = path.read_text()
    found = re.search(r"^comptime %s = \(([^)]*)\)" % GATHERED_CONSTANT, text, re.M)
    named = set(re.findall(r"\b\w+_GUARDS_OK\b", found.group(1))) if found else set()
    out = set()
    for rel in family_files(root):
        const = guard_constant(rel)
        family_mod = rel[:-len(".mojo")].replace("/", ".")
        if const in named and re.search(r"^from %s import .*\b%s\b" % (re.escape(family_mod), const), text, re.M):
            out.add(rel)
    return out


def root_problems(root=ROOT):
    """Why a guard is compiled by no build, or [] (lane lost-mechanisms, 2026-12-09). The guards fire only where a
    compiled function asserts their constant: the old package's bindings did, and when they were deleted
    (e8b04101e1) no root imported the family modules any more. Now: the C root asserts EVERY guard module's
    constant (so the single library refuses an illegal or removed define), each split unit
    root that exists asserts the shared constant and at least one family's, and every family module is asserted by
    at least one unit (a unit built alone, `capi_split.py build --units`, still refuses its families' defines).
    The C root asserts a family module itself, or through GATHERED (above): then a split front asserts the shared
    constant alone and each family's refusals are its own units', so a family's new refusal rebuilds no front."""
    import json
    root = Path(root)
    out = []
    capi = (root / SRC_DIR / CAPI_ROOT).read_text() if (root / SRC_DIR / CAPI_ROOT).exists() else ""
    if not capi:
        return ["%s is missing" % CAPI_ROOT]
    gathered = _gathered(root, capi)
    for rel in guard_files(root):
        if not _asserts(capi, rel) and rel not in gathered:
            out.append("%s does not import and assert %s (%s), itself or through %s"
                       % (CAPI_ROOT, guard_constant(rel), rel, GATHERED))
    units = json.loads((root / CAPI_UNITS).read_text()).get("units", [])
    covered = set()
    for unit in units:
        path = root / SRC_DIR / unit["root"]
        if not path.exists():
            continue  # a planned unit (capi_units.json): checked when its root is written
        text = path.read_text()
        if not _asserts(text, SHARED):
            out.append("%s does not import and assert SIX_LANE_CONFIGURATION_OK" % unit["root"])
        mine = [rel for rel in family_files(root) if _asserts(text, rel)]
        if not mine:
            out.append("%s asserts no family guard module (core/experiment_guards_<family>.mojo)" % unit["root"])
        covered.update(mine)
    for rel in family_files(root):
        if units and rel not in covered:
            out.append("%s is asserted by no split unit root" % rel)
    return out


def base_text(root=ROOT, rev=SPLIT_BASE):
    """The pre-split guard file from git, or None when the object is not available (shallow clone)."""
    r = subprocess.run(["git", "-C", str(root), "show", "%s:%s" % (rev, SHARED)], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "check"
    if cmd == "files":
        print("\n".join(guard_files()))
        return 0
    if cmd not in ("check", "roots"):
        print(__doc__, file=sys.stderr)
        return 2
    problems = layout_problems() + root_problems()
    if cmd == "check":
        before = base_text()
        if before is None:
            print("experiment-guards: pre-split %s not in this clone; record check skipped" % SPLIT_BASE[:10])
        else:
            problems += record_problems(before, dict(guard_texts()))
    for p in problems[:50]:
        print("experiment-guards: " + p)
    print("experiment-guards: %s (%d modules, %d problems)" % ("OK" if not problems else "FAILED",
                                                                 len(guard_files()), len(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
