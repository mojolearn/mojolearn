#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""Every sabotage patch applies to the commit, exactly (lane patch-recut, 2026-11-23).

WHY. A sabotage arm proves its verify lane can fail by applying its patch, building and seeing the lane move. On
2026-11-23 72 of the tree's 503 sabotage patches no longer applied and 17 more applied only with fuzz: those arms
proved nothing, and nothing said so before a build. This check runs before a build (`tools/prebuild_check.py --only
audits`), so a merge that moves the code a patch faults is caught at once and the patch is re-cut in the same wave.

WHAT IT CHECKS. Every `src/*/sabotage/*.patch` (and deeper `src/*/sabotage/**/*.patch`) of the commit, with
`git apply --cached --check --directory=src` against the commit's own tree (the patches and every table string are
relative to the Mojo import root, src/; printed paths are too), read into a private index (no worktree, no checkout):
the patch must apply with no fuzz (git apply never fuzzes; an offset is allowed, as `git apply` would apply it).
And every such patch must be NAMED by something that runs it (lane patch-recut follow-up, 2026-11-23: 93 patches
applied but nothing ran them, so they proved nothing): the patch column of an arm in
`tools/identity_lanes/coverage_sabotage.tsv` (its verify-lane arms) or a non-comment line of a
`tools/identity_lanes/*.checks` file (a seam check driver and its patch); both are run by the one fault runner,
tools/ops/native_fault_runner.py (lane w520-c1, 2026-12-20: tools/ops/core_fault_runner.py and
tools/ops/gpu_fault_gate.py folded into it; the old runners, tools/coverage_sabotage.py and tools/algos_lane_check.py,
are deleted with the old Python verify), or a poison arm of the column runner (tools/ops/core_verify_column.sh
--poison-arm, whose builds are patches too). A patch named by none of them prints `SABPATCH ORPHAN <patch>` and fails the check.
And every pixi.toml task `check-*-sabotage` that is one `mojo run -D MOJOLEARN_<X>_SABOTAGE=1 <driver>` must have its
define arm row (`<driver>\\t-D MOJOLEARN_<X>_SABOTAGE=1`) in a `.checks` listing: the task is the by-hand command of
that row, never a second list of arms; one without its row prints `SABPATCH NOROW <task> <driver> -D <define>` and
fails the check.
And the runner must exist (lane arms-reapply, 2026-12-02: 49 .checks lines named five seam drivers deleted as dead
code on 2026-11-21, and 221 arm rows sat in side tables the runner never reads): a `.checks` line whose driver is not
in the commit prints `SABPATCH NODRIVER <file>:<line> <driver>`, an arm row whose patch is not in the commit prints
`SABPATCH NOPATCH <arm> <patch>`; each fails the check. An arm that cannot apply or has nothing to run it is a verify
lane that cannot fail.
Excluded: the PERMANENT RECORD patches under `experiments/removed/` (they restore deleted experiments and are
expected not to apply; AGENTS.md "Deleting an experiment"); they are counted and printed as excluded.

An arm whose faulted operation was removed from the product is retired by deleting its patch and its table row with a
dated one-line reason in that table; nothing here exempts a patch that is still in the tree.
And every verify test an arm names must exist (lane w598, 2026-12-21: 147 rows of
tools/identity_lanes/old_to_core_lanes.tsv wrote brace lists, `.suffix` shorthand, a wildcard and bare names that are
no verify test, and coverage_sabotage.tsv named one more; verify refuses a whole selection that holds one unknown name,
src/core/core_verify.mojo `verify_select`, so the fault runner's one clean verify over every arm's tests wrote no
document and no verify arm could be proven): every name a core_lane cell of an EXISTING or NEW map row gives
(tools/ops/native_fault_runner.py `lane_map_rows` / `map_core_names`, the runner's own readers, loaded from the
commit) and every `core:<test>` word of an arm (`arm_rows`) must be a name of the commit's verify index
(python_capi/mojolearn_capi/models/verify_index.rows, read by tools/ops/verify_data.py `index_of`, also from the
commit). A map name that is no test prints `SABPATCH LANENAME <map>:<line> <old lane>: <name> is no verify test`, and
each arm that names or reaches one `SABPATCH LANENAME <arm> <table>:<line> ...`; each fails the check. An arm that
reaches no test at all is the runner's NO-LANE (its reason is in its row) and is counted, not failed. This part is one
pass over three files of the commit (no unit to split: milliseconds).
And every arm's side must be cpu, gpu or cpu+gpu (audit w900a, 2026-12-25: a row without the TAB between its side and
its test named no column, so the runner never ran it and nothing said so): another word prints `SABPATCH SIDE <arm>
<table>:<line> ...` and fails the check. A row that lost two TABs has fewer than the five columns the runner's reader
takes and is skipped by it without a word, so (audit w921) a row of the arm table that is neither blank nor a comment and
has not its six columns, none empty, prints `SABPATCH COLUMNS <table>:<line> ...` and fails the check.

PARALLEL PLAN. One unit per patch (one `git apply` process reading its own copy of the patch); the units are
independent and run on a thread pool sized to the allocated cores (`--jobs` overrides, e.g. `--jobs 2` on a loaded
laptop). The git processes share the one read-only private index. Seconds over the whole tree.

    python3 tools/sabotage_patches_apply_check.py [--commit SHA] [--root DIR] [--jobs N] [--verbose]

Prints `SABPATCH FAIL <patch>: <git's first line>` per patch that does not apply, `SABPATCH ORPHAN <patch>` per
patch nothing names, and one summary line `SABPATCH PASS|FAIL <applied> of <checked> apply, <orphans> orphan(s),
<missing> missing runner(s) or patch(es), <unknown> unknown verify test name(s) at <sha>; arms: <real> of <arms>
name a verify test, <none> none (NO-LANE); <excluded> permanent-record excluded`. Exit 0 when every checked patch
applies and is named and every named verify test exists, 1 otherwise, 2 on a usage or git error.
"""
import argparse
import fnmatch
import os
import re
import subprocess
import sys
import tempfile
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# src/ is the Mojo import root (2026-12-09): the patches sit under it, their paths and every table string are
# import-root-relative (`core/sabotage/x.patch`), and `git apply --directory=src` applies them to the tree.
SRC_DIR = "src"
SRC_PREFIX = SRC_DIR + "/"
PATTERNS = ("*/sabotage/*.patch", "*/sabotage/**/*.patch")
PERMANENT_RECORD = "experiments/removed/"
ARM_TABLE = "tools/identity_lanes/coverage_sabotage.tsv"
LANE_MAP = "tools/identity_lanes/old_to_core_lanes.tsv"
VERIFY_INDEX = "python_capi/mojolearn_capi/models/verify_index.rows"
RUNNER = "tools/ops/native_fault_runner.py"
VERIFY_DATA = "tools/ops/verify_data.py"
CHECKS_GLOB = "tools/identity_lanes/*.checks"
COLUMN_RUNNER = "tools/ops/core_verify_column.sh"


def allocated_cores():
    """The cores this process may use (affinity or cgroup allocation where the OS gives it), never fewer than 1."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def git(root, *args, env=None, input_bytes=None):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, env=env, input=input_bytes)


def sabotage_patches(root, commit):
    """(checked, excluded): the commit's sabotage patch paths, sorted; the permanent-record ones apart. Checked paths
    are import-root-relative (under src/, prefix stripped); excluded ones stay repository-relative."""
    p = git(root, "ls-tree", "-r", "--name-only", commit)
    if p.returncode != 0:
        raise SystemExit(f"SABPATCH ERROR git ls-tree {commit}: {p.stderr.decode(errors='replace').strip()[-300:]}")
    paths = [line for line in p.stdout.decode().splitlines()
             if line.endswith(".patch") and "/sabotage/" in f"/{line}"
             and any(fnmatch.fnmatch(line, pat) for pat in PATTERNS)]
    checked = sorted(x[len(SRC_PREFIX):] for x in paths if x.startswith(SRC_PREFIX))
    excluded = sorted(x for x in paths if x.startswith(PERMANENT_RECORD))
    return checked, excluded


def named_patches(root, commit, paths, missing=None, tree_paths=frozenset()):
    """The patch paths something runs: the arm table's patch column and every `.patch` token of a non-comment line of
    a `tools/identity_lanes/*.checks` file, read from the commit."""
    named = set()

    def text(path):
        r = git(root, "show", f"{commit}:{path}")
        return r.stdout.decode(errors="replace") if r.returncode == 0 else ""

    for line in text(ARM_TABLE).splitlines():
        cols = line.split("\t")
        if line.strip() and not line.lstrip().startswith("#") and len(cols) > 1:
            named.add(cols[1].strip())
            if missing is not None and cols[1].strip() not in tree_paths:
                missing.append(f"NOPATCH {cols[0].strip()} {cols[1].strip()}")
    for path in paths:
        if fnmatch.fnmatch(path, CHECKS_GLOB):
            for n, line in enumerate(text(path).splitlines(), 1):
                if line.strip() and not line.lstrip().startswith("#"):
                    named.update(tok for tok in line.split() if tok.endswith(".patch"))
                    driver = line.split()[0]
                    if missing is not None and driver.endswith(".mojo") and driver not in tree_paths:
                        missing.append(f"NODRIVER {path}:{n} {driver}")
    # the poison arms of the column runner (--poison-arm: `poison_patch=src/<patch>`)
    for patch in re.findall(r"\bpoison_patch=src/(\S+\.patch)\b", text(COLUMN_RUNNER)):
        named.add(patch)
        if missing is not None and patch not in tree_paths:
            missing.append(f"NOPATCH {COLUMN_RUNNER} {patch}")
    return named


def define_rows(root, commit, paths):
    """{(driver, define)} of every define arm of the commit's `tools/identity_lanes/*.checks` files
    (`<driver>\\t-D MOJOLEARN_<X>=1`, tools/ops/native_fault_runner.py _DEFINE_ARM)."""
    rows = set()
    for path in paths:
        if not fnmatch.fnmatch(path, CHECKS_GLOB):
            continue
        r = git(root, "show", f"{commit}:{path}")
        for line in (r.stdout.decode(errors="replace") if r.returncode == 0 else "").splitlines():
            words = line.split("#", 1)[0].split()
            if len(words) == 3 and words[1] == "-D":
                rows.add((words[0], words[2]))
            elif len(words) == 2 and words[1].startswith("-D"):
                rows.add((words[0], words[1][2:]))
    return rows


def unlisted_define_tasks(root, commit, rows):
    """`NOROW <task> <driver> <define>` for every pixi.toml task `check-*-sabotage = "mojo run ... -D MOJOLEARN_<X>=1
    ... src/<driver>.mojo"` whose sabotage define has no define arm row (lane w520-c1, 2026-12-20: C5 of
    docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md; the one arm table is the .checks listings, run by
    tools/ops/native_fault_runner.py, and a pixi task is only the by-hand command for one of its rows, so a task with no
    row is an arm nothing runs). A task that is not one `mojo run` (a generation step first, a Python oracle, a shell
    arm) has no driver the runner could build and is not read here."""
    r = git(root, "show", f"{commit}:pixi.toml")
    out = []
    for line in (r.stdout.decode(errors="replace") if r.returncode == 0 else "").splitlines():
        m = re.match(r'^(check-[a-z0-9-]*sabotage[a-z0-9-]*)\s*=\s*"mojo run (.*)"\s*$', line)
        if not m:
            continue
        words = m.group(2).split()
        drivers = [w[len(SRC_PREFIX):] if w.startswith(SRC_PREFIX) else w for w in words if w.endswith(".mojo")]
        defines = [words[i + 1] for i, w in enumerate(words[:-1]) if w == "-D" and "SABOTAGE" in words[i + 1]]
        for driver in drivers[:1]:
            for define in defines:
                if (driver, define) not in rows:
                    out.append(f"NOROW {m.group(1)} {driver} -D {define}")
    return out


def commit_module(root, commit, path, name):
    """The commit's own copy of the tool module at PATH (repository-relative), loaded as module NAME: the pre-push
    hook runs this file from a temporary copy, so the readers are taken from the commit, never from beside this file
    or the working tree. None when the commit has no such file."""
    r = git(root, "show", f"{commit}:{path}")
    if r.returncode != 0:
        return None
    module = types.ModuleType(name)
    module.__file__ = str(Path(root) / path)
    sys.modules[name] = module  # dataclasses and `from __future__` annotations look the module up by name
    exec(compile(r.stdout.decode(), f"{commit[:12]}:{path}", "exec"), module.__dict__)
    return module


def source_test_names(root, commit):
    """The verify test names the commit's schema sources declare (lane names, and function names by module path)."""
    import json
    out = set()
    listed = git(root, "ls-tree", "-r", "--name-only", commit, "src/core/schema")
    if listed.returncode != 0:
        return frozenset()
    for path in listed.stdout.decode(errors="replace").splitlines():
        lanes = path == "src/core/schema/verify_lanes.json" or path.startswith("src/core/schema/verify_lanes.d/")
        functions = path.startswith("src/core/schema/functions/")
        if not path.endswith(".json") or not (lanes or functions):
            continue
        shown = git(root, "show", f"{commit}:{path}")
        if shown.returncode != 0:
            continue
        try:
            doc = json.loads(shown.stdout.decode(errors="replace"))
        except ValueError:
            continue  # a source that does not parse is the generators' refusal, not this fence's
        if lanes:
            stack = [doc]
            while stack:
                node = stack.pop()
                if isinstance(node, dict):
                    if isinstance(node.get("lane"), str):
                        out.add(node["lane"])
                    stack.extend(node.values())
                elif isinstance(node, list):
                    stack.extend(node)
        elif isinstance(doc, dict) and isinstance(doc.get("module"), str):
            for row in doc.get("functions") or []:
                if isinstance(row, dict) and isinstance(row.get("name"), str):
                    # (lane w818: a function of the top level, module "", is named by its name alone: get_config)
                    out.add(doc["module"] + "." + row["name"] if doc["module"] else row["name"])
    return frozenset(out)


def lane_name_problems(root, commit):
    """(problems, counts) of the arms' verify test names at the commit (module note, lane w598): `LANENAME ...`
    words for every map cell name and every arm `core:` word that is no test of the commit's verify index, `SIDE ...`
    words for every arm whose side is not cpu, gpu or cpu+gpu, `COLUMNS ...` words for every row of the arm table without
    its six columns, and {arms, real, none, unknown} (arms; those that reach at least one real test; those that reach
    none, the runner's NO-LANE; those that name or reach an unknown one). The names are read with the runner's own readers (one grammar,
    no second parser); a commit without the runner, the map, the arm table or the index is a problem in words."""
    runner = commit_module(root, commit, RUNNER, "_sabpatch_native_fault_runner")
    data = commit_module(root, commit, VERIFY_DATA, "_sabpatch_verify_data")
    if runner is None or data is None:
        return [f"LANENAME ERROR {commit[:12]} has no {RUNNER if runner is None else VERIFY_DATA}"], {}
    texts = {}
    for path in (LANE_MAP, ARM_TABLE, VERIFY_INDEX):
        r = git(root, "show", f"{commit}:{path}")
        if r.returncode != 0:
            return [f"LANENAME ERROR {commit[:12]} has no {path}"], {}
        texts[path] = r.stdout
    try:
        names = frozenset(data.index_of(texts[VERIFY_INDEX], f"{commit[:12]}:{VERIFY_INDEX}")["names"])
    except (data.DataError, ValueError, KeyError) as e:  # a short or altered index: refused in words
        return [f"LANENAME ERROR {VERIFY_INDEX} does not read: {e}"], {}
    # (2026-12-22) A lane cannot regenerate the index (only the orchestrator runs generators), so a lane that ADDS a
    # verify test names a test the commit's generated index does not hold yet, and this fence refused its push (lane
    # w602a). A name is therefore real when the index holds it OR the commit's SOURCES declare it: a lane of
    # src/core/schema/verify_lanes.json / verify_lanes.d/*.json ("lane"), or a function `<module>.<name>` of
    # src/core/schema/functions/*.json (a function test is named by its module path). The orchestrator's loop runs
    # the generators, after which the index holds every source name; a name in neither is still refused.
    names = names | source_test_names(root, commit)
    problems = []
    mapping = {}  # old lane -> [(map line, name)]
    for n, old, core in runner.lane_map_rows(texts[LANE_MAP].decode(errors="replace")):
        for name in core:
            mapping.setdefault(old, []).append((n, name))
            if name not in names:
                problems.append(f"LANENAME {LANE_MAP}:{n} {old}: {name} is no verify test")
    counts = {"arms": 0, "real": 0, "none": 0, "unknown": 0}
    prefix = runner.CORE_PREFIX
    arm_text = texts[ARM_TABLE].decode(errors="replace")
    for n, line in enumerate(arm_text.splitlines(), 1):  # (`arm_rows` skips a short row: it is refused here)
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != 6 or not all(c.strip() for c in cols):
            problems.append(f"COLUMNS {ARM_TABLE}:{n} {cols[0]!r} has {sum(1 for c in cols if c.strip())} filled "
                            f"columns of {len(cols)}, not six (a TAB missing or doubled?)")
    for n, arm, _patch, side, words in runner.arm_rows(arm_text):
        if side not in ("cpu", "gpu", "cpu+gpu"):
            problems.append(f"SIDE {arm} {ARM_TABLE}:{n} side {side!r} is not cpu, gpu or cpu+gpu (a TAB missing?)")
        real, bad = 0, 0
        for word in words:
            if word.startswith(prefix):
                if word[len(prefix):] in names:
                    real += 1
                else:
                    bad += 1
                    problems.append(f"LANENAME {arm} {ARM_TABLE}:{n} names {word}, which is no verify test")
                continue
            for mn, name in mapping.get(word, []):
                if name in names:
                    real += 1
                else:
                    bad += 1
                    problems.append(f"LANENAME {arm} {ARM_TABLE}:{n} reaches {name} through {LANE_MAP}:{mn} "
                                    f"({word}), which is no verify test")
        counts["arms"] += 1
        counts["real"] += 1 if real else 0
        counts["none"] += 0 if real or bad else 1
        counts["unknown"] += 1 if bad else 0
    return problems, counts


def check_one(root, commit, env, patch):
    """None when PATCH (import-root-relative) applies to the commit's tree, else git's first line of complaint."""
    blob = git(root, "show", f"{commit}:{SRC_PREFIX}{patch}")
    if blob.returncode != 0:
        return f"cannot read the patch: {blob.stderr.decode(errors='replace').strip()[:200]}"
    r = git(root, "apply", "--cached", "--check", f"--directory={SRC_DIR}", "-", env=env, input_bytes=blob.stdout)
    if r.returncode == 0:
        return None
    lines = (r.stderr or r.stdout).decode(errors="replace").strip().splitlines()
    return lines[0] if lines else f"git apply rc={r.returncode}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--root", default=str(ROOT), help="the git repository (default: this file's repo)")
    ap.add_argument("--jobs", type=int, default=0, help="worker count (default: the allocated cores)")
    ap.add_argument("--verbose", action="store_true", help="also print every patch that applies")
    a = ap.parse_args(argv)

    rp = git(a.root, "rev-parse", "--verify", f"{a.commit}^{{commit}}")
    if rp.returncode != 0:
        print(f"SABPATCH ERROR unknown commit {a.commit}")
        return 2
    sha = rp.stdout.decode().strip()
    checked, excluded = sabotage_patches(a.root, sha)
    tree = git(a.root, "ls-tree", "-r", "--name-only", sha, "--", "tools/identity_lanes").stdout.decode().splitlines()
    # the table strings (patches, drivers) are import-root-relative: compare them with the src/ tree, prefix stripped
    all_paths = frozenset(x[len(SRC_PREFIX):] for x in
                          git(a.root, "ls-tree", "-r", "--name-only", sha, "--", SRC_DIR).stdout.decode().splitlines())
    # a LINKED driver (tests/native, tools/ops/native_fault_runner.py `_linked`) is named repository-root-relative
    all_paths |= frozenset(git(a.root, "ls-tree", "-r", "--name-only", sha, "--", "tests/native").stdout.decode()
                           .splitlines())
    missing = []
    named = named_patches(a.root, sha, tree, missing, all_paths)
    missing += unlisted_define_tasks(a.root, sha, define_rows(a.root, sha, tree))
    orphans = [p for p in checked if p not in named]
    unknown, arm_counts = lane_name_problems(a.root, sha)

    with tempfile.TemporaryDirectory(prefix="sabpatch-") as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        rt = git(a.root, "read-tree", sha, env=env)
        if rt.returncode != 0:
            print(f"SABPATCH ERROR git read-tree {sha[:12]}: {rt.stderr.decode(errors='replace').strip()[-300:]}")
            return 2
        jobs = a.jobs if a.jobs > 0 else allocated_cores()
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(lambda p: (p, check_one(a.root, sha, env, p)), checked))

    bad = [(p, why) for p, why in results if why is not None]
    for p, why in bad:
        print(f"SABPATCH FAIL {p}: {why}")
    for p in orphans:
        print(f"SABPATCH ORPHAN {p}: named by no arm of {ARM_TABLE} and no {CHECKS_GLOB} line")
    for m in missing:
        print(f"SABPATCH {m}")
    for m in unknown:
        print(f"SABPATCH {m}")
    if a.verbose:
        for p, why in results:
            if why is None:
                print(f"SABPATCH OK {p}")
        for p in excluded:
            print(f"SABPATCH EXCLUDED {p} (permanent record)")
    failed = bool(bad or orphans or missing or unknown)
    print(f"SABPATCH {'FAIL' if failed else 'PASS'} {len(checked) - len(bad)} of {len(checked)} apply, "
          f"{len(orphans)} orphan(s), {len(missing)} missing runner(s) or patch(es), {len(unknown)} unknown verify "
          f"test name(s) at {sha[:12]}; arms: {arm_counts.get('real', 0)} of {arm_counts.get('arms', 0)} name a "
          f"verify test, {arm_counts.get('none', 0)} none (NO-LANE); {len(excluded)} permanent-record excluded")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
