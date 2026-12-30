#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE MEASURED DEMONSTRATION OF "COMPILATION AND VERIFICATION ARE UNTANGLED" (audit w591a, 2026-12-21; AGENTS.md part 5).
One verify test is edited in a scratch copy of the checkout, the generators are run there, and the two key
computations are run on the clean copy and the edited one:
  - the LIBRARY BUILD KEYS (tools/ops/core_reach.py `library_build_keys`: the front and every unit; what decides a
    rebuild and makes a native check stale);
  - the VERIFY ROW KEYS (tools/ops/capi_split.py `verify_keys`: one per unit; what decides which verify rows re-run).
It prints the product libraries whose build key moved (THERE MUST BE NONE) and the verify rows whose key moved (THERE
MUST BE EXACTLY THE EDITED TEST'S UNIT), and exits 1 when either is not so. An added test and a changed fixture are
scenarios of tools/ops/untangle_demo.py (`verify_test`, `fixture`), beside the other example edits.

    bash tools/ops/verify_untangle_demo.sh [--file core/schema/verify_lanes.d/linear_a3.json --old TEXT --new TEXT]
        [--target host] [--mode identical] [--keep DIR]

The default edit: LassoLarsCV's verify test (core/schema/verify_lanes.d/linear_a3.json) constructed with
"max_iter": 17 in place of 16, a change of that one test's statement. Parallel plan: the two copies' keys are computed
at the same time, each over the allocation's cores (both key functions already split their closure walks across the
cores; tools/ops/capi_fanout_check.py `cores_allowed`); the generators of the edited copy are serial by nature (a
second of JSON each) and run before. Run by the orchestrator only (AGENTS.md "Lanes": no lane runs anything).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_FILE = "src/core/schema/verify_lanes.d/linear_a3.json"
DEFAULT_OLD = '"estimator": "LassoLarsCV", "construct": {"cv": 3, "max_iter": 16}'
DEFAULT_NEW = '"estimator": "LassoLarsCV", "construct": {"cv": 3, "max_iter": 17}'
#: the generators a verify test edit is followed by (tools/ops/merge_checks.sh's order), run in the edited copy
GENERATORS = (["tools/ops/gen_member_schema.py"], ["tools/ops/gen_function_schema.py"], ["tools/ops/gen_verify_table.py"])


def copy_tree(dst: Path) -> None:
    """A scratch copy of the checkout's HEAD (git worktree, detached; no build products, no caches). (-f: a directory
    git still lists though someone deleted it is made again.)"""
    subprocess.run(["git", "-C", str(REPO), "worktree", "add", "-q", "-f", "--detach", str(dst), "HEAD"], check=True)
    build_sources(dst)


def build_sources(dst: Path) -> None:
    # the sources a build writes before it compiles (gitignored: tools/ops/write_build_sources.sh): the key
    # computation stages the closure and stops on "unresolved import ... core.unicode_printable_generated" without them
    subprocess.run(["bash", "tools/ops/write_build_sources.sh"], cwd=dst, check=True, stdout=subprocess.DEVNULL)


def drop_tree(dst: Path) -> None:
    subprocess.run(["git", "-C", str(REPO), "worktree", "remove", "--force", str(dst)], check=False)
    shutil.rmtree(dst, ignore_errors=True)


def edit(tree: Path, rel: str, old: str, new: str) -> None:
    """The one verify test edit: OLD replaced by NEW, exactly once, in TREE/REL (refused otherwise)."""
    path = tree / rel
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit("verify_untangle_demo: %s holds %r %d times, not once" % (rel, old, text.count(old)))
    path.write_text(text.replace(old, new))


def keys_of(tree: str, target: str, mode: str) -> dict:
    """{"build": {library: build key}, "verify": {unit: verify row key}} of the checkout at TREE (its own tools)."""
    sys.path[:0] = [str(Path(tree) / "tools" / "ops"), str(Path(tree) / "tools")]
    import capi_split
    import core_reach
    m = capi_split.load_map()
    flags = capi_split.target_flags(target, mode)
    build = core_reach.library_build_keys(m, target, mode, flags)
    verify = {u: v["key"] for u, v in capi_split.verify_keys(m, target, mode, flags).items()}
    return {"build": build, "verify": verify}


def moved(before: dict, after: dict) -> dict:
    """{"build": [libraries whose build key moved], "verify": [units whose verify row key moved]}; a library or unit
    present on one side only counts as moved."""
    out = {}
    for part in ("build", "verify"):
        a, b = before.get(part, {}), after.get(part, {})
        out[part] = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    return out


def unit_of_edit(tree: Path, old_index: dict, new_index: dict) -> list[str]:
    """The units whose own verify data moved between the two indexes (the expected verify rows): their tests, or a
    fixture their tests name; every unit when a fixture no test names moved (verify_data.py THE FIXTURES PER UNIT)."""
    sys.path[:0] = [str(tree / "tools" / "ops")]
    import verify_data as VD
    if VD.fixtures_sha(old_index) != VD.fixtures_sha(new_index):
        return sorted(set(old_index["tables"]) | set(new_index["tables"]))
    out = []
    for u in sorted(set(old_index["tables"]) | set(new_index["tables"])):
        if (VD.unit_slice(old_index, u) != VD.unit_slice(new_index, u)
                or old_index["table_sha"].get(u) != new_index["table_sha"].get(u)):
            out.append(u)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--file", default=DEFAULT_FILE)
    ap.add_argument("--old", default=DEFAULT_OLD)
    ap.add_argument("--new", default=DEFAULT_NEW)
    ap.add_argument("--target", default="host")
    ap.add_argument("--mode", default="identical")
    ap.add_argument("--keep", default="", help="leave the two copies in this directory")
    args = ap.parse_args(argv)
    base = Path(args.keep or tempfile.mkdtemp(prefix="verify_untangle_demo_")).resolve()
    clean, edited = base / "clean", base / "edited"
    copy_tree(clean)
    copy_tree(edited)
    try:
        edit(edited, args.file, args.old, args.new)
        for gen in GENERATORS:
            subprocess.run([sys.executable] + gen, cwd=edited, check=True, stdout=subprocess.DEVNULL)
        sys.path[:0] = [str(REPO / "tools" / "ops")]
        import verify_data as VD
        models = "python_capi/mojolearn_capi/models"
        expected = unit_of_edit(edited, VD.index(clean / models), VD.index(edited / models))
        with ProcessPoolExecutor(max_workers=2) as pool:  # the two copies at once (each walks over every core)
            fb = pool.submit(keys_of, str(clean), args.target, args.mode)
            fa = pool.submit(keys_of, str(edited), args.target, args.mode)
            before, after = fb.result(), fa.result()
        got = moved(before, after)
        (base / "keys.json").write_text(json.dumps({"before": before, "after": after, "moved": got,
                                                    "expected_verify": expected}, indent=1, sort_keys=True))
        print("verify_untangle_demo: edit %s: %r -> %r" % (args.file, args.old, args.new))
        print("product libraries whose build key moved (must be none): %s" % (", ".join(got["build"]) or "none"))
        print("verify rows whose key moved (must be %s): %s" % (", ".join(expected) or "none",
                                                                ", ".join(got["verify"]) or "none"))
        ok = not got["build"] and got["verify"] == expected and len(expected) == 1
        print("verify_untangle_demo: %s (keys in %s)" % ("PASS" if ok else "FAIL", base / "keys.json"))
        return 0 if ok else 1
    finally:
        if not args.keep:
            drop_tree(clean)
            drop_tree(edited)
            shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
