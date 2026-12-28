#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE MEASURED DEMONSTRATION THAT A ROUTINE EDIT REBUILDS FEW LIBRARIES (lane w622-untangle-hubs, 2026-12-21; AGENTS.md
part 5 "Compilation and verification are untangled": "one change, the smallest compile"). The companion of
tools/ops/verify_untangle_demo.py (a verify test edit rebuilds no library), built the same way and from its parts.

Each SCENARIO is one routine edit made in a scratch copy of the checkout (git worktree of HEAD), followed by the
generators; then the LIBRARY BUILD KEYS (tools/ops/core_reach.py `library_build_keys`: the front and every unit, what
decides a rebuild and makes a native check stale) of the clean copy and the edited one are compared, and the libraries
whose key moved are printed. A scenario FAILS when a library outside its CEILING moved (the hub came back) or when its
edit cannot be made; fewer than the ceiling is printed as such (the ceiling can then be lowered, with
tools/tests/test_untangle_demo.py, which pins every ceiling).

    bash tools/ops/untangle_demo.sh [--scenario NAME ...] [--target host] [--mode identical] [--keep DIR]

THE SCENARIOS AND THEIR CEILINGS (by the lane's reading of the key code; the run measures them):
  param       one parameter added to one estimator (Ridge, linear.json): the linear unit (its rows), the front (its
              table's SCHEMA_HASH) and evidence (core/core_verify.mojo compiles SCHEMA_HASH: the next hub to cut,
              docs/plans/OPEN_WORK_0.9.2.md "Untangling for compilation"). Before lane w622 the same.
  estimator   one estimator added (an internal copy of Ridge, written after it in linear.json and appended to
              core/schema/table_order.txt): the linear unit (its rows), the index unit (the list), the front and
              evidence (the hash). Before lane w622: the 19 libraries that compiled the generated index, the front, and
              every unit holding an estimator after it in the table (its rows are named by table index); lane w622
              left those and meta (SCHEMA_INDEX_* of every estimator); audit w622a made the table order append-only
              and wrote only the three SCHEMA_INDEX_* a door names.
  family      one family number added (a leaf, core/member_family_<name>.mojo, and the count): no library unit; at most
              the front and evidence through the schema hash. Before: all 28 units (core/member_families.mojo).
  family_unit the same family given to a unit in tools/ops/capi_units.json: the generated family map
              (core/split_unit_map_families.mojo) is in the 12 libraries that hold the resolver and in the front, beside
              the index unit's owners' byte. Before 2026-12-27: 24 and the front (the callers that ask for a fixed set
              of families held the whole map).
  notice      one notice code added (a leaf, core/member_notice_code_<name>.mojo) and named by the renderer
              (core/member_notice_text.mojo, 4 libraries and the front since 2026-12-27; 7 and the front before).
              Before lane w622: the 15 libraries of core/member_notices.mojo and the renderer's.

PARALLEL PLAN: the scenarios are independent: each makes its own scratch copy, and the clean copy's keys are computed
once; the key computations run in a process pool (one task per copy, each walking its closures over the allocation's
cores: tools/ops/capi_fanout_check.py `cores_allowed`); the generators of one copy are serial by nature (seconds of
JSON) and run before its keys. Run by the orchestrator only (AGENTS.md "Lanes": no lane runs anything).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import verify_untangle_demo as VUD  # noqa: E402  (copy_tree, drop_tree, keys_of, moved: one form of each)

#: the generators an edit is followed by (tools/ops/merge_checks.sh's order; verify_untangle_demo's)
GENERATORS = VUD.GENERATORS

#: the libraries holding the whole map core/split_unit_map_families.mojo: those that hold the resolver
#: (core/member_route_resolve.mojo, which routes any family), beside the front. The twelve that held it only for the
#: admission's or the splitters' questions (cluster, kernel, linear, nnlayer, nnmodels, nnscvi, prepsel, prob, series,
#: statfit, statfn, survival) import a map of the families those ask (tools/ops/capi_split.py SPLIT_FAMILY_LEAVES,
#: 2026-12-27), which a new family does not move. Read from the round tables r36 and r37 (unit_files.tsv)
FAMILY_MAP_LIBRARIES = frozenset((
    "decomposition", "evidence", "formats", "lmcausal", "lmtok", "meta", "metricsfn", "nnrt", "prep", "recipe",
    "stats", "trees"))
#: the renderer's libraries (core/member_notice_text.mojo; lane w755, by reading: core/member_state_ops.mojo renders for
#: evidence, metricsfn and recipe, model_selection/meta_admit_search.mojo for meta. trees, decomposition and stats
#: wanted a category or a text only and read core/member_notice_category.mojo; formats, lmcausal and nnrt mint their
#: state outputs through core/member_state_mint.mojo since 2026-12-27, which renders nothing)
NOTICE_TEXT_LIBRARIES = frozenset(("evidence", "meta", "metricsfn", "recipe"))

#: THE CEILINGS: the libraries whose build key a scenario may move (tools/tests/test_untangle_demo.py pins them)
CEILINGS = {
    "param": frozenset(("front", "linear", "evidence")),
    "estimator": frozenset(("front", "linear", "index", "evidence")),
    "family": frozenset(("front", "evidence")),
    "family_unit": FAMILY_MAP_LIBRARIES | {"front", "index"},
    "notice": NOTICE_TEXT_LIBRARIES | {"front"},
}
SCENARIOS = tuple(CEILINGS)

SCHEMA_FILE = "src/core/schema/linear.json"
TABLE_ORDER = "src/core/schema/table_order.txt"  # audit w622a: the table's append-only order
ESTIMATOR = "Ridge"
DEMO_PARAM = {"name": "untangle_demo", "type": "ignored", "default": True, "kind_texts": ["", "", "", "", ""],
              "stage": "fit", "value": "bool",
              "doc": "Accepted and not read: the parameter tools/ops/untangle_demo.py adds in a scratch copy."}
DEMO_ESTIMATOR = "RidgeUntangleDemo"
#: the next free family number: core/member_family_count.mojo's MEMBER_FAMILY_COUNT of this checkout (80 when the demo
#: was written; 81 since the SingleCellData family, lane w630): read, never a second copy
FAMILY_NUMBER = int(re.search(r"^comptime MEMBER_FAMILY_COUNT = (\d+)$", (
    Path(__file__).resolve().parents[2] / "src/core/member_family_count.mojo").read_text(), re.M).group(1))
FAMILY_LEAF = "src/core/member_family_untangle_demo.mojo"
FAMILY_COUNT = "src/core/member_family_count.mojo"
FAMILY_UNIT = "stats"
#: the next free notice code (lane w755: read, never written down; the literal 32 was taken by lane w665's leaf, so the
#: scenario's generator refused it): one past the largest of core/member_notices.mojo and its code leaves
NOTICE_CODE = 1 + max(int(n) for p in sorted((Path(__file__).resolve().parents[2] / "src/core").glob("member_notice*.mojo"))
                      if p.name != "member_notice_category.mojo"
                      for n in re.findall(r"^comptime MEMBER_NOTICE_\w+ = (\d+)", p.read_text(), re.M))
NOTICE_LEAF = "src/core/member_notice_code_untangle_demo.mojo"
NOTICE_TEXT = "src/core/member_notice_text.mojo"
#: the renderer's last import of the record (one line, the demo's anchor)
NOTICE_ANCHOR = ("from core.member_notices import MEMBER_NOTICE_SELF_NO_UNLABELED, MEMBER_NOTICE_SELF_K_BEST"
                 "  # audit w550-a7a")


def _replace_once(tree: Path, rel: str, old: str, new: str) -> None:
    VUD.edit(tree, rel, old, new)  # refused unless OLD is there exactly once


def _schema_edit(tree: Path, change) -> None:
    """Load SCHEMA_FILE, apply `change(doc)` to its JSON, write it back (the generator reads JSON, not its layout)."""
    path = tree / SCHEMA_FILE
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")


def _estimator(doc: dict, name: str) -> dict:
    found = [e for e in doc.get("estimators", []) if e.get("name") == name]
    if len(found) != 1:
        raise SystemExit("untangle_demo: %s holds %d estimators named %s, not one" % (SCHEMA_FILE, len(found), name))
    return found[0]


def edit_param(tree: Path) -> None:
    """One parameter added to one estimator: Ridge's signature and params gain `untangle_demo` (keyword-only, last
    before Mojolearn's own numeric_mode)."""
    def change(doc):
        e = _estimator(doc, ESTIMATOR)
        sig = e["signature"]
        sig.insert(sig.index("numeric_mode") if "numeric_mode" in sig else len(sig), DEMO_PARAM["name"])
        e["params"].append(dict(DEMO_PARAM))
    _schema_edit(tree, change)


def edit_estimator(tree: Path) -> None:
    """One estimator added the way core/schema/table_order.txt says: an internal copy of Ridge under another name,
    written after it in its family's file (the middle of the table) and its name appended to the order file, so it
    takes the next table index and no other estimator's index moves (the LIST moves)."""
    def change(doc):
        e = json.loads(json.dumps(_estimator(doc, ESTIMATOR)))
        e["name"] = DEMO_ESTIMATOR
        e["internal"] = "tools/ops/untangle_demo.py: a scratch copy's added estimator, never a public name"
        at = doc["estimators"].index(_estimator(doc, ESTIMATOR))
        doc["estimators"].insert(at + 1, e)
    _schema_edit(tree, change)
    order = tree / TABLE_ORDER
    text = order.read_text()
    order.write_text(text + ("" if text.endswith("\n") else "\n") + DEMO_ESTIMATOR + "\n")


def edit_family(tree: Path) -> None:
    """One family number added the way core/member_families.mojo's note says: its leaf, and the count raised."""
    leaf = tree / FAMILY_LEAF
    if leaf.exists():
        raise SystemExit("untangle_demo: %s exists already" % FAMILY_LEAF)
    leaf.write_text('# SPDX-License-Identifier: Apache-2.0\n"""The demonstration\'s family (tools/ops/untangle_demo.py)."""'
                    "\n\ncomptime MEMBER_FAMILY_UNTANGLE_DEMO = %d\n"
                    'comptime MEMBER_FAMILY_UNTANGLE_DEMO_NAME = "UntangleDemo"\n' % FAMILY_NUMBER)
    _replace_once(tree, FAMILY_COUNT, "comptime MEMBER_FAMILY_COUNT = %d\n" % FAMILY_NUMBER,
                  "comptime MEMBER_FAMILY_COUNT = %d\n" % (FAMILY_NUMBER + 1))


def edit_family_unit(tree: Path) -> None:
    """The same family, given to a unit of the map (the wiring step that follows the number)."""
    edit_family(tree)
    path = tree / "tools" / "ops" / "capi_units.json"
    m = json.loads(path.read_text())
    units = [u for u in m["units"] if u["unit"] == FAMILY_UNIT]
    if len(units) != 1:
        raise SystemExit("untangle_demo: tools/ops/capi_units.json has no unit %s" % FAMILY_UNIT)
    units[0]["families"].append(FAMILY_NUMBER)
    path.write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n")


def edit_notice(tree: Path) -> None:
    """One notice code added the way core/member_notices.mojo's note says: its leaf, named by the renderer."""
    leaf = tree / NOTICE_LEAF
    if leaf.exists():
        raise SystemExit("untangle_demo: %s exists already" % NOTICE_LEAF)
    leaf.write_text('# SPDX-License-Identifier: Apache-2.0\n"""The demonstration\'s notice (tools/ops/untangle_demo.py)."""'
                    "\n\ncomptime MEMBER_NOTICE_UNTANGLE_DEMO = %d\n" % NOTICE_CODE)
    _replace_once(tree, NOTICE_TEXT, NOTICE_ANCHOR + "\n",
                  NOTICE_ANCHOR + "\nfrom core.member_notice_code_untangle_demo import MEMBER_NOTICE_UNTANGLE_DEMO\n")


EDITS = {"param": edit_param, "estimator": edit_estimator, "family": edit_family, "family_unit": edit_family_unit,
         "notice": edit_notice}


def verdict(name: str, moved_build: list[str]) -> tuple[bool, str]:
    """(passed, the line printed) of one scenario: it fails when a library outside its ceiling moved."""
    ceiling = CEILINGS[name]
    over = sorted(set(moved_build) - ceiling)
    line = "%-12s %2d libraries moved (ceiling %2d): %s" % (name, len(moved_build), len(ceiling),
                                                            ", ".join(moved_build) or "none")
    if over:
        return False, line + "; OVER THE CEILING: " + ", ".join(over)
    if len(moved_build) < len(ceiling):
        line += "; under the ceiling (%s did not move: the ceiling can be lowered)" % ", ".join(
            sorted(ceiling - set(moved_build)))
    return True, line


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenario", action="append", choices=SCENARIOS, help="one scenario (repeatable; default all)")
    ap.add_argument("--target", default="host")
    ap.add_argument("--mode", default="identical")
    ap.add_argument("--keep", default="", help="leave the copies in this directory")
    args = ap.parse_args(argv)
    names = args.scenario or list(SCENARIOS)
    base = Path(args.keep or tempfile.mkdtemp(prefix="untangle_demo_")).resolve()
    trees = {"clean": base / "clean"}
    trees.update({n: base / n for n in names})
    made = []
    failed_edit = {}
    try:
        for tree in trees.values():
            VUD.copy_tree(tree)
            made.append(tree)
        for n in names:
            try:
                EDITS[n](trees[n])
                for gen in GENERATORS:
                    subprocess.run([sys.executable] + gen, cwd=trees[n], check=True, stdout=subprocess.DEVNULL)
            except (SystemExit, subprocess.CalledProcessError) as problem:
                failed_edit[n] = str(problem)
        # every copy at once (each walks over the cores); one task per worker process, so no worker imports the tools
        # of one copy and then computes another copy's keys with them
        with ProcessPoolExecutor(max_workers=len(trees), max_tasks_per_child=1) as pool:
            futures = {k: pool.submit(VUD.keys_of, str(t), args.target, args.mode)
                       for k, t in trees.items() if k not in failed_edit}
            keys = {k: f.result() for k, f in futures.items()}
        report, ok = {}, True
        print("untangle_demo: library build keys, clean HEAD against each routine edit (target %s, mode %s)"
              % (args.target, args.mode))
        for n in names:
            if n in failed_edit:
                ok = False
                print("%-12s EDIT OR GENERATOR FAILED: %s" % (n, failed_edit[n]))
                report[n] = {"failed": failed_edit[n]}
                continue
            got = VUD.moved(keys["clean"], keys[n])["build"]
            passed, line = verdict(n, got)
            ok = ok and passed
            print(line)
            report[n] = {"moved": got, "ceiling": sorted(CEILINGS[n]), "passed": passed}
        (base / "untangle_keys.json").write_text(json.dumps({"keys": keys, "report": report}, indent=1,
                                                            sort_keys=True))
        print("untangle_demo: %s (keys in %s)" % ("PASS" if ok else "FAIL", base / "untangle_keys.json"))
        return 0 if ok else 1
    finally:
        if not args.keep:
            for tree in made:
                VUD.drop_tree(tree)
            shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
