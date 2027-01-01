#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE MEASURED DEMONSTRATION THAT A ROUTINE EDIT REBUILDS FEW LIBRARIES (lane w622-untangle-hubs, 2026-12-21; AGENTS.md
part 5 "Compilation and verification are untangled": "one change, the smallest compile"). The companion of
tools/ops/verify_untangle_demo.py (a verify test edit rebuilds no library), built the same way and from its parts.

Each SCENARIO is one routine edit made in a scratch copy of the checkout, followed by the generators; then the LIBRARY
BUILD KEYS (tools/ops/core_reach.py `library_build_keys`: the front and every unit, what decides a rebuild and makes a
native check stale) of the clean copy and the edited one are compared, and the libraries whose key moved are printed. A
scenario FAILS when a library outside its CEILING moved (the hub came back) or when its
edit cannot be made; fewer than the ceiling is printed as such (the ceiling can then be lowered, with
tools/tests/test_untangle_demo.py, which pins every ceiling).

    bash tools/ops/untangle_demo.sh [--scenario NAME ...] [--health check|write] [--chains FILE] [--copies N]
        [--target host] [--mode identical] [--keep DIR]

THE SCENARIOS AND THEIR CEILINGS (by the lane's reading of the key code; the run measures them):
  param       one parameter added to one estimator (Ridge, linear.json): the linear unit (its rows), and the front and
              evidence, which compile the word of the whole schema (core/member_schema_hash.mojo). Before lane w622 the
              same. (HEALTH `schema` is this edit, with the verify groups it runs again.)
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
  device_op   one operation of the resident store added (a leaf, core/xp_dev_<topic>.mojo, the count leaf raised, and
              its shape a row of the answering store's schema, x_prep/store_transport_schema.mojo): the prep unit, which
              owns the store. Before lane w1371: every library (core/transport_abi.mojo, which all of them compile, held
              the number, the shape and the count).

THE EXAMPLE EDITS OF docs/ARCHITECTURE.md (lane w1111, 2026-12-29): HEALTH below, one scenario a row of that file's last
table, measured by the same keys:
  ridge, schema, distribution, fft_rule, verify_test, fixture, fast_kernel, language
Each prints the libraries rebuilt and how many of them are unrelated to the edit, and the verify groups invalidated (a
unit's verify row, keyed as the evidence table keys it: its verify key and the product keys of the units its lanes run
in through a seam) and how many of them are unrelated. "Unrelated" is stated per edit beside it (HEALTH `related`): a
library that is not of the family that owns the edit, a group that is not of that family, names nothing of it and, for
the fixture, does not read it.
AND THE TESTS (lane w1114): how many verify TESTS a column runs again, counted by each one's own key (`test_key`): the digest
of its own data, the front, and the units whose libraries the process that last answered it OPENED, read from the CPU
column's record in the tree (docs/tests/latest/release/core-verify/cpu.record.json.gz; tools/release_changed.py THE TESTS OF
A CHANGED UNIT). A test with no such record, or changed since, counts by every library its unit's tests could run in, which
is nearly all of them (the front reaches the evidence unit for every test, and that one compiles the seam that asks any
unit for a function's row). Until a column of this form is recorded no test has one, and the record says NOT MEASURED in
words and "-" for each count of tests (NOT_MEASURED), never the groups' tests as if they had been measured.
WHAT THE GROUPS' COUNT IS (lane w1427, by reading). A group's key holds every unit its tests COULD run in: the front
calls the evidence unit and the neural stack units for any test, those hold the two split forms that name nearly every
unit (capi/split/front/core/function_schema_rows.mojo, capi/split/front/autograd/rule_rows.mojo), and so an edit of any
family's unit moves every group. It is the WORST CASE, which is what runs where no recorded column says what a unit's
process opened; with such a record a unit whose key moved by its reach alone keeps its verdict (tools/release_changed.py
WHAT THE LANES OPENED; tools/ops/verdict_table.py `opened_key`), and the tests' counts above are the measure. The reach
is not narrowed by reasoning: the front runs every test and its own code makes classes of other families by name
(core/onnx_ml_import.mojo, core/attribute_made.mojo, core/archive_member_entry.mojo), and the rule door answers a name
from a unit its text chooses (rule_rows.mojo `_beside`); which test does either is known when it runs. What IS cut in
the keys is what a library reads of a module of words (tools/ops/mojo_words.py; HEALTH `abi_word`), and an edit of the
call core is related to every group (`Example.every_group`).
    bash tools/ops/untangle_demo.sh --health write   the counts, into docs/ARCHITECTURE_HEALTH.tsv (never edited by hand)
    bash tools/ops/untangle_demo.sh --health check   the same measured again: exit 1 with a line "HEALTH ..." for a count
                                                     over its recorded one (tools/ops/merge_checks.sh `health`); a
                                                     growth that is meant is written and committed with its change. A
                                                     tree that never had a record: "no record", exit 0
    ... --chains FILE                                per library and group that moved, the first import that brings the
                                                     changed file in from another directory, and the whole chain
AND THE OTHER DIRECTION (audit w1111a): each edit also says what it MUST move (HEALTH `libraries`, `groups`): the library
that compiles the edited code, the groups that run it, every group whose tests read the fixture. One that stays still is
a key that misses what a library or a group reads, so stale evidence would be taken: a line "HEALTH ... KEY MISSES",
exit 1, whatever the record says.

WHAT IS MEASURED is this checkout as it stands, uncommitted edits included (`carry`), after the generators.

WHAT A CHECK COSTS (audit w1111a; was a new checkout of 0.7 GB and every file scanned for each of eight key sets, at every
merge). One scratch copy is KEPT (`kept_tree`, beside the caches, shared by the worktrees of this repository) and moved to
the commit by git, which writes only the files that differ; the scan of each Mojo file for its code is kept by the
file's bytes (`remember_digests`), so a run scans the files that changed since the last; and a check of a tree whose
sources, tools and verify data are those of the last check answers from its counts. The keys are always the real tools'
(core_reach.tree_facts, capi_split.verify_keys), run in the copy: there is no second computation of a key here.

PARALLEL PLAN: the scenarios are independent and run on `--copies` scratch copies side by side, the kept one first (default:
a quarter of the cores, as far as the free disk holds them, 2 GB each; the merge check gives 1: the laptop runs one job
at a time). A copy is used for one scenario after another and brought back to the clean state between them, so eight
scenarios do not take eight checkouts. The clean keys come first, because every scenario is compared with them. One key computation
walks its closures over the allocation's cores (tools/ops/capi_fanout_check.py `cores_allowed`) in a process of its own,
so no process imports the tools of one copy and then computes another copy's keys with them; the generators of one copy
are serial by nature (seconds of JSON). Run by the orchestrator only (AGENTS.md "Lanes": no lane runs anything).
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Callable, NamedTuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import verify_untangle_demo as VUD  # noqa: E402  (copy_tree, drop_tree, edit, moved: one form of each)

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
    # lane w1371, by reading: x_prep/store_transport_schema.mojo is imported by the store's two entries
    # (x_prep/store_transport_device.mojo, x_prep/transport_device.mojo), which the prep unit's root compiles and the
    # front reaches only through split forms (core/seam_store.mojo, x_prep/seam_prep.mojo)
    "device_op": frozenset(("prep",)),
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
#: lane w1371: the next free number of the resident store's operations, core/xp_dev_count.mojo's XP_DEV_OPERATION_END of
#: this checkout (read, never a second copy), the demonstration's leaf, and the answering store's schema with the two
#: lines the edit stands behind (its last import and the refusal that ends `xp_dev_schema`)
XP_DEV_COUNT = "src/core/xp_dev_count.mojo"
XP_DEV_NUMBER = int(re.search(r"^comptime XP_DEV_OPERATION_END = (\d+)$", (
    Path(__file__).resolve().parents[2] / XP_DEV_COUNT).read_text(), re.M).group(1))
XP_DEV_LEAF = "src/core/xp_dev_untangle_demo.mojo"
XP_DEV_SCHEMA = "src/x_prep/store_transport_schema.mojo"
XP_DEV_ANCHOR = "from core.xp_dev_votes import SLOT_VOTE_HEAD, SLOT_VOTE_MEMBER, XP_DEV_VOTED\n"
XP_DEV_END = '    raise Error("x_prep transport ABI: unknown operation " + String(op))\n'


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


def edit_device_op(tree: Path) -> None:
    """One operation of the resident store added the way core/transport_abi.mojo's note says: its leaf, the count leaf
    raised, and its shape a row of the answering store's schema."""
    leaf = tree / XP_DEV_LEAF
    if leaf.exists():
        raise SystemExit("untangle_demo: %s exists already" % XP_DEV_LEAF)
    leaf.write_text('# SPDX-License-Identifier: Apache-2.0\n"""The demonstration\'s operation (tools/ops/untangle_demo.py)."""'
                    "\n\ncomptime XP_DEV_UNTANGLE_DEMO = %d\n" % XP_DEV_NUMBER)
    _replace_once(tree, XP_DEV_COUNT, "comptime XP_DEV_OPERATION_END = %d\n" % XP_DEV_NUMBER,
                  "comptime XP_DEV_OPERATION_END = %d\n" % (XP_DEV_NUMBER + 1))
    _replace_once(tree, XP_DEV_SCHEMA, XP_DEV_ANCHOR,
                  XP_DEV_ANCHOR + "from core.xp_dev_untangle_demo import XP_DEV_UNTANGLE_DEMO\n")
    _replace_once(tree, XP_DEV_SCHEMA, XP_DEV_END,
                  "    if op == XP_DEV_UNTANGLE_DEMO:\n        return (0, 1)\n" + XP_DEV_END)


EDITS = {"param": edit_param, "estimator": edit_estimator, "family": edit_family, "family_unit": edit_family_unit,
         "notice": edit_notice, "device_op": edit_device_op}


# ---------------------------------------------------------------- THE EXAMPLE EDITS (module note)

RIDGE_FILE, RIDGE_OLD, RIDGE_NEW = ("src/x_linear/ridge.mojo", "fa(ld(fw, mm + j * d + j), alpha)",
                                    "fa(alpha, ld(fw, mm + j * d + j))")
#: the derivative of irfft's pass (x_fft/fft_rule.mojo THE NUMBERS): the interior terms' weight
FFT_FILE, FFT_OLD, FFT_NEW = ("src/x_fft/fft_rule.mojo", "1.0, 1.0, 2.0,  # irfft's pass", "1.0, 1.0, 4.0,  # irfft's pass")
FAST_FILE, FAST_OLD, FAST_NEW = "src/x_linear/huber_fast.mojo", "comptime HF_TRIES = 40\n", "comptime HF_TRIES = 41\n"
#: the conformance fixture the `fixture` scenario changes, and its edit (its y's last value)
FIXTURE = "fields"
FIXTURE_FILE = "tools/ops/gen_member_schema.py"
FIXTURE_OLD = '"fields": {"rows": 3, "cols": 12, "x": list(shared), "y": [0.0, 1.0, 2.0]'
FIXTURE_NEW = '"fields": {"rows": 3, "cols": 12, "x": list(shared), "y": [0.0, 1.0, 4.0]'
#: the added distribution is a law added later (core/law_codes.mojo THE LAWS ADDED LATER, lane w1434) with this one's words: its
#: schema files, one of its case rows, its code, its name, its row in each operation list, and a body where a later law's stands
LAW, NEW_LAW = "wrapcauchy", "untangledemo"
LAW_SCHEMAS = ("src/core/schema/functions/stats_%s.json", "src/core/schema/functions/stats_%s_fit.json")
LAW_CASES = "src/capi/tests/function_conformance_stats_laws.json"
NEW_LAW_CASES = "src/capi/tests/function_conformance_untangle_demo.json"
LAW_CODES, LAW_BODY, LAW_RULES = ("src/core/law_codes.mojo", "src/core/law_last.mojo",
                                  "src/metricsfn/rules_laws_table.mojo")
LAW_NAMES, LAW_MOMENTS = "src/core/law_later.mojo", "src/core/law_moments_last.mojo"
#: the operation lists (file, prefix), each with the operations a law adds: (the code of its first at law code 0, the codes from one
#: law to the next, the methods' names in order, the words they hold)
LAW_LISTS = (("src/core/special_tails_entry.mojo", "SPECIAL_TAILS", 32, 8,
              ("cdf", "sf", "ppf", "isf", "pdf", "logpdf", "logcdf", "logsf"), "-"),
             ("src/core/stats_dist_entry.mojo", "STATS_DIST", 0, 16,
              ("mean", "var", "std", "median", "support", "interval", "stats", "moment", "entropy", "expect", "rvs"), "-"),
             ("src/x_prep/stats_fit_entry.mojo", "SF_FN", 0, 1, ("fit",), "f0 floc fscale"),
             ("src/x_prep/stats_fit_entry.mojo", "SF_FN", 256, 1, ("nnlf",), "-"))
#: core/law_codes.mojo's ST_LATER, and the code a schema row counts its law's from (ST_MORE: the fit's row holds the law's own)
LAW_LATER_CODE, LAW_ROW_FIRST = 130, 13
LAW_RULES_END = '"""\n\ncomptime MASS_RULES: StaticString = """\n'
#: the added verify test is this one with another max_iter, in a file of its own
TEST_FILE, TEST_NAME = VUD.DEFAULT_FILE, "identity.x-lasso-lars-cv"
NEW_TEST_FILE, NEW_TEST_NAME = "src/core/schema/verify_lanes.d/untangle_demo.json", "identity.untangle-demo"
TEMPLATE_FILE = "tools/ops/adapter_templates/untangle_demo_template.py"
TEMPLATES_FILE, TEMPLATES_ANCHOR = "tools/ops/gen_adapters.py", "TEMPLATES[descriptions.LANG] = descriptions\n"


def edit_ridge(tree: Path) -> None:
    """Ridge's arithmetic: the penalty's addition to the Gram matrix's diagonal, its operands exchanged."""
    _replace_once(tree, RIDGE_FILE, RIDGE_OLD, RIDGE_NEW)


def edit_distribution(tree: Path) -> None:
    """A distribution added as a later law is (lane w1434): its schema rows (the methods, the fit) with their worked cases, the
    laws' count raised by one, its name, its operations, a body and a moment in the last group's files, its derivatives' row.
    (Until then the example raised no count and put its body beside the maps, where no law can be added.)"""
    names = re.search(r'^comptime LATER_LAW_NAMES = "([^"]*)"$', (tree / LAW_NAMES).read_text(), re.M)
    if names is None:
        raise SystemExit("untangle_demo: %s states no LATER_LAW_NAMES" % LAW_NAMES)
    later = names.group(1).split()
    code = LAW_LATER_CODE + len(later)
    _replace_once(tree, LAW_NAMES, names.group(0), 'comptime LATER_LAW_NAMES = "%s"' % " ".join(later + [NEW_LAW]))
    _replace_once(tree, LAW_CODES, "comptime LAW_COUNT = LAW_LATER%s\n" % (" + %d" % len(later) if later else ""),
                  "comptime LAW_UNTANGLE_DEMO = LAW_LATER + %d\ncomptime LAW_COUNT = LAW_LATER + %d\n" % (
                      len(later), len(later) + 1))
    for rel, own in zip(LAW_SCHEMAS, (code - LAW_ROW_FIRST, code)):
        text, found = re.subn(r'"code": \d+', '"code": %d' % own, (tree / (rel % LAW)).read_text().replace(LAW, NEW_LAW))
        if found != 1:
            raise SystemExit("untangle_demo: %s holds %d codes, not one" % (rel % LAW, found))
        (tree / (rel % NEW_LAW)).write_text(text)
    for rel, prefix, first, stride, methods, words in LAW_LISTS:
        rows = "".join(";%d %s.%s %s" % (first + stride * code + i, NEW_LAW, method, words) for i, method in enumerate(methods))
        text, found = re.subn(r'^((?:# )?comptime %s_OPERATIONS = "[^"]*)"' % prefix, lambda m: m.group(1) + rows + '"',
                              (tree / rel).read_text(), flags=re.M)
        if found != 1:
            raise SystemExit("untangle_demo: %s holds %d lists %s_OPERATIONS, not one" % (rel, found, prefix))
        (tree / rel).write_text(text)
    rows = [d for d in json.loads((tree / LAW_CASES).read_text())["distributions"] if d.get("name") == LAW]
    if len(rows) != 1:
        raise SystemExit("untangle_demo: %s holds %d rows of %s, not one" % (LAW_CASES, len(rows), LAW))
    (tree / NEW_LAW_CASES).write_text(json.dumps(
        {"source": "tools/ops/untangle_demo.py: the added distribution's cases, those of %s" % LAW,
         "distributions": [dict(rows[0], name=NEW_LAW)]}, indent=1) + "\n")
    for rel, more in ((LAW_BODY, "\n\n@always_inline\ndef _untangle_demo_low(x: D64, c: D64) -> D64:\n    return x\n"),
                      (LAW_MOMENTS, "\n\n@always_inline\ndef _untangle_demo_mean(c: D64) -> D64:\n    return c\n")):
        with open(tree / rel, "a") as fh:
            fh.write(more)
    _replace_once(tree, LAW_RULES, LAW_RULES_END, NEW_LAW + "||-X|\n" + LAW_RULES_END)


def edit_fft_rule(tree: Path) -> None:
    """The derivative rule of irfft: a weight of its reverse steps."""
    _replace_once(tree, FFT_FILE, FFT_OLD, FFT_NEW)


def edit_verify_test(tree: Path) -> None:
    """One verify test added, in a file of its own."""
    lanes = [x for x in json.loads((tree / TEST_FILE).read_text())["lanes"] if x.get("lane") == TEST_NAME]
    if len(lanes) != 1:
        raise SystemExit("untangle_demo: %s holds %d tests named %s, not one" % (TEST_FILE, len(lanes), TEST_NAME))
    test = dict(lanes[0], lane=NEW_TEST_NAME, construct=dict(lanes[0]["construct"], max_iter=17))
    (tree / NEW_TEST_FILE).write_text(json.dumps(
        {"source": "tools/ops/untangle_demo.py: a scratch copy's added verify test", "lanes": [test]}, indent=1) + "\n")


def edit_fixture(tree: Path) -> None:
    """One value of one conformance fixture."""
    _replace_once(tree, FIXTURE_FILE, FIXTURE_OLD, FIXTURE_NEW)


def edit_fast_kernel(tree: Path) -> None:
    """A constant of a `fast`-only fit (a marked module: tools/ops/fast_only_lint.py)."""
    _replace_once(tree, FAST_FILE, FAST_OLD, FAST_NEW)


def edit_language(tree: Path) -> None:
    """A language package: its template, its line in the generator and a file of its own directory."""
    (tree / TEMPLATE_FILE).write_text('"""A language added in a scratch copy (tools/ops/untangle_demo.py)."""\n'
                                      'LANG = "untangledemo"\n\n\ndef render(manifest, conformance):\n    return {}\n')
    _replace_once(tree, TEMPLATES_FILE, TEMPLATES_ANCHOR, TEMPLATES_ANCHOR
                  + "from adapter_templates import untangle_demo_template  # noqa: E402\n"
                  + "TEMPLATES[untangle_demo_template.LANG] = untangle_demo_template\n")
    (tree / "untangledemo").mkdir()
    (tree / "untangledemo" / "package.txt").write_text("a language package\n")


#: lane w1185, after tools/ops/abi_split_apply.py: a word of a topic, a body behind the store's table, a family's own word
#: of what it reads from slots, a family's own refusal
ABI_TOPIC, ABI_WORD = "src/core/abi/abi_series.mojo", "\ncomptime MEMBER_UNTANGLE_DEMO = 1\n"
BODY_FILE, BODY_OLD, BODY_NEW = "src/x_prep/device_door.mojo", "max(words, 1)", "max(1, words)"
READS_FILE = "src/kernel_methods/kernel_ridge_member.mojo"
READS_OLD = "call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_SQUARE"
READS_NEW = "call[].reads = MEMBER_READS_SQUARE | MEMBER_READS_Y_COLUMNS"
GUARD_FILE, GUARD_OLD = "src/core/experiment_guards_prep.mojo", "    return True\n"
GUARD_NEW = '    comptime assert not is_defined["MOJOLEARN_UNTANGLE_DEMO"](), "removed"\n' + GUARD_OLD
#: (audit w1185a) a statement of a body of the host door, which the front alone compiles (core/host_door_words.mojo)
HOST_DOOR_FILE = "src/core/member_host_door.mojo"
HOST_DOOR_OLD, HOST_DOOR_NEW = "return 1 if cols == 1 else 2", "return 2 if cols != 1 else 1"


def edit_door_body(tree: Path) -> None:
    """A statement of a body of the host door: a rank read with its test turned round."""
    _replace_once(tree, HOST_DOOR_FILE, HOST_DOOR_OLD, HOST_DOOR_NEW)


def edit_abi_word(tree: Path) -> None:
    """One word added to one topic of the member interface."""
    with open(tree / ABI_TOPIC, "a") as fh:
        fh.write(ABI_WORD)


def edit_device_body(tree: Path) -> None:
    """A statement of a body behind the store's table."""
    _replace_once(tree, BODY_FILE, BODY_OLD, BODY_NEW)


def edit_reads_row(tree: Path) -> None:
    """What one family says of its reads from slots."""
    _replace_once(tree, READS_FILE, READS_OLD, READS_NEW)


def edit_guard(tree: Path) -> None:
    """One refusal of one family."""
    _replace_once(tree, GUARD_FILE, GUARD_OLD, GUARD_NEW)


def _of_the_laws(unit: str) -> bool:
    """The units of the distributions' tables, loops and kernels (tools/ops/capi_units.json: dists .., tails .., laws,
    statfn, statfit, stage .. and launch ..), the front, which finds a function by its path, and (lane w1427, by the
    importers of core/law_codes.mojo) the two units that take ANY law by its code, so that an added law is one more law
    they answer for: pce (pce/pulls.mojo, pce/recurrence.mojo: `law_code`, `law_row`, `law_shape_count`,
    `is_further_law`) and sampling (sampling/density.mojo > core/dist_law_words.mojo `law_parse`).
    Since lane w1434 an added law moves nine of them and the front alone (tools/tests/test_untangle_demo.py THE ADDED LAW): a
    file that asks whether a number can be a law's code reads ST_DIST_ROOM, which no law moves."""
    return unit in ("front", "pce", "sampling") or unit.startswith(
        ("dists", "tails", "laws", "statfn", "statfit", "stage", "launch"))


class Example(NamedTuple):
    """One example edit: its row's words in docs/ARCHITECTURE.md, the edit, whether the generators follow it, RELATED, the
    units of the family that owns it (module note: what "unrelated" counts from), and what it must move (module note AND
    THE OTHER DIRECTION): LIBRARIES that compile the edited code, GROUPS whose tests run it. EVERY_GROUP (lane w1427): the
    edit is of the call core (the host door, which runs every test; the resident store, through which the device arrays
    of any test pass): every group's key must hold that code, so no group and no test is unrelated to it. Counting them
    unrelated said that the key was too wide where it is as wide as it has to be."""
    words: str
    make: Callable
    generate: bool
    related: Callable
    libraries: tuple = ()
    groups: tuple = ()
    every_group: bool = False


HEALTH = {
    "ridge": Example("Change Ridge's arithmetic", edit_ridge, False, lambda u: u == "linear", ("linear",), ("linear",)),
    # lane w1113: the word of the whole schema moves with it (core/member_schema_hash.mojo), in the front and in evidence:
    # both are rebuilt, and no group runs for it (capi_split.py KEY_SCHEMA_MODULE)
    "schema": Example("Add a parameter to Ridge", edit_param, True, lambda u: u == "linear", ("front", "linear"),
                      ("linear",)),
    # (the front finds a function by its path; the units of the last group's laws: its methods' tables, the objects, its fit)
    "distribution": Example("Add a statistical distribution", edit_distribution, True, _of_the_laws,
                            ("front", "tailslast", "distslast", "laws", "statfit"), ("tailslast", "distslast", "statfit")),
    # the rule belongs to the transform's family and is compiled by its unit (lane w1119: it was in every neural unit that holds
    # a tape): a neural unit that holds it is counted. A session differentiates through it, asked by the rule door, so the
    # sessions' tests run again with the family's own
    "fft_rule": Example("Change an FFT derivative rule", edit_fft_rule, False, lambda u: u == "signal", ("signal",),
                        ("nnsession", "signal")),
    "verify_test": Example("Add a verify test", edit_verify_test, True, lambda u: u == "linear", (), ("linear",)),
    # (what it must move is read from the tables: every group whose tests name it, `health_missed`)
    "fixture": Example("Change one fixture", edit_fixture, True, lambda u: False),
    "fast_kernel": Example("Change a `fast` kernel", edit_fast_kernel, False, lambda u: False),
    "language": Example("Add a language package", edit_language, False, lambda u: False),
    # (lane w1185: the libraries that import the topic, a forecaster's flags, were what it reached: 12, the front among
    # them, so every verify group. Lane w1427: the topic is a module of words, which a key reads by the names a
    # library's files import from it, tools/ops/mojo_words.py; a word nobody reads yet is in no library's key, so this
    # edit must move nothing, and whatever it does move is unrelated. The file that first reads the word moves with
    # its own libraries, as any edited file does: tools/tests/test_core_reach.py holds both directions)
    "abi_word": Example("Add a word to one topic of the member interface", edit_abi_word, False, lambda u: False),
    # (lane w1427: unit prep holds the resident store, which the front asks for the device arrays of any test,
    # capi/split/front/core/seam_store.mojo: the device transport is the call core's, every group is related)
    "device_body": Example("Change a device I/O body", edit_device_body, False, lambda u: u == "prep", ("prep",),
                           every_group=True),
    "reads_row": Example("Say that one family reads one more thing from a slot", edit_reads_row, False,
                         lambda u: u == "kernel", ("kernel",)),
    # (audit w1185a: a split front asserts no family's refusals, core/guards_gathered.mojo; the family's units do)
    "guard": Example("Refuse one family's removed experiment", edit_guard, False,
                     lambda u: u.startswith("prep"), ("prep", "prepfn", "prepsel")),
    # (audit w1185a: every other library calls the door's bodies through the entry its states' records keep; a
    # library counted here beside the front still imports the door: tools/ops/abi_split_apply.py --matrix names
    # the file. Lane w1427: the front runs and judges every test, capi_split.verify_keys `common`: every group is related)
    "door_body": Example("Change a body of the host door", edit_door_body, False, lambda u: u == "front",
                         ("front",), every_group=True),
}
HEALTH_FILE = "docs/ARCHITECTURE_HEALTH.tsv"
HEALTH_COUNTS = ("libraries", "libraries_unrelated", "groups", "groups_unrelated", "tests", "tests_unrelated")
#: free disk a scratch copy needs, bytes (a checkout is about 0.7 GB; its staged tree beside it)
COPY_BYTES = 2 << 30


# ---------------------------------------------------------------- the scratch copies

def _git(tree: Path, *words: str) -> str:
    return subprocess.run(["git", "-C", str(tree), *words], check=True, stdout=subprocess.PIPE).stdout.decode()


def carry(src: Path, dst: Path) -> list[str]:
    """What the checkout SRC holds beside its HEAD (edits, new files, deletions; nothing git ignores), brought into DST,
    a copy of that HEAD. The paths."""
    names = sorted(set(_git(src, "diff", "--name-only", "-z", "HEAD").split("\0"))
                   | set(_git(src, "ls-files", "-o", "--exclude-standard", "-z").split("\0")) - {""})
    for rel in filter(None, names):
        if (src / rel).is_file():
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / rel, dst / rel)
        else:
            (dst / rel).unlink(missing_ok=True)
    return [n for n in names if n]


def run_generators(tree: Path) -> None:
    for gen in GENERATORS:
        r = subprocess.run([sys.executable] + gen, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            raise SystemExit("%s: exit %d: %s" % (gen[0], r.returncode, " | ".join(
                r.stdout.decode(errors="replace").strip().splitlines()[-4:])))


def keep_state(tree: Path) -> None:
    """The copy's present state is its clean one (`back`): kept in its own index, no commit."""
    _git(tree, "add", "-A")


def back(tree: Path) -> None:
    """The copy as `keep_state` left it."""
    _git(tree, "checkout", "-q", "--", ".")
    _git(tree, "clean", "-fdq")


#: what the keys are made of: a change anywhere else moves none (`state_of`)
KEYED_PATHS = ("src", "tools", "python_capi", "adapters", "pixi.toml", "pixi.lock",
               "docs/tests/latest/release/core-verify/cpu.record.json.gz")   # (what each test's last run opened)


def kept_tree() -> Path:
    """The kept scratch copy (module note WHAT A CHECK COSTS): $MOJOLEARN_UNTANGLE_TREE, else a directory of the user's
    cache named for this repository. Beside it: .lock, .digests.json, .counts.json."""
    given = os.environ.get("MOJOLEARN_UNTANGLE_TREE")
    if given:
        return Path(given).resolve()
    common = Path(REPO, _git(REPO, "rev-parse", "--git-common-dir").strip()).resolve()
    name = "untangle-tree-" + hashlib.sha256(str(common).encode()).hexdigest()[:8]
    cache = Path.home() / ".cache" / "mojolearn"
    # the cache directory may be a link to a volume that is not mounted (found 2026-12-30: a broken link stopped the
    # health check): then the copy lies in a sibling directory of the cache that needs no link
    if cache.is_symlink() and not cache.exists():
        cache = Path.home() / ".cache" / "mojolearn-untangle"
    return cache / name


def beside(tree: Path, what: str) -> Path:
    return tree.with_name(tree.name + what)


@contextlib.contextmanager
def held(tree: Path):
    """The kept copy TREE for this process alone (two worktrees' checks take turns)."""
    tree.parent.mkdir(parents=True, exist_ok=True)
    with open(beside(tree, ".lock"), "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield tree


def bring(tree: Path) -> None:
    """The kept copy TREE at this checkout's HEAD, clean: moved there by git (only the files that differ are written; a
    run that was stopped in the middle of an edit is undone the same way), or made when there is none or it is broken."""
    if (tree / ".git").exists():
        try:
            _git(tree, "reset", "-q", "--hard", _git(REPO, "rev-parse", "HEAD").strip())
            _git(tree, "clean", "-fdxq")  # (-x: the sources a build writes are of this commit too)
            VUD.build_sources(tree)
            return
        except subprocess.CalledProcessError as problem:
            print("untangle_demo: the kept copy %s is made again (%s)" % (tree, problem))
            VUD.drop_tree(tree)
    VUD.copy_tree(tree)


def state_of(repo: Path) -> str:
    """sha256 over what the keys are made of in the checkout REPO (KEYED_PATHS): the commit's tree ids, then each file
    that is not the commit's (edited, new or removed) by its bytes."""
    h = hashlib.sha256(_git(repo, "ls-tree", "HEAD", "--", *KEYED_PATHS).encode())
    changed = (_git(repo, "diff", "--name-only", "-z", "HEAD", "--", *KEYED_PATHS)
               + _git(repo, "ls-files", "-o", "--exclude-standard", "-z", "--", *KEYED_PATHS))
    for rel in sorted(set(filter(None, changed.split("\0")))):
        h.update(rel.encode() + b"\0" + (hashlib.sha256((repo / rel).read_bytes()).digest() if (repo / rel).is_file()
                                         else b"-"))
    return h.hexdigest()


def copies_for(scenarios: int, base: Path) -> int:
    """How many copies run side by side (module note PARALLEL PLAN)."""
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count() or 1
    return max(1, min(scenarios, cores // 4, int(shutil.disk_usage(base).free // COPY_BYTES)))


# ---------------------------------------------------------------- the keys of one copy

def crossing(links: list[str]) -> tuple[str, str]:
    """(importer, imported): the first import of a chain that enters the last file's top directory from outside it, or
    the chain's last import when none does."""
    home = links[-1].split("/")[0]
    for a, b in zip(links, links[1:]):
        if b.split("/")[0] == home and a.split("/")[0] != home:
            return a, b
    return (links[-2], links[-1]) if len(links) > 1 else (links[0], links[0])


def chain_rows(reach, stage: Path, adj: dict, roots: dict, before: dict, after: dict) -> dict[str, list[str]]:
    """{library: [the changed file nearest its root, the crossing import as "importer:line -> imported", the chain]} for
    each library whose key holds a file of another digest than BEFORE ({library: {file: digest}})."""
    out = {}
    for name, root in roots.items():
        was, now = before.get(name, {}), after.get(name, {})
        changed = {f for f in set(was) | set(now) if was.get(f) != now.get(f)}
        if not changed:
            continue
        order, parent = reach.bfs(adj, root)
        nearest = next((f for f in order if f in changed), None)
        if nearest is None:
            out[name] = [min(changed), "-", "the library no longer holds it"]
            continue
        links = reach.chain(parent, nearest)
        a, b = crossing(links)
        out[name] = [nearest, "%s:%d -> %s" % (a, reach.import_line(stage, a, b), b), " > ".join(links)]
    return out


def group_key(row: dict, product: dict) -> str:
    """The key of a unit's verify row as the evidence table keys it (tools/ops/verdict_table.py `verify_key`): its verify
    key, and the product keys of the units its lanes run in through a seam."""
    text = json.dumps([row["key"], sorted((u, product.get(u, "-")) for u in row["seam_reach"])])
    return hashlib.sha256(text.encode()).hexdigest()


def test_key(rows: dict, unit: str, part: str, opened: list | None) -> str:
    """The key of one test's verdict as a column decides it (tools/release_changed.py THE TESTS OF A CHANGED UNIT), from
    sources: the digest PART of its own data, the front, its unit's product key and that of each unit whose library the
    process that last answered it OPENED (None, or a unit there is not: no record), else of every one its unit could run in."""
    row = rows[unit]
    held = row.get("held") or {}

    def product(u):
        # (lane w1435: another unit's library that compiles the function directory counts by its key as THIS unit's
        # tests read it, where the keys say it: tools/release_changed.py A LIBRARY HELD BY ITS KEY FOR A UNIT)
        return "%s %s" % (u, held.get(u) if u != unit and held.get(u) else rows[u]["product_key"])
    if opened is None or not set(opened) <= set(rows):
        run = [row["run_key"]] + [product(u) for u in sorted({unit, *row["seam_reach"]} & set(rows))]
    else:
        run = [product(u) for u in sorted({unit, *opened})]
    return hashlib.sha256("\n".join([part, row["front_key"]] + run).encode()).hexdigest()


def remember_digests(core_reach, path: Path) -> Callable:
    """core_reach.code_items (the one reading of a Mojo file's code for a key) answering a file it has read before, by the
    sha256 of its bytes and its name, from the record at PATH; a file it has not is read by the real function. The
    record is of one reader (mojo_code.py's own bytes). Returns the function that writes the record: the files asked for
    since, no other, so it does not grow. The files are read side by side."""
    reader = hashlib.sha256(Path(core_reach.mojo_code.__file__).read_bytes()).hexdigest()
    try:
        kept = json.loads(path.read_text())
    except (OSError, ValueError):
        kept = {}
    known = dict(kept.get("digests") or {}) if kept.get("reader") == reader else {}
    asked, real = {}, core_reach.code_items

    def code_items(items, workers):
        items = [(name, str(p)) for name, p in items]
        with ThreadPoolExecutor(max_workers=max(1, int(workers or 1))) as pool:
            keys = ["%s %s" % (sha, name) for (name, _p), sha in zip(items, pool.map(
                lambda item: hashlib.sha256(Path(item[1]).read_bytes()).hexdigest(), items))]
        new = {key: item for key, item in zip(keys, items) if key not in known}
        known.update(zip(new, (digest for _name, digest in real(list(new.values()), workers))))
        asked.update((key, known[key]) for key in keys)
        return [(name, known[key]) for (name, _p), key in zip(items, keys)]
    core_reach.code_items = code_items

    def write():
        part = path.with_name("%s.%d.part" % (path.name, os.getpid()))
        part.write_text(json.dumps({"reader": reader, "digests": asked}))
        os.replace(part, path)
    return write


def facts_of(tree: str, target: str, mode: str, before: dict | None = None, digests: str = "") -> dict:
    """The keys of the checkout at TREE, by its own tools, in a process of its own: "build" {library: build key} (the
    keys core_reach.library_build_keys gives, from one staging that also answers the chains), "paths" {library: {file:
    digest}}, "groups" {unit with verify tests: `group_key`}, "reaches" and "runs" {unit: the units its tests name
    classes of, the units its lanes can run in}, "reads" {unit: the fixtures its tests name}, "tests" {"<unit>: <test>":
    `test_key`}, "named" {the same: its unit and those its rows name}, "readers" (the tests that read FIXTURE), "recorded"
    (how many tests have a record of what they opened); with BEFORE, the clean
    copy's facts, "chains" (`chain_rows`). DIGESTS: the record of `remember_digests`, written by the clean copy's run."""
    sys.path[:0] = [str(Path(tree) / "tools" / "ops"), str(Path(tree) / "tools")]
    import capi_split
    import core_reach
    import verify_data
    write_digests = remember_digests(core_reach, Path(digests)) if digests else None
    m = capi_split.load_map()
    flags = capi_split.target_flags(target, mode)
    workers = capi_split.fanout.cores_allowed()
    stage = Path(tempfile.mkdtemp(prefix="untangle_facts_")).resolve()
    out: dict = {}
    try:
        roots = capi_split.stage(m, stage)
        adj = core_reach.import_graph(stage, [r for _, r in roots], workers)
        keys, _closures, _seams = core_reach.tree_facts(
            stage, roots, core_reach.build_common(target, mode, flags), workers, adj,
            skip=capi_split.identical_key_skip(stage, mode, flags), raw=bool(core_reach.raw_flags(flags)))
        out["build"] = {name: v["key"] for name, v in keys.items()}
        out["paths"] = {name: v["paths"] for name, v in keys.items()}
        if before is not None:
            out["chains"] = chain_rows(core_reach, stage, adj, dict(roots), before["paths"], out["paths"])
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    rows = capi_split.verify_keys(m, target, mode, flags)
    index = verify_data.index(capi_split.verify_models())
    units = [u for u in index["tables"] if u in rows]
    out["product"] = {u: row["product_key"] for u, row in rows.items()}
    out["groups"] = {u: group_key(rows[u], out["product"]) for u in units}
    out["reaches"] = {u: list(rows[u]["reaches"]) for u in units}
    out["runs"] = {u: list(rows[u]["seam_reach"]) for u in units}
    names = [raw.split(b"\n", 1)[0].decode() for raw in index["fixtures"]]
    out["reads"] = {u: sorted(names[k] for k in which) for u, which in verify_data.fixture_reads(index).items()}
    out["readers"] = sorted("%s: %s" % x for x in verify_data.tests_reading(index, names.index(FIXTURE))
                            if x[0] in rows) if FIXTURE in names else []
    import release_changed   # (tools/: the reader of a column's record)
    record = release_changed.tree_record("cpu", tree)
    prior = release_changed.load_record(record) if record else None
    out["tests"], out["named"], out["recorded"] = {}, {}, 0
    # lane w1435 (tools/ops/verify_saving.py): what a test's key is made of, so that the saving is counted three ways:
    # each unit's words of the keys, each test's own data digest and what the record says its process opened
    out["rows"] = {u: {w: row.get(w) for w in ("front_key", "run_key", "product_key", "seam_reach", "held", "whole")}
                   for u, row in rows.items()}
    out["parts"], out["opened"] = {}, {}
    # lane w1435 (lane w1427's guard): THE REACH, HELD TO WHAT RAN. A unit whose recorded processes opened the library of
    # a unit its key's reach does not hold: the reach misses an edge (tools/release_changed.py `reach_misses`)
    out["reach_misses"] = []
    words = capi_split.test_words(m, index, verify_data.references_of(capi_split.verify_models()))
    for u in units:
        ran = release_changed.tests_opened(u, prior) if prior else {}
        reached = {u, *rows[u]["seam_reach"], *rows[u]["reaches"]}
        out["reach_misses"] += ["%s opened %s" % (u, v) for v in sorted(
            {v for of_test in ran.values() for v in of_test or ()} - reached) if v in rows]
        was = (((prior or {}).get("keys") or {}).get("units") or {}).get(u)
        for test in words[u]:
            part, named = release_changed.test_word({"tests": words[u]}, test)
            # (a record of the same test: one that was changed since says nothing of what it runs now)
            opened = ran.get(test) if part == release_changed.test_word(was, test)[0] else None
            name = "%s: %s" % (u, test)
            out["tests"][name] = test_key(rows, u, part, opened)
            out["named"][name] = [u] + [x for x in named.split(",") if x]
            out["recorded"] += opened is not None
            out["parts"][name], out["opened"][name] = part, opened
    if write_digests and before is None:
        write_digests()
    return out


def measure(names: list[str], target: str, mode: str, base: Path, copies: int) -> tuple[dict, dict]:
    """(the clean copy's facts, {scenario: its facts, or in words why its edit or a generator failed}) of the checkout
    this tool stands in (module note PARALLEL PLAN), on the kept copy and COPIES - 1 more, which are left under BASE."""
    with held(kept_tree()) as kept:
        return _measure_on([kept] + [base / ("copy%d" % k) for k in range(1, copies)], names, target, mode)


def _measure_on(trees: list[Path], names: list[str], target: str, mode: str) -> tuple[dict, dict]:
    digests, copies = str(beside(trees[0], ".digests.json")), len(trees)
    bring(trees[0])
    carry(REPO, trees[0])
    run_generators(trees[0])

    def another(tree):
        VUD.copy_tree(tree)
        carry(trees[0], tree)
        keep_state(tree)
    free: queue.Queue = queue.Queue()
    with ThreadPoolExecutor(max_workers=copies) as threads, \
            ProcessPoolExecutor(max_workers=copies, max_tasks_per_child=1) as pool:
        list(threads.map(another, trees[1:]))
        keep_state(trees[0])
        for tree in trees:
            free.put(tree)
        clean = pool.submit(facts_of, str(trees[0]), target, mode, None, digests).result()

        def one(name):
            make, generate = (HEALTH[name].make, HEALTH[name].generate) if name in HEALTH else (EDITS[name], True)
            tree = free.get()
            try:
                make(tree)
                if generate:
                    run_generators(tree)
                return pool.submit(facts_of, str(tree), target, mode, clean, digests).result()
            except (SystemExit, subprocess.CalledProcessError) as problem:
                return "EDIT OR GENERATOR FAILED: %s" % problem
            finally:
                back(tree)
                free.put(tree)
        return clean, dict(zip(names, threads.map(one, names)))


# ---------------------------------------------------------------- the counts and their record

def health_of(name: str, clean: dict, facts: dict) -> dict[str, list[str]]:
    """{HEALTH_COUNTS word: the libraries or groups it counts} of one example edit (module note)."""
    related, every = HEALTH[name].related, HEALTH[name].every_group

    def moved(part):
        a, b = clean[part], facts[part]
        return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))

    def of_the_edit(group):
        return (every or related(group) or any(related(u) for u in facts["reaches"].get(group, ()))
                or (name == "fixture" and FIXTURE in clean["reads"].get(group, ())))
    named = dict(clean["named"], **facts["named"])

    def test_of_the_edit(test):
        # (a test of the edit's family, or one whose rows name it; the fixture's: one that reads it; every test where the
        # edit is of what every test passes through)
        return every or any(related(u) for u in named.get(test, ())) or (name == "fixture" and test in clean["readers"])
    libraries, groups, tests = moved("build"), moved("groups"), moved("tests")
    return {"libraries": libraries, "libraries_unrelated": [u for u in libraries if not related(u)],
            "groups": groups, "groups_unrelated": [u for u in groups if not of_the_edit(u)],
            "tests": tests, "tests_unrelated": [t for t in tests if not test_of_the_edit(t)]}


def health_missed(name: str, clean: dict, facts: dict) -> list[str]:
    """A line per library or group that one example edit must move and that kept its key (module note AND THE OTHER
    DIRECTION): one the checkout does not have is said too."""
    example = HEALTH[name]
    groups = set(example.groups)
    if name == "fixture":
        groups |= {g for g, read in clean["reads"].items() if FIXTURE in read}
        if not groups:
            return ["HEALTH fixture: no verify test names %s: the edit shows nothing" % FIXTURE]
    missed = ["HEALTH %s: KEY MISSES: the %s %s keeps its key" % (name, word, u)
              for word, part, must in (("library", "build", example.libraries), ("group", "groups", sorted(groups)))
              for u in must if clean[part].get(u) == facts[part].get(u)]
    # and test by test (lane w1114): every test that reads the fixture, and at least one of each group that must run
    still = {t for t, key in clean["tests"].items() if facts["tests"].get(t) == key}
    if name == "fixture":
        missed += ["HEALTH fixture: KEY MISSES: the test %s keeps its key" % t for t in clean["readers"] if t in still]
    for g in sorted(groups):
        of_it = {t for t in {*clean["tests"], *facts["tests"]} if t.startswith(g + ": ")}
        if of_it and of_it <= still:
            missed.append("HEALTH %s: KEY MISSES: every test of the group %s keeps its key" % (name, g))
    return missed


def health_line(name: str, got: dict[str, list[str]], recorded: int = 1) -> str:
    def few(names):
        return ": " + ", ".join(names[:12]) + (" and %d more" % (len(names) - 12) if len(names) > 12 else "") if names else ""
    return ("%-12s %s: %d libraries rebuilt, %d unrelated%s; %d verify groups invalidated, %d unrelated%s; "
            "%s" % (
                name, HEALTH[name].words, len(got["libraries"]), len(got["libraries_unrelated"]),
                few(got["libraries_unrelated"]), len(got["groups"]), len(got["groups_unrelated"]),
                few(got["groups_unrelated"]),
                "%d verify tests run again, %d unrelated" % (len(got["tests"]), len(got["tests_unrelated"])) if recorded else
                "the verify tests that run again are NOT MEASURED (no recorded column says what a test opened)"))


#: what the record says where no column has yet said which libraries a test opened (audit w1114a): the counts of tests would be
#: those of the groups, written as if they had been measured
NOT_MEASURED = "-"
#: what the record says where an edit moves EVERY verify group there is (lane w1427): by its key alone an edit of any
#: family's library does (module note WHAT THE GROUPS' COUNT IS), so the number was the number of groups, and every
#: family added with a verify table raised it over its row (75 to 94 on 2026-12-31) though no key had changed. The word
#: is no ceiling a new group raises; a number where the record has the word is a key that was cut ("it can be
#: lowered"), and the word where the record has a number is said as a growth. The unrelated ones of such a count are
#: "all-<the related ones>", or 0 where there is none
ALL = "all"


def health_counts(got: dict[str, list[str]], recorded: int, every_group: int = 0) -> dict:
    """The counts of one edit's `health_of`; None for the two of tests while RECORDED, the tests whose last run says what it
    opened, is 0; the word ALL for the groups when they are all EVERY_GROUP there are (0: not asked), with its unrelated
    ones as "all-<the related ones>" unless there is none."""
    out = {w: len(got[w]) if recorded or not w.startswith("tests") else None for w in HEALTH_COUNTS}
    if every_group and out["groups"] == every_group:
        related = out["groups"] - out["groups_unrelated"]
        out["groups"] = ALL
        if out["groups_unrelated"]:
            out["groups_unrelated"] = "%s-%d" % (ALL, related)
    return out


def health_text(counts: dict[str, dict[str, int | None]], recorded: int, total: int) -> str:
    out = ["# WHAT AN EXAMPLE EDIT REBUILDS AND REVERIFIES (docs/ARCHITECTURE.md \"Health measures\"), counted from the build and",
           "# verify keys. Written by `bash tools/ops/untangle_demo.sh --health write`; do not edit. The merge check `health`",
           "# fails when a count grows past its row; a growth that is meant is written again and committed with its change.",
           "# libraries: the front and the units rebuilt; groups: the units whose verify row moves; tests: the verify tests a",
           "# column runs again; unrelated: those not of the family that owns the edit (tools/ops/untangle_demo.py HEALTH).",
           ("# tests: %d of the %d verify tests have a record of the libraries their last run opened; each of the others is counted"
            " by every library its unit could run in." % (recorded, total)) if recorded else
           ("# tests: NOT MEASURED: no recorded column says yet which libraries a test opened, so \"%s\" stands for a number."
            % NOT_MEASURED),
           "# groups \"%s\": every verify group there is, which is what a key alone gives an edit of a family's library (its"
           % ALL,
           "# reach: every library a group's tests could run in); \"%s-N\": all of them, N related. Neither is a ceiling that a"
           % ALL,
           "# new group raises; with a recorded column the tests' counts say what runs.",
           "edit\t" + "\t".join(HEALTH_COUNTS) + "\twhat"]
    out += ["%s\t%s\t%s" % (n, "\t".join(NOT_MEASURED if c[w] is None else str(c[w]) for w in HEALTH_COUNTS), HEALTH[n].words)
            for n, c in counts.items()]
    return "\n".join(out) + "\n"


def read_health(path: Path) -> dict[str, dict[str, int | None]]:
    """{edit: {count word: its number, None when it is not measured}} by the words of the record's own heading (one written
    before a count was added has none of it: `health_problems` says so)."""
    out, words = {}, ()

    def count(cell):
        return None if cell == NOT_MEASURED else cell if cell.startswith(ALL) else int(cell)
    for line in Path(path).read_text().splitlines():
        cells = line.split("\t")
        if cells[0] == "edit":
            words = tuple(w for w in cells[1:] if w in HEALTH_COUNTS)
        elif not line.startswith("#") and words and len(cells) > len(words):
            out[cells[0]] = dict(zip(words, map(count, cells[1:])))
    return out


def health_problems(counts: dict, recorded: dict) -> tuple[list[str], list[str]]:
    """(problems, notes): a problem per count over its recorded one; a note per count under its row (the record can be
    lowered), an edit with no row and a row of no edit (--health write says both again)."""
    problems, notes = [], []
    for name, c in counts.items():
        if name not in recorded:
            notes.append("%s: no row in %s: run --health write" % (name, HEALTH_FILE))
            continue
        absent = [word for word in HEALTH_COUNTS if word not in recorded[name]]
        if absent:
            notes.append("%s: no count of %s in %s: run --health write" % (name, ", ".join(absent), HEALTH_FILE))
        for word in recorded[name]:
            now, was = c[word], recorded[name][word]
            if now is None or was is None:   # (nothing to hold to; a count that can be taken now is said)
                if now is not None:
                    notes.append("%s: %s %s, the record has no number: run --health write" % (
                        name, now, word.replace("_", " ")))
            elif isinstance(now, str) or isinstance(was, str):   # (ALL: every group there is, no ceiling)
                if not isinstance(was, str):
                    problems.append("HEALTH %s: %s %s, the record says %d" % (name, now, word.replace("_", " "), was))
                elif not isinstance(now, str):
                    notes.append("%s: %d %s, the record says %s: it can be lowered" % (name, now, word.replace("_", " "), was))
            elif now > was:
                problems.append("HEALTH %s: %d %s, the record says %d" % (name, now, word.replace("_", " "), was))
            elif now < was:
                notes.append("%s: %d %s, the record says %d: it can be lowered" % (name, now, word.replace("_", " "), was))
    notes += ["%s: a row of no example edit: run --health write" % name for name in recorded if name not in HEALTH]
    return problems, notes


def had_record(record: Path) -> bool:
    """Whether a commit of this checkout's history holds RECORD (a record that was removed is no tree without one)."""
    try:
        return bool(_git(REPO, "log", "-1", "--format=%H", "--", str(record.resolve().relative_to(REPO))).strip())
    except ValueError:  # (a file outside the checkout)
        return False


def last_counts(state: str) -> dict | None:
    """The counts of the last check, when it was of a tree of this STATE and nothing in it failed."""
    try:
        doc = json.loads(beside(kept_tree(), ".counts.json").read_text())
    except (OSError, ValueError):
        return None
    return doc.get("counts") if doc.get("state") == state and set(doc.get("counts") or {}) == set(HEALTH) else None


def group_cause(group: str, clean: dict, facts: dict) -> str:
    """Why a unit's verify row moved, in words."""
    moved = {u for u in facts["product"] if facts["product"][u] != clean["product"].get(u)}
    if moved and moved == set(facts["product"]):
        return "the front's closure is in every row's key, and the front moved"
    if group in moved:
        return "its own library's code moved, or the description of a class or function that code asks for by name"
    names = sorted(moved & set(facts["reaches"].get(group, ())))
    if names:
        return "its tests name a class or function of %s, which moved" % ", ".join(names)
    seams = sorted(moved & set(facts["runs"].get(group, ())))
    return "its lanes run in %s, which moved" % ", ".join(seams) if seams else "its own tests, references or fixtures moved"


def chains_text(clean: dict, scenarios: dict) -> str:
    """The rows of --chains: edit, library or group, its name, whether it is unrelated, the changed file, the import that
    crosses into its directory, the chain (a group: why its row moved)."""
    out = ["edit\tpart\tname\tunrelated\tchanged_file\tcrossing_import\tchain"]
    for name, facts in scenarios.items():
        if name not in HEALTH or isinstance(facts, str):
            continue
        got = health_of(name, clean, facts)
        for u in got["libraries"]:
            row = facts["chains"].get(u, ["-", "-", "-"])
            out.append("\t".join([name, "library", u, "yes" if u in got["libraries_unrelated"] else "no"] + row))
        for u in got["groups"]:
            out.append("\t".join([name, "group", u, "yes" if u in got["groups_unrelated"] else "no", "-", "-",
                                  group_cause(u, clean, facts)]))
    return "\n".join(out) + "\n"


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


def judge(counts: dict, record: Path) -> int:
    """The counts against their record, its lines printed: 1 when one grew."""
    problems, notes = health_problems(counts, read_health(record))
    print("\n".join(problems + ["untangle_demo: " + note for note in notes]
                    + ["untangle_demo: %d counts are over their record" % len(problems)]))
    return 1 if problems else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenario", action="append", choices=SCENARIOS + tuple(HEALTH),
                    help="one scenario (repeatable; default: those with a ceiling)")
    ap.add_argument("--health", choices=("check", "write"), default="",
                    help="every example edit of docs/ARCHITECTURE.md, against its record or into it (module note)")
    ap.add_argument("--record", default=str(REPO / HEALTH_FILE), help="the record (default %s)" % HEALTH_FILE)
    ap.add_argument("--chains", default="", help="write the import chains of the example edits to this file")
    ap.add_argument("--copies", type=int, default=0, help="scratch copies side by side (0: by the cores and the disk)")
    ap.add_argument("--target", default="host")
    ap.add_argument("--mode", default="identical")
    ap.add_argument("--keep", default="", help="leave untangle_keys.json, and the copies beside the kept one, in this "
                                               "directory")
    args = ap.parse_args(argv)
    if args.health and args.scenario:
        ap.error("--health measures every example edit: no --scenario")
    record = Path(args.record)
    state = state_of(REPO) if args.health else ""
    if args.health == "check":
        if not record.is_file():
            gone = had_record(record)
            print("%s: run `bash tools/ops/untangle_demo.sh --health write` and commit %s" % (
                "HEALTH record: a commit held it and it is gone" if gone else "untangle_demo: no record", HEALTH_FILE))
            return 1 if gone else 0
        counts = None if args.chains or args.keep else last_counts(state)
        if counts is not None:
            print("untangle_demo: the sources, tools and verify data are those of the last check: its counts")
            return judge(counts, record)
    names = list(HEALTH) if args.health else list(dict.fromkeys(args.scenario or SCENARIOS))
    base = Path(args.keep or tempfile.mkdtemp(prefix="untangle_demo_")).resolve()
    base.mkdir(parents=True, exist_ok=True)
    try:
        clean, scenarios = measure(names, args.target, args.mode, base, args.copies or copies_for(len(names), base))
        report, counts, ok = {}, {}, True
        print("untangle_demo: the clean checkout's keys against each edit's (target %s, mode %s); %d of %d verify tests have a "
              "record of the libraries they opened" % (args.target, args.mode, clean["recorded"], len(clean["tests"])))
        if args.health and not clean["recorded"]:
            print("untangle_demo: with no such record the verify groups are counted by their keys alone (every unit a "
                  "group's tests could run in): the worst case (module note WHAT THE GROUPS' COUNT IS)")
        for line in clean.get("reach_misses") or []:
            # (lane w1435) a key that misses what a group's tests ran in: stale evidence would be taken where no record
            # says what was opened, so exit 1 whatever the record of the counts says
            ok = False
            print("HEALTH REACH MISSES: the recorded CPU column: %s, which its key's reach does not hold" % line)
        for n in names:
            facts = scenarios[n]
            if isinstance(facts, str):
                ok = False
                print("HEALTH %s: %s" % (n, facts) if n in HEALTH else "%-12s %s" % (n, facts))
                report[n] = {"failed": facts}
            elif n in HEALTH:
                got = health_of(n, clean, facts)
                counts[n] = health_counts(got, clean["recorded"], len(clean["groups"]))
                missed = health_missed(n, clean, facts)
                ok = ok and not missed
                print("\n".join([health_line(n, got, clean["recorded"])] + missed))
                report[n] = got
            else:
                got = VUD.moved(clean, facts)["build"]
                passed, line = verdict(n, got)
                ok = ok and passed
                print(line)
                report[n] = {"moved": got, "ceiling": sorted(CEILINGS[n]), "passed": passed}
        if args.chains:
            Path(args.chains).write_text(chains_text(clean, scenarios))
        if args.health and ok:
            kept = beside(kept_tree(), ".counts.json")
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(json.dumps({"state": state, "counts": counts}))
        if args.health == "write" and ok:
            record.write_text(health_text(counts, clean["recorded"], len(clean["tests"])))
            print("untangle_demo: %d rows written to %s" % (len(counts), record))
        elif args.health == "check":
            ok = judge(counts, record) == 0 and ok
        if args.keep:
            keys = {n: {part: f[part] for part in ("build", "groups")}
                    for n, f in dict(scenarios, clean=clean).items() if not isinstance(f, str)}
            (base / "untangle_keys.json").write_text(json.dumps({"keys": keys, "report": report}, indent=1, sort_keys=True))
        print("untangle_demo: %s%s" % ("PASS" if ok else "FAIL",
                                       " (keys in %s)" % (base / "untangle_keys.json") if args.keep else ""))
        return 0 if ok else 1
    finally:
        if not args.keep:
            for tree in sorted(base.glob("copy*")):
                VUD.drop_tree(tree)
            shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
