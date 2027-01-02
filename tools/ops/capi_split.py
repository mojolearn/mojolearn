#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE SPLIT C LIBRARY: the core's C library built as a FRONT library and FAMILY UNITS (lane split-build,
2026-12-08). One public face, unchanged: capi/mojolearn_core.h, the same exported mojolearn_* symbols, the same
library name; behind it each family unit is its own `mojo build --emit shared-lib -j 1`, small enough for the 16 GB
laptop (the Apple library) and side by side on a box's cores. Runtime: core/split_unit.mojo. Map:
tools/ops/capi_units.json. The single-unit build (tools/ops/capi_build.sh without --split) is untouched.

    capi_split.py check                      the map against the rows: every routed family, every rows file of the
                                             resolver and of the function dispatch, every table in exactly one unit;
                                             and the seam table (tools/ops/check_split_seams.py): every (seam id,
                                             unit) cell the front can address is answered
    capi_split.py plan [--json PATH]         stage, then each unit's closure (modules, lines), its estimated peak
                                             (modules x mib_per_module, or a measured peak from --peaks), the modules
                                             it shares with the front and with other units, and the front's family
                                             code (the seams still to cut): one table, nothing compiled
    capi_split.py build --target T --mode M [--out-dir DIR] [--units a,b] [--workers N] [--reserve-gib G]
                        [--peaks peaks.tsv] [--slot] [--keep-stage DIR] [--reuse-from DIR [--explain]]
                                             --reuse-from: a library whose key equals the one DIR/unit_keys.tsv holds
                                             is copied from DIR, the rest compiled (tools/ops/unit_reuse.py; the line
                                             `REUSE built=N reused=M`); --explain prints why each would compile, only
                                             stage and build the front and every unit whose root exists, side by
                                             side, -j 1 each (MOJOLEARN_COMPILE_JOBS overrides), workers from the cores
                                             and the memory (each unit admitted while the sum of the running units'
                                             peaks fits); writes <out>/units.json (the manifest), <out>/peaks.tsv
                                             (each unit's measured peak and seconds) and checks the exports: the
                                             front exports every function of capi/mojolearn_core.h, each unit
                                             exports mjunit_<unit>_v1 and no mojolearn_* symbol, nothing links Python.
                                             An identical build also runs the stage OWNED HOST MATH on every library
                                             in its worker (tools/ops/host_math.py; libMojolearnMath built once into
                                             the out directory)
                                             --slot runs each compile through tools/compile_slot.sh (the laptop)
    capi_split.py keys --target T --mode M --json PATH
                                             the core verify's reuse key per unit (lane verify-parts: the unit's
                                             staged closure, the front's less the verify index, the unit's
                                             references, the flags, the toolchain pin): read by
                                             tools/ops/core_verify_column.sh --reuse-unchanged
    capi_split.py audit --target T --mode M --out-dir DIR [--files a.so,b.so]
                                             the audits `build` runs on a library after its compile, rewriting
                                             nothing, for libraries this build did not compile (`audit_library`: a
                                             library placed from the unit store into a directory that ships)

THE BUILT BYTES (2026-12-16; tools/ops/built_bytes.py). Each library `build` records in units.json also carries
`code_sha256` (a unit's row; the front's record beside its seams and sha256): the digest of its bytes with its build id
and this build's own paths (the staging directory, the checkout, the toolchain's environment) read as fixed words, so
two builds of the same code on one box have the same digest where their raw sha256 never do (each job's worktree is
in every library's runtime search path). The evidence rows that run only the built library are carried by it
(tools/ops/verdict_table.py CARRIED BY BUILT BYTES; tools/release_changed.py), and `keys` writes it into the keys file.

STAGING. The closure of the C root and of every unit's rows is staged from the checkout exactly as capi_build.sh
stages the single library (tools/ops/stage.py `sources`: no adapter, no Python), then the split files are
added: core/split_unit.mojo and core/split_unit_hook.mojo, the unit roots (capi/split/unit_<unit>.mojo), the front overlay (capi/split/front/...)
OVER the originals it names, and core/split_unit_names.mojo, core/split_unit_map_families.mojo and
core/split_unit_map_tables.mojo GENERATED from the map (never committed; `STAGE_GENERATED`). Every root of
the build reads the same staged tree, so a unit's closure goes through the front's resolver (which imports no rows)
and never pulls another unit's rows.

PARALLEL PLAN (AGENTS.md hard rules, "One compiler thread per unit, units side by side"): the units are independent
compiles; workers = the cores this process may use, and a unit starts only while the sum of the running units'
peaks (measured, else estimated) stays within the memory available less --reserve-gib, re-read each time a slot
frees (a launch beside other compilers is not held to its launch reading; `MemoryGate`). `--units u` rebuilds chosen
units into an existing out directory: its peaks.tsv plans them, and the other units' rows of units.json and peaks.tsv
stay. On the laptop pass --slot and --workers 1: one unit at a time through the slot semaphore. Staging and the export
checks are serial by nature (file copies and one nm per library, seconds); the seam digests walk the roots' closures
across a thread pool.

THE ORDER (lanes w57-board and w58-sched, 2026-12-13; tools/ops/compile_sched.py). The units start in the order of
their MEASURED DURATION, longest first: the COMPILER's own seconds of each unit's last good compile of THIS TARGET
(never the call's elapsed seconds, which hold a compile slot's wait, and never another target's: a build writes them
to compile_history.tsv in its out directory, keyed by target, mode and unit with the toolchain; peaks.tsv plans the
memory only). A unit never measured goes first; with no measurement at all, the largest memory first, as before. Each
start is subject to the
memory admission: the first waiting unit of the order that fits starts, and a later unit passes an earlier one only
when the earlier needs more memory and does not fit now (`compile_sched.Turn`). Each unit's line also carries the
compiler's own user, system and real seconds, the seconds it waited for its turn, and the library's bytes; the build
ends with one `wall=` line (tools/ops/compile_board.py reads a build from these lines). The order, the turn and the
timing wrapper are in compile_sched.py, which NO KEY HASHES, because they never change a compiled byte: this file is
in KEY_BUILD, so before that move every change of the order rebuilt every library and re-ran every verify row. What
is compiled (the command line, the flags, the thread count) stays here, where the key sees it.

THE SEAMS (audit of lane fix-round2b). A unit and its front are compiled apart but call each other through the
modules both reach (the unit entry's request words, the tables, the shared helpers). Each unit row of units.json
carries `seam`, the sha256 of those staged modules as the unit was built (`seam_digests`), and units.json's "fronts"
records the seams each front was built with. A build of chosen units (--units) refuses, in words, a unit beside a front
whose seam with it differs (a unit rebuilt from changed shared code beside an old front, or a kept unit beside a
rebuilt front), and re-runs the export checks over the WHOLE library in the out directory (the front's header
functions, every unit's entry and no mojolearn_* symbol, every kept unit's bytes still its row's sha256), so a
one-unit rebuild leaves a directory that is checked as a whole.
"""
# THE LAPTOP'S PART (lane w590, 2026-12-21; AGENTS.md "Local -O0 compile check before the GitHub build"). Written as
# comments, never in the docstring: this file is in KEY_BUILD and its keys cut comments only, so a docstring edit
# would rebuild every library unit and rerun every verify row. A box is rented only for what the laptop cannot see:
# the ORCHESTRATOR (never a lane) compiles the units a change reaches on the laptop first, one compiler at a time:
#   1. the units whose staged closure holds a file changed since the last green commit (front included; every unit
#      when a build step, the unit map or the toolchain pin changed), compiling nothing:
#          python3 tools/ops/check_tiers.py units --since <green sha>        -> e.g. `front,linear,trees`
#   2. those units at -O0, each through the slot semaphore (tools/compile_slot.sh), one worker, into a directory of
#      their own (never the store, never a directory that ships: an -O0 library is a compile check only, never run):
#          python3 tools/ops/capi_split.py build --target host --mode identical --units front,<units of step 1> \
#              --slot --workers 1 --out-dir build/capi_split/o0-check \
#              --flags "$(bash tools/ops/capi_build.sh --target host --mode identical --print-flags) -O0"
#      (--flags replaces the column's flags, so the column's own are passed with -O0 added; the known -O0-only Mojo
#      failures in AGENTS.md count as checked only with exactly that first error). Read each failed unit's first
#      error from the `capi_split:   <file>:<line>` lines or its log, build/capi_split/o0-check/logs/<unit>.log.
#      tools/ops/o0_check.sh <unit> ... is this step, one unit at a time, with its verdict from
#      tools/ops/compile_round_summary.py: each unit's exit status and library, never a count of error lines.
#   3. green on the laptop: the box's `tools/cpu_central.sh check <sha> compile` (the optimized library units only,
#      tools/ops/cpu_box_checks_job.sh THE STAGE ORDER), then the tiers. The GPU targets' code is compiled first there.
import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
#: the Mojo import root (2026-12-09, the move under src/): every module path of the map and below is relative to it
SRC = REPO / "src"
sys.path.insert(0, str(REPO / "tools" / "ops"))  # (stage.py lives here too)
if str(REPO / "tools") not in sys.path:  # bincache (`closure`, as `stage`); last, so tools/ops and stage win a name
    sys.path.append(str(REPO / "tools"))
import capi_fanout_check as fanout  # noqa: E402  (the import-graph walk and the host's cores and memory: reused)
import verify_data as VD  # noqa: E402  (lane w591: the verify's data files, read by the verify row keys)
import ptx_contract  # noqa: E402  (identical NVIDIA PTX: the .rn pin and its audit, per library)
import hip_contract  # noqa: E402  (identical AMD machine code: the approximate-instruction audit, per library)
import isa_baseline_linux  # noqa: E402  (Linux x86-64 host code at x86-64-v3, per library)
import isa_baseline_macos  # noqa: E402  (Apple silicon host code at the M1 baseline, per library)
import air_contract  # noqa: E402  (identical Metal AIR: fast math off, no approximate intrinsic, per library)
import macos_floor  # noqa: E402  (the macOS every Metal kernel is compiled for, per library)
import cubin_contract  # noqa: E402  (identical native NVIDIA: the pinned-ptxas fatbin over the PTX, per library)
import release_targets  # noqa: E402  (THE ONE LIST of GPU targets: the form of a target's device code, in the key)
import host_math  # noqa: E402  (identical host code: libm imports renamed to the owned host math, then audited)
import compile_sched  # noqa: E402  (the compiles' start order, admission turn, timing wrapper and log lines: THE ORDER)
import built_bytes  # noqa: E402  (each built library's digest for the evidence rows: THE BUILT BYTES)
import compile_outcome  # noqa: E402  (whether a compile succeeded and what it was when not: its exit status AND its file)

UNITS_JSON = REPO / "tools" / "ops" / "capi_units.json"
ROOT_MODULE = "capi/mojolearn_core_capi.mojo"
RESOLVER = "core/member_route_resolve.mojo"
FUNCTION_ROWS = "core/function_route_rows.mojo"
FAMILIES = "core/member_families.mojo"
HEADER = "capi/mojolearn_core.h"
SPLIT_RUNTIME = "core/split_unit.mojo"
SPLIT_HOOK = "core/split_unit_hook.mojo"  # a unit's param hook asked from the generated hooks form (`hook_forms`)
SPLIT_UNIT_SLOTS = 192  # core/split_unit.mojo SPLIT_UNIT_SLOTS
NAME_RE = re.compile(r"^[a-z]+$")  # core/split_unit.mojo `_split_locate`: a unit name has no '_'
# the rows files live in their family directories (lane split-coremove, 2026-12-08); verify_commands stays in core/
MEMBER_ROWS_IMPORT = re.compile(r"^from ([a-z_0-9]+\.member_route_rows_\w+|tsa\.forecast_x_rows) import", re.M)
FUNCTION_ROWS_IMPORT = re.compile(r"^from ([a-z_0-9]+\.function_rows_\w+) import", re.M)
TABLES_RE = re.compile(r'^comptime FN_\w+_ROUTE_TABLES\s*=\s*"([^"]*)"', re.M)
FAMILY_RE = re.compile(r"^comptime MEMBER_FAMILY_(\w+)\s*=\s*(\d+)", re.M)
ROUTED_RE = re.compile(r'^comptime MEMBER_ROUTE_FAMILIES\s*=\s*"([^"]*)"', re.M)
HEADER_FN = re.compile(r"^int64_t[ \t]*(mojolearn_[a-z_0-9]*)[ \t]*\(", re.M)


def load_map(path=UNITS_JSON):
    return json.loads(Path(path).read_text())


def dotted_file(dotted):
    return dotted.replace(".", "/") + ".mojo"


def routed_families():
    """The family numbers the single library's resolver routes (its MEMBER_ROUTE_FAMILIES literal, the line
    tools/ops/gen_member_schema.py reads)."""
    text = (SRC / RESOLVER).read_text()
    found = ROUTED_RE.search(text)
    if not found:
        raise SystemExit("capi_split: no MEMBER_ROUTE_FAMILIES literal in %s" % RESOLVER)
    return found.group(1), [int(n) for n in re.findall(r"\((\d+)\)", found.group(1))]


#: lane w622-untangle-hubs (2026-12-21): A NEW FAMILY IS A LEAF (core/member_families.mojo's note): the record of
#: families 0 .. 79 and, after it, one module per family added since, core/member_family_<name>.mojo (and
#: core/member_family_count.mojo, the count). Every reader of the family numbers reads them all, in this order.
import member_leaves  # noqa: E402  (audit w622a: the one reader of the leaves, tools/ops/member_leaves.py)


def family_record_texts(src=None):
    """The texts of the family record and its leaves (tools/ops/member_leaves.py, in name order), the record first."""
    src = Path(src) if src is not None else SRC
    return member_leaves.family_texts(src / FAMILIES)


def family_names():
    # (audit w622a: the one reader, which refuses a number given two names)
    return {n: name for name, n in member_leaves.family_numbers(SRC / FAMILIES).items()}


def rows_tables(rel):
    """The tables a function rows file routes (its FN_*_ROUTE_TABLES words)."""
    found = TABLES_RE.search((SRC / rel).read_text())
    return [t.strip() for t in found.group(1).split(",") if t.strip()] if found else []


FRONT_FORMS = "capi/split/front"


def unlisted_split_forms(m, src):
    """A split form on disk that the map never stages (lane w55-layers, 2026-12-13): every file under
    capi/split/front/ is written to replace its single form in a split build, and `stage` copies only the forms
    front.overlay names. A form with no row is silently not used: every image then compiles the single form (for a
    table's rows, every unit's rows). One problem per such form, naming the row to add."""
    listed = set(m["front"]["overlay"].values())
    front = Path(src) / FRONT_FORMS
    out = []
    if front.is_dir():
        for path in sorted(front.rglob("*.mojo")):
            rel = path.relative_to(src).as_posix()
            if rel not in listed:
                out.append('split form %s is on disk and has no overlay row: it is never staged over its single form; '
                           'add "%s": "%s" to front.overlay of tools/ops/capi_units.json'
                           % (rel, rel[len(FRONT_FORMS) + 1:], rel))
    return out


def unlisted_hook_modules(m, src):
    """A family's schema hook module that no unit's "hook_modules" names (lane w814, 2026-12-24): the split form of the
    hook dispatch (`hook_forms`) then calls it directly, so every image that admits a schema compiles the module and
    what it imports. Four modules had no row on 2026-12-24 and were in 11 libraries each; one of them brought the
    pairwise distance body, and through it a pharmacometrics file, into the trees and the front. One problem per module."""
    listed = {module for u in m["units"] for module in u.get("hook_modules", [])}
    path = Path(src) / HOOKS
    if not path.is_file():
        return []
    imported = sorted({module for module, _names in HOOK_IMPORT.findall(path.read_text())})
    return ['schema hook module %s has no unit: every image that admits a schema compiles it; add it to "hook_modules" '
            'of the unit that serves its estimators (tools/ops/capi_units.json) and answer SEAM_SCHEMA_HOOK in that '
            "unit's root" % module for module in imported if not module.startswith("core.") and module not in listed]


def check(m):
    """Every problem of the map, in words (empty: the map holds)."""
    problems = []
    units = m["units"]
    names = [u["unit"] for u in units]
    if len(names) > SPLIT_UNIT_SLOTS:
        problems.append("%d units: core/split_unit.mojo has room for %d" % (len(names), SPLIT_UNIT_SLOTS))
    for n in names:
        if not NAME_RE.match(n):
            problems.append("unit name %r: lower-case letters only (the loader reads the file suffix after it)" % n)
        if names.count(n) > 1:
            problems.append("unit %r named twice" % n)
    for target, source in m["front"]["overlay"].items():
        if not (SRC / target).is_file() or not (SRC / source).is_file():
            problems.append("overlay %s <- %s: a file is missing" % (target, source))
    problems += unlisted_split_forms(m, SRC)
    problems += unlisted_hook_modules(m, SRC)
    # member rows: the resolver's rows files, each in exactly one unit
    member_rows = sorted({dotted_file(d) for d in MEMBER_ROWS_IMPORT.findall((SRC / RESOLVER).read_text())})
    held = {}
    for u in units:
        for rel in u["member_rows"]:
            held.setdefault(rel, []).append(u["unit"])
            if not (SRC / rel).is_file():
                problems.append("unit %s: member rows %s do not exist" % (u["unit"], rel))
    for rel in member_rows:
        if len(held.get(rel, [])) != 1:
            problems.append("member rows %s (imported by %s) are in %s units: %s"
                            % (rel, RESOLVER, len(held.get(rel, [])), held.get(rel, [])))
    for rel in held:
        if rel not in member_rows:
            problems.append("member rows %s are not imported by %s" % (rel, RESOLVER))
    # function rows: the dispatch's rows files, each in exactly one unit or the front
    fn_rows = sorted({dotted_file(d) for d in FUNCTION_ROWS_IMPORT.findall((SRC / FUNCTION_ROWS).read_text())})
    held = {rel: ["front"] for rel in m["front"].get("function_rows", [])}
    for u in units:
        for rel in u["function_rows"]:
            held.setdefault(rel, []).append(u["unit"])
    for rel in fn_rows:
        if len(held.get(rel, [])) != 1:
            problems.append("function rows %s (imported by %s) are in %s units: %s"
                            % (rel, FUNCTION_ROWS, len(held.get(rel, [])), held.get(rel, [])))
    for rel in held:
        if rel not in fn_rows:
            problems.append("function rows %s are not imported by %s" % (rel, FUNCTION_ROWS))
    tables = {}
    for u in units:
        for rel in u["function_rows"]:
            for t in rows_tables(rel):
                tables.setdefault(t, []).append(u["unit"])
    for t, us in tables.items():
        if len(us) != 1:
            problems.append("table %s is in units %s" % (t, us))
    # families: each routed family in exactly one unit
    _words, routed = routed_families()
    owner = {}
    for u in units:
        for f in u["families"]:
            owner.setdefault(f, []).append(u["unit"])
        for key in ("kind_families", "words_families"):
            for f in u[key]:
                if f not in u["families"]:
                    problems.append("unit %s: %s %d is not one of its families" % (u["unit"], key, f))
    for f in routed:
        if len(owner.get(f, [])) != 1:
            problems.append("routed family %d is in units %s" % (f, owner.get(f, [])))
    for f in owner:
        if f not in routed:
            problems.append("family %d of unit %s is not routed by %s" % (f, owner[f], RESOLVER))
    return problems


_GEN_HEAD = ["# SPDX-License-Identifier: Apache-2.0",
             "# GENERATED by tools/ops/capi_split.py from tools/ops/capi_units.json into the split build's staging",
             "# directory; never committed, never edited (core/split_unit.mojo)."]


def _unit_index_lines(m):
    """The unit count and each unit's index (`comptime SPLIT_UNIT_<NAME> = i`): written into both generated modules."""
    return (["comptime SPLIT_UNIT_COUNT = %d" % len(m["units"])]
            + ["comptime SPLIT_UNIT_%s = %d" % (u["unit"].upper(), i) for i, u in enumerate(m["units"])])


def _unit_name_fn(m):
    out = ["def split_unit_name(unit: Int) -> StaticString:",
           '    """Unit `unit`\'s name (its file: libmojolearn_unit_<name><suffix>, its entry: mjunit_<name>_v1)."""']
    for i, u in enumerate(m["units"]):
        out.append('    if unit == %d:\n        return "%s"' % (i, u["unit"]))
    out.append('    return ""')
    return out


#: THE UNIT NAMES WITHOUT THE ROUTING (lane w53-core-reach, 2026-12-13): one generated module, core/split_unit_map.mojo,
#: held every unit's families and tables, and core/split_unit.mojo (which every unit imports), the unit roots and the
#: verify tables imported it, so moving one table or family between units (an edit of tools/ops/capi_units.json)
#: changed a file in all 26 units' closures and re-keyed all of them. core/split_unit_names.mojo is the part they need
#: (the count, the indexes, the names), whose bytes move only when a unit is added, removed or renamed.
SPLIT_NAMES = "core/split_unit_names.mojo"


def gen_names(m):
    """core/split_unit_names.mojo (SPLIT_NAMES): the unit count, indexes and names only."""
    return "\n".join(_GEN_HEAD + ['"""The split C library\'s unit names and indexes, without the routing '
                                  '(core/split_unit_map_families.mojo, core/split_unit_map_tables.mojo)."""', ""]
                     + _unit_index_lines(m) + ["", ""] + _unit_name_fn(m)) + "\n"


#: THE ROUTING IN TWO MODULES (lane w55-layers, 2026-12-13): which unit serves a FAMILY (and the kind and route-word
#: families, the routed families' words) and which unit serves a function TABLE are separate questions asked by
#: separate split forms: the member resolver and the family seams (capi/split/front/core/member_route_resolve.mojo,
#: seam_archive, seam_admit, seam_door_family, seam_schema_finish, seam_seq_steps, seam_split, seam_capi_results; in
#: most units) ask the first, capi/split/front/core/function_route_rows.mojo asks the second. One module for both made a
#: table moved between two function units change a file in every unit that routes a family. Each form imports its half.
SPLIT_FAMILIES = "core/split_unit_map_families.mojo"
SPLIT_TABLES = "core/split_unit_map_tables.mojo"


def _either(var, values, quote=False):
    return " or ".join("%s == %s" % (var, json.dumps(v) if quote else int(v)) for v in values)


def _routed_tables(m):
    """Every function entry table of the map, the front's first, in the units' order."""
    out = []
    for rel in m["front"].get("function_rows", []):
        out += rows_tables(rel)
    for u in m["units"]:
        for rel in u["function_rows"]:
            out += rows_tables(rel)
    return out


def _family_fns(m):
    """split_unit_of_family, split_unit_kind_family, split_unit_words_family (the map's and the families module's)."""
    units = m["units"]
    out = ["def split_unit_of_family(family: Int) -> Int:",
           '    """The unit holding `family`\'s route row, -1 when none."""']
    for i, u in enumerate(units):
        if u["families"]:
            out.append("    if %s:\n        return %d" % (_either("family", u["families"]), i))
    out.append("    return -1")
    for fn, key in (("split_unit_kind_family", "kind_families"), ("split_unit_words_family", "words_families")):
        values = [f for u in units for f in u[key]]
        out += ["", "", "def %s(family: Int) -> Bool:" % fn,
                '    """Whether `family` is one of the map\'s %s."""' % key,
                "    return %s" % (_either("family", values) if values else "False")]
    return out


def _table_fn(m):
    """split_unit_of_table (the map's and the tables module's)."""
    out = ["def split_unit_of_table(table: String) -> Int:",
           '    """The unit holding the function entry table `table`\'s rows, -1 when none."""']
    for i, u in enumerate(m["units"]):
        tables = [t for rel in u["function_rows"] for t in rows_tables(rel)]
        if tables:
            out.append("    if %s:\n        return %d" % (_either("table", tables, quote=True), i))
    out.append("    return -1")
    return out


def gen_families(m):
    """core/split_unit_map_families.mojo (SPLIT_FAMILIES): which unit holds a family's route row, the kind and
    route-word families, and the routed families' words for the refusals. Unit INDEXES, no unit name and no table: its
    bytes move when a family moves between units or the unit order changes. Compares only; once per question."""
    words, _routed = routed_families()
    return "\n".join(_GEN_HEAD + ['"""The split C library\'s routing of the member families (core/split_unit.mojo)."""',
                                  "", "comptime SPLIT_ROUTED_FAMILIES = %s" % json.dumps(words), "", ""]
                     + _family_fns(m)) + "\n"


#: THE FAMILIES' MAP OF ONE CALLER (2026-12-27; docs/plans/OPEN_WORK_0.9.2.md F2). Two split forms ask the map for a
#: fixed set of families only, and they put the whole map into twelve libraries that route no state: the admission's
#: (through core/member_host_surface.mojo) and the splitters'. Each imports its own generated module, the same function
#: name over the families it can ask and no others, so a family given to a unit rebuilds the libraries that hold the
#: resolver (core/member_route_resolve.mojo, which takes any family) and not those twelve. A compare chain as the whole
#: map's, shorter: no lookup, no call added. {name: (the split form, the function of FAMILY_GATE whose families it asks
#: by variable, or None: it names every family it asks)}. The other callers (seam_archive, seam_door_family,
#: seam_schema_finish, seam_seq_steps, seam_capi_results) are only in libraries that hold the resolver too: a module of
#: their own would take no library off an edit.
SPLIT_FAMILY_LEAVES = {
    "admit": ("capi/split/front/core/seam_admit.mojo", "seam_admit_module"),
    "split": ("capi/split/front/core/seam_split.mojo", None),
}
FAMILY_GATE = "core/seam_family_map.mojo"
FAMILY_ASKED = re.compile(r"\bsplit_unit_of_family\(\s*([^()\s]+)\s*\)")


def family_leaf_file(name):
    """The generated module of caller NAME (SPLIT_FAMILY_LEAVES), import-root-relative."""
    return "%s_%s.mojo" % (SPLIT_FAMILIES[:-5], name)


def leaf_families(name):
    """The family numbers caller NAME (SPLIT_FAMILY_LEAVES) can ask: those it names in a `split_unit_of_family` call,
    and, when it asks by a variable, those its gate (a function of FAMILY_GATE) names. A form that asks by a variable
    and has no gate is refused: its set cannot be read."""
    form, gate = SPLIT_FAMILY_LEAVES[name]
    asked = set(FAMILY_ASKED.findall(re.sub(r"#[^\n]*", "", (SRC / form).read_text())))
    names = {a[len("MEMBER_FAMILY_"):] for a in asked if a.startswith("MEMBER_FAMILY_")}
    if any(not a.startswith("MEMBER_FAMILY_") for a in asked):
        body = gate and re.search(r"^def %s\([^\n]*\n((?:[ \t][^\n]*\n|\n)*)" % re.escape(gate),
                                  (SRC / FAMILY_GATE).read_text(), re.M)
        if not body:
            raise SystemExit("capi_split: %s asks split_unit_of_family by a variable and no function of %s says which "
                             "families (SPLIT_FAMILY_LEAVES)" % (form, FAMILY_GATE))
        names |= set(re.findall(r"\bMEMBER_FAMILY_(\w+)", re.sub(r"#[^\n]*", "", body.group(1))))
    numbers = member_leaves.family_numbers(SRC / FAMILIES)
    unknown = sorted(names - set(numbers))
    if unknown or not names:
        raise SystemExit("capi_split: %s asks for families the record does not name: %s" % (form, unknown or "none found"))
    return sorted(numbers[n] for n in names)


def gen_family_leaf(m, name):
    """core/split_unit_map_families_<name>.mojo: `split_unit_of_family` over `leaf_families(name)` only. Its bytes move
    when one of those families moves between units or the unit order changes, never for another family."""
    wanted = set(leaf_families(name))
    out = ["def split_unit_of_family(family: Int) -> Int:",
           '    """The unit holding `family`\'s route row, for the families %s asks; -1 for any other."""'
           % SPLIT_FAMILY_LEAVES[name][0].rsplit("/", 1)[1]]
    for i, u in enumerate(m["units"]):
        held = [f for f in u["families"] if f in wanted]
        if held:
            out.append("    if %s:\n        return %d" % (_either("family", held), i))
    out.append("    return -1")
    return "\n".join(_GEN_HEAD + ['"""The split C library\'s routing of the member families one caller asks '
                                  '(core/split_unit.mojo)."""', "", ""] + out) + "\n"


def gen_tables(m):
    """core/split_unit_map_tables.mojo (SPLIT_TABLES): which unit holds a function entry table's rows and the routed
    tables' words. Its bytes move when a table moves between units or the unit order changes."""
    return "\n".join(_GEN_HEAD + ['"""The split C library\'s routing of the function entry tables '
                                  '(core/split_unit.mojo)."""', "",
                                  "comptime SPLIT_ROUTED_TABLES = %s" % json.dumps(", ".join(_routed_tables(m))), "", ""]
                     + _table_fn(m)) + "\n"


#: REMOVED (lane w55-layers, 2026-12-13): `gen_map` and core/split_unit_map.mojo, the three modules above in one. Its
#: last importer was the generated split form of core/verify_lanes.mojo, which tools/ops/gen_verify_table.py now points
#: at core.split_unit_names (lane w55-fn-verify-tables, wave55-cross.md A1). A staged file that still imports it (a
#: verify_lanes form generated before that change) is refused by `stage` in words, before any compile: the staging walk
#: no longer takes core.split_unit_map as a module the build writes (`STAGE_GENERATED`), so it is an unresolved import.
STAGE_GENERATED = (SPLIT_NAMES[:-5].replace("/", "."), SPLIT_FAMILIES[:-5].replace("/", "."),
                   SPLIT_TABLES[:-5].replace("/", "."), "core.split_hooks_")
REMOVED_MAP = "core.split_unit_map"


HOOKS = "core/member_schema_hooks.mojo"  # generated by tools/ops/gen_member_schema.py (`hooks_text`)
HOOK_IMPORT = re.compile(r"^from ([\w.]+) import (.+)$", re.M)
HOOK_CASE = re.compile(r"^    if code == (\d+):\n        (\w+)\(e, at, finals, words, validate\)$", re.M)
HOOK_ARGS = "(code: Int, e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64], validate: Bool)"


def hook_forms(m, text):
    """The split forms of core/member_schema_hooks.mojo (module note of gen_member_schema.py `hooks_text`): the front's
    dispatch (a hook of a module a unit's "hook_modules" lists asks that unit: SEAM_SCHEMA_HOOK; every other hook is
    called directly, as in the single library) and, per unit, core/split_hooks_<unit>.mojo `split_hooks_answer` (its
    hooks, called directly). Returns (front text, {unit: text})."""
    module_of = {}
    for module, names in HOOK_IMPORT.findall(text):
        for name in names.split(","):
            module_of[name.strip()] = module
    owner = {}
    for i, u in enumerate(m["units"]):
        for module in u.get("hook_modules", []):
            owner[module] = (i, u["unit"])
    cases = [(int(code), fn) for code, fn in HOOK_CASE.findall(text)]
    head = ["# SPDX-License-Identifier: Apache-2.0", "# GENERATED by tools/ops/capi_split.py into the split stage only.",
            "from core.member_schema_types import SchemaEstimator, SchemaValue"]
    # (lane w55-layers: the front's form imported SPLIT_UNIT_COUNT from the routing map and never used it, which put the
    # map, and so every family and table move, in the closure of every image that admits a schema)
    front = head + ["from core.split_unit_hook import split_unit_hook"]
    direct = sorted({module_of[fn] for _c, fn in cases if module_of.get(fn) not in owner})
    for module in direct:
        front.append("from %s import %s" % (module, ", ".join(sorted(fn for _c, fn in cases if module_of[fn] == module))))
    front += ["", "", "def schema_hooks_dispatch%s raises:" % HOOK_ARGS.replace("(code", "(code", 1),
              "    if code == 0:", "        return"]
    per_unit = {u["unit"]: [] for u in m["units"]}
    for code, fn in cases:
        module = module_of.get(fn)
        if module in owner:
            index, name = owner[module]
            front += ["    if code == %d:" % code,
                      "        split_unit_hook(%d, code, e, at, finals, words, validate)" % index, "        return"]
            per_unit[name].append((code, fn, module))
        else:
            front += ["    if code == %d:" % code, "        %s(e, at, finals, words, validate)" % fn, "        return"]
    front.append('    raise Error("mojolearn core: no schema hook " + String(code))')
    units = {}
    for name, items in per_unit.items():
        out = head + ["from core.split_unit import split_int"]
        for module in sorted({mod for _c, _f, mod in items}):
            out.append("from %s import %s" % (module, ", ".join(sorted(f for _c, f, mod in items if mod == module))))
        out += ["", "", "def split_hooks_answer(aa: Int, na: Int, pp: Int, np: Int) raises:",
                '    """SEAM_SCHEMA_HOOK in this unit: ints [seam, code, at, validate], addresses [e, finals, words]."""',
                "    var code = split_int(pp, np, 1)",
                "    var e = MutPointer[SchemaEstimator, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))",
                "    var finals = MutPointer[List[SchemaValue], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))",
                "    var words = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))",
                "    var at = split_int(pp, np, 2)",
                "    var validate = split_int(pp, np, 3) != 0"]
        for code, fn, _mod in items:
            out += ["    if code == %d:" % code, "        %s(e[], at, finals[], words[], validate)" % fn, "        return"]
        out.append('    raise Error("mojolearn core: schema hook " + String(code) + " is not in this unit")')
        units[name] = "\n".join(out) + "\n"
    return "\n".join(front) + "\n", units


def stage(m, dest, unbuilt=()):
    """Stage the split build's tree in `dest` (module note); returns the build roots [(name, root)].
    `unbuilt`: further import names the staging walk does not follow and does not require (tools/ops/core_reach.py
    THE BUDGET passes the modules a build writes and git never holds, so that the tracked source is staged the same
    with or without them; a build passes none: it stages what it compiles)."""
    import stage as native_stage  # tools/ops/stage.py
    entries = [ROOT_MODULE]
    for u in m["units"]:
        entries += u["member_rows"] + u["function_rows"]
    entries += m["front"].get("function_rows", [])
    # round 3 (sub-lane split-stack-prep W0b): what the unit roots and the overlays' split forms import, staged too
    # (a stack unit's imports need not be reached by any rows file); the generated modules (STAGE_GENERATED) are
    # written below, so only the files that exist in the checkout are entries
    split_sources = [u["root"] for u in m["units"]] + list(m["front"]["overlay"].values())
    for rel in split_sources:
        path = SRC / rel
        if not path.is_file():
            continue
        for dotted in re.findall(r"^\s*from ([\w.]+) import", path.read_text(), re.M):
            candidate = dotted_file(dotted)
            if (SRC / candidate).is_file() and candidate not in entries:
                entries.append(candidate)
    # the unit roots' imports reach core/split_unit.mojo, which imports the generated names (2026-12-09: the first
    # split build after round 3 stopped here, "unresolved import in core/split_unit.mojo: core.split_unit_map")
    try:
        paths = native_stage.sources(SRC, entries, adapter_tops=set(native_stage.ADAPTER_TOPS) - {"capi"},
                                     generated=STAGE_GENERATED + tuple(unbuilt), also=(REPO,))
    except ValueError as problem:
        if re.search(r"unresolved import in \S+: %s$" % re.escape(REMOVED_MAP), str(problem)):
            raise ValueError("%s (core/split_unit_map.mojo was removed: import core.split_unit_names for a unit index, "
                             "core.split_unit_map_families or core.split_unit_map_tables for the routing; a generated "
                             "verify_lanes form is rewritten by python3 tools/ops/gen_verify_table.py)" % problem)
        raise
    for p in paths:
        rel = native_stage.rel_of(p, (SRC, REPO))
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest / rel)
    for target, source in m["front"]["overlay"].items():
        shutil.copy2(SRC / source, dest / target)
    (dest / SPLIT_RUNTIME).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC / SPLIT_RUNTIME, dest / SPLIT_RUNTIME)
    shutil.copy2(SRC / SPLIT_HOOK, dest / SPLIT_HOOK)
    (dest / SPLIT_NAMES).write_text(gen_names(m))
    (dest / SPLIT_FAMILIES).write_text(gen_families(m))
    for name in SPLIT_FAMILY_LEAVES:
        (dest / family_leaf_file(name)).write_text(gen_family_leaf(m, name))
    (dest / SPLIT_TABLES).write_text(gen_tables(m))
    # the schema hooks: the front's form over the generated dispatch, and each unit's own hooks
    hooks_file = dest / HOOKS
    if hooks_file.is_file():
        front_hooks, unit_hooks = hook_forms(m, hooks_file.read_text())
        hooks_file.write_text(front_hooks)
        for name, text in unit_hooks.items():
            (dest / ("core/split_hooks_%s.mojo" % name)).write_text(text)
    else:
        # a tree generated before gen_member_schema.py wrote core/member_schema_hooks.mojo: the table calls its hooks
        # itself (the front then compiles them); each unit's hook module answers none
        print("capi_split: %s not generated yet (run tools/ops/gen_member_schema.py): the front keeps its hooks" % HOOKS)
        for u in m["units"]:
            (dest / ("core/split_hooks_%s.mojo" % u["unit"])).write_text(
                "# GENERATED by tools/ops/capi_split.py: no hooks.\nfrom core.split_unit import split_int\n\n\n"
                "def split_hooks_answer(aa: Int, na: Int, pp: Int, np: Int) raises:\n"
                '    raise Error("mojolearn core: schema hook " + String(split_int(pp, np, 1)) + " is not in this unit")\n')
    roots = [("front", ROOT_MODULE)]
    for u in m["units"]:
        if (SRC / u["root"]).is_file():
            (dest / u["root"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SRC / u["root"], dest / u["root"])
            roots.append((u["unit"], u["root"]))
    return roots


def _file_step(tree, here, listings):
    """One file's step of `closure`: (the staged files HERE makes the compiler read, in the walk's order: each import's
    files sorted, then every package initializer above HERE; the imports it could not find as `(file, module)`)."""
    import bincache  # tools/ (on the path through tools/ops/stage.py's own insert, and below)
    found, missing = [], []
    for module, names in bincache.parse_imports(here.read_text(encoding="utf-8", errors="replace")):
        got = bincache.resolve(module, names, here, [tree], listings)
        if got is None:
            missing.append((here.relative_to(tree).as_posix(), module))
            continue
        found += sorted(got)
    parent = here.parent
    while parent != tree and parent.is_relative_to(tree):
        init = parent / "__init__.mojo"
        if init.is_file():
            found.append(init)
        parent = parent.parent
    return found, missing


def compile_error_lines(log, most=12):
    """The compiler's errors in a failed unit's log, each once, the path from its package on; a launch refused inside the
    standard library says its reason in a last "constraint failed" note. Printed into the job's own log: the unit's is in
    the job's worktree, which is deleted with it (2026-12-17: lmtok failed on both fast targets and its log was gone)."""
    try:
        text = Path(log).read_text(errors="replace")
    except OSError as exc:
        return ["its log could not be read: %s" % exc]
    found = []
    for line in text.split("\n"):
        if ": error:" in line or "constraint failed" in line:
            words = re.sub(r"^\S*/(?=[^/\s]+/[^/\s]+\.mojo:)", "", line.strip())[:300]
            if words not in found:
                found.append(words)
    return found[:most] or ["no error line in its log (stopped or out of memory?)"]


def closure(tree, rel, parsed=None, skip=()):
    """The staged modules `rel` reaches, read as `stage` stages them (tools/ops/stage.py `sources`: tools/bincache.py
    parse_imports and resolve, and every package initializer above each file), and every import it could not find
    (`(file, module)`).
    AUDIT w53-core-reach (2026-12-13): this walk was capi_fanout_check.imports_of, which reads only imports at the start
    of a line (none inside a function: src/x_cnn/xcnn_graph_impl.mojo:26 `from core.cast_in import ...`,
    src/mixture/estimator.mojo:1701 `from checks.numerics import ...`, 35 product files) and no package initializer
    (`from a.b import c` compiles a/__init__.mojo and a/b/__init__.mojo). The compiler reads both, so the verify key and
    THE SEAMS digested less than a library compiles: an edit of such a file moved no key, the one defect a reuse key must
    not have. One directory listing per directory per walk (`listings`).
    PARSED: {staged path: its `_file_step`} shared by the walks of one tree that does not change under them (`closures`):
    a file in it is not read again, a file not in it is read and added. The walk's order and answer are the same.
    SKIP (lane w506, 2026-12-18; `identical_key_skip`): tree-relative files whose own imports are NOT followed. The
    file itself is still in the answer (its caller leaves it out of the key), but a file reached ONLY through it is
    not: an identical build takes no code from a fast-only file, so it takes none from what only that file imports.
    Before, such a file stayed in every identical key, and a fast-only edit of it rebuilt and re-verified `identical`.
    A file another, unskipped file also imports is reached through that one and stays."""
    tree = Path(tree)
    listings = {}
    skip = frozenset(skip)
    seen, order, missing = {tree / rel}, [tree / rel], []
    at = 0
    while at < len(order):
        here = order[at]
        at += 1
        step = parsed.get(here) if parsed is not None else None
        if step is None:
            step = _file_step(tree, here, listings)
            if parsed is not None:
                parsed[here] = step
        found, lost = step
        if skip and here.is_relative_to(tree) and here.relative_to(tree).as_posix() in skip:
            continue
        missing += lost
        for nxt in found:
            if nxt not in seen and nxt.is_relative_to(tree):
                seen.add(nxt)
                order.append(nxt)
    return order, missing


#: files per parse task of `closures` (check_sources.PARSE_CHUNK's size); a smaller frontier is parsed here
CLOSURE_CHUNK = 32


def _file_steps(tree, paths):
    """`_file_step` over one chunk of files, in a worker process (its own listing cache)."""
    listings = {}
    return [(p, _file_step(tree, p, listings)) for p in paths]


def closures(tree, roots, workers, skip=(), both=False):
    """{name: closure(tree, rel)} of every (name, rel) of ROOTS, each staged file read and parsed ONCE for all of them.
    SKIP: `closure`'s (the files whose imports are not followed). BOTH: return (the closures with nothing skipped, the
    closures with SKIP) from the one parse (tools/ops/core_reach.py tree_facts gives its callers the first and keys the
    second).
    WHERE THE KEYS' TIME WENT (2026-12-16, box job of 32 cores: `verdict_table.py keys` 260 s at one core): every root's
    `closure` read and parsed every file it reaches again, and one job asked for the front and 29 units three times over
    one staging each (verify_keys; core_reach.key_walk and seam_digests in tree_facts): the core's files, which every
    root reaches, were parsed some ninety times, on a thread pool the parse (pure Python) holds to one core. Now the
    import frontier of all roots is parsed once, in chunks across WORKERS processes, and each root's walk reads those
    steps: the same files in the same order, the same missing imports (`closure` with PARSED). A file that cannot be
    read raises its error from the worker, as the walk raised it."""
    tree = Path(tree)
    parsed = {}
    frontier = sorted({tree / rel for _name, rel in roots})
    pool = None
    try:
        while frontier:
            if workers > 1 and len(frontier) >= 2 * CLOSURE_CHUNK:
                if pool is None:
                    pool = concurrent.futures.ProcessPoolExecutor(max_workers=int(workers))
                size = max(CLOSURE_CHUNK, -(-len(frontier) // (4 * int(workers))))
                chunks = [frontier[i:i + size] for i in range(0, len(frontier), size)]
                rows = [row for part in pool.map(_file_steps, [tree] * len(chunks), chunks) for row in part]
            else:
                rows = _file_steps(tree, frontier)
            following = set()
            for path, step in rows:
                parsed[path] = step
                following.update(f for f in step[0] if f.is_relative_to(tree))
            frontier = sorted(following - parsed.keys())
    finally:
        if pool is not None:
            pool.shutdown()
    cut = {name: closure(tree, rel, parsed, skip) for name, rel in roots}
    if both:
        return ({name: closure(tree, rel, parsed) for name, rel in roots} if skip else cut), cut
    return cut


def file_digests(tree, rels, workers):
    """{tree-relative path: sha256 of its bytes (raw digest)} of every one of RELS, each file read once, across WORKERS
    threads (hashlib releases the lock on large reads): the digests a key folds in path order, made once per staging
    instead of once per unit that reaches the file."""
    tree = Path(tree)
    rels = sorted(set(rels))

    def one(rel):
        return rel, hashlib.sha256((tree / rel).read_bytes()).digest()
    if int(workers) <= 1 or len(rels) <= 1:
        return dict(one(r) for r in rels)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(int(workers), len(rels)))) as pool:
        return dict(pool.map(one, rels))


def lines_of(paths):
    total = 0
    for p in paths:
        with open(p, "rb") as fh:
            total += sum(1 for _ in fh)
    return total


#: every -D an identical build passes (capi_build.sh: each column's NUMERIC_IDENTICAL, the host column's COLUMN_CPU)
IDENTICAL_DEFINES = ("MOJOLEARN_NUMERIC_IDENTICAL=1", "MOJOLEARN_COLUMN_CPU=1")


def identical_key_skip(tree, mode, flags):
    """THE FAST-ONLY FILES AN IDENTICAL KEY LEAVES OUT (2026-12-16; AGENTS.md "Verification runs only on what changed":
    a change confined to `fast` changes no identical key): the staged files marked fast-only
    (tools/ops/fast_only_lint.py MARKER), tree-relative; none for any other mode. Read by every key of a SHIPPED library:
    `verify_keys`, `seam_digests` (the seam a build records and a build of chosen units compares) and the library build
    key (tools/ops/core_reach.py tree_facts, the store key on it). A check program's key never asks: a check may import a
    marked file at module level and run it (tools/ops/native_testsuite_cache.py keys every file it reaches).

    Why it is safe. The file is still STAGED, because the compiler locates and parses it; only the KEY leaves it out.
    An identical build takes no code from it: every import of it in this staged tree sits in a branch that is False in
    every identical build, which the lint proves here, on these bytes, before anything is left out. The built bytes
    are the second net: a row carried by them compares the library itself (tools/ops/built_bytes.py).
    Nothing is left out (the empty set, the reason on stderr) when the lint refuses one thing in the tree, when the
    flags do not say identical, or when they carry any define but IDENTICAL_DEFINES: an A/B or fast-rows define
    (MOJOLEARN_MODE_FAST_ROWS) can open a branch the lint's table calls closed. When in doubt the key holds the file.

    What a fast-only edit can still move (lane w506, 2026-12-18, closed two of the three): the shared file that holds
    the branch stays in the key, because an identical build compiles it (AGENTS.md "A `fast` fix that must touch shared
    code separates the two there": the seam is a whole routine in a gate file, so a later fast fix edits only marked
    files). A file reached ONLY through a marked file is no longer in the key (`closure` SKIP: the walk does not follow
    a marked file's imports). A lint refusal puts back only the marked files it concerns (fast_only_lint.key_skip), not
    every marked file of the tree; the line on stderr names how many stay. A marked
    file that no longer parses breaks the identical compile though no key moved: the `fast` build of the same commit
    fails on it too, and every job that ships builds both modes."""
    if mode != "identical":
        return frozenset()
    words = [str(w) for w in flags]
    # (a define under another spelling is no define of IDENTICAL_DEFINES: it leaves nothing out)
    defines = [words[i + 1] if w == "-D" and i + 1 < len(words) else w[2:] for i, w in enumerate(words)
               if w.startswith(("-D", "--define"))]
    if IDENTICAL_DEFINES[0] not in defines or set(defines) - set(IDENTICAL_DEFINES):
        print("capi_split: fast-only files stay in the identical keys: the build's defines are %s" % (defines or "none"),
              file=sys.stderr)
        return frozenset()
    import fast_only_lint  # tools/ops
    skip, problems = fast_only_lint.key_skip(Path(tree))
    if problems:
        print("capi_split: FAST-ONLY FILES STAY IN THE IDENTICAL KEYS: tools/ops/fast_only_lint.py refuses %d (first: %s); "
              "the marked files those refusals concern are keyed, so a fast-only edit of one of them rebuilds `identical`; "
              "%d marked files are still left out" % (len(problems), problems[0], len(skip)), file=sys.stderr)
    return skip


def seam_digests(tree, roots, workers, skip=(), walked=None):
    """THE SEAM OF EACH UNIT WITH THE FRONT (module note THE SEAMS; audit of lane fix-round2b): unit -> sha256 over the
    staged modules both the front's root and the unit's root reach (path and bytes, in path order), the code compiled
    on both sides of their seam, less `skip` (`identical_key_skip`: no identical library compiles them). {} when `roots`
    holds no front. The roots are walked together (`closures`: each file parsed once, across `workers` processes)
    unless WALKED gives {name: the tree-relative files its closure reads} from a walk of this tree already made
    (core_reach.tree_facts); each file of a seam is hashed once (`file_digests`), not once per unit that shares it."""
    names = [n for n, _ in roots]
    if "front" not in names:
        return {}
    skip = frozenset(skip)
    if walked is None:
        walked = {name: {p.relative_to(tree).as_posix() for p in order}
                  for name, (order, _missing) in closures(tree, roots, workers, skip).items()}
    rels = {name: set(walked[name]) - skip for name in names}
    shared = {name: sorted(rels[name] & rels["front"]) for name in names if name != "front"}
    digest = file_digests(tree, [p for paths in shared.values() for p in paths], workers)
    out = {}
    for name in names:
        if name == "front":
            continue
        h = hashlib.sha256()
        for path in shared[name]:
            h.update(path.encode() + b"\0" + digest[path])
        out[name] = h.hexdigest()
    return out


class MemoryGate:
    """THE MEMORY ADMISSION of `build` (lane fix-round2b; audit of it), used under the build's lock. `need` is a unit's
    peak (measured, else estimated). A unit alone always starts, and the reading taken then (`base`, the memory for
    compiles while none of ours runs) is exact. Beside running units, a unit starts while the running peaks plus its own
    fit the memory for compiles, re-read at every decision (each slot that frees, and every 30 s a unit waits):
    `max(base, fresh)` so that our own running units (whose memory the fresh reading no longer counts, while their peaks
    are counted again on top of it) do not halve the parallelism; capped by `fresh + running peaks`, which is never less
    than what our units can still use, so that when OTHER jobs grew after `base` was read the stale `base` cannot admit
    more than the memory now there (the lane's `max` alone could: audit of lane fix-round2b). Cannot starve: a waiting
    unit starts at the latest when nothing of ours runs. One memory reading per `fits`; a decision asks it for the unit
    itself and for each LARGER unit ahead of it in THE ORDER (compile_sched.Turn), never per unit of work."""

    def __init__(self, reserve_gib, read=None, ledger=None):
        self.read = read or fanout.mem_available_gib
        self.reserve = float(reserve_gib)
        self.ledger = ledger  # BoxLedger: the box's shared ledger when this build is a box job's unit, else None
        self.n = 0
        self.gib = 0.0
        self.base = self.available()

    def available(self):
        return self.read() - self.reserve

    def fits(self, need):
        if self.n == 0:
            self.base = self.available()
            return True
        fresh = self.available()
        if self.gib + need > min(max(self.base, fresh), fresh + self.gib):
            return False
        # beside our running units, also within the box's budget less every other job's entries, and while the
        # compiles of every library build on the box leave a core (BoxLedger)
        return self.ledger is None or (self.gib + need <= self.ledger.room_gib() and self.ledger.core_free(self.n))

    def admit(self, need):
        """`fits` then `start`, as one decision under the box ledger's lock (the other jobs' schedulers decide under it)."""
        with self.ledger.locked() if self.ledger is not None else contextlib.nullcontext():
            if not self.fits(need):
                return False
            self.start(need)
            return True

    def start(self, need):
        self.n += 1
        self.gib += need
        if self.ledger is not None:
            self.ledger.publish(self.gib, self.n)

    def finish(self, need):
        self.n -= 1
        self.gib -= need
        if self.ledger is not None:
            with self.ledger.locked():
                self.ledger.publish(self.gib, self.n)


class BoxLedger:
    """THE BOX'S MEMORY LEDGER seen from a build that is one unit of a box job (lane w8-boxlock, 2026-12-12;
    tools/ops/box_mem_sched.sh, header UNIT MEMORY THAT GROWS). The job's scheduler admitted this build with an entry
    of its largest compile ($SCHED_LEDGER_ENTRY, "<unit pid> <kB>") and exported the box's budget ($SCHED_BUDGET_KB).
    `room_gib` is that budget less every OTHER live entry and reservation (the files the scheduler reads, under the
    same $SCHED_HOME/ledger.lock), so this build's compiles never take memory another job was promised; `publish`
    rewrites this build's own entry to what its compiles reserve now, never below the estimate it was admitted with, so
    the other jobs see it. Before: a split library reserved the whole budget to run alone (212.5 GB on cpc1, which
    deadlocked against another job's waiting compiles), or a smaller entry while its gate filled the free memory
    unaccounted. Reads a few small files per admission, never per unit of work.
    THE CORES ACROSS LIBRARY BUILDS (2026-12-16: the release build's libraries run side by side,
    tools/ops/capi_release_build_job.sh). Each build's worker count is the box's cores, so seven builds beside each
    other could start seven times the cores where memory allowed. `publish` also writes how many compiles this build
    runs ($SCHED_HOME/compiles/<its entry's name>, "<unit pid> <count>", beside the ledger and under the same lock) and
    `core_free` admits one more only while the compiles of every OTHER live build plus this build's own stay under the
    cores (`cores`: the allocation's, fanout.cores_allowed). A build that runs nothing always starts one compile, so
    none starves. Only library builds write and read the counts; the schedulers do not."""

    GIB_KB = 1048576

    def __init__(self, entry, budget_kb, cores=None):
        self.entry = Path(entry)
        self.home = self.entry.parent.parent
        self.budget_kb = int(budget_kb)
        self.floor_kb = None  # the scheduler's estimate, read from the entry the first time it is there
        self.cores = cores    # None: the allocation's cores, read when first asked

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        entry, budget = env.get("SCHED_LEDGER_ENTRY", ""), env.get("SCHED_BUDGET_KB", "")
        if not entry or not budget.isdigit() or not Path(entry).parent.is_dir():
            return None
        return cls(entry, budget)

    @staticmethod
    def _live(path):
        """(pid, kB) of a ledger or reservation file whose process lives, else None."""
        try:
            fields = path.read_text().split()
            pid, kb = int(fields[0]), int(fields[1])
        except (OSError, ValueError, IndexError):
            return None
        try:
            os.kill(pid, 0)
        except PermissionError:
            pass
        except OSError:
            return None
        return pid, kb

    @contextlib.contextmanager
    def locked(self):
        """The ledger's lock, flock(2) on $SCHED_HOME/ledger.lock as the schedulers take it (`flock 8`)."""
        import fcntl
        with open(self.home / "ledger.lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def others_kb(self):
        total = 0
        for sub in ("ledger", "reserve"):
            d = self.home / sub
            for path in (d.iterdir() if d.is_dir() else ()):
                if path == self.entry:
                    continue
                got = self._live(path)
                if got:
                    total += got[1]
        return total

    def room_gib(self):
        return (self.budget_kb - self.others_kb()) / float(self.GIB_KB)

    def others_compiles(self):
        """The compiles every OTHER live library build on the box runs now (THE CORES ACROSS LIBRARY BUILDS). A count
        is read only while the build's LEDGER ENTRY of the same name is there for the same live process: the scheduler
        removes that entry when the build ends (tools/ops/box_mem_sched.sh), while nothing removes a count file, so a
        build that was killed with compiles running leaves its count behind; read by the process number alone, a
        number the system gave to another process later would hold those cores against every later build."""
        d = self.home / "compiles"
        total = 0
        for path in (d.iterdir() if d.is_dir() else ()):
            if path.name == self.entry.name or path.name.endswith(".tmp"):
                continue
            got = self._live(path)
            held = self._live(self.entry.parent / path.name) if got else None
            if got and held and held[0] == got[0]:
                total += got[1]
        return total

    def core_free(self, mine):
        """Whether this build, running `mine` compiles, may start one more: always when it runs none, else while every
        library build's compiles on the box stay under the cores."""
        if mine <= 0:
            return True
        if self.cores is None:
            self.cores = fanout.cores_allowed()
        return mine + self.others_compiles() < max(1, int(self.cores))

    def publish(self, gib, compiles=None):
        own = self._live(self.entry)
        if own is None:  # the scheduler writes the entry once the unit has started: nothing to keep up yet
            return
        if self.floor_kb is None:
            self.floor_kb = own[1]
        kb = max(self.floor_kb, int(gib * self.GIB_KB))
        tmp = self.entry.with_name(self.entry.name + ".tmp")
        tmp.write_text("%d %d\n" % (own[0], kb))
        os.replace(tmp, self.entry)
        if compiles is None:
            return
        count = self.home / "compiles" / self.entry.name
        try:
            count.parent.mkdir(exist_ok=True)
            tmp = count.with_name(count.name + ".tmp")
            tmp.write_text("%d %d\n" % (own[0], max(0, int(compiles))))
            os.replace(tmp, count)
        except OSError:
            pass  # the count is the cores' gate only: without it the memory gate still holds


def kept_peak_lines(text, rebuilt):
    """The rows of an existing peaks.tsv (`text`, header first) a build of chosen units keeps: every unit it did not
    rebuild (`rebuilt`), as written."""
    return [line for line in text.splitlines()[1:] if line.strip() and line.split("\t")[0] not in rebuilt]


def judge_kept_rows(old_rows, front_name, units_build, rebuilt, front_seams, file_sha):
    """The rows of an existing units.json a build keeps, and the refusals (THE SEAMS; audit of lane fix-round2b).
    Rows of another front (another column in the directory) are kept as they are. Rows of this front: a whole build
    (`units_build` False) replaces them all; a build of chosen units keeps every unit it did not rebuild (`rebuilt`)
    only when its library is still there with its row's bytes (`file_sha(file)`: the sha256 of the file in the out
    directory, None when it is gone) and its `seam` is the one the front beside it was built with (`front_seams`):
    any other kept unit is refused in words and left out. Returns (kept rows, refusal lines)."""
    kept, problems = [], []
    for r in old_rows:
        if r.get("front") != front_name:
            kept.append(r)
            continue
        if not units_build or r.get("unit") in rebuilt:
            continue
        unit, name = r.get("unit", "?"), r.get("file", "")
        sha = file_sha(name) if name else None
        if sha is None:
            problems.append("unit %s: its library %s is gone from the out directory (rebuild it: --units %s)"
                            % (unit, name or "?", unit))
        elif sha != r.get("sha256"):
            problems.append("unit %s: %s is not the library its row recorded (sha256 differs; rebuild it: --units %s)"
                            % (unit, name, unit))
        elif unit not in front_seams:
            problems.append("unit %s: the front %s records no seam for it (a front built before seams were recorded,"
                            " or without this unit): rebuild the whole split once" % (unit, front_name))
        elif r.get("seam") != front_seams[unit]:
            problems.append("unit %s: STALE beside the front %s: the code both compile differs from the front's "
                            "(seam %s, front's %s); rebuild it: --units %s"
                            % (unit, front_name, (r.get("seam") or "none")[:12], front_seams[unit][:12], unit))
        else:
            kept.append(r)
    return kept, problems


def newest_peaks():
    """The newest peaks.tsv a split build wrote in this checkout (build/capi*/peaks.tsv, build/capi_split/*/peaks.tsv),
    or "" (round 3: a measured peak decides; the module estimate is rough)."""
    found = [p for pattern in ("build/capi*/peaks.tsv", "build/capi_split/*/peaks.tsv") for p in REPO.glob(pattern)]
    return str(max(found, key=lambda p: p.stat().st_mtime)) if found else ""


def read_peaks(path):
    """unit -> measured peak GiB from a peaks.tsv a build wrote (default: `newest_peaks`). A unit whose compile
    failed keeps its peak as a LOWER BOUND (the row's rc is not 0)."""
    out = {}
    path = path or newest_peaks()
    if path and Path(path).is_file():
        for line in Path(path).read_text().splitlines()[1:]:
            cols = line.split("\t")
            # (lane w1462: an ended compile whose peak nothing read is written -1.00, which the words "", "-1" let
            # through: the unit was then planned at -1 GiB, always admitted, and its estimate never used)
            if len(cols) >= 3 and compile_outcome.number(cols[2]) > 0:
                out[cols[0]] = float(cols[2])
    return out


def plan(m, tree, roots, peaks):
    """Per root: modules, lines, estimated (or measured) peak, shared with the front, shared with other units, the
    modules it alone reaches; and the front's modules outside core/ and capi/ (the seams still to cut)."""
    rel = {}
    for name, root in roots:
        order, _missing = closure(tree, root)
        rel[name] = {p.relative_to(tree).as_posix() for p in order}
    # a build of chosen units (`build --units u`) may leave the front out: a unit's own figures do not need it (lane
    # fix-round2b: `--units <one unit>` stopped here with KeyError 'front')
    front = rel.get("front", set())
    rows = []
    for name, _root in roots:
        mods = rel[name]
        others = set().union(*[rel[o] for o, _ in roots if o not in (name, "front")]) if len(roots) > 2 else set()
        own = mods - front - others if name != "front" else mods - others
        est = len(mods) * float(m["mib_per_module"]) / 1024.0
        shared_dirs = {}
        for p in (mods & others):
            top = p.split("/")[0]
            shared_dirs[top] = shared_dirs.get(top, 0) + 1
        rows.append({
            "unit": name, "modules": len(mods), "lines": lines_of([tree / p for p in mods]),
            # a MEASURED peak decides; without one the module estimate is rough (memory follows what a root
            # instantiates, not what it imports: round 3 measured 2-13 MiB a staged module)
            "est_gib": round(est, 1), "measured_gib": peaks.get(name),
            "over_budget": (peaks[name] if name in peaks else est) > float(m["budget_gib"]),
            "shared_with_front": len(mods & front) if name != "front" else None,
            "shared_with_units": len(mods & others), "own": len(own),
            "shared_dirs": sorted(shared_dirs.items(), key=lambda kv: -kv[1])[:10],
        })
    seams = {}
    for p in front:
        top = p.split("/")[0]
        if top not in ("core", "capi"):
            seams[top] = seams.get(top, 0) + 1
    return rows, sorted(seams.items(), key=lambda kv: -kv[1])


def print_plan(rows, seams, budget):
    print("%-14s %8s %9s %8s %8s %8s %8s %6s" % ("unit", "modules", "lines", "est_GiB", "meas_GiB", "w_front",
                                                  "w_units", "own"))
    for r in rows:
        print("%-14s %8d %9d %8.1f %8s %8s %8d %6d%s" % (
            r["unit"], r["modules"], r["lines"], r["est_gib"],
            "-" if r["measured_gib"] is None else "%.1f" % r["measured_gib"],
            "-" if r["shared_with_front"] is None else r["shared_with_front"], r["shared_with_units"], r["own"],
            ("  OVER %d GiB" % budget if r["measured_gib"] is not None else "  OVER %d GiB? (rough estimate)" % budget)
            if r["over_budget"] else ""))
    print("est_GiB is ROUGH (modules x mib_per_module, tools/ops/capi_units.json mib_per_module_basis); meas_GiB is a "
          "build's peaks.tsv (a failed compile's peak is a lower bound)")
    print("front: family code still reached (top directories outside core/ and capi/, modules): "
          + ", ".join("%s %d" % kv for kv in seams[:25]))


# ---------------------------------------------------------------- build


# the device code's own markers (capi_build.sh reads the same): the PTX `.target sm_NN` line and the AMD code object's
# triple, `amdgpu9.42-amd-amdhsa-unknown-gfx942` from Mojo 1.2.0 (measured 2026-12-16: release build cpc1-0021 was
# refused although 22 of its 29 units carried gfx942 code) or the older `amdgcn-amd-amdhsa--gfxNNN`. A bare `sm_` /
# `gfx` word is not device code: the core's refusal texts name sm_80, sm_89 and gfx942 in every library.
_ARCH = re.compile(rb"\.target[ \t]+(sm_[0-9]+[a-z]*)|amd(?:gcn|gpu[0-9a-f.]*)-amd-amdhsa-[a-z]*-(gfx[0-9a-f]+)")
#: path -> the architectures read back from it (library_target_problems), for the build's whole-split check
ARCHS_READ = {}


def library_target_problems(path, target):
    """Why one built library does not fit its target, or [] (tools/ops/capi_build.sh runs the same two gates on the
    single library; lane lost-mechanisms restored them from the old build_sets.sh): a GPU library must carry device
    code for its own target (read back from its bytes), and Linux x86-64 host code must stay at x86-64-v3
    (tools/ops/isa_baseline_linux.py; objdump required)."""
    out = []
    if target.startswith(("sm_", "gfx")):
        # a split unit may hold no kernel at all (a host-only family table): it is refused only when it carries device
        # code for ANOTHER architecture; `build` then refuses a split build in which no library carries the target
        archs = sorted({(a or b).decode() for a, b in _ARCH.findall(Path(path).read_bytes())})
        ARCHS_READ[str(path)] = archs
        if archs and archs != [target]:  # one architecture per library, the target (the old build_sets.sh)
            out.append("%s: device code for %s, not for %s" % (Path(path).name, ",".join(archs), target))
    if sys.platform.startswith("linux") and os.uname().machine == "x86_64":
        # objdump is required (`build` refuses before compiling without it): a skipped baseline is not a pass
        out += isa_baseline_linux.library_problems(path)
    if sys.platform == "darwin" and isa_baseline_macos.scan(str(path)) != 0:
        out.append("%s: above the Apple M1 baseline or not disassembled (tools/ops/isa_baseline_macos.py, printed "
                   "above)" % Path(path).name)
    return out


def export_problems(path, target, mode, header_text=None, symbols=None, links=None):
    """Why a library placed from a store may not ship by its dynamic tables, or [] (`audit_library`): it links Python;
    a unit (libmojolearn_unit_<unit><suffix>) does not export its entry mjunit_<unit>_v1 or exports a mojolearn_*
    symbol; the front (libmojolearn_core<suffix>) lacks a function of the header. The same three checks `build` runs
    on what it compiled. `header_text`, `symbols` and `links`: the header's text, `exported(path)` and `linked(path)`
    when the caller has them (the tests)."""
    path = Path(path)
    suffix = library_suffix(target, mode)
    out = []
    links = linked(path) if links is None else links
    if "python" in links.lower():
        out.append("%s links Python" % path.name)
    symbols = exported(path) if symbols is None else symbols
    if path.name == "libmojolearn_core" + suffix:
        text = (SRC / HEADER).read_text() if header_text is None else header_text
        missing = [fn for fn in HEADER_FN.findall(text) if fn not in symbols]
        if missing:
            out.append("%s: %d functions of %s are not exported (%s)" % (path.name, len(missing), HEADER,
                                                                        " ".join(missing[:6])))
    elif path.name.startswith("libmojolearn_unit_") and path.name.endswith(suffix):
        unit = path.name[len("libmojolearn_unit_"):len(path.name) - len(suffix)]
        if "mjunit_%s_v1" % unit not in symbols:
            out.append("%s does not export mjunit_%s_v1" % (path.name, unit))
        leaked = sorted(s for s in symbols if s.startswith("mojolearn_"))
        if leaked:
            out.append("%s exports mojolearn_* symbols: %s" % (path.name, " ".join(leaked[:8])))
    else:
        out.append("%s is neither the front nor a unit of %s %s" % (path.name, target, mode))
    return out


def audit_library(path, target, mode, flags):
    """THE AUDITS OF A LIBRARY THIS BUILD DID NOT COMPILE (2026-12-16: a library placed from the unit store into a
    directory that ships, tools/ops/unit_store.py --audit-fetched; the release build job asks for it). Every gate
    `build` runs on a library after its compile, in the form that REWRITES NOTHING: the identical NVIDIA PTX audit (no
    contractable or approximate op left: the .rn pin was applied when the library was built), the architecture
    read-back and the host baseline (x86-64-v3 on Linux, the M1 baseline on macOS), the native-cubin audit (nothing left
    for the driver to compile), the Metal AIR audit, the AMD approximate-instruction audit and the OWNED HOST MATH audit
    (no libm import left). A stored library passed them when it was built, and the store's sha256 says the stored bytes
    are those; its runtime directory is then repointed (other bytes), so its verdict is not reused: the audits run
    again on the bytes that ship. Returns the refusal lines ([]: it passes). A unit with no device code passes the
    device audits, as in `build`; an audit that cannot run (no disassembler) is a refusal, never a pass.
    AUDIT of 2026-12-16: `build` also refuses a library that links Python, a unit that does not export its entry or
    exports a mojolearn_* symbol, and a front that lacks a function of the header; the repointing rewrites the
    library's dynamic tables, where those are read, so they are read again here on the placed bytes
    (`export_problems`). When a build ran beside the placed libraries it checked them too; when every library came
    from a store, nothing else does."""
    path, text, problems = Path(path), " ".join(flags), []
    try:
        problems += export_problems(path, target, mode)
        if ptx_contract.pinned(target, mode):
            _row, errors = ptx_contract.pin_file(path, text, require_ptx=False, rewrite=False)
            problems += errors
        problems += library_target_problems(path, target)
        if cubin_contract.pinned(target, mode):
            report = cubin_contract.audit_file(path, target)
            problems += ["%s: %s" % (path.name, e) for e in report["errors"]]
        if target == "metal":
            problems += macos_floor.target_problems(path.name, path.read_bytes())
        if air_contract.pinned(target, mode) and air_contract.modules(path.read_bytes()):
            dis = air_contract.find_llvm_dis()
            if not dis:
                problems.append("%s: no llvm-dis for the Metal identical AIR audit (set MOJOLEARN_LLVM_DIS)" % path.name)
            else:
                problems += air_contract.errors_of(air_contract.audit_file(path, dis, None, text))
        if hip_contract.pinned(target, mode):
            objdump = hip_contract.find_disassembler()
            if not objdump:
                problems.append("%s: no llvm-objdump with the amdgcn target for the AMD identical audit (set "
                                "MOJOLEARN_LLVM_OBJDUMP)" % path.name)
            else:
                report = hip_contract.audit_file(path, objdump, target, None, text)
                if report["code_objects"] == 0 and report["errors"] == ["no AMDGPU code object embedded"]:
                    report["errors"] = []  # a unit with no kernel
                problems += hip_contract.errors_of(report)
        if host_math.staged(target, mode):
            _row, errors = host_math.audit_file(path)
            problems += errors
    except (OSError, ValueError, RuntimeError, AssertionError, subprocess.SubprocessError) as exc:
        problems.append("%s: its audits could not be read to the end: %r" % (path.name, exc))
    return problems


def audit_directory(out_dir, target, mode, flags, files=None, workers=None):
    """`audit_library` over the libraries of the column in `out_dir` (`files`: these file names; None: the front and
    every unit row of this front in units.json), side by side on a thread pool sized from the cores (each is reads and
    a disassembler's subprocess). Returns (files audited, refusal lines); a named file that is not there is a refusal."""
    out_dir = Path(out_dir)
    if files is None:
        front = "libmojolearn_core" + library_suffix(target, mode)
        try:
            rows = json.loads((out_dir / UNITS_MANIFEST).read_text()).get("units", [])
        except (OSError, ValueError):
            rows = []
        files = [front] + sorted(r["file"] for r in rows if isinstance(r, dict) and r.get("front") == front
                                 and r.get("file"))
    files = list(files)
    problems = ["%s: not in %s" % (f, out_dir) for f in files if not (out_dir / f).is_file()]
    present = [f for f in files if (out_dir / f).is_file()]
    workers = max(1, min(len(present) or 1, workers or fanout.cores_allowed()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for found in pool.map(lambda f: audit_library(out_dir / f, target, mode, flags), present):
            problems += found
    return len(present), problems


def target_flags(target, mode):
    """The column's flags: capi_build.sh --print-flags, the one source of a column's flags."""
    return subprocess.run(["bash", str(REPO / "tools" / "ops" / "capi_build.sh"), "--target", target, "--mode", mode,
                           "--print-flags"], check=True, capture_output=True, text=True).stdout.split()


def library_suffix(target, mode):
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    return ("" if target == "host" else "_%s_%s" % (target, mode)) + ext


def exported(path):
    if sys.platform == "darwin":
        out = subprocess.run(["nm", "-gU", str(path)], capture_output=True, text=True).stdout
        return {line.split()[-1].lstrip("_") for line in out.splitlines() if line.strip()}
    out = subprocess.run(["nm", "-D", "--defined-only", str(path)], capture_output=True, text=True).stdout
    return {line.split()[-1] for line in out.splitlines() if line.strip()}


def linked(path):
    tool = ["otool", "-L"] if sys.platform == "darwin" else ["ldd"]
    return subprocess.run(tool + [str(path)], capture_output=True, text=True).stdout


def stage_directory(target, mode):
    """THE STAGING DIRECTORY OF A BUILD IS THE SAME EVERY TIME (lane w506, 2026-12-18; Andrew: "we should take time
    stamps out of file path and link ids other code signatures that change"). Returns (the directory, its lock file or
    None).

    Measured on two Mac builds of one source (0.9.1, commits a63afc61a6 and a0bed0ba0e): 28 of 29 unit libraries were
    byte-identical and the front library differed in 133 bytes. The Mojo compiler writes the ABSOLUTE path of the
    staged root it compiles into the front (`<stage>/capi/mojolearn_core_capi.mojo`, in a bounds-check message, and a
    symbol named from that string's hash), and the stage was `tempfile.mkdtemp`: a new random name every build. The
    link's UUID is a hash of the file and the ad hoc signature hashes its pages, so both moved with those bytes. With
    one fixed directory per (target, mode) the path is the same in every build of a column, on this machine and on
    every box whose temporary directory is the same (/tmp on Linux), and so are the UUID and the signature: a front
    linked again from unchanged inputs is the same bytes (tools/ops/unit_store.py THE ALARM reports it when not).
    $MOJOLEARN_STAGE_HOME names another home for it.

    One build at a time per (target, mode): the lock file holds the builder's process id. A second build of the same
    column on the machine while the first lives does not wait (the cores are not left idle): it stages in a random
    directory as before and says, loudly, that the front it links is not reproducible (the store keeps one front per
    key, so only the first one stored ships). A lock whose process is gone is taken over and its directory emptied."""
    home = Path(os.environ.get("MOJOLEARN_STAGE_HOME") or tempfile.gettempdir()) / "mojolearn-capi-split"
    name = "%s_%s" % (target, mode)
    tree, lock = home / name, home / (name + ".pid")
    try:
        home.mkdir(parents=True, exist_ok=True)
        for _attempt in (1, 2):
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                try:
                    owner = int(lock.read_text().strip() or "0")
                    os.kill(owner, 0)
                    alive = owner > 0
                except (OSError, ValueError):
                    alive = False
                if alive:
                    break
                lock.unlink(missing_ok=True)   # (its builder is gone: taken over)
                continue
            with os.fdopen(fd, "w") as fh:
                fh.write("%d\n" % os.getpid())
            shutil.rmtree(tree, ignore_errors=True)
            return tree, lock
    except OSError as exc:
        print("capi_split: the fixed staging directory %s could not be taken (%s)" % (tree, exc), flush=True)
    print("capi_split: NOT REPRODUCIBLE: another build of %s %s holds %s, so this one stages in a random directory and "
          "the front it links embeds that name (its bytes differ from any other build's)" % (target, mode, tree),
          flush=True)
    return Path(tempfile.mkdtemp(prefix="capi_split_")), None


def compile_one(tree, name, root, out, flags, jobs, log, slot, pixi):
    """One unit's compile: (exit code, seconds, peak GiB or -1, the compiler's account). The peak is the compiler's
    maximum resident set and the account its own real, user and system seconds (GNU time on Linux; the BSD time -l
    report on macOS), read from the unit's log (tools/ops/compile_sched.py `time_prefix` and `usage`: the wrapper and
    its reading, outside this keyed file; the command line it wraps is built here). `seconds` is this call's wall time:
    with --slot it includes the wait for a compile slot, which the account's real seconds do not."""
    # macOS: the INSTALL NAME is @rpath/<file> from the link (lane w755, 2026-12-23), as tools/ops/capi_wheel.py pack
    # sets it on every shipped library and as the selector and libMojolearnMath are linked. ld's own default is the -o
    # path, so every library held the absolute name of its round's out directory: a program linked against a library
    # copied elsewhere loaded the directory it was built in, and two rounds of one source never had one code digest
    # (tools/ops/built_bytes.py reads the staging directory, the checkout and the toolchain as fixed words, not this)
    # LC_UUID needs no flag: ld makes it from a hash of the output's content (man ld, -random_uuid and -no_uuid). Rounds
    # 24 and 25 of linalg differed in 49 bytes, which is the name's one digit (r24, r25), the UUID's 16 and the 32 of
    # the one signed page that holds both. Left naming a path: LC_RPATH (the checkout's runtime directory) and the
    # front's staging directory
    named = ["-Xlinker", "-install_name", "-Xlinker", "@rpath/" + Path(out).name] if sys.platform == "darwin" else []
    cmd = ["mojo", "build", "-j", str(jobs), "--emit", "shared-lib"] + flags + named + ["-I", ".", "-o", str(out), root]
    timed = compile_sched.time_prefix() + cmd
    shell = ["bash", "-c", 'cd "$1" && shift && exec "$@"', "_", str(tree)] + timed
    if pixi:
        shell = ["pixi", "run", "--manifest-path", str(REPO / "pixi.toml")] + shell
    if slot:
        shell = ["bash", str(REPO / "tools" / "compile_slot.sh")] + shell
    # THE EXIT STATUS IS 0 ONLY WHEN IT COMPILED (lane w1462; compile_outcome.py THE RULE): what an earlier build left at
    # `out` is removed first, and an exit 0 with no new library there is not 0. `used["outcome"]` says what it was. A
    # compile that was ended has for its peak what the memory watcher saw it hold (a lower bound, as any failed unit's)
    started = time.time()
    compile_outcome.clear_artifact(out)
    with open(log, "wb") as sink:
        rc = subprocess.run(shell, stdout=sink, stderr=subprocess.STDOUT, cwd=str(REPO)).returncode
    seconds = int(time.time() - started)
    text = Path(log).read_text(errors="replace")
    used = compile_sched.usage(text)
    used["outcome"] = outcome = compile_outcome.judge(rc, out, text)
    return outcome["rc"], seconds, max(used["peak_gib"], outcome["seen_gib"]), used


def build(m, args):
    began = time.time()
    problems = check(m)
    if problems:
        print("capi_split: the unit map does not hold:\n  " + "\n  ".join(problems))
        return 2
    # --flags: capi_build.sh --split passes the column's flags with its --define arms; else the column's own
    flags = args.flags.split() if args.flags else target_flags(args.target, args.mode)
    suffix = library_suffix(args.target, args.mode)
    out_dir = Path(args.out_dir or (REPO / "build" / "capi_split" / ("%s_%s" % (args.target, args.mode)))).resolve()
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    stage_lock = None
    if args.keep_stage:
        tree = Path(args.keep_stage).resolve()
    else:
        tree, stage_lock = stage_directory(args.target, args.mode)
    tree.mkdir(parents=True, exist_ok=True)
    # THE BUILT BYTES (tools/ops/built_bytes.py): the paths this build can write into its libraries (this staging
    # directory, the checkout, the toolchain's environment), read as fixed words by each library's `code_sha256` below
    digest_paths = built_bytes.build_paths(tree, REPO)
    try:
        roots = stage(m, tree)
        all_roots = list(roots)  # every staged root: the seams of the whole library are read from them (THE SEAMS)
        if args.units:
            wanted = {u for u in args.units.split(",") if u}
            unknown = sorted(wanted - {r[0] for r in roots})
            if unknown:
                print("capi_split: REFUSING: --units names no staged root: %s (roots: %s)"
                      % (" ".join(unknown), " ".join(sorted(r[0] for r in roots))))
                return 2
            roots = [r for r in roots if r[0] in wanted]
        # --reuse-from (lane w755; tools/ops/unit_reuse.py, which no key hashes): the libraries of an earlier build's
        # directory whose key is this tree's are copied into the out directory with their units.json rows, and the build
        # goes on as a build of chosen units over the rest: every check below reads the whole directory
        reuse = None
        if args.explain and not args.reuse_from:
            print("capi_split: REFUSING: --explain says what a build --reuse-from DIR would compile: name DIR")
            return 2
        if args.reuse_from:
            import unit_reuse
            reuse = unit_reuse.Reuse(m, tree, all_roots, args.target, args.mode, flags, out_dir, args.reuse_from)
            if args.explain:
                reuse.explain(roots)
                return 0
            roots = reuse.take(roots)
            if reuse.hits:
                args.units = ",".join(n for n, _ in roots) or "none"
        # the measured peaks: --peaks, else this out directory's own (a one-unit rebuild beside an existing build plans
        # from that build's measurement), else the newest in the checkout
        own_peaks = out_dir / "peaks.tsv"
        peaks_path = args.peaks or (str(own_peaks) if own_peaks.is_file() else newest_peaks())
        peaks = read_peaks(peaks_path)
        # this target's own history (compile_sched: compile_history.tsv, keyed by target, mode and unit). A peaks.tsv
        # does not say which column wrote it (two columns built into one directory share it: the Apple metal build was
        # planned from the host build's peaks), so without an explicit --peaks a unit's peak of THIS target comes first
        measured = compile_sched.history_for(args.target, args.mode, out_dir, REPO, peaks_path)
        if not args.peaks:
            peaks.update(compile_sched.target_peaks(measured))
        rows, _seams = plan(m, tree, roots, peaks)
        need = {r["unit"]: (peaks.get(r["unit"]) or r["est_gib"]) for r in rows}
        # THE ORDER (module note): the compiler seconds of each unit's last good compile OF THIS TARGET, longest first;
        # a unit never measured first; with none the largest memory first. The threads start in it and `turn` keeps it.
        # (peaks.tsv ranks nothing)
        sequence, how = compile_sched.plan_order([r[0] for r in roots], need, args.target, args.mode, out_dir, REPO,
                                                 peaks_path, got=measured)
        roots.sort(key=lambda r: sequence.index(r[0]))
        turn = compile_sched.Turn(sequence)
        jobs = int(os.environ.get("MOJOLEARN_COMPILE_JOBS", "1"))
        cores = max(1, fanout.cores_allowed() - args.reserve_cores)
        # the memory for compiles, read at launch and RE-READ at every admission (`MemoryGate`: each worker slot that
        # frees, and every 30 s while a unit waits): a launch beside other compilers read "-1 GiB" once and then built
        # one unit at a time on an idle 32-core box after they had finished (lane fix-round2b)
        # (a box job's unit: also within the box ledger's room, its own entry kept up; BoxLedger)
        gate = MemoryGate(args.reserve_gib, ledger=BoxLedger.from_env())
        budget = gate.base
        workers = args.workers or max(1, min(cores, len(roots)))
        pixi = shutil.which("mojo") is None
        print("capi_split: %s %s, %d libraries, up to %d at once (%d cores allowed, %.0f GiB for compiles, peaks: %s) "
              "-> %s" % (args.target, args.mode, len(roots), workers, cores, budget,
                         "measured" if peaks else "estimated", out_dir), flush=True)
        print("capi_split: order (%s): %s" % (how, " ".join(sequence)), flush=True)
        results = {}
        outcomes = {}  # unit (or "front") -> its record (compile_outcome.settle): whether it compiled, and what it was
        front_name = "libmojolearn_core" + suffix
        # unit (or "front") -> THE DEVICE PROGRAM of its pinned PTX (tools/ops/ptx_contract.py program_digest), read in
        # its worker between the `.rn` pin and the native cubin stage; an NVIDIA `identical` build only
        programs = {}
        account = {}  # unit -> the compiler's account (compile_sched.usage) and "wait_s", the seconds before its start
        hip_objdump = None
        if hip_contract.pinned(args.target, args.mode):
            hip_objdump = hip_contract.find_disassembler()
            if not hip_objdump:
                print("capi_split: REFUSING: no llvm-objdump with the amdgcn target for the AMD identical audit "
                      "(set MOJOLEARN_LLVM_OBJDUMP)")
                return 2
        air_dis = None
        if air_contract.pinned(args.target, args.mode):
            air_dis = air_contract.find_llvm_dis()
            if not air_dis:
                print("capi_split: REFUSING: no llvm-dis for the Metal identical AIR audit (set MOJOLEARN_LLVM_DIS)")
                return 2
        if sys.platform.startswith("linux") and os.uname().machine == "x86_64" and not shutil.which("objdump"):
            # the x86-64-v3 baseline of every library needs it: refused before the compile, never skipped (audit of lane
            # lost-mechanisms; the box bootstrap installs binutils)
            print("capi_split: REFUSING: no objdump on this box for the x86-64-v3 CPU baseline (install binutils)")
            return 2
        cuda_tools = None
        if cubin_contract.pinned(args.target, args.mode):
            # STAGE "NATIVE CUBIN" (audit of lane lost-mechanisms, item P1): the pinned ptxas + fatbinary 12.5.82,
            # fetched and checked once for the whole build (tools/ops/cubin_contract.py `tools`)
            try:
                cuda_tools = cubin_contract.fetch_tools(cubin_contract.default_tools_dir())
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                print("capi_split: REFUSING: the pinned CUDA tools are not available: %s" % exc)
                return 2
        hm_py = None
        if host_math.staged(args.target, args.mode):
            # STAGE "OWNED HOST MATH" (switch MOJOLEARN_HOST_MATH_OWNED, default on; tools/ops/host_math.py): the Python
            # with LIEF found once, before any compile (refused in words without it), and libMojolearnMath built ONCE
            # into the out directory, beside the front and every unit (one small C compile: serial by nature)
            if host_math.owned_enabled():
                hm_py = host_math.lief_python()
                if not hm_py:
                    print("capi_split: REFUSING: no Python with LIEF for the OWNED HOST MATH stage (pixi install --locked "
                          "-e pkg; or MOJOLEARN_HOST_MATH_PYTHON; tools/ops/host_math.py)")
                    return 2
                try:
                    receipt = host_math.build_helper(out_dir)
                except (OSError, subprocess.SubprocessError) as exc:
                    print("capi_split: REFUSING: libMojolearnMath did not build (tools/ops/host_math.py helper): %s" % exc)
                    return 2
                with open(out_dir / "logs" / ("libMojolearnMath.%s_%s.json" % (args.target, args.mode)), "w") as rec:
                    rec.write(json.dumps(receipt, sort_keys=True) + "\n")
            else:
                hm_py = sys.executable  # the switch off: the audit alone, which needs no LIEF
        lock = threading.Condition()

        def library_of(name):
            return out_dir / (("libmojolearn_core" if name == "front" else "libmojolearn_unit_" + name) + suffix)

        def run(name, root):
            out = library_of(name)
            with lock:
                # this unit's turn (`compile_sched.Turn`: the first waiting unit of THE ORDER that fits; it asks the
                # gate only about larger units ahead), then the memory admission (`MemoryGate`), both under the lock
                while (gate.n >= workers or not turn.may_start(name, need, gate.fits)
                       or not gate.admit(need[name])):
                    lock.wait(timeout=30.0)  # woken when a slot frees; the timeout re-reads memory other jobs freed
                turn.started(name)
                lock.notify_all()  # the unit behind this one may be the next that fits
            waited = time.time() - compiling
            try:
                rc, secs, peak, used = compile_one(tree, name, root, out, flags, jobs, out_dir / "logs" /
                                                   (name + ".log"), args.slot, pixi)
                results[name] = (out, rc, secs, peak)
                account[name] = dict(used, wait_s=waited)
            finally:
                with lock:
                    gate.finish(need[name])
                    lock.notify_all()
            rc, secs, peak = results[name][1:]
            if rc == 0 and ptx_contract.pinned(args.target, args.mode):
                # STAGE "PTX .rn PIN" (switch MOJOLEARN_PTX_RN_PIN, default on; off: the audit alone, which fails a
                # contractable op): identical NVIDIA PTX made contraction-proof and audited HERE, in this library's
                # worker and before units.json hashes it (tools/ops/ptx_contract.py; the old build_sets.sh pass). A unit
                # with no PTX at all passes here; the whole-build read-back below asks that some library has device code
                row, errors = ptx_contract.pin_file(out, " ".join(flags), require_ptx=False)
                with open(out_dir / "logs" / (name + ".ptx.json"), "w") as rec:
                    rec.write(json.dumps(row) + "\n")
                for e in errors:
                    print("capi_split: REFUSING: " + e, flush=True)
                if errors:
                    rc = 5
                    results[name] = (out, rc, secs, peak)
            if rc == 0:
                # the architecture read-back and the x86-64-v3 host baseline of this library (capi_build.sh's gates, the
                # old build_sets.sh ones; lane lost-mechanisms), in its worker
                errors = library_target_problems(out, args.target)
                for e in errors:
                    print("capi_split: REFUSING: " + e, flush=True)
                if errors:
                    rc = 5
                    results[name] = (out, rc, secs, peak)
            if rc == 0 and ptx_contract.pinned(args.target, args.mode):
                # THE DEVICE PROGRAM (audit w521a, 2026-12-20; tools/ops/ptx_contract.py program_digest): the digest
                # of this library's pinned PTX with the `.version` and `.target` lines masked, read HERE, after the
                # pin and BEFORE the native cubin stage writes machine code over the PTX (after it the text is gone).
                # It goes into the library's row of units.json (and travels with it through the unit store), and
                # tools/ops/capi_wheel.py pack refuses a release whose NVIDIA `identical` libraries are not the device
                # program of the ONE library the release verifies (same_program_problems): what makes one
                # verification stand for every NVIDIA target. One read and one hash of the library, in its worker
                programs[name] = ptx_contract.program_digest(Path(out).read_bytes())
            if rc == 0 and cuda_tools:
                # STAGE "NATIVE CUBIN" (the old build_sets.sh:865-911 pass), AFTER the read-back (it reads the PTX's
                # .target, which this replaces): every module compiled by the pinned ptxas --fmad=false into a fatbin
                # written over its PTX, then audited (nothing left for the driver to JIT; a unit with no device code
                # passes)
                try:
                    rows = cubin_contract.patch_files([str(out)], cuda_tools[0], cuda_tools[1], None, args.target,
                                                      shutil.which("objdump"), out_dir / "cubin-failures")
                    report = cubin_contract.audit_file(out, args.target)
                    errors = ["%s: %s" % (out.name, e) for e in report["errors"]]
                    errors += ["%s: module unplaced and not JIT-invariant" % out.name
                               for r in rows for u in r["unplaced"] if not u["jit_invariant"]]
                except (RuntimeError, ValueError, AssertionError, OSError) as exc:
                    rows, report, errors = [], {}, ["%s: %s" % (out.name, exc)]
                with open(out_dir / "logs" / (name + ".cubin.json"), "w") as rec:
                    rec.write(json.dumps({"patch": rows, "audit": report}) + "\n")
                for e in errors:
                    print("capi_split: REFUSING: " + e, flush=True)
                if errors:
                    rc = 5
                    results[name] = (out, rc, secs, peak)
            if rc == 0 and args.target == "metal" and air_contract.modules(Path(out).read_bytes()):
                ARCHS_READ[str(out)] = ["metal"]  # this library embeds Metal code (the old check_gpu_embedded.py)
                # compiled for the one minimum macOS the package states (both modes; audit w704a)
                errors = macos_floor.target_problems(out.name, Path(out).read_bytes())
                for e in errors:
                    print("capi_split: REFUSING: " + e, flush=True)
                if errors:
                    rc = 5
                    results[name] = (out, rc, secs, peak)
            if rc == 0 and air_dis:
                # identical Metal AIR: fast math off, no approximate intrinsic (tools/ops/air_contract.py), in this
                # library's worker; a unit with no kernel embeds no AIR and is not refused here (the build's
                # whole-split check below asks that some library does)
                if str(out) in ARCHS_READ:
                    report = air_contract.audit_file(out, air_dis, None, " ".join(flags))
                    with open(out_dir / "logs" / (name + ".air.json"), "w") as rec:
                        rec.write(json.dumps(report) + "\n")
                    errors = air_contract.errors_of(report)
                    for e in errors:
                        print("capi_split: REFUSING: " + e, flush=True)
                    if errors:
                        rc = 5
                        results[name] = (out, rc, secs, peak)
            if rc == 0 and hip_objdump:
                # identical AMD machine code: no approximate instruction (tools/ops/hip_contract.py; the old
                # build_sets.sh audit), in this library's worker; its code objects in turn
                report = hip_contract.audit_file(out, hip_objdump, args.target, None, " ".join(flags))
                if report["code_objects"] == 0 and report["errors"] == ["no AMDGPU code object embedded"]:
                    report["errors"] = []  # a unit with no kernel (the whole-build read-back asks that some has one)
                with open(out_dir / "logs" / (name + ".hip.json"), "w") as rec:
                    rec.write(json.dumps(report) + "\n")
                errors = hip_contract.errors_of(report)
                for e in errors:
                    print("capi_split: REFUSING: " + e, flush=True)
                if errors:
                    rc = 5
                    results[name] = (out, rc, secs, peak)
            if rc == 0 and hm_py:
                # STAGE "OWNED HOST MATH" (capi_build.sh runs the same on the single library), LAST of this library's
                # gates (LIEF may move its dynamic tables; every byte-level pass above has run) and before units.json
                # hashes it: its libm imports renamed to libMojolearnMath's (a direct call, no wrapper), then audited;
                # a C99 math import or a libm dependency left refuses the library, every (library: symbol) pair named
                with open(out_dir / "logs" / (name + ".hostmath.json"), "w") as rec:
                    hm = subprocess.run([hm_py, str(REPO / "tools" / "ops" / "host_math.py"), "pin", str(out)],
                                        stdout=rec, stderr=subprocess.PIPE, text=True)
                for line in hm.stderr.splitlines():
                    print("capi_split: " + line, flush=True)
                if hm.returncode != 0:
                    print("capi_split: REFUSING: %s: identical host code imports the platform's math (stage OWNED HOST "
                          "MATH; %s)" % (out.name, out_dir / "logs" / (name + ".hostmath.json")), flush=True)
                    rc = 5
                    results[name] = (out, rc, secs, peak)
            if rc == 0 and reuse is not None:
                reuse.finished(name, out, digest_paths)
            outcomes[name] = compile_outcome.settle(out_dir, front_name, name, used["outcome"], out, rc, secs, peak)
            say_unit(name, out)

        def say_unit(name, out):
            rc, secs, peak = results[name][1:]
            used = dict(account.get(name, {}), kind=outcomes[name]["kind"])
            print("capi_split: %-14s rc=%d %5ds peak=%s GiB (est %.1f)%s" % (
                name, rc, secs, "%.1f" % peak if peak >= 0 else "?", need[name],
                compile_sched.unit_text(used, used.get("wait_s"),
                                        out.stat().st_size if rc == 0 and out.is_file() else -1)), flush=True)

        def run_to_an_outcome(name, root):
            # a worker that stops with an error of its own (a full disk, a tool that raised) leaves a unit that did not
            # compile (lane w1462: before, its thread ended, the unit was in no result, and a whole build that lacked it,
            # or held a library whose audits had not all run, could still end PASS)
            try:
                run(name, root)
            except BaseException as exc:  # noqa: BLE001  (whatever it is, a SystemExit too, the unit did not pass)
                failed = compile_outcome.worker_failed(exc)
                with lock:
                    if name in turn.waiting:   # (it stopped before its turn: the units behind it never wait for it)
                        turn.started(name)
                        lock.notify_all()
                _out, _rc, secs, peak = results.get(name, (None, None, 0, -1.0))
                results[name] = (library_of(name), failed["rc"], secs, peak)
                outcomes[name] = dict(failed, seconds=secs, peak_gib=peak)
                try:
                    outcomes[name] = compile_outcome.settle(out_dir, front_name, name, failed, library_of(name),
                                                            failed["rc"], secs, peak)
                except OSError:
                    pass  # (its record still says that it has not finished: compile_outcome.begin)
                say_unit(name, library_of(name))

        # every unit is recorded as not finished before the first compile, so a build that is itself ended leaves no
        # unit that looks compiled; the libraries taken by key are recorded as such
        compile_outcome.begin(out_dir, front_name, [n for n, _ in roots], whole=not args.units,
                              reused={n: library_of(n).name for n in reuse.hits} if reuse is not None else None)
        threads = [threading.Thread(target=run_to_an_outcome, args=r) for r in roots]
        compiling = time.time()  # every unit is queued now: a unit's wait is also its start within the compiles
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        compiled = time.time()
        # THE SEAMS of every staged unit with the front, from the tree these libraries were compiled from (module note)
        seams_now = seam_digests(tree, all_roots, workers, identical_key_skip(tree, args.mode, flags))
        staged_units = sorted(n for n, _ in all_roots if n != "front")
    finally:
        if not args.keep_stage:
            shutil.rmtree(tree, ignore_errors=True)
            if stage_lock is not None:
                stage_lock.unlink(missing_ok=True)
    # the record and the checks (serial: one nm per library)
    status = 0
    # a build of chosen units into an existing out directory keeps the other units' rows of its peaks.tsv (their
    # measured peaks plan the next build); a whole build writes the table afresh. Each row names what the compile was
    old_header, kept_peaks = "", []
    if args.units and (out_dir / "peaks.tsv").is_file():
        old_peaks = (out_dir / "peaks.tsv").read_text()
        old_header, kept_peaks = old_peaks.partition("\n")[0], kept_peak_lines(old_peaks, results)
    (out_dir / "peaks.tsv").write_text(compile_outcome.peaks_text(
        [(name, secs, peak, need[name], rc, outcomes[name]["kind"])
         for name, (_out, rc, secs, peak) in sorted(results.items())], old_header, kept_peaks))
    for name, (_out, rc, _secs, _peak) in sorted(results.items()):
        if rc != 0:
            kind, log = outcomes[name]["kind"], out_dir / "logs" / (name + ".log")
            print("capi_split: %s did not compile: %s" % (name, log))
            print("capi_split:   %s: %s" % (kind, outcomes[name]["why"]))
            for words in compile_error_lines(log) if kind in ("errors", "unknown") else ():
                print("capi_split:   %s" % words)
            status = 1
    # THE ORDER of the next build of this target: the compiler's own seconds of this build's good compiles, keyed by
    # target, mode and unit with the toolchain (compile_sched.record: compile_history.tsv here and in the file
    # MOJOLEARN_COMPILE_HISTORY names; it fails soft and changes nothing that is compiled)
    compile_sched.record(out_dir, args.target, args.mode, REPO, jobs,
                         {name: dict(account.get(name, {}), rc=rc, seconds=secs, peak_gib=peak)
                          for name, (_out, rc, secs, peak) in results.items()})
    # (a build of chosen units, --units, may hold only kernel-free units: the whole-build checks are for a whole build)
    # `whole_ok`: a whole build refused here records no library as passed (no unit row, no front sha256), so
    # tools/ops/unit_store.py stores none of it after the red build and the next build is whole again and runs these
    # checks again (audit 2026-12-15: a library is valid by its own key only when its build's checks of it passed; these
    # two judge every library of the build together, and a build of chosen units never runs them)
    whole_ok = True
    if args.target == "metal" and not args.units and not ARCHS_READ:
        print("capi_split: REFUSING: no library of this metal build embeds AIR (no Metal kernel compiled)")
        status = 1
        whole_ok = False
    if args.target.startswith(("sm_", "gfx")) and not args.units and not any(
            args.target in a for a in ARCHS_READ.values()):
        # the architecture read-back of the whole split build (lane lost-mechanisms): some library carries the kernels
        print("capi_split: REFUSING: no library of this %s build carries device code for %s" % (args.target, args.target))
        status = 1
        whole_ok = False
    manifest = out_dir / "units.json"
    old_rows, old_fronts, old_failed = [], {}, {}
    if manifest.is_file():
        try:
            doc = json.loads(manifest.read_text())
            old_rows, old_fronts, old_failed = doc.get("units", []), doc.get("fronts", {}), doc.get("failed", {})
        except ValueError:
            old_rows, old_fronts, old_failed = [], {}, {}
    front = results.get("front")
    front_built = bool(front and front[1] == 0)
    # a library that compiled but links Python fails (its row and the front's sha256 are not written below: only a
    # library that passed every check of its own is recorded, so tools/ops/unit_store.py may store it after a red build)
    python_linked = set()
    for _name, (out, rc, _s, _p) in results.items():
        if rc == 0 and "python" in linked(out).lower():
            print("capi_split: %s links Python" % out.name)
            status = 1
            python_linked.add(_name)
    front_ok = front_built and whole_ok and "front" not in python_linked
    # the seams the front in this directory was built with (THE SEAMS): this build's when it built the front, else the
    # record of the build that did
    front_seams = dict(seams_now) if front_built else dict(old_fronts.get(front_name, {}).get("seams", {}))
    front_path = front[0] if front_built else out_dir / front_name
    # THE WHOLE LIBRARY's exports (audit of lane fix-round2b): the front's header functions, also when a build of chosen
    # units leaves the front it found in the directory
    if front_built or (args.units and front_path.is_file()):
        syms = exported(front_path)
        for fn in HEADER_FN.findall((SRC / HEADER).read_text()):
            if fn not in syms:
                print("capi_split: %s (%s) is not exported by the front" % (fn, HEADER))
                status = 1
                front_ok = False
    elif args.units:
        print("capi_split: REFUSING: no front %s in %s beside the units built (build it: --units front)"
              % (front_name, out_dir))
        status = 1

    def unit_exports_ok(path, unit):
        """A unit library's export check (its entry, no mojolearn_* symbol); answers its symbols, or None."""
        syms = exported(path)
        entry = "mjunit_%s_v1" % unit
        ok = True
        if entry not in syms:
            print("capi_split: %s does not export %s" % (path.name, entry))
            ok = False
        leaked = sorted(s for s in syms if s.startswith("mojolearn_"))
        if leaked:
            print("capi_split: %s exports mojolearn_* symbols: %s" % (path.name, " ".join(leaked[:8])))
            ok = False
        return syms if ok else None

    names = family_names()
    built_rows = []
    for u in m["units"]:
        got = results.get(u["unit"])
        if not got or got[1] != 0 or u["unit"] in python_linked or not whole_ok:
            continue
        syms = unit_exports_ok(got[0], u["unit"])
        if syms is None:
            # a unit that fails its export check gets no row (was: a row beside the failure, which a store could take
            # for a unit that passed; tools/ops/unit_store.py WHAT IS STORED)
            status = 1
            continue
        seam = seams_now.get(u["unit"], "")
        if not front_built and front_seams.get(u["unit"]) != seam:
            # a unit rebuilt beside a front this build did not rebuild: the code both compile must be the front's
            print("capi_split: REFUSING: unit %s was built from code shared with the front that differs from what the "
                  "front %s was built with (seam %s, front's %s): rebuild the front too (--units front,%s)"
                  % (u["unit"], front_name, seam[:12], (front_seams.get(u["unit"]) or "none")[:12], u["unit"]))
            status = 1
            continue
        entry = "mjunit_%s_v1" % u["unit"]
        built_rows.append({
            "unit": u["unit"], "file": got[0].name, "front": front_name,
            "sha256": hashlib.sha256(got[0].read_bytes()).hexdigest(),
            # THE BUILT BYTES: the digest the evidence rows are carried by (equal for two builds of the same code on
            # this box; tools/ops/built_bytes.py says what is read as a fixed word and why)
            "code_sha256": built_bytes.file_code_digest(got[0], digest_paths),
            "families": u["families"], "family_names": [names.get(f, "?") for f in u["families"]],
            "tables": [t for rel in u["function_rows"] for t in rows_tables(rel)],
            "other_exports": len([s for s in syms if s != entry]),
            "seam": seam,
        })
        if u["unit"] in programs:
            # THE DEVICE PROGRAM of this unit's pinned PTX ("" with no kernel), as its worker read it before the
            # native cubin stage (an NVIDIA `identical` build; no other build writes the field)
            built_rows[-1]["program"] = programs[u["unit"]]
    # every column built into this directory keeps its rows (one front's rows are replaced); one unit per line, as
    # columns.json (tools/ops/capi_wheel.py pack ships it with the digests of the shipped bytes). A build of chosen
    # units (--units) replaces only the rows of the units it built: this column's other units stay, as their
    # libraries do (lane fix-round2b: a one-unit rebuild beside an existing build), each checked again (its bytes, its
    # seam with the front, its exports: audit of lane fix-round2b)

    def file_sha(name):
        path = out_dir / name
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None

    kept, problems = judge_kept_rows(old_rows, front_name, bool(args.units), results, front_seams, file_sha)
    for p in problems:
        print("capi_split: REFUSING: " + p)
        status = 1
    exports_failed = [r for r in kept if r.get("front") == front_name
                      and unit_exports_ok(out_dir / r["file"], r["unit"]) is None]
    if exports_failed:
        # a kept unit failing its export check loses its row as a built one does (tools/ops/unit_store.py WHAT IS
        # STORED: a row is a library that passed every check of its own)
        status = 1
        kept = [r for r in kept if not any(r is f for f in exports_failed)]
    if args.units:
        # the whole library: every staged unit has its row beside this front (built now, or kept and checked)
        present = {r["unit"] for r in built_rows} | {r.get("unit") for r in kept if r.get("front") == front_name}
        for unit in staged_units:
            if unit not in present:
                print("capi_split: REFUSING: unit %s has no library beside the front %s (build it: --units %s)"
                      % (unit, front_name, unit))
                status = 1
    fronts = dict(old_fronts)
    if front_built:
        # the front's seams, and its sha256 only when it passed every check of its own (front_ok: its compile and
        # audits, its header exports, no Python link): tools/ops/unit_store.py stores a front after a red build only
        # by this recorded sha256 (module note WHAT IS STORED there)
        fronts[front_name] = {"seams": seams_now}
        if front_ok:
            fronts[front_name]["sha256"] = hashlib.sha256(front[0].read_bytes()).hexdigest()
            fronts[front_name]["code_sha256"] = built_bytes.file_code_digest(front[0], digest_paths)  # THE BUILT BYTES
            if "front" in programs:
                fronts[front_name]["program"] = programs["front"]  # THE DEVICE PROGRAM (the units' rows carry theirs)
    elif front is not None and front_name in fronts:
        # the front was compiled here and failed: an older passing front's sha256 no longer stands (its bytes may be the
        # ones this failing build left); the seams stay, the record of what the units beside it were judged against
        fronts[front_name] = {k: v for k, v in fronts[front_name].items()
                              if k not in ("sha256", "code_sha256", "program")}
    lines = [json.dumps(r, sort_keys=True) for r in kept + built_rows]
    # ("failed": the units that did not compile, by front, each with its kind; no such key when there are none)
    manifest.write_text('{"schema": "mojolearn.capi-units-built.v1", "fronts": %s, %s"units": [\n%s\n]}\n'
                        % (json.dumps(fronts, sort_keys=True),
                           compile_outcome.failed_text(old_failed, front_name, results, not args.units, outcomes),
                           ",\n".join(" " + x for x in sorted(lines))))
    if reuse is not None:
        reuse.record()   # unit_keys.tsv beside units.json: what the next build may take from this directory
        print("capi_split: " + reuse.summary([n for n, o in outcomes.items() if o["rc"] != 0]))
    print("capi_split: " + compile_outcome.counts_text(outcomes, len(reuse.hits) if reuse is not None else 0))
    # the build's own line (compile_sched.wall_text; tools/ops/compile_board.py reads it): the wall and its parts, the
    # sum of the libraries' seconds and the compiler's user+system seconds (-1 when no unit's account was read)
    cpu = [a["user_s"] + a["sys_s"] for a in account.values() if a.get("user_s", -1.0) >= 0]
    ended = time.time()
    print(compile_sched.wall_text(int(ended - began), int(compiling - began), int(compiled - compiling),
                                  int(ended - compiled), len(results), sum(r[2] for r in results.values()),
                                  int(sum(cpu)) if cpu else -1))
    print("capi_split: %s (%s); %s/peaks.tsv" % ("PASS" if status == 0 else "FAIL", manifest, out_dir))
    return status


# ---------------------------------------------------------------- verify reuse keys (lane verify-parts, 2026-12-09)

#: (KEY_FRONT_SKIP, the verify index core/verify_table.mojo left out of the front's closure in every key, is deleted
#: with that module by lane w591: the index is data in no closure; a unit's part of it is keyed by `verify_keys`)
#: THE VERSION'S ONE LITERAL (audit changed-only, 2026-12-10, D1): core/package_version.mojo (generated by
#: tools/ops/gen_member_schema.py from capi/VERSION.txt, one comptime word). THE ONE EXCEPTION TO "SAME INPUTS, SAME
#: BYTES" for the split FRONT, and its proof: (1) the module is one comptime StaticString and nothing else (checked
#: below: its text, less comments and the docstring, is that one line); (2) its ONLY importer in the staged tree is the
#: C root capi/mojolearn_core_capi.mojo (checked below over every staged module; the units' roots never import the C
#: root), so no unit compiles it and a unit's key and bytes never see it; (3) the C root uses it in exactly three
#: places, the answer of mojolearn_core_version, the handshake's publication into the process slot every other reader
#: reads (core/package_version_read.mojo) and the version probe's refusal of the library's own word
#: (mojolearn_core_version_probe); (4) every other input of the front (its whole closure but this module and the
#: verify index, the flags, the toolchain, the build steps and environment, the C compiler) stays in every unit's key.
#: So two fronts whose keys are equal differ at most by the version text, and a lane's answer can move with it only
#: where its digest covers bytes that embed the version (tools/release_changed.py: such a unit is CHANGED across a
#: version unless THE VERSION PROBE's fact holds every lane of it free). When (1) or (2) fails the module is keyed like
#: any other.
KEY_VERSION_MODULE = "core/package_version.mojo"
KEY_VERSION_IMPORTER = ROOT_MODULE
_VERSION_IMPORT_RE = re.compile(r"^\s*(?:from\s+core\.package_version\s+import|import\s+core\.package_version\b)", re.M)
_VERSION_LINE_RE = re.compile(r'^comptime PACKAGE_VERSION: StaticString = "[^"\\\n]*"$')


#: THE SEAL'S ONE WORD (audit w591a, 2026-12-21): core/verify_seal.mojo (generated by tools/ops/gen_verify_table.py,
#: SEAL_MODULE; written with the index's sha256 at a release's freeze, "unsealed" otherwise). The second exception to
#: "same inputs, same bytes" for the FRONT, with the version literal's proof: (1) the module is one comptime
#: StaticString and nothing else; (2) its ONLY importer in the staged tree is core/verify_data.mojo (the verify's
#: reader, in the front), checked over every staged module; (3) the word is used only to refuse, in words, an index
#: whose sha256 is not it, and in the evidence documents' provenance ("verify_seal"): no lane digest covers it, and a
#: frozen release's seal equals the index it ships (gen_verify_table.py --check refuses a seal of another index); (4)
#: every other input of the front stays in every key. Every closure that compiles the reader (the front, and the evidence
#: unit: core/multi_gpu_evidence.mojo imports core/core_verify.mojo) is keyed without the word. So sealing a release,
#: and the first verify edit after it (which unseals), move no verify row (the libraries' BUILD keys do move: the
#: front's, as the version's does at the freeze, and the evidence unit's). When (1) or (2) fails the module is keyed
#: like any other.
KEY_SEAL_MODULE = "core/verify_seal.mojo"
KEY_SEAL_IMPORTER = "core/verify_data.mojo"
_SEAL_IMPORT_RE = re.compile(r"^\s*(?:from\s+core\.verify_seal\s+import|import\s+core\.verify_seal\b)", re.M)
_SEAL_LINE_RE = re.compile(r'^comptime VERIFY_DATA_SEAL: StaticString = "(?:[0-9a-f]{64}|unsealed)"$')


#: THE WHOLE SCHEMA'S ONE WORD (lane w1113, 2026-12-29): core/member_schema_hash.mojo (generated by
#: tools/ops/gen_member_schema.py), the hash of every family's schema. It moves with every edit of any family's schema, and
#: the front compiles it, so a parameter added to Ridge ran all 58 groups again. The third exception to "same inputs, same
#: bytes", and its proof, checked on the staged tree each time: (1) the module is one comptime integer and nothing else;
#: (2) its importers are the C root (mojolearn_core_schema_hash) and the verify's own modules (KEY_SCHEMA_IMPORTERS); (3)
#: the word, by any of its names, stands in the code of the modules of KEY_SCHEMA_LINES only, AND THERE IN THE LINES
#: LISTED ONLY (audit w1113a: a module that may hold the word could hand it on under another name, `comptime WORD =
#: SCHEMA_HASH`, and a reader of WORD was not seen): the verify's refusal of tables of another schema, the column forward's
#: refusal of a library of another build, the runtime report, the provenance of the verify's documents. No other module
#: holds the number itself. So the word refuses in words, or stands in
#: an answer that says which library this is; a saved state and a capture hold the words of their own classes
#: (core/saved_class_words.mojo), which are in the rows of the unit that holds the class. (4) No verify test digests an answer
#: that says the word (tools/tests/test_verify_data.py holds each to its "skip_fields"). What a family's edit does move stays
#: in the keys: its rows module is in its unit's closure, and so in the key of every group whose tests name or run that unit;
#: and the classes and functions the product's own code asks for by name are in the key by their descriptions (THE NAMES
#: THE CODE CHOOSES, below). Every closure that compiles the module is keyed without it (the front's, the evidence unit's).
#: The library BUILD keys keep it: the front's bytes do move. When (1), (2) or (3) fails the module is keyed like any other:
#: every group runs. A line listed here is changed in the source: read who gets the word from it, then list the new line.
#: (Lane w1211, a comment only: `catalog.installed` answers the runtime report beside the catalog's own words, catalog/
#: installed.mojo; it reads the report and not the word, and test_verify_data.py holds its tests to "skip_fields" too.)
KEY_SCHEMA_MODULE = "core/member_schema_hash.mojo"
_SCHEMA_IMPORT = "from core.member_schema_hash import SCHEMA_HASH"
_SCHEMA_READ_IMPORT = "from core.package_version_read import schema_hash"
KEY_SCHEMA_LINES = {
    ROOT_MODULE: frozenset((
        _SCHEMA_IMPORT, 'def mojolearn_core_schema_hash() abi("C") -> Int:', "return SCHEMA_HASH")),
    "core/core_verify.mojo": frozenset((
        _SCHEMA_IMPORT, _SCHEMA_READ_IMPORT + ", SCHEMA_HASH_UNKNOWN",
        "if table_schema != SCHEMA_HASH:",
        '+ String(table_schema) + " and this library of schema " + String(SCHEMA_HASH)',
        "var word_now = schema_hash()",
        "if word_now != SCHEMA_HASH and word_now != SCHEMA_HASH_UNKNOWN:",
        'raise Error("RuntimeError: " + _WORDS + "this library reads schema " + String(word_now)',
        '+ " at run time and was built with schema " + String(SCHEMA_HASH)')),
    "core/verify_data.mojo": frozenset((
        _SCHEMA_IMPORT, "if schema != String(SCHEMA_HASH):",
        'raise _bad(where, "was generated for schema " + schema + "; this library is of schema " + String(SCHEMA_HASH)')),
    "core/verify_documents.mojo": frozenset((
        _SCHEMA_IMPORT,
        'json_put(doc, node, String("schema_hash"), json_add_string(doc, String(SCHEMA_HASH)))',
        '+ "  schema " + String(SCHEMA_HASH))',
        'json_put(doc, root, String("table_matches_library"), json_add_bool(doc, verify_table_schema_hash() == SCHEMA_HASH))',
        "if table_schema == SCHEMA_HASH else String(\" (NOT this library's: regenerate it)\")))",
        'if _prov_word(pd, pr, String("schema_hash")) != String(SCHEMA_HASH):',
        '+ " and this library of schema " + String(SCHEMA_HASH))')),
    "core/verify_profiles.mojo": frozenset((
        _SCHEMA_IMPORT,
        'json_put(doc, node, String("schema_hash"), json_add_string(doc, String(SCHEMA_HASH)))',
        'json_put(doc, backend, String("schema_hash"), json_add_string(doc, String(SCHEMA_HASH)))')),
    "core/verify_conformance.mojo": frozenset((
        _SCHEMA_IMPORT,
        'json_put(doc, profile, String("schema_hash"), json_add_string(doc, String(SCHEMA_HASH)))')),
    "core/column_forward.mojo": frozenset((
        _SCHEMA_READ_IMPORT,
        'var schema = _call0(_symbol(library, String("mojolearn_core_schema_hash"), path))',
        "var own_schema = schema_hash()",
        "if abi != abi_version or schema != own_schema:",
        '+ "; this " + member_route_column_name() + " library: " + String(abi_version) + ", " + String(own_schema)')),
    "core/runtime_fn_entry.mojo": frozenset((
        _SCHEMA_READ_IMPORT, r'out += ", \"schema_hash\": " + String(schema_hash()) + "}"')),
    "core/package_version_read.mojo": frozenset((
        "def schema_hash() -> Int:", 'var found = library.get_symbol[UInt8]("mojolearn_core_schema_hash")',
        "struct SchemaHashWords(Defaultable, Movable):",
        'comptime _HASH_SLOT = SharedSlot[SchemaHashWords, "MojolearnSchemaHashV1", 1]',
        "comptime _HashPtr = Pointer[SchemaHashWords, MutUntrackedOrigin]",
        "var slot = _HASH_SLOT.get_or_create_ptr()",
        "def _schema_hash_of(slot: _HashPtr, path: String, mut answered: Bool) -> Int:",
        "answer = _schema_hash_of(slot, front, answered)",
        "answer = _schema_hash_of(slot, _cpu_front_beside(front), answered)")),
}
KEY_SCHEMA_IMPORTERS = frozenset(rel for rel, held in KEY_SCHEMA_LINES.items() if _SCHEMA_IMPORT in held)
_SCHEMA_IMPORT_RE = re.compile(r"^\s*(?:from|import)\b[^\n]*\bmember_schema_hash\b", re.M)
_SCHEMA_LINE_RE = re.compile(r"^comptime SCHEMA_HASH = (\d+)$")
#: every name the word is reached by, in a line of a module that may hold it: the comptime word, the run-time reader, the C
#: entry, the kept answers, and the two locals that hold it. (A "schema_hash" in quotes is a document's key there.)
_SCHEMA_NAMED = re.compile(r'\bSCHEMA_HASH\b|(?<![\w"])_?schema_hash(?:_of)?\b(?!")|\bmojolearn_core_schema_hash\b'
                           r"|\bSchemaHashWords\b|\b_HASH_SLOT\b|\bword_now\b|\bown_schema\b")
#: in any other module every spelling counts, in a text too, but the word the verify's table was made for and the word of no
#: library
_SCHEMA_ANY = re.compile(r"(?<!table_)schema_hash|SCHEMA_HASH(?!_UNKNOWN)|SchemaHash|\b_HASH_SLOT\b")


def _one_word_skip_holds(tree, module, line_re, importers, import_re):
    """(1) and (2) of a one-word module's proof (KEY_VERSION_MODULE, KEY_SEAL_MODULE, KEY_SCHEMA_MODULE) on the staged tree:
    its text, less comments and the docstring, is the one line LINE_RE, and no staged module but IMPORTERS imports it."""
    p = tree / module
    if not p.is_file():
        return False
    body, in_doc = [], False
    for line in p.read_text().splitlines():
        s = line.strip()
        if in_doc:
            in_doc = '"""' not in s
            continue
        if s.startswith('"""'):
            in_doc = s.count('"""') < 2
            continue
        if not s or s.startswith("#"):
            continue
        body.append(s)
    if len(body) != 1 or not line_re.match(body[0]):
        return False
    for q in tree.rglob("*.mojo"):
        rel = q.relative_to(tree).as_posix()
        if rel not in importers and import_re.search(q.read_text(errors="replace")):
            return False
    return True


def _version_skip_holds(tree):
    """(1) and (2) of KEY_VERSION_MODULE's proof on the staged tree: True when the front may be keyed without it."""
    return _one_word_skip_holds(tree, KEY_VERSION_MODULE, _VERSION_LINE_RE, (KEY_VERSION_IMPORTER,), _VERSION_IMPORT_RE)


def _seal_skip_holds(tree):
    """(1) and (2) of KEY_SEAL_MODULE's proof on the staged tree: True when the front may be keyed without it."""
    return _one_word_skip_holds(tree, KEY_SEAL_MODULE, _SEAL_LINE_RE, (KEY_SEAL_IMPORTER,), _SEAL_IMPORT_RE)


def _schema_skip_holds(tree):
    """(1), (2) and (3) of KEY_SCHEMA_MODULE's proof on the staged tree: True when a closure may be keyed without it."""
    if not _one_word_skip_holds(tree, KEY_SCHEMA_MODULE, _SCHEMA_LINE_RE, KEY_SCHEMA_IMPORTERS, _SCHEMA_IMPORT_RE):
        return False
    digits = schema_digits(tree)
    return not any(schema_word_lines(q.relative_to(tree).as_posix(), q.read_text(errors="replace"), digits)
                   for q in tree.rglob("*.mojo"))


def schema_digits(tree):
    """The whole schema's word as KEY_SCHEMA_MODULE of TREE writes it, "" when it does not."""
    found = re.search(_SCHEMA_LINE_RE.pattern, (tree / KEY_SCHEMA_MODULE).read_text(), re.M)
    return found.group(1) if found else ""


def schema_word_lines(rel, text, digits):
    """The lines of the module REL (its TEXT) that reach the whole schema's word outside KEY_SCHEMA_LINES, or hold its
    DIGITS: [] when (3) of KEY_SCHEMA_MODULE's proof holds of it. The code is read (tools/ops/mojo_code.py: no comment, no
    docstring); a file that reader has a doubt about is read by every line that is no whole-line comment."""
    if rel == KEY_SCHEMA_MODULE or not (_SCHEMA_ANY.search(text) or _SCHEMA_NAMED.search(text)
                                        or (digits and digits in text)):
        return []
    import mojo_code  # tools/ops
    code = mojo_code.code_text(text)
    if code is None:
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    holds = KEY_SCHEMA_LINES.get(rel)
    number = re.compile(r"(?<!\d)%s(?!\d)" % digits) if digits else None
    out = []
    for line in map(str.strip, code.splitlines()):
        said = (_SCHEMA_ANY if holds is None else _SCHEMA_NAMED).search(line) and line not in (holds or ())
        if said or (number is not None and number.search(line)):
            out.append(line)
    return out


def word_skips(tree):
    """The one-word modules every closure of the staged TREE is keyed without, each under its own proof on that tree. The
    whole schema's word is left out only where what stands in its place can be read (`schema_entries`)."""
    return (((KEY_SEAL_MODULE,) if _seal_skip_holds(tree) else ())
            + ((KEY_SCHEMA_MODULE,) if _schema_skip_holds(tree) and schema_entries()[0] else ()))


# ---- THE NAMES THE CODE CHOOSES (audit w1113a, 2026-12-29) ------------------------------------------------------------
#
# WHY. A run reads a class's or a function's description (its row: defaults, spellings, packing) also where no test names
# it: a conformal class given no estimator makes a LogisticRegression, a META's None stands for the class its row names
# ("default_estimator"), a search reads GridSearchCV's row, an adjoint rule plans integrate.solve_ivp. The table's reach
# lists the names a test's statements and its function's "runs" give, and the seam reach the units whose code a unit
# imports a seam to, so a changed default of LogisticRegression could leave the conformal tests' key still. The word of the
# whole schema covered these while it was in every key. In its place each library's closure is keyed by THE DESCRIPTIONS of
# the names its own code chooses, read from the code each time:
#   any module         the literal given to `schema_find` / `schema_find_cached` / `EstimatorForm` / `function_find`
#                      (`verify_c_function_find` too), and a class's SCHEMA_INDEX_<NAME> constant
#   a family's module, and one of core/ or capi/ that asks for a class by a variable or describes one to a model file's load
#                      (core/attribute_made.mojo, core/onnx_ml_import.mojo): every text that is a class's name and is not
#                      compared with (`== "Ridge"` reads no row): it may reach a row through a variable or another
#                      function. In a module that asks for functions, every text that is a function's path too. And a
#                      class's name JOINED of two such texts (`joined_classes`: "RandomForest" + "Classifier"). (The
#                      table of core/member_parsnip.mojo is asked by mojolearn_estimator_new_framework alone, which no
#                      verify test calls: tools/tests/test_verify_data.py)
#   a unit's classes   the classes their descriptions name: "default_estimator", "constructs", a state output's class, a
#                      lifted dict's class
# and so on through the classes named by those. A name costs a key at most; one that is missed would hide a change, so a
# form is added here with the code that uses it.
# A description is the manifest's entry whole (capi/mojolearn_api.json; the internal classes' file), which is what the
# word of the whole schema was the hash of.
_NAME_GIVEN = re.compile(r'(?:\bschema_find(?:_cached)?|\bEstimatorForm|function_find)\(\s*(?:String\(\s*)?"([^"\\\n]+)"')
_NAME_INDEX = re.compile(r"\bSCHEMA_INDEX_([A-Z0-9]+)\b")
_NAME_TEXT = re.compile(r'([=!]=\s*(?:String\(\s*)?)?"([A-Za-z_][\w.]*)"(\s*\)?\s*[=!]=)?')
#: a class asked for by a variable, or described to a model file's load
_NAME_ASKED = re.compile(r'\bschema_find(?:_cached)?\(\s*(?!(?:String\(\s*)?")[^\s)]|\bArchiveLoad\(')
#: the module that states every SCHEMA_INDEX_<NAME>: it chooses none
_NAME_INDEXES = "core/member_schema_index_names.mojo"
#: the keys of a class's description whose text is another class
_NAMES_HELD = ("constructs", "kind_name", "python_dict_lift")


def schema_entries():
    """({name of a class or path of a function: the sha256 of its description}, {class: the classes its description
    names}) of the keyed tree; two empty ones when the manifest does not read."""
    try:
        manifest = json.loads((SRC / "capi" / "mojolearn_api.json").read_text())
        internal = SRC / "capi" / "tests" / "internal_estimators.json"
        classes = list(manifest["estimators"]) + (json.loads(internal.read_text())["estimators"] if internal.is_file() else [])
        functions = manifest.get("functions") or []
        said = {**{f["path"]: f for f in functions}, **{e["name"]: e for e in classes}}
    except (OSError, ValueError, KeyError, TypeError):
        return {}, {}
    names = {e["name"] for e in classes}

    def held(value):
        if isinstance(value, dict):
            for key, inner in value.items():
                if key in _NAMES_HELD and isinstance(inner, str):
                    yield inner
                elif key == "default_estimator" and isinstance(inner, dict):
                    yield inner.get("name")
                else:
                    yield from held(inner)
        elif isinstance(value, list):
            for inner in value:
                yield from held(inner)
    digests = {name: hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest() for name, entry in said.items()}
    return digests, {e["name"]: sorted((set(held(e)) & names) - {e["name"]}) for e in classes}


def names_chosen(item):
    """(the module, the names of classes and functions its code chooses: THE NAMES THE CODE CHOOSES) for ITEM (its
    tree-relative name, its path, the classes, the function paths)."""
    rel, path, classes, functions = item
    raw = Path(path).read_text(errors="replace")
    family = not rel.startswith(("core/", "capi/"))
    if rel == _NAME_INDEXES or not (family or _NAME_GIVEN.search(raw) or _NAME_ASKED.search(raw) or "SCHEMA_INDEX_" in raw):
        return rel, ()
    import mojo_code  # tools/ops
    text = mojo_code.code_text(raw)
    text = raw if text is None else text
    family = family or _NAME_ASKED.search(text) is not None
    known = classes | functions
    found = set(_NAME_GIVEN.findall(text)) & known
    indexes = set(_NAME_INDEX.findall(text))
    if indexes:
        found |= {name for name in classes if re.sub(r"[^A-Z0-9]", "", name.upper()) in indexes}
    if family:
        asked = known if "function_find(" in text else classes
        texts = {m.group(2) for m in _NAME_TEXT.finditer(text) if not m.group(1) and not m.group(3)}
        found |= texts & asked
        found |= joined_classes(texts, classes)
    return rel, tuple(sorted(found))


def joined_classes(texts, classes):
    """The classes whose name is one text of TEXTS followed by another, cut before a capital: A CLASS NAME PUT TOGETHER AT
    RUN TIME (lane w1446, audit w1444's T-A; ~/mojolearn-evidence/w1446/class_names.md has the reading). The product joins
    a class's name of two literals in core/onnx_ml_import.mojo `_forest_class` ("RandomForest" + "Classifier": the class a
    model file's forest loads as, described to the load), and in two families for their own classes' names in refusals
    (ensemble/forest_member_run.mojo `_public_name`, sequence/sequence_member.mojo `_name`). No whole literal says such a
    name, so the whole-text form above missed it. Two pieces that stand in one module by chance name a class more (a key
    at most); a name of three pieces, were one written, is not read here (none is today)."""
    out = set()
    for name in classes:
        for at in range(1, len(name)):
            if name[at].isupper() and name[:at] in texts and name[at:] in texts:
                out.add(name)
                break
    return out


def chosen_words(m, tree, rels_of, workers):
    """{library: the bytes its key holds for the names its code chooses} for RELS_OF {library: its staged files}. PARALLEL
    PLAN: the files are independent units, read and scanned across WORKERS processes (the scan is Python)."""
    entries, held = schema_entries()
    classes, functions = frozenset(held), frozenset(set(entries) - set(held))
    items = [(rel, str(tree / rel), classes, functions) for rel in sorted({r for rels in rels_of.values() for r in rels})]
    if workers > 1 and len(items) >= 64:
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers)) as pool:
            chosen = dict(pool.map(names_chosen, items, chunksize=max(1, len(items) // (int(workers) * 8))))
    else:
        chosen = dict(map(names_chosen, items))
    unit_of = _class_units(m)
    out = {}
    for name, rels in rels_of.items():
        todo = [n for rel in rels for n in chosen[rel]]
        # (a class no unit holds is the front's)
        todo += [n for c, names in held.items() if (unit_of.get(c) or "front") == name for n in names]
        seen = set()
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo += held.get(n, ())
        out[name] = "".join("%s\t%s\n" % (n, entries[n]) for n in sorted(seen)).encode()
    return out


#: the toolchain pin (AGENTS.md "Keep verification local": bumped at most once a release cycle); pixi.toml is read
#: without its task tables (`_pin_bytes`): a task is how a command is spelled, never what the compiler gets
KEY_TOOLCHAIN = ("pixi.toml", "pixi.lock")
#: THE BUILD STEPS THAT CHANGE A LIBRARY'S BYTES WITHOUT A SOURCE CHANGE (lane cicd-eval, 2026-12-10; AGENTS.md "A
#: release rebuilds and re-records only the families that changed": "its source closure, the shared core it compiles
#: in, the compiler, the flags or the build scripts"). Until this list the key held the sources, the flags and the
#: toolchain but not the scripts: a change to the column's build (capi_build.sh: its link and post-link steps; its
#: compile flags are keyed apart, `target_flags`) or to the OWNED HOST MATH stage (host_math.py renames the libm
#: imports of every identical library and links libMojolearnMath built from portable_math.c) moves the bits of every
#: lane and kept every key, so a reuse would have taken a stale verdict. The staging (`stage` here,
#: tools/ops/stage.py) is not listed: the key reads the staged tree itself, so a staging change that moves a
#: compiled byte moves the key and one that does not, does not. Repo-relative; a missing file hashes as "-".
#: AUDIT cicd-eval (2026-12-10): the list held capi_build.sh and the host math stage only; the split build's own
#: per-unit passes (capi_split.py `build`: the PTX .rn pin, the native-cubin fatbin with the pinned ptxas, the host
#: math rename, all of which REWRITE a unit's bytes) and the selector library every column loads through were not in
#: it. The audits (hip / air / ISA baselines) change no byte but decide whether a library exists; they are cheap to key.
KEY_BUILD = ("tools/ops/capi_build.sh", "tools/ops/capi_split.py", "tools/ops/host_math.py",
             "tools/ops/portable_math/portable_math.c", "tools/ops/portable_math/powers_of_ten.h",
             "tools/ops/ptx_contract.py", "tools/ops/cubin_contract.py", "tools/ops/hip_contract.py",
             "tools/ops/air_contract.py", "tools/ops/isa_baseline_linux.py", "tools/ops/isa_baseline_macos.py",
             "adapters/select/mojolearn_select.c",
             # audit changed-only (2026-12-10, invariant 2): pack's `relocate` REWRITES every shipped library
             # (patchelf / install_name_tool + codesign) and the shipped keys are written from its output
             "tools/ops/capi_wheel.py")
#: THE BUILD ENVIRONMENT THAT CHANGES A LIBRARY'S BYTES (audit cicd-eval, 2026-12-10): the stage switches
#: (MOJOLEARN_PTX_RN_PIN, MOJOLEARN_HOST_MATH_OWNED), the NVIDIA code format, the compiler's thread count (the -j all
#: build came out with WRONG CONSTANTS, capi_build.sh "ONE COMPILER THREAD") and the target CPU pins (also in the
#: flags when they are passed; keyed here for a key computed without --flags). Their values, "-" when unset.
KEY_ENV = ("MOJOLEARN_PTX_RN_PIN", "MOJOLEARN_HOST_MATH_OWNED", "MOJOLEARN_CUDA_CODE_FORMAT", "MOJOLEARN_COMPILE_JOBS",
           "MOJOLEARN_LINUX_CPU", "MOJOLEARN_LINUX_CPU_FEATURES", "MOJOLEARN_LINUX_ARM_CPU",
           "MOJOLEARN_APPLE_ACCELERATOR", "CC")
#: KEY_ENV values the build reads the same as unset, keyed as that value by every key (`key_env_value`: the library
#: build key, tools/ops/core_reach.py build_common, the store key on it, and `verify_keys`): MOJOLEARN_COMPILE_JOBS
#: unset is "1" (`build` here `os.environ.get(..., "1")`, capi_build.sh `${MOJOLEARN_COMPILE_JOBS:-1}`). The release
#: job and check_tiers build with it set to 1 and the GPU job with it unset: keyed as written, one library's key
#: differed between the evidence keys, check_tiers' record and the store. Any other count is its own value (the -j all
#: build came out with other bytes, above), so a library built with another count is never taken for this one.
KEY_ENV_DEFAULTS = {"MOJOLEARN_COMPILE_JOBS": "1"}


def key_env_value(name: str) -> str:
    """The value every key reads for KEY_ENV variable `name`: as set, else KEY_ENV_DEFAULTS', else "-"."""
    value = os.environ.get(name)
    return KEY_ENV_DEFAULTS.get(name, "-") if value is None else value


#: a pixi.toml task table header: [tasks], [tasks.<name>], [feature.<f>.tasks(.<name>)], [target.<t>.tasks(.<name>)],
#: [feature.<f>.target.<t>.tasks(.<name>)]. AUDIT cicd-eval: was `(?:[^\]]*\.)?tasks(?:\.[^\]]*)?`, which also
#: matched a FEATURE NAMED tasks ([feature.tasks.dependencies]) and dropped its dependencies from the key
_TASKS_HEADER_RE = re.compile(rb"^\[\s*(?:feature\.[^.\]\s]+\.)?(?:target\.[^.\]\s]+\.)?tasks(?:\.[^\]]+)?\s*\]\s*$")


# AUDIT cicd-eval (2026-12-10): `_module_bytes` (the lane's "a comment-only edit moves no key") is REMOVED and the
# modules are keyed by their RAW BYTES again. It dropped every line that began with `#` outside what a line-count
# triple-quote tracker thought was a string, and the tracker is wrong on this tree: src/nlme/hd.mojo:184 (`"""... phi'''
# ..."""`, one `'''` inside a closed docstring) flips it into a `'''` string, src/checks/native_tests/
# pretokenize_gpu_identity.mojo:29 (`"... ''' ..."`) likewise; after such a line it can sit OUTSIDE a real `"""` data
# literal (the fixture texts of checks/native_tests/*_check.mojo, `comptime ORACLE = """...`) and drop that literal's
# `#` lines: a data change that moves no key, the one defect a reuse key must not have. A correct normaliser needs a
# Mojo tokenizer (string prefixes, escapes, nested quotes in interpolations) with tests that run; until then a
# comment-only edit re-runs the units that hold the module (wide, never wrong). OWED, recorded in cicd-eval-AUDIT.md.


def _pin_bytes(rel, data):
    """A toolchain pin's bytes as the key reads them: pixi.toml without its task tables (`_TASKS_HEADER_RE`: how a
    command is spelled; the build calls `pixi run bash ...` and `pixi run mojo ...` directly, never a task, and
    v0.9.0's tools/release_reuse.py read pixi.toml the same way, "dependencies, not tasks"); every other file whole.
    Bytes in, bytes out (no decode: two different bytes never read the same). A line inside a multi-line value that
    starts with `[` ends a skipped task table early, which keeps MORE in the key, never less."""
    if rel != "pixi.toml":
        return data
    keep, skipping = [], False
    for line in data.split(b"\n"):
        if line.lstrip().startswith(b"["):
            skipping = bool(_TASKS_HEADER_RE.match(line.strip()))
        if not skipping:
            keep.append(line)
    return b"\n".join(keep)


# THE BUILD STEPS ARE KEYED WITHOUT THEIR COMMENTS (2026-12-15; read from the 2026-12-14 CPU checks' logs: a
# two-line comment edit of capi_build.sh moved all 26 library keys, check cpc1-0027 rebuilt every unit; capi_split.py
# and capi_build.sh took 36 edits in a week, most of them comments). A keyed tool file is read as `key_file_bytes`
# reads it: what can change what the tool does, and nothing else.
#   Python (`_python_code_bytes`, the stdlib tokenizer): every COMMENT token is cut from its line (with the blanks
#   before it), and a line that holds no token but comments, blank space and line ends is dropped. Strings and
#   docstrings stay (a docstring edit still moves the key: wider, never wrong). Kept whole: a `#!` or coding line in
#   the first two lines (the coding line decides how the file is read) and every line right after a line that ends in
#   a backslash. A file the tokenizer refuses is keyed raw.
#   Shell (`_shell_code_bytes`): a line is dropped only when it is blank (spaces and tabs) or its first non-blank
#   character is `#`, and it is outside a here-document body, outside a quoted string that runs across lines, and not
#   right after a line that ends in a backslash; a `#!` first line stays. An inline `#` is never touched (it can be
#   inside a string). The line scan follows quotes (`'`, `"`, `$'`), `${...}`, backslashes, here-documents
#   (`<<WORD`, `<<-WORD`, quoted or backslashed words) and the comment that `#` starts at a word's start; a backtick,
#   a here-document word it cannot read, or a file that ends inside a quote, a `${` or a here-document makes the whole
#   file keyed raw. A command substitution inside double quotes (`"$(dirname "$0")"`) opens quotes of its own, which
#   the scan reads as the outer string closing and opening again: exact while those inner strings are plain words, so
#   after such a `$(` the rest of its line may hold no `'`, `$'`, here-document or comment (audit, 2026-12-15: a lone
#   `'` inside the inner string would have left the scan in a quote bash is not in, and the first here-document after
#   it unread, its `#` body lines dropped); any of them makes the file keyed raw.
#   Also the line scan's `#` at a word's start ends only the scan of that line: it never drops a line by itself.
# Every other line is kept byte for byte, so any edit of a flag, a path or code moves the key
# (tools/tests/test_capi_split.py: a comment-only edit keeps it, a one-character code edit moves it).
_KEY_CODE_FORM = b"mojolearn.key-code.v1 "
_CODING_RE = re.compile(r"^[ \t\f]*#.*?coding[:=]")
_HEREDOC_RE = re.compile(r"<<(-?)[ \t]*(\\?)(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\3")
_WORD_ENDS = " \t;&|()<>"


def key_file_bytes(rel, data):
    """The bytes every key reads of a KEY_TOOLCHAIN or KEY_BUILD file (THE BUILD STEPS ARE KEYED WITHOUT THEIR COMMENTS,
    above): pixi.toml without its task tables (`_pin_bytes`), a Python step through `_python_code_bytes`, a shell step
    through `_shell_code_bytes`, any other file (pixi.lock, the C sources and header) whole."""
    if rel in KEY_TOOLCHAIN:
        return _pin_bytes(rel, data)
    if rel.endswith(".py"):
        return _python_code_bytes(data)
    if rel.endswith(".sh"):
        return _shell_code_bytes(data)
    return data


def key_file_digests(rels, repo=None):
    """{repo-relative file: sha256 digest of its `key_file_bytes`, b"-" when it is missing}, each file read once (the
    library build key, tools/ops/core_reach.py build_common, and `verify_keys` read the same)."""
    root = Path(repo) if repo is not None else REPO
    out = {}
    for rel in rels:
        p = root / rel
        out[rel] = hashlib.sha256(key_file_bytes(rel, p.read_bytes())).digest() if p.is_file() else b"-"
    return out


def _python_code_bytes(data):
    """A Python file's code (above): its lines without comments, blank lines dropped; the raw bytes when the tokenizer
    refuses it."""
    import io
    import tokenize
    try:
        tokens = list(tokenize.tokenize(io.BytesIO(data).readline))
        encoding = tokens[0].string if tokens and tokens[0].type == tokenize.ENCODING else "utf-8"
        text = data.decode(encoding)
    except (tokenize.TokenError, SyntaxError, UnicodeDecodeError, LookupError, ValueError):
        return data
    lines = text.split("\n")
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER,
            tokenize.ENCODING}
    code, cut = set(), {}
    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            cut[tok.start[0]] = min(tok.start[1], cut.get(tok.start[0], tok.start[1]))
        elif tok.type not in skip:
            code.update(range(tok.start[0], tok.end[0] + 1))
    kept = []
    for row, line in enumerate(lines, 1):
        after_backslash = row > 1 and lines[row - 2].rstrip("\r").endswith("\\")
        if row <= 2 and (line.startswith("#!") or _CODING_RE.match(line)) or after_backslash and row not in code:
            kept.append(line)
        elif row in code:
            kept.append(line[:cut[row]].rstrip(" \t\f") if row in cut else line)
    return _KEY_CODE_FORM + b"python\n" + "\n".join(kept).encode("utf-8")


def _shell_scan(line, quote, depth):
    """One line of a shell file read from the state the line before left (`quote`: "", "'", '"' or "$'"; `depth`: the
    `${` still open): (quote, depth, the here-documents it opens as (word, tabs stripped), whether it ends in a
    backslash), or None for a construct this scan does not read (`_shell_code_bytes` then keys the file raw)."""
    i, n, opens, continues = 0, len(line), [], False
    nested = False  # a `$(` was read inside double quotes on this line (THE BUILD STEPS ... WITHOUT THEIR COMMENTS)
    while i < n:
        c = line[i]
        if quote == "'":
            quote = "" if c == "'" else quote
            i += 1
            continue
        if quote == "$'":
            if c == "\\":
                i += 2
                continue
            quote = "" if c == "'" else quote
            i += 1
            continue
        if c == "\\":
            continues = i == n - 1
            i += 2
            continue
        if c == "`":
            return None
        if c == "$" and line.startswith("${", i):
            depth += 1
            i += 2
            continue
        if quote == '"' and line.startswith("$(", i):
            nested = True  # its own quotes follow, read as the outer string's (module note above)
            i += 2
            continue
        if c == "}" and depth:
            depth -= 1
        elif quote == '"':
            quote = "" if c == '"' else quote
        elif c in "'\"":
            if nested and c == "'":
                return None
            quote = c
        elif c == "$" and line.startswith("$'", i):
            if nested:
                return None
            quote = "$'"
            i += 2
            continue
        elif c == "#" and depth == 0 and (i == 0 or line[i - 1] in _WORD_ENDS):
            if nested:
                return None
            break  # a comment to the end of the line
        elif c == "<" and line.startswith("<<", i) and not line.startswith("<<<", i) and (i == 0 or line[i - 1] != "<"):
            if nested:
                return None
            m = _HEREDOC_RE.match(line, i)
            if not m or (m.end() < n and line[m.end()] not in _WORD_ENDS):
                return None
            opens.append((m.group(4), m.group(1) == "-"))
            i = m.end()
            continue
        i += 1
    return quote, depth, opens, continues


def _shell_code_bytes(data):
    """A shell file's code (above): its whole-line comments and blank lines dropped where they are not data; the raw
    bytes when the line scan cannot follow the file."""
    try:
        lines = data.decode("utf-8").split("\n")
    except UnicodeDecodeError:
        return data
    kept, bodies, quote, depth, continued = [], [], "", 0, False
    for row, line in enumerate(lines, 1):
        if bodies:  # a here-document's body: data, kept whole; its word ends it exactly as bash compares it
            kept.append(line)
            word, tabs = bodies[0]
            if (line.lstrip("\t") if tabs else line) == word:
                bodies.pop(0)
            continue
        bare = line.lstrip(" \t")
        if not quote and not depth and not continued and (
                bare == "" or bare.startswith("#") and not (row == 1 and line.startswith("#!"))):
            continue
        kept.append(line)
        state = _shell_scan(line, quote, depth)
        if state is None:
            return data
        quote, depth, opens, continued = state
        bodies.extend(opens)
    if bodies or quote or depth:
        return data
    return _KEY_CODE_FORM + b"shell\n" + "\n".join(kept).encode("utf-8")


def _closure_rels(tree, rel):
    """The staged modules `rel` reaches, tree-relative, in path order."""
    order, _missing = closure(tree, rel)
    return sorted(p.relative_to(tree).as_posix() for p in order)


def _closure_digest(tree, rel, skip=(), rels=None, digests=None):
    """sha256 over the staged modules `rel` reaches (path and digest, in path order), less `skip`, and how many it
    reaches. `rels`: `_closure_rels` of it when the caller has walked already. `digests`: {path: its digest} when the
    caller read the staging's files once (`verify_keys`: by their code); a path not in it is hashed here by its raw
    bytes."""
    rels = _closure_rels(tree, rel) if rels is None else rels
    digests = {} if digests is None else digests
    h = hashlib.sha256()
    for path in rels:
        if path in skip:
            continue
        raw = digests.get(path)
        if raw is None:
            raw = hashlib.sha256((tree / path).read_bytes()).digest()
        h.update(path.encode() + b"\0" + raw)
    return h.hexdigest(), len(rels)


def _cc_identity():
    """The C compiler that builds libMojolearnMath and the selector (`$CC`, else `cc`): its `--version` first line,
    "-" when there is none (audit cicd-eval: the owned host math's bits are that compiler's output)."""
    try:
        p = subprocess.run([os.environ.get("CC") or "cc", "--version"], capture_output=True, text=True, timeout=60)
        return (p.stdout or p.stderr).strip().splitlines()[0] if (p.stdout or p.stderr).strip() else "-"
    except (OSError, subprocess.SubprocessError):
        return "-"


#: the two modules that hold one entry for every function of the library (tools/ops/front_names.py DIRECTORY, ROWS: the
#: same words, held to each other by tools/tests/test_front_names.py)
NAMES_DIRECTORY = "core/function_schema_table.mojo"
NAMES_ROWS = "core/function_schema_rows.mojo"


def _directory_by_name(tree, rels_of, fast_only, index, workers, flags):
    """{verify group: {NAMES_DIRECTORY, NAMES_ROWS: the hex digest its key holds for the module}} of the staged TREE
    (tools/ops/front_names.py `project`: the function directory by the names a group's tests can ask for); {} when no
    closure holds the directory, under a flag that keys every file raw, and on any doubt of that reading, said on
    stderr: every key is then the one it was. WIDER, NEVER WRONG, also for a fault of the reading itself: whatever it
    raises leaves the whole modules in every key."""
    if not any(NAMES_DIRECTORY in rels for rels in rels_of.values()):
        return {}
    import core_reach  # tools/ops (here: it imports this module)
    if core_reach.raw_flags(flags):
        return {}
    try:
        import front_names  # tools/ops
        got, why = front_names.project(
            tree, {name: [rel for rel in rels if rel not in fast_only] for name, rels in rels_of.items()}, index, SRC,
            workers)
    except Exception as problem:  # noqa: BLE001  (docstring: a fault here must not cost a key, nor narrow one)
        got, why = {}, "%s: %s" % (type(problem).__name__, problem)
    if why:
        print("capi_split: the function directory is keyed whole: %s" % why, file=sys.stderr)
    return got


def verify_keys(m, target, mode, flags=None):
    """THE VERIFY ROW KEY PER UNIT (tools/ops/core_verify_column.sh --reuse-unchanged; lane w591, 2026-12-21: the
    verify's index and tables are DATA in no closure, tools/ops/verify_data.py). The key holds THE PRODUCT the unit's
    lanes execute and THE UNIT'S OWN PART OF THE VERIFY, nothing else of the verify:
      product   ("product_key") the column (target, mode, the compile flags the build passed, else
                `capi_build.sh --print-flags`; the fast-only files left out when the mode is identical and the lint
                passes, `identical_key_skip`; the toolchain pin, KEY_BUILD, KEY_ENV, the C compiler), the FRONT's staged
                closure (the front runs every lane: core/verify_run.mojo; less the version's literal when its proof
                holds) and the unit's own staged closure (its root, or its rows when the root is not written yet);
                then the closures of the units its lanes REACH by class or function name (the table's "reach" entry)
      verify    the unit's table file (verify_table_<unit>.rows: its body's sha256), its slice of the index (its lanes'
                names, numbers, kinds, families, owners, quick words: verify_data.unit_slice), its references
                (core/verify_references/<unit>.json) and the fixtures (verify_data.fixtures_sha)
    A module is read by its code (tools/ops/core_reach.py BY THEIR CODE, the library build key's own reading: a comment or
    a docstring moves no row; `raw_flags` or a doubt keys it by its raw bytes), the verify's DATA (table, index slice,
    references, fixtures) by its content. What an equal key can hide is a line number in a crash's text. Two
    runs with equal keys ran the same product with the same compiler and flags on the same lanes against the same
    references: the operator may reuse the earlier verdict (tools/release_changed.py decides it, with the bytes under
    test bound to these keys). A test added to unit A moves A's key only; an edit of the front moves every unit's; an
    edit of unit B's code moves B's and every unit whose lanes reach B.
    Staged once; the closure walks (the front's and one per unit) run side by side across the cores (lane changed-only).
    THE KEY PER TEST (lane w1114): `front_key` (the column and the front every test runs through) and `run_key` (those, the
    unit's code and that of the units its table names: the key without the verify part) are what the tests of a unit share;
    each one's own data are `test_words`. tools/release_changed.py THE TESTS OF A CHANGED UNIT decides each test from them and
    from the bytes of the libraries it opened.
    THE FRONT AS A UNIT'S TESTS READ IT (lane w1435): the front's closure in a unit's key holds, of the two modules with one
    entry for every function of the library, their code and the entries of the names that unit's tests can ask for
    (tools/ops/front_names.py, under its proof on this staging; the whole modules on any doubt). So `front_key` and every
    key made of it are a unit's own. "held": {another unit that compiles those modules: its product key as THIS unit reads
    it}; "whole": the `front_key`, `product_key` and `run_key` over the front's whole closure (what they were; no decision
    reads them).
    Returns {unit: {"key", "source_key", "product_key", "verify_part", "front_key", "run_key", "modules", "reaches",
    "seam_reach", "front_less_version", "held", "whole"}}
    (`source_key`: the key's inputs that do not depend on the column, for the version probe's fact only;
    `product_key`: the product part alone, which tools/ops/verdict_table.py keys a row's seam reach by; `seam_reach`:
    the units whose code its lanes can run, tools/ops/check_tiers.py THE SEAM REACH, read from this staging so that
    the keys of a build carry the reach of THAT build's tree: tools/release_changed.py reads it)."""
    flags = list(flags) if flags is not None else target_flags(target, mode)
    tree = Path(tempfile.mkdtemp(prefix="capi_split_keys_"))
    try:
        roots = stage(m, tree)
        written = [n for n, _ in roots]  # a unit with no root yet is walked from its rows only: it reaches every unit
        for u in m["units"]:
            if not any(n == u["unit"] for n, _ in roots):
                probe = "capi/split/_plan_%s.mojo" % u["unit"]
                (tree / probe).parent.mkdir(parents=True, exist_ok=True)
                (tree / probe).write_text("".join("import %s\n" % r[:-5].replace("/", ".")
                                                  for r in u["member_rows"] + u["function_rows"]))
                roots.append((u["unit"], probe))
        # the closure walks of the front and every unit together (`closures`: each staged file parsed once, the import
        # frontier across the allocation's cores in processes; was one walk per root on a thread pool, every root
        # parsing the core again at one busy core), then every file of any closure hashed once
        workers = max(1, fanout.cores_allowed())
        # audit changed-only (D1): the front is keyed without the version's literal only when its proof holds
        # audit w591a: and every closure without the seal's one word when its proof holds (KEY_SEAL_MODULE): the front
        # and the evidence unit compile the verify reader (core/multi_gpu_evidence.mojo imports core/core_verify.mojo)
        # lane w1113: and without the whole schema's one word when its proof holds (KEY_SCHEMA_MODULE)
        every_skip = word_skips(tree)
        front_skip = ((KEY_VERSION_MODULE,) if _version_skip_holds(tree) else ()) + every_skip
        fast_only = identical_key_skip(tree, mode, flags)
        # (lane w506) walked without following a fast-only file's imports: what only such a file reaches is in no
        # identical key, as the file itself is not (`closure` SKIP)
        rels_of = {name: sorted(p.relative_to(tree).as_posix() for p in order)
                   for name, (order, _missing) in closures(tree, roots, workers, fast_only).items()}
        import core_reach  # tools/ops (here, not at the top: it imports this module)
        digests = {rel: bytes.fromhex(d) for rel, d in core_reach.file_digests(
            tree, sorted({p for rels in rels_of.values() for p in rels}), workers,
            raw=bool(core_reach.raw_flags(flags))).items()}
        # lane w1427: a words module, in each library, by the names that library's files import from it
        # (tools/ops/mojo_words.py: the proof; the library build key reads it the same way, core_reach.tree_facts)
        import mojo_words  # tools/ops
        named = {} if core_reach.raw_flags(flags) else mojo_words.project(
            tree, {name: [rel for rel in rels if rel not in fast_only] for name, rels in rels_of.items()}, workers)
        both = {name: (rels_of[name], _closure_digest(
                    tree, root, fast_only | set(front_skip if name == "front" else every_skip), rels_of[name],
                    dict(digests, **{rel: bytes.fromhex(d) for rel, d in named.get(name, {}).items()})))
                for name, root in roots}
        walked = {name: digest for name, (_rels, digest) in both.items()}
        if KEY_SCHEMA_MODULE in every_skip:
            # audit w1113a: what the word of the whole schema covered and no test names (THE NAMES THE CODE CHOOSES)
            chosen = chosen_words(m, tree, {name: [rel for rel in rels if rel not in fast_only]
                                            for name, rels in rels_of.items()}, workers)
            walked = {name: (hashlib.sha256(digest.encode() + b"\0chosen\0" + chosen[name]).hexdigest(), n)
                      for name, (digest, n) in walked.items()}
        front_digest, _n = walked["front"]
        # lane w591 (2026-12-21; AGENTS.md part 5 "Compilation and verification are untangled"): the verify's index and
        # tables are DATA (tools/ops/verify_data.py), in no closure (THE VERIFY ROW KEY, below)
        try:
            index = VD.index(verify_models())
        except VD.DataError:
            index = None  # no index: every row's verify part is "-" (never equal to a recorded one)
        # lane w1435: THE FUNCTION DIRECTORY BY THE NAMES A GROUP'S TESTS CAN ASK FOR (tools/ops/front_names.py: the
        # proof, checked on this staging, and every doubt that keeps the two modules whole). The front runs every test,
        # so its closure is in every unit's key; of its two modules that hold one entry for every function of the
        # library a unit's key holds the code and the entries of the names its tests can ask for. `by_name` {unit:
        # {module: its digest for that unit}}; {} when it does not apply, and every key is the one it was
        file_map, root_of = digests, dict(roots)
        by_name = _directory_by_name(tree, rels_of, fast_only, index, workers, flags)
        # the libraries beside the front that compile the directory (the evidence unit, which compiles the verify
        # runner): a unit's key of such a library as that unit reads it is its "held" word (tools/release_changed.py)
        holders = [name for name, rels in rels_of.items()
                   if name != "front" and by_name and (NAMES_DIRECTORY in rels or NAMES_ROWS in rels)]

        def closure_word(name, more):
            """`walked[name]`'s digest with the modules of MORE {module: hex digest} in the place of the file's."""
            seen = dict(named.get(name, {}), **more)
            digest, _count = _closure_digest(
                tree, root_of[name], fast_only | set(front_skip if name == "front" else every_skip), rels_of[name],
                dict(file_map, **{rel: bytes.fromhex(d) for rel, d in seen.items()}))
            if KEY_SCHEMA_MODULE in every_skip:
                digest = hashlib.sha256(digest.encode() + b"\0chosen\0" + chosen[name]).hexdigest()
            return digest
        tools = key_file_digests(KEY_TOOLCHAIN + KEY_BUILD)  # each read once (THE BUILD STEPS ... WITHOUT THEIR COMMENTS)
        kept_commons, cc_word = {}, _cc_identity()   # (the compiler asked once, whatever the number of front words)

        def commons(front_word):
            """(`common`, `source_common`) over FRONT_WORD, the front's closure digest as a unit's key holds it.
            THE SOURCE KEY's common part (lane reuse-probe, 2026-12-11; tools/release_changed.py THE VERSION PROBE): what
            the key holds that does not depend on the column (the front's closure less the version and the index, the
            toolchain pin, the build steps), so the CPU column's version-probe fact can be bound to a GPU column's unit
            in `identical`. Never a reuse key itself: the key (below) adds the target, mode, flags, environment and C
            compiler."""
            if front_word in kept_commons:
                return kept_commons[front_word]
            source_common = hashlib.sha256()
            source_common.update(b"front\0" + front_word.encode())
            for rel in KEY_TOOLCHAIN + KEY_BUILD:
                source_common.update(b"file\0" + rel.encode() + b"\0" + tools[rel])
            common = hashlib.sha256()
            common.update(b"front\0" + front_word.encode())
            common.update(b"column\0" + target.encode() + b"\0" + mode.encode())
            # THE FORM OF THE TARGET'S DEVICE CODE (lane w521, 2026-12-20): tools/ops/release_targets.py says whether an
            # NVIDIA target ships PTX or the pinned ptxas's cubins (cubin_contract.pinned reads it), which decides a
            # library's bytes. That file is in no key (a new target's row must rebuild nothing that exists), so the one
            # fact of it that moves THIS target's bytes is keyed here, by its value
            common.update(b"code\0" + release_targets.device_code(target).encode())
            common.update(b"flags\0" + " ".join(flags).encode())
            for env_name in KEY_ENV:
                common.update(b"env\0" + env_name.encode() + b"\0" + key_env_value(env_name).encode())
            common.update(b"cc\0" + cc_word.encode())
            for rel in KEY_TOOLCHAIN:
                common.update(rel.encode() + b"\0" + tools[rel])
            for rel in KEY_BUILD:
                common.update(b"build\0" + rel.encode() + b"\0" + tools[rel])
            kept_commons[front_word] = (common, source_common)
            return kept_commons[front_word]
        whole_common, _whole_source = commons(front_digest)
        digests = {name: walked[name] for name, _root in roots if name != "front"}
        class_unit = _class_units(m)
        # audit changed-only (2026-12-10): a lane reaches another unit through a FUNCTION it calls by path too (a call's
        # "function": lowbit.pack between a block's calls; a function lane of another unit's table): the function's
        # route table's unit is added like a class's (was: classes only, so a lane calling another unit's function
        # kept its key when that function's code changed)
        class_unit.update(_function_units(m, tree))
        # lane w591 (2026-12-21; AGENTS.md part 5 "Compilation and verification are untangled"): THE VERIFY ROW KEY. The
        # verify's index and tables are DATA (tools/ops/verify_data.py), in no closure: a unit's row is keyed by the
        # PRODUCT it executes (the front's closure in `common`, the unit's own closure, the closures of the units its
        # lanes reach) and by ITS OWN part of the verify (its table file, its slice of the index, its references, the
        # fixtures every fitting lane reads), never by the whole index or another unit's table: a test added to unit A
        # moves A's row only; a product edit moves the rows of the units whose lanes run the edited code.
        out = {}
        for name in sorted(digests):
            digest, modules = digests[name]
            # lane w1435: the front as THIS unit's tests read it (`by_name`; the whole closure where that does not apply)
            mine = by_name.get(name) if NAMES_DIRECTORY in rels_of["front"] else None
            common, source_common = commons(closure_word("front", mine) if mine else front_digest)
            # THE PRODUCT KEY (lane w591): the column and the product code this unit's lanes run here (the front's
            # closure, the unit's own); tools/ops/verdict_table.py keys a row's SEAM REACH by the product keys of the
            # units reached, so a verify edit of a reached unit moves no other unit's row
            p = hashlib.sha256()
            p.update(common.digest())
            p.update(b"unit\0" + name.encode() + b"\0" + digest.encode())
            # (the same over the front's whole closure: what the key was before the directory was read by names. No
            # decision reads it; tools/ops/verify_saving.py counts by it what the reading by names saves)
            p_whole = hashlib.sha256(whole_common.digest())
            p_whole.update(b"unit\0" + name.encode() + b"\0" + digest.encode())
            # THE VERIFY PART ("verify_part"): the unit's own verify data, which no library's bytes hold
            # (tools/release_changed.py requires it equal even when the built bytes are the prior's): its references, its
            # table, its slice of the index (with the fixtures its tests name) and what every unit could read
            v = VD.unit_part(index, name, verify_models(), SRC / "core" / "verify_references")
            h = hashlib.sha256()
            h.update(p.digest())
            h.update(b"verify\0" + v.digest())
            # audit verify-parts (2026-12-09): THE UNITS ITS LANES REACH. The front runs a lane through the core hubs,
            # which make a nested state (a META's member, a search's estimator, a lane's VerifyMake) in the unit of
            # ITS family: the verdict of unit `name` then also depends on that unit's source. Every class its table
            # names (its "reach" entry) adds its unit's closure digest; a class of no known unit adds every unit's
            # (conservative: a miss would reuse a stale verdict, an extra only runs it)
            reached = _reached_units(name, class_unit, digests) | _units_beside(index, name, class_unit, digests)
            # lane w1114: the same without the verify part ("run_key"): what every test of the unit runs, whatever it reads
            run, run_whole = hashlib.sha256(p.digest()), hashlib.sha256(p_whole.digest())
            # (lane w1435: a reached unit that compiles the function directory is read as THIS unit's tests read it, like
            # the front: its closure with the two modules by this unit's names)
            reach_word = {other: (closure_word(other, mine) if mine and other in holders else digests[other][0]).encode()
                          for other in reached}
            for other in sorted(reached):
                h.update(b"reach\0" + other.encode() + b"\0" + reach_word[other])
                run.update(b"reach\0" + other.encode() + b"\0" + reach_word[other])
                run_whole.update(b"reach\0" + other.encode() + b"\0" + digests[other][0].encode())
            # lane w1435: "held": a library beside the front that compiles the directory, keyed as THIS unit reads it
            # (its closure with the two modules by this unit's names, over this unit's common part: the form of a
            # product key). tools/release_changed.py takes such a library, when its bytes moved, for the same on it
            held = {}
            for other in holders if mine else ():
                if other != name:
                    held[other] = hashlib.sha256(common.digest() + b"unit\0" + other.encode() + b"\0"
                                                 + closure_word(other, by_name[name]).encode()).hexdigest()
            # the unit's SOURCE key (above): the same unit inputs over the column-free common part
            s = hashlib.sha256()
            s.update(source_common.digest())
            s.update(b"unit\0" + name.encode() + b"\0" + digest.encode())
            s.update(b"verify\0" + v.digest())
            for other in sorted(reached):
                s.update(b"reach\0" + other.encode() + b"\0" + reach_word[other])
            # audit changed-only (D1): whether the front was keyed without the version's literal (KEY_VERSION_MODULE)
            out[name] = {"key": h.hexdigest(), "source_key": s.hexdigest(), "product_key": p.hexdigest(),
                         "verify_part": v.hexdigest(), "front_key": common.hexdigest(), "run_key": run.hexdigest(),
                         "modules": modules, "reaches": sorted(reached),
                         "front_less_version": KEY_VERSION_MODULE in front_skip, "held": held,
                         "whole": {"front_key": whole_common.hexdigest(), "product_key": p_whole.hexdigest(),
                                   "run_key": run_whole.hexdigest()}}
        # THE SEAM REACH of this staging, recorded with the keys (docstring); `reaches` (the class reach) joins it
        import check_tiers  # tools/ops
        reach = check_tiers.unit_reach(m, sorted(out), {n: set(both[n][0]) for n in written},
                                       {name: row["reaches"] for name, row in out.items()})
        for name, row in out.items():
            row["seam_reach"] = reach[name]
        return out
    finally:
        shutil.rmtree(tree, ignore_errors=True)


def test_words(m, index, refs):
    """THE KEY PER TEST (lane w1114): {unit: {test: "<its data digest> <the other units its rows name, joined by commas>"}} of
    the verify index INDEX with the references files under REFS (tools/ops/verify_data.py `test_parts`: what of the verify's
    data ITS verdict depends on). They are words of DATA, the same for every library, so no build writes them into its keys
    file (audit w1114a: 16,737 of them for each of a release's libraries); tools/release_changed.py `data_now` reads them
    from the data under test. A row that does not read, or that names a class or a function of no known unit, names "?": the
    names group the tests of one process, they key nothing. {} without an index."""
    if index is None:
        return {}
    class_unit = dict(_class_units(m), **_function_units(m))
    out = {}
    for name in index["tables"]:
        parts = VD.test_parts(index, name, VD.recorded_in(Path(refs) / (name + ".json")))
        named = {test: {class_unit[x] or "?" for x in texts if x in class_unit} if texts is not None else {"?"}
                 for test, (_part, texts) in parts.items()}
        out[name] = {test: part + " " + ",".join(sorted(named[test] - {name})) for test, (part, _texts) in parts.items()}
    return out


def _units_beside(index, name, class_unit, digests):
    """The other units whose code runs for a test of another unit that unit NAME's tests are compared with or run by name
    (verify_data.py `twins_elsewhere`): that test's own unit and those its row names (audit w1114a; the reach entry of the
    table holds a twin's names, not those of a test run by name); every unit when it could be any."""
    beside = VD.twins_elsewhere(index, name) if index is not None else frozenset()
    if beside is None:
        return set(digests) - {name}
    units = set()
    for k in beside:
        words = VD.lane_texts(index, k)
        units |= {index["tables"][index["places"][k][0]]} | ({class_unit[x] for x in words if x in class_unit}
                                                             if words is not None else {None})
    return set(digests) - {name} if not units <= set(digests) else units - {name}


def verify_models():
    """The directory of the verify's data files of the keyed tree (lane w591: beside SRC's tree, the packaged models
    directory python_capi/mojolearn_capi/models; tools/ops/verify_data.py)."""
    return SRC.parent / "python_capi" / "mojolearn_capi" / "models"


def _class_units(m):
    """Each schema estimator's unit (capi/mojolearn_api.json estimators' family word -> core/member_families.mojo
    number -> the unit of tools/ops/capi_units.json holding it); None when the chain does not resolve."""
    manifest = json.loads((SRC / "capi" / "mojolearn_api.json").read_text())
    numbers = member_leaves.family_numbers(SRC / FAMILIES)  # (audit w622a: the one reader)
    unit_of_family = {int(f): u["unit"] for u in m["units"] for f in u.get("families", [])}
    # audit w513a: the classes the schema marks internal (`_IterableCV`) are in no manifest since lane w513, but the core
    # makes them and their verify lanes and cases name them: capi/tests/internal_estimators.json gives their family
    internal = SRC / "capi" / "tests" / "internal_estimators.json"
    extra = json.loads(internal.read_text()).get("estimators", []) if internal.is_file() else []
    out = {}
    for e in list(manifest.get("estimators", [])) + list(extra):
        if isinstance(e, dict) and e.get("name"):
            n = numbers.get(e.get("family") or "")
            out[e["name"]] = unit_of_family.get(n) if n is not None else None
    return out


#: a function's layout in the generated function table: FunctionLayout(String(name), String(path), String(table), ...)
FUNCTION_LAYOUT_RE = re.compile(r'FunctionLayout\(String\("([^"]*)"\), String\("([^"]*)"\), String\("([^"]*)"\)')
FUNCTION_TABLE = "core/function_schema_table.mojo"


def _function_units(m, tree=None):
    """{function path: the unit whose function rows route its table} (audit changed-only, 2026-12-10), from the
    generated function table (core/function_schema_table.mojo: each function's path and route table) and the map's
    rows files (`rows_tables`). A table the front routes is left out (the front is in every unit's key); a table no
    unit and not the front routes maps to None (every unit: `_reached_units`). {} when the table cannot be read (then
    no function adds a unit, as before this audit; the decider's other checks are unchanged)."""
    try:
        text = (SRC / FUNCTION_TABLE).read_text()
    except OSError:
        return {}
    unit_of_table = {}
    for u in m.get("units", []):
        for rel in u.get("function_rows", []):
            try:
                for t in rows_tables(rel):
                    unit_of_table[t] = u["unit"]
            except OSError:
                continue
    front_tables = set()
    for rel in (m.get("front") or {}).get("function_rows", []):
        try:
            front_tables.update(rows_tables(rel))
        except OSError:
            continue
    out = {}
    for _name, path, table in FUNCTION_LAYOUT_RE.findall(text):
        if table in front_tables:
            continue
        out[path] = unit_of_table.get(table)
    return out


def _reached_units(name, class_unit, digests):
    """The other units whose classes unit `name`'s verify table names (`verify_keys`: the table's "reach" entry,
    tools/ops/gen_verify_table.py `unit_table_data`); every unit when one of them resolves to no unit; none when the
    unit has no table (a stack unit; a table missing from the tree keys its row by "-", never equal to a recorded one)."""
    try:
        words = VD.table(name, verify_models())["reach"]
    except VD.DataError:
        return set()
    reached = set()
    for word in set(words):
        if word not in class_unit:
            continue
        unit = class_unit[word]
        if unit is None or unit not in digests:
            return set(digests) - {name}
        if unit != name:
            reached.add(unit)
    return reached


#: THE KEYS FILE's format (lane changed-only, 2026-12-10). v2 adds what tools/release_changed.py needs to bind every
#: unit's verdict to BYTES, not only to sources: the package version the library carries, the library form, the front's
#: file name, and per unit of a split build the file of its own library and that file's sha256 (from the build's
#: units.json row, taken only when the file on disk still has the row's bytes). A v1 file binds nothing per unit:
#: the decider takes no reuse from it (every unit CHANGED).
KEYS_FORMAT = "mojolearn.verify-unit-keys.v2"
UNITS_MANIFEST = "units.json"


def _file_sha(path):
    hl = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            hl.update(chunk)
    return hl.hexdigest()


def package_version():
    """capi/VERSION.txt of the keyed tree, "-" when there is none (the version every library compiles in:
    core/package_version.mojo, the provenance of every verify document)."""
    p = SRC / "capi" / "VERSION.txt"
    return p.read_text().strip() if p.is_file() else "-"


def schema_word():
    """The whole schema's word of the keyed tree (KEY_SCHEMA_MODULE), "-" when there is none: what a verify document of this
    library says as "schema_hash" (tools/ops/core_verify_merge.py: a column whose every unit was taken names it)."""
    p = SRC / KEY_SCHEMA_MODULE
    found = re.search(r"^comptime SCHEMA_HASH = (\d+)$", p.read_text(), re.M) if p.is_file() else None
    return found.group(1) if found else "-"


def keys_document(units, target, mode, library_paths):
    """THE KEYS FILE of one built library (tools/ops/capi_build.sh: `keys --library <front> [--library units.json]
    [--library libMojolearnMath]`): the unit keys (`verify_keys`), the sha256 of every named file but units.json, and,
    for the split form (units.json named), each unit's own library file and sha256 from the rows of THIS front. A unit
    whose row is missing, whose file is gone or whose bytes are not its row's gets "-": never reusable. The unit files
    are hashed side by side (a thread pool from the cores: hashlib releases the GIL on large reads)."""
    paths = [Path(p) for p in library_paths]
    manifest = next((p for p in paths if p.name == UNITS_MANIFEST), None)
    files = [p for p in paths if p.name != UNITS_MANIFEST]
    fronts = [p for p in files if p.name.startswith("libmojolearn_core")]
    doc = {"schema": KEYS_FORMAT, "target": target, "mode": mode, "version": package_version(),
           "schema_hash": schema_word(), "form": "split" if manifest is not None else "single",
           "library": fronts[0].name if len(fronts) == 1 else "-",
           "libraries": {p.name: (_file_sha(p) if p.is_file() else "-") for p in files}, "units": units}
    if manifest is None:
        return doc
    try:
        built = json.loads(manifest.read_text()) if manifest.is_file() else {}
    except ValueError:
        built = {}
    built = built if isinstance(built, dict) else {}
    rows = built.get("units", [])
    mine = [r for r in rows if isinstance(r, dict) and r.get("front") == doc["library"] and r.get("unit") in units]
    # THE BUILT BYTES (tools/ops/built_bytes.py; tools/release_changed.py reads them): each library's `code_sha256` as
    # its build recorded it, taken only for a file that still has the bytes of its record ("-" otherwise: never equal)
    front_rec = (built.get("fronts") or {}).get(doc["library"]) or {}
    front_same = bool(front_rec.get("sha256")) and front_rec.get("sha256") == doc["libraries"].get(doc["library"])
    doc["front_code_sha256"] = (front_rec.get("code_sha256") or "-") if front_same else "-"

    def bound(r):
        f = manifest.parent / str(r.get("file", ""))
        sha = _file_sha(f) if f.is_file() else "-"
        same = sha == r.get("sha256")
        return r["unit"], str(r.get("file", "")), (sha if same else "-"), ((r.get("code_sha256") or "-") if same else "-")
    workers = max(1, min(len(mine) or 1, fanout.cores_allowed()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for unit, fname, sha, code in pool.map(bound, mine):
            units[unit]["file"] = fname
            units[unit]["library_sha256"] = sha
            units[unit]["code_sha256"] = code
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p = sub.add_parser("plan")
    p.add_argument("--json", default="")
    p.add_argument("--peaks", default="")
    b = sub.add_parser("build")
    b.add_argument("--target", default="host")
    b.add_argument("--mode", default="identical")
    b.add_argument("--out-dir", default="")
    b.add_argument("--flags", default="", help="the compile flags (capi_build.sh --split passes its own)")
    b.add_argument("--units", default="", help="comma list of units (front included by name) to build; default all")
    b.add_argument("--workers", type=int, default=0, help="0: from the cores (memory admission always applies)")
    b.add_argument("--reserve-cores", type=int, default=0)
    b.add_argument("--reserve-gib", type=float, default=2.0)
    b.add_argument("--peaks", default="", help="a peaks.tsv of an earlier build: its measured peaks plan this one")
    b.add_argument("--slot", action="store_true", help="each compile through tools/compile_slot.sh (the laptop)")
    b.add_argument("--keep-stage", default="", help="stage into this directory and keep it")
    b.add_argument("--reuse-from", default="", help="an earlier build's out directory: every library whose key is this "
                   "tree's is copied from it, the rest compiled (tools/ops/unit_reuse.py; writes unit_keys.tsv)")
    b.add_argument("--explain", action="store_true", help="with --reuse-from: print, per library that would compile, "
                   "the closure files that differ from that build's record; compile and write nothing")
    k = sub.add_parser("keys", help="the verify's reuse key per unit (lane verify-parts; core_verify_column.sh)")
    k.add_argument("--target", default="host")
    k.add_argument("--mode", default="identical")
    k.add_argument("--json", required=True, help="write {schema, target, mode, units: {unit: {key, modules}}} here")
    # audit cicd-eval (2026-12-10): THE KEYS OF A BUILT LIBRARY. capi_build.sh writes them beside the library it built,
    # from the tree and the flags it compiled with (--flags=...), and names the files it wrote (--library, repeatable):
    # their sha256 go into the JSON, so core_verify_column.sh reuses a verdict only for the library these keys
    # describe (a key computed from the verifier's checkout said nothing about the library in --lib-dir)
    k.add_argument("--flags", default=None, help="the compile flags the build passed (default: capi_build.sh --print-flags)")
    k.add_argument("--library", action="append", default=[], help="a built file the keys describe (its sha256 recorded)")
    au = sub.add_parser("audit", help="the audits of libraries this build did not compile (audit_library; rewrites nothing)")
    au.add_argument("--target", default="host")
    au.add_argument("--mode", default="identical")
    au.add_argument("--out-dir", required=True)
    au.add_argument("--flags", default=None, help="the column's compile flags (default: capi_build.sh --print-flags)")
    au.add_argument("--files", default="", help="comma list of library file names (default: the front and every unit)")
    args = ap.parse_args(argv)
    if args.cmd == "audit":
        flags = target_flags(args.target, args.mode) if args.flags is None else args.flags.split()
        n, problems = audit_directory(args.out_dir, args.target, args.mode, flags,
                                      [f for f in args.files.split(",") if f] or None)
        for p in problems:
            print("capi_split: REFUSING: " + p, flush=True)
        print("capi_split: audit %s: %d libraries of %s %s in %s%s" % (
            "FAIL" if problems else "PASS", n, args.target, args.mode, args.out_dir,
            " (%d refusals)" % len(problems) if problems else ""))
        return 1 if problems else 0
    m = load_map()
    if args.cmd == "keys":
        units = verify_keys(m, args.target, args.mode, None if args.flags is None else args.flags.split())
        doc = keys_document(units, args.target, args.mode, args.library)
        Path(args.json).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        print("capi_split: verify keys of %d units (%s form) -> %s" % (len(units), doc["form"], args.json))
        return 0
    if args.cmd == "check":
        problems = check(m)
        # lane split-wiring (2026-12-09): and every (seam id, unit) cell the front can address is answered
        # (tools/ops/check_split_seams.py; its own command prints the table). Not in `build`: a build's refusal stays
        # the map's; the seam table is checked with the map here and by its own command at the merge
        import check_split_seams  # noqa: E402  (tools/ops, on the path above)
        seam_problems, _cells = check_split_seams.check(REPO)
        problems += ["seam table: " + p for p in seam_problems]
        print("capi_split: the unit map holds" if not problems else "capi_split: " + "\n  ".join([""] + problems))
        return 1 if problems else 0
    if args.cmd == "plan":
        problems = check(m)
        if problems:
            print("capi_split: the unit map does not hold:\n  " + "\n  ".join(problems))
        tree = Path(tempfile.mkdtemp(prefix="capi_split_plan_"))
        try:
            roots = stage(m, tree)
            # every unit of the map, written or not: an unwritten unit is planned from its rows
            for u in m["units"]:
                if not any(n == u["unit"] for n, _ in roots):
                    probe = "capi/split/_plan_%s.mojo" % u["unit"]
                    (tree / probe).parent.mkdir(parents=True, exist_ok=True)
                    (tree / probe).write_text("".join("import %s\n" % r[:-5].replace("/", ".")
                                                      for r in u["member_rows"] + u["function_rows"]))
                    roots.append((u["unit"], probe))
            rows, seams = plan(m, tree, roots, read_peaks(args.peaks))
        finally:
            shutil.rmtree(tree, ignore_errors=True)
        print_plan(rows, seams, m["budget_gib"])
        if args.json:
            Path(args.json).write_text(json.dumps({"units": rows, "front_seams": seams}, indent=1) + "\n")
        return 1 if problems else 0
    return build(m, args)


if __name__ == "__main__":
    sys.exit(main())
