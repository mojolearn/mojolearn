#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The layering check of the core: shared code never imports family code (lane split-build round 3, 2026-12-08).

What it checks. The import graph of the C library (tools/ops/capi_fanout_check.py `imports_of` / `module_file`, the
same walk the fan-out check and tools/ops/capi_split.py use), from the C root, every unit root, every split form under
capi/split/front/ and every rows file of tools/ops/capi_units.json. Each module is placed by tools/ops/layering.json:
the SHARED FLOOR (core/, capi/ and the base dirs), a FAMILY (a group of top-level directories whose units the data
names), a STACK (top-level directories several families use: the row's "dir" names the group, its optional "dirs"
lists every directory of it), a front split form, or an exempt single form. A module
of a family that still sits in core/ belongs to its family: the data's family_in_core rows, plus every rows file and
hook module capi_units.json gives a unit (derived). Every direct import edge is judged; each violation is one line
`LAYERING <rule> <importer> -> <imported>`:

  a     a module of the shared floor imports a family or stack module
  b     a family or stack imports another family's or stack's module that is not one of its allowed leaves
  c     a family module sits in core/ (the line names its family): the list must shrink to empty
  d     a seam's split form (capi/split/front/**) imports a family or stack module
  leaf  an allowed leaf imports a non-leaf module of its own group (linking the leaf would pull the stack in)
  inner    the inner core is not closed, or grew without a reason (THE THREE LAYERS below)
  service  a declared shared service imports outside what it declares, or reaches a module it never compiles
  map   the data does not hold: a directory in no group, a unit in no family or in two, a stale row
  words a text a user reads holds an internal word (THE ERROR WORDS below): one line per text,
        `LAYERING words <file>:<line> -> <word> in "<text>"`

THE ERROR WORDS (2026-12-16). An error says what was wrong with the call and what to do instead, in plain words. The
string literals of every `Error(` call in a Mojo file under src/ (a `raise Error(...)`, a `return Error(...)`, the
pieces of a concatenation across lines; comments, docstrings and `comptime assert` texts are not read), and every
string under a schema key ending in `text` / `texts` or named `refused` / `refusal` in src/core/schema/**/*.json, may
not hold: a record number (DEVIATION n), an IDENTITY_PATHS row, an agent task word ("lane"), RUN OWED, TODO,
"audit", a date (YYYY-MM-DD), a rung number, or a source file name: a name ending in .mojo, .py, .pyx, .cu, .cuh,
.cpp, .hpp, .h, .rs, .tsv or .md (`knn.mojo`, `arima.pyx:310`, `NOT_IMPLEMENTED.tsv`), or a path with a slash to a file or
directory of the checkout, read from the checkout or its src/ (`neighbors/impl/ball_cover/`, `tools/ops/capi_units.json`;
`n_samples/n_features` names nothing and is kept; a verify schema's text values are fixture data, so file names pass
there). Check and test programs (a path through checks/ or tests/, or any
module with a `def main(`: a library module has none) are read by their authors, not by users, and are not scanned.
Verify names its unit a lane in its own interface (verify is protected): the lane word is allowed in a file whose
path holds `verify`, in core/multi_gpu_evidence.mojo and so in the verify schemas (verify_lanes*,
functions/verify_commands.json). A text built
in a named constant and raised by name is not seen (only literals inside the call are).

THE THREE LAYERS OF THE FLOOR (lane w55-layers, 2026-12-13; Andrew: "should we have an inner core and outer core?";
"i think this should be the true core no? [the files every unit compiles]"). The floor is one directory of 500 files;
which of them a unit compiles is decided by imports, so the layers are DECLARED in the data and CHECKED here (no file
moves: a move of 500 files would change every import line of the library to state what one list states):

  INNER CORE       layering.json "inner_core": the modules EVERY unit of the split library compiles, each with the
                   reason every unit needs it. An edit of one rebuilds all 26 libraries, so the list is short and
                   closed: an inner module imports only inner modules (rule inner, one line per edge), and a floor
                   module that every unit root's closure reaches without a row is a violation (rule inner: "compiled
                   into every unit and not in inner_core", with the chain from a unit root): a new file of the inner
                   core needs its stated reason, or the import that brings it is cut.
  SHARED SERVICES  every other floor module that is not a family's (the meta-estimator machinery, the model file
                   reader and writer, the host door, the schema reader): used by several units, not all. A service
                   the data DECLARES (layering.json "services": a name, its modules, the services it uses) is checked:
                   "closed": true -> its modules import only the inner core, their own service and the services it
                   uses; "never": [module, reason] -> none of its modules reaches that module in a split build (a cut
                   that must stay cut: the chain is printed). The floor modules no row names are the undeclared rest:
                   rule a still holds for them (nothing in the floor imports a family).
  PER-UNIT         a family's own code and data: the family and stack directories, family_in_core, the rows files and
                   hook modules of capi_units.json (rules b, c, leaf).

A module is read as a split build compiles it: a single form with a split form is its split form (`view`).
Every edge violation is followed by one `  chain:` line, a shortest import chain from a root of the walk to the importer.

A unit root may import its own rows files and hook modules wherever they sit (derived from capi_units.json), and the
other groups' modules its row lists under "root_serves" (the tables it answers a coarse entry with; lane untangle3)
when each is that unit's code alone: in no other image's split-view closure (audit untangle3). Those edges are not
rule b; another group's module importing a listed one, or a listed one another image also compiles, is a map problem
and the edge stays rule b.

The single forms of the front's overlays (capi_units.json front.overlay, and every core/<path> with a split form at
capi/split/front/core/<path>) and the data's split_generated modules are the single build's direct calls: they are
not judged; their split forms are (rule d).

Usage (in the checkout; stdlib only, nothing compiled):
  python3 tools/ops/check_layering.py                       violations, then one summary line; exit 1 if any
  python3 tools/ops/check_layering.py --report              the counts per rule and per group; exit 0
  python3 tools/ops/check_layering.py --layers layers.tsv   also write every floor module's layer (inner, a declared
                                                            service, shared, a family) and how many units compile it
  python3 tools/ops/check_layering.py --classes core_classes.tsv
                                                            add the FAMILY / STACK rows of a classification
                                                            (module, class, target path, reason) for this run
  python3 tools/ops/check_layering.py --write-classes core_classes.tsv
                                                            write those rows into layering.json family_in_core
                                                            (rows of modules no longer in core/ are dropped)

Parallel plan (AGENTS.md hard rules). The walk is breadth first; each level's files are independent and are parsed
across the cores this process may use (`capi_fanout_check.cores_allowed`; each worker holds one file's text, a few
MiB at most), serially only for a level under SERIAL_BELOW files, where starting the workers costs more than the
reading. Judging the edges is one pass over a dictionary (well under a second for the ~3,500 modules of the library).
The error-word scan reads each Mojo and schema file once; the files are independent and are split in chunks across
the same workers (`error_words`), each worker holding one file's text at a time.
"""
import argparse
import collections
import concurrent.futures
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import capi_fanout_check as fanout  # noqa: E402  (the import-graph walk: `imports_of`, `module_file`, the cores)
sys.path.insert(0, str(REPO / "tools"))
# (GENERATED: the registered generated tables, repository paths; BUILD_WRITTEN: the other modules a build writes, import
# names)
from generated_sources import BUILD_WRITTEN, GENERATED  # noqa: E402

DATA = "tools/ops/layering.json"
UNITS = "tools/ops/capi_units.json"
FRONT_SPLIT = "capi/split/front/"
#: the Mojo import root under the checkout (2026-12-09, the move under src/): the walk, every module path of the data
#: and the unit map, and every printed path are relative to it; the data and the map stay at <checkout>/tools/ops
SRC = "src"
RULES = ("a", "b", "c", "d", "leaf", "inner", "service", "map", "words")
#: the rules whose violation is one import edge (importer -> imported): each is printed with its chain
EDGE_RULES = ("a", "b", "d", "leaf", "inner", "service")
SERIAL_BELOW = 64  # a BFS level smaller than this is parsed in this process


def top_of(rel):
    return rel.split("/", 1)[0]


def module_path(name):
    """A module named as a path, a dotted name or a bare core name -> its path relative to the checkout."""
    name = name.strip()
    if name.endswith(".mojo"):
        return name
    if "/" in name:
        return name + ".mojo"
    if "." in name:
        return name.replace(".", "/") + ".mojo"
    return "core/" + name + ".mojo"


def stack_dirs(row):
    """The top-level directories of a stack row: its "dirs" when given (the named "dir" first, then the rest, each
    once), else its one "dir"."""
    out = [row["dir"]]
    for d in row.get("dirs", []):
        if d not in out:
            out.append(d)
    return out


def read_classes(path):
    """The FAMILY and STACK rows of a classification TSV (module, class, target path, reason; split-coremove's
    ~/mojolearn-evidence/split-build/core_classes.tsv): [{"module", "dir", "reason"}]. The class is `FAMILY <dir>`
    or `STACK <dir>`; without a dir after the word, the target path's top directory. SHARED rows and a header row
    are skipped."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        cols = line.split("\t")
        if len(cols) < 2:
            continue
        words = cols[1].split()
        if not words or words[0].upper() not in ("FAMILY", "STACK"):
            continue
        target = cols[2].strip() if len(cols) > 2 else ""
        where = words[1] if len(words) > 1 else (top_of(target) if target else "")
        reason = cols[3].strip() if len(cols) > 3 and cols[3].strip() else cols[1].strip()
        rows.append({"module": module_path(cols[0]), "dir": where.strip("/"), "reason": reason})
    return rows


class Layering:
    """The placement of every module (floor, base, front, exempt, a group or unmapped) and the map problems."""

    def __init__(self, root, data, units, classes=()):
        self.root = root
        self.problems = []  # (rule "map", subject, what)
        self.floor_dirs = set(data.get("floor_dirs", ["core", "capi"]))
        self.base_dirs = {row["dir"] for row in data.get("base_dirs", [])}
        self.group_of_dir = {}
        self.kind_of_group = {}
        self.all_leaves = set()
        self.leaves = {}
        for d in self.floor_dirs | self.base_dirs:
            self.group_of_dir[d] = None
        stack_units = {}
        for row in data.get("stacks", []):
            d = row["dir"]
            # a stack is one group named by its "dir"; "dirs" (lane untangle2-map, 2026-12-09) lists every top-level
            # directory of that group (the named one included), each claimed once
            for sd in stack_dirs(row):
                self._claim(sd, d, "stack")
            if row.get("unit"):
                stack_units.setdefault(row["unit"], []).append(d)
            if row.get("all_leaves"):
                self.all_leaves.add(d)
        family_units = {}
        for row in data.get("families", []):
            name = row["family"]
            if name in self.kind_of_group:
                self.problems.append(("map", "family:" + name, "(the name is used twice, or by a stack)"))
                continue
            self.kind_of_group[name] = "family"
            for d in row.get("dirs", []):
                self._claim(d, name, "family")
            for u in row.get("units", []):
                family_units.setdefault(u, []).append(name)
        for row in list(data.get("stacks", [])) + list(data.get("families", [])):
            group = row.get("family") or row["dir"]
            for leaf in row.get("leaves", []):
                rel = leaf["module"]
                # job 0104 (wave49-core-causes entry 8): a registered generated table (tools/generated_sources.py
                # GENERATED: written by the build, gitignored) is a leaf whether or not this checkout has built it;
                # lane w718: and so is a module its BUILD_WRITTEN names (the tokenizer steps' tables)
                if (not (root / rel).is_file() and (SRC + "/" + rel) not in GENERATED
                        and rel.removesuffix(".mojo").replace("/", ".") not in BUILD_WRITTEN):
                    self.problems.append(("map", rel, "(allowed leaf of %s: no such file)" % group))
                elif self.group_of_dir.get(top_of(rel)) != group:
                    self.problems.append(("map", rel, "(allowed leaf of %s: not in that group's directories)" % group))
                else:
                    self.leaves[rel] = group
        # the units: each in exactly one family, or the unit of one or more stacks
        self.unit_groups = {}
        self.unit_root = {}
        map_units = units.get("units", [])
        known = {u["unit"] for u in map_units}
        for u in sorted(set(family_units) | set(stack_units)):
            if u not in known:
                named = family_units.get(u, []) + stack_units.get(u, [])
                self.problems.append(("map", "unit:" + u, "(named by %s, not in %s)" % (",".join(named), UNITS)))
        for u in map_units:
            name = u["unit"]
            fams, stacks = family_units.get(name, []), stack_units.get(name, [])
            if len(fams) + (1 if stacks else 0) != 1:
                self.problems.append(("map", "unit:" + name, "(in no family or stack)" if not fams and not stacks
                                      else "(in %s)" % ",".join(fams + stacks)))
            self.unit_groups[name] = set(fams) | set(stacks)
            if u.get("root"):
                self.unit_root[u["root"]] = name
        # ROOT_SERVES (lane untangle3, 2026-12-09; untangle-nn-AUDIT.md H1, and its H2 "unit_serves" for family rows): a
        # stack row may name, under "root_serves" {"modules": [...]}, the modules of other groups its UNIT ROOT answers a
        # coarse entry with (the nnrt root answers SEAM_NNRT_ENTRY with the neural families' entry tables); a family row
        # names them per unit, {"units": {unit: [...]}} (the language units' rows, members and answers that sit in neural
        # directories). Only that root may import them: its edges to them are not rule b, and any other group's module
        # importing one is a map problem (and still rule b).
        #
        # TIGHTENED (audit untangle3, 2026-12-09): what a unit root may import across the line is DERIVED from
        # capi_units.json, never taken on trust from a list:
        #   1. the unit's own rows files and hook modules (its member_rows, function_rows, hook_modules), wherever they
        #      sit: they are that unit's code by the map; nothing needs listing for them;
        #   2. a listed module (an entry table, member or answer the root answers a seam with) is accepted only when it
        #      is that unit's code alone: not another unit's rows, hook module or root, listed for one unit only,
        #      imported by the root, and in NO other image's split-view closure (every other unit root and the front:
        #      `judge`). A listed module another image also compiles is reported (map) and its edge stays rule b: a
        #      root importing another unit's code is never hidden.
        self.root_serves = {}
        self.served_by = {}
        self.serves_listed = {}  # listed module -> (unit root, unit, group): checked against the closures in `judge`
        root_of_unit = {u["unit"]: u["root"] for u in map_units if u.get("root")}
        owned_by = {}  # rows file / hook module -> the units capi_units.json gives it to
        for u in map_units:
            own = list(u.get("member_rows", [])) + list(u.get("function_rows", []))
            own += [module_path(dotted) for dotted in u.get("hook_modules", [])]
            for rel in own:
                owned_by.setdefault(rel, set()).add(u["unit"])
                unit_root = root_of_unit.get(u["unit"])
                if unit_root and top_of(rel) not in self.floor_dirs and (root / rel).is_file():
                    self.root_serves.setdefault(unit_root, set()).add(rel)  # derived (1)
        for row in list(data.get("stacks", [])) + list(data.get("families", [])):
            serves = row.get("root_serves")
            if not serves:
                continue
            group = row.get("family") or row["dir"]
            own_units = list(row.get("units", [])) + ([row["unit"]] if row.get("unit") else [])
            per_unit = dict(serves.get("units", {}))
            if "modules" in serves:
                per_unit[row.get("unit", "")] = serves["modules"]
            for unit, modules in sorted(per_unit.items()):
                unit_root = root_of_unit.get(unit)
                if not unit_root or unit not in own_units:
                    self.problems.append(("map", "group:" + group, "(root_serves names %r, not a unit of this group "
                                          "with a root)" % unit))
                    continue
                served = self.root_serves.setdefault(unit_root, set())
                for rel in modules:
                    if not (root / rel).is_file():
                        self.problems.append(("map", rel, "(root_serves of %s: no such file)" % group))
                    elif self.group_of_dir.get(top_of(rel)) in (None, group):
                        self.problems.append(("map", rel, "(root_serves of %s: not another group's module)" % group))
                    elif unit in owned_by.get(rel, set()):
                        self.problems.append(("map", rel, "(root_serves of %s: unit %s's own rows or hook module, "
                                              "derived from %s; delete the row)" % (group, unit, UNITS)))
                    elif rel in owned_by or rel in root_of_unit.values():
                        self.problems.append(("map", rel, "(root_serves of %s for unit %s: another unit's code (%s))"
                                              % (group, unit, ",".join(sorted(owned_by.get(rel, set())))
                                                 or "a unit root")))
                    elif rel in self.serves_listed:
                        self.problems.append(("map", rel, "(root_serves of %s for unit %s: also listed for unit %s)"
                                              % (group, unit, self.serves_listed[rel][1])))
                    else:
                        served.add(rel)
                        self.served_by[rel] = unit_root
                        self.serves_listed[rel] = (unit_root, unit, group)
        # family code in core/: the rows files and hook modules of each unit (derived), then the data's rows
        self.fam_core = {}
        for u in map_units:
            groups = self.unit_groups.get(u["unit"], set())
            if len(groups) != 1:
                continue
            group = next(iter(groups))
            for rel in list(u.get("member_rows", [])) + list(u.get("function_rows", [])):
                if top_of(rel) in self.floor_dirs and (root / rel).is_file():
                    self.fam_core[rel] = (group, "rows of unit %s (%s)" % (u["unit"], UNITS))
            for dotted in u.get("hook_modules", []):
                rel = module_path(dotted)
                if top_of(rel) in self.floor_dirs and (root / rel).is_file():
                    self.fam_core[rel] = (group, "hook module of unit %s (%s)" % (u["unit"], UNITS))
        for row in list(data.get("family_in_core", [])) + list(classes):
            rel = module_path(row["module"])
            named = row.get("family") or row.get("dir", "")
            group = named if named in self.kind_of_group else self.group_of_dir.get(named)
            from_tsv = "family" not in row
            if not (root / rel).is_file():
                if not from_tsv:
                    self.problems.append(("map", rel, "(family_in_core row: no such file; delete the row)"))
                continue
            if top_of(rel) not in self.floor_dirs:
                if not from_tsv:
                    self.problems.append(("map", rel, "(family_in_core row: not in the floor; delete the row)"))
                continue
            if not group:
                self.problems.append(("map", rel, "(family_in_core row: %r is no family or stack)" % named))
                continue
            self.fam_core[rel] = (group, row.get("reason", ""))
        # the single forms whose split form the front builds instead
        self.exempt = set()
        self.split_form = {}  # single form -> the split form every image compiles in its place (the closures' view)
        front = units.get("front", {})
        for target, source in front.get("overlay", {}).items():
            if source.startswith(FRONT_SPLIT):
                self.exempt.add(target)
                self.split_form[target] = source
        front_dir = root / FRONT_SPLIT
        if front_dir.is_dir():
            for p in sorted(front_dir.rglob("*.mojo")):
                target = p.relative_to(front_dir).as_posix()
                if (root / target).is_file():
                    self.exempt.add(target)
                    self.split_form[target] = p.relative_to(root).as_posix()
        for row in data.get("split_generated", []):
            self.exempt.add(row["module"])
        self.front_root = front.get("root", "capi/mojolearn_core_capi.mojo")
        self.rows = [rel for u in map_units for rel in list(u.get("member_rows", [])) + list(u.get("function_rows", []))]
        self.rows += list(front.get("function_rows", []))
        self._layers(data)

    def _layers(self, data):
        """THE THREE LAYERS (module note): the inner core's rows and the declared services, with the data's own
        problems. A row may say "absent_ok": true for a module a build writes (core/split_unit_names.mojo) or one
        that arrives with another change: it is declared and need not be in this checkout."""
        root = self.root
        inner = data.get("inner_core")
        self.inner_declared = inner is not None
        self.inner = {}  # module -> reason
        for row in (inner or {}).get("modules", []):
            rel = module_path(row["module"])
            if rel in self.inner:
                self.problems.append(("map", rel, "(inner_core: named twice)"))
                continue
            if not str(row.get("reason", "")).strip():
                self.problems.append(("map", rel, "(inner_core row: no reason; a module of the inner core states why "
                                      "every unit needs it)"))
            if not (root / rel).is_file():
                if not row.get("absent_ok"):
                    self.problems.append(("map", rel, "(inner_core row: no such file; delete the row)"))
            elif self.place(rel)[0] not in ("floor", "base", "exempt"):
                self.problems.append(("map", rel, "(inner_core row: a family's, a stack's or the front's module is "
                                      "never inner core)"))
            self.inner[rel] = str(row.get("reason", ""))
        self.services = []  # {"name", "modules": set, "closed": bool, "uses": [names], "allowed": set, "never": [...]}
        self.service_of = {}
        by_name = {}
        for row in data.get("services", []):
            name = row["service"]
            if name in by_name:
                self.problems.append(("map", "service:" + name, "(named twice)"))
                continue
            modules = set()
            for pattern in row.get("modules", []):
                found = ([p.relative_to(root).as_posix() for p in sorted(root.glob(pattern))] if "*" in pattern
                         else ([pattern] if (root / pattern).is_file() else []))
                if not found and not row.get("absent_ok"):
                    self.problems.append(("map", pattern, "(service %s: no such file; delete the row)" % name))
                modules.update(found)
            for rel in sorted(modules):
                if rel in self.inner:
                    self.problems.append(("map", rel, "(service %s: the module is inner core)" % name))
                elif rel in self.service_of:
                    self.problems.append(("map", rel, "(in services %s and %s)" % (self.service_of[rel], name)))
                else:
                    self.service_of[rel] = name
            never = []
            for item in row.get("never", []):
                if not str(item.get("reason", "")).strip():
                    self.problems.append(("map", "service:" + name, "(never %s: no reason)" % item.get("module")))
                never.append((module_path(item["module"]), str(item.get("reason", ""))))
            svc = {"name": name, "modules": modules, "closed": bool(row.get("closed")),
                   "uses": list(row.get("uses", [])), "never": never}
            by_name[name] = svc
            self.services.append(svc)
        for svc in self.services:
            allowed = set(svc["modules"])
            for used in svc["uses"]:
                if used not in by_name:
                    self.problems.append(("map", "service:" + svc["name"], "(uses %r, which is no service)" % used))
                else:
                    allowed |= by_name[used]["modules"]
            svc["allowed"] = allowed

    def _claim(self, d, group, kind):
        if d in self.group_of_dir:
            self.problems.append(("map", d + "/", "(in %s and %s)" % (self.group_of_dir[d] or "the floor", group)))
            return
        self.group_of_dir[d] = group
        self.kind_of_group[group] = kind

    def place(self, rel):
        """(kind, groups): kind is exempt, front, floor, base, group or unmapped."""
        if rel in self.exempt:
            return "exempt", frozenset()
        if rel.startswith(FRONT_SPLIT):
            return "front", frozenset()
        if rel in self.unit_root:
            return "group", frozenset(self.unit_groups.get(self.unit_root[rel], ()))
        if rel in self.fam_core:
            return "group", frozenset([self.fam_core[rel][0]])
        top = top_of(rel)
        if top in self.floor_dirs:
            return "floor", frozenset()
        if top in self.base_dirs:
            return "base", frozenset()
        group = self.group_of_dir.get(top)
        if group:
            return "group", frozenset([group])
        return "unmapped", frozenset([top])

    def is_leaf(self, rel):
        if rel in self.leaves:
            return True
        kind, groups = self.place(rel)
        return kind == "group" and len(groups) == 1 and next(iter(groups)) in self.all_leaves

    def starts(self):
        """The roots of the walk: the C root, every unit root and rows file, every split form, family code in core/."""
        out = [self.front_root] + sorted(self.unit_root) + self.rows + sorted(self.fam_core)
        front_dir = self.root / FRONT_SPLIT
        if front_dir.is_dir():
            out += [p.relative_to(self.root).as_posix() for p in sorted(front_dir.rglob("*.mojo"))]
        # the declared layers' modules are read whether or not a root reaches them by an import (a package
        # initializer is compiled with every module of its package and is no import of any file)
        out += sorted(self.inner) + sorted(self.service_of)
        seen = []
        for rel in out:
            if rel not in seen and (self.root / rel).is_file():
                seen.append(rel)
        return seen

    def split_closure(self, edges, start):
        """Every module the image rooted at `start` compiles in a split build: a single form is replaced by its split
        form (every image stages it), a generated single form with no split form in the tree is not followed."""
        seen = set()
        todo = [start]
        while todo:
            rel = todo.pop()
            if rel in seen:
                continue
            seen.add(rel)
            follow = rel
            if rel in self.exempt:
                follow = self.split_form.get(rel)
                if follow is None:
                    continue
                seen.add(follow)
            for nxt in edges.get(follow, ()):
                if nxt not in seen:
                    todo.append(nxt)
        return seen

    def check_serves(self, edges):
        """The listed root_serves modules (2. above) against the edges: imported by their root, and in no other
        image's split-view closure. A failing one is reported (map) and taken out of root_serves, so its edge is judged
        as any other (rule b)."""
        if not self.serves_listed:
            return []
        out = []
        # serial on purpose: each closure is an in-memory set walk over the already walked edges (milliseconds for the
        # ~40 images); shipping the edge map to worker processes would cost more than the walks
        others = sorted(set(self.unit_root) | {self.front_root})
        closures = {r: self.split_closure(edges, r) for r in others if r in edges}
        for rel, (unit_root, unit, group) in sorted(self.serves_listed.items()):
            also = [r for r in others if r != unit_root and rel in closures.get(r, ())]
            if rel not in edges.get(unit_root, ()):
                out.append(("map", rel, "(root_serves of %s for unit %s: not imported by %s; delete the row)"
                            % (group, unit, unit_root)))
            elif also:
                out.append(("map", rel, "(root_serves of %s for unit %s: also compiled by %s, so not this unit's "
                            "code; delete the row, the edge is rule b)" % (group, unit, ",".join(also))))
            else:
                continue
            self.root_serves.get(unit_root, set()).discard(rel)
            self.served_by.pop(rel, None)
        return out

    def view(self, edges, rel):
        """The imports of `rel` as a split build compiles it: its split form's when a split form replaces it (none
        for a generated single form with no split form in the tree). Nodes keep the single form's path."""
        if rel in self.exempt:
            form = self.split_form.get(rel)
            return edges.get(form, ()) if form else ()
        return edges.get(rel, ())

    def view_path(self, edges, start, target):
        """A shortest import chain [start, ..., target] in the split view; [] when `start` does not reach it."""
        parent = {start: None}
        queue = collections.deque([start])
        while queue:
            rel = queue.popleft()
            if rel == target:
                out = []
                while rel is not None:
                    out.append(rel)
                    rel = parent[rel]
                return out[::-1]
            for nxt in self.view(edges, rel):
                if nxt not in parent:
                    parent[nxt] = rel
                    queue.append(nxt)
        return []

    def view_closure(self, edges, start):
        """Every module `start` reaches in the split view (itself included)."""
        seen = {start}
        todo = [start]
        while todo:
            for nxt in self.view(edges, todo.pop()):
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        return seen

    def units_compiling(self, edges):
        """{module: the number of unit roots whose split-view closure holds it}, and the number of unit roots read.
        One in-memory walk per unit root (milliseconds each): serial, as `check_serves`."""
        roots = [r for r in sorted(self.unit_root) if r in edges]
        count = collections.Counter()
        for r in roots:
            count.update(self.view_closure(edges, r))
        return count, len(roots)

    def judge_layers(self, edges):
        """Rules inner and service (module note THE THREE LAYERS)."""
        out = set()
        inner = set(self.inner)
        for src in sorted(inner):
            for dst in self.view(edges, src):
                if dst not in inner:
                    out.add(("inner", src, dst))
        if self.inner_declared:
            count, roots = self.units_compiling(edges)
            first = min((r for r in self.unit_root if r in edges), default=None)
            for rel in sorted(count):
                # the measure needs two units to mean anything; a unit root, a family's module still in core/ (rule
                # c names it) and the modules outside the floor directories (rule b's) are not the floor's layers
                if (roots < 2 or count[rel] < roots or rel in inner or rel in self.unit_root or rel in self.fam_core
                        or top_of(rel) not in self.floor_dirs):
                    continue
                chain = self.view_path(edges, first, rel)
                out.add(("inner", rel, "(compiled into every unit and not in inner_core: give it a row with its "
                         "reason in %s, or cut the import that brings it; e.g. %s)" % (DATA, " > ".join(chain))))
        for svc in self.services:
            if svc["closed"]:
                allowed = inner | svc["allowed"]
                for src in sorted(svc["modules"]):
                    for dst in self.view(edges, src):
                        # a family or stack module is rule a's or b's line, not a second one here
                        if dst not in allowed and self.place(dst)[0] not in ("group", "unmapped"):
                            out.add(("service", src, dst))
            for target, reason in svc["never"]:
                chains = [self.view_path(edges, src, target) for src in sorted(svc["modules"]) if src != target]
                chains = [c for c in chains if c]
                if chains:
                    chain = min(chains, key=len)  # one line per (service, module it never compiles): the shortest
                    out.add(("service", chain[0], "(service %s never compiles %s: %s; chain %s)"
                             % (svc["name"], target, reason, " > ".join(chain))))
        return out

    def layer_of(self, rel):
        """The layer of a module, in words: inner, service:<name>, family:<group>, split-form, shared (the undeclared
        rest of the floor and the base directories)."""
        if rel in self.inner:
            return "inner"
        if rel in self.service_of:
            return "service:" + self.service_of[rel]
        kind, groups = self.place(rel)
        if kind == "group":
            return "family:" + ",".join(sorted(groups))
        if kind == "front":
            return "split-form"
        return "shared"

    def judge(self, edges):
        """The violations of every edge and of the data: sorted (rule, subject, object) triples."""
        found = set(self.problems) | set(self.check_serves(edges)) | self.judge_layers(edges)
        unmapped = {}
        for src in sorted(edges):
            ks, gs = self.place(src)
            if ks == "unmapped":
                unmapped.setdefault(next(iter(gs)), src)
                continue
            for dst in edges[src]:
                kd, gd = self.place(dst)
                if kd == "unmapped":
                    unmapped.setdefault(next(iter(gd)), dst)
                    continue
                if kd != "group" or ks == "exempt":
                    continue  # the floor, the base and the single forms are importable by anyone
                if ks in ("floor", "base"):
                    found.add(("a", src, dst))
                elif ks == "front":
                    found.add(("d", src, dst))
                elif gs & gd:
                    if self.is_leaf(src) and not self.is_leaf(dst):
                        found.add(("leaf", src, dst))
                elif src in self.root_serves and dst in self.root_serves[src]:
                    continue  # the unit root's own answer tables (root_serves): not rule b
                else:
                    if dst in self.served_by:
                        found.add(("map", dst, "(root_serves module of %s imported outside its root, by %s)"
                                   % (self.served_by[dst], src)))
                    if not self.is_leaf(dst):
                        found.add(("b", src, dst))
        for top, example in unmapped.items():
            found.add(("map", top + "/", "(no family, stack, floor or base directory in %s; e.g. %s)" % (DATA, example)))
        for rel, (group, _reason) in self.fam_core.items():
            found.add(("c", rel, group))
        return sorted(found, key=lambda t: (RULES.index(t[0]), t[1], t[2]))


def _imports(job):
    """One file's imports, as paths relative to the checkout (a worker's unit)."""
    root, rel = job
    base = Path(root)
    return rel, sorted({p.relative_to(base).as_posix() for p in fanout.imports_of(base, base / rel)})


def walk(root, starts, workers):
    """{module: [imported modules]} over everything `starts` reaches, breadth first, each level across `workers`."""
    edges = {}
    seen = set(starts)
    frontier = list(starts)
    pool = None
    try:
        while frontier:
            jobs = [(str(root), rel) for rel in frontier]
            if workers > 1 and len(jobs) >= SERIAL_BELOW:
                if pool is None:
                    pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
                results = list(pool.map(_imports, jobs, chunksize=max(1, len(jobs) // (workers * 4))))
            else:
                results = [_imports(job) for job in jobs]
            frontier = []
            for rel, found in results:
                edges[rel] = found
                for nxt in found:
                    if nxt not in seen:
                        seen.add(nxt)
                        frontier.append(nxt)
    finally:
        if pool is not None:
            pool.shutdown()
    return edges


#: THE ERROR WORDS (module note): the internal words an error text may not hold
WORDS_RE = re.compile(r"\bDEVIATIONS?\b|IDENTITY_PATHS|\b[Ll]anes?\b|RUN OWED|\bTODO\b|\b[Aa]udit|"
                      r"\b20\d\d-\d\d-\d\d\b|\brung \d")
_LANE_RE = re.compile(r"^[Ll]anes?$")
#: a source file name (THE ERROR WORDS): a name with one of the source extensions, alone or at the end of a path
FILE_RE = re.compile(r"(?<![\w./-])[\w./-]*\w\.(?:mojo|py|pyx|cu|cuh|cpp|hpp|h|rs|tsv|md)\b")
#: a path with a slash: refused when it names a file or directory of the checkout (`_path_hits`)
_PATH_RE = re.compile(r"(?<![\w./-])[A-Za-z_][\w.-]*(?:/[\w.-]+)+/?")
#: the schema keys whose strings a user reads as a refusal (a key ending in text / texts, or refused / refusal)
_TEXT_KEY_RE = re.compile(r"(?:^|_)texts?$|^refus(?:ed|al)$")
SCHEMA_DIR = "src/core/schema"
WORDS_CHUNK = 64  # files per worker task: thousands of small files, so the pool's per-task cost stays small


_MAIN_RE = re.compile(r"^def main\(", re.M)


def words_scanned(rel):
    """Whether the file `rel` (relative to the checkout) is scanned: one under a checks/ or tests/ directory is a
    check or test program and is not (a program elsewhere is skipped by its `def main(`: `_words_of`)."""
    return "/checks/" not in "/" + rel and "/tests/" not in "/" + rel


def lane_word_allowed(rel):
    """Verify's own files and schemas, whose interface names its unit a lane (verify is protected)."""
    return "verify" in rel or rel.endswith("/multi_gpu_evidence.mojo")


def error_literals(text):
    """[(line, literal)] of every string literal inside an `Error(` call of Mojo source `text`: a call opened by
    `Error(` not preceded by a name character or a dot, closed by its matching parenthesis. Comments are skipped; a
    string outside such a call (a docstring, a `comptime assert` text) is not returned. One pass over the text."""
    found = []
    depth = 0
    calls = []  # the parenthesis depths at which an Error( call is open
    line = 1
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            i += 1
            continue
        if c == "#":
            k = text.find("\n", i)
            i = n if k < 0 else k
            continue
        if c == '"' or c == "'":
            q = text[i:i + 3] if text[i:i + 3] in ('"""', "'''") else c
            k = i + len(q)
            while k < n and not text.startswith(q, k):
                if text[k] == "\\":
                    k += 1
                elif len(q) == 1 and text[k] == "\n":
                    break
                k += 1
            body = text[i + len(q):k]
            if calls:
                found.append((line, body))
            line += body.count("\n")
            i = k + len(q) if k < n and text.startswith(q, k) else k
            continue
        if c == "(":
            depth += 1
            if i >= 5 and text[i - 5:i] == "Error" and (i == 5 or not (text[i - 6].isalnum() or text[i - 6] in "_.")):
                calls.append(depth)
        elif c == ")":
            if calls and calls[-1] == depth:
                calls.pop()
            depth -= 1
        i += 1
    return found


def schema_texts(obj, inside=False, out=None):
    """Every string of a parsed schema that sits under a refusal-text key (`_TEXT_KEY_RE`), in document order."""
    if out is None:
        out = []
    if isinstance(obj, str):
        if inside:
            out.append(obj)
    elif isinstance(obj, dict):
        for key, value in obj.items():
            schema_texts(value, inside or bool(_TEXT_KEY_RE.search(key)), out)
    elif isinstance(obj, list):
        for value in obj:
            schema_texts(value, inside, out)
    return out


def _path_hits(text, root):
    """The paths with a slash in `text` that name a file or directory of the checkout at `root` (or of its src/)."""
    hits = []
    for p in _PATH_RE.findall(text):
        rel = p.rstrip("/")
        if (root / rel).exists() or (root / SRC / rel).exists():
            hits.append(p)
    return hits


def _word_hits(text, lane_ok, root=None, files=True):
    """The internal words of one text, the lane word dropped where it is allowed; then, with `files`, its source file
    names, and, with the checkout's `root`, its paths to a file or directory of the checkout."""
    hits = [w for w in WORDS_RE.findall(text) if not (lane_ok and _LANE_RE.match(w))]
    if not files:
        return hits
    hits += FILE_RE.findall(text)
    if root is not None:
        hits += [p for p in _path_hits(text, root) if p not in hits]
    return hits


def _words_of(job):
    """One chunk of files: (rule, file:line, word and text) triples (a worker's unit)."""
    root, rels = job
    root = Path(root)
    found = []
    for rel in rels:
        path = root / rel
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lane_ok = lane_word_allowed(rel)
        # a verify schema's "text" values are its fixtures' data (a rank file's path), not refusals: file names pass
        files = not (lane_ok and rel.endswith(".json"))
        if rel.endswith(".mojo"):
            if _MAIN_RE.search(text):
                continue  # a program (a check, a gate, a trace writer): its words are read by its author
            items = error_literals(text)
        else:
            try:
                items = [(0, s) for s in schema_texts(json.loads(text))]
            except ValueError:
                continue  # a file that is not JSON is the schema generator's finding, not this one
        for line, literal in items:
            hits = _word_hits(literal, lane_ok, root, files)
            if hits:
                if line == 0:
                    at = text.find(hits[0])
                    line = text.count("\n", 0, at) + 1 if at >= 0 else 0
                snippet = " ".join(literal.split())[:100]
                found.append(("words", "%s:%d" % (rel, line), '%s in "%s"' % (hits[0], snippet)))
    return found


def error_words(root, workers=1):
    """The error-word violations of the checkout at `root` (module note), sorted by file and line. The files are
    split in chunks of WORDS_CHUNK across `workers` processes (serially for a single chunk)."""
    root = Path(root).resolve()
    rels = []
    src = root / SRC
    if src.is_dir():
        rels += sorted(p.relative_to(root).as_posix() for p in src.rglob("*.mojo"))
    schema = root / SCHEMA_DIR
    if schema.is_dir():
        rels += sorted(p.relative_to(root).as_posix() for p in schema.rglob("*.json"))
    rels = [rel for rel in rels if words_scanned(rel)]
    jobs = [(str(root), rels[k:k + WORDS_CHUNK]) for k in range(0, len(rels), WORDS_CHUNK)]
    if workers > 1 and len(jobs) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_words_of, jobs))
    else:
        parts = [_words_of(job) for job in jobs]
    found = [v for part in parts for v in part]

    def order(v):
        path, _, line = v[1].rpartition(":")
        return (path, int(line))

    return sorted(found, key=order)


def load(root, data_path=None, units_path=None, classes=()):
    root = Path(root).resolve()
    data = json.loads(Path(data_path or root / DATA).read_text())
    units = json.loads(Path(units_path or root / UNITS).read_text())
    return Layering(root / SRC, data, units, classes)


def check(root, data_path=None, units_path=None, classes=(), workers=1):
    """(violations, modules walked): the violations as sorted (rule, subject, object) triples."""
    lay = load(root, data_path, units_path, classes)
    edges = walk(lay.root, lay.starts(), workers)
    return lay.judge(edges), len(edges)


def line_of(v):
    return "LAYERING %s %s -> %s" % v


def chains_to(edges, starts):
    """{module: the module that first reached it} over the walked edges, breadth first from `starts` in their order
    (a root: None): the shortest import chain from a root of the walk to any module (`chain_of`). One pass."""
    parent = {}
    queue = collections.deque()
    for rel in starts:
        if rel in edges and rel not in parent:
            parent[rel] = None
            queue.append(rel)
    while queue:
        rel = queue.popleft()
        for nxt in edges.get(rel, ()):
            if nxt not in parent:
                parent[nxt] = rel
                queue.append(nxt)
    return parent


def chain_of(parent, rel):
    """[root, ..., rel] by `chains_to`'s parents ([rel] for a module no root reaches)."""
    out = [rel]
    while parent.get(out[-1]) is not None:
        out.append(parent[out[-1]])
    return out[::-1]


def chain_line(v, parent):
    """The `  chain:` line of an edge violation (root > ... > importer > imported), "" for any other violation."""
    if v[0] not in EDGE_RULES or v[2].startswith("("):
        return ""
    return "  chain: " + " > ".join(chain_of(parent, v[1]) + [v[2]])


def layers_table(lay, edges):
    """The floor's modules, one row each: module, layer (`Layering.layer_of`), the number of unit roots whose
    closure holds it, the unit roots read. Sorted by layer, then units (most first), then path."""
    count, roots = lay.units_compiling(edges)
    rows = []
    for rel in sorted(edges):
        if top_of(rel) in lay.floor_dirs or rel in lay.inner or rel in lay.service_of:
            rows.append((lay.layer_of(rel), -count.get(rel, 0), rel))
    out = ["module\tlayer\tunits\tunit_roots"]
    for layer, negative, rel in sorted(rows):
        out.append("%s\t%s\t%d\t%d" % (rel, layer, -negative, roots))
    return out


def counts_of(violations):
    out = {r: 0 for r in RULES}
    for v in violations:
        out[v[0]] += 1
    return out


def report(violations, lay, modules):
    """The counts per rule, then per rule the groups that carry them (for the sub-lanes' RESULTs)."""
    counts = counts_of(violations)
    lines = ["check_layering report: %s (%d modules walked)" % (" ".join("%s=%d" % (r, counts[r]) for r in RULES),
                                                                modules)]

    def group(rel):
        kind, groups = lay.place(rel)
        return ",".join(sorted(groups)) if groups else kind

    keys = {
        "a": lambda v: "floor -> " + group(v[2]),
        "b": lambda v: group(v[1]) + " -> " + group(v[2]),
        "c": lambda v: v[2],
        "d": lambda v: v[1] + " -> " + group(v[2]),
        "leaf": lambda v: v[1],
        "inner": lambda v: v[1],
        "service": lambda v: lay.service_of.get(v[1], v[1]),
        "map": lambda v: v[1],
        "words": lambda v: v[1].rpartition(":")[0],
    }
    if lay.inner_declared:
        lines.append("  inner core: %d modules declared; %d declared services over %d modules"
                     % (len(lay.inner), len(lay.services), len(lay.service_of)))
    for rule in RULES:
        per = {}
        for v in violations:
            if v[0] == rule:
                k = keys[rule](v)
                per[k] = per.get(k, 0) + 1
        for k, n in sorted(per.items(), key=lambda kv: (-kv[1], kv[0]))[:40]:
            lines.append("  %-4s %5d  %s" % (rule, n, k))
    return lines


def write_classes(root, tsv, data_path=None):
    """Replace layering.json's family_in_core with the TSV's FAMILY / STACK rows whose module is still in the floor
    (plus the data's own rows the TSV does not name and that still exist). family_in_core is the data's last key: the
    rest of the file is kept as written."""
    root = Path(root).resolve()
    path = Path(data_path or root / DATA)
    text = path.read_text()
    data = json.loads(text)
    floor = set(data.get("floor_dirs", ["core", "capi"]))
    group_of = {}
    for row in data.get("stacks", []):
        for d in stack_dirs(row):
            group_of[d] = row["dir"]
    for row in data.get("families", []):
        group_of[row["family"]] = row["family"]
        for d in row.get("dirs", []):
            group_of[d] = row["family"]
    rows = {}
    for row in data.get("family_in_core", []):
        rel = module_path(row["module"])
        if (root / SRC / rel).is_file() and top_of(rel) in floor:
            rows[rel] = {"module": rel, "family": row.get("family", ""), "reason": row.get("reason", "")}
    for row in read_classes(tsv):
        rel = row["module"]
        if (root / SRC / rel).is_file() and top_of(rel) in floor:
            rows[rel] = {"module": rel, "family": group_of.get(row["dir"], row["dir"]), "reason": row["reason"]}
    block = '"family_in_core": [\n' + ",\n".join("  " + json.dumps(rows[k]) for k in sorted(rows)) + "\n ]\n}\n"
    at = text.rfind('"family_in_core"')
    new = text[:at] + block if at >= 0 else ""
    try:
        kept = json.loads(new)
        if kept.pop("family_in_core", None) is None or kept != {k: v for k, v in data.items() if k != "family_in_core"}:
            raise ValueError("family_in_core is not the last key")
    except ValueError:
        data["family_in_core"] = [rows[k] for k in sorted(rows)]
        new = json.dumps(data, indent=1) + "\n"
    path.write_text(new)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(REPO), help="the checkout (default: this file's)")
    ap.add_argument("--data", default="", help="the layering data (default <root>/%s)" % DATA)
    ap.add_argument("--units", default="", help="the unit map (default <root>/%s)" % UNITS)
    ap.add_argument("--report", action="store_true", help="print the counts per rule and group; exit 0")
    ap.add_argument("--classes", default="", help="a classification TSV whose FAMILY / STACK rows join this run")
    ap.add_argument("--write-classes", default="", help="write a classification TSV's rows into the data and stop")
    ap.add_argument("--workers", type=int, default=0, help="0: the cores this process may use")
    ap.add_argument("--layers", default="", help="also write every floor module's layer and unit count (TSV)")
    args = ap.parse_args(argv)
    if args.write_classes:
        n = write_classes(args.root, args.write_classes, args.data or None)
        print("check_layering: family_in_core now holds %d rows" % n)
        return 0
    workers = args.workers or fanout.cores_allowed()
    classes = read_classes(args.classes) if args.classes else ()
    lay = load(args.root, args.data or None, args.units or None, classes)
    edges = walk(lay.root, lay.starts(), workers)
    violations = lay.judge(edges) + error_words(args.root, workers)
    if args.layers:
        Path(args.layers).write_text("\n".join(layers_table(lay, edges)) + "\n")
    if args.report:
        print("\n".join(report(violations, lay, len(edges))))
        return 0
    parent = chains_to(edges, lay.starts())
    for v in violations:
        print(line_of(v))
        chain = chain_line(v, parent)
        if chain:
            print(chain)
    counts = counts_of(violations)
    print("check_layering: %d violations (%s) over %d modules"
          % (len(violations), " ".join("%s=%d" % (r, counts[r]) for r in RULES), len(edges)))
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
