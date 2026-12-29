#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE SPLIT LIBRARY'S SEAM TABLE: every (seam id, unit) cell the front can address is answered (lane split-wiring,
2026-12-09).

Why. The first smoke of the split C library (757f2efd87: 879 parts) refused 346 parts because a unit was asked a seam
it has no answer for: round 3 moved NaiveBayes / Discriminant / Gp from the kernel unit to the prob unit and their
admission and model file bodies stayed behind ("seam 62 is not in the prob unit"), and the front asked units that hold
no model file body for one ("the stats unit has no seam 60"). Nothing compiled refuses such a map: a unit's
`SPLIT_OP_SEAM` answer is a run-time compare chain. This check derives the table from the sources and fails on an
empty cell.

What it reads (stdlib only, nothing compiled, nothing imported from the tree):
  - the seam ids: `comptime SEAM_<NAME> = <id>` of core/seam_ids*.mojo, core/split_unit.mojo, core/split_verify.mojo
    (two names in use with one id are a problem; a SEAM_ count that is no seam is not compared);
  - the unit map tools/ops/capi_units.json: each unit's root, families and hook_modules, and its "opt_in" (the split
    form of the seam it names calls that unit: tools/ops/opt_in_units.py);
  - every split form under capi/split/front/: each `split_unit_seam(<unit>, <seam>, ...)` call, its unit resolved as
    `SPLIT_UNIT_<U>`, `split_unit_of_family(MEMBER_FAMILY_<F>)` (the unit holding F), a parameter given by the file's
    own callers (`_finish(MEMBER_FAMILY_GP, SEAM_FINISH_GP, ...)`, `_metric(SEAM_SCORE_ACCURACY, ...)`), or BY FAMILY (a
    family known only at run time: `split_unit_of_family(family)`);
  - BY FAMILY: the families the split form asks a unit for are those its gate lets through: the family map
    core/seam_family_map.mojo (`seam_admit_module` / `seam_archive_body`) and the ADMIT_AT_* / ARCHIVE_AT_* names in the
    split function (only *_AT_NONE: every module but NONE). The single form of the same file (the overlay target) must
    dispatch exactly those modules in the function of the same name, and the unit holding each of their families must
    answer the seam through the `*_answer` of the very module the single form calls (the same family code; a gate that
    differs from the single form, or an answer from another module, is a problem). A by-family call with no gate is
    taken to reach every family of every unit. A word of the map names one module of ONE unit: a word whose families two
    units hold is a problem (lane w1083);
  - SEAM_SCHEMA_HOOK: every unit with hook_modules (the generated hook dispatch asks it);
  - each unit root: the seam names it compares (`seam == SEAM_X`, `!= SEAM_X`, a `>= SEAM_A ... <= SEAM_B` range) and,
    for every `*_answer(` it calls (resolved through its own imports; the generated verify / hook answers excepted), the
    seam names that function compares, and so on through the `*_answer` functions those call (comments and string
    literals are not code). Nothing is skipped silently: a seam call, a gate or an answer this reader cannot resolve is
    a problem.

PARALLEL PLAN (AGENTS.md hard rules): the units' roots and their answer modules, and the front's files, are
independent reads: they are parsed across the cores this process may use (tools/ops/capi_fanout_check.py
`cores_allowed`), one file set per task; the table is then one pass over dictionaries. A tree of a few dozen files is
parsed in this process (SERIAL_BELOW), where starting workers costs more than the reading.

Usage (in the checkout):
  python3 tools/ops/check_split_seams.py                 problems, then one summary line; exit 1 if any
  python3 tools/ops/check_split_seams.py --table PATH    also write the (seam id x unit) table as Markdown
"""
import argparse
import concurrent.futures
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:  # (audit w622a: tools/ops/member_leaves.py, its sibling)
    sys.path.append(str(HERE))
import member_leaves as _LEAVES  # noqa: E402  (the one reader of the family leaves)
import opt_in_units as _OPT_IN  # noqa: E402  (the one reader of the map's "opt_in" entries)

UNITS = "tools/ops/capi_units.json"
#: the Mojo import root under the checkout (2026-12-09, the move under src/): every module path below and in the unit
#: map is relative to it; the map itself stays at <checkout>/tools/ops
SRC = "src"
FAMILIES = "core/member_families.mojo"
FAMILY_MAP = "core/seam_family_map.mojo"
FRONT_SPLIT = "capi/split/front"
ID_FILES = ("core/seam_ids*.mojo", "core/split_unit.mojo", "core/split_verify.mojo")
SCHEMA_HOOK = "SEAM_SCHEMA_HOOK"
SERIAL_BELOW = 16  # fewer files than this are parsed in this process

SEAM_ID = re.compile(r"^comptime (SEAM_\w+)\s*(?::\s*\w+\s*)?=\s*(\d+)\b", re.M)
TOP_DEF = re.compile(r"^def (\w+)\s*(?:\[[^\]]*\])?\s*\(", re.M)
TOP_END = re.compile(r"^(?:def |struct |comptime |@|#: |[A-Za-z_])", re.M)
IMPORT = re.compile(r"^[ \t]*from ([\w.]+) import (\([^)]*\)|[^\n]+)", re.M)
ANSWER_CALL = re.compile(r"\b(\w+_answer)\(")
GENERATED_ANSWERS = re.compile(r"^(verify_\w+_answer|split_hooks_answer)$")
COMPARE = re.compile(r"(==|!=|>=|<=)")
SEAM_NAME = re.compile(r"\bSEAM_\w+")
AT_NAME = re.compile(r"\b(ADMIT_AT|ARCHIVE_AT)_\w+")
MAP_FN = {"ADMIT_AT": "seam_admit_module", "ARCHIVE_AT": "seam_archive_body"}


def cores_allowed():
    """The cores this process may use (tools/ops/capi_fanout_check.py's rule: the affinity, else the count)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


# ---- reading Mojo text (no compile: the shapes the split forms and roots are written in)


def functions(text):
    """{name: (body text, parameter names, the body's first line)} of the top-level functions of a module."""
    out = {}
    starts = list(TOP_DEF.finditer(text))
    for i, m in enumerate(starts):
        # the signature: up to the paren that closes the one after the name
        depth, at = 0, m.end() - 1
        while at < len(text):
            ch = text[at]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            at += 1
        params = []
        for part in split_args(text[m.end():at]):
            found = re.match(r"\s*(?:mut |var |owned |deinit |ref )?\s*(\w+)\s*:", part)
            if found:
                params.append(found.group(1))
        nl = text.find("\n", at)
        body_start = len(text) if nl < 0 else nl + 1
        end = len(text)
        if i + 1 < len(starts):
            end = starts[i + 1].start()
        nxt = TOP_END.search(text, body_start, end)
        if nxt:
            end = nxt.start()
        out[m.group(1)] = (text[body_start:end], params, text.count("\n", 0, body_start) + 1)
    return out


def split_args(text):
    """The top-level comma-separated parts of an argument list (parentheses and brackets balanced)."""
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur))
    return [p.strip() for p in parts]


def calls(text, name):
    """[(argument list, line)] of every call `name(` in `text` (a definition `def name(` excepted)."""
    out = []
    for m in re.finditer(r"(?<![\w.])%s\(" % re.escape(name), text):
        if re.search(r"def\s+$", text[max(0, m.start() - 8):m.start()]):
            continue
        depth, at = 1, m.end()
        while at < len(text) and depth:
            if text[at] == "(":
                depth += 1
            elif text[at] == ")":
                depth -= 1
            at += 1
        out.append((split_args(text[m.end():at - 1]), text.count("\n", 0, m.start()) + 1))
    return out


def imports(text):
    """{imported name: dotted module} of a module's `from X import ...` lines, at any indentation."""
    out = {}
    for module, names in IMPORT.findall(no_comments(text)):
        for name in names.strip("()").replace("\n", " ").split(","):
            name = name.split("#")[0].strip()
            if name:
                out[name.split(" as ")[-1].strip()] = module
    return out


STRING = re.compile(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'')


def code_only(text):
    """`text` with every string literal blanked (its newlines kept, so line numbers hold): a docstring or a refusal
    text that quotes `seam == SEAM_X` is not an answer (audit of lane split-wiring, 2026-12-09)."""
    return STRING.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def no_comments(text):
    """`code_only(text)` with every `#` comment cut (line numbers kept)."""
    return re.sub(r"#[^\n]*", "", code_only(text))


def compared_seams(text):
    """The seam names a body answers: those on a comparison line, a `>= SEAM_A ... <= SEAM_B` line as a range
    (comments and string literals are not code)."""
    names, ranges = set(), []
    for line in code_only(text).split("\n"):
        code = line.split("#")[0]
        if not COMPARE.search(code):
            continue
        found = SEAM_NAME.findall(code)
        low = re.search(r">=\s*(SEAM_\w+)", code)
        high = re.search(r"<=\s*(SEAM_\w+)", code)
        if low and high:
            ranges.append((low.group(1), high.group(1)))
        names.update(found)
    return names, ranges


def module_file(root, dotted):
    return root / (dotted.replace(".", "/") + ".mojo")


# ---- the per-file tasks (run across the cores)


def read_unit(args):
    """One unit's answers: {seam name: [module that answers it]}, the ranges, and problems."""
    root, unit, rel = args
    root = Path(root)  # the import root (check passes it)
    path = root / rel
    if not path.is_file():
        return unit, {}, [], ["unit %s: root %s does not exist" % (unit, rel)]
    text = code_only(path.read_text())  # string literals blanked: a docstring line at column 0 ends no function
    answered, problems = {}, []
    names, ranges = compared_seams(text)
    for name in names:
        answered.setdefault(name, []).append(rel)
    # the `*_answer` functions the root calls, and those THEY call (an answer that hands the seam on to a helper module's
    # answer), each resolved through the importing module's own imports; at most 256, each function read once
    todo = [(fn, rel, text, None) for fn in sorted(set(ANSWER_CALL.findall(no_comments(text))))]
    seen = set()
    while todo:
        fn, importer, importer_text, origin = todo.pop(0)
        if GENERATED_ANSWERS.match(fn) or (fn, importer) in seen:
            continue
        seen.add((fn, importer))
        if len(seen) > 256:
            problems.append("unit %s: more than 256 answer functions reached from %s (a cycle?)" % (unit, rel))
            break
        if fn in functions(importer_text):
            if importer == rel:
                continue  # the root's own helpers: the whole root text is read above
            target_text, target_rel = importer_text, importer  # a helper of the answer module itself
        else:
            dotted = imports(importer_text).get(fn)
            if not dotted:
                problems.append("unit %s: %s calls %s, which it does not import" % (unit, importer, fn))
                continue
            target = module_file(root, dotted)
            if not target.is_file():
                problems.append("unit %s: %s imports %s from %s, which does not exist" % (unit, importer, fn, dotted))
                continue
            target_text, target_rel = code_only(target.read_text()), str(target.relative_to(root))
        body = functions(target_text).get(fn)
        if body is None:
            problems.append("unit %s: %s defines no %s" % (unit, target_rel, fn))
            continue
        # `origin`: the module whose answer the root called; a seam handed on is answered by both (the single form
        # names the first)
        origin = origin or target_rel
        more, more_ranges = compared_seams(body[0])
        for name in more:
            answered.setdefault(name, []).append(target_rel)
            if origin != target_rel:
                answered[name].append(origin)
        ranges += more_ranges
        for inner in sorted(set(ANSWER_CALL.findall(no_comments(body[0])))):
            if inner != fn:
                todo.append((inner, target_rel, target_text, origin))
    return unit, answered, ranges, problems


def read_front(args):
    """One split form's seam calls: [(function, line, unit expression, seam expression, env, gate tokens)], and a
    problem when a call sits outside every top-level function (this reader would not see it)."""
    root, rel = args
    # code only: a docstring or comment that names `split_unit_seam(` is no call (string literals blanked, comments cut;
    # line numbers kept)
    text = no_comments((Path(root) / rel).read_text())
    fns = functions(text)
    out, problems = [], []
    seen = sum(len(calls(body, "split_unit_seam")) for body, _p, _f in fns.values())
    if seen != len(calls(text, "split_unit_seam")):
        return rel, out, ["%s: %d split_unit_seam calls, %d inside top-level functions (move them into one)"
                          % (rel, len(calls(text, "split_unit_seam")), seen)]
    for name, (body, params, first) in fns.items():
        for argv, line in calls(body, "split_unit_seam"):
            if len(argv) < 2:
                # never skipped silently (audit of lane split-wiring): a call this reader cannot read is a problem
                problems.append("%s:%d (%s): a split_unit_seam call whose unit and seam cannot be read: %r"
                                % (rel, first + line - 1, name, argv))
                continue
            gate = sorted(set(t.group(0) for t in AT_NAME.finditer(body)))
            unit_expr, seam_expr = argv[0], argv[1]
            local = re.search(r"var %s\s*=\s*([^\n]+)" % re.escape(unit_expr), body) if re.match(r"^\w+$", unit_expr) else None
            if local:
                unit_expr = local.group(1).strip()
            needs = [p for p in params if re.search(r"\b%s\b" % re.escape(p), unit_expr + " " + seam_expr)]
            needs = [p for p in needs if not re.search(r"\b(?:split|schema)_unit_of_family\(\s*%s\s*\)" % re.escape(p),
                                                       unit_expr)
                     or calls(text, name)]
            if needs:
                sites = calls(text, name)
                for site_args, _site_line in sites:
                    env = {p: site_args[i] for i, p in enumerate(params) if i < len(site_args)}
                    out.append((name, first + line - 1, unit_expr, seam_expr, env, gate))
                if sites:
                    continue
            out.append((name, first + line - 1, unit_expr, seam_expr, {}, gate))
    return rel, out, problems


def pool_map(fn, items):
    """`fn` over `items`, across the cores when there are enough of them (module note, PARALLEL PLAN)."""
    if len(items) < SERIAL_BELOW:
        return [fn(i) for i in items]
    workers = max(1, min(cores_allowed(), len(items)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items, chunksize=max(1, len(items) // (workers * 4))))


# ---- the table


def seam_ids(root):
    ids, problems = {}, []
    for pattern in ID_FILES:
        for path in sorted(root.glob(pattern)):
            for name, value in SEAM_ID.findall(path.read_text()):
                if name in ids and ids[name] != int(value):
                    problems.append("seam %s has two ids: %d and %s" % (name, ids[name], value))
                ids[name] = int(value)
    return ids, problems


def shared_ids(ids, used):
    """'seam id N has two names' for every id that two SEAM_ names in use share (sent by a split form or compared by a
    unit): a unit answering one would answer a request for the other. A SEAM_ constant that is no seam (a count such as
    core/seam_ids_meta.mojo SEAM_RSF_ENTRIES = 3, which shares 3 with SEAM_SCVI_FILE_BYTES) is not compared."""
    by_id = {}
    for name, value in ids.items():
        if name in used:
            by_id.setdefault(value, []).append(name)
    return ["seam id %d has two names: %s" % (value, ", ".join(sorted(names)))
            for value, names in sorted(by_id.items()) if len(names) > 1]


def family_map(root):
    """{token: [family numbers]} of core/seam_family_map.mojo's two functions, and {name: number} of the families."""
    # lane w622-untangle-hubs: the record and its leaves (core/member_family_<name>.mojo), the record first; audit
    # w622a: through the one reader (tools/ops/member_leaves.py), which refuses a number given two names
    numbers = _LEAVES.family_numbers(root / FAMILIES)
    path = root / FAMILY_MAP
    out = {}
    if not path.is_file():
        return out, numbers
    fns = functions(no_comments(path.read_text()))
    for fn in MAP_FN.values():
        body = fns.get(fn, ("", [], 0))[0]
        for cond, token in re.findall(r"^\s*if (.*?):\s*\n\s*return (\w+)\s*$", body, re.S | re.M):
            out.setdefault(token, []).extend(numbers[f] for f in re.findall(r"MEMBER_FAMILY_(\w+)", cond) if f in numbers)
        tail = re.findall(r"^    return (\w+_AT_NONE)\s*$", body, re.M)
        for token in tail:
            out.setdefault(token, [])
    return out, numbers


def single_dispatch(root, single_rel, fn):
    """{token: module path} of the single form's `fn`: each `(el)if <x> == <TOKEN>:` line and the call under it."""
    path = root / single_rel
    if not path.is_file():
        return None
    text = no_comments(path.read_text())
    body = functions(text).get(fn)
    if body is None:
        return None
    imported = imports(text)
    out = {}
    for token, callee in re.findall(r"(?:if|elif)\s+\w+(?:\([^)]*\))?\s*==\s*((?:ADMIT|ARCHIVE)_AT_\w+):\s*\n\s*(?:return\s+)?(\w+)\(",
                                    body[0]):
        dotted = imported.get(callee)
        out[token] = str(module_file(root, dotted).relative_to(root)) if dotted else "?" + callee
    return out


def check(root=REPO):
    """(problems, cells): cells are dicts {seam, id, unit, via, where, answered_by, families}."""
    repo = Path(root)
    root = repo / SRC
    ids, problems = seam_ids(root)
    m = json.loads((repo / UNITS).read_text())
    units = m["units"]
    unit_of_family = {}
    for u in units:
        for f in u["families"]:
            unit_of_family[f] = u["unit"]
    overlay = {src: target for target, src in m["front"]["overlay"].items()}
    tokens, numbers = family_map(root)
    # lane w1083: one module a unit. A word of the family map whose families two units hold is one module compiled by both,
    # so an edit of one unit's family code rebuilds the other
    for token in sorted(tokens):
        holders = {}
        for f in tokens[token]:
            holders.setdefault(unit_of_family.get(f, "(no unit)"), []).append(f)
        if len(holders) > 1:
            problems.append("TWO UNITS: %s of %s names one module for families of %s: give each unit its own"
                            % (token, FAMILY_MAP, "; ".join("%s %s" % (u, holders[u]) for u in sorted(holders))))
    unit_results = pool_map(read_unit, [(str(root), u["unit"], u["root"]) for u in units])
    answers, ranges = {}, {}
    for unit, answered, rng, probs in unit_results:
        answers[unit] = answered
        ranges[unit] = rng
        problems += probs
    fronts = sorted(str(p.relative_to(root)) for p in (root / FRONT_SPLIT).rglob("*.mojo"))
    front_calls = pool_map(read_front, [(str(root), rel) for rel in fronts])

    def answered_by(unit, seam):
        found = list(answers.get(unit, {}).get(seam, []))
        if seam in ids:
            for low, high in ranges.get(unit, []):
                if low in ids and high in ids and ids[low] <= ids[seam] <= ids[high]:
                    found.append("range %s..%s" % (low, high))
        return found

    def resolve(expr, env, depth=0):
        expr = expr.strip()
        if depth < 4 and expr in env:
            return resolve(env[expr], env, depth + 1)
        return expr

    cells = []
    for rel, items, probs in front_calls:
        problems += probs
        for fn, line, unit_expr, seam_expr, env, gate in items:
            where = "%s:%d (%s)" % (rel, line, fn)
            seam = resolve(seam_expr, env)
            if not SEAM_NAME.fullmatch(seam):
                problems.append("%s: the seam %r is not a SEAM_ name (nor a parameter its callers give one)"
                                % (where, seam_expr))
                continue
            if seam not in ids:
                problems.append("%s: %s has no id in core/seam_ids*.mojo" % (where, seam))
            unit_expr = resolve(unit_expr, env)
            # lane w622-untangle-hubs: `schema_unit_of_family(family)` (capi/split/front/core/
            # member_schema_directory_source.mojo, the directory's owners' byte) is the same question by family as
            # core/split_unit_map_families.mojo `split_unit_of_family`, read from the index unit's directory
            fam = re.fullmatch(r"(?:split|schema)_unit_of_family\((.*)\)", unit_expr)
            fixed = re.fullmatch(r"SPLIT_UNIT_(\w+)", unit_expr)
            targets = []  # (unit, families, module the single form calls or None)
            via = ""
            if fixed:
                targets = [(fixed.group(1).lower(), [], None)]
                via = "fixed"
            elif fam and re.fullmatch(r"MEMBER_FAMILY_\w+", resolve(fam.group(1), env)):
                name = resolve(fam.group(1), env)[len("MEMBER_FAMILY_"):]
                number = numbers.get(name)
                if number not in unit_of_family:
                    problems.append("%s: family %s is in no unit of %s" % (where, name, UNITS))
                    continue
                targets = [(unit_of_family[number], [number], None)]
                via = "family %s" % name
            elif fam:
                via = "by family"
                kinds = sorted(set(t.split("_AT_")[0] + "_AT" for t in gate))
                single = None
                if rel in overlay:
                    single = single_dispatch(root, overlay[rel], fn)
                if kinds and single is None:
                    # a gate whose single form this reader cannot find is never taken on trust (audit of lane
                    # split-wiring): the overlay target and its function of the same name must exist
                    problems.append("%s: the gate names %s but the single form (%s) has no function %s whose "
                                    "dispatch this check can read" % (where, ", ".join(gate),
                                                                     overlay.get(rel, "no overlay row"), fn))
                if len(kinds) == 1:
                    lets = [t for t in gate if not t.endswith("_AT_NONE")]
                    if not lets:
                        lets = [t for t in tokens if t.startswith(kinds[0] + "_") and not t.endswith("_AT_NONE")]
                    if single is not None and sorted(single) != sorted(lets):
                        problems.append("%s: the split form lets %s through, the single form (%s) dispatches %s"
                                        % (where, ", ".join(sorted(lets)), overlay[rel], ", ".join(sorted(single))))
                    for token in sorted(lets):
                        module = single.get(token) if single else None
                        by_unit = {}
                        for f in tokens.get(token, []):
                            if f not in unit_of_family:
                                problems.append("%s: family %d (%s) is in no unit" % (where, f, token))
                                continue
                            by_unit.setdefault(unit_of_family[f], []).append(f)
                        for unit, fams in sorted(by_unit.items()):
                            targets.append((unit, fams, module))
                else:
                    if kinds:
                        problems.append("%s: the gate names two family maps (%s)" % (where, ", ".join(gate)))
                    for u in units:
                        if u["families"]:
                            targets.append((u["unit"], list(u["families"]), None))
            else:
                problems.append("%s: the unit %r is not SPLIT_UNIT_<U> nor split_unit_of_family(...)" % (where, unit_expr))
                continue
            for unit, fams, module in targets:
                by = answered_by(unit, seam)
                cell = {"seam": seam, "id": ids.get(seam, -1), "unit": unit, "via": via, "where": where,
                        "answered_by": by, "families": fams, "module": module}
                cells.append(cell)
                if not by:
                    problems.append("EMPTY CELL: %s (%s) asked of unit %s by %s%s: the unit's root answers no such seam"
                                    % (seam, ids.get(seam, "?"), unit, where,
                                       " for families %s" % fams if fams else ""))
                elif module and module not in by:
                    problems.append("WRONG BODY: %s asked of unit %s for families %s by %s is answered by %s; the single "
                                    "form calls %s" % (seam, unit, fams, where, ", ".join(by), module))
    for u in units:
        if u.get("hook_modules"):
            by = answered_by(u["unit"], SCHEMA_HOOK)
            cells.append({"seam": SCHEMA_HOOK, "id": ids.get(SCHEMA_HOOK, -1), "unit": u["unit"],
                          "via": "hook_modules", "where": "core/split_unit_hook.mojo split_unit_hook (generated dispatch)",
                          "answered_by": by, "families": [], "module": None})
            if not by:
                problems.append("EMPTY CELL: %s asked of unit %s (its hook_modules): the unit's root answers no such seam"
                                % (SCHEMA_HOOK, u["unit"]))
    # lane w955: an opt-in unit (tools/ops/opt_in_units.py) is entered through the seam it names: that seam's split form
    # calls it. A wrong name would leave the real edge in the reach, or cut one that no opt-in test stands for
    try:
        opt_in = _OPT_IN.entries(m)
    except _OPT_IN.OptInError as e:
        problems.append("%s: %s" % (UNITS, e))
        opt_in = []
    for unit, seam, _param, _value in opt_in:
        form = m["front"]["overlay"][seam]
        if not any(c["unit"] == unit and c["where"].startswith(form + ":") for c in cells):
            problems.append("OPT-IN: unit %s names the seam %s, whose split form %s never calls it" % (unit, seam, form))
    used = {c["seam"] for c in cells}
    for answered in answers.values():
        used.update(answered)
    problems += shared_ids(ids, used)
    return problems, cells


def table_text(cells, ids):
    """The (seam id x unit) table as Markdown: one row per cell, sorted by id then unit."""
    out = ["| id | seam | unit | how the front picks it | families | answered by | front call |",
           "|---:|---|---|---|---|---|---|"]
    seen = set()
    for c in sorted(cells, key=lambda c: (c["id"], c["seam"], c["unit"], c["where"])):
        key = (c["seam"], c["unit"], c["where"])
        if key in seen:
            continue
        seen.add(key)
        out.append("| %d | %s | %s | %s | %s | %s | %s |" % (
            c["id"], c["seam"], c["unit"], c["via"], ", ".join(str(f) for f in c["families"]) or "-",
            ", ".join(sorted(set(c["answered_by"]))) or "**EMPTY**", c["where"]))
    sent = {c["seam"] for c in cells}
    idle = sorted((v, n) for n, v in ids.items() if n not in sent)
    if idle:
        out += ["", "Ids no split form sends (answered front-side or unused): "
                + ", ".join("%d %s" % (v, n) for v, n in idle)]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", default="", help="write the (seam id x unit) table here (Markdown)")
    args = ap.parse_args(argv)
    problems, cells = check(REPO)
    if args.table:
        ids, _ = seam_ids(REPO / SRC)
        Path(args.table).write_text(table_text(cells, ids))
    for p in problems:
        print("SPLIT-SEAMS " + p)
    units = len({c["unit"] for c in cells})
    print("check_split_seams: %d cells over %d units, %d problems" % (len(cells), units, len(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
