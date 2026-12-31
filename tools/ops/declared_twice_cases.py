#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RUN THAT PROVES A FUNCTION'S "repeatable" DECLARATION (lane w1267, 2026-12-31; asked by lanes w1260a and w1263).

A schema row's "repeatable": true says that two calls with equal arguments answer equal words and do nothing else.
The planner makes two such calls of a program ONE (src/autograd/program_optimize.mojo `_merge_equal`), so a false
declaration is a wrong answer. The declarations were read at signature depth; this tool writes the cases of a RUN that
shows each one, and reads that run's log.

  --out DIR [--shards N] [--cases FILE]
        Reads the repository's case file (src/capi/tests/conformance.cases; --cases another copy) and the schema files
        (src/core/schema/functions/*.json through tools/ops/function_schema_file.py `expand`, so a file's "declares"
        and a template's rows are read as the generator reads them). For every function that declares "repeatable" and
        has a DEFAULT-SETTINGS CASE (the M records of lane "defaults", one a public function), writes one member case
        of lane "declared_twice":
            the default case's own calls (its function call last, named $twice_a, with the default case's own checks)
            the same call again              $twice_b: EVERY FIELD the same bits as $twice_a's
            another function's default call  (so something else ran between)
            the same call a third time       $twice_c: EVERY FIELD the same bits as $twice_a's
        The cases are M records in the case file's own normalized form, compared by the member-case word the C program
        already implements ({"of": "*", "same_as": "$k.*"}: docs/plans/CONFORMANCE_MEMBER_CASES.md), so NO C and no
        Mojo is written for the check: the C program's member part replays them (`capi_smoke_<lib> member` with
        MOJOLEARN_CASES naming a shard). N shards (DIR/declared_twice.<k>.cases) so that a box runs one a core; the
        cases' index is DIR/declared_twice.index.tsv. Prints `DECLARED_TWICE NO CASE <function>: <why>` for a declared
        function nothing can be shown for, and a summary line.

  --report LOG [LOG ...] --out DIR
        Reads the logs of those runs (the C program with CAPI_SMOKE_TRACE=1, stdout and stderr together) and prints one
        line a declared function: OK, DIFFERS (the second or the third call's answer is not the first one's bits),
        ERROR (a call was refused or a check of the default case failed), NOT RUN (its case is of another column, or
        its shard's log is missing), and the NO CASE lines again; then the counts. Exit status 1 unless every declared
        function is OK.

It runs nothing of the library. Standard library only. Serial by nature: one pass over the case file's records (a few
thousand small ones), a second or two; the RUN is what is split across the cores (the shards)."""
import argparse
import copy
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FUNCTIONS = ROOT / "src" / "core" / "schema" / "functions"
sys.path.insert(0, str(HERE))

import conformance_cases as cc  # noqa: E402  (the case file's reader and token writer)
import function_schema_file as fsf  # noqa: E402  (a schema file with its "declares" and template written out)

LANE = "declared_twice"
FIRST, AGAIN, THIRD = "$twice_a", "$twice_b", "$twice_c"
TRACE_RE = re.compile(r"capi_smoke: member case declared_twice\.(\S+)")
FAIL_RE = re.compile(r"capi_smoke: FAIL member case declared_twice\.(\S+?) (?:\(the make\)|call (\d+) \([^)]*\)): (.*)")


def declared(key):
    """The full names (module.name) of the functions whose schema row holds `key` ("repeatable" / "elementwise"), and
    what was wrong with a file (a list of words)."""
    names = set()
    wrong = []
    for path in sorted(FUNCTIONS.glob("*.json")):
        found = []
        doc = fsf.expand(json.loads(path.read_text(encoding="utf-8")), found)
        if found:
            wrong.append("%s: %s" % (path.name, "; ".join(found)))
        module = doc.get("module") if isinstance(doc, dict) else None
        if not module:
            continue
        for f in doc.get("functions") or []:
            if isinstance(f, dict) and f.get(key) and isinstance(f.get("name"), str):
                names.add("%s.%s" % (module, f["name"]))
    return names, wrong


def default_cases(cases):
    """By function name: its default-settings record (lane "defaults": the record whose last call is the function's)."""
    found = {}
    for record in cases["M"]:
        if not isinstance(record, dict) or record.get("lane") != "defaults":
            continue
        calls = record.get("calls") or []
        if calls and isinstance(calls[-1], dict) and calls[-1].get("op") == "function":
            found.setdefault(calls[-1].get("name"), record)
    return found


def unusable(record):
    """Why a default record cannot show two equal answers ("" when it can)."""
    last = record["calls"][-1]
    if record.get("refusal") or last.get("refusal"):
        return "its default call is refused (it answers nothing to compare)"
    if last.get("states"):
        return "STATE: its answer is a state, which no two calls share (the row may not declare repeatable)"
    return ""


def alone(record):
    """Whether a default record is ONE call that names nothing made before it (the call that runs between)."""
    calls = record["calls"]
    if len(calls) != 1 or record.get("estimator") is not None or record.get("files") or unusable(record):
        return False
    call = calls[0]
    if call.get("on") or any(v.get("ref") for v in call.get("values") or [] if isinstance(v, dict)):
        return False
    return not any(a.get("ref") for a in call.get("arrays") or [] if isinstance(a, dict))


def every_field(name):
    """The normalized check: every field of this call's answer the same bits as the field of the same name of `name`'s."""
    return {"of": cc.EVERY_FIELD, "column": "any", "tolerance": 0.0, "rtol": 0.0, "abs": False,
            "same_as": name + "." + cc.EVERY_FIELD}


def twice(function, record, between):
    """The declared_twice record of `function` from its default record and the call that runs between."""
    out = copy.deepcopy(record)
    calls = out["calls"]
    first = calls[-1]
    name = first.get("as") or FIRST
    first["as"] = name
    again = copy.deepcopy(first)
    again["as"] = AGAIN
    again["expect"] = [every_field(name)]
    other = copy.deepcopy(between["calls"][0])
    other["as"] = ""
    other["expect"] = []
    third = copy.deepcopy(again)
    third["as"] = THIRD
    out["lane"] = LANE
    out["fixture"] = ("%s declares \"repeatable\": its default-settings call, the same call again, %s, and the same "
                      "call a third time; every field of the second and the third answer is the first one's bits"
                      % (function, between["calls"][0].get("name")))
    out["calls"] = calls + [again, other, third]
    out["words"] = sorted(set(record.get("words") or []) | set(between.get("words") or []) | {"every_field"})
    return out, len(calls) - 1


def shard_text(cases, records, why):
    """A scoped case file (tools/ops/check_tiers.py `scoped_text`'s form: the hashes, `# filter`, the counts restated)."""
    lines = ["# declared_twice: GENERATED by tools/ops/declared_twice_cases.py from src/capi/tests/conformance.cases; "
             "a scoped copy for one run, never committed",
             "# schema_hash %s function_schema_hash %s" % (cases["schema_hash"], cases["function_schema_hash"]),
             "# filter %s" % why]
    fixtures = [cases["F"]] if cases["F"] is not None else []
    for kind in cc.KINDS:
        count = len(fixtures) if kind == "F" else (len(records) if kind == "M" else 0)
        lines.append("# count %s %d" % (kind, count))
    for value in fixtures:
        lines.append("\t".join(cc.tokens(value, ["F"])))
    for value in records:
        lines.append("\t".join(cc.tokens(value, ["M"])))
    return "\n".join(lines) + "\n"


def write(args):
    names, wrong = declared("repeatable")
    for line in wrong:
        print("DECLARED_TWICE SCHEMA %s" % line)
    cases = cc.read_cases_file(args.cases)
    defaults = default_cases(cases)
    between = [defaults[n] for n in sorted(defaults) if n in names and alone(defaults[n])][:2]
    if len(between) < 2:
        print("DECLARED_TWICE: no two declared functions have a default case of one call to run between the others")
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    made = []
    index = ["# case name\tfunction\tthe index of its first compared call (the second is +1, the third +3)"]
    no_case = []
    for function in sorted(names):
        record = defaults.get(function)
        why = "it has no default-settings case in the case file" if record is None else unusable(record)
        if why:
            no_case.append("%s\t%s" % (function, why))
            print("DECLARED_TWICE NO CASE %s: %s" % (function, why))
            continue
        other = between[1] if between[0]["calls"][0].get("name") == function else between[0]
        value, at = twice(function, record, other)
        made.append(value)
        index.append("%s\t%s\t%d" % (value["name"], function, at))
    shards = max(1, min(args.shards, max(len(made), 1)))
    for k in range(shards):
        part = made[k::shards]
        (out / ("declared_twice.%d.cases" % k)).write_text(
            shard_text(cases, part, "declared twice, shard %d of %d" % (k, shards)), encoding="utf-8")
    (out / "declared_twice.index.tsv").write_text("\n".join(index) + "\n", encoding="utf-8")
    (out / "declared_twice.no_case.tsv").write_text("".join(line + "\n" for line in no_case), encoding="utf-8")
    print("DECLARED_TWICE declared=%d with_case=%d no_case=%d shards=%d" % (len(names), len(made), len(no_case), shards))
    return 0


def report(args):
    out = Path(args.out)
    rows = [line.split("\t") for line in (out / "declared_twice.index.tsv").read_text(encoding="utf-8").split("\n")
            if line and not line.startswith("#")]
    no_case = [line.split("\t", 1) for line in (out / "declared_twice.no_case.tsv").read_text(encoding="utf-8").split("\n")
               if line]
    ran = set()
    failed = {}
    for log in args.report:
        for line in Path(log).read_text(encoding="utf-8", errors="replace").split("\n"):
            fail = FAIL_RE.search(line)
            if fail:
                failed.setdefault(fail.group(1), []).append((int(fail.group(2)) if fail.group(2) else -1, fail.group(3)))
                continue
            seen = TRACE_RE.search(line)
            if seen:
                ran.add(seen.group(1))
    counts = {"OK": 0, "DIFFERS": 0, "ERROR": 0, "NOT RUN": 0}
    for name, function, at in rows:
        first = int(at)
        fails = failed.get(name, [])
        if name not in ran and not fails:
            verdict, detail = "NOT RUN", "its case is in no log (another column's case, or a shard's log is missing)"
        elif not fails:
            verdict, detail = "OK", ""
        else:
            compared = [f for f in fails if f[0] in (first + 1, first + 3)]
            verdict = "DIFFERS" if compared else "ERROR"
            call, words = (compared or fails)[0]
            which = {first + 1: "the second call", first + 3: "the third call, after another function"}.get(
                call, "call %d" % call)
            detail = "%s: %s" % (which, words[:300])
        counts[verdict] += 1
        print("DECLARED_TWICE %s %s%s" % (verdict, function, (": " + detail) if detail else ""))
    for function, why in no_case:
        print("DECLARED_TWICE NO CASE %s: %s" % (function, why))
    print("DECLARED_TWICE declared=%d ok=%d differs=%d error=%d not_run=%d no_case=%d" % (
        len(rows) + len(no_case), counts["OK"], counts["DIFFERS"], counts["ERROR"], counts["NOT RUN"], len(no_case)))
    return 0 if counts["OK"] == len(rows) and not no_case else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, help="the directory of the shards, the index and the no-case list")
    parser.add_argument("--shards", type=int, default=1, help="how many case files to write (one a core of the box)")
    parser.add_argument("--cases", default=None, help="another copy of the case file (default: the repository's)")
    parser.add_argument("--report", nargs="+", default=None, help="the runs' logs: print one line a function")
    args = parser.parse_args()
    return report(args) if args.report else write(args)


if __name__ == "__main__":
    sys.exit(main())
