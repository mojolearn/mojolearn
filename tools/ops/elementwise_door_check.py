#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CASES OF THE BATCHED REPLAY'S RUN CHECK (lane w1261, 2026-12-31; asked by the audit of lane w1260; widened to
EVERY declared function by lane w1267).

A schema row's "elementwise": true was read from the function's signature, not from every body, and a batched replay
of a solver's points relies on it: a point's answer among many must be the bits it has alone. This tool writes what a
RUN needs to show that for EVERY function that declares elementwise (a file's "declares" and a template's rows, read
through tools/ops/function_schema_file.py `expand` as the generator reads them: the stats laws too):

  THE POINTS a AND b OF A FUNCTION come from its own DEFAULT-SETTINGS CASE (src/capi/tests/conformance.d, the M
  record of lane "defaults": one a public function): each array of real numbers of that call is an input of the
  program, its first finite number the point a and its second the point b (an array of one number: the same number
  at both); an array of whole numbers or truths is a constant of the call ({"@array": its first element}); the call's
  values are the call's values. A function without such a case takes lane w1260's hand rows [a], [b], [a, b]
  (src/capi/tests/function_conformance_*.json) where it has them. A function with neither is printed
  `ELEMENTWISE_DOOR NO CASE <function>: <why>` and counted: nothing is checked for it, and it is never counted checked.
  A function no array of which takes real numbers (linalg.from_fp8's codes) cannot be handed a solver's point, which is
  float32 words: it is printed `ELEMENTWISE_DOOR NO POINT <function>` and is no part of this check (its answer at [a], [b]
  and [a, b] stands among its own cases: tools/tests/test_declared_functions.py).

  --lanes FILE     a verify-lanes document. A lane is ONE Session that builds and SAVES the programs of --group
                   functions (default 16), each at two shapes of its point ((1,): "r1"; no axis: "r0", the case the
                   audit named): `f(inputs...)` captured and saved as {verify_dir}/ew-<n>-<r>.prog. Grouped, because a
                   lane a program would be some four thousand lanes for a run that is made once; a lane that stops at
                   one function leaves the later programs of its group unsaved, which the check reports as ERROR for
                   each (never as passed). THE FILE IS FOR THE DECISION RUN: written into the run's own tree, never
                   committed (the repository's verify table does not carry these lanes).
  --cases DIR      DIR/replay_points.<k>.tsv (k below --shards): the cases of src/checks/replay_points_check.mojo,
                   one a line: the program's file name, its count of inputs, then each input's a and b as the bits of
                   their float32 (decimal), TAB between; and DIR/replay_points.index.tsv (file name, function) and
                   DIR/replay_points.no_case.tsv. One shard a core: the check is one process a shard.
  --report LOG..   with --cases DIR: reads the check's logs and prints one line a declared function: OK (its two
                   programs answer [a, b] with the bits of a and of b), DIFFERS, REFUSED (the door would not batch
                   it: the library was built without -D MOJOLEARN_GRAPH_FUNCTION_MERGE=1, or the declaration did not
                   reach the session), ERROR (its program was not saved, or the replay failed), NOT RUN, and the NO
                   CASE lines again; then the counts. Exit status 1 unless every declared function is OK.

It prints, last, one line: ELEMENTWISE_DOOR declared=<n> with_case=<n> no_case=<n> programs=<n> lanes=<n> shards=<n>.
It runs nothing of the library. Standard library only. Serial by nature: one pass over the case file's records, a
second or two; the RUN is what is split across the cores (the lanes by the verify, the check by its shards)."""
import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TESTS = ROOT / "src" / "capi" / "tests"
sys.path.insert(0, str(HERE))

import conformance_cases as cc  # noqa: E402  (the case file's reader)
import function_schema_file as fsf  # noqa: E402  (a schema file written out)
from declared_twice_cases import FUNCTIONS, declared, default_cases  # noqa: E402  (the one reading of the declarations)

REAL = ["F32", "F64"]
WHOLE = ("I8", "I32", "I64", "U8", "U32", "BOOL")
ARRAY_PLAIN = {"key", "to", "dtype", "shape", "data", "ref"}
LINE_RE = re.compile(r"^(ew-\d+-r[01]\.prog): (SAME BITS|DIFFERENT BITS|REFUSED|ERROR)(.*)$")


def without_real_array():
    """The full names of the functions no array of which takes real numbers of 32 or 64 bits (linalg.from_fp8, whose one
    array holds codes): a solver's point is float32 words, so no point can be such a function's input, and the door is
    never asked for one (lane w1344)."""
    names = set()
    for path in sorted(FUNCTIONS.glob("*.json")):
        doc = fsf.expand(json.loads(path.read_text(encoding="utf-8")), [])
        module = doc.get("module") if isinstance(doc, dict) else None
        for f in (doc.get("functions") or []) if module else []:
            arrays = [a for a in f.get("arrays") or [] if isinstance(a, dict)]
            if arrays and not any(set(REAL) & set((a.get("dtypes") or REAL) + (a.get("cast_from") or [])) for a in arrays):
                names.add("%s.%s" % (module, f["name"]))
    return names


def _finite(data):
    """The finite numbers of a case array's elements, in order (a word "nan" / "inf" and a truth are left out)."""
    out = []
    for x in data if isinstance(data, list) else []:
        if isinstance(x, list):
            out.extend(_finite(x))
        elif isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x):
            out.append(float(x))
    return out


def _value(v):
    """A case value as the JSON value of a Session.function argument; raises ValueError (its words) for a form a
    program's call does not hold."""
    kind = v.get("kind")
    if v.get("ref"):
        raise ValueError("the value %s is an object made by an earlier call" % v.get("key"))
    if kind == "int":
        return int(v["integer"])
    if kind == "float":
        number = v["number"]
        if not isinstance(number, (int, float)) or not math.isfinite(number):
            raise ValueError("the value %s is not a finite number" % v.get("key"))
        return float(number)
    if kind == "bool":
        return bool(v["integer"])
    if kind == "str":
        return v["text"]
    if kind == "None":
        return None
    if kind == "numbers":
        return [float(x) for x in v.get("tuple") or []]
    if kind == "integers":
        return [int(x) for x in v.get("integers") or []]
    if kind == "texts":
        return list(v.get("texts") or [])
    raise ValueError("the value %s is of the kind %s" % (v.get("key"), kind))


def point_of_default(record):
    """(inputs [(key, a, b)], constants {key: argument}, values {key: value}) of a default record's function call;
    raises ValueError with why it gives no point."""
    call = record["calls"][-1]
    if len(record["calls"]) != 1 or record.get("estimator") is not None:
        raise ValueError("its default case makes other things first")
    if record.get("refusal") or call.get("refusal"):
        raise ValueError("its default call is refused")
    inputs, constants, seen = [], {}, set()
    for a in call.get("arrays") or []:
        key = a.get("key")
        if key in seen:
            raise ValueError("the array %s is a list of arrays" % key)
        seen.add(key)
        if a.get("ref") or any(a.get(k) for k in a if k not in ARRAY_PLAIN):
            raise ValueError("the array %s is no plain array of numbers" % key)
        numbers = _finite(a.get("data"))
        if a.get("dtype") in REAL:
            if not numbers:
                raise ValueError("the array %s holds no finite number" % key)
            inputs.append((key, numbers[0], numbers[1] if len(numbers) > 1 else numbers[0]))
        elif a.get("dtype") in WHOLE:
            if not numbers:
                raise ValueError("the array %s holds no number" % key)
            constants[key] = {"@array": bool(numbers[0]) if a.get("dtype") == "BOOL" else int(numbers[0])}
        else:
            raise ValueError("the array %s is of the dtype %s" % (key, a.get("dtype")))
    if not inputs:
        raise ValueError("it takes no array of real numbers to be the point")
    values = {v["key"]: _value(v) for v in call.get("values") or []}
    return inputs, constants, values


def hand_examples():
    """By full name: (inputs [(key, a, b)], {}, params), from lane w1260's rows [name, why, arrays, params, expect, tol]
    whose every array holds exactly two numbers."""
    found = {}
    for path in sorted(TESTS.glob("function_conformance_*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for row in doc.get("calls", []) if isinstance(doc, dict) else []:
            if not (isinstance(row, list) and len(row) >= 5 and isinstance(row[2], dict) and row[2]):
                continue
            name, arrays, params = row[0], row[2], row[3] if isinstance(row[3], dict) else {}
            flat = all(isinstance(v, list) and len(v) == 2
                       and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
                       for v in arrays.values())
            if flat and name not in found:
                found[name] = ([(k, float(v[0]), float(v[1])) for k, v in arrays.items()], {}, dict(params))
    return found


def program_calls(index, name, point, axis):
    """The calls that build and save one program: one call of `name`, its real arrays the inputs (one number each, with
    one axis or none). (file name, calls, the save call)."""
    inputs, constants, values = point
    tag = "r1" if axis else "r0"
    stem = "ew-%04d-%s" % (index, tag)
    calls, refs, arguments = [], [], {}
    for i, (key, a, _b) in enumerate(inputs):
        ref = "$x%d%s_%d" % (index, tag, i)
        calls.append({"method": "full", "values": [{"key": "shape", "kind": "numbers", "tuple": [1] if axis else []},
                                                   {"key": "value", "kind": "float", "number": float(a)}], "as": ref})
        refs.append({"key": "inputs", "ref": ref})
        arguments[key] = {"@input": i}
    arguments.update(constants)
    arguments.update(values)
    answer = "$e%d%s" % (index, tag)
    program = "$p%d%s" % (index, tag)
    calls.append({"method": "function",
                  "values": [{"key": "function", "kind": "str", "text": name},
                             {"key": "arguments", "kind": "str", "text": json.dumps(arguments)}] + refs,
                  "also": {answer: "field:outputs#0"}})
    calls.append({"method": "capture", "values": refs + [{"key": "outputs", "ref": answer}], "as": program})
    save = {"on": program, "method": "save",
            "values": [{"key": "path", "kind": "str", "text": "{verify_dir}/" + stem + ".prog"}]}
    calls.append(save)
    return stem + ".prog", calls, save


def lane(group, names, calls):
    note = ("GENERATED (tools/ops/elementwise_door_check.py): the programs of one call each of %d functions that declare "
            "\"elementwise\" (%s .. %s), each at one point with one axis and at one without, saved for "
            "src/checks/replay_points_check.mojo, which replays each through the solvers' door at a, at b and at [a, b] "
            "and compares the bits. This lane judges nothing but that the programs are made and saved."
            % (len(names), names[0], names[-1]))
    return {"lane": "identity.w1267.elementwise-door-group-%03d" % group, "profile": "identity", "note": note,
            "expect_source": "No number is judged here: the bits are compared by src/checks/replay_points_check.mojo.",
            "estimator": "Session", "construct": {"record": False}, "fit": False, "calls": calls}


def _bits(x):
    """The bits of x as a float32, a whole number (what the check reads: no decimal is parsed there)."""
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def write(args):
    names, wrong = declared("elementwise")
    for line in wrong:
        print("ELEMENTWISE_DOOR SCHEMA %s" % line)
    no_point = names & without_real_array()
    for name in sorted(no_point):
        print("ELEMENTWISE_DOOR NO POINT %s: no array of it takes real numbers, so no solver's point is its input" % name)
    names = names - no_point
    defaults = default_cases(cc.read_cases_file(args.source))
    hand = hand_examples()
    lanes, rows, index_lines, no_case = [], [], [], []
    group_calls, group_names, last_save = [], [], None
    count = 0
    for name in sorted(names):
        point, why = None, "it has no default-settings case and no hand rows [a], [b], [a, b]"
        if name in defaults:
            try:
                point = point_of_default(defaults[name])
            except (ValueError, KeyError, TypeError) as err:
                why = str(err)
        if point is None and name in hand:
            point = hand[name]
        if point is None:
            no_case.append("%s\t%s" % (name, why))
            print("ELEMENTWISE_DOOR NO CASE %s: %s" % (name, why))
            continue
        for axis in (True, False):
            file_name, calls, save = program_calls(count, name, point, axis)
            group_calls.extend(calls)
            last_save = save
            rows.append((file_name, [(a, b) for _key, a, b in point[0]]))
            index_lines.append("%s\t%s" % (file_name, name))
        group_names.append(name)
        count += 1
        if len(group_names) == args.group:
            last_save["digest"] = True
            lanes.append(lane(len(lanes), group_names, group_calls))
            group_calls, group_names, last_save = [], [], None
    if group_names:
        last_save["digest"] = True
        lanes.append(lane(len(lanes), group_names, group_calls))
    document = {"source": "GENERATED by tools/ops/elementwise_door_check.py (lanes w1261 and w1267, 2026-12-31): the "
                          "programs of every function that declares \"elementwise\": true, saved for the run check of the "
                          "batched replay (src/checks/replay_points_check.mojo). For the decision run; not committed.",
                "lanes": lanes}
    Path(args.lanes).write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    out = Path(args.cases)
    out.mkdir(parents=True, exist_ok=True)
    shards = max(1, min(args.shards, max(len(rows), 1)))
    for k in range(shards):
        lines = []
        for file_name, pairs in rows[k::shards]:
            words = [file_name, str(len(pairs))]
            for a, b in pairs:
                words += [str(_bits(a)), str(_bits(b))]
            lines.append("\t".join(words))
        (out / ("replay_points.%d.tsv" % k)).write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    (out / "replay_points.index.tsv").write_text("".join(line + "\n" for line in index_lines), encoding="utf-8")
    (out / "replay_points.no_case.tsv").write_text("".join(line + "\n" for line in no_case), encoding="utf-8")
    print("ELEMENTWISE_DOOR declared=%d with_case=%d no_case=%d programs=%d lanes=%d shards=%d" % (
        len(names), count, len(no_case), len(rows), len(lanes), shards))
    return 0


def report(args):
    out = Path(args.cases)
    by_function = {}
    for line in (out / "replay_points.index.tsv").read_text(encoding="utf-8").split("\n"):
        if line:
            file_name, function = line.split("\t", 1)
            by_function.setdefault(function, []).append(file_name)
    no_case = [line.split("\t", 1) for line in (out / "replay_points.no_case.tsv").read_text(encoding="utf-8").split("\n")
               if line]
    said = {}
    for log in args.report:
        for line in Path(log).read_text(encoding="utf-8", errors="replace").split("\n"):
            found = LINE_RE.match(line.strip())
            if found:
                said[found.group(1)] = (found.group(2), found.group(3).strip())
    order = ("DIFFERENT BITS", "ERROR", "REFUSED", "NOT RUN", "SAME BITS")
    word = {"DIFFERENT BITS": "DIFFERS", "ERROR": "ERROR", "REFUSED": "REFUSED", "NOT RUN": "NOT RUN", "SAME BITS": "OK"}
    counts = {w: 0 for w in word.values()}
    for function in sorted(by_function):
        worst, detail = "SAME BITS", ""
        for file_name in by_function[function]:
            got, more = said.get(file_name, ("NOT RUN", "no line of it in the logs"))
            if order.index(got) < order.index(worst):
                worst, detail = got, "%s %s" % (file_name, more[:300])
        counts[word[worst]] += 1
        print("ELEMENTWISE_DOOR %s %s%s" % (word[worst], function, (": " + detail) if detail else ""))
    for function, why in no_case:
        print("ELEMENTWISE_DOOR NO CASE %s: %s" % (function, why))
    print("ELEMENTWISE_DOOR declared=%d ok=%d differs=%d refused=%d error=%d not_run=%d no_case=%d" % (
        len(by_function) + len(no_case), counts["OK"], counts["DIFFERS"], counts["REFUSED"], counts["ERROR"],
        counts["NOT RUN"], len(no_case)))
    return 0 if counts["OK"] == len(by_function) and not no_case else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lanes", default=None, help="where the verify-lanes document is written")
    parser.add_argument("--cases", required=True, help="the directory of the check's case files, index and no-case list")
    parser.add_argument("--group", type=int, default=16, help="how many functions' programs one lane (one Session) saves")
    parser.add_argument("--shards", type=int, default=1, help="how many case files to write (one a core of the box)")
    parser.add_argument("--source", default=None, help="another copy of the case file (default: the repository's)")
    parser.add_argument("--report", nargs="+", default=None, help="the check's logs: print one line a function")
    args = parser.parse_args()
    if args.report:
        return report(args)
    if not args.lanes or args.group < 1:
        parser.error("--lanes FILE is needed to write the cases, and --group is at least 1")
    return write(args)


if __name__ == "__main__":
    sys.exit(main())
