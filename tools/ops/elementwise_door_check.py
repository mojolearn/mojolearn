#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CASES OF THE BATCHED REPLAY'S RUN CHECK (lane w1261, 2026-12-31; asked by the audit of lane w1260).

A schema row's "elementwise": true was read from the function's signature, not from every body, and a batched replay
of a solver's points relies on it: a point's answer among many must be the bits it has alone. This tool writes what a
RUN needs to show that, for every function that DECLARES elementwise and HAS AN EXAMPLE of the form [a], [b], [a, b]
(the rows of src/capi/tests/function_conformance_*.json whose every array holds two numbers):

  --lanes FILE     a verify-lanes document: one lane a function and a shape of its point ((1,): "r1"; no axis: "r0",
                   the case the audit named: a number without an axis beside a Python number), which builds the
                   program `f(inputs...)` in an inference Session and SAVES it as {verify_dir}/w1261-ew-<n>-<r>.prog
  --cases FILE     src/checks/replay_points_cases.mojo: the same programs' file names, their inputs and each input's
                   a and b, for src/checks/replay_points_check.mojo, which replays each through the solvers' door at a,
                   at b and at [a, b] and compares the bits

It prints, last, one line: ELEMENTWISE_DOOR declared=<n> with_example=<n> cases=<n>, and before it every declared
function that has no example (nothing is checked for it: say so, never count it). It runs nothing of the library.
Standard library only; a second or two; no loop over data."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FUNCTIONS = ROOT / "src" / "core" / "schema" / "functions"
TESTS = ROOT / "src" / "capi" / "tests"


def declared():
    """The full names (module.name) of the functions whose file declares them elementwise."""
    names = set()
    for path in sorted(FUNCTIONS.glob("*.json")):
        doc = json.loads(path.read_text())
        module = doc.get("module")
        each = (doc.get("declares") or {}).get("elementwise") or []
        if not module:
            if each:
                print(f"NO MODULE in {path.name}: {len(each)} declared names not read", file=sys.stderr)
            continue
        for name in each:
            names.add(f"{module}.{name}")
    return names


def examples():
    """By full name: (arrays {argument: [a, b]}, params, the answer at a or None, the tolerance), from the conformance
    rows [name, why, arrays, params, expect, tol] whose every array holds exactly two numbers; the answer at a is the
    one-number row's of the same function whose arrays are the first numbers."""
    two = {}
    one = {}
    for path in sorted(TESTS.glob("function_conformance_*.json")):
        doc = json.loads(path.read_text())
        for row in doc.get("calls", []):
            if not (isinstance(row, list) and len(row) >= 5 and isinstance(row[2], dict) and row[2]):
                continue
            name, arrays, params, expect = row[0], row[2], row[3] if isinstance(row[3], dict) else {}, row[4]
            flat = all(isinstance(v, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
                       for v in arrays.values())
            if not flat:
                continue
            sizes = {len(v) for v in arrays.values()}
            tol = row[5] if len(row) > 5 and isinstance(row[5], (int, float)) else 1e-6
            if sizes == {2} and name not in two:
                two[name] = (arrays, params, tol)
            elif sizes == {1}:
                one.setdefault(name, []).append((arrays, expect))
    found = {}
    for name, (arrays, params, tol) in two.items():
        answer = None
        for single, expect in one.get(name, []):
            if all(k in single and single[k][0] == arrays[k][0] for k in arrays) and isinstance(expect, dict):
                first = next(iter(expect.values()), None)
                if isinstance(first, list) and len(first) == 1 and isinstance(first[0], (int, float)):
                    answer = float(first[0])
                break
        found[name] = (arrays, params, answer, tol)
    return found


def lane(index, name, arrays, params, answer, tol, axis):
    """One lane: the program of one call of `name`, its array arguments the inputs (one number each, with one axis or
    none), saved."""
    tag = "r1" if axis else "r0"
    stem = f"w1261-ew-{index:04d}-{tag}"
    calls = []
    refs = []
    arguments = {}
    for i, (key, pair) in enumerate(arrays.items()):
        ref = f"$x{i}"
        calls.append({"method": "full", "values": [{"key": "shape", "kind": "numbers", "tuple": [1] if axis else []},
                                                   {"key": "value", "kind": "float", "number": float(pair[0])}], "as": ref})
        refs.append({"key": "inputs", "ref": ref})
        arguments[key] = {"@input": i}
    arguments.update(params)
    calls.append({"method": "function",
                  "values": [{"key": "function", "kind": "str", "text": name},
                             {"key": "arguments", "kind": "str", "text": json.dumps(arguments)}] + refs,
                  "also": {"$e": "field:outputs#0"}})
    calls.append({"method": "capture", "values": refs + [{"key": "outputs", "ref": "$e"}], "as": "$p"})
    calls.append({"on": "$p", "method": "save", "digest": True,
                  "values": [{"key": "path", "kind": "str", "text": "{verify_dir}/" + stem + ".prog"}]})
    note = (f"GENERATED (tools/ops/elementwise_door_check.py): the program of one call of {name} at one point "
            f"({'an array of one number' if axis else 'a number without an axis'} an argument), saved for "
            "src/checks/replay_points_check.mojo, which replays it through the solvers' door at a, at b and at [a, b] and "
            "compares the bits. This lane judges nothing but that the program is made and saved.")
    made = {"lane": f"identity.w1261.elementwise-door-{index:04d}-{tag}", "profile": "identity", "note": note,
            "expect_source": "No number is judged here: the bits are compared by src/checks/replay_points_check.mojo"
                             + (f" (the function's answer at a is {answer!r} to {tol!r}, lane w1260's row)."
                                if answer is not None else "."),
            "estimator": "Session", "construct": {"record": False}, "fit": False, "calls": calls}
    return stem + ".prog", made


def cases_module(rows):
    """src/checks/replay_points_cases.mojo of `rows`: (file, [(a, b) an input])."""
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors",
           '"""GENERATED by tools/ops/elementwise_door_check.py (lane w1261): the cases of src/checks/replay_points_suite.mojo,',
           'one a declared function that has an example and a shape of its point."""', "", "",
           "def replay_points_cases(mut files: List[String], mut counts: List[Int], mut values: List[Float32]):",
           '    """Into `files` each saved program\'s file name, into `counts` its inputs, into `values` each input\'s two numbers',
           '    (a, then b), one input behind another."""']
    if not rows:
        out.append("    pass")
    for name, pairs in rows:
        out.append(f'    files.append(String("{name}"))')
        out.append(f"    counts.append({len(pairs)})")
        for a, b in pairs:
            out.append(f"    values.append(Float32({float(a)!r}))")
            out.append(f"    values.append(Float32({float(b)!r}))")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lanes", required=True, help="where the verify-lanes document is written")
    parser.add_argument("--cases", required=True, help="where src/checks/replay_points_cases.mojo is written")
    args = parser.parse_args()
    names = declared()
    found = examples()
    lanes = []
    rows = []
    without = sorted(n for n in names if n not in found)
    index = 0
    for name in sorted(names):
        if name not in found:
            continue
        arrays, params, answer, tol = found[name]
        for axis in (True, False):
            file_name, made = lane(index, name, arrays, params, answer, tol, axis)
            lanes.append(made)
            rows.append((file_name, [(pair[0], pair[1]) for pair in arrays.values()]))
        index += 1
    document = {"source": "GENERATED by tools/ops/elementwise_door_check.py (lane w1261, 2026-12-31): one program a function "
                          "that declares \"elementwise\": true and has an example, saved for the run check of the batched "
                          "replay (src/checks/replay_points_check.mojo).",
                "lanes": lanes}
    Path(args.lanes).write_text(json.dumps(document, indent=1) + "\n")
    Path(args.cases).write_text(cases_module(rows))
    for name in without:
        print(f"NO EXAMPLE {name}")
    print(f"ELEMENTWISE_DOOR declared={len(names)} with_example={index} cases={len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
