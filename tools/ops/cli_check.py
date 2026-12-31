#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TWO COMMAND LINES SAY THE SAME: the native `mojolearn` (src/cli/) and `python -m mojolearn_capi`, over one built
library, given the same words. Standard output and the exit status must be equal, the program's own name apart.

    cli_check.py --program build/capi/mojolearn --lib-dir build/capi --runtime-lib-dir .pixi/envs/default/lib
        [--python PY] [--env MOJOLEARN_CATALOG_DIR=DIR] [--case "describe integrate.solve_ivp"]...

The cases are CASES (light: no command here runs more than one verify lane) and every --case added; --env gives both
sides one more variable (the catalog the questions are answered from: a fixture's, or `gen_catalog.py --out DIR`; the
default is the one beside the library). What only the native one has is checked alone (`native_alone`): its version, a
refusal as JSON, a word it does not know, a library that is not there, a command only the Python package has.

PARALLEL: the cases are independent processes, run side by side on every core (workers = min(cases, cores)).
Exit 0 when every case agrees, 1 otherwise, each difference named.
"""
import argparse
import concurrent.futures
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
#: every command and every form of `verify` at least once (tools/tests/test_cli_template.py holds this list to the table);
#: where a whole run would be long, a file that is not there or a word that is refused: the same status and the same silence
CASES = (["env"], ["env", "--json"], ["--cite"], ["verify", "--coverage"], ["verify", "--lanes", "KMeans"],
         ["verify", "--lanes", "KMeans", "--repeats", "2"], ["verify", "--lanes", "KMeans", "--repeats", "two"],
         ["verify", "--compare", "no-a.json", "no-b.json"], ["verify", "--compare", "no-a.json"],
         ["verify", "--challenge", "no-a.json"], ["verify", "--show-paths", "KMeans"],
         ["verify", "--tamper-test", "--lanes", "KMeans"], ["verify", "--cross-check", "no-scope"],
         ["verify", "--commitment", "no-a.json"], ["verify", "--report"], ["verify", "--report", "--json"],
         ["verify", "--recipe", "no-recipe.json"], ["verify", "--check", "no-model.json"], ["verify", "-j"],
         ["check-fixture"], ["install-reference", "no-a.json", "no-b.json", "no-c.json"], ["install-reference", "no-a.json"],
         ["identity", "--lanes", "KMeans"], ["verify-model", "no-model.onnx"], ["verify-generation", "--device", "tpu"],
         ["verify-causal-lm", "--device", "tpu"], ["verify-graph", "--vendor", "no-vendor"],
         ["verify-distributed-program", "--compare", "no-a.json"], ["verify-partitioned-program", "--compare", "no-a.json"],
         ["conformance", "export"], ["conformance", "validate", "no-bundle"],
         ["conformance", "diff", "no-bundle"], ["cross-vendor", "coordinator"], ["no-such-command"],
         ["installed"], ["installed", "--json"], ["search", "solve"], ["search", "ridge", "--differentiable", "--limit", "3"],
         ["search", "ridge", "--no-differentiable", "--json"], ["search", "ridge", "--device", "tpu"],
         ["describe", "linear_model.Ridge"], ["describe", "linear_model.Ridge", "--language", "rust", "--json"],
         ["describe", "no.such_operation"], ["example", "ridge"], ["portability"])
#: what differs by design: each program names itself, and a run states its own times and process
_SELF = re.compile(r"python -m mojolearn(?:_capi)?|\bmojolearn (?=--cite)")
_TIMES = re.compile(r"\b[0-9]+(?:\.[0-9]+)? ?(?:s|ms|seconds)\b")


def said(words, environment):
    p = subprocess.run(words, env=environment, capture_output=True, text=True)
    text = _TIMES.sub("<time>", _SELF.sub("<program> ", p.stdout))
    return p.returncode, re.sub(r" +", " ", text), p.stderr


def compare(program, python, cases, environment):
    """The differences between `program` and the words `python`, one line per case that differs."""
    environment = dict(os.environ, **environment)

    def one(case):
        a, b = said([program, *case], environment), said([*python, *case], environment)
        if a[0] != b[0]:
            return "%s: exit %d, python's %d (%s | %s)" % (shlex.join(case), a[0], b[0], a[2].strip()[-200:],
                                                          b[2].strip()[-200:])
        if a[1] != b[1]:
            here, there = a[1].splitlines(), b[1].splitlines()
            k = next((i for i, (x, y) in enumerate(zip(here, there)) if x != y), min(len(here), len(there)))
            return "%s: line %d differs: %r, python's %r" % (shlex.join(case), k + 1, here[k:k + 1], there[k:k + 1])
        return None

    workers = max(1, min(len(cases), os.cpu_count() or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        return [line for line in pool.map(one, cases) if line]


def native_alone(program, environment):
    """What only the native command line has (the module note), as problems."""
    environment = dict(os.environ, **environment)
    problems = []
    code, out, _err = said([program, "--version", "--json"], environment)
    try:
        version = json.loads(out)
    except ValueError:
        version = {}
    if code != 0 or not {"version", "library", "schema_hash"} <= set(version):
        problems.append("--version --json: exit %d, %r" % (code, out[:200]))
    # (--challenge-from left out: the core refuses the call for the arguments it lacks)
    code, out, err = said([program, "verify", "--challenge", "no-a.json", "--json"], environment)
    try:
        refusal = json.loads(out)
    except ValueError:
        refusal = None
    if code != 1 or not isinstance(refusal, dict) or not refusal:
        problems.append("a refusal with --json: exit %d, no JSON object on standard output: %r (%r)" % (code, out[:200],
                                                                                                    err[-200:]))
    code, out, err = said([program, "no-such-command"], environment)
    if code != 2 or out or "no-such-command" not in err:
        problems.append("an unknown command: exit %d, %r, %r" % (code, out[:100], err[-200:]))
    code, out, err = said([program, "env", "--json"], dict(environment, MOJOLEARN_LIB_DIR="/no-such-directory"))
    if code != 1 or "/no-such-directory" not in err or '"error": "LIBRARY_NOT_FOUND"' not in out:
        problems.append("a library directory that is not there: exit %d, %r, %r" % (code, out[:200], err[-200:]))
    code, out, err = said([program, "doctor"], environment)
    if code != 2 or out or "python -m mojolearn_diagnostics doctor" not in err:
        problems.append("a command of the Python package only: exit %d, %r, %r" % (code, out[:100], err[-200:]))
    code, out, err = said([program, "--version", "extra"], environment)
    if code != 2 or out or "unrecognized arguments: extra" not in err:
        problems.append("--version with a word it does not take: exit %d, %r, %r" % (code, out[:100], err[-200:]))
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--program", required=True)
    ap.add_argument("--lib-dir", required=True)
    ap.add_argument("--runtime-lib-dir", default="")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--env", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--case", action="append", default=[], help="one more command line, as a shell writes it")
    args = ap.parse_args(argv)
    environment = {"MOJOLEARN_LIB_DIR": str(Path(args.lib_dir).resolve()),
                   "MOJOLEARN_RUNTIME_LIB_DIR": str(Path(args.runtime_lib_dir or args.lib_dir).resolve()),
                   "PYTHONPATH": str(ROOT / "python_capi")}
    # (the program was built with this checkout's Mojo; not yet packed, it finds the runtime by the loader's path)
    loader = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    environment[loader] = environment["MOJOLEARN_RUNTIME_LIB_DIR"]
    environment.update(pair.split("=", 1) for pair in args.env)
    program = str(Path(args.program).resolve())
    cases = [list(c) for c in CASES] + [shlex.split(c) for c in args.case]
    problems = compare(program, [args.python, "-m", "mojolearn_capi"], cases, environment)
    problems += native_alone(program, environment)
    for p in problems:
        print("cli_check: DIFFERS " + p)
    print("cli_check: %s (%d command lines on both, and what only the native one has)" % ("FAIL" if problems else "PASS",
                                                                                         len(cases)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
