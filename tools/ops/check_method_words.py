#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A METHOD WORD RUNS WHAT IT NAMES, AND A TEST EXECUTES IT (lane w749, 2026-12-23).

AGENTS.md part 2, "A name runs what it names; a GPU request is never silently served on the CPU" (Andrew, on linprog:
"highs, highs-ds and highs-ipm currently all select the same revised simplex implementation. That is misleading ...
I would require a genuine implementation or an explicit refusal"). This check reads the schema, the one description
of every public parameter (src/core/schema/*.json and functions/*.json), and the tests, and fails on:

  SAME_BODY  two words of one `method`-like parameter that the schema gives ONE code (so one body runs for both)
             unless tools/ops/method_words_same_body.tsv declares the group, with its class:
               alias          the reference's own second spelling of one algorithm ('nm' and 'nelder-mead'); a group
                              "*" declares every shared-code group of that file and parameter an alias
               same-result    two algorithm names, one body, where the result is defined by the mathematics and not
                              by the algorithm; the row's sentence must stand in the parameter's "doc" (compared
                              without case), so the user is told in one plain sentence
               chosen-elsewhere  the words pack one code because another parameter and the word's own refusal rules
                              choose the body (Ridge's solver with `positive`)
             Words that differ only by case, '-', '_' or a space are one word; 'auto' and None are the library's
             choice and never count. A form that refuses its words ("text" on a union form, "refused") is not served
             and never counts.
  WORD_UNREAD  a `method`-like parameter of type "ignored" (the schema checks nothing: any text at all is accepted)
             unless the same file lists it with the class
               read-by-entry  the family's own entry reads and checks the word (the row says where)
  WORD_UNTESTED  a served word of a `method`-like enum parameter of a function or of an estimator's constructor that
             no test passes: a verify test (src/core/schema/verify_lanes.d/*.json), a C conformance case
             (src/capi/tests/function_conformance_*.json, function_gpu_cases_*.json) or a member case
             (src/capi/tests/member_cases_*.json). The default word counts as executed when any test calls the name.
             The words that were untested when this check was written are the work list
             tools/ops/method_words_untested.tsv (written once by `--write-owed`, then only ever shortened): an
             untested word that is not on it fails, and so does a row whose word a test now passes (remove the row).

    check_method_words.py [--schema DIR] [--tests DIR ...] [--same-body PATH] [--owed PATH] [--write-owed] [--jobs N]
        one line per finding, then
        `check_method_words: <params> method-like params, <groups> shared-code groups declared, <words> served
         words, <untested> owed, <n> problems`; exit 1 on any finding, 2 when a file it needs is missing.

Runs with the generator checks (the orchestrator's merge script); its test is tools/tests/test_check_method_words.py.
Pure Python, no dependency. The files are the independent units: each is parsed in its own worker (`--jobs`, default
the machine's cores; the laptop's merge script passes its own count), and the workers return only the few rows this
check reads.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "src" / "core" / "schema"
TESTS = [ROOT / "src" / "core" / "schema" / "verify_lanes.d", ROOT / "src" / "capi" / "tests"]
SAME_BODY = ROOT / "tools" / "ops" / "method_words_same_body.tsv"
OWED = ROOT / "tools" / "ops" / "method_words_untested.tsv"

#: the parameter names that choose an algorithm (a name ending _algorithm or _solver is one too: fit_algorithm,
#: transform_algorithm, neighbors_algorithm, eigen_solver, svd_solver, tr_solver)
METHOD_LIKE = {"method", "solver", "algorithm", "lapack_driver", "driver", "svd_method", "path_method", "selection"}
SAME_BODY_CLASSES = {"alias", "same-result", "chosen-elsewhere", "read-by-entry"}
#: the test files this check reads under a tests directory
TEST_GLOBS = ("*.json",)
#: directories of a tests directory that hold no case (generated tables, a stand-in's answers)
TEST_SKIP_DIRS = {"stand_in", "cross_language"}


def is_method_like(name):
    return isinstance(name, str) and (name in METHOD_LIKE or name.endswith(("_algorithm", "_solver")))


def fold(word):
    """One word for spellings that differ only by case, '-', '_' or a space."""
    return "".join(ch for ch in word.lower() if ch not in "-_ ")


def served_spellings(param):
    """{word: code} of the words a parameter serves: its "spellings", and those of every union form that does not
    refuse ("text" on a form is its refusal). Refused words ("refused") are not served."""
    served = {}
    if isinstance(param.get("spellings"), dict):
        served.update(param["spellings"])
    for form in param.get("forms") or []:
        if isinstance(form, dict) and isinstance(form.get("spellings"), dict) and "text" not in form:
            served.update(form["spellings"])
    for word in param.get("refused") or {}:
        served.pop(word, None)
    return {w: c for w, c in served.items() if isinstance(w, str)}


def shared_groups(spellings):
    """The groups of two or more different words one code serves, each a sorted tuple; 'auto' never counts and
    spellings that fold to one word are one."""
    by_code = {}
    for word, code in spellings.items():
        if fold(word) == "auto":
            continue
        by_code.setdefault(repr(code), {}).setdefault(fold(word), word)
    groups = []
    for words in by_code.values():
        if len(words) > 1:
            groups.append(tuple(sorted(words.values())))
    return sorted(groups)


def schema_rows(path, base):
    """The method-like parameters of one schema file: [(file, owner, where, name, type, spellings, doc, default)].
    `owner` is the public name a test calls (an estimator's class, a function's path) and `where` "construct" for an
    estimator's own parameter or a function's, else the method's name."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return []
    rel = str(Path(path).relative_to(base))
    rows = []

    def take(owner, where, params):
        for p in params or []:
            if isinstance(p, dict) and is_method_like(p.get("name")):
                rows.append((rel, owner, where, p["name"], p.get("type", ""), served_spellings(p),
                             p.get("doc", "") if isinstance(p.get("doc"), str) else "", p.get("default")))

    if isinstance(doc, dict):
        module = doc.get("module") if isinstance(doc.get("module"), str) else ""
        for f in doc.get("functions") or []:
            if isinstance(f, dict) and isinstance(f.get("name"), str):
                take((module + "." if module else "") + f["name"], "construct", f.get("params"))
        for e in doc.get("estimators") or []:
            if isinstance(e, dict) and isinstance(e.get("name"), str):
                take(e["name"], "construct", e.get("params"))
                for m in e.get("methods") or []:
                    if isinstance(m, dict):
                        take(e["name"], str(m.get("name", "method")), m.get("params"))
    return rows


def test_rows(path):
    """What one test file passes: (owners called, {(owner, key, word)}). An owner is a dict's "function" or
    "estimator" (it holds for the dict's subtree); a word is a text given for a key: {"key": k, "text": w},
    {"param": k, "value": w} or an item of a "construct" / "params" / "set_params" mapping. A function case that
    expects a refusal executes nothing and is skipped."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return set(), set()
    owners, words = set(), set()

    def walk(node, owner):
        if isinstance(node, list):
            for item in node:
                walk(item, owner)
            return
        if not isinstance(node, dict):
            return
        for key in ("function", "estimator"):
            if isinstance(node.get(key), str):
                owner = node[key]
                if key == "function" and node.get("refusal"):
                    return
                owners.add(owner)
        if owner:
            key = node.get("key", node.get("param"))
            word = node.get("text", node.get("value"))
            if isinstance(key, str) and isinstance(word, str):
                words.add((owner, key, word))
            for name in ("construct", "params", "set_params"):
                if isinstance(node.get(name), dict):
                    for k, w in node[name].items():
                        if isinstance(w, str):
                            words.add((owner, k, w))
        for value in node.values():
            walk(value, owner)

    walk(doc, "")
    return owners, words


def read_same_body(path):
    """({(file, param, group or "*"): (class, sentence)}, [problems]) of the declarations: file <TAB> parameter <TAB>
    words joined by "|" (sorted), or "*" <TAB> class <TAB> the doc's sentence or the reason; '#' comments."""
    rows, problems = {}, []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cells = [c.strip() for c in line.split("\t")]
        if len(cells) != 5 or not all(cells):
            problems.append("METHOD_WORDS_BAD %d: a line is file <TAB> parameter <TAB> words <TAB> class <TAB> text" % n)
            continue
        if cells[3] not in SAME_BODY_CLASSES:
            problems.append("METHOD_WORDS_BAD %d: class %r is one of %s" % (n, cells[3], ", ".join(sorted(
                SAME_BODY_CLASSES))))
            continue
        group = cells[2] if cells[2] == "*" else "|".join(sorted(w.strip() for w in cells[2].split("|")))
        rows[(cells[0], cells[1], group)] = (cells[3], cells[4])
    return rows, problems


def read_owed(path):
    """{(owner, parameter, word)} of the untested words' work list: owner <TAB> parameter <TAB> word; '#' comments."""
    owed = set()
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.split("\t")
        if len(cells) >= 3:
            owed.add((cells[0], cells[1], cells[2]))
    return owed


def test_files(dirs):
    files = []
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for pattern in TEST_GLOBS:
            for p in sorted(d.rglob(pattern)):
                if not (set(p.relative_to(d).parts[:-1]) & TEST_SKIP_DIRS):
                    files.append(p)
    return files


def _schema_job(job):
    return schema_rows(job[0], job[1])


def gather(schema_dir, test_dirs, jobs):
    """(schema rows, owners called, words passed), every file parsed in its own worker."""
    schema_dir = Path(schema_dir)
    schema_files = [(str(p), str(schema_dir)) for p in sorted(schema_dir.rglob("*.json"))
                    if "verify_lanes.d" not in p.parts and "constants" not in p.parts and "adapters" not in p.parts]
    tests = [str(p) for p in test_files(test_dirs)]
    if jobs <= 1:
        found_schema = [schema_rows(*job) for job in schema_files]
        found_tests = [test_rows(p) for p in tests]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            found_schema = list(pool.map(_schema_job, schema_files, chunksize=4))
            found_tests = list(pool.map(test_rows, tests, chunksize=4))
    rows = [r for part in found_schema for r in part]
    owners, words = set(), set()
    for o, w in found_tests:
        owners |= o
        words |= w
    return rows, owners, words


def untested_words(rows, owners, words):
    """The served words of the constructors' and functions' method-like enum parameters that no test passes, sorted:
    [(owner, parameter, word)]. A word passed in any spelling that folds to it is executed; the default word is
    executed when a test calls the owner."""
    passed = {(o, k, fold(w)) for o, k, w in words}
    missing = set()
    for _rel, owner, where, name, _type, spellings, _doc, default in rows:
        if where != "construct":
            continue
        seen_codes = set()
        for word in sorted(spellings):
            if (owner, name, fold(word)) in passed:
                seen_codes.add(repr(spellings[word]))
        for word in sorted(spellings):
            if (owner, name, fold(word)) in passed:
                continue
            if isinstance(default, str) and fold(default) == fold(word) and owner in owners:
                continue
            if repr(spellings[word]) in seen_codes:
                continue  # another spelling of the same code is passed: the body ran (SAME_BODY judges the sharing)
            missing.add((owner, name, word))
    return sorted(missing)


def check(schema_dir, test_dirs, same_body_path, owed_path, jobs, write_owed):
    rows, owners, words = gather(schema_dir, test_dirs, jobs)
    declared, problems = read_same_body(same_body_path)
    used = set()
    groups_declared = 0
    served_words = 0
    for rel, owner, where, name, kind, spellings, doc, _default in rows:
        served_words += len(spellings)
        at = "%s %s%s %s" % (rel, owner, "" if where == "construct" else "." + where, name)
        if kind == "ignored":
            key = (rel, name, "*")
            if declared.get(key, ("", ""))[0] == "read-by-entry":
                used.add(key)
            else:
                problems.append("WORD_UNREAD %s: type \"ignored\" accepts any text at all; serve the words as an enum, "
                                "refuse them, or declare read-by-entry with where the entry reads them" % at)
            continue
        for group in shared_groups(spellings):
            key = (rel, name, "|".join(group))
            star = (rel, name, "*")
            row = declared.get(key)
            if row is None and declared.get(star, ("", ""))[0] == "alias":
                row, key = declared[star], star
            if row is None or row[0] == "read-by-entry":
                problems.append("SAME_BODY %s: %s share one code; run each word's own algorithm, refuse the words that "
                                "have none, or declare the group in %s" % (at, ", ".join(repr(w) for w in group),
                                                                         Path(same_body_path).name))
                continue
            used.add(key)
            groups_declared += 1
            if row[0] == "same-result" and row[1].lower() not in doc.lower():
                problems.append("SAME_BODY_DOC %s: %s are declared same-result but the parameter's doc does not hold "
                                "the sentence %r" % (at, ", ".join(repr(w) for w in group), row[1]))
    for key in sorted(set(declared) - used):
        print("METHOD_WORDS_NOTE %s %s %s: declared, but the schema shares no such code now (remove the row)" % key)
    missing = untested_words(rows, owners, words)
    if write_owed:
        lines = ["# The served method words no test passes (tools/ops/check_method_words.py WORD_UNTESTED): the work",
                 "# list written once by --write-owed. A row is removed when a test passes its word; none is added.",
                 "# owner\tparameter\tword"]
        lines += ["\t".join(row) for row in missing]
        Path(owed_path).write_text("\n".join(lines) + "\n")
        owed = set(missing)
    elif not Path(owed_path).exists():
        print("METHOD_WORDS_OWED_MISSING %s: write it once with --write-owed" % owed_path)
        return 2, len(rows), groups_declared, served_words, 0, problems
    else:
        owed = read_owed(owed_path)
    for row in missing:
        if row not in owed:
            problems.append("WORD_UNTESTED %s %s=%r: no verify test, conformance case or member case passes this "
                            "word" % row)
    for row in sorted(owed - set(missing)):
        problems.append("WORD_OWED_STALE %s %s=%r: a test passes the word now, or it is no longer served; remove "
                        "its row from %s" % (row + (Path(owed_path).name,)))
    return (1 if problems else 0), len(rows), groups_declared, served_words, len(owed), problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--schema", default=str(SCHEMA))
    ap.add_argument("--tests", action="append", default=None)
    ap.add_argument("--same-body", default=str(SAME_BODY))
    ap.add_argument("--owed", default=str(OWED))
    ap.add_argument("--write-owed", action="store_true")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args(argv)
    if not Path(args.schema).is_dir() or not Path(args.same_body).exists():
        print("check_method_words: %s or %s is missing" % (args.schema, args.same_body))
        return 2
    code, params, groups, served, owed, problems = check(args.schema, args.tests or [str(t) for t in TESTS],
                                                         args.same_body, args.owed, max(args.jobs, 1),
                                                         args.write_owed)
    for line in problems:
        print(line)
    print("check_method_words: %d method-like params, %d shared-code groups declared, %d served words, %d owed, "
          "%d problems" % (params, groups, served, owed, len(problems)))
    return code if code else (1 if problems else 0)


if __name__ == "__main__":
    sys.exit(main())
