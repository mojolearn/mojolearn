#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A METHOD WORD RUNS WHAT IT NAMES, AND A TEST EXECUTES IT (lane w749, 2026-12-23).

AGENTS.md part 2, "A name runs what it names; a GPU request is never silently served on the CPU" (Andrew, on linprog:
"highs, highs-ds and highs-ipm currently all select the same revised simplex implementation. That is misleading ...
I would require a genuine implementation or an explicit refusal"). This check reads the schema, the one description
of every public parameter (src/core/schema/*.json and functions/*.json), and the tests, and fails on the findings
below.

WHICH PARAMETERS ARE SCANNED (audit w749a): by TYPE. Every parameter whose words the schema serves by spelling (an
"enum", or a "union" / "hook" with a spellings table) is a method-like parameter unless its NAME is on the deny-list
tools/ops/method_words_not_algorithms.tsv, each row with the reason its words are not algorithm words (a metric, a
dtype, a kernel: the word changes what is computed). A parameter with an algorithm NAME (method, solver, algorithm,
..., `is_method_name`) is scanned whatever its type. So an enum under a name nobody thought of is scanned until
someone writes why it is not an algorithm word; before, an allow-list of names decided, and a method-like enum under
another name was never looked at.

WHAT COUNTS AS EXECUTED (audit w749a): a word is executed only by a call that RAN. A case is read in order
(`_estimator_case`): a word given by "construct" or "set_params" counts when a later call with a "method" expects no
refusal; a word that is set and then only refused does not (before, a refusal test of algorithm='kd_tree' counted as
the test that executes 'kd_tree').

  SAME_BODY  two words of one `method`-like parameter that the schema gives ONE code (so one body runs for both)
             unless tools/ops/method_words_same_body.tsv declares the group, with its class:
               alias          the reference's own second spelling of one algorithm ('nm' and 'nelder-mead'); a group
                              "*" declares every shared-code group of that file and parameter an alias
               same-result    two algorithm names, one body, where the result is defined by the mathematics and not
                              by the algorithm; the row's sentence must stand in the parameter's "doc" (compared
                              without case), so the user is told in one plain sentence. Words that keep a code each
                              (read for the reference's own checks) and share one body are declared the same way
               chosen-elsewhere  the words pack one code because another parameter and the word's own refusal rules
                              choose the body (Ridge's solver with `positive`)
             Words that differ only by case, '-', '_' or a space are one word; 'auto' and None are the library's
             choice and never count. A form that refuses its words ("text" on a union form, "refused") is not served
             and never counts.
  WORD_UNREAD  a `method`-like parameter of type "ignored" (the schema checks nothing: any text at all is accepted)
             unless the same file lists it with the class
               read-by-entry  the family's own entry reads and checks the word (the row says where)
  WORD_UNTESTED  a served word of a `method`-like enum parameter of a function or of an estimator's constructor that
             no test passes: a verify test (src/core/schema/verify_lanes.d/*.json, or a function row's own
             "conformance": {"verify"}), a C conformance case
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

import function_schema_file

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "src" / "core" / "schema"
TESTS = [ROOT / "src" / "core" / "schema" / "verify_lanes.d", ROOT / "src" / "capi" / "tests"]
SAME_BODY = ROOT / "tools" / "ops" / "method_words_same_body.tsv"
OWED = ROOT / "tools" / "ops" / "method_words_untested.tsv"
NOT_ALGORITHMS = ROOT / "tools" / "ops" / "method_words_not_algorithms.tsv"

#: the parameter names that choose an algorithm (a name ending _algorithm or _solver is one too: fit_algorithm,
#: transform_algorithm, neighbors_algorithm, eigen_solver, svd_solver, tr_solver)
METHOD_LIKE = {"method", "solver", "algorithm", "lapack_driver", "driver", "svd_method", "path_method", "selection"}
SAME_BODY_CLASSES = {"alias", "same-result", "chosen-elsewhere", "read-by-entry"}
#: the methods that only keep the objects they are handed: those run with the object's next call (`_estimator_case`)
HOLDING = {"configure"}
#: the test files this check reads under a tests directory
TEST_GLOBS = ("*.json",)
#: directories of a tests directory that hold no case (generated tables, a stand-in's answers)
TEST_SKIP_DIRS = {"stand_in", "cross_language"}


def is_method_name(name):
    """A name that chooses an algorithm whatever the parameter's type (the WORD_UNREAD rule reads it: a parameter of
    type "ignored" has no words to scan)."""
    return isinstance(name, str) and (name in METHOD_LIKE or name.endswith(("_algorithm", "_solver")))


def is_method_like(param, denied=frozenset()):
    """Whether a schema parameter is scanned (audit w749a: BY TYPE, so a method-like enum under a name nobody listed
    is scanned too). Scanned: every parameter whose words the schema serves by spelling (type "enum", or a "union" /
    "hook" with a spellings table) unless its NAME is on the deny-list of enums that are not algorithm words
    (tools/ops/method_words_not_algorithms.tsv: a metric, a dtype, a boundary mode: the word changes WHAT is
    computed, so two spellings on one code are the reference's aliases of one quantity); and every parameter with an
    algorithm name (`is_method_name`), whatever its type. A new enum is therefore scanned until someone writes why
    it is not an algorithm word."""
    name = param.get("name")
    if not isinstance(name, str):
        return False
    if is_method_name(name):
        return True
    if name in denied:
        return False
    return param.get("type") in ("enum", "union", "hook") and bool(served_spellings(param))


def read_not_algorithms(path):
    """The deny-list: {name} of the enum parameters whose words are not algorithm words; name <TAB> reason, '#'
    comments. A missing file is an empty list (every enum is scanned)."""
    names = set()
    if path is None or not Path(path).exists():
        return frozenset()
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cells = [c.strip() for c in line.split("\t")]
        if len(cells) >= 2 and cells[0] and cells[1]:
            names.add(cells[0])
    return frozenset(names)


def fold(word):
    """One word for spellings that differ only by case, '-', '_' or a space."""
    return "".join(ch for ch in word.lower() if ch not in "-_ ")


def served_spellings(param):
    """{word: code} of the words a parameter serves: its "spellings", and those of every union form that does not
    refuse ("text" on a form is its refusal). Refused words ("refused") are not served, nor (lane w768) is a word its
    own row refuses whatever else is given: a "refuse_when" whose whole condition is {"param": "@self", "in": [words]}
    (PCA's power_iteration_normalizer 'LU', until lane w840 served it); a condition that reads another parameter too leaves the word served."""
    served = {}
    if isinstance(param.get("spellings"), dict):
        served.update(param["spellings"])
    for form in param.get("forms") or []:
        if isinstance(form, dict) and isinstance(form.get("spellings"), dict) and "text" not in form:
            served.update(form["spellings"])
    for word in param.get("refused") or {}:
        served.pop(word, None)
    for rule in param.get("refuse_when") or []:
        when = rule.get("if") if isinstance(rule, dict) else None
        if isinstance(when, dict) and set(when) == {"param", "in"} and when["param"] == "@self":
            for word in when["in"]:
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


def schema_rows(path, base, denied=frozenset()):
    """The method-like parameters of one schema file: [(file, owner, where, name, type, spellings, doc, default)].
    `owner` is the public name a test calls (an estimator's class, a function's path) and `where` "construct" for an
    estimator's own parameter or a function's, else the method's name. `denied`: `read_not_algorithms`' names.

    Lane w777: a file's "shared" parameters and a template's are written out first (function_schema_file.expand, as
    gen_function_schema.py reads them). Before, a function that names its parameter ("center") instead of stating it
    was passed over, and the words of levene, binned_statistic, the sparse solvers and every distribution's fit were
    never looked at. What is wrong in such a file is gen_function_schema.py's finding, not this check's."""
    try:
        doc = function_schema_file.expand(json.loads(Path(path).read_text()), [])
    except (OSError, ValueError):
        return []
    rel = str(Path(path).relative_to(base))
    rows = []

    def take(owner, where, params):
        for p in params or []:
            if isinstance(p, dict) and is_method_like(p, denied):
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


def _given_words(spec):
    """{key: word} of the text values one "construct" / "set_params" / "params" / "values" gives: a mapping
    {key: word}, or a list of {"param" | "key": k, "value" | "text": w}."""
    given = {}
    if isinstance(spec, dict):
        for k, w in spec.items():
            if isinstance(k, str) and isinstance(w, str):
                given[k] = w
    elif isinstance(spec, list):
        for item in spec:
            if isinstance(item, dict):
                k = item.get("key", item.get("param"))
                w = item.get("text", item.get("value"))
                if isinstance(k, str) and isinstance(w, str):
                    given[k] = w
    return given


def _refuses(node):
    """A case, a test or a call that expects a refusal: it executes nothing."""
    return bool(node.get("refusal")) or bool(node.get("expect_refusal"))


def _estimator_case(node, owners, words):
    """One estimator case (a member case of src/capi/tests/member_cases_*.json or a verify test): the words that were
    in force when a call RAN. The case is walked in order: "construct" and a top-level "set_params" give the first
    words, a call's "set_params" replaces them, {"make": {...}, "as": "$name"} makes another object with its own
    words, and a call with a "method" (on the case's object, or "on" a made one) that expects no refusal executes
    that object's words. A word set and then only refused (the fit that follows it expects a refusal) is NOT
    executed: a refusal test never counts as coverage of the word it refuses. A test with no "calls" runs its
    estimator's fit (the verify tests' default), unless it expects a refusal.

    Lane w768: a call of the case may also be a public FUNCTION ({"function": "optimize.root", "values": [...]}: the
    verify tests that capture a program in a Session and hand it to the function) and executes that function's words
    unless it is refused; {"make": "SGD", "values": [...], "as": "$opt"} is the other form of making an object (a
    path with a dot, "Sequential.load", is itself the call); and an object handed to a call that runs ({"ref":
    "$opt"} among its values) runs with it.

    Lane w768a, three false passes closed: an object handed to a call that only KEEPS it (`HOLDING`: a Session's
    `configure` takes the optimizer and the loss) has not run until that Session runs another call; a call on a name
    the case never made (an array or a fitted part another call answered) is no run of the case's own object, and
    set_params on one changes nobody's words; a loaded or cloned object is an object of its own ({"load": ...,
    "as": "$l"}: words nobody gave; {"clone": true, "on": "$x", "as": "$c"}: its original's). "$self" is the case's
    object; a case without an "estimator" has none and only makes its own."""
    owner = node.get("estimator")
    objects = {}
    if isinstance(owner, str):
        own = dict(_given_words(node.get("construct")))
        own.update(_given_words(node.get("set_params")))
        objects[""] = objects["$self"] = (owner, own)
    held = {}

    def ran(name):
        if name not in objects:
            return
        obj_owner, given = objects[name]
        owners.add(obj_owner)
        for k, w in given.items():
            words.add((obj_owner, k, w))
        for other in held.pop("" if name == "$self" else name, []):
            ran(other)

    if _refuses(node):
        return
    # lane w777: a loopback verify test's "peer" ({"estimator": "Worker", "construct": .., "method": "run"}) is another
    # object that runs its method beside the test's own calls (core/core_verify.mojo `_run_with_peer`); lane w782: it
    # runs with the first call that runs, so beside refused calls alone it has run nothing
    peer = node.get("peer")
    if isinstance(peer, dict) and isinstance(peer.get("estimator"), str) and isinstance(peer.get("method"), str):
        objects["$peer"] = (peer["estimator"], dict(_given_words(peer.get("construct"))))
        held.setdefault("", []).append("$peer")
    # audit w1054a: the parts a verify test makes beside its object ("make": [{"estimator", "construct"}, ..]) and hands to
    # its construction ("refs": {param: index or indexes}: GEE's cov_struct) run with the object's first call that runs
    parts = node.get("make")
    refs = node.get("refs")
    if isinstance(parts, list) and isinstance(refs, dict):
        for at in refs.values():
            for k in at if isinstance(at, list) else [at]:
                part = parts[k] if type(k) is int and 0 <= k < len(parts) else None
                if isinstance(part, dict) and isinstance(part.get("estimator"), str):
                    objects["$make:%d" % k] = (part["estimator"], dict(_given_words(part.get("construct"))))
                    held.setdefault("", []).append("$make:%d" % k)
    calls = node.get("calls")
    if not isinstance(calls, list):
        ran("")
        return
    for call in calls:
        if not isinstance(call, dict):
            continue
        made = call.get("make")
        if isinstance(made, dict) and isinstance(made.get("estimator"), str):
            objects[str(call.get("as", ""))] = (made["estimator"], dict(_given_words(made.get("construct"))))
            continue
        if isinstance(made, str):
            objects[str(call.get("as", ""))] = (made, dict(_given_words(call.get("values"))))
            if "." in made and not _refuses(call):
                ran(str(call.get("as", "")))
            continue
        if isinstance(call.get("load"), str):
            loaded = call.get("estimator", owner)
            if not _refuses(call) and isinstance(call.get("as"), str) and isinstance(loaded, str):
                objects[call["as"]] = (loaded, {})
            continue
        if call.get("clone") is True:
            source = objects.get(str(call.get("on", "")))
            if source is not None and isinstance(call.get("as"), str):
                objects[call["as"]] = (source[0], dict(source[1]))
            continue
        if not _refuses(call):
            values = call.get("values")
            for item in values if isinstance(values, list) else []:
                if isinstance(item, dict) and isinstance(item.get("ref"), str) and item["ref"] in objects:
                    if call.get("method") in HOLDING:
                        keeper = str(call.get("on", ""))
                        held.setdefault("" if keeper == "$self" else keeper, []).append(item["ref"])
                    else:
                        ran(item["ref"])
        if isinstance(call.get("function"), str):
            if not _refuses(call):
                owners.add(call["function"])
                _function_words(call, call["function"], words)
            continue
        target = str(call.get("on", ""))
        if "set_params" in call and target in objects:
            objects[target][1].update(_given_words(call["set_params"]))
        if isinstance(call.get("method"), str) and call["method"] not in HOLDING and not _refuses(call):
            ran(target)
            if call["method"] == "function" and target in objects and objects[target][0] == "Session":
                _node_words(call, owners, words)


def _node_words(call, owners, words):
    """The words of a public function that a Session runs as a node of its program (lane w1221): Session.function's values
    are the texts "function", the path, and "arguments", the call's named arguments as JSON. Before, the words of
    functions that a verify test can call in this form alone (sde.sdeint, dde.solve_dde_vjp: their equations are
    programs, their arrays tensors) were reported as passed by no test.

    A path is a function's when no part of it begins with a capital: "PCA", "PCA.fit" and what holds "@new" or
    "@state" are an estimator's nodes, which run nothing until a later one fits them, and are not read. An argument given
    by position has no name here and is not read either: such a word stays reported, never passed."""
    given = _given_words(call.get("values"))
    path = given.get("function", "")
    if "." not in path or any(part[:1].isupper() for part in path.split(".")):
        return
    try:
        arguments = json.loads(given.get("arguments", "{}"))
    except ValueError:
        return  # (tools/ops/check_verify_test_words.py's finding)
    if not isinstance(arguments, dict) or "@new" in arguments or "@state" in arguments:
        return
    owners.add(path)
    for k, w in _given_words(arguments).items():
        words.add((path, k, w))


def _function_words(node, owner, words):
    """The texts a function's case gives, anywhere under it: {"key" | "param": k, "text" | "value": w} items and the
    items of a "values" / "params" / "construct" mapping. A part of the case that expects a refusal is skipped. An item
    is read no deeper (lane w768a): a word inside one argument's own value (an options dict's 'method') is not the
    function's parameter of that name."""
    if isinstance(node, list):
        for item in node:
            _function_words(item, owner, words)
        return
    if not isinstance(node, dict) or _refuses(node):
        return
    if isinstance(node.get("key", node.get("param")), str):
        for k, w in _given_words([node]).items():
            words.add((owner, k, w))
        return
    for name in ("values", "params", "construct"):
        if isinstance(node.get(name), dict):
            for k, w in _given_words(node[name]).items():
                words.add((owner, k, w))
    for value in node.values():
        _function_words(value, owner, words)


def test_rows(path):
    """What one test file EXECUTES: (owners called, {(owner, key, word)}). An estimator's case or verify test is
    read by `_estimator_case` (in order, a refused call executes nothing). A function's case or test (a dict with
    "function") gives the texts of its "values" / "params" / "construct" unless it expects a refusal. Anything else
    is walked for those two shapes.

    Lane w777: a conformance file's "calls" and "distributions" rows are written out into cases first
    (function_schema_file.expand_cases, as gen_function_schema.py reads them). Before, the ten stats files of rows ran
    every word they name and passed none here: the rows are lists, and the file's own "calls" key read as one
    estimator case of nothing. A malformed row is gen_function_schema.py's finding, not this check's."""
    try:
        doc = function_schema_file.expand_cases(json.loads(Path(path).read_text()), [])
    except (OSError, ValueError):
        return set(), set()
    owners, words = set(), set()

    def walk(node):
        if isinstance(node, list):
            for item in node:
                walk(item)
            return
        if not isinstance(node, dict):
            return
        # lane w768a: a member case may name no estimator and make its objects itself; read as loose dicts, each
        # {"make": {"estimator": ..., "construct": ...}} of it counted as run, whatever its calls did
        if isinstance(node.get("estimator"), str) or isinstance(node.get("calls"), list):
            _estimator_case(node, owners, words)
            return
        if isinstance(node.get("function"), str):
            if _refuses(node):
                return
            owner = node["function"]
            owners.add(owner)
            _function_words(node, owner, words)
            return
        for value in node.values():
            walk(value)

    walk(doc)
    return owners, words


def schema_test_rows(path):
    """What a function schema file's own verify cases EXECUTE (lane w768): a function row's "conformance": {"verify":
    {"values": [...]}} is a core verify test (tools/ops/gen_verify_table.py), read as a function's case is:
    (owners called, {(owner, key, word)})."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return set(), set()
    owners, words = set(), set()
    if not isinstance(doc, dict):
        return owners, words
    module = doc.get("module") if isinstance(doc.get("module"), str) else ""
    for f in doc.get("functions") or []:
        entry = f.get("conformance") if isinstance(f, dict) else None
        verify = entry.get("verify") if isinstance(entry, dict) else None
        if isinstance(verify, dict) and isinstance(f.get("name"), str) and not _refuses(verify):
            owner = (module + "." if module else "") + f["name"]
            owners.add(owner)
            _function_words(verify, owner, words)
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
    return schema_rows(job[0], job[1], job[2])


def gather(schema_dir, test_dirs, jobs, denied=frozenset()):
    """(schema rows, owners called, words passed), every file parsed in its own worker."""
    schema_dir = Path(schema_dir)
    schema_files = [(str(p), str(schema_dir), denied) for p in sorted(schema_dir.rglob("*.json"))
                    if "verify_lanes.d" not in p.parts and "constants" not in p.parts and "adapters" not in p.parts]
    tests = [str(p) for p in test_files(test_dirs)]
    if jobs <= 1:
        found_schema = [schema_rows(*job) for job in schema_files]
        found_tests = [test_rows(p) for p in tests] + [schema_test_rows(job[0]) for job in schema_files]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            found_schema = list(pool.map(_schema_job, schema_files, chunksize=4))
            found_tests = list(pool.map(test_rows, tests, chunksize=4))
            found_tests += list(pool.map(schema_test_rows, [job[0] for job in schema_files], chunksize=4))
    rows = [r for part in found_schema for r in part]
    owners, words = set(), set()
    for o, w in found_tests:
        owners |= o
        words |= w
    return rows, owners, words


def untested_words(rows, owners, words, declared=None):
    """The served words of the constructors' and functions' method-like enum parameters that no test passes, sorted:
    [(owner, parameter, word)]. A word passed in any spelling that folds to it is executed; the default word is
    executed when a test calls the owner (conformance_cases.py writes a "default settings" case of every function and
    estimator, which gives no optional word).

    Lane w782, two false passes closed. Words declared "chosen-elsewhere" (`declared`, `read_same_body`'s rows) share a
    code but not a body: RidgeClassifier's 'lbfgs' run is no run of 'cholesky', so each of them is passed itself (by
    name or as the default). And a passed text that is another served word of another code (two words that differ by
    case alone) is not this word."""
    passed = {}
    for o, k, w in words:
        passed.setdefault((o, k, fold(w)), set()).add(w)
    missing = set()
    for rel, owner, where, name, _type, spellings, _doc, default in rows:
        if where != "construct":
            continue
        own_body = set()
        for (file, parameter, group), row in (declared or {}).items():
            group_words = set(spellings) if group == "*" else set(group.split("|"))
            if (file, parameter) == (rel, name) and row[0] == "chosen-elsewhere" and group_words <= set(spellings):
                own_body |= group_words

        def ran(word):
            code = repr(spellings[word])
            return any(repr(spellings.get(w, spellings[word])) == code for w in passed.get((owner, name, fold(word)), ())) \
                or (isinstance(default, str) and owner in owners and fold(default) == fold(word)
                    and repr(spellings.get(default, spellings[word])) == code)

        tested = {word for word in spellings if ran(word)}
        # another spelling of the same code is passed: the body ran (SAME_BODY judges the sharing)
        seen_codes = {repr(spellings[word]) for word in tested}
        for word in spellings:
            if word not in tested and (word in own_body or repr(spellings[word]) not in seen_codes):
                missing.add((owner, name, word))
    return sorted(missing)


def check(schema_dir, test_dirs, same_body_path, owed_path, jobs, write_owed, not_algorithms_path=None):
    rows, owners, words = gather(schema_dir, test_dirs, jobs, read_not_algorithms(not_algorithms_path))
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
        # lane w768a: words with codes of their own that one body answers (the entry reads the code for the reference's
        # checks only: eigh's LAPACK drivers) are declared by the same row, and the doc must say it as well
        for key, row in declared.items():
            if key[:2] != (rel, name) or row[0] != "same-result" or key[2] == "*":
                continue
            group = key[2].split("|")
            if not all(w in spellings for w in group) or len({repr(spellings[w]) for w in group}) < 2:
                continue
            used.add(key)
            groups_declared += 1
            if row[1].lower() not in doc.lower():
                problems.append("SAME_BODY_DOC %s: %s are declared same-result but the parameter's doc does not hold "
                                "the sentence %r" % (at, ", ".join(repr(w) for w in group), row[1]))
    for key in sorted(set(declared) - used):
        print("METHOD_WORDS_NOTE %s %s %s: declared, but the schema shares no such code now (remove the row)" % key)
    missing = untested_words(rows, owners, words, declared)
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
    ap.add_argument("--not-algorithms", default=str(NOT_ALGORITHMS))
    ap.add_argument("--write-owed", action="store_true")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args(argv)
    if not Path(args.schema).is_dir() or not Path(args.same_body).exists():
        print("check_method_words: %s or %s is missing" % (args.schema, args.same_body))
        return 2
    code, params, groups, served, owed, problems = check(args.schema, args.tests or [str(t) for t in TESTS],
                                                         args.same_body, args.owed, max(args.jobs, 1),
                                                         args.write_owed, args.not_algorithms)
    for line in problems:
        print(line)
    print("check_method_words: %d method-like params, %d shared-code groups declared, %d served words, %d owed, "
          "%d problems" % (params, groups, served, owed, len(problems)))
    return code if code else (1 if problems else 0)


if __name__ == "__main__":
    sys.exit(main())
