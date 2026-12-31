#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE EXPECTED CALLS OF THE TYPED FORMS TESTS, FROM THE SCHEMA ALONE.

    python3 tools/ops/gen_expected_calls.py            writes src/capi/tests/stand_in/expected_calls.json
    python3 tools/ops/gen_expected_calls.py --check    rc 1 when that file differs from what the schema gives

Reads ONLY the schema (src/capi/mojolearn_api.json, which tools/ops/gen_member_schema.py writes from
src/core/schema/**) through its own small reader, and writes, for each function and each class the typed forms tests
exercise, the C call that must arrive at the stand-in library: the record's head line, each array's name, how it is
sent (positional or keyword), its rank and the data it is sent with (and so its record line), each value's name, its
kind and the value sent (and so its record line), and the function's declared outputs (the forms the stand-in answers
it in). It imports NOTHING of tools/ops/adapter_templates/ (tools/tests/test_gen_expected_calls.py checks the import
graph): a mistake in the adapter generator's plans can then never reappear in the expectation, it shows as a record
that differs. (tools/ops/method_bodies.py, which says which functions no language exports, reads the manifest alone.)

THE CASE SET: one function per distinct signature shape and one class per distinct shape of settings, the first of
each in manifest order (a shape: the count of positional arrays, a keyword array, the value kinds of the required and
the optional settings, an estimator setting, a class count, several outputs, a RESULT output, a scalar output; and one
function whose array that also takes a number, the schema's "or_number", is given a named number: `numbers`). A
function or class whose required forms are outside the plain ones below is not a case (its forms are the hand-written
forms tests' stub.* cases), nor is a function that is the body of a class's method (no public name to call). Every language's typed test calls EVERY case; a case a language cannot make is listed in
src/capi/tests/stand_in/forms_exclusions.json with its reason, never filtered away.

THE RULES (written into the file's "rules"): the arrays are read by the core BY NAME, so their order is no meaning and
is not checked; array k of a case is sent float64 [1, 2, 3] + 10 k (rank 1) or [[1, 2], [3, 4]] + 10 k (rank 2), so
two arrays never carry the same data (a swapped name shows); each value is sent with a value that differs from its
schema default (so it is sent, and its record line must be there): an int 2 (3 when the default is 2; a first integer
choice otherwise), a float 0.5 (0.25), a bool the negation of its default (true when none), a text its first choice
that is not the default ("a" or "b" without choices), an estimator setting a KMeans made with its defaults.

THE SESSION'S CASES (`session_calls`): the same functions called in an ops Session (each case's "session"), and one
script every language's typed test runs: an estimator made, fitted, asked and read in a session, a member it has not, a
function given an array of the caller's, a function that answers several outputs.

Serial by nature: one read of one JSON file (a second) and one pass over its functions and classes.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from method_bodies import method_bodies  # noqa: E402 (reads the manifest's records alone, and nothing of the templates)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = os.path.join(ROOT, "src", "capi", "mojolearn_api.json")
OUT = os.path.join(ROOT, "src", "capi", "tests", "stand_in", "expected_calls.json")
FACTS = os.path.join(ROOT, "src", "capi", "tests", "stand_in", "language_facts.json")


def language_facts():
    """{language: {fact: value, "reason": text}} of language_facts.json (its "doc" left out); {} without the file."""
    if not os.path.exists(FACTS):
        return {}
    with open(FACTS, encoding="utf-8") as fh:
        facts = json.load(fh)
    return {k: v for k, v in facts.items() if k != "doc"}

#: the value kinds a case sends, and the record's kind word of each
KINDS = {"int": "INT", "float": "FLOAT", "bool": "BOOL", "str": "TEXT", "estimator": "ESTIMATOR"}
#: the routing settings no case sends (the stand-in has one column)
ROUTE_PARAMS = ("device", "numeric_mode", "identical", "mode")
#: the class a state handle setting is made of (with its defaults)
STATE_CLASS = "KMeans"
#: the most cases of each kind
MAX_CASES = 64
#: the class, and its fitted attribute, of the session's script (`session_calls`); the function of several outputs; and
#: the tensors canned.json answers each of its calls with (group "session_function_answer:<path>"), which the next names
SESSION_CLASS = "PCA"
SESSION_ATTRIBUTE = "components_"
SESSION_SEVERAL = "stats.ttest_1samp"
SESSION_IDS = {"made": 11, "fitted": 12, "transform": 13, "fit_transform": 14, "refitted": 15, "attribute": 16,
               "statistic": 21, "pvalue": 22, "df": 23}
#: a setting with one of these marks is not a plain value (a list, a tree, positions, an out= destination, ..)
SETTING_MARKS = ("dst_of", "structured", "list", "bytes", "tree", "positions", "json_text", "named_value", "bools_mask",
                 "adapter_language", "array_block", "adapter_filled", "delivered_by", "python_dict_lift", "held")
#: an array with one of these marks is not a plain array
ARRAY_MARKS = ("list", "named", "sparse_dtype", "held", "held_by", "part_of", "adapter_filled", "variadic")
#: an output with one of these marks is not a plain output
OUTPUT_MARKS = ("text", "nested", "list", "item_list", "positions", "state_family", "split_by",
                "per_item", "one_item_itself", "handle_family")
#: a function with one of these marks is not a case (a result class, a TREE argument, an unpacked handle, ..)
FUNCTION_MARKS = ("c_pending", "entry_omits", "python_unpack", "tree_filled")
#: a class with one of these marks is not a construction case
ESTIMATOR_MARKS = ("c_pending", "constructs", "kwargs", "construct_input", "named_arrays_index", "held",
                   "dict_delivered")
#: the output dtypes the stand-in answers as declared (any other: float64)
OUTPUT_DTYPES = ("F32", "F64", "I32", "I64", "U8", "BOOL", "I8", "I16", "U16", "U32", "U64", "F16", "C64", "C128",
                 "TEXT")


def number(v):
    """`v` as the stand-in's record writes a number: an integral value below 10**17 as its digits ("-0" for -0.0),
    any other as Python's repr (the shortest text that reads back as the same float64)."""
    v = float(v)
    if v == v and abs(v) < 1e17 and v == int(v):
        return "-0" if v == 0 and str(v).startswith("-") else str(int(v))
    return repr(v)


def escaped(text):
    """A text as the record shows it: printable ASCII as is, '\\', '|' and any other byte as \\xNN."""
    out = []
    for b in text.encode("utf-8"):
        out.append(chr(b) if 0x20 <= b < 0x7F and b not in (0x5C, 0x7C) else "\\x%02x" % b)
    return "".join(out)


def kind_of(p):
    """A setting's one plain kind, or None: its declared types without None; "float|int" a float."""
    kinds = [k for k in (p.get("value") or "").split("|") if k and k != "None"]
    if sorted(kinds) == ["float", "int"]:
        return "float"
    if len(kinds) == 1 and kinds[0] in KINDS:
        return kinds[0]
    return None


def value_of(p, kind):
    """The value a case sends for setting `p`: one of its own type that differs from its default, or None."""
    default = p.get("default")
    choices = [c for c in (p.get("choices") or []) if c is not None]
    if kind == "str":
        plain = [c for c in choices if isinstance(c, str) and c and c.isascii() and c.isprintable()
                 and not any(ch in c for ch in "|\\\"'")]
        if choices:
            others = [c for c in plain if c != default]
            return others[0] if others else None
        return "b" if default == "a" else "a"
    if kind == "int":
        ints = [c for c in choices if isinstance(c, int) and not isinstance(c, bool) and c != default]
        if choices:
            return ints[0] if ints else None
        return 3 if default == 2 else 2
    if kind == "float":
        return 0.25 if default == 0.5 else 0.5
    if kind == "bool":
        return not default if isinstance(default, bool) else True
    if kind == "estimator":
        return STATE_CLASS
    return None


def plain_setting(p):
    return not any(p.get(m) for m in SETTING_MARKS) and p.get("name") not in ROUTE_PARAMS


def expect_value(name, kind, value):
    """The record line of a value sent: (head, [parts])."""
    if kind == "int":
        return ["value " + name, ["kind=INT", "integer=%d" % value]]
    if kind == "float":
        return ["value " + name, ["kind=FLOAT", "number=%s" % number(value)]]
    if kind == "bool":
        return ["value " + name, ["kind=BOOL", "number=%d" % (1 if value else 0)]]
    if kind == "estimator":
        return ["value " + name, ["kind=ESTIMATOR"]]
    return ["value " + name, ["kind=TEXT", "text=" + escaped(value)]]


def settings(params, required):
    """(required [(name, kind, value)], optional [(name, kind, value)], one per kind) or None when a required setting
    has no plain form."""
    req, opt, seen = [], [], set()
    for p in params:
        name = p.get("name", "")
        kind = kind_of(p)
        value = value_of(p, kind) if kind is not None and plain_setting(p) else None
        if name in required:
            if value is None:
                return None
            req.append((name, kind, value))
        elif value is not None and kind not in seen and kind != "estimator":
            seen.add(kind)
            opt.append((name, kind, value))
    return req, opt


def array_rank(a):
    """The rank a case sends array `a` at: 2 for a matrix argument, 1 for a vector or any rank, else None."""
    r = a.get("rank")
    if r == 2 or (isinstance(r, list) and 2 in r and 1 not in r):
        return 2
    if r in (1, "any", None) or isinstance(r, list):
        return 1
    return None


def sent_data(rank, k):
    """Array k's data and its sum: float64 [1, 2, 3] + 10 k, or [[1, 2], [3, 4]] + 10 k."""
    if rank == 2:
        data = [[1.0 + 10 * k, 2.0 + 10 * k], [3.0 + 10 * k, 4.0 + 10 * k]]
        return data, sum(sum(r) for r in data)
    data = [1.0 + 10 * k, 2.0 + 10 * k, 3.0 + 10 * k]
    return data, sum(data)


def output_form(o):
    """An output's form as the stand-in answers it, or None when it is not a plain output."""
    kind = o.get("kind", "array")
    if kind not in ("array", "data", "scalar") or any(o.get(m) for m in OUTPUT_MARKS):
        return None
    dtype = o.get("dtype") if o.get("dtype") in OUTPUT_DTYPES else "F64"
    rank = o.get("rank") if o.get("rank") in (1, 2) else 1
    return {"name": o.get("name", ""), "kind": kind, "dtype": dtype, "rank": rank, "sparse": bool(o.get("sparse"))}


def tree_leaf(kind, value):
    """A value as a node of the record's TREE (stand_in.mojo `_tree`)."""
    return {"int": "i%s", "float": "f%s", "bool": "b%s", "str": "t%s"}[kind] % (
        escaped(value) if kind == "str" else number(value))


def session_expect(path, arrays, values, numbers=()):
    """The record lines of the case's function called IN A SESSION (s.fft.rfft(x, n=2)): the call of Session's one
    method, its `function` the path and its `arguments` one mapping that holds every array's name beside a tensor (the
    session's tensor 1 for each) and every value's name beside the value. None where a session does not take the call: an
    array the function writes in place, a model."""
    if any(a["inplace"] and not a["optional"] for a in arrays) or any(k == "estimator" for _n, k, _v, _r in values):
        return None
    return [["value function", ["kind=TEXT", "text=" + path]],
            ["value arguments", ["t%s,#1" % a["name"] for a in arrays if not a["inplace"]]
             # (a number given for an array is the number, or the array that holds it: a session's call binds either)
             + ["t%s,%s" % (n, "" if n in numbers else tree_leaf(k, v)) for n, k, v, _r in values]]]


def session_calls(manifest, functions):
    """THE SESSION'S SCRIPT (module note), or None for a schema without a Session or the class: {"class", "values" (the
    settings given by keyword), "absent" (settings left to the core's default, so never in the record), "made", "fit",
    "transform", "fit_transform", "read" (each the call's record lines), "attribute", "x" (the tensor given), "ids" (what
    the stand-in answers), "refused" {"member", "words"}, "array" {"path", "name", "data", "expect"} (a function given an
    array of the caller's: one node that names it, and the array itself in the call's block), "several" {"path", "array",
    "leading" and "more" (the outputs the answer unpacks into and the others, by name)}}."""
    classes = {e.get("name"): e for e in manifest.get("estimators") or []}
    e, several = classes.get(SESSION_CLASS), None
    if e is None or "Session" not in classes:
        return None
    params = [p for p in e.get("params") or [] if kind_of(p) != "estimator"]
    req, opt = settings(params, {p.get("name") for p in params if p.get("required")})
    values = req + opt
    given = {n for n, _k, _v in values}
    ids = SESSION_IDS

    def call(member, *tensors):
        path = SESSION_CLASS + ("." + member if member else "")
        return [["value function", ["kind=TEXT", "text=" + path]],
                ["value positional", [",".join("#%d" % t for t in tensors)]]]

    for f in manifest.get("functions") or []:
        if f.get("path") == SESSION_SEVERAL:
            several = {"path": SESSION_SEVERAL, "array": next(a["name"] for a in f["arrays"]),
                       "leading": ["statistic", "pvalue"], "more": ["df"]}
    one = next((c for c in functions if c["session"] and [a["rank"] for a in c["arrays"]] == [1]
                and not any(v["required"] for v in c["values"])), None)
    array = None if one is None else {
        "path": one["path"], "name": one["arrays"][0]["name"], "data": one["arrays"][0]["data"],
        "expect": [["value function", ["text=" + one["path"]]], ["value arguments", ["t%s,A0" % one["arrays"][0]["name"]]],
                   ["array", ["rank=1", "shape=3", "sum=" + number(sum(one["arrays"][0]["data"]))]]]}
    return {"class": SESSION_CLASS, "values": [{"name": n, "kind": k, "value": v} for n, k, v in values],
            "absent": [p["name"] for p in params if p["name"] not in given], "x": 1, "ids": ids,
            "made": [["value function", ["kind=TEXT", "text=" + SESSION_CLASS]],
                     ["value arguments", ["t%s,%s" % (n, tree_leaf(k, v)) for n, k, v in values]]],
            "fit": call("fit", ids["made"], 1), "transform": call("transform", ids["fitted"], 1),
            "fit_transform": call("fit_transform", ids["fitted"], 1),
            "attribute": SESSION_ATTRIBUTE, "read": call(SESSION_ATTRIBUTE, ids["refitted"]),
            "refused": {"member": "predict", "words": "'%s' object has no attribute 'predict'" % SESSION_CLASS},
            "array": array, "several": several}


def function_case(f, answering=False, numbers=False):
    """Function `f` of the schema as a case, or None (module note). ANSWERING (`answer_of`): a function whose answer
    is a result class (a mapping or object of its plain outputs, built by each adapter from the fields) is answered by
    the stand-in like any other; it is still no typed case. NUMBERS: each array that also takes one number (the schema's
    "or_number") is given as a named number, 0.5, 1.5, ..; None for a function with no such array."""
    path = f.get("path") or ""
    named = [a["name"] for a in f.get("arrays") or [] if a.get("or_number")] if numbers else []
    if numbers and not named:
        return None
    if path.startswith("stub.") or any(f.get(m) for m in FUNCTION_MARKS) or (
            isinstance(f.get("result_class"), dict) and not answering):
        return None
    if any(p.get("tree") for p in f.get("params") or []):
        return None
    arrays = {a.get("name"): a for a in f.get("arrays") or []}
    if any(a.get("part_of") for a in arrays.values()):
        return None
    params = {p.get("name"): p for p in f.get("params") or []}
    python_required = set(f.get("python_required") or [])
    sent, keyword_sent, required = [], False, set()
    for s in f.get("signature") or []:
        name = s.get("name")
        if s.get("array"):
            a = arrays.get(name)
            if a is None or name in named:
                continue
            positional = (not a.get("optional") and not a.get("none_positional")) or name in python_required
            rank = array_rank(a) if not any(a.get(m) for m in ARRAY_MARKS) else None
            if positional:
                if rank is None:
                    return None
                sent.append((name, "positional", rank))
            elif rank is not None and not keyword_sent:
                keyword_sent = True
                sent.append((name, "keyword", rank))
        else:
            p = params.get(name)
            if p is not None and not p.get("dst_of") and (p.get("required") or name in python_required):
                required.add(name)
    found = settings([p for p in f.get("params") or [] if not p.get("dst_of")], required)
    if found is None:
        return None
    req, opt = found
    outputs = [output_form(o) for o in f.get("outputs") or []]
    if not outputs or any(o is None for o in outputs):
        return None
    values = [(n, k, v, True) for n, k, v in req] + [(n, k, v, False) for n, k, v in opt]
    values += [(n, "float", 0.5 + k, False) for k, n in enumerate(named)]
    shape = ["numbers"] if named else [
             min(sum(1 for s in sent if s[1] == "positional"), 3), keyword_sent, sorted(k for _n, k, _v in req),
             sorted(k for _n, k, _v in opt), any(k == "estimator" for _n, k, _v, _r in values),
             any(p.get("name") in ("n_classes", "classes") for p in f.get("params") or []), len(outputs) > 1,
             any(o["kind"] != "scalar" for o in outputs), any(o["kind"] == "scalar" for o in outputs)]
    case_arrays, expect = [], [["function " + path, []]]
    for k, (name, form, rank) in enumerate(sent):
        data, total = sent_data(rank, k)
        case_arrays.append({"name": name, "send": form, "rank": rank, "data": data, "offset": 10 * k,
                            "optional": bool(arrays[name].get("optional")),
                            # an in-place output (an out= the caller may lend): a language whose stated fact is that
                            # it lends no writable array sends none (language_facts.json, applied per language)
                            "inplace": bool(arrays[name].get("inplace"))})
        expect.append(["array " + name, ["rank=%d" % rank, "shape=" + ("2x2" if rank == 2 else "3"),
                                         "sum=" + number(total)]])
    # (a number given for an array reaches the core among the arrays, an array that holds it)
    expect += [["array " + n, ["sum=" + number(v)]] if n in named else expect_value(n, k, v) for n, k, v, _r in values]
    return {"path": path, "module": f.get("module", ""), "name": f.get("name", ""), "shape": shape,
            "arrays": case_arrays, "numbers": named,
            "values": [{"name": n, "kind": k, "value": v, "required": r} for n, k, v, r in values],
            "outputs": outputs, "expect": expect, "session": session_expect(path, case_arrays, values, named)}


def estimator_case(e):
    """Class `e` of the schema as a construction case, or None (module note)."""
    name = e.get("name") or ""
    if "." in name or any(e.get(m) for m in ESTIMATOR_MARKS):
        return None
    if e.get("routed") is False and e.get("role") not in ("spec", "splitter"):
        return None
    params = [p for p in e.get("params") or []]
    if any(p.get("held") or p.get("delivered_by") or p.get("python_dict_lift") for p in params):
        return None
    required = {p.get("name") for p in params if p.get("required")}
    if any(kind_of(p) == "estimator" for p in params if p.get("name") in required):
        return None
    found = settings([p for p in params if kind_of(p) != "estimator"], required)
    if found is None:
        return None
    req, opt = found
    values = [(n, k, v, True) for n, k, v in req] + [(n, k, v, False) for n, k, v in opt]
    return {"name": name, "shape": [sorted(k for _n, k, _v in req), sorted(k for _n, k, _v in opt)],
            "values": [{"name": n, "kind": k, "value": v, "required": r} for n, k, v, r in values],
            "expect": [["construct " + name, []]] + [expect_value(n, k, v) for n, k, v, _r in values]}


def first_per_shape(cases):
    """The first case of each shape, and of each function or class one case (a function given a number for an array has two
    forms: the next function shows the other)."""
    out, seen = [], set()
    for c in cases:
        key, name = json.dumps(c["shape"], sort_keys=True), c.get("path") or c.get("name")
        if key in seen or (name,) in seen:
            continue
        seen |= {key, (name,)}
        out.append(c)
        if len(out) >= MAX_CASES:
            break
    return out


def answer_of(f):
    """The form the stand-in answers schema function `f` in (every function a case could be made of, not only the
    first of its shape: the typed cases and the hand-written forms tests' calls of the schema's own functions), or
    None."""
    path = f.get("path") or ""
    if function_case(f, answering=True) is None:
        # (only a function a case could be made of: one in another form, e.g. array_reduce's JSON text answer, is
        # left to its refusal, which a forms test reads as "the call reached the core")
        return None
    outputs = []
    for o in f.get("outputs") or []:
        kind = o.get("kind", "array")
        if kind not in ("array", "data", "scalar"):
            return None
        outputs.append({"name": o.get("name", ""), "kind": kind,
                        "dtype": o.get("dtype") if o.get("dtype") in OUTPUT_DTYPES else "F64",
                        "rank": o.get("rank") if o.get("rank") in (1, 2) else 1, "sparse": bool(o.get("sparse"))})
    if not outputs:
        return None
    return {"path": path, "arrays": [{"name": a.get("name", ""), "optional": bool(a.get("optional"))}
                                     for a in f.get("arrays") or []], "outputs": outputs}


def build(manifest):
    served = manifest.get("functions") or []
    # (a class's method body is a public function of no language, or not of Python: its call is the class's method)
    bodies = set(method_bodies(served)) | set(method_bodies(served, class_forms=True))
    functions = first_per_shape([c for f in served if f.get("path") not in bodies
                                 for c in (function_case(f, numbers=True), function_case(f)) if c])
    answers = [a for a in (answer_of(f) for f in manifest.get("functions") or []) if a]
    seen, unique = set(), []
    for a in answers:  # (a path the manifest lists twice is answered once)
        if a["path"] not in seen:
            seen.add(a["path"])
            unique.append(a)
    estimators = first_per_shape([c for c in (estimator_case(e) for e in manifest.get("estimators") or []) if c])
    return {
        "generated": "tools/ops/gen_expected_calls.py from src/capi/mojolearn_api.json (the schema alone); do not edit",
        "schema_hash": manifest.get("schema_hash"),
        "rules": {
            "array_order": "any: the core reads each array by its name, so the record's array lines are matched by "
                           "name and their order is not checked",
            "array_data": "array k of a case: float64 [1, 2, 3] + 10 k (rank 1) or [[1, 2], [3, 4]] + 10 k (rank 2), "
                          "row-major; its record line carries rank, shape and sum",
            "values": "each value differs from its schema default, so it is sent and its record line must be there; "
                      "an estimator setting is a KMeans made with its defaults",
            "head": "the record's first line: 'function <path>' or 'construct <class>'",
            "session": "a function case called in a Session (tensor 1 for every array, every argument by its name): the "
                       "lines of the record of Session's one method that the call is; null: a session takes no such call",
            "session_calls": "the script every language runs in a Session: an estimator made, fitted, asked and read, a "
                             "member refused, an array of the caller's, several outputs",
            "lines": "a record line matches when it equals the head or starts with the head and a space, and holds "
                     "every part",
        },
        "state_class": STATE_CLASS,
        # the stated, reviewed facts about a language that change its expected call (language_facts.json, with their
        # reasons), copied here so every reader takes the case and the fact from this one file
        "language_facts": language_facts(),
        "functions": functions,
        "estimators": estimators,
        "session_calls": session_calls(manifest, functions),
        # every schema function the stand-in answers (its path, arrays and declared outputs): the typed cases' and
        # any other a forms test calls by its real path
        "answers": unique,
    }


def render(manifest):
    return json.dumps(build(manifest), indent=1, sort_keys=False) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    with open(a.manifest, encoding="utf-8") as fh:
        text = render(json.load(fh))
    old = open(a.out, encoding="utf-8").read() if os.path.exists(a.out) else None
    if a.check:
        if old != text:
            print("gen_expected_calls: %s differs from the schema: run python3 tools/ops/gen_expected_calls.py"
                  % os.path.relpath(a.out, ROOT))
            return 1
        print("gen_expected_calls: %s is current" % os.path.relpath(a.out, ROOT))
        return 0
    if old != text:
        tmp = a.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, a.out)
    data = json.loads(text)
    print("gen_expected_calls: %d function cases, %d construction cases, %d answered functions -> %s"
          % (len(data["functions"]), len(data["estimators"]), len(data["answers"]), os.path.relpath(a.out, ROOT)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
