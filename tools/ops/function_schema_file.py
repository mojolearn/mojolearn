# SPDX-License-Identifier: Apache-2.0
"""tools/ops/function_schema_file.py -- what a function schema file states once (lane w705b, 2026-12-23): its "shared"
words, and (lane w745) the template its functions are rows of.

A file of src/core/schema/functions/*.json may state once what its functions have in common (the methods of one
distribution: the same loc, scale, device and entry in every one):

    "shared": {"function": {<key>: <value>}, "arrays": {<name>: <spec less its name>}, "params": {<name>: <spec>}}

  function  every function of the file has these keys unless it states its own; its "entry" is the shared one with the
            function's own entry keys over it ({"operation": 3})
  arrays,   an entry of a function's "arrays" / "params" that is a string is the shared spec of that name, its "name"
  params    added; an entry {"like": <a shared name>, <key>: <value>} is that spec with these keys over it (lane w765: the
            same argument with another default or another doc)
  more_arrays (lane w844), beside "params", in the shared "function" or in a function: arrays added after the function's own
            (a ufunc's where and out). It goes with the "params" it stands beside: a function that states its own "params"
            has the shared ones' "more_arrays" only where it states them

In such a file a function's "outputs" may be {"like": <a function of the file>} (lane w813): that function's outputs. "shared" may
also state "methods", {<table>: [<method>, ..]}, which several of the file's "objects" have alike (lane w1238, `_object_methods`).

WHAT THE ENTRY READS ON THE DEVICE (lane w889), in a file with "shared" or "template": an array's "device_read" may be the word
"given", every dtype the array has after its own keys are over the shared ones ("dtypes": what is taken without a cast); and a
function's "host_read" names those of its arrays whose numbers are read on the host all the same (one that decides a count or a
shape, one checked by value before the run), which lose the key. A template's row may state "host_read" for all its functions.

A FILE THAT IS A ROW OF A TEMPLATE (lane w745: the 36 further continuous distributions have the same methods with
the same words). The file states

    "template": "stats_continuous", "row": {<the row's words>}, "functions": [{"name": "cdf"}, ..]

and src/core/schema/function_templates/<template>.json the functions, each once. A function of the file is the template's
function of its name with its own keys over it; its "example" is appended to its doc, and its "params", an object
{<param>: <keys>}, are keys over the template's params (lane w777: a word this one distribution refuses). In every text of the template
<<word>> is the row's word, and a list item "<<word*>>" is replaced by the items of the row's list. Beside the row's own
words there are, from its "shapes" ([{"name", "doc"}]): <<call>> ("a, b, "), <<over>> ("a, b, loc and scale"),
<<shapes*>> (their names), <<shape_outputs*>> (one float64 output each), <<held*>> (f0, f1 ..) and <<starts*>> (a fit's
starting guess of each, a whole param).
A template's function names its "group", {"entry", "base", "stride", "ranks", "extents", "dtypes", "slots", "third"}: its
"operation" is relative (base + stride * the row's "code" + operation), and an array with a "slot" gets the request words of
that slot (address slot, rank word ranks + slot, extents from extents + 8 slot, dtype word dtypes + slot); the row's shapes
stand in the group's "slots", the third in the words of "third" where the group states them, the fourth (lane w808) in the
"words" of the group's "fourth", whose "entry" states the longer request's word counts. A group's "tables" (lane w822),
[{"from": <code>, "table": ..}] with rising codes, name the entry table of the rows from each code on in the place of the
group's own: the ranges of core/law_ranges.mojo. A row's "keywords" (whole params less
their pack: levy_stable's parameterization) are params of every function of the row, before device, packed in the group's
"keyword" word.

WHAT THE FUNCTIONS DECLARE TO THE PLANNER (lane w1260). A file may state
    "declares": {"elementwise": [<names>], "repeatable": [<names>]}
the functions of the file that have these keys (tools/ops/gen_function_schema.py FUNCTION_KEYS); a name under "elementwise"
is repeatable too and stands there alone. NAMES, never a word of "shared": a function added to the file declares nothing until
somebody has read it and adds its name. A template's functions state the keys themselves, once for every row; a row's shape
with "along_axis": true (poisson_binom's p, a list of trials along its last axis) takes "elementwise" from all of its functions.

`expand(doc)` writes all of it out, so every reader sees whole functions: tools/ops/gen_function_schema.py (which applies
rule zero to the result), gen_verify_table.py, verify_fixture_cost.py and api_coverage_audit.py read a file through it. A
file with neither is returned as it is. (tools/sabotage_patches_apply_check.py reads only the module and the functions'
names, which a row's file states itself.)

`expand_cases(doc)` does the same for a file of conformance cases (src/capi/tests/function_conformance_<lane>.json) with
"distributions": see there.
"""
import copy
import json
import re
from pathlib import Path

SHARED_KEYS = {"function", "arrays", "params", "methods"}


def _object_methods(doc, tables, found):
    """The objects of a file with their methods written out (lane w1238). shared.methods is {<table>: [<method>, ..]}, the methods
    several classes have alike (scipy.sparse's matrix types); an object's "methods" may then be
        {"table": <a table's name>, "as": {"@own": "csr_array", ..}, "without": [<method names>], "more": [<method>, ..]}
    : the table's methods, less "without", with "more" after them, where every text of a method's "function" and "answers" and of
    its rules' values ("sets") that begins with "@" is what "as" says of it."""
    objects, used = [], set()
    for o in doc.get("objects") or []:
        methods = o.get("methods") if isinstance(o, dict) else None
        if not isinstance(methods, dict):
            objects.append(o)
            continue
        at = "object %s" % o.get("name")
        table, said = tables.get(methods.get("table")), methods.get("as") or {}
        without = list(methods.get("without") or [])
        if set(methods) - {"table", "as", "without", "more"} or not isinstance(table, list) or not isinstance(said, dict):
            found.append("%s: methods is a list, or {\"table\": one of shared.methods, \"as\", \"without\", \"more\"}" % at)
            continue
        used.add(methods["table"])
        unknown = sorted(set(without) - {m["name"] for m in table})
        if unknown:
            found.append("%s: without names no methods of the table: %s" % (at, unknown))
        made = []
        for m in [m for m in table if m["name"] not in without] + list(methods.get("more") or []):
            m = copy.deepcopy(m)
            for where, key in [(m, "function"), (m, "answers")] + [(rule, "value") for rule in m.get("sets") or []]:
                word = where.get(key)
                if isinstance(word, str) and word.startswith("@"):
                    if word not in said:
                        found.append("%s: its method %s says %s, which \"as\" does not" % (at, m["name"], word))
                    where[key] = said.get(word, word)
            made.append(m)
        objects.append(dict(o, methods=made))
    for name in sorted(set(tables) - used):
        found.append("shared.methods %s is used by no object" % name)
    return objects
TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "src" / "core" / "schema" / "function_templates"
TEMPLATE_KEYS = {"note", "frozen", "source", "groups", "function", "array", "arrays", "params", "functions"}
ROW_WORD = re.compile(r"<<(\w+)>>")
ROW_LIST = re.compile(r"^<<(\w+)\*>>$")


def _row_words(row):
    """The words of a template's texts: the row's own and those its shapes give (module note)."""
    shapes = [s["name"] for s in row.get("shapes") or []]
    words = dict(row)
    words["call"] = "".join(s + ", " for s in shapes)
    words["over"] = ", ".join(shapes + ["loc"]) + " and scale"
    words["shapes"] = shapes
    words["held"] = ["f%d" % k for k in range(len(shapes))]
    words["shape_outputs"] = [{"name": s["name"], "kind": "data", "dtype": "F64", "shape": "[...]", "entry": True,
                               "doc": "The estimate of the shape parameter %s (f%d where it is given)." % (s["name"], k)}
                              for k, s in enumerate(row.get("shapes") or [])]
    # (lane w774) a fit's starting guesses of the shapes, by position as SciPy's: the entry's int words 24 .. and floats 5 ..
    # (lane w810: a fourth shape's stand past them, int word 31 and float 11)
    where = "TypeError: mojolearn.stats.%s.fit: %%s must be a number or None, got {repr}" % row.get("name")
    words["starts"] = [{"name": s, "type": "number", "default": None, "none": 0.0, "none_flag_word": 24 + k if k < 3 else 31,
                        "pack": {"float": 5 + k if k < 3 else 11}, "kind_texts": ["", "", where % s, where % s, ""],
                        "stage": "construct", "value": "float|None",
                        "doc": "Where a search starts from for %s; None takes SciPy's own starting estimate." % s}
                       for k, s in enumerate(shapes)]
    return words


def _filled(node, words, found):
    """`node` with the row's words written into every text and list (module note)."""
    if isinstance(node, str):
        def word(match):
            value = words.get(match.group(1))
            if not isinstance(value, (str, int)):
                found.append("the template's <<%s>> is no word of the row" % match.group(1))
                return ""
            return str(value)
        return ROW_WORD.sub(word, node)
    if isinstance(node, dict):
        return {k: _filled(v, words, found) for k, v in node.items()}
    if isinstance(node, list):
        out = []
        for item in node:
            splice = ROW_LIST.match(item) if isinstance(item, str) else None
            if splice is None:
                out.append(_filled(item, words, found))
            elif isinstance(words.get(splice.group(1)), list):
                out += copy.deepcopy(words[splice.group(1)])
            else:
                found.append("the template's <<%s*>> is no list of the row" % splice.group(1))
        return out
    return node


def _slot_words(group, slot, third):
    """The request words of an array in slot `slot` of a group (module note)."""
    if third:
        return copy.deepcopy(group["third"])
    return {"pack": {"address": slot}, "rank_pack": {"int": group["ranks"] + slot},
            "extents_pack": {"int": group["extents"] + 8 * slot}, "dtype_pack": {"int": group["dtypes"] + slot}}


def _device_read(whole, host, found):
    """The function `whole` with its arrays' "device_read" written out: "given" as the array's dtypes, none for the arrays
    named in `host` and in its own "host_read" (module note)."""
    host = list(host) + list(whole.pop("host_read", None) or [])
    arrays = [a for a in whole.get("arrays") or [] if isinstance(a, dict)]
    for name in host:
        if name not in [a.get("name") for a in arrays]:
            found.append("function %s: host_read names %r, which is no array of it" % (whole.get("name"), name))
    for a in arrays:
        if a.get("name") in host:
            a.pop("device_read", None)
        elif a.get("device_read") == "given":
            a["device_read"] = list(a.get("dtypes") or [])


def _templated_function(template, row, own, words, found):
    """The template's function `own["name"]` for the row, `own`'s keys over it (None when the template has none)."""
    source = next((f for f in template["functions"] if f["name"] == own.get("name")), None)
    if source is None:
        found.append("function %s is not one of the template" % own.get("name"))
        return None
    filled = _filled({k: v for k, v in source.items() if k not in ("group", "operation")}, words, found)
    group = template["groups"][source["group"]]
    whole = copy.deepcopy(template.get("function") or {})
    whole.update(filled)
    whole["entry"] = dict(group["entry"], operation=group["base"] + group["stride"] * row["code"] + source["operation"])
    for later in group.get("tables") or []:  # (lane w822) the entry table of the rows from a code on, a library unit each
        if row["code"] >= later["from"]:
            whole["entry"]["table"] = later["table"]
    shapes = {s["name"]: s for s in row.get("shapes") or []}
    slots = group.get("slots") or []
    fourth = group.get("fourth") if len(shapes) > 3 else None
    if len(shapes) > 3 and fourth is None:
        found.append("function %s: the template's group has no words for a fourth shape parameter" % own["name"])
        return None
    if fourth is not None:
        whole["entry"].update(fourth["entry"])
    # (lane w808) the row's own keywords stand before device, in the group's keyword word
    keywords = [dict(copy.deepcopy(k), pack={"int": group["keyword"]}) for k in row.get("keywords") or []]
    if keywords:
        at = whole["signature"].index("device")
        whole["signature"] = whole["signature"][:at] + [k["name"] for k in keywords] + whole["signature"][at:]
        at = whole["params"].index("device")
        whole["params"] = whole["params"][:at] + keywords + whole["params"][at:]
    arrays = []
    for item in whole.get("arrays") or []:
        name = item if isinstance(item, str) else item.get("name")
        if name in shapes:
            k = list(shapes).index(name)
            spec = {"doc": shapes[name]["doc"]}
            at = (copy.deepcopy(fourth["words"]) if k == 3 else
                  _slot_words(group, slots[k], k == 2 and "third" in group))
        else:
            spec = dict((template.get("arrays") or {}).get(name) or {}) if isinstance(item, str) else dict(item)
            if not spec:
                found.append("function %s: the template states no array %r" % (own["name"], name))
                continue
            spec.pop("name", None)
            at = _slot_words(group, spec.pop("slot"), False) if "slot" in spec else {}
        out = {"name": name}
        if not spec.pop("whole", False):
            out.update(_filled(template.get("array") or {}, words, found))
        out.update(at)
        out.update(_filled(spec, words, found))
        arrays.append(out)
    whole["arrays"] = arrays
    params = []
    for item in whole.get("params") or []:
        if isinstance(item, str):
            spec = (template.get("params") or {}).get(item)
            if not isinstance(spec, dict):
                found.append("function %s: the template states no param %r" % (own["name"], item))
                continue
            item = dict({"name": item}, **_filled(spec, words, found))
        params.append(item)
    # (lane w777) the file's own keys over a param of the template: {"params": {"method": {"refused": {..}}}}
    over = own.get("params")
    if isinstance(over, dict):
        known = {p.get("name") for p in params}
        for name in over:
            if name not in known or not isinstance(over[name], dict):
                found.append("function %s: params states keys of %r, which is no param of the template" % (own["name"], name))
        params = [dict(p, **copy.deepcopy(over[p["name"]])) if isinstance(over.get(p.get("name")), dict) else p
                  for p in params]
    whole["params"] = params
    whole.update({k: copy.deepcopy(v) for k, v in own.items()
                  if k != "example" and not (k == "params" and isinstance(v, dict))})
    if own.get("example"):
        whole["doc"] = whole["doc"] + " Example: " + own["example"]
    if any(s.get("along_axis") for s in shapes.values()):
        whole.pop("elementwise", None)  # (lane w1260: an element of the answer reads that whole axis)
    named = [a["name"] for a in arrays]
    _device_read(whole, [s for s in list(row.get("host_read") or []) if s in named], found)
    return whole


def _from_template(doc, found):
    """`doc` with its template written out (module note)."""
    row = doc.get("row")
    path = TEMPLATE_DIR / ("%s.json" % doc["template"])
    if not isinstance(row, dict) or not isinstance(row.get("code"), int) or not path.exists():
        found.append("template names a file of core/schema/function_templates and row its words, with an integer code")
        return {k: v for k, v in doc.items() if k not in ("template", "row")}
    template = json.loads(path.read_text(encoding="utf-8"))
    if not set(template) <= TEMPLATE_KEYS:
        found.append("a template's keys are %s" % ", ".join(sorted(TEMPLATE_KEYS)))
    words = _row_words(row)
    out = {k: v for k, v in doc.items() if k not in ("template", "row", "functions")}
    for key in ("frozen", "source"):
        if key in template and key not in out:
            out[key] = _filled(template[key], words, found)
    if row.get("keywords") and "device" in (out.get("frozen") or {}).get("holds", []):
        holds = out["frozen"]["holds"]
        out["frozen"]["holds"] = holds[:-1] + [k["name"] for k in row["keywords"]] + holds[-1:]
    functions = [_templated_function(template, row, f, words, found) for f in doc.get("functions") or []
                 if isinstance(f, dict)]
    out["functions"] = [f for f in functions if f is not None]
    return out


def _declared(doc, found):
    """`doc` with its "declares" written into its functions (module note)."""
    said = doc["declares"]
    out = {k: v for k, v in doc.items() if k != "declares"}
    if (not isinstance(said, dict) or not said or not set(said) <= {"elementwise", "repeatable"}
            or not all(isinstance(names, list) and names and all(isinstance(n, str) for n in names) for names in said.values())):
        found.append("declares is {\"elementwise\": [names of the file's functions], \"repeatable\": [others of them]}")
        return out
    named = [n for names in said.values() for n in names]
    functions = [f for f in doc.get("functions") or [] if isinstance(f, dict)]
    known = {f.get("name"): f for f in functions}
    for name in sorted({n for n in named if named.count(n) > 1}):
        found.append("declares names %s twice (an elementwise function is repeatable: it stands under elementwise alone)" % name)
    for name in sorted(set(named) - set(known)):
        found.append("declares names %s, which is no function of the file" % name)
    for name in sorted(set(named) & set(known)):
        if {"elementwise", "repeatable"} & set(known[name]):
            found.append("declares names %s, whose own row states it" % name)
    out["functions"] = [f if not isinstance(f, dict) else dict(f, repeatable=True, elementwise=True)
                        if f.get("name") in said.get("elementwise", ()) else dict(f, repeatable=True)
                        if f.get("name") in said.get("repeatable", ()) else f for f in doc.get("functions") or []]
    return out


def expand(doc, problems=None):
    """`doc` with its functions written out, "shared", "template", "row" and "declares" left out. What is wrong is appended to
    `problems` (a list), or raised as a ValueError when none is given."""
    if not isinstance(doc, dict) or not {"shared", "template", "declares"} & set(doc):
        return doc
    found = [] if problems is None else problems
    if "declares" in doc:
        doc = _declared(doc, found)
    if "template" in doc:
        doc = _from_template(doc, found)
    if "shared" not in doc:
        if problems is None and found:
            raise ValueError("; ".join(found))
        return doc
    shared = doc["shared"]
    if not isinstance(shared, dict) or not set(shared) <= SHARED_KEYS or not all(
            isinstance(v, dict) for v in shared.values()):
        found.append("shared is an object of objects: %s" % ", ".join(sorted(SHARED_KEYS)))
        shared = {}
    used = set()
    functions = []
    for f in doc.get("functions") or []:
        if not isinstance(f, dict):
            functions.append(f)
            continue
        common = copy.deepcopy(shared.get("function") or {})
        whole = dict(common, **f)
        if isinstance(common.get("entry"), dict) and isinstance(f.get("entry"), dict):
            whole["entry"] = dict(common["entry"], **f["entry"])
        more = whole.pop("more_arrays", [])
        if "params" in f and "more_arrays" not in f:
            more = []  # (they went with the shared params)
        if more:
            whole["arrays"] = list(whole.get("arrays") or []) + list(more)
        for kind in ("arrays", "params"):
            specs = []
            for item in whole.get(kind) or []:
                if isinstance(item, str):
                    spec = (shared.get(kind) or {}).get(item)
                    if not isinstance(spec, dict) or "name" in spec:
                        found.append("function %s: %s names %r, which shared.%s does not state (a spec without its "
                                     "name)" % (f.get("name"), kind, item, kind))
                        continue
                    used.add((kind, item))
                    item = dict({"name": item}, **copy.deepcopy(spec))
                elif isinstance(item, dict) and "like" in item:
                    # (lane w765) a shared spec with this function's own keys over it (another default, another doc)
                    spec = (shared.get(kind) or {}).get(item["like"])
                    if not isinstance(spec, dict) or "name" in spec:
                        found.append("function %s: %s is like %r, which shared.%s does not state (a spec without its "
                                     "name)" % (f.get("name"), kind, item["like"], kind))
                        continue
                    used.add((kind, item["like"]))
                    own = {k: v for k, v in item.items() if k != "like"}
                    item = dict({"name": item["like"]}, **dict(copy.deepcopy(spec), **own))
                specs.append(item)
            if kind in whole:
                whole[kind] = specs
        _device_read(whole, [], found)
        functions.append(whole)
    stated = {f.get("name"): f.get("outputs") for f in functions if isinstance(f, dict)}
    for f in functions:
        if isinstance(f, dict) and isinstance(f.get("outputs"), dict):
            # (lane w813) the outputs of another function of the file: the constructors of one object
            other = stated.get(f["outputs"].get("like"))
            if set(f["outputs"]) != {"like"} or not isinstance(other, list):
                found.append("function %s: outputs is a list, or {\"like\": a function of the file}" % f.get("name"))
            f["outputs"] = copy.deepcopy(other) if isinstance(other, list) else []
    for kind in ("arrays", "params"):
        for name in shared.get(kind) or {}:
            if (kind, name) not in used:
                found.append("shared.%s %s is used by no function" % (kind, name))
    objects = _object_methods(doc, shared.get("methods") or {}, found)
    if problems is None and found:
        raise ValueError("; ".join(found))
    out = {k: v for k, v in doc.items() if k != "shared"}
    out["functions"] = functions
    if "objects" in doc:
        out["objects"] = objects
    return out


#: where the case files stand (a "located" file names others of them)
CASES_DIR = TEMPLATE_DIR.parents[2] / "capi" / "tests"
#: `expand_cases`: the methods whose own argument is an array, and its name
CASE_POINTS = {"cdf": "x", "sf": "x", "pdf": "x", "logpdf": "x", "logcdf": "x", "logsf": "x", "ppf": "q", "isf": "q",
               "pmf": "k", "logpmf": "k"}
#: the methods with parameters only
CASE_PLAIN = ("mean", "var", "std", "median", "entropy")
#: the words of the other methods' rows
CASE_ROWS = {"moment": 3, "stats": 3, "support": 2, "interval": 4, "rvs": 3, "expect": 3, "nnlf": 4, "fit": 4}
#: the methods that take no distribution parameter of the entry's "at" (nnlf's are in its theta, fit estimates them)
CASE_ALONE = ("nnlf", "fit")
#: stats' outputs by letter
CASE_LETTERS = {"m": "mean", "v": "variance", "s": "skewness", "k": "kurtosis"}


def _case_array(key, data):
    """A float64 case array: a number is a rank-0 one, a list a vector."""
    if isinstance(data, list):
        return {"key": key, "dtype": "F64", "shape": [len(data)], "rows": len(data), "cols": 0, "data": data}
    return {"key": key, "dtype": "F64", "shape": [], "rows": 1, "cols": 0, "data": [data]}


def _case_word(key, value):
    """A keyword's case value: a word of text, a bool, an integer or a number."""
    if isinstance(value, str):
        return {"key": key, "kind": "str", "text": value}
    if isinstance(value, bool):
        return {"key": key, "kind": "bool", "integer": int(value)}
    return {"key": key, "kind": "float", "number": value}


def _case_expect(name, value, tolerance):
    """An expected float64 field: a number a scalar, a list a vector. A tolerance is a number (absolute), or
    {"rtol": relative, "atol": absolute (0 where it is left out)} (lane w831)."""
    many = isinstance(value, list)
    out = {"name": name, "shape": [len(value)] if many else [], "values": value if many else [value]}
    return dict(out, **_tolerance_words(tolerance))


def _is_tolerance(tolerance):
    """A row's tolerance: a number of at least 0, or {"rtol", "atol"} of such."""
    if isinstance(tolerance, dict):
        return bool(tolerance) and not set(tolerance) - {"rtol", "atol"} and all(map(_is_tolerance, tolerance.values()))
    return not isinstance(tolerance, bool) and isinstance(tolerance, (int, float)) and tolerance >= 0


def _tolerance_words(tolerance):
    """A row's tolerance as an expectation's words."""
    if isinstance(tolerance, dict):
        return {"tolerance": tolerance.get("atol", 0), "rtol": tolerance.get("rtol", 0)}
    return {"tolerance": tolerance}


#: a "grid" entry (lane w831, `grid_rows`): the methods over its points x (a discrete law's: over the values k), over its
#: probabilities q, and the plain ones; "sk" is stats' skewness and excess kurtosis
GRID_X = ("pdf", "logpdf", "cdf", "logcdf", "sf", "logsf")
GRID_K = ("pmf", "logpmf", "cdf", "sf")
GRID_Q = ("ppf", "isf")
GRID_PLAIN = ("mean", "var", "entropy")
#: what an answer not filled in yet begins with (the orchestrator puts the reference's in its place, once)
GRID_UNFILLED = "FILL"


def grid_rows(entry, common):
    """The rows (method, row) of `expand_cases` a distribution's "grid" stands for:
        {"x": [points], "k": [whole values, of a discrete law], "q": [probabilities] (the file's where it is left out), "only":
         [methods] (all where it is left out), "rtol": {method: this entry's own}, "answers": {method: [one a point], or one
         number, "sk": [skewness, kurtosis]}}
    `common` is the file's "grid": {"q": [probabilities], "rtol": {method: relative error, "atol_<method>": an absolute one
    beside it}}. A method without an answer is a problem (ValueError), as is an answer that begins with GRID_UNFILLED."""
    grid = entry["grid"]
    answers = grid.get("answers")
    where = "%s %s" % (entry.get("name"), json.dumps(entry.get("at") or {}))
    if set(grid) - {"x", "k", "q", "only", "rtol", "answers"} or ("x" in grid) == ("k" in grid):
        raise ValueError("grid: %s: a grid is {x or k, q, only, rtol, answers}" % where)
    points = GRID_X if "x" in grid else GRID_K
    methods = [m for m in points + GRID_Q + GRID_PLAIN + ("sk",) if m in grid.get("only", points + (
        GRID_Q if "x" in grid else GRID_Q[:1]) + (GRID_PLAIN if "x" in grid else GRID_PLAIN[:2]) + ("sk",))]
    if not isinstance(answers, dict) or any(str(answers.get(m)).startswith(GRID_UNFILLED) for m in methods):
        raise ValueError("grid: %s: its answers are not filled in" % where)
    if set(answers) != set(methods):
        raise ValueError("grid: %s: the answers are %s's" % (where, ", ".join(methods)))
    rows = []
    own = dict(common.get("rtol") or {}, **grid.get("rtol", {}))
    for method in methods:
        tolerance = {"rtol": own[method], "atol": own.get("atol_" + method, 0)}
        if method == "sk":
            rows.append(("stats", ["sk", answers[method], tolerance]))
        elif method in GRID_PLAIN:
            rows.append((method, [answers[method], tolerance]))
        else:
            at = grid.get("q", common.get("q")) if method in GRID_Q else grid["x" if "x" in grid else "k"]
            if len(answers[method]) != len(at):
                raise ValueError("grid: %s: %s has %d answers for %d points" % (where, method, len(answers[method]), len(at)))
            rows.append((method, [at, answers[method], tolerance]))
    return rows


def _nested(data):
    """(shape, the elements in C order) of a number or of nested lists of numbers of one length an axis."""
    if not isinstance(data, list):
        return [], [data]
    inner, flat = [], []
    for k, item in enumerate(data):
        shape, words = _nested(item)
        if k and shape != inner:
            raise ValueError("a nested list has rows of shapes %r and %r" % (inner, shape))
        inner = shape
        flat += words
    return [len(data)] + inner, flat


def _call_array(key, data):
    """One float64 case array of a "calls" row."""
    shape, flat = _nested(data)
    rows = shape[0] if shape else 1
    # (rows / cols are the array's flat view: an array of rank 3 or more is its first extent by the product of the
    # rest, as the hand-written cases of such arrays state it)
    cols = 0
    if len(shape) > 1:
        cols = 1
        for extent in shape[1:]:
            cols *= extent
    return {"key": key, "dtype": "F64", "shape": shape, "rows": rows, "cols": cols, "data": flat}


def _call_value(key, value):
    """One keyword of a "calls" row by its JSON type."""
    if value is None:
        return {"key": key, "kind": "None"}
    if isinstance(value, list):
        return {"key": key, "kind": "numbers", "tuple": value}
    if isinstance(value, int) and not isinstance(value, bool):
        return {"key": key, "kind": "int", "integer": value}
    return _case_word(key, value)


def _call_case(row):
    """One row of a file's "calls" as a case (`expand_cases`); None for a malformed one: a wrong count or kind of parts, no
    answer at all (a case that judges nothing), an empty refusal, a tolerance that is no number of at least 0. A ragged
    nested list raises ValueError."""
    if not isinstance(row, list) or len(row) not in (5, 6) or not isinstance(row[2], dict) \
            or not isinstance(row[3], dict) or not row[4] \
            or not isinstance(row[4], str if len(row) == 5 else dict):
        return None
    if len(row) == 6 and not _is_tolerance(row[5]):
        return None
    arrays = []
    for key, data in row[2].items():
        if isinstance(data, dict) and (set(data) != {"list"} or not isinstance(data["list"], list)):
            return None
        items = data["list"] if isinstance(data, dict) else [data]
        arrays += [_call_array(key, item) for item in items]
    expect = []
    if len(row) == 6:
        for name, answer in row[4].items():
            shape, flat = _nested(answer)
            expect.append(dict({"name": name, "shape": shape, "values": flat}, **_tolerance_words(row[5])))
    return {"function": row[0], "fixture": row[1], "values": [_call_value(k, v) for k, v in row[3].items()],
            "arrays": arrays, "expect": expect, "refusal": row[4] if len(row) == 5 else None}


def expand_cases(doc, problems=None):
    """A case file's "distributions" written out into its "cases" (lane w745). Each entry is
        {"name": "weibull_min", "at": {<parameter>: <value>}, "why": <the derivation>, <method>: [<row>, ..], ..}
    and each row of a method is a case of stats.<name>.<method> at those parameters (CASE_ROWS words, then, where the row
    states its own, a text: the derivation):
        cdf, sf, pdf, logpdf, logcdf, logsf, ppf, isf   [points, answers, tolerance]
        mean, var, std, median, entropy                 [answer, tolerance]
        moment   [order, answer, tolerance]        stats     [letters, [answers], tolerance]
        support  [low, high]                       interval  [confidence, low, high, tolerance]
        rvs      [seed, answer, tolerance]
        expect   [{lb, ub, func, conditional: the ones given}, answer, tolerance]
        nnlf     [theta, x, answer, tolerance]     fit       [data, {<keyword>: value}, {<parameter>: answer}, tolerance],
                 or [data, {<keyword>: value}, <the refusal's text>, 0]
    nnlf and fit are called without the entry's "at" (CASE_ALONE). A tolerance is absolute, or {"rtol": .., "atol": ..}.
    An entry's "grid" (lane w831: an accuracy grid, every method at one set of points) is `grid_rows`'; the file's own
    "grid": {"q": [probabilities], "rtol": {method: relative error}, "why": ..} states what each method is held to.

    A case file's "calls" (lane w765) are written out too: each row is one case of any function,
        [<function>, <the derivation>, {<array>: data}, {<keyword>: value}, {<field>: answer}, tolerance], or
        [<function>, <why>, {<array>: data}, {<keyword>: value}, <the refusal's text>]
    where data and an answer are a number or nested lists (their shape is the lists'), an array given as
    {"list": [data, ..]} is an ARRAY LIST (one array an item under the one key), and a value is a text, a bool, an int, a
    float, null or a list of numbers.

    A case file's "located" (lane w1345) adds, after every other case, the methods of the laws at arrays of loc and scale: their
    answers are derived from the stated ones of the files it names (tools/ops/located_cases.py).
    A file with none of these is returned as it is."""
    if not isinstance(doc, dict) or not {"distributions", "calls", "located"} & set(doc):
        return doc
    found = [] if problems is None else problems
    cases = []
    for row in doc.get("calls") or []:
        try:
            case = _call_case(row)
        except ValueError as problem:
            found.append("calls: %s (%s): %s" % (row[0], row[1], problem))
            continue
        if case is None:
            found.append("calls: a row is [function, why, arrays, values, answers, tolerance] or [function, why, arrays, "
                         "values, refusal]: %s" % (row[0] if isinstance(row, list) and row else row))
        else:
            cases.append(case)
    for d in doc.get("distributions") or []:
        at = [_case_array(k, v) for k, v in (d.get("at") or {}).items()]
        listed = [(method, rows) for method, rows in d.items() if method not in ("name", "at", "why", "grid")]
        counts = "k" in (d.get("grid") or {})  # a discrete law: its points are named k
        if "grid" in d:
            try:
                listed += [(method, [row]) for method, row in grid_rows(d, doc.get("grid") or {})]
            except (KeyError, TypeError, ValueError) as problem:
                found.append(str(problem))
        for method, rows in listed:
            function = "stats.%s.%s" % (d.get("name"), method)
            size = 3 if method in CASE_POINTS else 2 if method in CASE_PLAIN else CASE_ROWS.get(method)
            for row in rows:
                if size is None or not isinstance(row, list) or len(row) not in (size, size + 1):
                    found.append("distributions: %s: a row is %s words and an optional text" % (function, size))
                    continue
                why = row[size] if len(row) > size else d.get("why", "")
                values, arrays, expect, refusal = [], [] if method in CASE_ALONE else list(at), [], None
                if method in CASE_POINTS:
                    key = "k" if counts and CASE_POINTS[method] == "x" else CASE_POINTS[method]
                    arrays.insert(0, _case_array(key, row[0]))
                    expect = [_case_expect("result", row[1], row[2])]
                elif method in CASE_PLAIN:
                    expect = [_case_expect("result", row[0], row[1])]
                elif method == "moment":
                    arrays.insert(0, _case_array("order", row[0]))
                    expect = [_case_expect("result", row[1], row[2])]
                elif method == "stats":
                    values = [{"key": "moments", "kind": "str", "text": row[0]}]
                    expect = [_case_expect(CASE_LETTERS[c], v, row[2]) for c, v in zip(row[0], row[1])]
                elif method == "support":
                    expect = [_case_expect("low", row[0], 0), _case_expect("high", row[1], 0)]
                elif method == "interval":
                    arrays.insert(0, _case_array("confidence", row[0]))
                    expect = [_case_expect("low", row[1], row[3]), _case_expect("high", row[2], row[3])]
                elif method == "expect":
                    for key, value in row[0].items():
                        if key in ("lb", "ub"):
                            arrays.append(_case_array(key, value))
                        else:
                            values.append(_case_word(key, value))
                    expect = [_case_expect("result", row[1], row[2])]
                elif method == "nnlf":
                    arrays = [_case_array("theta", row[0]), _case_array("x", row[1])]
                    expect = [_case_expect("result", row[2], row[3])]
                elif method == "fit":
                    arrays = [_case_array("data", row[0])]
                    values = [_case_word(key, value) for key, value in row[1].items()]
                    if isinstance(row[2], str):
                        refusal = row[2]
                    else:
                        expect = [_case_expect(key, value, row[3]) for key, value in row[2].items()]
                else:  # rvs
                    values = [{"key": "random_state", "kind": "int", "integer": row[0]}]
                    expect = [_case_expect("result", row[1], row[2])]
                cases.append({"function": function, "fixture": why, "values": values, "arrays": arrays,
                              "expect": expect, "refusal": refusal})
    located = []
    if "located" in doc:
        import located_cases  # (it reads the rows through this file's own forms)
        try:
            located = located_cases.located_cases(doc, CASES_DIR, found)
        except (KeyError, TypeError, ValueError, IndexError) as problem:
            found.append("located: %s: %s" % (type(problem).__name__, problem))
    if problems is None and found:
        raise ValueError("; ".join(found))
    out = {k: v for k, v in doc.items() if k not in ("distributions", "calls", "grid", "located")}
    out["cases"] = cases + list(doc.get("cases") or []) + located
    return out
