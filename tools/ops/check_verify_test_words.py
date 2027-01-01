#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_verify_test_words.py -- what a verify test's own words already show to be wrong, read before any run
(lane w939, 2026-12-26: round r47 spent a rented machine finding 97 refused and 13 wrong verify tests, most of them written
in a form the product refuses or with a stated value nobody derived).

    python3 tools/ops/check_verify_test_words.py                 every test; rc 1 when one is refused
    python3 tools/ops/check_verify_test_words.py --list FILE     the refusals as "test <TAB> check <TAB> why", rc 0
    python3 tools/ops/check_verify_test_words.py --shrink        delete from ALLOW the names that need no line any more

tools/ops/gen_verify_table.py runs the same checks (`tree_problems`) before it writes a table, so a test they refuse stops the
generation. Read: core/schema/verify_lanes.json and verify_lanes.d/*.json as written, the manifest capi/mojolearn_api.json
with the internal estimators, and the functions' schema (for which outputs a setting leaves out). No product code runs.

THE CHECKS (the word each refusal is listed under):
  output        an output a test names is one the function or method answers: a named expectation of the call it judges, a
                field an "also" keeps, a field a later array reads, "outputs#i" of a function node below the number of tensors
                the function can answer. The rule for names is tools/ops/conformance_cases.py `_has_output`. A value that is
                an earlier answer's text names a text, and what a call states of its own outputs is of their form (numbers
                of numbers, a text of a text, nothing of a state).
  argument      an argument's key is one the callee takes, and none is given twice (earlier answers given under one key join
                into one list: `_append_product` of core/verify_run.mojo; an array list's items share its key, and so do a
                tuple's, a boosting's eval_set or a network's validation_data, handed to a step or not). A function
                node's arguments are read out of their JSON text; a required argument it leaves out, more positions than the
                function has, and a list of shards that is no list of lists are refused under this word too.
  input         every "@input" / "@value" of a function node is below the count of inputs given, and every input is named
  state         the "@state" of an estimator's node is a tensor an estimator's node (or a function that answers one) made
  derivation    a stated number says how it was worked out: an "expect_source", or a note that names an outside source or shows
                the arithmetic (DERIVED). The tests that did not when this check was written are in ALLOW, with their count:
                a new name is refused, and so is a line whose test has its derivation now, so the list only shrinks.
  session       a gradient call runs on a recording session, a capture or a loaded program on an inference session
  judged        a list of expectations judges ONE call, the first digested one that makes no state: two lists of leading
                values that are not the same call's are refused
  order         a list of arrays that ends a method's block is read by position: each optional array declared before it is
                given or marked absent
  dtype         a tensor a function node answered is of a type the argument it is given for takes
  precondition  the references' own refusals that literal values decide: a spline's degree below its points, a derivative's
                order below the degree, folds that no class can fill

A REPORT, NOT A CHECK (lane w1349): a line "LEADJUDGED <test>: ..", which refuses nothing, changes no return code and has no
list of accepted names. A test's own "expect" judges its FIRST digested call that makes no state (core/verify_run.mojo
`_calls_digest`, `lead_judged`), and authors have meant the last. Where the names differ, `output` refuses the test; where a
later digested call answers the same names and states nothing, this tool CANNOT KNOW which call was meant, so it says so for a
human to read: the expect is right where it is, or it moves onto the later call ("expect" in that call, each output by name).
A line is not a finding. The tests whose first digested call has an expect of its own as well come first: there the test's
own was most often of a later call. Where the data decides an output's name, only a declared name counts as the same.

A test that expects a refusal (its "expect_refusal", or a call's "refusal") is left alone but for `derivation`: a wrong form
may be what it tests. A form this reading does not know (a class the call decides, a value given as a tree) is never
refused.

PARALLEL PLAN: a file is a unit, checked by a pool of one process a core (never more than the files). A process holds the
manifest without its docs and one file, some tens of megabytes. The one thing no file decides, the derivation list, is
compared after the join.
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conformance_cases as CC  # noqa: E402  (tools/ops: the one rule of an output's name)

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SCHEMA = SRC / "core" / "schema"
MANIFEST = SRC / "capi" / "mojolearn_api.json"
INTERNAL = SRC / "capi" / "tests" / "internal_estimators.json"
ALLOW = Path(__file__).resolve().parent / "check_verify_test_words_allow.txt"
#: the most names ALLOW may ever hold: what the tree had when the check was written. Lower it with the list, never raise it
ALLOW_MOST = 284

#: the words that name an outside source of a stated value (gen_verify_table.py reads them for its listing too)
OUTSIDE_WORDS = ("scikit-learn", "sklearn", "scipy", "numpy", "statsmodels", "lifelines", "pandas", "pytorch",
                 "torch.", "xgboost", "lightgbm", "docstring", "by hand", "hand calculation", "hand-computed",
                 "computed by hand", "definition", "formula", "closed form", "closed-form", "analytic",
                 "textbook", "reference implementation", "worked example", "the paper", "oracle fixture",
                 # lane w1035: SHA-256's published examples (cross_vendor.state_hash's case)
                 "fips 180")
#: a note that derives its value: one of those words, or an operation between two numbers written out ("(6 - 2) / 2", "1/3")
DERIVED = re.compile("|".join(re.escape(w) for w in OUTSIDE_WORDS) + r"|\d\)?\s[-+*/^]\s\(?-?\d|\d/\d", re.I | re.A)

#: the two fields a call's warnings ride on, which no schema declares (core/result_array.mojo RESULT_NOTICES,
#: RESULT_NOTICE_CATEGORIES)
RESERVED_FIELDS = {CC.NOTICES, "notice_categories"}
#: the parts of a sparse answer, which a method answers under these names whatever its schema calls the answer
SPARSE_PARTS = {"data", "indices", "indptr", "shape"}
#: the marks of an output that is as many fields or tensors as its data says
OPEN_OUTPUT = ("list", "named", "per_output", "per_item", "pairs", "parts", "split_by", "state_family", "core_nested",
               "core_unknown", "core_words")
FIELD = re.compile(r"^field:(.+?)(?:#(\d+))?$")

#: Session's methods that read or make a gradient (autograd/ops_api.mojo: "needs a recording session"), and those that
#: capture, load or run a program or step a generation ("takes an inference session")
RECORDING = {"backward", "grad", "grad_tensor", "gradient_report", "vjp", "jvp", "hvp", "zero_grad", "step"}
INFERENCE = {"capture", "run", "load_program", "load_training", "load_partitioned", "load_distributed", "load_control",
             "lm_pick", "lm_alive"}
#: Session's methods whose answers may stand for an estimator's state besides a function node's
MAY_ANSWER_STATE = {"function", "run", "checkpoint", "scan", "custom"}

#: the element types an array argument's schema spells
DTYPES = {"F32", "F64", "F16", "BF16", "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "BOOL", "C64", "C128"}

#: the words of a function's or an argument's schema that make another name, or a rest of names, stand for its arguments:
#: what is required, and what a position is, is then not read here
RESHAPED = ("python_pair", "python_tuple", "python_tuple_keyword", "python_shards", "python_dict_data",
            "python_dict_flatten", "python_dict_lift", "python_dict_keyword", "python_group_arrays", "python_zip",
            "python_fields", "python_kwargs_to", "python_var_kwargs", "part_of", "dst_of")

#: splines through points: {function: (its points, its degree, what else decides how many points it needs)}
#: (scipy.interpolate: "m > k must hold", "Need more x points")
SPLINES = {"interpolate.splrep": ("x", "k", ()),
           "interpolate.univariate_spline_fit": ("x", "k", ()),
           "interpolate.make_splrep": ("x", "k", ("bc_type",)),
           "interpolate.make_lsq_spline": ("x", "k", ()),
           "interpolate.make_interp_spline": ("x", "k", ("t", "bc_type", "bc_type_end", "deriv_l_ords", "deriv_r_ords"))}
#: "order of derivative must be less than degree of spline": {function: ((order, degree), ..)}
DERIVATIVES = {"interpolate.bivariate_spline_derivative": (("dx", "kx"), ("dy", "ky"))}
#: the classifiers whose cv=None is five folds, stratified (another one's None is no fold at all, or one a row)
FIVE_FOLDS = {"LogisticRegressionCV", "StackingClassifier", "CalibratedClassifierCV", "TunedThresholdClassifierCV"}


# ---- the tables a test is read against


def _slim(node):
    """`node` without its docs."""
    if isinstance(node, dict):
        return {k: _slim(v) for k, v in node.items() if k != "doc"}
    return [_slim(v) for v in node] if isinstance(node, list) else node


def tables(manifest, schema_functions=None):
    """What a worker holds: the manifest's functions by path and its estimators by name, and the schema of each function
    one of whose outputs a setting leaves out (gen_function_schema.py `call_presence` reads its params' words)."""
    classes = {}
    for e in manifest.get("estimators") or []:
        classes[e["name"]] = {
            "name": e["name"], "role": e.get("role"), "constructs": e.get("constructs"),
            "params": _slim(e.get("params") or []), "attributes": [a.get("name") for a in e.get("attributes") or []],
            # (lane w1373) a search's cv_results_: an attribute that answers fields of names its schema does not list
            "results": [a.get("name") for a in e.get("attributes") or [] if a.get("result")],
            "methods": {m["name"]: _slim(m) for m in e.get("methods") or []}}
    settings = {path: {"params": _slim(f.get("params") or []), "outputs": _slim(f["outputs"]), "dims": f.get("dims")}
                for path, f in (schema_functions or {}).items()
                if any(isinstance(o, dict) and "when" in o for o in f.get("outputs") or [])}
    # the arguments whose mapping has text keys (the schema's "dict_keys": the manifest does not carry the word)
    text_keyed = {path: {p["name"] for p in _dicts(f.get("params")) if p.get("dict_keys") == "text" and p.get("name")}
                  for path, f in (schema_functions or {}).items()}
    return {"functions": {f["path"]: _slim(f) for f in manifest.get("functions") or []}, "classes": classes,
            "settings": settings, "text_keyed": {path: names for path, names in text_keyed.items() if names}}


def _named(items):
    return {i["name"] for i in items or [] if isinstance(i, dict) and i.get("name")}


def _dicts(items):
    return [i for i in items or [] if isinstance(i, dict)]


def _call_presence(f, values):
    """{output: False} of the outputs the call's settings leave out."""
    import gen_function_schema  # (loaded by the first test of such a function only)
    marks = gen_function_schema.call_presence(f, values)
    return {name for name, mark in marks.items() if mark.get("present") is False}


#: any number of arrays under one name (`Callee.most`)
ANY = float("inf")


def _widen(words, more):
    """`words` ({keyword: the most arrays under it}) with those of `more`, the larger number of a keyword both have."""
    for word, most in more.items():
        words[word] = max(most, words.get(word, 0))


class Callee:
    """What a function, a method or a class takes, by name (`names`; `open`: any name) and which of its arrays are lists."""

    def __init__(self, row, kind):
        self.row, self.kind = row, kind
        params, arrays = _dicts(row.get("params")), _dicts(row.get("arrays"))
        self.arrays = {a["name"]: a for a in arrays if a.get("name")}
        self.names = _named(params) | set(self.arrays) | _named(row.get("signature"))
        self.names |= _named(row.get("python_block_keywords"))
        # (lane w1221) a parameter's documented other names, which the core takes onto its own at a construction, a
        # session's included (core/member_param_aliases.mojo: GradientBoosting's max_depth is its depth)
        self.names |= {a for p in params for a in p.get("aliases") or ()}
        if isinstance(row.get("python_pair"), dict):
            self.names |= set(row["python_pair"])
        for x in params + arrays:
            if isinstance(x.get("python_tuple"), dict):
                self.names.add(x["python_tuple"].get("param"))
        self.open = any(row.get(w) for w in ("python_kwargs_to", "python_var_kwargs", "arrays_named", "python_ragged")) \
            or row.get("named") is True or any(p.get("python_var_kwargs") for p in params)
        if kind == "method":
            self.names |= _named(row.get("inputs")) | {n for n in row.get("positional") or [] if isinstance(n, str)}
            for alias in (row.get("input_names"), row.get("python_input_alias")):
                if isinstance(alias, dict):
                    self.names |= set(alias) | {n for n in alias.values() if isinstance(n, str)}
            self.names |= _named((row.get("python_flags") or {}).get("flags"))
            # (X and y of a method whose inputs list neither: a y the class takes and does not use, scikit-learn's KMeans.fit)
            self.names |= CC.RESERVED_KEYWORDS | {"X", "y"}
            if row.get("op") in ("FIT", "PARTIAL_FIT"):
                # the reserved INT keyword of a fit through mojolearn_member_call_named: its y's class count
                # (capi/mojolearn_core_capi.mojo `_take_classes`), which no method declares
                self.names.add(CC.CLASSES_KEYWORD)
        self.lists = {n for n, a in self.arrays.items() if a.get("list") or a.get("variadic") or a.get("named")}
        self.lists |= {b["name"] for b in _dicts(row.get("python_block_keywords")) if b.get("list")}
        # (lane w1094) how many arrays may be given under a name, one an item: any number of a list's (a network's
        # validation_data), as many as its tuple has of a boosting's eval_set, one of any other
        self.most = dict(CC.tuple_keywords(row), **{name: ANY for name in self.lists})
        # (lane w1031) a method whose one dict's entries ARE the call's values (the schema's "dict_keywords": the recurrent
        # load_state_dict's named weights, SCVI.set_state): a VALUE may have any name, the core's own check reads which;
        # its arrays and a name given twice are read as any method's
        self.any_value = kind == "method" and row.get("dict_keywords") is True
        # (lanes w1034a, w1079) the param whose estimators' fits are handed every other keyword of this fit: a search's
        # `estimator`, a Pipeline's `steps` (`Test.hands`)
        self.hands = row.get("fit_keywords_of") if kind == "method" else None

    def takes(self, key):
        """Whether `key` is an argument's name, an item of a list of arrays ("graph.atom_ptr") or a list's prefix."""
        return self.open or key in self.names or key.split(".")[0] in self.lists or key.endswith(".")

    def items(self, key):
        """How many arrays it takes under `key`, a name it `takes`."""
        return ANY if self.open else self.most.get(key, 1)

    def takes_value(self, key):
        """`takes` of a value given by name (never of an array)."""
        return self.any_value or self.takes(key)


class Reader:
    """The manifest as the checks ask it, each answer kept."""

    def __init__(self, t):
        self.t = t
        self.callees = {}
        self.words = None

    def handed_by(self, fit):
        """The keywords a fit is handed by the fit above it, every argument but its rows and its y: {keyword: how many
        arrays may be given under it} (`Callee.items`)."""
        callee = Callee(fit, "method")
        return {word: callee.most.get(word, 1)
                for word in callee.names - CC.RESERVED_KEYWORDS - {"X", "y", CC.CLASSES_KEYWORD}}

    def fit_words(self):
        """The keywords of every class's fit, each with the most arrays any of them takes under it: what may be handed on
        where a test does not say to which estimator."""
        if self.words is None:
            self.words = {}
            for c in self.t["classes"].values():
                if "fit" in c["methods"]:
                    _widen(self.words, self.handed_by(c["methods"]["fit"]))
        return self.words

    def function(self, path):
        return self.t["functions"].get(path) if isinstance(path, str) else None

    def cls(self, name):
        """Class `name`, a named constructor as the class it makes."""
        c = self.t["classes"].get(name) if isinstance(name, str) else None
        if c is not None and isinstance(c.get("constructs"), str) and c["constructs"] in self.t["classes"]:
            made = self.t["classes"][c["constructs"]]
            return dict(made, methods=dict(made["methods"], **c["methods"]))
        return c

    def callee(self, key, row, kind):
        if key not in self.callees:
            self.callees[key] = Callee(row, kind)
        return self.callees[key]

    def target(self, path):
        """What a function node's path names: ("function", its row), ("class", the class), ("method", its row, the class),
        ("attribute", None, the class), or None for what this reading does not find."""
        f = self.function(path)
        if f is not None:
            return "function", f, None
        if path in self.t["classes"]:
            return "class", self.t["classes"][path], self.cls(path)
        head, _, member = path.rpartition(".")
        c = self.cls(head)
        if c is None:
            return None
        if member in c["methods"]:
            return "method", c["methods"][member], c
        return ("attribute", None, c) if member in c["attributes"] else None

    def absent(self, path, values):
        """The outputs function `path` leaves out for the case values `values`."""
        f = self.t["settings"].get(path)
        return _call_presence(f, values) if f is not None else set()


def grid_keys(test):
    """The parameter names an estimator test's "grid" gives, or None when it gives none."""
    return {g["key"] for g in _dicts(test.get("grid")) if isinstance(g.get("key"), str)} or None


def method_outputs(m, inout=False, keys=None):
    """The names a call of method `m` can answer (conformance_cases.py's reading of a method's outputs, and the forms the core
    names itself), or None: any name. Lane w1035: a method the schema marks "grid_candidates": "one" (ParameterGrid's
    __getitem__) answers one setting as its values, a field a parameter named by the caller's `keys`, and not the positions
    its outputs list (core/answer_fields.mojo `answer_grid_candidates`); without the keys any name. Audit w1035a: a
    "nested_result" method (MCMC.summary) answers each output under its dotted name, "x.mean" of the declared "x__mean"
    (core/member_host_door.mojo: the RESULT's one nesting grammar, Python's result["x"]["mean"]), and under no other."""
    if m.get("grid_candidates") == "one":
        return None if keys is None else set(keys) | {CC.PARTS}
    outputs = [o for o in _dicts(m.get("outputs")) if o.get("name") and o.get("kind") not in ("self", "none")]
    arrays = _dicts(m.get("arrays"))
    if (not outputs or inout or m.get("named") is True or m.get("arrays_named") or m.get("python_flags")
            or m.get("python_ragged_output") or m.get("split_by_attribute")
            or any(o.get(w) for o in outputs for w in OPEN_OUTPUT)
            or any(a.get("inplace") or a.get("role") == "inout" for a in arrays)):
        return None
    if isinstance(m.get("nested_result"), str) and m["nested_result"]:
        return {o["name"].replace(m["nested_result"], ".") for o in outputs}
    names = {o["name"] for o in outputs} | {"value", m.get("name"), CC.PARTS} | SPARSE_PARTS
    return names | ({CC.PAIRS} if {"train", "test"} <= names else set())


def function_outputs(f, inout=False):
    """The names a call of function `f` can answer, or None: any name."""
    if inout or any(o.get("per_item") for o in _dicts(f.get("outputs"))):
        return None
    return CC._function_outputs(f)


def answers_several(row):
    """Whether a method's or function's schema row declares more than one output a call answers."""
    return sum(1 for o in _dicts((row or {}).get("outputs")) if o.get("name") and o.get("kind") not in ("self", "none")) > 1


def answers_state(row):
    return any(o.get("kind") == "state" or o.get("state_family") or o.get("handle_family")
               for o in _dicts(row.get("outputs")))


def answer_forms(row):
    """{output: "state", "text" or "numbers"} of the outputs whose schema says which it is (another one is left out: bytes
    the schema has the core answer as a text among them, tools/ops/gen_function_schema.py OUTPUT_TEXTS)."""
    out = {}
    for o in _dicts(row.get("outputs")):
        dtype = str(o.get("dtype")).upper()
        form = ("state" if o.get("kind") == "state" else "text" if dtype == "TEXT" else None if o.get("text") else
                "numbers" if dtype in DTYPES or o.get("kind") in ("int", "tensor", "tensors") else None)
        if o.get("name") and form:
            out[o["name"]] = form
    return out


def node_tensors(f, left_out=()):
    """The most tensors a node of function `f` answers (autograd/function_node.mojo `fn_outputs`: one an output, a sparse one
    its four parts, a text none, an output its settings leave out none), or None: as many as the data says. Lane w998
    (autograd/ops_api.mojo `_function_no_number`): a function that answers NO array of numbers answers the tensor that
    stands for each of its texts ("<name>.@texts": signal.choose_conv_method's word), and with no text either its
    token: such a node always has an outputs#0."""
    n = sum(1 for a in _dicts(f.get("arrays")) if a.get("inplace"))
    outputs = _dicts(f.get("outputs"))
    if not outputs:
        return None
    texts = 0
    for o in outputs:
        if o.get("name") in left_out or o.get("split_lengths") or o.get("layout_of"):
            continue
        if str(o.get("dtype")).upper() == "TEXT":
            texts += 1
            continue
        if any(o.get(w) for w in OPEN_OUTPUT):
            return None
        n += 4 if o.get("sparse") else 1
    return n if n > 0 else max(texts, 1)


# ---- one test


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _number(v):
    return (isinstance(v, (int, float)) and not isinstance(v, bool)) or v in ("nan", "inf", "-inf")


def _entries(expect):
    return _dicts(expect if isinstance(expect, list) else [expect])


def states_numbers(test):
    """Whether a test states a number itself (its own, or one of its calls': lane w1031)."""
    stated = [test.get("expect"), test.get("expect_attributes")] + [c.get("expect") for c in _dicts(test.get("calls"))]
    return any(isinstance(x.get("values"), list) and x["values"] and _number(x["values"][0])
               for expect in stated for x in _entries(expect))


def _notes(node):
    """Every "note" of a test: its own, an expectation's, a call's (never a rider's: that is a test of its own)."""
    if isinstance(node, dict):
        if isinstance(node.get("note"), str):
            yield node["note"]
        for key, value in node.items():
            if key != "digests":
                yield from _notes(value)
    elif isinstance(node, list):
        for value in node:
            yield from _notes(value)


def derived(test):
    """Whether a test that states numbers says how they were worked out."""
    source = test.get("expect_source")
    return bool(isinstance(source, str) and source.strip()) or any(DERIVED.search(n) for n in _notes(test))


def _json(text):
    """(the JSON value of an argument's text, the names given twice in one of its mappings)."""
    twice = []

    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                twice.append(key)
            out[key] = value
        return out
    return json.loads(text, object_pairs_hook=pairs), twice


def _marks(node, into):
    """The inputs a node's arguments name ("@input" and "@value", one or a list), appended to `into`."""
    if isinstance(node, dict):
        for mark in ("@input", "@value"):
            named = node.get(mark)
            into += [i for i in (named if isinstance(named, list) else [named]) if _is_int(i)]
        for key, value in node.items():
            if key != "@array":
                _marks(value, into)
    elif isinstance(node, list):
        for value in node:
            if isinstance(value, (dict, list)):
                _marks(value, into)


def _states(node, into):
    """The inputs a node's arguments name as an estimator's "@state"."""
    if isinstance(node, dict):
        state = node.get("@state")
        if isinstance(state, dict) and _is_int(state.get("@input")):
            into.append(state["@input"])
        for key, value in node.items():
            if key != "@array":
                _states(value, into)
    elif isinstance(node, list):
        for value in node:
            if isinstance(value, (dict, list)):
                _states(value, into)


def _case_values(arguments):
    """A node's named arguments as case values (gen_function_schema.py `_given_value`'s forms; any other a reference)."""
    out = []
    for key, v in arguments.items():
        if v is None:
            out.append({"key": key, "kind": "None"})
        elif isinstance(v, bool):
            out.append({"key": key, "kind": "bool", "integer": int(v)})
        elif isinstance(v, int):
            out.append({"key": key, "kind": "int", "integer": v})
        elif isinstance(v, float):
            out.append({"key": key, "kind": "float", "number": v})
        elif isinstance(v, str):
            out.append({"key": key, "kind": "str", "text": v})
        else:
            out.append({"key": key, "ref": True})
    return out


def _literal(v):
    """The value of a case value, None for one that is no plain number, truth or text."""
    if not isinstance(v, dict):
        return None
    if v.get("kind") in ("int", "bool"):
        return v.get("integer")
    return v.get("number") if v.get("kind") == "float" else v.get("text") if v.get("kind") == "str" else None


def _array_shape(a):
    """The extents a case array states, or None."""
    if isinstance(a.get("shape"), list):
        return a["shape"]
    if _is_int(a.get("rows")):
        return [a["rows"], a["cols"]] if a.get("cols") else [a["rows"]]
    return None


class Test:
    """One test's reading: `out` its refusals, [(check, why)]."""

    def __init__(self, test, reader):
        self.x, self.r, self.out = test, reader, []
        makes = test.get("make") or []
        self.makes = makes if isinstance(makes, list) else [makes]
        self.states = {"lane": self._state(test)}
        for k, m in enumerate(self.makes):
            self.states["make:%d" % k] = self._state(m)
        self.products = {}  # "$name" -> what the call that made it says of it
        self.folds = {}  # an estimator's node, by the name of its state -> (its class, its folds)

    def _state(self, made):
        """(the class of a state a test makes, whether it is a session that records: None not known)."""
        if not isinstance(made, dict):
            return None, None
        construct = made.get("construct")
        # (a construction that does not say it is not read: the class's own conformance construction may fill it in)
        record = bool(construct["record"]) if isinstance(construct, dict) and "record" in construct else None
        return self.r.cls(made.get("estimator") or made.get("state")), record

    def refuse(self, check, why):
        self.out.append((check, why))

    # -- a call's target and what it answers

    def on(self, call):
        """(class, record) of the state a method call runs on."""
        on = call.get("on", -1)
        if on == -1:
            return self.states["lane"]
        if _is_int(on):
            return self.states.get("make:%d" % on, (None, None))
        return self.states.get(on, (None, None))

    def row(self, call):
        """(kind, manifest row) of what a call calls, (None, None) when this reading does not know it."""
        if call.get("function"):
            return "function", self.r.function(call["function"])
        cls = self.on(call)[0] if call.get("method") else None
        if cls and call["method"].startswith("attribute:") and call["method"][10:] in cls["attributes"]:
            # lane w1035: a fitted attribute read among the calls answers one field of its name
            # (lane w1373: a RESULT attribute, a search's cv_results_, the fields of its own names: any name)
            return "method", {"name": call["method"], "outputs": [dict(
                {"name": call["method"][10:], "kind": "data"},
                **({"named": True} if call["method"][10:] in cls.get("results", ()) else {}))]}
        if cls and call["method"].startswith("get_params:"):
            # lane w1076: and so does a parameter (which one the class has, gen_member_schema.py asks)
            return "method", {"name": call["method"], "outputs": [{"name": call["method"][11:], "kind": "data"}]}
        return ("method", cls["methods"].get(call["method"])) if cls else (None, None)

    def outputs(self, call):
        kind, row = self.row(call)
        if row is None:
            return None
        if kind == "function":
            return function_outputs(row, bool(call.get("inout")))
        # (a test's grid is its own state's; the keys of another state's are not read here)
        return method_outputs(row, bool(call.get("inout")), grid_keys(self.x) if call.get("on", -1) == -1 else None)

    def judged(self, calls):
        """The call an estimator test's own list judges: the first digested one that makes no state (core/verify_run.mojo
        `_calls_digest`, `lead_judged`). None when a digested call before it is one this reading does not know."""
        for call in calls:
            if not call.get("digest"):
                continue
            row = self.row(call)[1]
            if row is None:
                return None
            if not answers_state(row):
                return call
        return None

    def answers(self, call, x):
        """Whether `call` is known to answer what `x`, an entry of a test's own list, states. An entry without a name is of
        any call that answers numbers. A call whose outputs' names its data decides is known by its declared ones alone."""
        row = self.row(call)[1]
        if row is None or answers_state(row):
            return False
        declared = {o["name"] for o in _dicts(row.get("outputs")) if o.get("name") and o.get("kind") not in ("self", "none")}
        name = x.get("name")
        if not name:
            forms = answer_forms(row)
            return row.get("op") != "FIT" and not (declared and all(forms.get(n) == "text" for n in declared))
        if not declared:
            return name in (row.get("name"), "value")  # (the one answer of a method that names none)
        names = self.outputs(call)
        return name.split(".")[0] in declared if names is None else CC._has_output(names, name)

    def lead(self, calls):
        """The line of a test for a human reading (the docstring's LEADJUDGED), or None. Read after the walk."""
        judged = self.judged(calls)
        stated = [x for x in _entries(self.x.get("expect")) if not x.get("absent") and "sha256_of_file" not in x
                  and not str(x.get("name", "")).startswith("{verify_dir}/")]
        if judged is None or not stated:
            return None
        at = next(k for k, c in enumerate(calls) if c is judged)
        later = next((k for k in range(at + 1, len(calls)) if calls[k].get("digest") and not calls[k].get("expect")
                      and all(self.answers(calls[k], x) for x in stated)), None)
        if later is None:
            return None

        def said(k):
            return "call %d (%s)" % (k, calls[k].get("function") or calls[k].get("method"))
        return "its expect judges %s%s; %s answers the same names and states nothing" % (
            said(at), ", which has an expect of its own too" if judged.get("expect") else "", said(later))

    # -- the checks

    def name(self, names, name, whose, what):
        if names is None or name in RESERVED_FIELDS or CC._has_output(names, name):
            return
        self.refuse("output", "%s: %s answers no output %r (it answers %s)" % (what, whose, name, CC._outputs_said(names)))

    def scratch(self, path):
        """Whether a value of the test (never its own "files", which no call writes) names the scratch file `path`, or the
        directory it is in."""
        # (Jan 1, 2027: a path given at CONSTRUCTION counts too: the runtime resolves and removes {verify_dir} there
        # (core/verify_run.mojo _scratch_values, _scratch_paths), and an object that writes a log while it runs (a
        # Coordinator's log_path) can be given its path nowhere else)
        built = self.x.get("construct")
        for text in (built.values() if isinstance(built, dict) else ()):
            if isinstance(text, str) and text.startswith("{verify_dir}/") and (path + "/").startswith(text + "/"):
                return True
        stack = [{k: v for k, v in self.x.items() if k in ("calls", "values", "verify", "call")}]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                text = node.get("text") if "key" in node else None
                if isinstance(text, str) and text.startswith("{verify_dir}/") and (path + "/").startswith(text + "/"):
                    return True
                stack += [v for k, v in node.items() if k not in ("files", "expect")]
            elif isinstance(node, list):
                stack += node
        return False

    def expectations(self, expect, names, whose, left_out=(), row=None):
        form = self.x.get("verify") if isinstance(self.x.get("verify"), dict) else {}
        given = {"{verify_dir}/" + str(f.get("name")) for of in (self.x, form) for f in _dicts(of.get("files"))}
        for x in _entries(expect):
            name = x.get("name")
            if not isinstance(name, str) or not name:
                if "relation" in x and answers_several(row):
                    # (core/verify_run.mojo `_one_public`: without a name it is of the call's one output)
                    self.refuse("output", "expect: %s answers several outputs: name the one the relation %r is of"
                                % (whose, x["relation"]))
                continue
            if x.get("sha256_of_file", name) in given:
                self.refuse("output", "expect: the file %r is one the test was given: no call of it wrote it"
                            % (x.get("sha256_of_file", name),))
                continue
            if name.startswith("{verify_dir}/") or "sha256_of_file" in x:
                # (tools/ops/verify_files.py: a scratch file, which a value of the test names for the call that writes it)
                path = x.get("sha256_of_file", name)
                if not self.scratch(path):
                    self.refuse("output", "expect: no value of the test names the file %r, so no call of it wrote it" % (path,))
                if path == name:
                    continue
            self.name(names, name, whose, "expect")
            for other in x.get("with") or [] if "relation" in x else []:  # (tools/ops/verify_relations.py)
                self.name(names, str(other), whose, "expect")
            if not x.get("absent") and name.split(".")[0] in left_out:
                self.refuse("output", "expect: %s leaves the output %r out at the settings the test gives" % (whose, name))

    def readable(self, expect, row, whose):
        """A call's own stated outputs are of the form its schema answers: a state is judged through the calls made on it
        (its field holds a handle, another number each run), a text by its words, numbers by their values."""
        forms = answer_forms(row)
        for x in _entries(expect):
            name = x.get("name")
            form = forms.get(name) if isinstance(name, str) and not x.get("absent") else None
            values = x.get("values")
            if form == "state":
                self.refuse("output", "expect: %s answers a state as %r: judge it by a call made on it" % (whose, name))
            elif form == "text" and isinstance(values, list) and values and _number(values[0]):
                self.refuse("output", "expect: %s answers %r as text, and the test states numbers of it" % (whose, name))
            elif form == "numbers" and ("text" in x or "contains" in x):
                self.refuse("output", "expect: %s answers %r as numbers, and the test states a text of it" % (whose, name))

    def handed(self, made, before):
        """The keywords that the fit of `made`, a state this test makes, hands on to the estimators it was given, each as the
        caller writes it: the fit's own keyword over one estimator, <step>__<keyword> over named steps, at any depth
        (tools/ops/conformance_cases.py `_forwarded`), with how many arrays may be given under it: {keyword: most}, a
        tuple's items under a step's name as under the fit's own (lane w1094). None where the test does not say what the
        state holds. `before`: the makes it may name, those made before it."""
        cls = self.r.cls(made.get("estimator"))
        fit = cls["methods"].get("fit") if cls else None
        if fit is None:
            return None
        if not fit.get("fit_keywords_of"):
            return {}
        held = (made.get("refs") or {}).get(fit["fit_keywords_of"])
        if isinstance(held, dict) and isinstance(held.get("names"), list) and isinstance(held.get("makes"), list):
            held = list(zip(held["names"], held["makes"]))
        else:
            held = [("", held)]
        words = {}
        for step, k in held:
            if step and isinstance(k, str):
                continue  # ("passthrough", "drop": no fit)
            if not _is_int(k) or not 0 <= k < before or not isinstance(self.makes[k], dict):
                return None
            below = self.handed(self.makes[k], k)
            if below is None:
                return None
            _widen(below, self.r.handed_by(self.r.cls(self.makes[k]["estimator"])["methods"]["fit"]))
            _widen(words, {"%s__%s" % (step, w): most for w, most in below.items()} if step else below)
        return words

    def hands(self, callee, cls, key, call=None):
        """Whether `key`, no argument of the fit's own, is a keyword it hands on (the manifest's "fit_keywords_of"): of the
        estimators the test gave the state, else of any class's fit, behind a step's name where the estimators have
        names. The answer is how many arrays may be given under it: 0 for no keyword it hands on."""
        if not callee.hands or cls is None:
            return 0
        on = call.get("on", -1) if call is not None else None
        words = None
        if not any(c.get("method") == "set_params" for c in _dicts(self.x.get("calls"))):  # (which may give another one)
            if on == -1:
                words = self.handed(self.x, len(self.makes))
            elif _is_int(on) and 0 <= on < len(self.makes) and isinstance(self.makes[on], dict):
                words = self.handed(self.makes[on], on)
        if words is not None:
            return words.get(key, 0)
        step, _, word = key.rpartition("__")
        named = any(p.get("name") == callee.hands and p.get("named") for p in _dicts(cls["params"]))
        return self.r.fit_words().get(word, 0) if step.strip("_") or (not step and not named) else 0

    def arguments(self, callee, whose, call):
        """A direct call's keys: its values, keywords and arrays."""
        met, cls = {}, self.on(call)[0] if callee.hands else None
        for v in _dicts(call.get("values")):
            key = v.get("key")
            if not isinstance(key, str):
                continue
            if not callee.takes_value(key) and not self.hands(callee, cls, key, call):
                self.refuse("argument", "%s takes no argument %r" % (whose, key))
            if v.get("kind") == "numeric_dict" and key in self.r.t["text_keyed"].get(whose, ()):
                self.refuse("argument", "%s takes a mapping of text keys as %r, and is given numbers for keys" % (whose, key))
            joins = "ref" in v
            if key in met and not (joins and met[key]):
                self.refuse("argument", "%s is given %r twice" % (whose, key))
            met[key] = joins
        for key in call.get("keywords") or {} if isinstance(call.get("keywords"), dict) else ():
            if not callee.takes_value(key) and not self.hands(callee, cls, key, call):
                self.refuse("argument", "%s takes no argument %r" % (whose, key))
            if key in met:
                self.refuse("argument", "%s is given %r twice" % (whose, key))
        given = []
        for a in _dicts(call.get("arrays")):
            key = a.get("key", a.get("name"))
            if not isinstance(key, str) or str(a.get("field", "")).startswith("*"):
                continue  # ("*": every field of an earlier answer, each under its own name)
            most = callee.items(key) if callee.takes(key) else self.hands(callee, cls, key, call)
            if not most:
                self.refuse("argument", "%s takes no array %r" % (whose, key))
            elif given.count(key) == most:
                self.refuse("argument", "%s is given the array %r twice" % (whose, key) if most == 1 else
                            "%s is given more than the %d arrays of %r" % (whose, most, key))
            given.append(key)
        if not call.get("named_arrays"):
            self.order(callee, whose, given)

    def order(self, callee, whose, given):
        """A block that ends in a list is left as the test gives it (core/verify_run.mojo `_declared_order`)."""
        if callee.kind != "method" or callee.row.get("python_block_keywords"):
            return
        before = []
        for name, a in callee.arrays.items():
            if a.get("variadic"):
                if name in given and before:
                    self.refuse("order", "%s reads %r by position: give %s first, or mark each {\"key\", \"absent\": true}"
                                % (whose, name, ", ".join(repr(b) for b in before)))
                return
            if a.get("optional") and name not in given:
                before.append(name)

    def session(self, call, cls, record):
        if cls is None or cls["name"] != "Session" or record is None:
            return
        method = call["method"]
        if method in RECORDING and not record:
            self.refuse("session", "%s needs a recording session: construct it with record=True" % method)
        elif method in INFERENCE and record:
            self.refuse("session", "%s needs an inference session: construct it with record=False" % method)
        elif not record and any(v.get("key") == "requires_grad" and v.get("integer") for v in _dicts(call.get("values"))):
            self.refuse("session", "requires_grad needs a recording session: construct it with record=True")

    def picks(self, call, names, whose, tensors):
        for pick in (call.get("also") or {}).values() if isinstance(call.get("also"), dict) else ():
            pick = str(pick)
            m = FIELD.match(pick)
            field = m.group(1) if m else pick.split(":")[1] if pick.startswith("json:") else None
            if field is None:
                continue
            self.name(names, field, whose, "also")
            if m and field == "outputs" and m.group(2) and tensors is not None and int(m.group(2)) >= tensors[0]:
                self.refuse("output", "also: %s answers at most %d tensors, so none is outputs#%s" % (
                    tensors[1], tensors[0], m.group(2)))

    # -- a function node

    def node(self, call):
        """The checks of one Session.function call; (its path, its target, the outputs its settings leave out)."""
        texts, inputs, known = {}, [], True
        for v in _dicts(call.get("values")):
            if v.get("key") == "inputs":
                known = known and isinstance(v.get("ref"), str)
                inputs.append(v.get("ref"))
            elif v.get("kind") == "str" and isinstance(v.get("text"), str):
                texts[v["key"]] = v["text"]
            else:
                known = False
        path = texts.get("function")
        if path is None or not known:
            return path, None, set()
        read = {}
        for word, form, says in (("arguments", dict, "a mapping"), ("positional", list, "a list")):
            if word not in texts:
                continue
            try:
                read[word], twice = _json(texts[word])
            except ValueError as error:
                self.refuse("argument", "%s: %s is no JSON text: %s" % (path, word, error))
                return path, None, set()
            for key in twice:
                self.refuse("argument", "%s is given %r twice" % (path, key))
            if not isinstance(read[word], form):
                self.refuse("argument", "%s: %s is %s" % (path, word, says))
                return path, None, set()
        named, placed = read.get("arguments", {}), read.get("positional", [])
        self.inputs(path, named, placed, inputs)
        target = self.r.target(path)
        if target is None:
            return path, None, set()
        kind, row, cls = target
        left_out = set()
        if kind == "function":
            simple = not any(row.get(w) for w in RESHAPED) and not any(
                x.get(w) for x in _dicts(row.get("params")) + _dicts(row.get("arrays")) for w in RESHAPED)
            given = self.bound(path, row, named, placed, simple)
            if given is not None:
                left_out = self.r.absent(path, _case_values(given))
                self.types(path, row, given, inputs)
                self.preconditions(path, lambda n: given.get(n), lambda n: self.extents(given.get(n), inputs))
        elif kind != "attribute":
            self.member(path, kind, row, cls, named, placed, inputs)
        return path, target, left_out

    def inputs(self, path, named, placed, inputs):
        used, states = [], []
        for part in (named, placed):
            _marks(part, used)
            _states(part, states)
        for i in sorted(set(used)):
            if not 0 <= i < len(inputs):
                self.refuse("input", "%s is given %d inputs and its arguments name input %d" % (path, len(inputs), i))
        for i in sorted(set(range(len(inputs))) - set(used)):
            self.refuse("input", "%s is given input %d and none of its arguments names it" % (path, i))
        if self.r.function(path) is None and "@state" not in named and "@new" not in named and placed \
                and path not in self.r.t["classes"] and isinstance(placed[0], dict) and _is_int(placed[0].get("@input")):
            states.append(placed[0]["@input"])  # (a member's estimator is its first value by position)
        for i in sorted(set(states)):
            if 0 <= i < len(inputs) and self.products.get(inputs[i], {}).get("state") is False:
                self.refuse("state", "%s: input %d (%s) is no estimator: no estimator's node answered it" % (
                    path, i, inputs[i]))

    def bound(self, path, f, named, placed, simple):
        """A function's arguments by name (positions included), or None where a position's name is not read here."""
        callee = self.r.callee(path, f, "function")
        for key in named:
            if not callee.takes(key):
                self.refuse("argument", "%s takes no argument %r" % (path, key))
        for name, a in callee.arrays.items():
            v = named.get(name)
            if a.get("python_shards") and v is not None and not (
                    isinstance(v, list) and all(isinstance(shard, list) for shard in v)):
                self.refuse("argument", "%s: %r is a list of shards, each a list of arrays" % (path, name))
        if not simple:
            return dict(named) if not placed else None
        known = _named(f.get("params")) | set(callee.arrays)
        order = [s["name"] for s in _dicts(f.get("signature")) if s.get("name") in known and not s.get("keyword_only")]
        if placed and any(callee.arrays.get(n, {}).get("list") for n in order):
            return None  # (*arrays takes every position left)
        if len(placed) > len(order):
            self.refuse("argument", "%s takes %d positional arguments and is given %d" % (path, len(order), len(placed)))
            return None
        given = dict(zip(order, placed))
        for key in sorted(set(given) & set(named)):
            self.refuse("argument", "%s is given %r twice, by position and by name" % (path, key))
        given.update(named)
        needed = [a["name"] for a in callee.arrays.values() if a.get("optional") is False and not a.get("inplace")
                  and not a.get("min_items") == 0]
        needed += [p["name"] for p in _dicts(f.get("params")) if p.get("required") and "adapter_filled" not in p]
        for name in needed:
            if name not in given and not callee.open and not any(k.startswith(name + ".") for k in given):
                self.refuse("argument", "%s is not given its required argument %r" % (path, name))
        return given

    def member(self, path, kind, row, cls, named, placed, inputs):
        """An estimator's node: its settings under "@new" (or by name), or a method's arguments beside "@state"."""
        callee = self.r.callee(path, row, kind)
        given = named.get("@new") if isinstance(named.get("@new"), dict) else named
        for key, value in given.items():
            # (a value written out is judged as a direct call's, a tensor of the session as its arrays: the names of a
            # method whose one dict's entries are its values, "dict_keywords", are any for the first alone)
            tensors = []
            _marks(value, tensors)
            takes = callee.takes(key) if tensors else callee.takes_value(key)
            if not key.startswith("@") and not takes and not self.hands(callee, cls, key):
                self.refuse("argument", "%s takes no argument %r" % (path, key))
        if kind == "class":
            self.made_folds = None if placed or "@state" in named else (cls, given.get("cv"))
            return
        rest = placed if "@state" in named else placed[1:]
        order = [n for n in row.get("positional") or [] if isinstance(n, str)]
        y = named.get("y", rest[order.index("y")] if "y" in order and order.index("y") < len(rest) else None)
        state = named.get("@state") if "@state" in named else placed[0] if placed else None
        at = state.get("@input") if isinstance(state, dict) else None
        if row.get("op") == "FIT" and _is_int(at) and 0 <= at < len(inputs) and inputs[at] in self.folds:
            self.stratified(path, *self.folds[inputs[at]], self.elements(y, inputs))

    def product(self, mark, inputs):
        """What the tensor {"@input": i} was made by, {} when not known."""
        i = mark.get("@input") if isinstance(mark, dict) and set(mark) == {"@input"} else None
        return self.products.get(inputs[i], {}) if _is_int(i) and 0 <= i < len(inputs) else {}

    def elements(self, v, inputs):
        """The numbers or texts of a rank 1 argument given in the test's own words, or None."""
        if isinstance(v, dict) and "@array" in v and len(v.get("@shape") or [0]) == 1:
            v = v["@array"]
        elif isinstance(v, dict):
            v = self.product(v, inputs).get("data")
        return v if isinstance(v, list) and v and not any(isinstance(e, (list, dict)) for e in v) else None

    def extents(self, v, inputs):
        """The number of elements of a rank 1 argument, or None."""
        data = self.elements(v, inputs)
        if data is not None:
            return len(data)
        shape = self.product(v, inputs).get("shape")
        return shape[0] if isinstance(shape, list) and len(shape) == 1 and _is_int(shape[0]) else None

    def types(self, path, f, given, inputs):
        for a in _dicts(f.get("arrays")):
            made = self.product(given.get(a.get("name")), inputs)
            takes = set(a.get("dtypes") or []) | set(a.get("cast_from") or []) | ({a["cast"]} if a.get("cast") else set())
            if made.get("dtype") in DTYPES and takes and takes <= DTYPES and made["dtype"] not in takes:
                self.refuse("dtype", "%s: %r takes %s, and %s answered it as %s" % (
                    path, a["name"], ", ".join(sorted(takes)), made["path"], made["dtype"]))

    def preconditions(self, path, value, points):
        if path in SPLINES:
            x, degree, others = SPLINES[path]
            k, n = value(degree), points(x)
            if k is None:
                k = next((p.get("default") for p in _dicts(self.r.function(path).get("params")) if p["name"] == degree), None)
            if _is_int(k) and n is not None and n <= k and all(value(o) is None for o in others):
                self.refuse("precondition", "%s: a spline of degree %d needs more than %d points, and is given %d" % (
                    path, k, k, n))
        for order, degree in DERIVATIVES.get(path, ()):
            if _is_int(value(order)) and _is_int(value(degree)) and value(order) >= value(degree):
                self.refuse("precondition", "%s: the derivative's order %s=%d is not below the degree %s=%d" % (
                    path, order, value(order), degree, value(degree)))

    def literal_preconditions(self, path, call):
        """`preconditions` of a direct call: its case values and its case arrays (one given counts as given)."""
        shapes = {a.get("key"): _array_shape(a) for a in _dicts(call.get("arrays")) if not a.get("absent")}
        values = {key: True for key in shapes}
        values.update({v.get("key"): _literal(v) for v in _dicts(call.get("values"))})
        self.preconditions(path, values.get, lambda n: shapes[n][0] if len(shapes.get(n) or ()) == 1 else None)

    def stratified(self, whose, cls, folds, y):
        """scikit-learn's StratifiedKFold: folds above the members of every class are refused."""
        if cls is None or cls.get("role") != "classifier" or y is None:
            return
        if folds is None and cls["name"] in FIVE_FOLDS:
            folds = 5
        most = max(y.count(label) for label in y)
        if _is_int(folds) and folds > most:
            self.refuse("precondition", "%s: %d folds, and no class of y has more than %d rows" % (whose, folds, most))

    # -- the walk

    def keep(self, name, made):
        if isinstance(name, str):
            self.products[name] = made

    def call(self, call):
        """One call of the test: its checks, then what it makes for the calls after it."""
        refused = bool(call.get("refusal"))
        for a in _dicts(call.get("arrays")):
            made = self.products.get(a.get("ref"), {})
            if not refused and "outputs" in made and isinstance(a.get("field"), str) and a["field"][:1] not in ("#", "*"):
                self.name(made["outputs"], a["field"], made["whose"], "array %r" % a.get("key"))
        for v in _dicts(call.get("values")):  # (lane w1031: a value that is an earlier call's text)
            made = self.products.get(v.get("text_of"), {})
            if not refused and "outputs" in made and isinstance(v.get("field"), str):
                self.name(made["outputs"], v["field"], made["whose"], "value %r" % v.get("key"))
                if made.get("forms", {}).get(v["field"], "text") != "text":
                    self.refuse("output", "value %r: %s answers no text as %r" % (v.get("key"), made["whose"], v["field"]))
        if call.get("make") or call.get("load"):
            word = call.get("make") or call.get("class")
            cls, record = self.r.cls(word), None
            if call.get("make"):
                given = dict(call.get("keywords") or {})
                given.update({v.get("key"): _literal(v) for v in _dicts(call.get("values"))})
                record = bool(given.get("record", False))
            if call.get("as"):
                self.states[call["as"]] = (cls, record)
                self.products.pop(call["as"], None)
            return
        kind, row = self.row(call)
        cls, record = self.on(call) if call.get("method") else (None, None)
        whose = call.get("function") or "%s.%s" % (cls["name"] if cls else "?", call.get("method"))
        path = target = tensors = None
        left_out, self.made_folds = set(), None
        if not refused:
            if call.get("method"):
                self.session(call, cls, record)
            if row is not None:
                self.arguments(self.r.callee(whose, row, kind), whose, call)
            if kind == "function" and row is not None:
                self.literal_preconditions(whose, call)
            if cls is not None and cls["name"] == "Session" and call.get("method") == "function":
                path, target, left_out = self.node(call)
            elif row is not None and row.get("op") == "FIT" and call.get("on", -1) == -1:
                self.fitted(whose, call)
        names = self.outputs(call)
        if target is not None and target[0] == "function":
            most = node_tensors(target[1], left_out)
            tensors = None if most is None else (most, path)
        if not refused:
            self.picks(call, names, whose, tensors)
            # (a call's own stated outputs: an after call's of a function test, any call's of a multi-call test)
            self.expectations(call.get("expect"), names, whose)
            if row is not None:
                self.readable(call.get("expect"), row, whose)
        self.make(call, row, names, whose, path, target, left_out, cls)

    def fitted(self, whose, call):
        """A test's own classifier with folds, fitted on labels the call states."""
        construct = self.x.get("construct")
        cls = self.states["lane"][0]
        if not isinstance(construct, dict) or "cv" not in construct or cls is None:
            return
        y = next((a for a in _dicts(call.get("arrays")) if a.get("key") == "y"), {})
        if len(_array_shape(y) or ()) == 1 and isinstance(y.get("data"), list) and y["data"]:
            self.stratified(whose, cls, construct.get("cv"), y["data"])

    def make(self, call, row, names, whose, path, target, left_out, cls):
        """The products a call leaves by name."""
        session = cls is not None and cls["name"] == "Session"
        made = {"outputs": names, "whose": whose, "forms": answer_forms(row or {})}
        if row is not None and answers_state(row):
            kind_name = next((o.get("kind_name") for o in _dicts(row.get("outputs")) if o.get("kind") == "state"), None)
            if call.get("as"):
                self.states[call["as"]] = (self.r.cls(kind_name), None)
        elif call.get("as"):
            self.states.pop(call["as"], None)
        if session and row is not None and not answers_state(row) and call.get("method") not in MAY_ANSWER_STATE:
            made["state"] = False
        if session and call.get("method") in ("tensor", "ids"):
            x = next(iter(_dicts(call.get("arrays"))), {})
            made.update(shape=_array_shape(x), data=x.get("data") if len(_array_shape(x) or ()) == 1 else None)
        self.keep(call.get("as"), made)
        for name, pick in (call.get("also") or {}).items() if isinstance(call.get("also"), dict) else ():
            m = FIELD.match(str(pick))
            one = {"state": False} if session and call.get("method") not in MAY_ANSWER_STATE else {}
            if path is not None and m and m.group(1) == "outputs":
                one = self.answered(path, target, int(m.group(2) or 0), left_out)
                if self.made_folds is not None:
                    self.folds[name] = self.made_folds
            self.keep(name, one)
            self.states.pop(name, None)

    def answered(self, path, target, k, left_out):
        """What tensor k of a function node is: whether it may be an estimator, and its element type where one output is one
        tensor."""
        if target is None:
            return {}
        if target[0] != "function":
            return {"path": path}
        outputs = _dicts(target[1].get("outputs"))
        one = {"path": path}
        if not answers_state(target[1]):
            one["state"] = False
        plain = not left_out and not target[1].get("python_bunch") and not any(
            o.get("sparse") or o.get("conditional") or o.get("entry_omits") or o.get("python_hidden") or o.get("split_lengths")
            or o.get("layout_of") or str(o.get("dtype")).upper() == "TEXT" or any(o.get(w) for w in OPEN_OUTPUT)
            for o in outputs)
        if plain and k < len(outputs):
            one["dtype"] = outputs[k].get("dtype")
        return one

    def leading(self, calls):
        """Two lists of leading values that several digested calls cannot share."""
        if sum(1 for c in calls if c.get("digest")) < 2:
            return
        lists = [x for x in _entries(self.x.get("expect")) if "name" not in x and "relation" not in x
                 and isinstance(x.get("values"), list)]
        for one, other in zip(lists, lists[1:]):
            near = float(one.get("atol") or 0) + float(other.get("atol") or 0)
            for a, b in zip(one["values"], other["values"]):
                same = a == b if isinstance(a, str) or isinstance(b, str) else abs(a - b) <= near
                if not same:
                    self.refuse("judged", "its list of expectations judges the first digested call alone, and states both "
                                "%r and %r as one value of it: digest each call in a test (or a rider) of its own" % (a, b))
                    return

    def read(self):
        x = self.x
        if x.get("expect_refusal"):
            return self.out
        if "function" in x:
            self.function_test()
            return self.out
        calls = _dicts(x.get("calls"))
        for call in calls:
            self.call(call)
        judged = self.judged(calls)
        if judged is not None:
            left_out = self.r.absent(judged["function"], judged.get("values")) if judged.get("function") else ()
            self.expectations(x.get("expect"), self.outputs(judged), judged.get("function") or judged["method"], left_out,
                              self.row(judged)[1])
        elif not calls and isinstance(x.get("call"), dict):
            cls = self.states["lane"][0]
            m = cls["methods"].get(x["call"].get("method")) if cls else None
            if m is not None and not answers_state(m):
                self.expectations(x.get("expect"), method_outputs(m, keys=grid_keys(x)), "%s.%s" % (cls["name"], m["name"]),
                                  row=m)
        self.leading(calls)
        for item in _dicts(x.get("digests")):
            k = item.get("digest_call")
            if _is_int(k) and 0 <= k < len(calls):
                self.expectations(item.get("expect"), self.outputs(calls[k]), calls[k].get("function") or calls[k].get("method"),
                                  row=self.row(calls[k])[1])
        return self.out

    def function_test(self):
        x, path = self.x, self.x["function"]
        f = self.r.function(path)
        form = x["verify"] if isinstance(x.get("verify"), dict) else x
        if f is None:
            return
        for k, m in enumerate(form.get("makes") or []):
            self.states["make:%d" % k] = self._state(m)
        for call in _dicts(form.get("calls")):
            self.call(call)
        self.arguments(self.r.callee(path, f, "function"), path, form)
        self.literal_preconditions(path, form)
        names = function_outputs(f)
        if names is not None:
            names = names | set(x.get("written") or ())
        self.expectations(x.get("expect"), names, path, self.r.absent(path, form.get("values")))
        # the calls after it run on the state the function answers ("on" -1)
        kind_name = next((o.get("kind_name") for o in _dicts(f.get("outputs")) if o.get("kind") == "state"), None)
        self.states["lane"] = (self.r.cls(kind_name), None)
        for call in _dicts(form.get("after")):
            self.call(call)


# ---- a file, and the tree


def test_problems(test, reader):
    """[(check, why)] of one test as its file writes it (less the derivation, which ALLOW decides)."""
    return Test(test, reader).read()


def file_problems(tests, reader, leads=None):
    """([(test, check, why)], [the tests that state a number and not where it comes from]) of one file's tests. `leads`: a
    list that takes (test, what) of each test for a human reading (LEADJUDGED)."""
    out, underived = [], []
    for test in _dicts(tests):
        name = test.get("lane", "?")
        read = Test(test, reader)
        out += [(name, check, why) for check, why in read.read()]
        if leads is not None and "function" not in test and not test.get("expect_refusal"):
            what = read.lead(_dicts(test.get("calls")))
            if what is not None:
                leads.append((name, what))
        for one in [test] + _dicts(test.get("digests")):
            if states_numbers(one) and not derived(one):
                underived.append(one.get("lane", "?"))
    return out, underived


_READER = None


def _start(t):
    global _READER
    _READER = Reader(t)


def _file(path):
    leads = []
    return (*file_problems(json.loads(Path(path).read_text(encoding="utf-8")).get("lanes"), _READER, leads), leads)


def read_allow(path=ALLOW):
    """(the names of the derivation list, what is wrong with the file itself): "count N" first, then a name a line."""
    lines = [s.strip() for s in Path(path).read_text(encoding="utf-8").splitlines()]
    lines = [s for s in lines if s and not s.startswith("#")]
    m = re.match(r"^count (\d+)$", lines[0]) if lines else None
    names, wrong = lines[1:] if m else lines, []
    if m is None or int(m.group(1)) != len(names) or len(set(names)) != len(names):
        wrong.append("%s: its first line is \"count N\", N the number of its names (%d), each once" % (
            Path(path).name, len(names)))
    if len(names) > ALLOW_MOST:
        wrong.append("%s holds %d names and the most it may hold is %d: the list only shrinks" % (
            Path(path).name, len(names), ALLOW_MOST))
    return names, wrong


def derivation_problems(underived, allowed):
    """The list against the tests: a test not on it, and a line that is not needed."""
    out = [(name, "derivation", "states a number and does not say how it was worked out: give its \"expect_source\" (or its "
            "arithmetic in \"note\"), never this library's own output") for name in sorted(set(underived) - set(allowed))]
    return out + [(name, "derivation", "is listed in %s and needs no line there any more (it says how its number was worked "
                   "out, or it is gone): delete the line and lower the count (--shrink does)" % ALLOW.name)
                  for name in sorted(set(allowed) - set(underived))]


def cores():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def test_files():
    one = SCHEMA / "verify_lanes.json"
    return ([one] if one.exists() else []) + sorted((SCHEMA / "verify_lanes.d").glob("*.json"))


def tree_read(manifest, schema_functions, files=None, leads=None):
    """(the problems of every test file, the tests whose numbers state no derivation), in the files' order. `leads`: a list
    that takes the tests for a human reading (`file_problems`)."""
    files = [str(p) for p in (test_files() if files is None else files)]
    workers = max(1, min(len(files), cores()))
    problems, underived = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_start, initargs=(tables(manifest, schema_functions),)) as pool:
        for found, missing, read in pool.map(_file, files, chunksize=max(1, len(files) // (4 * workers))):
            problems += found
            underived += missing
            if leads is not None:
                leads += read
    return problems, underived


def lead_lines(leads):
    """The report of the tests for a human reading, a line each, those whose judged call has an expect of its own first."""
    return ["LEADJUDGED %s: %s" % lead for lead in sorted(leads, key=lambda lead: "of its own too" not in lead[1])]


def tree_problems(manifest, schema_functions, leads=None):
    """[(test, check, why)] of the whole tree: what stops the generation. `leads`: as `tree_read`'s, which stop nothing."""
    problems, underived = tree_read(manifest, schema_functions, leads=leads)
    allowed, wrong = read_allow()
    return problems + [("-", "derivation", w) for w in wrong] + derivation_problems(underived, allowed)


def _schema_functions():
    import gen_verify_table  # (the reader of the functions' schema; the generator itself hands `tree_problems` its own)
    return gen_verify_table.schema_functions()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", metavar="FILE", help="write the refusals to FILE, a line each, and stop nothing")
    ap.add_argument("--shrink", action="store_true", help="delete from the derivation list the names that need no line")
    args = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest["estimators"] = list(manifest.get("estimators") or []) + list(
        json.loads(INTERNAL.read_text(encoding="utf-8")).get("estimators") or [])
    if args.shrink:
        _found, underived = tree_read(manifest, _schema_functions())
        head = [s for s in ALLOW.read_text(encoding="utf-8").splitlines() if s.startswith("#")]
        kept = [n for n in read_allow()[0] if n in set(underived)]
        ALLOW.write_text("\n".join(head + ["count %d" % len(kept)] + kept) + "\n", encoding="utf-8")
        print("check_verify_test_words: %d names left in %s" % (len(kept), ALLOW.name))
        return 0
    leads = []
    problems = tree_problems(manifest, _schema_functions(), leads)
    for line in lead_lines(leads):
        print(line)
    if args.list:
        Path(args.list).write_text("".join("%s\t%s\t%s\n" % p for p in problems), encoding="utf-8")
    else:
        for name, check, why in problems:
            print("VERIFY TEST %s: [%s] %s" % (name, check, why))
    print("check_verify_test_words: %d refused over %d files" % (len(problems), len(test_files())) if problems
          else "check_verify_test_words: ok")
    return 1 if problems and not args.list else 0


if __name__ == "__main__":
    sys.exit(main())
