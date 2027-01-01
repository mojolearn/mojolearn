#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""WHICH PARAMETERS NO TEST PASSES AT A VALUE OF ITS OWN. For every parameter of every public estimator's construction, of
every method and of every function: whether some verify test, C conformance case or member case ran it at a value that is
not its default. tools/ops/check_method_words.py asks the same of each served WORD of a method-like parameter; this one
asks it of every parameter, the numbers, booleans and arrays among them, once each.

    python3 tools/ops/parameter_coverage.py                    write docs/tests/latest/parameter_coverage.md and .tsv, whole
    python3 tools/ops/parameter_coverage.py --check            rc 1 with a line "PCOVER <what> <name> <parameter>" a finding
    python3 tools/ops/parameter_coverage.py --write-baseline   the baseline (below)
    python3 tools/ops/parameter_coverage.py --list FAMILY      the uncovered parameters of the families whose name holds FAMILY
        --jobs N   processes (0, the default: every core this process may use)

WHAT IS READ. The parameters: the manifest src/capi/mojolearn_api.json (the schema written out: copied parameters, shared
words and templates are in it) and, for what the schema refuses and which file a name stands in, src/core/schema/*.json and
functions/*.json. The tests: src/capi/tests/conformance.d, the one case file in which every verify test, conformance case and
member case stands normalized. Both are generated and committed; the merge check `schema` holds them to their sources, so a
test counts here once the generators have run. No library is loaded.

THE KINDS (column `kind`)
  word      a text, or one of stated words          number    boolean
  array     an array argument, or a list            object    an estimator, a program, a dict, a value of any form
  refused   the schema refuses every value but the default (or only None is taken, or the C library serves the value as
            another method, which its refusal names: return_std is predict_std), or the whole class (its
            "conformance_verify" says "Refused at construction"): nothing to cover, not counted. Where that other method
            takes a parameter of the same name ("python_flags": predict's level, predict_interval's level), the parameter
            keeps its own kind and is covered by that method's tests
  same      the schema says that every value gives the same answer ("same_answer": verbose, n_jobs, a backend's name): no
            value of it can be judged, so none is counted; the report lists them apart
  column    device and numeric_mode: each library is one device and one mode, and the verify runs on each: not counted
An argument an adapter fills, one Python never shows and one that only says where the answer is written (out=) have no row.

WHEN A PARAMETER IS COVERED (column `status`)
  covered   a call that RAN was given it at another value than its default: another number, the other truth value, another
            word, an optional array at all; a parameter with no default is covered when it is given.
  refused   every other value a test gives it is refused in that test: the value's admission ran, its effect did not.
  default   tests give it, always at its default.
  never     no test gives it.
A command of the verify that no verify test can run to its answer (verify_method_coverage.py RELEASE_CHECKS: its documents are of
the library's own schema, whose hash no written document states) is given its parameters by the native check named there; so is
an argument no written test can hold (NATIVE_GIVES: another call's RESULT by its handle, an exported file).
The last three are uncovered. A construction's parameter is given when the object later RUNS (a method call that is not
refused, or being handed to a call that runs): setting a value and reading it back covers nothing. A search's grid gives
its candidates to the one nested class that has a parameter of that name; so does set_params("step__name"). The arrays an
optimizer keeps (`params`) are no value of its construction through C: the hidden method that binds them gives them. A function that
a Session runs as a node (Session.function) is given its named arguments, and its positional ones by its signature.

WHAT THIS DOES NOT SAY: that the value changed the answer. A parameter accepted and ignored is covered by a test that passes
it; the test's stated value and its fault arm are what prove the effect.

THE BASELINE, tools/ops/parameter_coverage_baseline.tsv (name, parameter, kind), holds what was uncovered when it was first
written: whole when there is none, and from then on --write-baseline only takes lines away. --check: UNCOVERED, a parameter
that is uncovered and not in it (pass it in a verify test); STALE, a line that is covered now or names no parameter. With no
baseline --check reports the counts and passes.

PARALLEL: the schema files and the tests are the independent units, each in a pool of processes over the cores; the merge is
one pass over their answers. The report holds no date and no commit: the same sources write the same bytes.
"""
import argparse
import collections
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_method_words as MW  # noqa: E402  (which words a parameter serves)
import function_schema_file  # noqa: E402
import verify_method_coverage as MC  # noqa: E402  (a test as its calls: which class each is on)

REPORT = "docs/tests/latest/parameter_coverage"
BASELINE = "tools/ops/parameter_coverage_baseline.tsv"
COUNTED = ("word", "number", "boolean", "array", "object")
#: strongest first
STATUSES = ("covered", "refused", "default", "never")
#: the tests' sources, the one named first where several cover a parameter
SOURCES = ("verify", "case", "member")
#: a value that is no plain one: a state, a tensor, an array given as data, another call's answer
GIVEN = object()
#: (lane w1415) REFUSED WHATEVER IT IS GIVEN, where the schema has no word for it: several classes share the argument's row and some
#: of them have nothing it could mean, or the refusal is the body's own. {(the classes or the function paths), parameter: why no value
#: can be served}. A CLOSED TABLE, and an entry holds only while some test shows the refusal (`rows_of`: the status "refused"): one that
#: no test gives stays uncovered, and one that a test serves is covered.
BY_DESIGN = {
    (("GRUClassifier", "GRURegressor", "RNNClassifier", "RNNRegressor"), "c_0"): "a GRU and a plain RNN have no cell state (nn.GRU, nn.RNN)",
    (("SCVI",), "dataloader"): "a loader is an object of the caller's own language, which the core never runs",
    (("SCVI",), "return_numpy"): "False asks a pandas table: every adapter answers its own arrays",
    (("SCVI",), "save_anndata"): "the model keeps no data: there is none to save beside it",
    (("ExponentialAFTFitter",), "ancillary"): "the exponential law has one parameter, and no second one to model",
    (("RandomSurvivalForest",), "return_array"): "False asks objects of scikit-survival's own (StepFunction)",
    (("Sequential",), "return_indices"): "a chain hands one tensor from layer to layer: Session.max_pool3d answers the places too",
    (("chem.path_fingerprint",), "branched_paths"): "the reference publishes no specification of a branched subgraph's bit",
    (("signal.windows.kaiser_bessel_derived",), "sym"): "the window has no periodic form: SciPy refuses sym=False too",
    (("SingleCellData",), "release"): "the address of a function of the caller's own program",
    (("SingleCellData",), "release_context"): "the argument of a function of the caller's own program",
    (("Sequential",), "with_coord"): "the coordinates go to a second argument of the predictor: PyTorch's Sequential refuses one too",
    (("CausalLM",), "num_beams"): "of a stream: Hugging Face's generate refuses beam search with a streamer too",
    (("ConvTranspose2d", "ConvTranspose3d"), "padding_mode"): "PyTorch's transposed convolutions refuse every mode but 'zeros' too",
    (("HistGradientBoostingClassifier",), "loss"): "scikit-learn has the one loss, 'log_loss', and refuses every other word too",
    (("TreeExplainer",), "y"): "of the interaction values: a label is read by a loss alone, whose interactions SHAP refuses too",
    (("signal.qspline1d",), "lamb"): "SciPy has no smoothing quadratic spline in one dimension: it refuses every other lamb too",
    (("SLearner", "TLearner", "XLearner"), "allow_missing"): "the learners hand their models finite rows: impute first (SimpleImputer)",
    (("ConformalizedQuantileRegressor", "SplitConformalClassifier", "SplitConformalRegressor"), "predict_params_arrays"):
        "no model's predict or predict_proba takes an array beside X: the model refuses it by its name",
}
#: (lane w1440) WHAT NO VERIFY TEST CAN WRITE and a native check gives: {(function, parameter): the check}. A CLOSED TABLE, and an
#: entry holds only while the check's text names both in quotes (`native_gives`)
NATIVE_GIVES = {
    ("linalg.lu_solve", "lu_and_piv"): "src/capi/tests/function_smoke.c",  # (another call's RESULT, by its handle)
    ("models.verify_catalog_entry", "source"): "tests/native/catalog_entry_check.mojo",  # (an exported file, or its GraphIR)
}
#: the methods that only keep what they are handed: it runs with the object's next call (check_method_words.py HOLDING)
HOLDING = MW.HOLDING


# ---- the parameters

def kind_of(p):
    """The kind of a manifest parameter (module note)."""
    words = [w for w in str(p.get("value") or "").split("|") if w]
    plain = [w for w in words if w != "None"]
    choices = p.get("choices")
    if choices and set(choices) in ({"gpu", "cpu"}, {"fast", "identical"}):
        return "column"
    if words and not plain:
        return "refused"
    default = p.get("default")
    if p.get("reading") in ("estimator", "estimator_list", "scorer", "cv", "program", "param_grid"):
        return "object"
    if len(plain) >= 5 and default is not None:  # (a value of any form: its default says what it is)
        return {bool: "boolean", int: "number", float: "number", str: "word", list: "array"}.get(type(default), "object")
    if len(plain) >= 5:
        return "object"
    for kind, names in (("boolean", {"bool"}), ("number", {"int", "float"}), ("word", {"str"}),
                        ("array", {"array", "list", "tuple", "integers", "numbers", "texts", "bytes", "datetimes"})):
        if plain and set(plain) <= names:
            return kind
    if choices:
        return "word"
    if {"int", "float"} & set(plain):
        return "number"
    if {"array", "list", "tuple"} & set(plain):
        return "array"
    return "word" if "str" in plain else "boolean" if "bool" in plain else "object"


def has_row(p):
    """Whether a manifest parameter is an argument somebody gives (module note)."""
    return not (p.get("adapter_filled") or p.get("python_hidden") or p.get("adapter_language") or "dst_of" in p)


def param_spec(p):
    return {"name": p["name"], "kind": kind_of(p), "default": p.get("default_number", p.get("default")),
            "required": bool(p.get("required")), "aliases": list(p.get("aliases") or []),
            # the arrays an object keeps from its construction (an optimizer's params): through C this method takes them
            # (the named arrays of a model's construction too: a CausalLM's weights, which load_state_dict takes)
            "through": p.get("delivered_by")}


def array_spec(a, named=False):
    """An array argument, or a method's input (a scalar one is a number). `named`: of a method whose list of arrays holds each
    under the caller's own name (a conformal fit's fit_params_arrays: sample_weight), which is that argument's ("rest")."""
    return {"name": a["name"], "kind": "number" if a.get("scalar") else "array", "default": None,
            "required": not a.get("optional"), "aliases": [], "rest": bool((named or a.get("dict_of")) and a.get("variadic"))}


def specs_of(manifest):
    """{(owner, member): {name: spec}} of the manifest: (class, "") a construction, (class, method), (path, "") a function."""
    out = {}

    def table(params, arrays, named=False):
        rows = {}
        for spec in [param_spec(p) for p in params or [] if has_row(p)] + [array_spec(a, named) for a in arrays]:
            rows.setdefault(spec["name"], spec)
        return rows
    for e in manifest.get("estimators") or []:
        if e.get("c_pending"):
            continue
        out[e["name"], ""] = table(e.get("params"), [])
        for m in e.get("methods") or []:
            if not m.get("c_pending"):
                out[e["name"], m["name"]] = table(m.get("params"), list(m.get("inputs") or []) + list(m.get("arrays") or []),
                                                m.get("named") is True)
    for f in manifest.get("functions") or []:
        if not f.get("c_pending"):
            out[f["path"], ""] = table(f.get("params"), f.get("arrays") or [])
    return out


def refuses_all(p):
    """Whether a schema parameter refuses every value but its default."""
    if p.get("type") == "refuse_unless_default" or p.get("value") == "None":
        return True
    if p.get("c_refuse_unless_default"):
        # (lane w1347) the C library serves the value as a method of its own, which the refusal names (predict's level:
        # predict_interval; return_std: predict_std): the method's own parameters have their rows
        return True
    takes_none = "None" in str(p.get("value") or "").split("|")
    if p.get("type") == "enum" and len({MW.fold(w) for w in MW.served_spellings(p)}) + takes_none <= 1:
        return True
    ends = [p.get(word) for word in ("min", "max")]
    if all(isinstance(end, dict) and end.get("inclusive") is True for end in ends) \
            and ends[0].get("value") == ends[1].get("value") == p.get("default"):
        return True  # (lane w1373: a number whose range is its default alone: AutoARIMA's h, a parametric model's l1_ratio)
    for rule in p.get("refuse_when") or []:
        when = rule.get("if") if isinstance(rule, dict) else None
        if not isinstance(when, dict) or when.get("param") not in ("@self", p.get("name")) or len(when) != 2:
            continue  # (lane w1415: a rule may say the parameter by its own name: bayes.rhat's var_names)
        if when.get("differs_from_default") is True or (when.get("none") is False and p.get("default") is None) \
                or (when.get("truthy") is True and p.get("default") is False) \
                or (when.get("truthy") is False and p.get("default") is True):
            return True
    return False


def schema_file(path):
    """({owner: family}, {(owner, member, parameter)} refused, the same of those that change no answer, {(owner, member,
    parameter): method} of those a method of their own serves) of one schema file. The family is the file's name, a
    template's for the files that are its rows (the distributions)."""
    path = Path(path)
    families, refused, same_answer, served_by = {}, set(), set(), {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return families, refused, same_answer, served_by  # (gen_member_schema.py's finding)
    if not isinstance(doc, dict):
        return families, refused, same_answer, served_by
    family = path.stem
    if isinstance(doc.get("template"), str):
        family = doc["template"]
    if path.parent.name == "functions":
        family = "functions/" + family

    def take(owner, member, params):
        refused.update((owner, member, p["name"]) for p in params or [] if isinstance(p, dict) and p.get("name")
                       and refuses_all(p))
        same_answer.update((owner, member, p["name"]) for p in params or [] if isinstance(p, dict) and p.get("name")
                           and p.get("same_answer") is True)
    if doc.get("functions"):
        whole = function_schema_file.expand(doc, [])
        module = doc.get("module") or ""
        for f in whole.get("functions") or []:
            if isinstance(f, dict) and isinstance(f.get("name"), str):
                owner = (module + "." if module else "") + f["name"]
                families[owner] = family
                take(owner, "", f.get("params"))
    if doc.get("estimators"):
        MC._generator().member_schema().expand_copies(doc, path)
        for e in doc["estimators"]:
            if isinstance(e, dict) and isinstance(e.get("name"), str):
                families[e["name"]] = family
                take(e["name"], "", e.get("params"))
                if str((e.get("conformance_verify") or {}).get("none")).startswith("Refused at construction"):
                    refused.update((e["name"], "", p["name"]) for p in e.get("params") or [])  # (the class itself is refused)
                for m in e.get("methods") or []:
                    if isinstance(m, dict):
                        take(e["name"], str(m.get("name")), m.get("params"))
                        takes = {o.get("name"): {p.get("name") for p in o.get("params") or [] if isinstance(p, dict)}
                                 for o in e.get("methods") or [] if isinstance(o, dict)}
                        for flag in (m.get("python_flags") or {}).get("flags") or []:
                            if flag.get("name") in takes.get(flag.get("method"), ()):
                                served_by[e["name"], str(m.get("name")), flag["name"]] = flag["method"]
    return families, refused, same_answer, served_by


# ---- the values a test gives

def plain(item):
    """What a normalized value ({"param" | "key", "kind", ...}) or an array gives: None, a plain value, or GIVEN."""
    if any(item.get(word) for word in ("ref", "refs", "from", "saved", "json_dict", "text_of", "makes")):
        return GIVEN
    kind = item.get("kind")
    if kind in ("None", "none"):
        return None
    if item.get("value") is not None:
        return item["value"]
    if kind == "bool":
        return bool(item.get("integer", item.get("number", 0)))
    if kind == "int":
        return item.get("integer", 0)
    if kind == "float":
        return item.get("number", 0.0)
    if kind == "str":
        return item.get("text")
    if kind in ("numbers", "array"):
        return item.get("tuple", [])
    if kind in ("integers", "texts"):
        return item.get(kind) or []
    return GIVEN


def keyword(value):
    """A raw JSON keyword (a call's "keywords", a node's arguments) as `plain` gives it."""
    if isinstance(value, dict):
        if set(value) == {"float"}:
            return value["float"]
        return GIVEN
    return value


def given_of(call):
    """{name: value} of a call's values, arrays and keywords."""
    out = {}
    for item in call.get("values") or []:
        if isinstance(item, dict) and isinstance(item.get("key"), str):
            out[item["key"]] = plain(item)
    for item in call.get("arrays") or []:
        name = item.get("key", item.get("name")) if isinstance(item, dict) else None
        if isinstance(name, str) and not item.get("absent"):
            out[name] = GIVEN
        if isinstance(item, dict) and item.get("device") == "stream":
            out["stream"] = GIVEN  # (lane w1415: the handle of the stream that writes the array, which the runner hands to the run)
    out.update(construct_of(call.get("keywords")))
    return out


def construct_of(construct):
    """{name: value} of a construction or of keywords: a list of {"param", "kind", "value"}, or a mapping of JSON values."""
    if isinstance(construct, dict):
        return {k: keyword(v) for k, v in construct.items()}
    return {c["param"]: plain(c) for c in construct or [] if isinstance(c, dict) and isinstance(c.get("param"), str)}


def number(value):
    """A number, or the text of one JSON has not ("inf", "nan"); None for anything else."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.lower().lstrip("+-") in ("inf", "nan", "infinity"):
        return float(value)
    return None


def flat(value):
    out, stack = [], [value]
    while stack:
        v = stack.pop()
        if isinstance(v, list):
            stack.extend(reversed(v))
        else:
            out.append(v)
    return out


def same(a, b):
    """Whether two plain values are one value (1, 1.0 and True are; a word in another case is)."""
    if a is None or b is None:
        return a is b
    if isinstance(a, list) or isinstance(b, list):
        x, y = flat(a), flat(b)
        return isinstance(a, list) == isinstance(b, list) and len(x) == len(y) and all(map(same, x, y))
    x, y = number(a), number(b)
    if x is not None and y is not None:
        return x == y or (x != x and y != y)
    if isinstance(a, str) and isinstance(b, str):
        return a.lower() == b.lower()
    return x is None and y is None and a == b


def differs(value, spec):
    """Whether `value` is another value than the parameter's default."""
    if value is GIVEN:
        return True
    if spec["required"]:
        return value is not None
    return not same(value, spec["default"])


# ---- one test

class Trace:
    """The objects a test makes with what they were given, and what its calls that ran were given. `found` is
    {(owner, member, parameter): [the status's place in STATUSES, the source's in SOURCES, the test]}."""

    def __init__(self, classes, specs, source, found):
        self.classes, self.specs, self.source, self.found = classes, specs, SOURCES.index(source), found
        self.test, self.refused, self.objects = "", False, {}

    def begin(self, test, refused=False):
        self.test, self.refused, self.objects = test, refused, {}

    def spec(self, owner, member, name):
        table = self.specs.get((owner, member)) or {}
        if name in table:
            return table[name]
        for spec in table.values():
            if name in spec["aliases"]:
                return spec
        # (a list's item "x_0", a table's part "X.data")
        return table.get(name.split(".")[0]) or table.get(name.rstrip("0123456789").rstrip("_"))

    def credit(self, owner, member, given, refused=False):
        for name, value in given.items():
            spec = self.spec(owner, member, name)
            if spec is None and value is GIVEN:
                spec = next((s for s in (self.specs.get((owner, member)) or {}).values() if s.get("rest")), None)
            if spec is None:
                continue
            status = 2 if not differs(value, spec) else 1 if refused or self.refused else 0
            row, key = [status, self.source, self.test], (owner, member, spec["name"])
            if key not in self.found or row < self.found[key]:
                self.found[key] = row

    def new(self, node, word, given, holds=(), nested=()):
        """An object made by class or named constructor `word`."""
        self.objects[node] = {"word": word, "cls": self.classes.built(word), "given": dict(given), "holds": set(holds),
                              "nested": list(nested), "kept": []}
        if self.classes.built(word) != word:  # (a named constructor is itself a call)
            self.credit(word, "", given)

    def held(self, node):
        """`node` and every object it holds, at any depth."""
        found, stack = [], [node]
        while stack:
            n = stack.pop()
            if n in self.objects and n not in found:
                found.append(n)
                stack.extend(self.objects[n]["holds"])
        return found

    def ran(self, node, refused=False):
        """The object runs, and every object it holds with it."""
        held = self.held(node)
        for n in held:
            it = self.objects[n]
            self.credit(it["word"], "", it["given"], refused)
            if it["word"] != it["cls"]:
                self.credit(it["cls"], "", it["given"], refused)
            for owner, member, given in it["kept"]:
                self.credit(owner, member, given, refused)
        for n in held:
            for name, value in self.objects[n]["nested"]:
                owners = {self.objects[k]["cls"] for k in held if k != n
                          and name in (self.specs.get((self.objects[k]["cls"], "")) or {})}
                if len(owners) == 1:
                    self.credit(owners.pop(), "", {name: value}, refused)

    def update(self, node, given):
        """set_params."""
        if node in self.objects:
            for name, value in given.items():
                if "__" in name:
                    self.objects[node]["nested"].append((name.rsplit("__", 1)[1], value))
                else:
                    self.objects[node]["given"][name] = value

    def method(self, node, cls, name, given, holds=(), refused=False):
        """A method called on `node`, an object of class `cls`."""
        if name == "set_params":
            if not refused:
                self.update(node, given)
            return
        if ":" in name and not any(owner == cls and member for owner, member in self.specs):
            self.ran(node, refused)  # (a record without methods, TensorInfo: its attributes are its answers)
            return
        if name.startswith("attribute:") and name[10:] not in (self.objects.get(node) or {"given": {}})["given"] and any(
                s["kind"] == "array" and s["required"] and not s.get("through") for s in (self.specs.get((cls, "")) or {}).values()):
            self.ran(node, refused)  # (lane w1415: a class whose construction takes the data fits there, kriging: what it fitted is read)
            return
        if name == "attribute:bounds" and node in self.objects:
            # (a kernel's `bounds` are the logarithms of the bounds it was made with: the one answer they have without a search)
            it = self.objects[node]
            self.credit(it["cls"], "", {k: v for k, v in it["given"].items() if k.endswith("_bounds")}, refused)
            return
        if ":" in name or (name in MC.SHARED and self.classes.method(cls, name) is None):
            return  # (an attribute or a parameter read, a save: nothing runs)
        if name in HOLDING and not refused:
            if node in self.objects:
                self.objects[node]["kept"].append((cls, name, given))
                self.objects[node]["holds"] |= set(holds)
            return
        self.credit(cls, name, given, refused)
        for spec in (self.specs.get((cls, "")) or {}).values():
            if spec.get("through") == name:
                self.credit(cls, "", {spec["name"]: GIVEN}, refused)
                self.credit(cls, name, {spec["name"]: GIVEN}, refused)  # (the method's own block of that name: load_layers' layers)
        self.ran(node, refused)
        for other in holds:
            self.ran(other, refused)
        if name == "function" and cls == "Session":
            self.node(given, refused)

    def function(self, path, given, holds=(), refused=False):
        self.credit(path, "", given, refused)
        for other in holds:
            self.ran(other, refused)

    def node(self, given, refused):
        """The function, or the estimator's construction or method, that a Session runs as a node."""
        path = given.get("function")
        try:
            named, placed = [json.loads(given[w]) if isinstance(given.get(w), str) else None for w in ("arguments", "positional")]
        except ValueError:
            return  # (check_verify_test_words.py's finding)
        if not isinstance(path, str):
            return
        cls, _, member = path.partition(".")
        if (path, "") in self.specs and path[:1].islower():
            owner, member, order = path, "", [a["name"] for a in (self.classes.by_path.get(path) or {}).get("signature") or []]
        elif path in self.classes.by_class:
            owner, member, order = path, "", list(self.specs.get((path, "")) or {})
        elif cls in self.classes.by_class and self.classes.method(cls, member):
            owner, order = cls, ["@self"] + list(self.classes.method(cls, member).get("positional") or [])
        else:
            return
        values = dict(zip(order, placed)) if isinstance(placed, list) else {}
        values.update(named if isinstance(named, dict) else {})
        self.credit(owner, member, {k: keyword(v) for k, v in values.items() if not k.startswith("@")}, refused)
        if isinstance(values.get("@new"), dict):  # (lane w1415: the settings of a class a Session constructs)
            self.credit(path, "", {k: keyword(v) for k, v in values["@new"].items()}, refused)
        for v in values.values():
            if isinstance(v, dict) and isinstance(v.get("@make"), str):
                self.credit(v["@make"], "", {k: keyword(x) for k, x in v.items() if k != "@make"}, refused)


def grid_of(grid):
    """[(parameter, candidate)] of a search's grid entries."""
    return [(g["key"].rsplit("__", 1)[-1], plain(v)) for g in grid or [] if isinstance(g.get("key"), str)
            for v in g.get("values") or [] if isinstance(v, dict)]


def filled(trace, cls, fill):
    """The arrays a rule fills ({"method", "fill", "words"}): every one the method declares."""
    if isinstance(fill, dict) and isinstance(fill.get("method"), str):
        m = trace.classes.method(cls, fill["method"]) or {}
        trace.credit(cls, fill["method"], {a["name"]: GIVEN for a in m.get("arrays") or []})


def makes(trace, run, listed):
    """A test's "makes": each an object, or the state a function or an earlier make's method answers."""
    run.makes(listed)
    for k, mk in enumerate(listed or []):
        node = ("make", k)
        given = construct_of(mk.get("construct"))
        given.update({r["param"]: GIVEN for r in mk.get("refs") or [] if isinstance(r, dict) and r.get("param")})
        holds = run.nodes([mk.get("refs"), mk.get("construct")]) - {node}
        via = mk.get("call_make")
        if isinstance(via, dict):
            on = ("make", int(via.get("on", 0)))
            trace.method(on, run.cls_of.get(on), via.get("method", ""), given_of(via))
            trace.new(node, run.cls_of.get(node) or "", {})
        elif mk.get("function"):
            trace.function(mk["function"], given, holds)
            trace.new(node, run.cls_of.get(node) or "", {}, holds)
        else:
            trace.new(node, mk.get("estimator") or "", given, holds, grid_of(mk.get("grid")))
        filled(trace, run.cls_of.get(node), mk.get("arrays"))
        if mk.get("fit"):
            arrays = given_of({"arrays": mk["fit_arrays"]}) if mk.get("fit_arrays") else {"X": GIVEN, "y": GIVEN}
            trace.method(node, run.cls_of.get(node), mk["fit"] if isinstance(mk["fit"], str) else "fit", arrays)


def calls(trace, run, listed, home=("lane",), tag="call"):
    """A test's calls, in order."""
    refusals = len(run.refused)
    at = run.calls(listed, home, tag)
    for k, call in enumerate(listed or []):
        given, holds, node = given_of(call), run.nodes(call.get("values")), (tag, k)
        refused = at[k] is None
        if call.get("function"):
            trace.function(call["function"], given, holds, refused)
        elif call.get("make"):
            if refused:
                trace.credit(call["make"], "", given, True)
            else:
                trace.new(node, call["make"], given, holds)
                if call.get("fit"):
                    trace.method(node, run.cls_of.get(node), call["fit"], {"X": GIVEN, "y": GIVEN})
        elif call.get("load"):
            if not refused:
                trace.new(node, call.get("class") or "", {})
        else:
            on = home if call.get("on", -1) == -1 else run.node(call.get("on"))
            cls = run.refused[refusals]["cls"] if refused else run.cls_of.get(on)
            trace.method(on, cls, call.get("method") or "", given, holds, refused)
        refusals += refused


def estimator_test(trace, src):
    """An estimator's verify test, or an estimator's own conformance case (which the verify runs as well)."""
    home, run = ("lane",), MC.Run(trace.classes)
    word = src.get("estimator") or src["name"]
    run.cls_of[home] = cls = trace.classes.built(word)
    makes(trace, run, src.get("makes"))
    given = construct_of(src.get("construct"))
    given.update({r["param"]: GIVEN for r in src.get("refs") or [] if isinstance(r, dict) and r.get("param")})
    holds = run.nodes([src.get("refs"), src.get("construct")])
    for param, spec in sorted((src.get("refs_call") or {}).items()):
        via, given[param] = spec["call_make"], GIVEN
        on = ("make", int(via.get("on", 0)))
        trace.method(on, run.cls_of.get(on), via.get("method") or "", given_of(via))
    trace.new(home, word, given, holds, grid_of(src.get("grid")))
    filled(trace, cls, src.get("arrays"))
    after = bool(src.get("set_params_after_fit"))
    if src.get("set_params") and not after:
        trace.update(home, construct_of(src["set_params"]))
    fits = src.get("fit_method", "fit")

    def fit():
        if not fits:
            return
        own = src.get("fit_output") or {}
        inputs = given_of({"arrays": own.get("arrays")}) if own else \
            {"source": GIVEN} if src.get("fit_source") else {"X": GIVEN, "y": GIVEN}
        inputs.update(construct_of(src.get("fit_keywords")))
        inputs.update(given_of({"arrays": src.get("fit_block")}))
        if src.get("sample_weight"):
            inputs["sample_weight"] = GIVEN
        for name in ["partial_fit" if src.get("fit_partial") else fits] + ["partial_fit"] * bool(src.get("partial_fits")):
            trace.method(home, cls, name, inputs)
        if src.get("set_params") and after:
            trace.update(home, construct_of(src["set_params"]))
            trace.method(home, cls, fits, inputs)
    if src.get("calls_first"):
        calls(trace, run, src.get("calls"))
        fit()
    else:
        fit()
        calls(trace, run, src.get("calls"))
    peer = src.get("peer")
    if isinstance(peer, dict):
        held = {r["param"]: GIVEN for r in peer.get("refs") or [] if isinstance(r, dict) and r.get("param")}
        trace.new(("peer",), peer.get("estimator") or "", dict(construct_of(peer.get("construct")), **held),
                  run.nodes(peer.get("refs")))
        trace.method(("peer",), trace.classes.built(peer.get("estimator") or ""), peer.get("method") or "", {})
    call = src.get("call")
    if isinstance(call, dict):
        inputs = dict.fromkeys({"x": ["X"], "xy": ["X", "y"]}.get(call.get("input"), []), GIVEN)
        trace.method(home, cls, call.get("method") or "", dict(inputs, **given_of(call)))


def function_test(trace, path, form):
    """A function's verify test, its conformance case, or its case on a made estimator."""
    main, run = ("lane",), MC.Run(trace.classes)
    if isinstance(form.get("make"), dict):
        mk = form["make"]
        makes(trace, run, [{"estimator": mk.get("estimator"), "construct": mk.get("construct"),
                            "fit": form.get("prefit") is not None, "fit_arrays": form.get("prefit")}])
        trace.function(path, dict(given_of(form), **{form.get("estimator_key") or "": GIVEN}), [("make", 0)])
        return
    makes(trace, run, form.get("makes"))
    calls(trace, run, form.get("calls"))
    holds = run.nodes(form.get("values"))
    trace.function(path, given_of(form), holds)
    run.function(path, holds, main, {"values": form.get("values"), "arrays": form.get("arrays")})
    calls(trace, run, form.get("after"), main, "after")


def refused_everywhere(refusal):
    return any(r.get("column", "any") == "any" and not r.get("or_served") for r in refusal or [])


def member_case(trace, case):
    """A member case (tools/ops/conformance_cases.py `_member_case`), its calls in order."""
    states = {}  # "$name" -> class
    classes = trace.classes

    def new(name, word, listed):
        trace.new(name, word, construct_of(listed), {r for c in listed or [] for r in [c.get("ref")] + list(c.get("refs") or [])
                                                     if r})
        states[name] = classes.built(word)
    if case.get("estimator"):
        new("$self", case["estimator"], case.get("construct"))
        if refused_everywhere(case.get("refusal")):
            trace.ran("$self", True)
            return
    for call in case.get("calls") or []:
        op, on, name = call.get("op"), call.get("on") or "$self", call.get("name") or ""
        refused = refused_everywhere(call.get("refusal"))
        given = given_of(call)
        holds = {r for v in call.get("values") or [] for r in [v.get("ref")] + list(v.get("refs") or []) if r}
        answer = None
        if op == "make":
            if refused:
                trace.credit(name, "", construct_of(call.get("construct")), True)
            else:
                new(call["as"], name, call.get("construct"))
        elif op == "clone" and on in trace.objects:
            it = trace.objects[on]
            trace.new(call["as"], it["word"], it["given"], it["holds"], it["nested"])
            states[call["as"]] = it["cls"]
        elif op in ("load", "state_load"):
            trace.new(call["as"], states.get(on) or "", {})
            states[call["as"]] = states.get(on)
        elif op in ("save", "state_save", "damage"):
            states[call.get("as") or ""] = states.get(on)
        elif op == "set_params" and not refused:
            trace.update(on, given)
        elif op == "function":
            trace.function(name, given, holds, refused)
            answer = classes.by_path.get(name)
        elif op == "method":
            trace.method(on, states.get(on), name, given, holds, refused)
            answer = classes.method(states.get(on), name)
        for taken in call.get("states") or []:
            made = [o.get("kind_name") for o in (answer or {}).get("outputs") or [] if o.get("name") == taken.get("of")]
            trace.new(taken["as"], (made[0] if made else "") or "", {})
            states[taken["as"]] = made[0] if made else None


# ---- the workers

_WORKER = {}


def start(manifest):
    """A worker's tables, read once (`manifest`: a path, or the document)."""
    doc = manifest if isinstance(manifest, dict) else json.loads(Path(manifest).read_text())
    _WORKER.update(classes=MC.Classes(doc), specs=specs_of(doc))


def read_tests(part):
    """{(owner, member, parameter): [status, source, test]} of a list of (what, record): "E" an estimator's conformance
    record, "V" a verify test, "X" a function's conformance record, "M" a member case."""
    found = {}
    traces = {source: Trace(_WORKER["classes"], _WORKER["specs"], source, found) for source in SOURCES}
    for what, record in part:
        if what == "M":
            trace = traces["member"]
            trace.begin("%s.%s" % (record.get("lane"), record.get("name")))
            member_case(trace, record)
        elif what == "E":
            own = record.get("verify")
            if own is None and (record.get("skip") in MC._generator().SKIP_WHY or not record.get("digest")):
                continue
            src = own or record
            trace = traces["verify"]
            trace.begin(record["name"], bool(src.get("expect_refusal")) and src.get("refusal_column") != "cpu")
            estimator_test(trace, dict(src, name=record["name"]))
        elif what == "V" and "function" not in record:
            src, trace = record["verify"], traces["verify"]
            trace.begin(record["name"], bool(src.get("expect_refusal")) and src.get("refusal_column") != "cpu")
            estimator_test(trace, dict(src, name=record["name"]))
        elif what == "V":
            trace = traces["verify"]
            trace.begin(record["name"], bool(record.get("expect_refusal")))
            function_test(trace, record["function"], record.get("verify") or record)
        elif what == "X":
            path = record["function"]
            if record.get("verify"):
                traces["verify"].begin(path)
                function_test(traces["verify"], path, record["verify"])
            for k, case in enumerate(list(record.get("cases") or []) + list(record.get("estimator_cases") or [])):
                traces["case"].begin("%s#%d" % (path, k), bool(case.get("refusal")))
                function_test(traces["case"], path, case)
    return found


def merged(parts):
    out = {}
    for part in parts:
        for key, row in part.items():
            if key not in out or row < out[key]:
                out[key] = row
    return out


def units_of(member, function):
    """Every test of the two conformance documents (gen_verify_table.py `load_conformance`)."""
    return [("E", e) for e in member.get("estimators") or []] + [("V", v) for v in member.get("verify_lanes") or []] \
        + [("X", f) for f in function.get("functions") or []] + [("M", m) for m in member.get("member_cases") or []]


# ---- the rows

def name_of(owner, member):
    return owner + "." + member if member else owner


def by_design(owner, name):
    """Why no value of this parameter can be served, by BY_DESIGN; None where the table does not say so."""
    return next((why for (owners, param), why in BY_DESIGN.items() if param == name and owner in owners), None)


def native_gives(repo=REPO):
    """{(a command that verify_method_coverage.py RELEASE_CHECKS leaves to its native check, a parameter): that check}, for each
    word in quotes of the check's functions that name the command (lane w1415); and NATIVE_GIVES' entries whose check names both."""
    out = {}
    for (path, word), check in NATIVE_GIVES.items():
        text = (repo / check).read_text(encoding="utf-8")
        if '"%s"' % path in text and '"%s"' % word in text:
            out[path, word] = check
    for path, check in MC.RELEASE_CHECKS.items():
        for body in (repo / check).read_text(encoding="utf-8").split("\ndef ")[1:]:
            if '"%s"' % path in body:
                out.update(((path, word), check) for word in re.findall(r'"([a-z_]+)"', body))
    return out


def rows_of(specs, families, refused, found, doc_refused=(), same_answer=(), served_by=(), native=()):
    """[{"family", "name", "param", "kind", "default", "status", "test"}], by family, name and the schema's order.
    `served_by`: a parameter whose value another method takes under the same name has that method's tests. `native`:
    `native_gives`' answer."""
    rows, native = [], dict(native)
    served_by, always = dict(served_by), MC.ALWAYS_REFUSES
    for (owner, member), table in specs.items():
        for spec in table.values():
            key = (owner, member, spec["name"])
            method = served_by.get(key)
            # (a method whose one answer is its refusal, verify_method_coverage.py T8, has no argument to cover)
            kind = spec["kind"] if method else "refused" if key in refused or key in doc_refused or (owner, member) in always \
                else "same" if key in same_answer else spec["kind"]
            status, test = "", ""
            if kind in COUNTED:
                at = found.get((owner, method, spec["name"]) if method else key)
                status = STATUSES[at[0]] if at else "never"
                test = "%s:%s" % (SOURCES[at[1]], at[2]) if at else ""
                if status != "covered" and (owner, spec["name"]) in native:
                    status, test = "covered", "native:" + native[owner, spec["name"]]
                if status == "refused" and by_design(owner, spec["name"]):
                    kind, status, test = "refused", "", ""
            rows.append({"family": families.get(owner) or "(made)", "name": name_of(owner, member), "param": spec["name"],
                         "kind": kind, "default": "-" if spec["required"] else json.dumps(spec["default"]),
                         "status": status, "test": test})
    return sorted(rows, key=lambda r: (r["family"], r["name"]))


def declared_refusals(manifest):
    """The layer declarations' refused arguments: those classes are made from Sequential's rows, so no schema file lists
    them; each such argument has the words of gen_member_schema.py DECLARATION_REFUSED."""
    said = MC._generator().member_schema().DECLARATION_REFUSED
    return {(e["name"], "", p["name"]) for e in manifest.get("estimators") or [] for p in e.get("params") or []
            if p["name"] in said and p.get("doc") == said[p["name"]][4]}


def read_all(jobs=0, repo=REPO):
    """The rows of this tree."""
    G = MC._generator()
    member, function = G.load_conformance()
    manifest = json.loads(G.MANIFEST.read_text())
    schema = repo / "src" / "core" / "schema"
    files = [str(p) for p in sorted(schema.glob("*.json")) + sorted((schema / "functions").glob("*.json"))
             if p.name != "verify_lanes.json"]
    jobs = jobs or MC.cores()
    parts = MC._parts(units_of(member, function), jobs * 4)
    if jobs == 1:
        start(manifest)
        read, tests = [schema_file(p) for p in files], [read_tests(part) for part in parts]
    else:
        with ProcessPoolExecutor(max_workers=jobs, initializer=start, initargs=(str(G.MANIFEST),)) as pool:
            tests = pool.map(read_tests, parts)
            read = list(pool.map(schema_file, files, chunksize=4))
            tests = list(tests)
    families, refused, same_answer, served_by = {}, set(), set(), {}
    for owners, held, alike, served in read:
        families.update(owners)
        refused |= held
        same_answer |= alike
        served_by.update(served)
    return rows_of(specs_of(manifest), families, refused, merged(tests), declared_refusals(manifest), same_answer, served_by,
                   native_gives(repo))


# ---- the report, the baseline and the check

def counted(rows):
    return [r for r in rows if r["kind"] in COUNTED]


def uncovered(rows):
    return [r for r in counted(rows) if r["status"] != "covered"]


def families_of(rows):
    """{family: Counter of "parameters", the statuses and "uncovered <kind>"}."""
    out = {}
    for r in rows:
        c = out.setdefault(r["family"], collections.Counter())
        if r["kind"] not in COUNTED:
            c["not counted"] += 1
            continue
        c["parameters"] += 1
        c[r["status"]] += 1
        if r["status"] != "covered":
            c["uncovered"] += 1
            c["uncovered " + r["kind"]] += 1
    return out


def markdown(rows):
    counts = families_of(rows)
    total = sum(counts.values(), collections.Counter())
    names = ["parameters", "covered", "uncovered"] + ["uncovered " + k for k in COUNTED] + list(STATUSES[1:]) + ["not counted"]
    lines = ["# Which parameters a test passes at a value of its own", "",
             "Written by `python3 tools/ops/parameter_coverage.py` from the schema and the tests; every run writes it whole. What the words",
             "mean is in that file's note; `parameter_coverage.tsv` has a line per parameter with a test that passes it.", "",
             "| family | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    order = sorted(counts.items(), key=lambda kv: (-kv[1]["uncovered"], kv[0]))
    for family, c in [("all", total)] + order:
        lines.append("| %s | %s |" % (family, " | ".join(str(c[n]) for n in names)))
    lines += ["", "## Uncovered, by family", ""]
    owed = {}
    for r in uncovered(rows):
        owed.setdefault(r["family"], {}).setdefault(r["name"], []).append(
            r["param"] + ("" if r["status"] == "never" else " (%s)" % r["status"]))
    for family, by_name in sorted(owed.items()):
        lines += ["### %s" % family, ""] + ["- `%s`: %s" % (name, ", ".join(params)) for name, params in by_name.items()] + [""]
    alike = {}
    for r in rows:
        if r["kind"] == "same":
            alike.setdefault(r["name"], []).append(r["param"])
    if alike:
        lines += ["## Every value gives the same answer (the schema's \"same_answer\")", ""]
        lines += ["- `%s`: %s" % (name, ", ".join(params)) for name, params in sorted(alike.items())]
    return "\n".join(lines).rstrip("\n") + "\n"


COLUMNS = ("family", "name", "param", "kind", "default", "status", "test")


def tsv(rows):
    return "".join("\t".join(str(r[c]).replace("\t", " ").replace("\n", " ") for c in COLUMNS) + "\n"
                   for r in [dict(zip(COLUMNS, COLUMNS))] + rows)


def read_baseline(path):
    """{(name, parameter)} of the baseline, or None when there is none."""
    if not path.is_file():
        return None
    return {tuple(line.split("\t")[:2]) for line in path.read_text().splitlines() if line and not line.startswith("#")}


def baseline_text(rows):
    return ("# The parameters that no test passes at a value of its own: what tools/ops/parameter_coverage.py --check lets pass.\n"
            "# WRITTEN BY --write-baseline, never by hand. IT ONLY SHRINKS: a line that is covered now fails the check, none is added.\n"
            "# name\tparameter\tkind\n" + "".join("%s\t%s\t%s\n" % r for r in sorted(rows)))


def findings(rows, baseline):
    owed = {(r["name"], r["param"]): r for r in uncovered(rows)}
    out = ["PCOVER UNCOVERED %s %s: a %s that tests give %s; pass it at another value in a verify test" % (
        *key, r["kind"], {"never": "never", "default": "at its default only", "refused": "only where it is refused"}[r["status"]])
        for key, r in sorted(owed.items()) if key not in baseline]
    return out + ["PCOVER STALE %s %s: covered now, or no such parameter: --write-baseline takes the line away" % key
                  for key in sorted(baseline - set(owed))]


def summary(rows):
    n, owed = len(counted(rows)), uncovered(rows)
    kinds = collections.Counter(r["kind"] for r in owed)
    return "%d parameters, %d covered, %d uncovered (%s), %d not counted" % (
        n, n - len(owed), len(owed), ", ".join("%d %s" % (kinds[k], k) for k in COUNTED), len(rows) - n)


def main(argv=None, rows=None, repo=REPO):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--check", action="store_true", help="compare with the baseline; writes nothing")
    what.add_argument("--write-baseline", action="store_true", help="write the baseline: whole when there is none, else only less")
    what.add_argument("--list", metavar="FAMILY", help="print the uncovered parameters of the families whose name holds FAMILY")
    ap.add_argument("--jobs", type=int, default=0, help="processes (0: every core)")
    args = ap.parse_args(argv)
    rows = read_all(args.jobs, repo) if rows is None else rows
    path = repo / BASELINE
    baseline = read_baseline(path)
    if args.list is not None:
        for r in uncovered(rows):
            if args.list in r["family"]:
                print("\t".join((r["family"], r["name"], r["param"], r["kind"], r["default"], r["status"], r["test"])))
        return 0
    if args.write_baseline:
        owed = {(r["name"], r["param"], r["kind"]) for r in uncovered(rows)}
        if baseline is not None:
            owed = {r for r in owed if r[:2] in baseline}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(baseline_text(owed))
        print("parameter_coverage: %s: %d lines%s" % (BASELINE, len(owed), "" if baseline is None else
                                                      " (%d taken away)" % (len(baseline) - len(owed))))
        return 0
    if args.check:
        lines = findings(rows, baseline) if baseline is not None else []
        for line in lines:
            print(line)
        print("parameter_coverage: %s; %s" % (summary(rows), "%d problems" % len(lines) if baseline is not None else
                                              "no baseline: nothing is held (--write-baseline writes it)"))
        return 1 if lines else 0
    for suffix, text in ((".md", markdown(rows)), (".tsv", tsv(rows))):
        out = repo / (REPORT + suffix)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
    print("parameter_coverage: %s.md and .tsv: %s" % (REPORT, summary(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
