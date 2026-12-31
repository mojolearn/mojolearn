#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE CATALOG: what every public operation of this library is, as data a program reads (docs/ARCHITECTURE.md "Reachable by a
program, not only by a person"; docs/plans/OPEN_WORK_0.9.2.md "Helping AI agents use Mojolearn").

    python3 tools/ops/gen_catalog.py --out DIR      write the catalog into DIR (the package step: tools/ops/package_parts.py)
    python3 tools/ops/gen_catalog.py --check DIR    rc 1 when DIR's catalog is not what this would write

NOTHING HERE IS TYPED BY HAND AND NOTHING IS PARSED A SECOND TIME. Each fact is read from the place the library reads it:

  what there is, its values, arrays, outputs, docs   src/capi/mojolearn_api.json through adapter_templates/plan.py (the call plans)
  its Python signature                               adapter_templates/python_template.py: the very `def` lines the package has
  its derivative rule and the arguments it serves    the rules' registrations (rule_readers.py), and the verify tests that read a
                                                     gradient back (`lane_gradients`)
  why it has no gradient; what a Program holds       src/core/schema/gradient_reasons.tsv and the schema; src/autograd/op_declared.mojo
                                                     (capability_facts.py; capability_coverage.py counts them)
  what a call copies between host and device         the verify tests that count it (`lane_transfers`)
  the verify tests that run it                       src/core/verify_coverage.tsv (gen_verify_table.py writes it)
  other words for it, the version that first had it  the schema's own "keywords" and "since" (src/core/schema/)
  a program that uses it                             recipes/<name>/ and the doc's own example

WHAT IS WRITTEN (UTF-8; a tab between columns; no header line but where it is said; a line ends with "\\n"):

  index.tsv             a line per operation, sorted by path in byte order: path, kind (function | estimator), domain, facets (a
                        decimal integer: bit b of facets.tsv is 1 << b), shard, offset and length in bytes of its entry in the shard
                        (the line's end is not counted), summary, keywords
  shards/<domain>.jsonl an operation a line, in the index's order: the whole answer of `describe` (`entry_of`). In a row of its lists
                        (a parameter, a return, an attribute) a member that nothing states is left out
  facets.tsv            bit, name, meaning (FACETS): a reader finds a facet by its name here, so a new one needs no change of it
  recipes.tsv           with a header line; a line per recipe and language: name, title, keywords, path (of the file, under the
                        catalog), language, operations (the paths it uses, a space between)
  recipes/<name>/       the recipes' files
  installed.json        the package version, the schema hash, the counts, the commit

A path is what a user writes after `mojolearn.`; its domain is its first part, and `mojolearn` for the names of the package itself.
catalog/languages/ and catalog/portability.tsv are gen_catalog_languages.py's: neither written nor judged here.

TO ADD A FACET: one row of FACETS, with the function that answers it from the facts of an operation (`Facts`) and, in a comment, where
the fact comes from. A fact that has no source is not guessed: it is added to its source first.

UNTANGLED: this file is in no key (tools/ops/capi_split.py KEY_BUILD): an edit of it, or of what it alone reads, rebuilds and
reverifies nothing. PARALLEL: the verify tests' files, then the operations, each over the cores (fork_map.py).
"""
import argparse
import ast
import json
import re
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import capability_facts  # noqa: E402  (why there is no gradient, what a Program holds and is told)
import fork_map  # noqa: E402
import gen_import_formats  # noqa: E402  (the reader of the names kept out of the public docs)
import gen_member_schema  # noqa: E402  (SEED_PARAMS: the names a seed is given by)
import gen_verify_table  # noqa: E402  (which verify tests run on the CPU by their own setting)
import rule_readers  # noqa: E402
from adapter_templates import plan, python_template as PT, views  # noqa: E402
from adapter_templates.summary import summary as sentence  # noqa: E402  (the one rule of a doc's first sentence)

#: the catalog's own format number, raised when a reader of the one before would misread it (a new column, member, facet or file is
#: none): the core refuses another than its own (src/catalog/kept.mojo CATALOG_FORMAT)
FORMAT = 1
#: what this file owns in the catalog's directory; everything else there is another generator's
OWN = ("index.tsv", "facets.tsv", "recipes.tsv", "installed.json")
OWN_DIRS = ("shards", "recipes")
#: the longest summary of an index line; the whole one is in the entry
SUMMARY_MAX = 160
#: the language of a recipe's file by its suffix, in the order the files of one recipe are listed: the first is its default
LANGUAGE_OF = {".py": "python", ".c": "c", ".cpp": "cpp", ".rs": "rust", ".go": "go", ".jl": "julia", ".R": "r", ".m": "matlab",
               ".lean": "lean", ".mojo": "mojo"}
#: how many of the verify tests of an operation its entry names (KMeans has 38, Ridge 122): its own first
TESTS_NAMED = 5
#: what `restrictions` says of a rule that nothing says the arguments of
UNNAMED = "Gradient: It has a derivative rule; the arguments the rule serves are not listed"
#: how a note begins that names a family whose words the rules' reader could not run: what its rules serve is then missing from every
#: entry, so nothing is written (`main`) and the merge check fails (capability_coverage.py)
UNREAD = "UNREAD"
#: in `differentiable_in` of a class: the arrays its object was fitted on (a rule through the fit names its answer, not them)
THE_FIT = "fit"
#: the forms of a rule's line that go through the fit alone (autograd/member_family.mojo, its note; `prophet`, the family's own: the
#: times a forecast is asked at take no gradient; `fitted`: a tree's answer is constant in its X between the thresholds)
THROUGH_FIT = ("fit", "prophet", "fitted")
#: the family whose classes without a method are DECLARATIONS: a layer, or a loss (its kind from gen_member_schema.LOSS_KIND_FIRST on),
#: that the model below runs; and the model's methods that have the rule, for a layer and for a loss
LAYERS, MODEL_OF_LAYERS = "NN_LAYER", ("Sequential.forward", "Sequential.loss_and_grads")
#: THE BUDGET, in bytes: the index is read whole at the first question of a process; the whole catalog, compressed, is what a package
#: gains. Past either, nothing is written: what an entry holds is cut, or the budget is raised here with its reason
INDEX_BUDGET = 2_000_000
PACKED_BUDGET = 4_000_000


class CatalogError(Exception):
    """A source is missing or says something this file cannot read."""


# ---- the texts

def documented_example(doc):
    """The example a doc gives ("Example: median([[10, 7, 4], [3, 2, 1]]) is 3.5"), or None."""
    _, mark, rest = (doc or "").partition("Example: ")
    return sentence(rest) if mark else None


def cut(text, most=SUMMARY_MAX):
    return text if len(text) <= most else text[:most - 3].rsplit(" ", 1)[0].rstrip(",;:") + "..."


#: the libraries a doc names an operation after, and the words a user looks for them by
LIBRARIES = {"SciPy": "scipy", "scikit-learn": "scikit-learn sklearn", "PyTorch": "pytorch torch", "NumPy": "numpy",
             "statsmodels": "statsmodels", "lifelines": "lifelines", "Scanpy": "scanpy", "XGBoost": "xgboost",
             "LightGBM": "lightgbm", "CatBoost": "catboost", "scikit-image": "scikit-image skimage", "HDBSCAN": "hdbscan",
             "ONNX": "onnx", "NONMEM": "nonmem", "MONAI": "monai", "PyMC": "pymc", "QuantLib": "quantlib"}
NAMED = re.compile(r"\b(?:scipy|sklearn|torch|numpy|statsmodels|skimage|lifelines)(?:\.[A-Za-z_]\w*)+")


def path_words(path):
    """A path's words: each part whole, and cut at "_" and where its case changes (RandomForestClassifier: random, forest)."""
    out = []
    for part in path.split("."):
        out.append(part.lower())
        for piece in part.split("_"):
            out += [w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", piece)]
    return [w for w in dict.fromkeys(out) if w]


def keywords_of(path, doc, stated):
    words = path_words(path) + list(stated)
    for name, given in LIBRARIES.items():
        if re.search(r"(?<![\w.])%s(?!\w)" % re.escape(name), doc):
            words += given.split()
    words += [w.lower() for w in NAMED.findall(doc)]
    return " ".join(dict.fromkeys(words))


# ---- the signature: the package's own `def` line, each default in the place of the slot the generated module reads it from

SLOTS = re.compile(r"^(_(?:FD|D|C)_\w+) = (\(.*\))$")
SLOT = re.compile(r"\b(_(?:FD|D|C)_\w+)\[(\d+)\]")
#: names the generated modules bind for what Python has no literal of, and a constructor's None that was not given
BOUND = {"_INF": "inf", "_NAN": "nan", "_UNSET": "None"}


def flat(lines):
    return "\n".join(lines).split("\n")


def slots_of(lines):
    """{a slot of defaults: [each default's text]} of the rendered lines."""
    found = {}
    for line in lines:
        m = SLOTS.match(line)
        if m:
            held = ast.parse(m.group(2), mode="eval").body
            items = held.elts if isinstance(held, ast.Tuple) else [held]
            found[m.group(1)] = [ast.get_source_segment(m.group(2), x) for x in items]
    return found


def written(arguments, slots):
    """The arguments of a `def` line as a reader sees them."""
    text = SLOT.sub(lambda m: slots[m.group(1)][int(m.group(2))], re.sub(r"^(?:self|cls)(?:, |$)", "", arguments))
    return re.sub(r"\b(_INF|_NAN|_UNSET)\b", lambda m: BOUND[m.group(1)], text)


def def_line(lines, pattern):
    """The arguments of the first line that is the `def` of `pattern`."""
    for line in lines:
        m = re.match(r"^ *def %s\((.*)\):$" % pattern, line)
        if m:
            return m.group(1)
    raise CatalogError("the Python adapter's text has no def of %s" % pattern)


def shown(name):
    """Whether a method's name is a user's: public, or a protocol of Python's (__call__, __len__), not the constructor."""
    return not name.startswith("_") or (name.startswith("__") and name.endswith("__") and name != "__init__")


def methods_written(lines, slots):
    """{a user's method: its signature} of a class's lines, a property its bare name."""
    out = {}
    for before, line in zip([""] + lines, lines):
        m = re.match(r"^    def (\w+)\((.*)\):$", line)
        if m and shown(m.group(1)) and m.group(1) not in out:
            out[m.group(1)] = m.group(1) + ("" if before.strip() == "@property" else "(%s)" % written(m.group(2), slots))
    return out


# ---- the verify tests' own data

def read_as(kind, text):
    """The JSON value of `text` when it is a `kind`, else an empty one (a test may hand the library a text that is wrong)."""
    try:
        value = json.loads(text)
    except ValueError:
        return kind()
    return value if isinstance(value, kind) else kind()


def placed(value):
    """The inputs that a session call's argument is made of: {"@input": 2}, {"@input": [0, 1]} (an array list), or a list with such."""
    if isinstance(value, dict):
        named = value.get("@input")
        return [named] if isinstance(named, int) else [k for k in named if isinstance(k, int)] if isinstance(named, list) else []
    return [k for x in value for k in placed(x)] if isinstance(value, list) else []


#: what a refused backward names (autograd/function_node.mojo: "the function 'KMeans.predict' has no derivative rule for ..")
NO_RULE = re.compile(r"the function '([^']+)' has no derivative rule")


def answered(call):
    """The names a test gives to what a call answers ("as", and "also": one of its outputs)."""
    return {n for n in (call.get("as"), *(call.get("also") or ())) if isinstance(n, str)}


def beneath(made, names):
    """`names` and every value they are made of."""
    found, left = set(), list(names)
    while left:
        name = left.pop()
        if name not in found:
            found.add(name)
            left += made.get(name, ())
    return found


def lane_gradients(lane):
    """[(path, argument)] of a verify test: the arguments of the session's function calls that were given a tensor that requires a
    gradient and whose gradient the test reads back. A call the test expects to be refused is none of them, nor is one whose answers
    reach a backward that is refused and none that runs: another part of the test gave the gradient it reads."""
    if lane.get("expect_refusal"):
        return []
    leaves, read, called, refused = set(), set(), [], set()
    made, runs, fails = {}, set(), set()  # {a value: the values its call read}, what the backwards start from
    for call in lane.get("calls") or []:
        if not isinstance(call, dict):
            continue
        said = call.get("refusal") or call.get("expect_refusal")
        values = [v for v in call.get("values") or [] if isinstance(v, dict)]
        reads = {v["ref"] for v in values if isinstance(v.get("ref"), str)}
        if call.get("method") == "backward":
            (fails if said else runs).update(reads)
        if said:  # (its words may name the call that has no rule)
            refused |= set(NO_RULE.findall(json.dumps(said)))
            continue
        for name in answered(call):
            made.setdefault(name, set()).update(reads)
        if call.get("method") == "tensor" and any(v.get("key") == "requires_grad" and v.get("integer") for v in values):
            leaves.add(call.get("as"))
        elif call.get("method") in ("grad", "grad_tensor"):
            read |= {v.get("ref") for v in values if v.get("key") == "h"}
        elif call.get("method") == "function":
            called.append((values, answered(call)))
    runs, fails = beneath(made, runs), beneath(made, fails)
    out = []
    for values, answers_of in called:
        if answers_of & fails and not answers_of & runs:
            continue
        words = {v.get("key"): v.get("text") for v in values if isinstance(v.get("text"), str)}
        inputs = [v.get("ref") for v in values if v.get("key") == "inputs"]
        out += [(words.get("function"), name) for name, value in read_as(dict, words.get("arguments") or "{}").items()
                if not name.startswith("@") and words.get("function") not in refused
                and any(k < len(inputs) and inputs[k] in leaves & read for k in placed(value))]
    return out


def report_rows(x):
    """The rows an expectation of a session's report states: all of it ("text"), or its first ones ("contains": the report's beginning,
    without its end, where a backward adds rows of its own)."""
    whole, begun = str(x.get("text", "")), str(x.get("contains", ""))
    return read_as(list, whole if whole.startswith("[") else begun + "\n]" if begun.startswith("[") else "[]")


def lane_transfers(lane):
    """[(path, uploads, downloads)] a verify test states of its calls (Session.function_report: the copies to and from the device).
    None of a test that runs on the CPU by its own setting, where there is no device to copy to, and none of a row that states one of the
    two numbers and not the other: what a test does not state it has not counted. Nor is what a test expects of a CPU library alone
    ("column": "cpu") a count: beside it stands what a GPU library copies."""
    if gen_verify_table._cpu_route_lane(lane):
        return []
    out, stack = [], [lane.get("expect")] + [c.get("expect") for c in lane.get("calls") or [] if isinstance(c, dict)]
    while stack:
        x = stack.pop()
        if isinstance(x, list):
            stack += x
        elif isinstance(x, dict) and x.get("name") == "report" and x.get("column") != "cpu":
            out += [(r["function"], r["uploads"], r["downloads"]) for r in report_rows(x)
                    if isinstance(r, dict) and {"function", "uploads", "downloads"} <= r.keys()]
    return out


#: the row of a report that is the session's whole count (Session.function_report, its field "total"): every function it ran, those that a
#: derivative rule's programs call included
WHOLE = "*"


def lane_backwards(lane):
    """The paths whose BACKWARD a verify test counts no copy in, end to end: it reads their gradient back, and states, after the backward, that
    the session's whole count is none (WHOLE). A report of the calls alone is not enough: the functions that a rule's programs call have
    no row in it once the program has ended."""
    calls = [c for c in lane.get("calls") or [] if isinstance(c, dict) and not c.get("refusal")]
    methods = [c.get("method") for c in calls]
    after = calls[methods.index("backward"):] if "backward" in methods else []
    if (WHOLE, 0, 0) not in lane_transfers({"calls": after}):
        return []
    rows = lane_transfers(lane)
    crossed = {path for path, up, down in rows if up or down}
    return sorted({path for path, _ in lane_gradients(lane)} & {path for path, _, _ in rows} - crossed)


def lanes_read(path):
    """([(path, argument)], [(path, uploads, downloads, the test)], [(a path whose backward is counted, the test)], {a test that states
    copies: the key of its text}) of one file of verify tests."""
    gradients, moved, backs, keys = [], [], [], {}
    for lane in json.loads(path.read_text()).get("lanes") or []:
        if isinstance(lane, dict):
            name, rows = lane.get("lane", ""), lane_transfers(lane)
            gradients += lane_gradients(lane)
            moved += [(*row, name) for row in rows if row[0] != WHOLE]
            backs += [(p, name) for p in lane_backwards(lane)]
            if rows:
                keys[name] = capability_facts.test_key(lane)
    return gradients, moved, backs, keys


# ---- the facts and the facets

class Facts:
    """What the facets and the entry are read from, of one operation."""
    #: what a function's row declares to the planner; a class has no such row
    declares = ()
    #: whether a verify test counts no copy in its backward, and passed on a GPU; whether its rule has a rule (read of a function's alone)
    back_written = back_there = twice = False
    #: the vendors on which the tests that count its copies passed
    resident_on = ()

    def __init__(self, **given):
        self.__dict__.update(given)


FIT_METHODS = ("fit", "fit_transform", "fit_predict", "partial_fit")

FACETS = (
    # the schema's "devices" and "modes"
    (0, "cpu", "Runs on the CPU.", lambda x: "cpu" in x.devices),
    (1, "gpu", "Runs on a GPU.", lambda x: "gpu" in x.devices),
    (2, "identical", "Has the identical mode: the same bits on every supported device.", lambda x: "identical" in x.modes),
    (3, "fast", "Has the fast mode.", lambda x: "fast" in x.modes),
    # an argument is named by its rule, or by a verify test that reads its gradient (`Source.function_gradient`, `class_gradient`)
    (4, "differentiable", "A gradient passes through it inside a recording Session, in the arguments that differentiable_in names. "
     "Unset: none, or its rule names no argument (restrictions then has the rule's words).", lambda x: bool(x.differentiable_in)),
    # what a Session calls (plan.py `in_session`), what another class's parameters admit (`Source.classes_held`)
    (5, "composable", "Can be a step of a larger computation: a call of a Session, or a member of another estimator.",
     lambda x: x.composable != "no"),
    # a verify test counts the copies of its fit, or of its call, and states none (`lane_transfers`), and a GPU passed it (`Source.passed`)
    (6, "fits_on_device", "Its verify tests count no copy between host and device in its fit (a function: in its call) on tensors that "
     "lie on the GPU, and passed on a GPU. Unset: not counted, not run on a GPU as they stand, or a copy is made.",
     lambda x: x.stays_there),
    # a recipe uses it, or its doc has an example
    (7, "has_example", "Its entry has an example.", lambda x: x.example is not None),
    # src/core/verify_coverage.tsv
    (8, "verified", "At least one verify test runs it.", lambda x: x.verify["count"] > 0),
    (9, "estimator", "A class with a fit, or a value another class takes.", lambda x: x.kind == "estimator"),
    (10, "function", "A function, or a class made by one call.", lambda x: x.kind == "function"),
    # the schema's sparse rules ("sparse" of an array or a method)
    (11, "sparse_input", "Takes a sparse matrix.", lambda x: x.sparse),
    # the schema's "rows_independent" of a method
    # and, of a function, its row's "batched" (lane w1301; tools/ops/gen_function_schema.py `check_batched`)
    (12, "batched", "Many requests can go in one call. Of an estimator: a method answers each row by itself. Of a function: its "
     "arrays may carry one more leading axis of problems, each answered as the call given that problem alone, so a mapped "
     "Program (Program.vmap) holds one call of it for all units.", lambda x: x.batched),
    # a parameter named as a seed is (gen_member_schema.py SEED_PARAMS)
    (13, "seeded", "Takes a seed.", lambda x: x.seeded),
    # what a Session calls (plan.py `in_session`), a class's method that answers numbers (capability_facts.py `class_capturable`)
    (14, "program_capturable", "A saved Program can hold a call of it: the call can be part of the objective, a constraint or the "
     "right-hand side that a solver is given, and of a training step.", lambda x: x.capturable),
    # src/autograd/op_declared.mojo (capability_facts.py `node_declares`)
    (15, "optimizer_declared", "The planner of a Program is told what a call of it does to its operands' storage. Unset: the call may "
     "write what it is given (a method of an object writes the object's state), so no storage before it is given back early.",
     lambda x: x.declared),
    # capability_facts.py: the table src/core/schema/gradient_reasons.tsv, else the schema's kinds
    (16, "gradient_owed", "It has no gradient and nothing says that none is defined: its rule is not written.",
     lambda x: x.gradient_reason == capability_facts.OWED),
    # the function's own row says so: its "repeatable" and "elementwise" (capability_facts.py `function_declares`)
    (17, "repeatable", "Two calls with equal arguments, given no array to write, answer the same and do nothing else, so a Program "
     "makes them one. Stated of functions only; unset: it draws, reads or keeps something, or nobody has declared it.",
     lambda x: "repeatable" in x.declares),
    (18, "elementwise", "Each element of its answer depends on the same element of its array arguments alone (they broadcast), so a "
     "solver may evaluate many points in one call. Stated of functions only; unset: it is not so, or nobody has declared it.",
     lambda x: "elementwise" in x.declares),
    # WHERE THE ARRAYS ARE: with fits_on_device and residency_written, the five classes of capability_facts.py RESIDENCY, one of which
    # every operation has
    (19, "host_stated", "Its schema or its doc states what it does on the host; residency_why says it.",
     lambda x: x.residency[0] == capability_facts.HOST_STATED),
    (20, "takes_no_array", "No array crosses between host and device: it takes none and answers none.",
     lambda x: x.residency[0] == capability_facts.INAPPLICABLE),
    (21, "residency_unverified", "No verify test counts its copies between host and device, and nothing states one: not known, either way.",
     lambda x: x.residency[0] == capability_facts.MISSING),
    # a verify test counts the copies of a session up to the end of a backward through it and states none (`lane_backwards`)
    (22, "backward_on_device", "Its verify tests count no copy between host and device in its backward, in every function its derivative "
     "rule calls, and passed on a GPU. Unset: not counted, not run on a GPU as they stand, or none is defined.", lambda x: x.back_there),
    # the rule's own formula (rule_readers.py `twice_differentiable`)
    (23, "twice_differentiable", "The derivative that `differentiable` speaks of can itself be differentiated, so a solver can ask a "
     "saved program that calls it for the product of its Jacobian and a direction. Unset: a first derivative only, or its rule is "
     "written as a program, which is not judged. Stated of functions only.", lambda x: x.twice),
    # the tests of 6 and of 22, before a GPU passed them
    (24, "residency_written", "A verify test states that no copy between host and device is made in it, and no GPU has passed that test as it "
     "stands: not known yet.", lambda x: x.residency[0] == capability_facts.WRITTEN),
    (25, "backward_written", "A verify test states that no copy between host and device is made in its backward, whether or not a GPU has "
     "passed it.", lambda x: x.back_written),
)


def facets_of(facts):
    """(the integer of the facets, their names)."""
    held = [(bit, name) for bit, name, _, reader in FACETS if reader(facts)]
    return sum(1 << bit for bit, _ in held), [name for _, name in held]


# ---- the sources

class Source:
    """Every source, read once. `rules` answers what tools/ops/rule_readers.py does of the library's own rules."""

    #: a source that must be there, and who writes it
    NEEDED = {"src/capi/mojolearn_api.json": "tools/ops/gen_member_schema.py",
              "src/core/verify_coverage.tsv": "tools/ops/gen_verify_table.py",
              "src/core/schema/verify_lanes.d": "the verify tests, a file a subject",
              "src/core/schema/functions": "the functions' schemas",
              capability_facts.TABLE: "why an operation has no gradient, where the schema does not decide it",
              gen_import_formats.EXCLUDE: "the names no public text has"}

    def __init__(self, repo=REPO, rules=rule_readers, commit=None):
        self.repo, self.rules = Path(repo), rules
        absent = ["%s (%s)" % (rel, who) for rel, who in self.NEEDED.items() if not (self.repo / rel).exists()]
        if absent:
            raise CatalogError("a source of the catalog is missing: %s" % "; ".join(absent))
        self.manifest = json.loads((self.repo / "src/capi/mojolearn_api.json").read_text())
        plans = plan.build_plans(self.manifest)
        self.estimators, left_classes = PT.python_offered(plans)
        self.functions, left_functions = PT.python_functions(plans, PT.package_names(self.estimators))
        #: what the C path does not serve is no operation; what Python alone does not offer is one, without its signature
        self.unwritten = {name: re.sub("^Python: ", "", why) for name, member, why in left_classes + left_functions
                          if member is None and not why.startswith("C path: ")}
        self.plans_of = {**{e["name"]: e for e in plans["estimators"]}, **{f["path"]: f for f in plans["functions"]}}
        self.bodies = PT.method_bodies(self.functions)
        self.objects = plan.objects(self.functions)
        #: {the slot of a function's defaults in the generated module: the function}
        self.by_slot = {"_FD" + PT.function_slot(f): f for f in self.functions}
        #: the names kept out of every public text, with the reason beside each there (AGENTS.md part 7)
        self.excluded = gen_import_formats.excluded_names(self.repo)
        self.read_coverage()
        self.read_lanes()
        self.read_schema_words()
        self.read_recipes()
        self.held = self.classes_held()
        try:
            self.ruled, self.composed = self.rules.ruled(), self.rules.composed_classes()
            self.forms, self.class_reasons = self.rules.class_forms(), self.rules.class_reasons()
            self.reasons = capability_facts.read_table(self.repo / capability_facts.TABLE)
            capability_facts.node_declares()  # (read once here, before the workers start)
        except (capability_facts.TableError, rule_readers.Unread) as why:
            raise CatalogError(str(why)) from why
        self.gradient_words("")  # (the rules' texts are read once here, before the workers start)
        self.object_lines = flat(PT.object_lines(self.functions, PT.function_def_names(self.functions)))
        self.commit = commit if commit is not None else self.commit_here()

    def commit_here(self):
        try:
            asked = subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"], capture_output=True, text=True)
        except OSError:
            return ""
        return asked.stdout.strip() if asked.returncode == 0 else ""

    def read_coverage(self):
        """{(kind, name): [the verify tests that run it, its own first]}."""
        self.tests = {}
        for line in (self.repo / "src/core/verify_coverage.tsv").read_text().split("\n"):
            columns = line.split("\t")
            if line.startswith("#") or len(columns) < 5 or columns[:2] == ["name", "kind"]:
                continue
            names = [x[:x.rindex("[")] if x.endswith("]") else x for x in columns[4].split("; ") if x]
            self.tests[columns[1], columns[0]] = sorted(dict.fromkeys(names), key=lambda n: n != columns[0])

    def read_lanes(self):
        schema = self.repo / "src/core/schema"
        files = sorted((schema / "verify_lanes.d").glob("*.json"))
        files += [p for p in (schema / "verify_lanes.json",) if p.is_file()]
        #: {a path: the arguments a verify test reads a gradient of}, {a path: [(uploads, downloads, the test)]}, {a path whose
        #: backward a verify test counts no copy in: the tests}, {such a test: the key of its text}, and what passed on which vendor
        self.gradients, self.moved, self.backs, self.keys = {}, {}, {}, {}
        try:
            self.passed = capability_facts.read_passed(self.repo / capability_facts.PASSED)
        except capability_facts.TableError as why:
            raise CatalogError(str(why)) from why
        for gradients, moved, backs, keys in fork_map.fork_map(lanes_read, files):
            self.keys.update(keys)
            for path, test in backs:
                self.backs.setdefault(path, set()).add(test)
            for path, argument in gradients:
                self.gradients.setdefault(path, {})[argument] = True
            for path, *row in moved:
                self.moved.setdefault(path, []).append(tuple(row))

    def read_schema_words(self):
        """{an estimator's name or a function's path: {"keywords", "since", "process_state"}} where the schema states them."""
        schema = self.repo / "src/core/schema"
        self.words = {}
        for path in sorted(schema.glob("*.json")) + sorted((schema / "functions").glob("*.json")):
            doc = json.loads(path.read_text())
            if not isinstance(doc, dict):
                continue
            module = doc.get("module") or ""
            common = (doc.get("shared") or {}).get("function") or {}
            for entry in (doc.get("estimators") or []) + (doc.get("functions") or []):
                if isinstance(entry, dict):
                    said = {k: v for k, v in {**common, **entry}.items() if k in ("keywords", "since", "process_state")}
                    if said:
                        self.words[(module + "." if module else "") + str(entry.get("name"))] = said

    def read_recipes(self):
        """The recipes (recipes/<name>/recipe.json and its programs, one a language), and {an operation's name: [recipes]}."""
        self.recipes, self.recipes_of = [], {}
        for path in sorted((self.repo / "recipes").glob("*/recipe.json")):
            doc = json.loads(path.read_text())
            files = sorted((p for p in path.parent.glob("recipe.*") if p.suffix in LANGUAGE_OF),
                           key=lambda p: list(LANGUAGE_OF).index(p.suffix))
            words = doc.get("keywords") or []
            row = {"name": path.parent.name, "title": doc.get("title"), "operations": doc.get("operations"), "files": files,
                   "keywords": " ".join(words) if isinstance(words, list) else str(words)}
            if not files or not isinstance(row["title"], str) or not isinstance(row["operations"], list):
                raise CatalogError("recipes/%s: a recipe has a title, its operations (a list of paths) and a recipe.<ext>"
                                   % row["name"])
            self.recipes.append(row)
            for name in row["operations"]:
                self.recipes_of.setdefault(name, []).append(row)

    def classes_held(self):
        """The classes that another class holds: HOW A COMPOSITION ADMITS A MEMBER is its parameter's own words in the manifest: the
        roles, the family or the classes it takes and the methods it needs; one that states none of them (a Pipeline's step, a
        search's estimator) takes any class with a fit; a cross-validation's takes a splitter."""
        takes = [p for e in self.manifest.get("estimators") or [] for p in e.get("params") or []
                 if p.get("reading") in ("estimator", "estimator_list", "cv")]

        def admits(p, e, names, fits):
            if p["reading"] == "cv":
                return e["role"] == "splitter"
            if not (p.get("roles") or p.get("family") or p.get("kinds")) and not fits:
                return False
            return (e["role"] in (p.get("roles") or [e["role"]]) and e["family"] == p.get("family", e["family"])
                    and e["name"] in (p.get("kinds") or [e["name"]]) and set(p.get("needs") or ()) <= names)
        held = set()
        for e in self.manifest.get("estimators") or []:
            names, fits = {m["name"] for m in e["methods"]}, any(m["op"] == "FIT" for m in e["methods"])
            if any(admits(p, e, names, fits) for p in takes):
                held.add(e["name"])
        return held

    # -- what is asked of one operation

    def gradient_words(self, path):
        """(what the core's refusal of a gradient through function `path` says: which arguments its rule serves, or why none; {a family
        whose words could not be read: why})."""
        try:
            return self.rules.refusal_words(path), {}
        except Exception as why:  # noqa: BLE001 (a sentence written with a word of Mojo's that the reader has not: said, not lost)
            return getattr(why, "said", ""), getattr(why, "failed", None) or {"the rules' reader": str(why)}

    def function_gradient(self, f, words):
        """(the arguments a gradient passes in, what `restrictions` says of it) of a function: the arguments its rule lists, and those
        a verify test reads the gradient of (a rule described only in prose lists none)."""
        path, order = f["path"], [s["name"] for s in f["signature"]]
        found = {} if path not in self.ruled else dict.fromkeys(self.rules.served_arguments(words, order), True)
        found.update({} if rule_readers.serves_nothing(words) else self.gradients.get(path, {}))
        within = sorted(found, key=lambda n: (n not in order, order.index(n) if n in order else 0))
        return within, ["Gradient: %s" % words.lstrip(". ")] if words else self.unnamed(path in self.ruled, within)

    def has_rule(self, path, words):
        """Whether function `path` has a rule that serves something; `words`: what its refusal says."""
        return path in self.ruled and not rule_readers.serves_nothing(words)

    def class_gradient(self, e):
        """The same of a class: "transform.X" for each method with a rule or taken apart into its members' (a Pipeline's), and what the
        verify tests read. A rule of a fitted map is in its input X (autograd/member_family.mojo), a layer's in its x, a density's in
        its points (`gradient_inputs`); one of a fitted attribute, or of a method that takes no array (a forecast of h steps), is in
        what the object was fitted on (THE_FIT). A layer or a loss that is declared alone has the rule of the model that holds it."""
        head, found = e["name"] + ".", {}
        ruled = [p[len(head):] for p in sorted(self.ruled) if p.startswith(head)]
        methods, attributes = {m["name"]: m for m in e["methods"]}, {a["name"] for a in e["attributes"]}
        for name in dict.fromkeys(ruled + list(self.composed.get(e["name"], ()))):
            within = (gradient_inputs(methods[name]) if name in methods and self.forms.get(head + name) not in THROUGH_FIT else [])
            found.update(dict.fromkeys("%s.%s" % (name, a) for a in within))
            if not within and name in ruled and (name in methods or name in attributes):
                found[THE_FIT] = True
        for path in sorted(p for p in self.gradients if p.startswith(head)):
            found.update(dict.fromkeys("%s.%s" % (path[len(head):], a) for a in self.gradients[path]))
        if any(name.startswith(THE_FIT + ".") for name in found):  # (a test says which of the fit's arrays)
            found.pop(THE_FIT, None)
        if e.get("family") == LAYERS and e["role"] == "spec" and not capability_facts.shown_methods(e):
            path = MODEL_OF_LAYERS[e["kind"] >= gen_member_schema.LOSS_KIND_FIRST]
            found.update({path + ".X": True} if path in self.ruled else {})
        return list(found), self.unnamed(bool(ruled or self.composed.get(e["name"])), list(found))

    def gradient_reason(self, has, decided, *paths):
        """Why an operation without a gradient (`has`: it has one, or a rule) has none: the table's row of `paths` (its own path, then
        its class's), else its name's (a derivative itself), else what the schema `decided`, else owed."""
        if has:
            return None
        row = capability_facts.row_of(self.reasons, *paths)
        return self.reasons[row][0] if row else capability_facts.reason_of_name(paths[0]) or decided or capability_facts.OWED

    @staticmethod
    def unnamed(ruled, within):
        """What `restrictions` says where a rule is registered, nothing says in which arguments, and no test reads a gradient."""
        return [UNNAMED] if ruled and not within else []

    def transfers(self, paths, fits):
        """(whether a test states no copy, the copies counted, the vendors on which every test that decides passed) of an operation's paths;
        `fits`: those whose count decides."""
        rows = [(path, *row) for path in paths for row in self.moved.get(path, [])]
        crossed = {}
        for path, up, down, test in rows:
            if up or down:
                crossed.setdefault(path, "%s: %d to the device and %d from it in one call (counted by the verify test %s)" % (
                    path, up, down, test))
        deciding = {test for path, _, _, test in rows if path in fits}
        stays = not crossed and bool(deciding)
        return stays, list(crossed.values()), capability_facts.passed_on(self.passed, self.keys, deciding) if stays else []

    def backward(self, tests):
        """Whether a test states no copy in an operation's backward (`tests`: those that do), and whether a GPU passed them all."""
        return {"back_written": bool(tests), "back_there": bool(capability_facts.passed_on(self.passed, self.keys, tests))}

    def class_transfers(self, e):
        """`transfers` of a class: its fit's count decides, or, where it has no fit (a law, a stream, a layer), any method's."""
        head = e["name"] + "."
        paths = sorted(p for p in self.moved if p == e["name"] or p.startswith(head))
        fits = [head + m["name"] for m in e["methods"] if m["name"] in FIT_METHODS]
        return self.transfers(paths, fits or [p for p in paths if p != e["name"]])

    def verify_of(self, *names):
        tests = list(dict.fromkeys(t for key in names for t in self.tests.get(key, [])))
        named = tests[:TESTS_NAMED]
        return {"tests": named, "count": len(tests),
                "command": "python -m mojolearn verify --lanes %s" % ",".join(named) if named else None}

    def example_of(self, *names, doc):
        """(the example's text, the recipes' names): the shortest-listed recipe's program, else the doc's own example."""
        found = {r["name"]: r for n in names for r in self.recipes_of.get(n, [])}
        if not found:
            return documented_example(doc), []
        first = min(found.values(), key=lambda r: (len(r["operations"]), r["name"]))
        return first["files"][0].read_text(), sorted(found)

    # -- the operations

    def operations(self):
        """[(path, domain, the function that makes its facts and its entry)], sorted by path."""
        out = {}

        def add(path, make, *given):
            if path in out:
                raise CatalogError("two operations have the path %s" % path)
            # (a class's own function, "BatchSource.seal", stays with the package's own names)
            out[path] = (path, views.domain(path), make, given)
        for f in self.functions:
            if f["path"] not in self.bodies:  # (a class's method body has its class's name alone)
                add(f["path"], self.of_function, f)
        for o in self.objects:
            if not o["same_name"]:  # (make_interp_spline, which answers its object, is a function above)
                add("%s.%s" % (o["module"], o["name"]), self.of_object, o)
        for e in self.estimators:
            add(self.class_path(e, e.get("py_def") or e["name"]), self.of_class, e)
            for c in e["named_ctors"] + e.get("maker_defs", []):
                add(self.class_path(e, c["name"]), self.of_constructor, c, e)
        for name in self.unwritten:
            x = self.plans_of[name]
            if "path" in x:
                add(x["path"], self.of_function, x)
            else:
                add(self.class_path(x, name), self.of_class, dict(x, offered_methods=[], offered_attributes=[]))
        return [out[path] for path in sorted(out, key=str.encode)
                if path not in self.excluded and path.rsplit(".", 1)[-1] not in self.excluded]

    @staticmethod
    def class_path(e, name):
        modules = e.get("modules") or []
        return "%s.%s" % (modules[0], name) if modules else name

    def of_function(self, f):
        path, unwritten = f["path"], self.unwritten.get(f["path"])
        lines = [] if unwritten else flat(PT.function_lines(f, "catalog_def"))
        signature = "" if unwritten else "%s(%s)" % (f["name"], written(
            def_line(lines, "_?catalog_def(?:_make)?"), slots_of(lines)))
        words, unread = self.gradient_words(path)
        within, gradient = self.function_gradient(f, words)
        stays, crossings, on = self.transfers([path], [path])
        example, recipes = self.example_of(path, doc=f["doc"])
        # (what reads or writes the process, the installed package or a file is no step of a computation, though a Session calls it)
        process_state = bool(self.words.get(path, {}).get("process_state"))
        node = plan.in_session(f) and not process_state
        facts = Facts(kind="function", devices=f["devices"], modes=f["modes"], differentiable_in=within,
                      composable="node" if node else "no", stays_there=bool(on), resident_on=on, crossings=crossings, example=example,
                      recipes=recipes, verify=self.verify_of(("function", path)), sparse=any(map(takes_sparse, f["arrays"])),
                      batched=f.get("batched") is True,  # lane w1301: the function's own row says so (its manifest entry)
                      seeded=has_seed(f["params"]), capturable=node,
                      declared=node and capability_facts.node_declares(path), declares=capability_facts.function_declares(f),
                      gradient_reason=self.gradient_reason(bool(within) or self.has_rule(path, words),
                                                           capability_facts.reason_of_function(answers(f), f["arrays"], f["params"]),
                                                           path),
                      residency=capability_facts.function_residency(f, answers(f), stays, process_state, on),
                      **self.backward(self.backs.get(path, ())), twice=bool(within) and self.rules.twice_differentiable(path),
                      restrictions=gradient + (["Not offered in Python: %s" % unwritten] if unwritten else []))
        return facts, entry_of(path, facts, f["doc"], signature, function_parameters(f), function_returns(f),
                               since=self.words.get(path, {}).get("since")), unread

    def of_object(self, o):
        """A class made by one call (scipy's CubicSpline(x, y)): its constructor, and the methods of the class it is."""
        path = "%s.%s" % (o["module"], o["name"])
        functions = ([o["fit"]] if o["fit"] else []) + [m["function"] for m in o["kind"]["methods"]]
        own = class_block(self.object_lines, PT.object_class(o["module"], o["name"]))
        whole = class_block(self.object_lines, PT.object_class(o["module"], o["makes"]))
        # (the defaults its class's lines name, of whichever functions they are)
        slots = {}
        for name in dict.fromkeys(m.group(1) for line in own + whole for m in SLOT.finditer(line)):
            slots.update(slots_of(flat(PT.function_lines(self.by_slot[name], "catalog_def"))))
        made = methods_written(whole, slots)
        parameters = []
        for s in o["signature"]:
            is_array, spec = plan.object_spec(o, s["name"])
            parameters.append(array_row(spec) if is_array else value_row(spec))
        maker, paths = o["fit"] or functions[0], [f["path"] for f in functions]
        words, unread = self.gradient_words(maker["path"]) if o["fit"] else ("", {})
        within, gradient = self.function_gradient(maker, words) if o["fit"] else ([], [])
        ruled = bool(o["fit"]) and self.has_rule(maker["path"], words)
        made_with = {s["name"] for s in o["signature"]}
        for m in o["kind"]["methods"]:  # (and what a method's function serves: "slope.at" of its own arguments, and what the object holds)
            named = {x["argument"]: "%s.%s" % (m["name"], x["name"]) for x in m["own"]}
            named.update((a, a) for a in m["held"] if a in made_with and a not in named)
            said, lost = self.gradient_words(m["function"]["path"])
            unread = {**lost, **unread}  # (a method's function is no operation of its own: said here or nowhere)
            served, _ = self.function_gradient(m["function"], said)
            within = within + [named[a] for a in served if a in named and named[a] not in within]
            ruled = ruled or self.has_rule(m["function"]["path"], said)
        sorts = [capability_facts.answer_sort(x) for m in o["kind"]["methods"] for x in answers(m["function"])]
        nodes = [m["function"]["path"] for m in o["kind"]["methods"] if plan.in_session(m["function"])]
        stays, crossings, on = self.transfers(paths, paths[:1])
        example, recipes = self.example_of(path, doc=o["doc"])
        facts = Facts(kind="function", devices=maker["devices"], modes=maker["modes"], differentiable_in=within,
                      composable="no", stays_there=bool(on), resident_on=on, crossings=crossings, example=example, recipes=recipes,
                      verify=self.verify_of(*(("function", p) for p in paths)),
                      sparse=any(takes_sparse(a) for a in maker["arrays"]), batched=False, seeded=has_seed(maker["params"]),
                      capturable=bool(nodes), declared=bool(nodes) and all(map(capability_facts.node_declares, nodes)),
                      gradient_reason=self.gradient_reason(bool(within) or ruled, capability_facts.reason_of_answers(sorts), path),
                      residency=capability_facts.function_residency(
                          dict(maker, doc=o["doc"]), [x for m in o["kind"]["methods"] for x in answers(m["function"])], stays, on=on),
                      **self.backward(self.backs.get(maker["path"], ())), restrictions=gradient)
        docs = {m["name"]: sentence(plan.body_doc(m["function"]["doc"])) for m in o["kind"]["methods"]}
        docs.update({s["name"]: sentence(plan.body_doc(s["function"]["doc"])) for s in o["kind"]["statics"] if s["function"]})
        methods = [{"name": n, "signature": text, "doc": docs.get(n, "")} for n, text in made.items() if n in docs]
        return facts, entry_of(path, facts, o["doc"], "%s(%s)" % (o["name"], written(def_line(own, "__init__"), slots)), parameters,
                               [{"name": o["makes"], "kind": "object"}], methods=methods,
                               since=self.words.get(path, {}).get("since")), unread

    def of_class(self, e):
        name, unwritten = e["name"], self.unwritten.get(e["name"])
        path, made, signature = self.class_path(e, e.get("py_def") or name), {}, ""
        if not unwritten:
            lines = [line for m in e["offered_methods"] for line in PT.slot_lines(e, m)]
            lines += [line for c in e["named_ctors"] for line in PT.ctor_slot_lines(c)]
            lines = flat(lines + PT.class_lines(e))
            slots = slots_of(lines)
            made = methods_written(lines, slots)
            signature = "%s(%s)" % (e.get("py_def") or name, written(def_line(lines, "__init__"), slots))
        methods = []
        for m in e["offered_methods"]:
            public = PT.def_name(m)
            if public in made and "%s.%s" % (name, public) not in self.excluded and all(x["name"] != public for x in methods):
                methods.append({"name": public, "signature": made[public], "doc": sentence(m["doc"] or PT.METHOD_DOCS.get(public, "")),
                                "parameters": method_parameters(m), "returns": method_returns(m)})
        within, gradient = self.class_gradient(e)
        reason = self.gradient_reason(bool(within or gradient), capability_facts.reason_of_class(e), path)
        if reason and name in self.class_reasons:  # (the core's own words, of a class that has no rule at all)
            gradient = ["Gradient: It runs forward only: %s" % self.class_reasons[name]]
        capturable = capability_facts.class_capturable(e)
        head = name + "."
        stays, crossings, on = self.class_transfers(e)
        example, recipes = self.example_of(path, name, *(head + m["name"] for m in methods), doc=e["doc"])
        settings = e["params"] + [q for m in e["offered_methods"] for q in m["params"]]
        facts = Facts(kind="estimator", devices=e["devices"], modes=e["modes"], differentiable_in=within,
                      composable="member" if name in self.held else "no", stays_there=bool(on), resident_on=on, crossings=crossings, example=example,
                      recipes=recipes, verify=self.verify_of(("estimator", name)),
                      sparse=(e.get("sklearn_tags") or {}).get("input_tags.sparse") is True or any(
                          m.get("sparse") or any(map(takes_sparse, m["arrays"])) for m in e["methods"]),
                      batched=any(m.get("rows_independent") for m in e["methods"]), seeded=has_seed(settings),
                      capturable=capturable, declared=capturable and capability_facts.node_declares(name, True), gradient_reason=reason,
                      residency=capability_facts.class_residency(e, stays, on),
                      **self.backward({test for p, held in self.backs.items() if p.startswith(head) for test in held}),
                      restrictions=gradient + ["%s: %s" % kv for kv in sorted((e.get("refused_methods") or {}).items())]
                      + (["Not offered in Python: %s" % unwritten] if unwritten else []))
        attributes = [row(name=a.get("py_name", a["name"]), shape=a.get("shape"), dtype=a.get("as") or a.get("dtype"), doc=a["doc"])
                      for a in e["offered_attributes"] if "%s.%s" % (name, a["name"]) not in self.excluded]
        return facts, entry_of(path, facts, e["doc"], signature, [value_row(p) for p in e["params"]],
                               [{"name": name, "kind": "estimator"}], methods=methods,
                               attributes=attributes, since=self.words.get(name, {}).get("since")), None

    def of_constructor(self, c, e):
        """A named constructor (BpeTokenizer.from_files) or a maker of another class (UNet makes a Sequential)."""
        path, lines = self.class_path(e, c["name"]), flat(PT.ctor_slot_lines(c) + PT.named_ctor_lines(c, e["name"], ""))
        example, recipes = self.example_of(path, c["name"], doc=c["doc"])
        # what it makes is an object of the class, with its rules; but where the table names it (a model of token ids)
        within, gradient = ([], []) if path in self.reasons else self.class_gradient(e)
        reason = self.gradient_reason(bool(within or gradient), capability_facts.reason_of_class(e), path,
                                      self.class_path(e, e.get("py_def") or e["name"]))
        capturable = capability_facts.class_capturable(e)
        stays, _, on = self.class_transfers(e)
        facts = Facts(kind="estimator", devices=c["devices"] or e["devices"], modes=c["modes"] or e["modes"],
                      differentiable_in=within, composable="member" if {c["name"], e["name"]} & self.held else "no", stays_there=False,
                      crossings=[], example=example, recipes=recipes, verify=self.verify_of(("estimator", c["name"])), sparse=False,
                      batched=False, seeded=has_seed(c["params"]), capturable=capturable,
                      declared=capturable and capability_facts.node_declares(e["name"], True), gradient_reason=reason,
                      # (what it makes is an object of the class: the class's own answer; the constructor itself was not counted)
                      residency=capability_facts.class_residency(e, stays, on), resident_on=on, restrictions=gradient)
        signature = "%s(%s)" % (c["name"], written(def_line(lines, re.escape(c["ctor_name"])), slots_of(lines)))
        return facts, entry_of(path, facts, c["doc"], signature, [value_row(p) for p in c["params"]],
                               [{"name": e["name"], "kind": "estimator"}],
                               since=self.words.get(c["name"], {}).get("since")), None


def class_block(lines, name):
    """The lines of `class <name>` in a rendered module, to the next line that is not the class's."""
    start = next((k for k, line in enumerate(lines) if re.match(r"class %s\(" % re.escape(name), line)), None)
    if start is None:
        raise CatalogError("the Python adapter's text has no class %s" % name)
    end = next((k for k in range(start + 1, len(lines)) if lines[k] and not lines[k].startswith(" ")), len(lines))
    return lines[start:end]


def takes_sparse(a):
    rule = a.get("sparse")
    return bool(a.get("sparse_dtype")) or (isinstance(rule, dict) and rule.get("rule", "refuse") != "refuse")


def has_seed(params):
    return any(p["name"] in gen_member_schema.SEED_PARAMS for p in params)


# ---- the entry

def row(**members):
    """A row of an entry's list: a member that its source does not state (a value's shape, an output's dtype) is left out."""
    return {k: v for k, v in members.items() if v is not None and v != ""}


def value_row(p, forced=(), item_of=None):
    """A named value: `kind` its kinds ("float|array|None"); `default` as JSON, "inf" or "nan" as that word, null for None; a
    required one has none. `item_of`: the one tuple argument of Python's that it is an item of."""
    required = bool(p.get("required")) or p["name"] in forced
    out = row(name=p["name"], kind=p.get("value") or "value", required=required)
    if not required:
        out["default"] = str(p["default_number"]) if p.get("has_default_number") else p.get("default")
    out.update(row(doc=p.get("doc"), choices=list(p.get("choices") or []) or None, item_of=item_of))
    return out


def array_row(a, forced=(), item_of=None):
    """An array: `shape` in the schema's symbols ("[n,d]", "[...]" any), `dtype` those taken without a cast. One that is not required
    is left out or None."""
    kind = ("array|arrays" if a.get("or_array") else "named arrays" if a.get("named") else "arrays") if a.get("list") else "array"
    number = a.get("or_number")  # (an array that also takes one number, an orbit's mu: a number's kind and default beside it)
    return row(name=a["name"], kind="float|array" if number else kind,
               required=not a.get("optional") or bool(a.get("none_positional")) or a["name"] in forced,
               default=a.get("number") if number else None, shape=a.get("shape"), dtype="|".join(a.get("dtypes") or []),
               doc=a.get("doc"), item_of=item_of)


def method_parameters(m):
    """What a method takes: its inputs (X, y, ..), its arrays, but those the object holds itself, and its values."""
    inputs = [row(name=i["name"], kind="array", required=not i["optional"], shape=i.get("shape"), dtype=i.get("dtype"))
              for i in m["inputs"] if i["name"]]
    return inputs + [array_row(a) for a in m["arrays"] if not a["held"]] + [value_row(p) for p in m["params"]]


def gradient_inputs(m):
    """What a rule of a method gives its gradient in: its input X, or, where it has none, the arrays of real numbers it must be given
    (a layer's x, a copula's points, the inputs of a program)."""
    inputs = [i["name"] for i in m["inputs"] if i["name"]]
    if "X" in inputs:
        return ["X"]
    return [n for n in inputs if n != "sample_weight"] + [
        a["name"] for a in m["arrays"] if not a["held"] and (not a["optional"] or a["variadic"]) and capability_facts.takes_real([a], [])]


def function_parameters(f):
    """The values and arrays of the signature, in its order; what an adapter fills itself is none of them."""
    of = {a["name"]: a["python_tuple"]["param"] for a in list(f["arrays"]) + list(f["params"]) if isinstance(a.get("python_tuple"), dict)}
    of.update((n, name) for name, pair in (f.get("python_pair") or {}).items() for n in pair)
    arrays, params = {a["name"]: a for a in f["arrays"]}, {p["name"]: p for p in f["params"]}
    filled = {a["python_shards"]["counts"] for a in f["arrays"] if isinstance(a.get("python_shards"), dict)}
    if isinstance(f.get("python_kwargs_to"), dict):
        filled.add(f["python_kwargs_to"]["param"])
    forced, out = f.get("python_required") or (), []
    for s in f["signature"]:
        name = s["name"]
        if name in filled or arrays.get(name, {}).get("part_of"):
            continue
        if s["array"] and name in arrays:
            out.append(array_row(arrays[name], forced, of.get(name)))
        elif name in params:
            out.append(value_row(params[name], forced, of.get(name)))
    return out


def output_row(o):
    return row(name=o["name"], kind=o.get("kind_name") or o.get("kind_word") or "array", shape=o.get("shape"), dtype=o.get("dtype"),
               optional=True if o.get("conditional") or o.get("when") else None,  # (answered for some arguments only)
               doc=o.get("doc"))


def function_returns(f):
    return [output_row(o) for o in answers(f)]


def answers(f):
    """The outputs of a function that are its answer: not what the core cuts another by, nor what no language shows."""
    cuts = set(f.get("sizes_outputs") or ())
    return [o for o in f["outputs"]
            if o["name"] not in cuts and not (o.get("split_lengths") or o.get("layout_of") or o.get("python_hidden"))]


def method_returns(m):
    if m["outputs"]:
        return [output_row(o) for o in m["outputs"]]
    kind = {"self": "estimator", "scalar": "scalar"}.get(m["output_form"], "array")
    return [row(name="self" if kind == "estimator" else m["public"], kind=kind, shape=m["output_shape"], dtype=m["output_dtype"])]


def entry_of(path, facts, doc, signature, parameters, returns, methods=None, attributes=None, since=None):
    """The answer of `describe`. (The index line's summary is the doc's first sentence: not said again.)"""
    entry = {"path": path, "kind": facts.kind, "doc": doc, "signature": signature, "parameters": parameters, "returns": returns}
    if methods is not None:
        entry["methods"] = methods
    if attributes is not None:
        entry["attributes"] = attributes
    entry.update(devices=list(facts.devices), modes=list(facts.modes), facets=facets_of(facts)[1],
                 differentiable_in=facts.differentiable_in, gradient_reason=facts.gradient_reason, composable=facts.composable,
                 restrictions=facts.restrictions, residency=facts.residency[0], residency_why=facts.residency[1] or None,
                 resident_on=[capability_facts.VENDORS[v] for v in facts.resident_on], host_crossings=facts.crossings,
                 example=facts.example, recipes=facts.recipes, verify=facts.verify, since=since)
    return entry


# ---- the files

def tsv(*columns):
    return "\t".join(re.sub(r"\s+", " ", str(c)).strip() for c in columns) + "\n"


def one_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def catalog_files(source):
    """({a file's path in the catalog: its bytes}, [what is worth saying])."""
    def made(operation):
        path, domain, make, given = operation
        facts, entry, unread = make(*given)
        stated = source.words.get(given[0].get("path") or given[0]["name"], {}).get("keywords") or []
        # (its rule says in no list which arguments it serves, and no verify test reads one's gradient: a gap of the source, counted)
        unlisted = not facts.differentiable_in and facts.gradient_reason is None
        return (path, facts.kind, domain, facets_of(facts)[0], one_json(entry).encode(), cut(sentence(entry["doc"])),
                keywords_of(path, entry["doc"], stated), unread, path if unlisted else None)
    operations = source.operations()
    shards, index, counts, lost, unlisted = {}, [], {"function": 0, "estimator": 0}, {}, []
    for path, kind, domain, facets, line, summary, words, unread, unnamed in fork_map.fork_map(made, operations):
        shard = shards.setdefault(domain, bytearray())
        index.append(tsv(path, kind, domain, facets, domain + ".jsonl", len(shard), len(line), summary, words))
        shard += line + b"\n"
        counts[kind] += 1
        for family, why in (unread or {}).items():
            lost.setdefault(family, []).append((path, why))
        unlisted += [unnamed] if unnamed else []
    notes = ["%s %s: the words of %d operations' gradients could not be read (the first, %s: %s)" % (UNREAD, family, len(of), *of[0])
             for family, of in sorted(lost.items())]
    if unlisted:
        notes.append("%d operations have a derivative rule and no argument named by it or by a verify test (differentiable unset): %s%s" % (
            len(unlisted), ", ".join(unlisted[:12]), ", ..." if len(unlisted) > 12 else ""))
    known = {op[0] for op in operations} | {e["name"] for e in source.estimators}
    files = {"index.tsv": "".join(index).encode(),
             "facets.tsv": "".join(tsv(bit, name, meaning) for bit, name, meaning, _ in FACETS).encode()}
    files.update(("shards/%s.jsonl" % domain, bytes(data)) for domain, data in shards.items())
    recipes = [tsv("name", "title", "keywords", "path", "language", "operations")]
    for r in source.recipes:
        lost = [n for n in r["operations"] if n not in known and n.rsplit(".", 1)[0] not in known]
        notes += ["the recipe %s uses %s, no operation of the catalog" % (r["name"], ", ".join(lost))] if lost else []
        for p in r["files"]:
            path = "recipes/%s/%s" % (r["name"], p.name)
            files[path] = p.read_bytes()
            recipes.append(tsv(r["name"], r["title"], r["keywords"], path, LANGUAGE_OF[p.suffix], " ".join(r["operations"])))
    files["recipes.tsv"] = "".join(recipes).encode()
    version = source.manifest["package_version"]
    installed = {"format": FORMAT, "package": "mojolearn", "package_version": version, "development_build": ".dev" in version,
                 "schema_hash": source.manifest["schema_hash"], "abi_version": source.manifest["abi_version"],
                 "counts": {"operations": len(index), "functions": counts["function"], "estimators": counts["estimator"],
                            "domains": len(shards), "recipes": len(source.recipes)},
                 "generated_from_commit": source.commit, "documentation_version": version}
    files["installed.json"] = (json.dumps(installed, indent=1) + "\n").encode()
    return files, notes


def packed_size(files):
    """About what a package gains by `files`: the sum of their compressed sizes, as a wheel holds them (a thread a core: zlib releases
    the interpreter's lock)."""
    with ThreadPoolExecutor() as pool:
        return sum(pool.map(lambda data: len(zlib.compress(data, 6)), files.values()))


def over_budget(files):
    """What of the catalog is past its budget (INDEX_BUDGET, PACKED_BUDGET), a line each."""
    sizes = (("the index", len(files["index.tsv"]), INDEX_BUDGET), ("the catalog, compressed,", packed_size(files), PACKED_BUDGET))
    return ["%s is %d bytes, over its budget of %d" % row for row in sizes if row[1] > row[2]]


def on_disk(root):
    """The files under `root` that are this generator's."""
    found = [root / name for name in OWN if (root / name).is_file()]
    found += [p for name in OWN_DIRS if (root / name).is_dir() for p in (root / name).rglob("*") if p.is_file()]
    return {p.relative_to(root).as_posix(): p for p in found}


def write(files, root):
    """Writes the catalog into `root`; a file of this generator's that it no longer writes is removed, another's never touched."""
    for name, path in on_disk(root).items():
        if name not in files:
            path.unlink()
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def without_commit(data):
    """installed.json without the commit it was written at: another commit with the same sources is no difference."""
    try:
        return {k: v for k, v in json.loads(data).items() if k != "generated_from_commit"}
    except (ValueError, AttributeError):
        return data


def differences(files, root):
    """What of `root`'s catalog is not `files`, a line each."""
    held, out = on_disk(root), []
    for name in sorted(set(files) | set(held)):
        if name not in held:
            out.append("%s is missing" % name)
        elif name not in files:
            out.append("%s is no longer written" % name)
        else:
            read = without_commit if name == "installed.json" else bytes
            if read(held[name].read_bytes()) != read(files[name]):
                out.append("%s differs" % name)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--out", type=Path, metavar="DIR", help="write the catalog into DIR")
    what.add_argument("--check", type=Path, metavar="DIR", help="compare DIR's catalog with what would be written")
    ap.add_argument("--commit", help="the commit the sources are of (default: this checkout's HEAD)")
    args = ap.parse_args(argv)
    try:
        files, notes = catalog_files(Source(commit=args.commit))
    except CatalogError as why:
        print("gen_catalog: %s" % why)
        return 1
    for note in notes:
        print("gen_catalog: note: %s" % note)
    if any(note.startswith(UNREAD) for note in notes):
        print("gen_catalog: a family's words could not be read (tools/ops/rule_readers.py): nothing is written")
        return 1
    if args.check:
        wrong = differences(files, args.check)
        for line in wrong:
            print("CATALOG %s" % line)
        print("gen_catalog: %d files of %s differ (python3 tools/ops/gen_catalog.py --out %s)" % (len(wrong), args.check, args.check)
              if wrong else "gen_catalog: %s is current" % args.check)
        return 1 if wrong else 0
    past = over_budget(files)
    for line in past:
        print("gen_catalog: %s: nothing is written (the budgets' note in this file)" % line)
    if past:
        return 1
    write(files, args.out)
    print("gen_catalog: %s: %d files, %d bytes (about %d compressed), the index %d" % (
        args.out, len(files), sum(map(len, files.values())), packed_size(files), len(files["index.tsv"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
