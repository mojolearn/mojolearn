#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE GENERATED RESIDENCY TESTS: for every operation that has a call the library admits, a verify test that runs it inside a Session on
tensors that lie on the session's device and states that no array crossed between host and device (docs/plans/OPEN_WORK_0.9.2.md "The four
capabilities across EVERY algorithm, measured"; the classes: tools/ops/capability_facts.py RESIDENCY).

    python3 tools/ops/gen_residency_tests.py                 write the tests, a file a domain, and the arms' rows
    python3 tools/ops/gen_residency_tests.py --check         rc 1 with a line "RESIDENCY <file> ..." per file that is not what this writes
    python3 tools/ops/gen_residency_tests.py --why FILE      write FILE, a line per operation without a test: path, what, why (.tsv)

WHAT IS WRITTEN
  src/core/schema/verify_lanes.d/residency_gen_<domain>.json   the tests; no other file of that name is kept
  tools/identity_lanes/coverage_sabotage.tsv                   between the two marks (MARKS), a fault arm a domain: ONE patch (PATCH), so one
                                                               faulted build, that brings the first array of every call home; the row
                                                               names the domain's first test of each form that lends a tensor, which must
                                                               then fail. And three arms of their own: RULE_ARM brings home the arrays of a
                                                               derivative rule's calls alone; ANSWER_ARM makes at home what a function makes of
                                                               numbers alone; COUNT_ARM leaves out the copies that the counted tests state

A TEST states what the session counts (Session.function_report: uploads and downloads, where the bytes move):
  identity.residency.<path>            (a) the call on the case's own arrays as tensors, (b) the same call again, (d) the second time on
                                       tensors that an operation of the session made, its answer read by an operation of the session: every
                                       row 0 and 0, the whole report stated (but one upload where the docs say that the answer is "formed on
                                       the host"). A call that changes its object is made on a new one
  identity.residency.backward.<path>   (c) where its rule names an argument that the case gives: the call recorded, the backward of the
                                       answer's sum, then two reports. The first states the call's row. The second is the WHOLE session's
                                       count (the field "total"): every function run since it was made, those that the rule's own programs
                                       call included, whose rows end with the program and stand in no list: 0 and 0, end to end
  identity.residency.step.<path>       of a layer, a loss and an optimizer: a model that holds it, one step of training (forward, loss,
                                       backward, the optimizer) and a second on the model the first one answered
  identity.residency.library.<path>    of a solver, the first of each domain: the test (a), (b), (d) again, its program one that answers
                                       through a function of the library (residency_recipes.py THROUGH)
  identity.residency.counted.<path>    of a function that has no test of zero copies, where its docs state what the host does (residency_calls.py
                                       `counted_call`): the call twice, and the copies it makes, which are not none: a download for each
                                       tensor that the host reads, an upload of an answer that lies in host memory
  identity.residency.setting.<path>.<argument>
                                       of a function and an argument that its docs say is read on the host (bounds, a structure, a start) and
                                       that no test above gives it as a tensor: the shortest hand-written verify test that gives it one (else the
                                       case at the default settings, where the argument is required), with every such argument a tensor, of the
                                       nearest float32 numbers: a download for each, and every other array read where it lies. The catalog
                                       shows the count; it does not decide the operation's class, since a call without the argument makes none
  of an estimator: the class made at the case's construction, its fit, and its transform (else its predict) twice, as above
  of stats: the functions of one law, at most GROUP_MOST of them, are one test (a law's functions share an entry; 2,500 operations are laws')
THE NUMBERS an operation answers are judged by its own tests, never here: these state the copies alone. RESIDENCY IS MEANINGFUL ON A GPU
LIBRARY ONLY: on the CPU's every count is 0 by construction, and what the run decides there is that the call is admitted.

WHERE THE CALLS COME FROM: the lane "defaults" of src/capi/tests/conformance.d (tools/ops/conformance_cases.py `default_records`), a case
an operation at its default settings, on a handful of numbers. An operation whose case needs an object before it, a program or a setting that
no default gives, takes its call from a RECIPE (tools/ops/residency_recipes.py): that same lane's cases of its class, else the shortest
hand-written verify test that makes the call; an array there that an earlier function answered is that function's node, whose answer is read in
the width it has (bits, codes, float64 records: no tensor of a test holds them). A float64 array becomes a tensor's float32, a whole number's int32 where the function reads
that. The arrays a function reads where they lie are its schema's "device_read"; the numbers, its params' "device_value". A call that is then
lent nothing gives as tensors the arrays whose default is a number (a law's loc and scale); one lent nothing still is tested where its schema
says that what it makes of numbers stays on the device ("device_answers").
NO TENSORS, BUT NUMBERS OF THE CALL: an array that the docs say is read on the host (its own row's doc, or a sentence of the function's that
names it: residency_calls.py `read_on_host`), a text, an array of no element, and the index arrays of a sparse matrix where the function
reads its values alone on the device. The test's note names those the docs give to the host.

WHERE NO TEST IS WRITTEN, `Untested` says why, and --why lists it:
  crosses   an array of the case that a tensor can hold (float32, int32, complex64 as pairs) is not in the schema's "device_read" in that
            dtype, and no doc states that the host reads it: the call brings it home. A FINDING, not a gap of this tool
  value     nothing is lent: the operation takes numbers alone, or whole numbers that size its answer, and no doc states where that is made
  form      the case has an argument that a tensor or a number is not (a text, a table, a callable), and no recipe has another
  cpu       the operation is not served on a GPU
  outside   it reads or writes a file or the process's own state (the schema's "process_state"): no Session calls it, so no row counts it
  no case   the case file has none that is plain (it expects a refusal, or makes an object first), and no verify test is a recipe
  by hand   a hand-written verify test counts its copies already, none or some, and none is generated
  listed    tools/ops/residency_tests_listed.tsv: path, form (`all`, `backward`, `step`, `library`, `counted`, `setting`), why. A row whose
            operation has no such test fails this tool
  chained   it is lent nothing, and a test of a function that reads its answer calls it first: its copies stand in that test's report
  setting   an ARGUMENT, not an operation (its path, a dot, its name): the docs say that the host reads it, and no verify test gives it in a
            form that a tensor can stand for

DETERMINISTIC: the order is the paths' byte order; no date, commit or measured number is written, and what this reads of the verify tests (which
arguments' gradients are read, which copies are counted, the recipes) leaves its own files out. PARALLEL: the cases' lines, the verify tests'
files, then the operations, over the cores (fork_map.py).
RUN IT AFTER gen_function_schema.py (it writes the cases) and run gen_member_schema.py, gen_function_schema.py and gen_verify_table.py again
where it changed a file: the tests are their input. The cases of functions and estimators do not depend on the tests, so once is enough."""
import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import capability_facts  # noqa: E402
import conformance_cases as CC  # noqa: E402  (the case file's reader)
import fork_map  # noqa: E402
import gen_catalog  # noqa: E402  (the answers of a function, the inputs of a method's rule, the gradients the tests read)
import gen_import_formats  # noqa: E402  (the names kept out of the public docs)
import gen_verify_table  # noqa: E402  (the functions' schema written out)
import residency_recipes as recipes  # noqa: E402
import rule_readers  # noqa: E402
from adapter_templates import plan, python_template as PT, views  # noqa: E402
from residency_calls import (  # noqa: E402
    NODE, Call, Tensor, Untested, construct_json, counted_call, function_answer, host_settings, lend_arrays, lend_defaults, lend_values,
    method_answer, places, tensor_of, value_json)

LANES = "src/core/schema/verify_lanes.d"
PREFIX = "residency_gen_"
#: the files of tests that a generator of this kind writes (this one's; tools/ops/gen_gradient_checks.py's, lane w1376): none is read for
#: a recipe or a gradient, or one generator's files would follow the other's
GENERATED = (PREFIX, "gradient_gen_")
LISTED = "tools/ops/residency_tests_listed.tsv"
ARMS = "tools/identity_lanes/coverage_sabotage.tsv"
#: the lines of ARMS between which this file's rows stand
MARKS = ("# BEGIN residency arms, WRITTEN BY tools/ops/gen_residency_tests.py; do not edit", "# END residency arms")
PATCH = "autograd/sabotage/residency_first_array_home.patch"
#: the arm of a derivative rule's own calls: its name, its patch, and the function whose rule calls another one on a tensor (the density)
RULE_ARM = ("residency-rule-calls", "autograd/sabotage/residency_rule_array_home.patch", "stats.norm.cdf")
#: the most functions of one law in a test: a refusal hides those after it, and a test a function would be 2,500 more
GROUP_MOST = 6
FORMS = ("all", "backward", "step", "library", "counted", "setting")
BACKWARD, STEP, LIBRARY, COUNTED = ("identity.residency.%s." % form for form in FORMS[1:5])
SETTING = gen_catalog.SETTING_TESTS
#: the arm of the counted tests: its name and its patch, which leaves both counts out
COUNT_ARM = ("residency-counted", "autograd/sabotage/residency_copies_unsaid.patch")
#: the arm of the tests whose function is given numbers alone: its answer is made in host memory
ANSWER_ARM = ("residency-answers", "autograd/sabotage/residency_answers_at_home.patch")


def report_of(*fields):
    return {"method": "function_report", "values": [{"key": "fields", "kind": "texts", "texts": list(fields)}]}


FIELDS = dict(report_of("function", "uploads", "downloads"), digest=True)
#: the session's whole count: one row under this name (src/autograd/session_member.mojo, the field "total")
TOTAL = dict(report_of("total"), expect=[{"name": "report", "text": json.dumps([{"function": "*", "uploads": 0, "downloads": 0}], indent=2)}],
             digest=True)


# ---- the cases

def default_cases(text):
    """The records of the lane "defaults" of the case file's text, in its order."""
    lines = [line for line in text.split("\n") if line.startswith("M\t") and "\tklane\tsdefaults\t" in line[:64]]
    return fork_map.fork_map(lambda line: CC._value(line.split("\t"), 1)[0], lines)


def plain(record):
    """Whether a record makes no other object, expects no refusal and writes no file."""
    return (not record["refusal"] and not record["files"] and record["column"] == "any"
            and all(not c["refusal"] and c["op"] in ("function", "method") for c in record["calls"]))


# ---- the library

class Library:
    """What is read of the library, once."""

    def __init__(self, repo=REPO):
        self.repo = Path(repo)
        manifest = json.loads((self.repo / "src/capi/mojolearn_api.json").read_text())
        plans = plan.build_plans(manifest)
        self.functions = {f["path"]: f for f in plans["functions"]}
        self.classes = {e["name"]: e for e in PT.python_offered(plans)[0]}  # (as gen_catalog.py: with the paths users write)
        self.schema = gen_verify_table.schema_functions()
        self.excluded = gen_import_formats.excluded_names(self.repo)
        self.ruled, self.forms = rule_readers.ruled(), rule_readers.class_forms()
        #: the verify tests that are not this file's own
        self.hand = sorted(p for p in (self.repo / LANES).glob("*.json") if not p.name.startswith(GENERATED))
        #: {a path: the arguments a verify test reads a gradient of}; the paths whose copies one counts, without one
        self.gradients, self.counted = {}, set()
        #: the paths of which a verify test counts a copy, and those LISTED for one (`found`): their answers begin no chain of zero copies
        self.brings = set()
        for gradients, moved, *_ in fork_map.fork_map(gen_catalog.lanes_read, self.hand):
            for path, argument in gradients:
                self.gradients.setdefault(path, set()).add(argument)
            self.counted.update(path for path, up, down, _ in moved if not up and not down)
            self.brings.update(path for path, up, down, _ in moved if up or down)
        #: {a function, or (a class, its method, how many calls): its plain case}, {a class: every case whose last call is a method of it}
        self.records, self.members = {}, {}
        for r in default_cases(CC.read_cases_text(self.repo / CC.INDEX_REL)):
            last = r["calls"][-1] if r["calls"] else {}
            if last.get("op") == "function" and r["estimator"] is None and len(r["calls"]) == 1:
                self.records.setdefault(last["name"], r)
            elif last.get("op") == "method" and r["estimator"] is not None:
                self.records.setdefault((r["estimator"], last["name"], len(r["calls"])), r)
            made = recipes.class_of_record(r)
            if made is not None:
                self.members.setdefault(made, []).append(r)
        #: {a function or a class: the shortest verify tests that make its call}, read for the operations that need one (`read_recipes`)
        self.recipes = {}

    def read_recipes(self, wanted):
        wanted = frozenset(wanted)
        found = {}
        for part in fork_map.fork_map(lambda path: recipes.recipes_read(path, wanted), self.hand):
            for name, size, lane, x in part:
                found.setdefault(name, []).append((size, lane, x))
        self.recipes = {name: [x for _, _, x in sorted(held, key=lambda f: f[:2])[:recipes.TRIED]] for name, held in found.items()}

    def read_settings(self, wanted):
        """{(a function, an array of `wanted[function]`): the shortest verify tests that give it, TRIED at most}."""
        found = {}
        for part in fork_map.fork_map(lambda path: recipes.settings_read(path, wanted), self.hand):
            for name, keys, size, lane, x in part:
                for key in keys:
                    found.setdefault((name, key), []).append((size, lane, x))
        return {at: [x for _, _, x in sorted(held, key=lambda f: f[:2])[:recipes.TRIED]] for at, held in found.items()}

    def callable(self, f, product=False):
        """Refuses a function (its plan) that no GPU serves or no Session calls (`product`: one that answers an object to a later call)."""
        if "gpu" not in f["devices"]:
            raise Untested("cpu", "its schema names no GPU")
        row = self.schema.get(f["path"]) or {}
        # (an array that it writes where that lies, torch.nn.init's tensor: a node is given the tensor, which plan.py `in_session` does not
        # offer under a name of its own)
        written = any(a.get("inplace") and a.get("device_write") and not a.get("optional") for a in row.get("arrays") or [] if isinstance(a, dict))
        if row.get("process_state"):
            raise Untested("outside", "it reads or writes a file or the process (its schema's process_state), so no Session calls it")
        if f["c_pending"] or not (product or written or plan.in_session(f)):
            raise Untested("form", "no Session calls it")

    def served(self, path, names):
        """The arguments of `path` a gradient passes in: those its rule's words list, and those a hand-written test reads one of."""
        if path not in self.ruled:
            return set()
        words = rule_readers.refusal_words(path)
        if rule_readers.serves_nothing(words):
            return set()
        return set(rule_readers.served_arguments(words, names)) | self.gradients.get(path, set())


# ---- the functions and the estimators at their plain cases

def case_values(lib, path):
    """(the arrays, the values as JSON) of function `path`'s default-settings case."""
    record = lib.records.get(path)
    # (the record that another function answers, a model or a law, is no array of numbers that a case can make up: the library refuses it)
    if " made first" in str(((lib.schema.get(path) or {}).get("conformance") or {}).get("verify_none") or ""):
        raise Untested("no case", "its schema says that what it takes is made first")
    if record is None or not plain(record):
        raise Untested("no case", "the case file has no plain case of it")
    case, values = record["calls"][0], {}
    for v in case["values"]:
        if v["key"] == "device":
            raise Untested("form", "its case names a device")
        values[v["key"]] = value_json(v["key"], v["kind"], v)
    return case, values


def stated_call(lib, path):
    """The Call of function `path` at that case whose copies its docs state (residency_calls.py `counted_call`)."""
    f = lib.functions[path]
    Library.callable(lib, f)
    case, values = case_values(lib, path)
    return counted_call(f, lib.schema.get(path) or {}, values, case)


def function_call(lib, path):
    """The Call of function `path` at its default-settings case."""
    f = lib.functions[path]
    Library.callable(lib, f)
    case, values = case_values(lib, path)
    call = Call(path)
    call.arguments.update(values)
    row = lib.schema.get(path) or {}
    lend_arrays(call, f, row, case["arrays"])
    lend_values(call, row)
    if not call.tensors:
        lend_defaults(call, row)
    function_answer(lib, call, f, () if call.tensors else case.get("expect") or ())
    if not call.tensors and (call.reader is None or call.up or "device_answers" not in row):
        raise Untested("value", "it is lent no array%s" % ("" if call.reader is None else ", and its schema does not say that what it makes of "
                                                           "numbers stays on the device (device_answers)"))
    return call


class Fitted:
    """The nodes of an estimator's test: the class made with `settings`, its `fit`, and `answer`, its transform or its predict (None: it has
    neither at its defaults)."""

    def __init__(self, name, settings, fit, answer):
        self.name, self.settings, self.fit, self.answer = name, settings, fit, answer


#: the methods whose answer a test reads, the first that has a case
ANSWERS = ("transform", "predict")


def member_call(name, case):
    """The Call of a method of class `name` in a case; the object's state is the first input, which the test's text names (`with_state`)."""
    call = Call("%s.%s" % (name, case["name"]))
    for a in case["arrays"]:
        if a["key"] in call.arguments:
            raise Untested("form", "%s is a list of arrays" % a["key"])
        call.lend(a["key"], [tensor_of(a, ["F32", "I32"])], False)
    for v in case["values"]:
        call.arguments[v["key"]] = value_json(v["key"], v["kind"], v)
    return call


def fitted(lib, e, answers=ANSWERS):
    """The Fitted of class `e` (its plan) at its default-settings case; `answers`: the methods whose answer is read, the first that has a
    case (tools/ops/gen_gradient_checks.py asks for one method at a time, and for none: the fit alone)."""
    name = e["name"]
    if "gpu" not in e["devices"]:
        raise Untested("cpu", "its schema names no GPU")
    if not capability_facts.class_capturable(e):
        raise Untested("form", "no Session makes it")
    found = next(((m, lib.records[name, m, 2]) for m in answers if (name, m, 2) in lib.records), None)
    method, record = found or (None, lib.records.get((name, "fit", 1)))
    if record is None or not plain(record) or record["calls"][0]["name"] != "fit" or any(c["on"] != CC.CASE_STATE for c in record["calls"]):
        raise Untested("no case", "the case file has no plain case of its fit")
    settings = {c["param"]: construct_json(c) for c in record["construct"]}
    if settings.get("device") is not None:
        raise Untested("form", "its case names a device")
    fit = member_call(name, record["calls"][0])
    if not fit.tensors:
        raise Untested("value", "its fit is lent no array")
    if method is None:
        return Fitted(name, settings, fit, None)
    answer = member_call(name, record["calls"][1])
    method_answer(lib, answer, next(m for m in e["methods"] if m["name"] == method))
    return Fitted(name, settings, fit, answer)


# ---- the calls that need something made first

#: the methods of a class that a chain ends in, the first that has a recipe; after them any that is lent an array
WANTED = ("forward", "transform", "predict", "step_functional", "scale", "__call__", "split", "fit")
#: those that leave their object as it was: called again on it (another is called again on a new one)
SAME_OBJECT = {"forward", "transform", "predict", "predict_proba", "decision_function", "score", "evaluate", "scale", "__call__", "split"}


def chained(lib, name, said):
    """The Chain of an operation (a function's path or a class) from its recipes; `said`, why its plain case gave none, where they do not."""
    held = [recipes.of_record(r) for r in sorted(lib.members.get(name, ()), key=lambda r: WANTED.index(r["calls"][-1]["name"]) if r["calls"][
        -1]["name"] in WANTED else len(WANTED))]
    read = [lambda r=r: r for r in held if r is not None] + [lambda x=x: recipes.of_lane(x) for x in lib.recipes.get(name, ())]
    for recipe in read:
        try:
            return recipes.chain_of(lib, recipe(), name, WANTED)
        except (Untested, KeyError, TypeError, ValueError) as lost:
            # (a text in a form that this reader does not know is no recipe, and --why says what it met)
            why = lost if isinstance(lost, Untested) else Untested("form", "a recipe in a form not read here (%s: %s)" % (
                type(lost).__name__, lost))
            if said.what != "crosses":  # (a crossing is the finding; else the word of the plain case, and what the recipe lacks)
                said = why if why.what == "crosses" else Untested(said.what, why.why)
    raise said


def default_recipe(lib, path, key):
    """[what answers the Recipe of function `path`'s default-settings case] where that case gives the array `key` (a required one: how many zeros,
    a grid) and is plain; else []."""
    record = getattr(lib, "records", {}).get(path)
    if (record is None or not plain(record) or all(a["key"] != key for a in record["calls"][0]["arrays"])
            or " made first" in str(((lib.schema.get(path) or {}).get("conformance") or {}).get("verify_none") or "")):
        return []
    return [lambda: recipes.of_record(record)]


def setting_chains(lib, path, given, held):
    """([(an array of function `path` that its docs give to the host, the Chain of a call that is lent it)], [(an array, why it has none)]);
    `given`: what Library.read_settings found; `held`: the arrays whose copies another test counts. An array that the chain of one before it
    is lent too has none of its own."""
    f, out, left, held = lib.functions[path], [], [], set(held)
    for key in host_settings(f, lib.schema.get(path) or {}):
        if key in held:
            continue
        said = Untested("form", "no verify test gives it")
        for read in [lambda x=x: recipes.of_lane(x) for x in given.get((path, key), ())] + default_recipe(lib, path, key):
            try:
                chain = recipes.setting_chain(lib, read(), path, key)
            except (Untested, KeyError, TypeError, ValueError) as lost:  # (as `chained`)
                said = lost if isinstance(lost, Untested) else Untested("form", "a recipe in a form not read here (%s: %s)" % (
                    type(lost).__name__, lost))
                continue
            out.append((key, chain))
            held.update(chain.nodes[-1].home)
            break
        else:
            left.append((key, said.why))
    return out, left


def counted_by_hand(lib, name):
    """Whether a hand-written verify test counts the copies of a function, or of a method of a class."""
    return any(path == name or path.startswith(name + ".") for path in lib.counted)


# ---- a step of training

MODEL = "Sequential"
SGD = {"@make": "SGD", "lr": 0.125}
#: the layers with a forward of their own that a model holds too (src/core/schema/nn_sequential.json, its parameter `layers`)
LAYERS_TOO = {"AdaptiveAvgPool2d", "AdaptiveMaxPool2d", "AvgPool1d", "AvgPool2d", "BatchNorm1d", "BatchNorm2d", "Conv1d", "Conv2d", "LayerNorm",
              "MaxPool1d", "MaxPool2d"}


def model_of(layers, x):
    """The Chain of a model of `layers` (objects, as JSON) and its forward at the tensor `x`."""
    new, forward = Call(MODEL), Call(MODEL + ".forward")
    new.arguments["@new"] = {"layers": layers, "input_shape": x.shape[1:]}
    forward.arguments["@state"] = {NODE: 0}
    forward.lend("X", [x], False)
    return recipes.Chain([new, forward], [], "")


def trained(e, chain):
    """(the Chain whose last call is lent the rows that a step of training takes, the optimizer) for class `e` and its Chain; None for one
    that no model trains."""
    last = chain.nodes[-1]
    if last.path == "%s.step_functional" % e["name"]:
        made = chain.nodes[0].arguments.get("@new") or {}
        return model_of([{"@make": "Linear", "in_features": 2, "out_features": 1}], Tensor("F32", [2, 2], [1.0, 0.0, 0.0, 1.0])), dict(
            {"@make": e["name"]}, **made)
    if last.path == "%s.forward" % e["name"] and e["name"] in LAYERS_TOO and last.tensors[0].dtype == "F32":
        x = last.tensors[0]
        layer = dict({"@make": e["name"]}, **chain.nodes[0].arguments["@new"])
        return model_of([layer] + ([{"@make": "Flatten"}] if len(x.shape) > 2 else []), x), SGD
    if last.path in (MODEL + ".forward", MODEL + ".evaluate") and e["name"] != MODEL and last.tensors[0].dtype == "F32":
        return chain, SGD
    return None


# ---- the text of a test

class Text:
    """The calls of one test, and the rows its report has."""

    def __init__(self, chain=None, slug="", library=False):
        """`chain`: one whose programs are made first, answering through a function of the library with `library`; `slug`: the word that sets
        this test's scratch files apart."""
        self.calls, self.rows, self.count, self.slug = recipes.setup_calls(chain, slug) if chain else [], [], 0, slug
        self.picked = {}  # {(a node of the chain, the number of an answer after its first): its name}
        if library:
            self.calls = recipes.through_the_library(self.calls)

    def name(self, letter):
        self.count += 1
        return "$%s%d" % (letter, self.count)

    def tensor(self, t, requires_grad=False):
        name = self.name("x")
        call = {"method": "tensor" if t.dtype == "F32" else "ids",
                "arrays": [{"key": "x", "dtype": t.dtype, "shape": t.shape, "data": t.data}]}
        if requires_grad:
            call["values"] = [{"key": "requires_grad", "kind": "bool", "integer": 1}]
        self.calls.append(dict(call, **{"as": name}))
        return name

    def operation(self, method, *values):
        name = self.name("r")
        self.calls.append({"method": method, "values": list(values), "as": name})
        return name

    def again(self, name, factor=1.0):
        """A tensor of the same numbers, or of `factor` times them, that an operation of the session made."""
        return self.operation("scale", {"key": "input", "ref": name}, {"key": "factor", "kind": "float", "number": factor})

    def node(self, path, arguments, inputs, answered=False, output=0, up=0, down=0):
        """A call of the library as a node of the session; the name of its answer number `output` where it is asked for. `up`, `down`: its row
        of the report on a GPU library."""
        text = recipes.named_apart(json.dumps(arguments), self.slug)
        call = {"method": "function", "values": [
            {"key": "function", "kind": "str", "text": path}, {"key": "arguments", "kind": "str", "text": text}]
            + [{"key": "inputs", "ref": n} for n in inputs]}
        name = self.name("a") if answered else None
        if answered:
            call["also"] = {name: "field:outputs#%d" % output}
        self.calls.append(call)
        self.rows.append({"function": path, "uploads": up, "downloads": down})
        return name

    def link(self, call, tensors, answers, answered=False, up=0, more=0):
        """A node of a chain on the tensors `tensors`; `answers`: what the chain's nodes answered so far, first answers alone (the others:
        `picked`); `more`: copies beside those the Call states."""
        arguments, nodes = call.numbered()
        return self.node(call.path, arguments, tensors + [self.picked[j] if isinstance(j, tuple) else answers[j] for j in nodes], answered, up=up,
                         down=(call.down or 0) + call.heads + more)

    def pick(self, which, asked):
        """Names for the answers of the chain's node `which`, the last call, that later nodes ask for beside its first (`asked`)."""
        for j in asked:
            if j[0] == which:
                self.picked[j] = self.name("a")
                self.calls[-1]["also"][self.picked[j]] = "field:outputs#%d" % j[1]

    def read(self, reader, name):
        if reader == "scale":
            self.again(name)
        elif reader == "cat":
            self.operation("cat", {"key": "tensors", "ref": name}, {"key": "tensors", "ref": name},
                           {"key": "dim", "kind": "int", "integer": 0})

    def report(self):
        """(the whole report's text, its beginning: all these rows and no end)."""
        text = json.dumps(self.rows, indent=2)
        return text, text[:-2]

    def tampered(self, close):
        """The test's last call: a tensor of its own read back, which the tamper moves (the first float one of this session; one more where
        every tensor holds whole numbers). `close`: the names whose gradient is read instead."""
        at = next((k for k, c in enumerate(self.calls) if c["method"] == "tensor" and "on" not in c), None)
        if at is None:
            self.calls.insert(0, {"method": "tensor", "arrays": [{"key": "x", "dtype": "F32", "shape": [1], "data": [1.0]}], "as": "$t"})
            at = 0
        self.calls[at] = {"method": "tensor", "tamper": True, **{k: v for k, v in self.calls[at].items() if k != "method"}}
        if close:
            self.calls += [{"method": "grad", "values": [{"key": "h", "ref": n}], "digest": True} for n in close]
        else:
            self.calls.append({"method": "numpy", "values": [{"key": "h", "ref": self.calls[at]["as"]}], "digest": True})


def with_state(arguments):
    """A method's arguments with the object's state as input 0 and every tensor one place later."""
    return dict({"@state": {"@input": 0}}, **{
        k: dict(v, **{"@input": v["@input"] + 1}) if isinstance(v, dict) and "@input" in v else v for k, v in arguments.items()})


def lane(name, note, text, begun, source, record):
    whole, beginning = text.report()
    out = {"lane": name, "profile": "identity", "note": note,
           "expect": [{"name": "report", "contains": beginning} if begun else {"name": "report", "text": whole}],
           "expect_source": source, "estimator": "Session", "construct": {"record": record}, "fit": False}
    if any("on" in c for c in text.calls):  # (the session on which the programs are made)
        out["make"] = [{"estimator": "Session", "construct": {"record": False}}]
    return dict(out, calls=text.calls)


NOTE = ("%s at its default-settings case, on tensors of the session: called twice, the second time on tensors that an operation of the "
        "session made and with its answer read by one. No array crosses. A tensor of the test is read back, which the tamper moves.")
SOURCE = ("By definition: an array that a function reads where it lies is lent, and what it answers of a lent array stays there "
          "(src/core/device_lent.mojo). Fault arm %s on a GPU library: the first array of each call comes home, downloads 1 for 0.")
#: what is said of the arrays of a zero-copy test that its function's docs give to the host
STATED_NOTE = " Numbers of the call and no tensors, for the docs say that the host reads them: %s."
#: of a zero-copy test one of whose functions forms its answer in host memory, in the place of "No array crosses."
HOST_ANSWER_NOTE = ("No array crosses but the answer of %s, which is formed in host memory, as its doc says: one upload, when an operation reads the "
                    "second one. The report is in no digest, since a CPU library copies nothing.")
HOST_ANSWER_SOURCE = "An answer in host memory goes up once, when an operation reads it (src/autograd/ops_api.mojo `function_records`). "
COUNTED_NOTE = ("%s at its default-settings case, called twice, and what crosses between host and device on a GPU library. %s The report is in no "
                "digest, since a CPU library copies nothing. A tensor of the test is read back, which the tamper moves.")
COUNTED_SOURCE = ("By definition: a tensor that a function reads on the host comes home once a call (src/autograd/ops_api.mojo `_function_lend`), and "
                  "an answer in host memory goes up once, when an operation reads it (`function_records`). Fault arm residency-counted on a GPU "
                  "library: neither is counted, 0 for what is stated: WRONG.")
SETTING_NOTE = ("%s as in %s, called twice, with %s as tensors of the session, and what crosses between host and device on a GPU library. %s No "
                "other array crosses. The report is in no digest, since a CPU library copies nothing. A tensor of the test is read back, which "
                "the tamper moves.")
#: of the calls that are given a record (an agent, a policy, a model), by whose settings the host lays the launches out
HEADS_SAID = "%s reads the settings of what it is given there on the host, as its doc says, %d download(s) a call"
HOSTED_SAID = ("the record that %s makes of numbers is in host memory, where the first call reads it; the second is given it as a tensor, so it goes up "
               "once and %s")
HEADS_SOURCE = ("By definition: what a function reads of a lent array on the host is counted (src/core/device_lent.mojo `lent_home`; how often: the "
                "schema's head_home), and an answer in host memory goes up once, when an operation reads it (src/autograd/ops_api.mojo "
                "`function_records`). Fault arm residency-counted on a GPU library: neither is counted, 0 for what is stated: WRONG.")
BACK_NOTE = ("The backward through %s at its default-settings case: the sum of the answer with respect to %s. No array crosses, in the call (the first "
             "report) or in any function that the session ran up to the end of the backward, those its rule calls included (the second, "
             "the session's whole count). The gradient is read back after them.")
BACK_SOURCE = ("By definition, as identity.residency.%s; a rule's own functions are nodes like any other. Fault arm %s on a GPU library: "
               "the first array of each call comes home, downloads 1 for 0.")
CHAIN_NOTE = ("%s, with what it needs made first, from %s, on tensors of the session: called twice, the second time %son tensors that an "
              "operation of the session made. No array crosses. A tensor of the test is read back, which the tamper moves.")
CHAIN_BACK_NOTE = BACK_NOTE.replace("%s at its default-settings case", "%s, with what it needs made first, from %s")
LIBRARY_NOTE = " Its program answers through a function of the library, %s of what it answered and e, which is the same numbers."
TRAINING_NOTE = ("Two steps of training of a model with %s, the second on the model that the first answered: the forward, the loss, the "
                 "backward and the optimizer's step, on tensors of the session. No array crosses. A tensor of the test is read back, which "
                 "the tamper moves.")


def arm_of(domain):
    return "residency-%s" % domain.replace("_", "-")


def slug_of(name):
    return re.sub(r"[^A-Za-z0-9]+", "-", name)


def stated_note(calls):
    """What the note of a zero-copy test adds of the arrays that its calls give to the host, "" for none."""
    said = ["%s of %s" % (", ".join(c.stated), c.path) for c in calls if c.stated]
    return STATED_NOTE % "; ".join(said) if said else ""


def by_column(out, rows):
    """Test `out`, whose report `rows` has a copy, told apart by the column: a CPU library copies nothing. The report is then in no digest."""
    none = json.dumps([dict(row, uploads=0, downloads=0) for row in rows], indent=2)
    out["expect"] = [{"name": "report", "column": "cpu", "text": none}, dict(out["expect"][0], column="gpu")]
    out["skip_fields"] = ["report"]
    return out


def host_answers(out, calls, rows):
    """Zero-copy test `out` as it is where a call of `calls` answers in host memory (`Call.up`): its one upload in the note, the source and
    the expectation; `out` itself where none does."""
    up = ", ".join(c.path for c in calls if c.up)
    if not up:
        return out
    out["note"] = out["note"].replace("No array crosses.", HOST_ANSWER_NOTE % up)
    out["expect_source"] = HOST_ANSWER_SOURCE + out["expect_source"]
    return by_column(out, rows)


def forward_lane(name, calls, arm):
    """The test of the functions of `calls`, each called twice."""
    t = Text()
    for call in calls:
        given = [t.tensor(x) for x in call.tensors]
        t.node(call.path, call.arguments, given)
        made = [t.again(n) if x.dtype == "F32" else n for x, n in zip(call.tensors, given)]
        answer = t.node(call.path, call.arguments, made, answered=call.reader is not None, up=int(call.up))
        t.read(call.reader, answer)
    t.calls.append(FIELDS)
    t.tampered([])
    note = NOTE if any(c.reader for c in calls) else NOTE.replace(" and with its answer read by one", "")
    return host_answers(lane("identity.residency." + name, note % ", ".join(c.path for c in calls) + stated_note(calls), t, False, SOURCE % arm,
                             False), calls, t.rows)


def moved_said(call):
    """What crosses in the calls of a counted test, in words."""
    home = "The host reads what it is given, as its doc says: %d download%s a call." % (call.down, "" if call.down == 1 else "s")
    return (home if call.down else "It is given no tensor.") + (
        " It answers in host memory: one upload, when an operation reads the second answer." if call.up else "")


def counted_lane(name, call):
    """The test of a function whose copies its docs state: called twice, as `forward_lane`'s, and the counts are what is stated."""
    t = Text()
    given = [t.tensor(x) for x in call.tensors]
    t.node(call.path, call.arguments, given, down=call.down)
    made = [t.again(n) for n in given]  # (each of them float32: `counted_call`)
    t.read(call.reader, t.node(call.path, call.arguments, made, answered=call.up, up=int(call.up), down=call.down))
    t.calls.append(FIELDS)
    t.tampered([])
    return by_column(lane(COUNTED + name, COUNTED_NOTE % (call.path, moved_said(call)), t, False, COUNTED_SOURCE, False), t.rows)


def setting_lane(name, key, chain):
    """The test of a function given `key`, an array its docs give to the host, twice: that array's copies (and those of the other such arrays
    of the call), and none of the arrays it reads where they lie."""
    last = chain.nodes[-1]
    t = Text(chain, slug_of("setting-%s-%s" % (name, key)))
    given = [[t.tensor(x) for x in call.tensors] for call in chain.nodes]
    answers = linked(t, chain, given)
    again = [t.again(n) if x.dtype == "F32" else n for x, n in zip(last.tensors, given[-1])]
    t.read(last.reader, t.link(last, again, answers, last.reader is not None, int(last.up)))
    t.calls.append(FIELDS)
    t.tampered([])
    return by_column(lane("%s%s.%s" % (SETTING, name, key), SETTING_NOTE % (name, chain.source, " and ".join(last.home), moved_said(last)), t, False,
                          COUNTED_SOURCE, False), t.rows)


def backward_of(t, answers):
    """The backward of the sum of every answer, and the two reports after it."""
    total = None
    for name in answers:
        one = t.operation("sum", {"key": "input", "ref": name})
        total = one if total is None else t.operation("add", {"key": "input", "ref": total}, {"key": "other", "ref": one})
    t.calls.append({"method": "backward", "values": [{"key": "loss", "ref": total}]})
    t.calls += [FIELDS, TOTAL]


def leaves_said(calls):
    """What the gradient is taken in, by the arguments' names ("x and loc of stats.norm.cdf" where the test has several calls)."""
    def names(c):
        return " and ".join(k for k, v in c.arguments.items() if set(places(v)) & set(c.leaves))
    return names(calls[0]) if len(calls) == 1 else ", ".join("%s of %s" % (names(c), c.path) for c in calls)


def backward_lane(name, calls, arm):
    t, answers, leaves = Text(), [], []
    for call in calls:
        given = [t.tensor(x, k in call.leaves) for k, x in enumerate(call.tensors)]
        answers.append(t.node(call.path, call.arguments, given, answered=True))
        leaves += [given[k] for k in call.leaves]
    backward_of(t, answers)
    t.tampered(leaves)
    return lane(BACKWARD + name, BACK_NOTE % (", ".join(c.path for c in calls), leaves_said(calls)) + stated_note(calls), t, True,
                BACK_SOURCE % (name, arm), True)


def fitted_lane(name, x, arm, back=False):
    """The test of an estimator: its construction, its fit and its answer, twice; with `back`, its answer once and the backward."""
    t = Text()
    made = t.node(x.name, {"@new": x.settings}, [], answered=True)
    state = t.node(x.fit.path, with_state(x.fit.arguments), [made] + [t.tensor(y) for y in x.fit.tensors], answered=True)
    if back:
        given = [t.tensor(y, k in x.answer.leaves) for k, y in enumerate(x.answer.tensors)]
        answer = t.node(x.answer.path, with_state(x.answer.arguments), [state] + given, answered=True)
        backward_of(t, [answer])
        t.tampered([given[k] for k in x.answer.leaves])
        return lane(BACKWARD + name, BACK_NOTE % (x.name, leaves_said([x.answer])), t, True, BACK_SOURCE % (name, arm), True)
    if x.answer is not None:
        given = [t.tensor(y) for y in x.answer.tensors]
        t.node(x.answer.path, with_state(x.answer.arguments), [state] + given)
        again = [t.again(n) if y.dtype == "F32" else n for y, n in zip(x.answer.tensors, given)]
        t.read(x.answer.reader, t.node(x.answer.path, with_state(x.answer.arguments), [state] + again, answered=True))
    t.calls.append(FIELDS)
    t.tampered([])
    said = x.name if x.answer is None else "%s, its fit and its %s" % (x.name, x.answer.path.split(".")[-1])
    note = NOTE if x.answer is not None else ("%s made and fitted at its default-settings case, on tensors of the session. No array crosses. "
                                              "A tensor of the test is read back, which the tamper moves.")
    return lane("identity.residency." + name, note % said, t, False, SOURCE % arm, False)


def linked(t, chain, given, reader=None):
    """The nodes of `chain` on the tensors `given` (a list a node); what they answered, the last one where `reader` reads it."""
    answers, asked = [], sorted({j for call in chain.nodes for j in call.numbered()[1] if isinstance(j, tuple)})
    for k, call in enumerate(chain.nodes):
        answers.append(t.link(call, given[k], answers, k + 1 < len(chain.nodes) or reader is not None))
        t.pick(k, asked)
    return answers


def moves(chain):
    """Whether a call of `chain` makes copies that are stated of it: its test is one of stated copies, and it has none of a backward."""
    return any(call.moves() for call in chain.nodes)


def chain_lane(name, chain, arm, back=False, library=False):
    """The test of a call that needs something made first, twice; with `back`, once and the backward; with `library`, twice on programs that
    call a function of the library."""
    last = chain.nodes[-1]
    t = Text(chain, slug_of(("back-" if back else "library-" if library else "") + name), library)
    given = [[t.tensor(x, back and call is last and k in last.leaves) for k, x in enumerate(call.tensors)] for call in chain.nodes]
    answers = linked(t, chain, given, last.reader if back else None)
    said = name if name == last.path else "%s, in %s" % (name, last.path)
    if back:
        backward_of(t, answers[-1:])
        t.tampered([given[-1][k] for k in last.leaves])
        return lane(BACKWARD + name, CHAIN_BACK_NOTE % (said, chain.source, leaves_said([last])) + stated_note(chain.nodes), t, True,
                    BACK_SOURCE % (name, arm), True)
    same = last.path == name or last.path.rsplit(".", 1)[-1] in SAME_OBJECT

    def again(k):
        return [t.again(n) if x.dtype == "F32" else n for x, n in zip(chain.nodes[k].tensors, given[k])]
    if same:
        # (a record made in host memory is given the second time as a tensor: it goes up once, when that operation reads it)
        lent = list(answers)
        for node in last.hosted:
            lent[node] = t.again(answers[node])
            t.rows[node]["uploads"] += 1
        up = last.up and (last.formed or not last.hosted)  # (given the tensor, a function whose answer is not made on the host leaves it there)
        answer = t.link(last, again(-1), lent, last.reader is not None, int(up), sum(last.hosted.values()))
    else:
        answer = linked(t, chain, [again(k) for k in range(len(chain.nodes))], last.reader)[-1]
    t.read(last.reader, answer)
    t.calls.append(FIELDS)
    t.tampered([])
    note = CHAIN_NOTE % (said, chain.source, "" if same else "on a new object and ") + stated_note(chain.nodes)
    if library:
        note += LIBRARY_NOTE % recipes.THROUGH[0]
    if moves(chain):
        said = "; ".join(filter(None, [HEADS_SAID % (n.path, n.heads) if n.heads else "" for n in chain.nodes] + [
            HOSTED_SAID % (chain.nodes[node].path, "its settings come home, %d download(s)" % copies if copies else "nothing of it comes home")
            for node, copies in last.hosted.items()]))
        if last.up and (last.formed or not last.hosted):
            said += "; the answer of %s, which is in host memory, goes up once, when an operation reads the second one" % last.path
        note = note.replace("No array crosses.", "What crosses between host and device on a GPU library: %s. The report is in no digest, since a CPU "
                            "library copies nothing." % said)
        return by_column(lane(COUNTED + name, note, t, False, HEADS_SOURCE, False), t.rows)
    return host_answers(lane((LIBRARY if library else "identity.residency.") + name, note, t, False, SOURCE % arm, False), [last], t.rows)


def training_lane(name, chain, optimizer, arm):
    """Two steps of training of the model of `chain`: on the rows of its last call, a forward (its targets are then half of what the model
    answers) or an evaluation (its own targets)."""
    last = chain.nodes[-1]
    t = Text(chain, slug_of("step-" + name))
    given = [[t.tensor(x) for x in call.tensors] for call in chain.nodes]
    answers = linked(t, chain, given, "scale")
    x = given[-1][places(last.arguments["X"])[0]]
    state = answers[last.numbered()[1][0]]
    if "y" in last.arguments:
        y = given[-1][places(last.arguments["y"])[0]]
    else:
        y = t.again(answers[-1], 0.5)
        state = t.node(MODEL + ".configure", {"@state": {"@input": 0}, "loss": {"@make": "MSELoss"}, "optimizer": optimizer}, [state], answered=True)
    step = {"@state": {"@input": 0}, "X": {"@input": 1}, "y": {"@input": 2}}
    # (a step answers its loss, then the model as it left it)
    state = t.node(MODEL + ".train_step", step, [state, x, y], answered=True, output=1)
    t.node(MODEL + ".train_step", step, [state, t.again(x), y])
    t.calls.append(FIELDS)
    t.tampered([])
    return lane(STEP + name, TRAINING_NOTE % name, t, False, SOURCE % arm, False)


# ---- the files

def read_listed(path):
    """{(a path, a form): why} of the operations a person has listed (module note)."""
    out = {}
    for number_, line in enumerate(path.read_text().split("\n") if path.is_file() else [], 1):
        if not line.strip() or line.startswith("#"):
            continue
        columns = line.split("\t")
        if len(columns) != 3 or columns[1] not in FORMS or not columns[2].strip() or (columns[0], columns[1]) in out:
            raise SystemExit("gen_residency_tests: %s:%d: a row is a path, a form (%s) and why, a tab between, once" % (
                LISTED, number_, ", ".join(FORMS)))
        out[columns[0], columns[1]] = columns[2]
    return out


def public(lib, path):
    return path not in lib.excluded and path.rsplit(".", 1)[-1] not in lib.excluded


def groups(calls):
    """[(a test's name, its calls)] of the functions of `calls`, in the paths' order: a law's functions together, every other alone."""
    out, laws = [], {}
    for call in calls:
        if call.path.startswith("stats.") and call.path.count(".") == 2:
            laws.setdefault(call.path.rsplit(".", 1)[0], []).append(call)
        else:
            out.append((call.path, [call]))
    for law, held in laws.items():
        out += [("%s-%d" % (law, k // GROUP_MOST + 1), held[k:k + GROUP_MOST]) for k in range(0, len(held), GROUP_MOST)]
    return sorted(out, key=lambda g: g[0].encode())


#: why an operation that a person's test counts has none of these
HAND = "a hand-written verify test counts its copies"
#: of one that makes some in every call that is counted: a policy's record, whose settings the host lays the launches out by
HAND_MOVED = "a hand-written verify test counts the copies that it makes"


def found(lib, operations, listed):
    """[(what makes an operation's tests: a Call, a Fitted or a Chain; else why there is none)], one an operation, in their order. The plain
    cases first; then, for those left, the recipes, which are read for them alone."""
    def first(operation):
        path, make, given = operation
        if (path, "all") in listed:
            return Untested("listed", listed[path, "all"])
        try:
            return make(lib, given)
        except Untested as why:
            return why
    moved = frozenset(lib.brings)
    lib.brings |= {path for path, form in listed if form == "all"}
    out = fork_map.fork_map(first, operations)

    def name(operation):
        return operation[2] if operation[1] is function_call else operation[2]["name"]
    left = [k for k, x in enumerate(out) if isinstance(x, Untested) and x.what in ("no case", "form", "value")]
    lib.read_recipes(name(operations[k]) for k in left)

    def second(k):
        operation, why = operations[k], out[k]
        try:
            if operation[1] is function_call:
                Library.callable(lib, lib.functions[operation[2]])
            elif "gpu" not in operation[2]["devices"]:
                raise Untested("cpu", "its schema names no GPU")
            chain = chained(lib, name(operation), why)
        except Untested as said:
            return said
        chain.counted = counted_by_hand(lib, name(operation)) or (moves(chain) and counted_by_hand(SimpleNamespace(counted=moved), name(operation)))
        return chain
    for k, x in zip(left, fork_map.fork_map(second, left)):
        out[k] = x

    def third(k):
        """Of an operation that has no generated test of zero copies: whether one is written by hand, else what a function moves, where its docs
        state it."""
        operation, why = operations[k], out[k]
        if counted_by_hand(lib, name(operation)):
            return Untested("by hand", HAND)
        if counted_by_hand(SimpleNamespace(counted=moved), name(operation)):
            return Untested("by hand", HAND_MOVED)
        if (operation[0], "counted") in listed:
            return Untested("listed", listed[operation[0], "counted"])
        try:
            return stated_call(lib, operation[2]) if operation[1] is function_call else why
        except Untested:
            return why
    left = [k for k, x in enumerate(out) if isinstance(x, Untested) and x.what in ("no case", "form", "value", "crosses")]
    for k, x in zip(left, fork_map.fork_map(third, left)):
        out[k] = x
    return out


def made(lib, listed):
    """({a domain: [its tests]}, [(a path, what, why)] of the operations without one)."""
    operations = [(path, function_call, path) for path in lib.functions if public(lib, path) and not path[0].isupper()]
    for e in lib.classes.values():
        path = gen_catalog.Source.class_path(e, e.get("py_def") or e["name"])
        if public(lib, path) and not e.get("constructs"):
            operations.append((path, fitted, e))
    operations.sort(key=lambda o: o[0].encode())
    left, functions, others = [], {}, {}
    for (path, _, given), x in zip(operations, found(lib, operations, listed)):
        if isinstance(x, Untested):
            left.append((path, x.what, x.why))
        elif isinstance(x, Call) and x.heads:  # (a plain case that gives a record as numbers: its settings come home, as in a chain)
            chain = recipes.Chain([x], [], "its default-settings case")
            others.setdefault(views.domain(path), []).append((path, given, chain))
        else:
            (functions if isinstance(x, Call) else others).setdefault(views.domain(path), []).append((path, given, x))
    counted_there = {path: {k for k, v in x.arguments.items() if places(v)} for held in functions.values() for path, _, x in held
                     if x.down is not None}
    public_paths = {o[0] for o in operations}
    out, used = {}, {key for key in listed if key[1] in ("all", "counted") and key[0] in public_paths}

    def asked(path, form):
        """Whether a test of this form is written of an operation that can have it (a row of LISTED leaves it out)."""
        if (path, form) in listed:
            used.add((path, form))
        return (path, form) not in listed
    # the arguments that the host reads: of every function that a GPU serves, but one whose call alone brings numbers home (a hand-written test
    # counts them, or a row of LISTED says so: the copies of the argument could not be told from those)
    wanted = {}
    for path, make, _ in operations:
        if make is function_call and path not in lib.brings and "gpu" in lib.functions[path]["devices"]:
            settings = host_settings(lib.functions[path], lib.schema.get(path) or {})
            if settings and asked(path, "setting"):
                wanted[path] = settings
    settings, paths = {}, sorted(wanted, key=str.encode)
    told = lib.read_settings(wanted)
    for path, (chains, lost) in zip(paths, fork_map.fork_map(lambda p: setting_chains(lib, p, told, counted_there.get(p, ())), paths)):
        settings.setdefault(views.domain(path), []).extend((path, key, chain) for key, chain in chains)
        left += [("%s.%s" % (path, key), "setting", why) for key, why in lost]
    for domain in sorted(set(functions) | set(others) | {d for d, held in settings.items() if held}):
        arm, calls, through = arm_of(domain), [x for _, _, x in functions.get(domain, []) if x.down is None], False
        lanes = [forward_lane(name, held, arm) for name, held in groups(calls)]
        lanes += [backward_lane(name, held, arm) for name, held in groups([c for c in calls if c.leaves and asked(c.path, "backward")])]
        for path, given, x in others.get(domain, []):
            if isinstance(x, Fitted):
                lanes.append(fitted_lane(path, x, arm))
                if x.answer is not None and x.answer.leaves and asked(path, "backward"):
                    lanes.append(fitted_lane(path, x, arm, back=True))
                continue
            if x.counted:  # (its own call; a step of training is another test)
                left.append((path, "by hand", HAND))
            elif (moves(x) or not x.nodes[-1].lies()) and (path, "counted") in listed:
                left.append((path, "listed", listed[path, "counted"]))
            else:
                lanes.append(chain_lane(path, x, arm))
                if x.nodes[-1].leaves and not moves(x) and asked(path, "backward"):
                    lanes.append(chain_lane(path, x, arm, back=True))
            step = None if isinstance(given, str) else trained(given, x)
            if step and asked(path, "step"):
                lanes.append(training_lane(path, *step, arm))
            if x.setup and not through and not moves(x) and x.nodes[-1].tensors and asked(path, "library"):
                through = True
                lanes.append(chain_lane(path, x, arm, library=True))
        lanes += [counted_lane(path, x) for path, _, x in functions.get(domain, []) if x.down is not None]
        lanes += [setting_lane(*x) for x in settings.get(domain, [])]
        if lanes:
            out[domain] = lanes
    # (a function that is lent nothing and makes what the next one reads, a policy, a library: its row stands in that one's report)
    beside = chained_in(x for domain in sorted(out) for x in out[domain])
    left = [(path, "chained", "its copies are stated in the test %s" % beside[path]) if what in ("value", "no case", "form") and path in beside
            else (path, what, why) for path, what, why in left]
    left.sort(key=lambda row: row[0].encode())
    idle = sorted(set(listed) - used)
    if idle:
        raise SystemExit("gen_residency_tests: %s: no operation has a test that these rows leave out: %s" % (
            LISTED, ", ".join("%s (%s)" % key for key in idle)))
    return out, left


def chained_in(lanes):
    """{a function that the tests `lanes` call before the one they are of: the first of those tests}. The rows of a test's report are its
    session's function calls, in order, whole."""
    out = {}
    for x in lanes:
        called = [v["text"] for c in x["calls"] if c["method"] == "function" and "on" not in c for v in c["values"] if v["key"] == "function"]
        for path in called[:-1]:
            if path != called[-1]:
                out.setdefault(path, x["lane"])
    return out


def file_text(domain, lanes):
    """A file of verify tests: a line a member of a test, a line a call."""
    def text(value):
        return json.dumps(value, ensure_ascii=False)
    out = ["{\"source\": %s," % text("GENERATED by tools/ops/gen_residency_tests.py from the default-settings cases of `%s`; do not edit. "
                                     "What the tests state and where the cases come from: its module note." % domain), " \"lanes\": ["]
    for k, x in enumerate(lanes):
        out += ["  {\"lane\": %s, \"profile\": %s," % (text(x["lane"]), text(x["profile"]))]
        out += ["   %s: %s," % (text(key), text(x[key])) for key in ("note", "expect", "expect_source")]
        out.append("   \"estimator\": %s, \"construct\": %s, \"fit\": %s," % tuple(map(text, (x["estimator"], x["construct"], x["fit"]))))
        for key in ("make", "skip_fields"):
            if key in x:
                out.append("   \"%s\": %s," % (key, text(x[key])))
        calls = [("   \"calls\": [" if j == 0 else "             ") + text(c) for j, c in enumerate(x["calls"])]
        out.append(",\n".join(calls) + "]}" + ("," if k + 1 < len(lanes) else ""))
    return "\n".join(out) + "\n ]}\n"


def form_of(name):
    """The form of a test by its name (no module of the library has a form's word for its name)."""
    return next((form for form, head in zip(FORMS[1:], (BACKWARD, STEP, LIBRARY, COUNTED, SETTING)) if name.startswith(head)), "all")


def lent(x):
    """Whether a call of the library in test `x` is given a tensor (one that is given numbers alone has no array to bring home)."""
    return any(v.get("key") == "inputs" for c in x["calls"] if c["method"] == "function" and "on" not in c for v in c["values"])


def arm_rows(tests):
    """The rows of ARMS: a domain a row, which names its first test of each form that gives the library a tensor; the row of the tests that
    give it none, whose answers stay; that of the counted tests; and the row of the rules' calls."""
    rows, rule, path, answers, counted = [], *RULE_ARM[1:], [], []
    for domain, lanes in sorted(tests.items()):
        # (`formed`: given numbers and programs alone, and its answer made in host memory: the one copy it states is the answer's)
        first, without = {}, [x for x in lanes if not lent(x) and form_of(x["lane"]) != "counted"]
        alone = [x["lane"] for x in without if "skip_fields" not in x]
        formed = [x["lane"] for x in without if "skip_fields" in x]
        for x in lanes:
            if x["lane"] not in alone and x["lane"] not in formed:
                first.setdefault(form_of(x["lane"]), x["lane"])
        counted += ["core:" + first.pop(form) for form in ("counted", "setting") if form in first] + ["core:" + name for name in formed[:1]]
        answers += ["core:" + name for name in alone[:1]]
        if not first:
            continue
        rows.append("\t".join((arm_of(domain), PATCH, "capi", "gpu", ",".join("core:" + first[form] for form in FORMS if form in first), (
            "Every call of a session brings its first array home (the patch: src/autograd/ops_api.mojo `_function_lend`), those of `%s` among "
            "them: downloads 1 where the tests state 0: REFUSED." % domain))))
    if answers:
        rows.append("\t".join((ANSWER_ARM[0], ANSWER_ARM[1], "capi", "gpu", ",".join(answers), (
            "No function is told that its caller keeps the answer on the device (src/autograd/ops_api.mojo `_function_lend_marked`), so what is made "
            "of numbers alone is answered in host memory and goes up: uploads 1 where the tests, the first of each domain, state 0: WRONG."))))
    if counted:
        rows.append("\t".join((COUNT_ARM[0], COUNT_ARM[1], "capi", "gpu", ",".join(counted), (
            "What a function brings home, by its lending or itself, and what goes up of its answer are not counted (src/autograd/ops_api.mojo "
            "`_function_run`, `_function_lend`, `function_records`): 0 where the tests, the first of each domain, state a copy: WRONG."))))
    held = [x["lane"] for lanes in tests.values() for x in lanes if form_of(x["lane"]) == "backward" and any(
        v.get("text") == path for c in x["calls"] for v in c.get("values") or [])]
    if held:
        rows.append("\t".join((RULE_ARM[0], rule, "capi", "gpu", "core:" + held[0], (
            "The calls that a derivative rule makes bring their first array home, and the caller's own do not (src/autograd/ops_api.mojo "
            "`_function_lend`, where the session records nothing): the caller's row is still 0 and the session's whole count is not: REFUSED."))))
    return rows


def with_rows(text, rows):
    """The arm table's text with `rows` between its two marks, at its end where it has none."""
    block = "\n".join([MARKS[0], *rows, MARKS[1]]) + "\n"
    start, end = text.find(MARKS[0]), text.find(MARKS[1])
    if start < 0 or end < 0:
        return text + ("" if text.endswith("\n") else "\n") + block
    return text[:start] + block + text[end + len(MARKS[1]) + 1:]


def files_of(repo, tests):
    """{a file, relative to `repo`: its text}."""
    out = {"%s/%s%s.json" % (LANES, PREFIX, domain): file_text(domain, lanes) for domain, lanes in tests.items()}
    out[ARMS] = with_rows((repo / ARMS).read_text(encoding="utf-8"), arm_rows(tests))
    return out


def main(argv=None, repo=REPO):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--check", action="store_true", help="compare the files with what would be written; writes nothing")
    what.add_argument("--why", type=Path, metavar="FILE", help="write the operations without a test, and why, into FILE")
    args = ap.parse_args(argv)
    tests, left = made(Library(repo), read_listed(repo / LISTED))
    lanes = [x["lane"] for held in tests.values() for x in held]
    kinds = {form: sum(form_of(name) == form for name in lanes) for form in FORMS}
    why = {}
    for _, word, _ in left:
        why[word] = why.get(word, 0) + 1
    print("gen_residency_tests: %d tests (%d of a backward, %d of steps of training, %d through the library, %d of stated copies, %d of an argument "
          "that the host reads) in %d domains; without a test: %s" % (
              len(lanes), kinds["backward"], kinds["step"], kinds["library"], kinds["counted"], kinds["setting"], len(tests),
              ", ".join("%d %s" % (n, w) for w, n in sorted(why.items())) or "none"))
    if args.why:
        args.why.write_text("".join("\t".join(row) + "\n" for row in [("path", "what", "why")] + left))
        return 0
    files = files_of(repo, tests)
    stale = [p for p in sorted((repo / LANES).glob(PREFIX + "*.json")) if p.relative_to(repo).as_posix() not in files]
    if args.check:
        wrong = ["%s differs" % name for name, text in sorted(files.items())
                 if not (repo / name).is_file() or (repo / name).read_text(encoding="utf-8") != text]
        wrong += ["%s is no longer written" % p.relative_to(repo).as_posix() for p in stale]
        for line in wrong:
            print("RESIDENCY %s" % line)
        return 1 if wrong else 0
    for name, text in files.items():
        (repo / name).write_text(text, encoding="utf-8")
    for p in stale:
        p.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
