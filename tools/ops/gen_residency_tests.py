#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE GENERATED RESIDENCY TESTS: for every operation that has a default-settings case, a verify test that runs it inside a Session on
tensors that lie on the session's device and states that no array crossed between host and device (docs/plans/OPEN_WORK_0.9.2.md "The four
capabilities across EVERY algorithm, measured"; the classes: tools/ops/capability_facts.py RESIDENCY).

    python3 tools/ops/gen_residency_tests.py                 write the tests, a file a domain, and the arms' rows
    python3 tools/ops/gen_residency_tests.py --check         rc 1 with a line "RESIDENCY <file> ..." per file that is not what this writes
    python3 tools/ops/gen_residency_tests.py --why FILE      write FILE, a line per operation without a test: path, what, why (.tsv)

WHAT IS WRITTEN
  src/core/schema/verify_lanes.d/residency_gen_<domain>.json   the tests; no other file of that name is kept
  tools/identity_lanes/coverage_sabotage.tsv                   between the two marks (MARKS), a fault arm a domain: ONE patch (PATCH), so one
                                                               faulted build, that brings the first array of every call home; the row
                                                               names the domain's first test of each form, which must then fail

A TEST states what the session counts (Session.function_report: uploads and downloads, where the bytes move):
  identity.residency.<path>            (a) the call on the case's own arrays as tensors, (b) the same call again, (d) the second time on
                                       tensors that an operation of the session made, its answer read by an operation of the session: every
                                       row 0 and 0, the whole report stated
  identity.residency.backward.<path>   (c) where its rule names an argument that the case gives: the call recorded, the backward of the
                                       answer's sum, then the report. The call's row is stated. The rule's own functions have rows after it
                                       which nothing names beforehand: they are in the digest of the report, and the one reference of that
                                       digest is the CPU library's, which copies nothing: a copy of theirs on a GPU is another digest
  of an estimator: the class made at the case's construction, its fit, and its transform (else its predict) twice, as above
  of stats: the functions of one law, at most GROUP_MOST of them, are one test (a law's functions share an entry; 2,500 operations are laws')
THE NUMBERS an operation answers are judged by its own tests, never here: these state the copies alone. RESIDENCY IS MEANINGFUL ON A GPU
LIBRARY ONLY: on the CPU's every count is 0 by construction, and what the run decides there is that the call is admitted.

WHERE THE CASES COME FROM: the lane "defaults" of src/capi/tests/conformance.cases (tools/ops/conformance_cases.py `default_records`), a case
an operation at its default settings, on a handful of numbers. A float64 array becomes a tensor's float32, a whole number's int32 where the
function reads that. The arrays a function reads where they lie are its schema's "device_read".

WHERE NO TEST IS WRITTEN, `Untested` says why, and --why lists it:
  crosses   an array of the case that a tensor can hold (float32, int32, complex64 as pairs) is not in the schema's "device_read" in that
            dtype: the call brings it home. A FINDING, not a gap of this tool
  value     nothing is lent: the operation takes numbers alone, or whole numbers that size its answer
  form      the case has an argument that a tensor or a number is not (a text, a table, an object, a callable)
  cpu       the operation is not served on a GPU
  no case   the case file has none that is plain (it expects a refusal, or makes an object first)
  listed    tools/ops/residency_tests_listed.tsv: path, form (`all`, `backward`), why. A row whose operation has no such test fails this tool

DETERMINISTIC: the order is the paths' byte order; no date, commit or measured number is written, and what this reads of the verify tests (which
arguments' gradients are read) leaves its own files out. PARALLEL: the cases' lines, then the operations, over the cores (fork_map.py).
RUN IT AFTER gen_function_schema.py (it writes the cases) and run gen_member_schema.py, gen_function_schema.py and gen_verify_table.py again
where it changed a file: the tests are their input. The cases of functions and estimators do not depend on the tests, so once is enough."""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import capability_facts  # noqa: E402
import conformance_cases as CC  # noqa: E402  (the case file's reader)
import fork_map  # noqa: E402
import gen_catalog  # noqa: E402  (the answers of a function, the inputs of a method's rule, the gradients the tests read)
import gen_import_formats  # noqa: E402  (the names kept out of the public docs)
import gen_verify_table  # noqa: E402  (the functions' schema written out; the dtypes' codes)
import rule_readers  # noqa: E402
from adapter_templates import plan, python_template as PT, views  # noqa: E402

LANES = "src/core/schema/verify_lanes.d"
PREFIX = "residency_gen_"
LISTED = "tools/ops/residency_tests_listed.tsv"
ARMS = "tools/identity_lanes/coverage_sabotage.tsv"
#: the lines of ARMS between which this file's rows stand
MARKS = ("# BEGIN residency arms, WRITTEN BY tools/ops/gen_residency_tests.py; do not edit", "# END residency arms")
PATCH = "autograd/sabotage/residency_first_array_home.patch"
#: the most functions of one law in a test: a refusal hides those after it, and a test a function would be 2,500 more
GROUP_MOST = 6
FORMS = ("all", "backward")
WHOLE = {"I32", "I64", "U8", "U32", "I8", "BOOL"}
FIELDS = {"method": "function_report", "values": [{"key": "fields", "kind": "texts", "texts": ["function", "uploads", "downloads"]}],
          "digest": True}


class Untested(Exception):
    """Why an operation has no test: `what`, a word of the module's note, and the words."""

    def __init__(self, what, why):
        super().__init__(why)
        self.what, self.why = what, why


# ---- the cases

def default_cases(text):
    """The records of the lane "defaults" of the case file's text, in its order."""
    lines = [line for line in text.split("\n") if line.startswith("M\t") and "\tklane\tsdefaults\t" in line[:64]]
    return fork_map.fork_map(lambda line: CC._value(line.split("\t"), 1)[0], lines)


def plain(record):
    """Whether a record makes no other object, expects no refusal and writes no file."""
    return (not record["refusal"] and not record["files"] and record["column"] == "any"
            and all(not c["refusal"] and c["op"] in ("function", "method") for c in record["calls"]))


def number(v):
    if isinstance(v, str) or not math.isfinite(v):
        raise Untested("form", "a number that JSON has not (%s)" % v)
    return v


def value_json(key, kind, v):
    """A named value of a case (`v`: its record), or one of a construction, as the JSON a node's arguments hold."""
    if kind == "None":
        return None
    if kind == "int" and not v.get("flags"):
        return int(v["integer"])
    if kind == "bool":
        return bool(v["integer"])
    if kind == "float":
        return float(number(v["number"]))
    if kind == "str" and "{" not in v["text"]:
        return v["text"]
    if kind == "numbers":
        return [number(x) for x in v["tuple"]]
    if kind in ("integers", "texts") and not v.get("shape"):
        return list(v[kind])
    raise Untested("form", "%s is given as a value of the kind %s" % (key, kind))


def construct_json(c):
    """A construction's parameter as JSON."""
    kind, v = c.get("kind"), c.get("value")
    if kind not in ("int", "float", "bool", "str", "None", "numbers", "integers", "texts") or c.get("ref") or c.get("refs"):
        raise Untested("form", "its construction gives %s as %s" % (c["param"], kind or "another object"))
    for x in v if isinstance(v, list) else [v]:
        if isinstance(x, float) or (isinstance(x, str) and kind in ("float", "numbers")):
            number(x)
    return bool(v) if kind == "bool" else v


# ---- a call's tensors

class Tensor:
    """One tensor of a test: its session dtype, extents and elements; `pairs`: complex numbers as (re, im) along a last axis."""

    def __init__(self, dtype, shape, data, pairs=False):
        self.dtype, self.shape, self.data, self.pairs = dtype, list(shape), list(data), pairs


def element(x):
    """A float element as a test writes it: "nan", "inf" and "-inf" are words there."""
    x = float(x)
    return x if math.isfinite(x) else "nan" if x != x else "inf" if x > 0 else "-inf"


def tensor_of(a, reads):
    """The tensor that holds array `a` of a case, in a dtype of `reads` (what is read in device memory)."""
    key, dtype = a["key"], a["dtype"]
    if not a.get("data") or set(a) - {"key", "to", "dtype", "shape", "data", "ref"} or a["ref"] or 0 in a["shape"]:
        raise Untested("form", "%s is no plain array of numbers with an element" % key)
    if dtype == "C64" and "C64" in reads:
        return Tensor("F32", a["shape"] + [2], map(element, a["data"]), True)
    if dtype in WHOLE and "I32" in reads:
        if any(abs(int(x)) >= 1 << 31 for x in a["data"]):
            raise Untested("form", "%s holds a number past int32" % key)
        return Tensor("I32", a["shape"], map(int, a["data"]))
    if dtype in WHOLE | {"F32", "F64"} and "F32" in reads:
        return Tensor("F32", a["shape"], map(element, a["data"]))
    if dtype in ("TEXT", "BF16", "F16", "DATETIME_NS"):
        raise Untested("form", "%s holds %s" % (key, dtype))
    raise Untested("crosses", "%s, given as %s, is read in host memory (device_read: %s)" % (key, dtype, ", ".join(reads) or "none"))


class Call:
    """One call of a test: the node's path, its tensors, and its arguments with {"@input": k} for tensor k of them. `leaves`: the tensors
    whose gradient its rule gives; `reader`: the operation of the session that reads its first answer, None for one that no such
    operation reads (a number the host makes, a text)."""

    def __init__(self, path):
        self.path, self.tensors, self.arguments, self.leaves, self.reader = path, [], {}, [], None

    def lend(self, key, tensors, several):
        first = len(self.tensors)
        self.tensors += tensors
        at = list(range(first, first + len(tensors)))
        mark = {"@input": at if several else at[0]}
        if tensors[0].pairs:
            if several:
                raise Untested("form", "%s is a list of complex arrays" % key)
            mark["@complex"] = True
        self.arguments[key] = mark

    def lend_shards(self, key, tensors, counts):
        """A list of shards, each a list of arrays (the schema's "python_shards"), as a caller writes it: `counts`, the arrays of each
        shard in order, None for one a shard."""
        counts = [1] * len(tensors) if counts is None else counts
        if sum(counts) != len(tensors) or any(t.pairs for t in tensors):
            raise Untested("form", "%s: its shards are not %d real arrays" % (key, len(tensors)))
        at = iter(range(len(self.tensors), len(self.tensors) + len(tensors)))
        self.tensors += tensors
        self.arguments[key] = [[{"@input": next(at)} for _ in range(n)] for n in counts]


def places(value):
    """The tensors that an argument of a node names, by their numbers, in its order: one, a list of them, or shards of them."""
    if isinstance(value, list):
        return [k for v in value for k in places(v)]
    if not isinstance(value, dict) or "@input" not in value:
        return []
    return value["@input"] if isinstance(value["@input"], list) else [value["@input"]]


def reader_of(o):
    """The session's operation that reads output `o` of a call: any real array is scaled, whole numbers with an axis are joined."""
    if o is None or o.get("kind") == "scalar" or o.get("conditional") or o.get("when"):
        return None
    sort = capability_facts.answer_sort(o)
    if sort == "real":
        return "scale"
    return "cat" if sort == "integer" and str(o.get("shape") or "[]")[:2] not in ("[]", "[.") else None


# ---- the functions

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
        #: {a path: the arguments a verify test reads a gradient of}: of the tests that are not this file's own
        self.gradients = {}
        files = sorted(p for p in (self.repo / LANES).glob("*.json") if not p.name.startswith(PREFIX))
        for gradients, _, _ in fork_map.fork_map(gen_catalog.lanes_read, files):
            for path, argument in gradients:
                self.gradients.setdefault(path, set()).add(argument)
        self.records = {}
        for r in default_cases((self.repo / "src/capi/tests/conformance.cases").read_text(encoding="utf-8")):
            last = r["calls"][-1] if r["calls"] else {}
            if last.get("op") == "function" and r["estimator"] is None and len(r["calls"]) == 1:
                self.records.setdefault(last["name"], r)
            elif last.get("op") == "method" and r["estimator"] is not None:
                self.records.setdefault((r["estimator"], last["name"], len(r["calls"])), r)

    def served(self, path, names):
        """The arguments of `path` a gradient passes in: those its rule's words list, and those a hand-written test reads one of."""
        if path not in self.ruled:
            return set()
        words = rule_readers.refusal_words(path)
        if rule_readers.serves_nothing(words):
            return set()
        return set(rule_readers.served_arguments(words, names)) | self.gradients.get(path, set())


def function_call(lib, path):
    """The Call of function `path` at its default-settings case."""
    f, row = lib.functions[path], lib.schema.get(path) or {}
    if "gpu" not in f["devices"]:
        raise Untested("cpu", "its schema names no GPU")
    if f["c_pending"] or not plan.in_session(f) or row.get("process_state"):
        raise Untested("form", "no Session calls it")
    record = lib.records.get(path)
    if record is None or not plain(record):
        raise Untested("no case", "the case file has no plain case of it")
    case, specs, call = record["calls"][0], {a["name"]: a for a in row.get("arrays") or [] if isinstance(a, dict)}, Call(path)
    lists = {a["name"] for a in f["arrays"] if a.get("list")}
    #: {an array list that a caller writes as shards: the value that counts each shard's arrays, which no caller writes}
    shards = {a["name"]: a["python_shards"]["counts"] for a in f["arrays"] if isinstance(a.get("python_shards"), dict)}
    for v in case["values"]:
        if v["key"] == "device":
            raise Untested("form", "its case names a device")
        call.arguments[v["key"]] = value_json(v["key"], v["kind"], v)
    grouped = {}
    for a in case["arrays"]:
        grouped.setdefault(a["key"], []).append(a)
    for key, given in grouped.items():
        name = key if key in specs else key.split(".")[0]
        spec = specs.get(name) or {}
        reads = spec.get("device_read") or []
        if not reads and set(spec.get("dtypes") or ["F32"]) <= WHOLE and key not in lists and given[0].get("data"):
            # (whole numbers that no kernel reads, a grid's counts: numbers of the call, as a caller writes them)
            a = given[0]
            call.arguments[key] = {"@array": [int(x) for x in a["data"]], "@dtype": gen_verify_table.DTYPE_CODES[a["dtype"]],
                                   "@shape": a["shape"]}
            continue
        if key in shards:
            call.lend_shards(key, [tensor_of(a, reads) for a in given], call.arguments.pop(shards[key], None))
            continue
        call.lend(key, [tensor_of(a, reads) for a in given], name in lists and key == name)
    if not call.tensors:
        raise Untested("value", "it is lent no array")
    out = next((o for o in gen_catalog.answers(f) if capability_facts.answer_sort(o) in ("real", "integer")), None)
    call.reader = reader_of(out)
    if call.reader == "scale":  # (a sum of whole numbers has no gradient, nor has one the host made)
        served = lib.served(path, [s["name"] for s in f["signature"]])
        call.leaves = [k for key, mark in call.arguments.items() if key.split(".")[0] in served for k in places(mark)
                       if call.tensors[k].dtype == "F32" and not call.tensors[k].pairs]
    return call


# ---- the estimators

class Fitted:
    """The nodes of an estimator's test: the class made with `settings`, its `fit`, and `answer`, its transform or its predict (None: it has
    neither at its defaults)."""

    def __init__(self, name, settings, fit, answer):
        self.name, self.settings, self.fit, self.answer = name, settings, fit, answer


#: the methods whose answer a test reads, the first that has a case
ANSWERS = ("transform", "predict")


def member_call(name, case):
    """The Call of a method of class `name` in a case; tensor 0 is the object's state, which the test's text names (`state_first`)."""
    call = Call("%s.%s" % (name, case["name"]))
    for a in case["arrays"]:
        if a["key"] in call.arguments:
            raise Untested("form", "%s is a list of arrays" % a["key"])
        call.lend(a["key"], [tensor_of(a, ["F32", "I32"])], False)
    for v in case["values"]:
        call.arguments[v["key"]] = value_json(v["key"], v["kind"], v)
    return call


def fitted(lib, e):
    """The Fitted of class `e` (its plan) at its default-settings case."""
    name = e["name"]
    if "gpu" not in e["devices"]:
        raise Untested("cpu", "its schema names no GPU")
    if not capability_facts.class_capturable(e):
        raise Untested("form", "no Session makes it")
    found = next(((m, lib.records[name, m, 2]) for m in ANSWERS if (name, m, 2) in lib.records), None)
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
    answer, m = member_call(name, record["calls"][1]), next(m for m in e["methods"] if m["name"] == method)
    sorts = capability_facts.method_sorts(m)
    answer.reader = {"real": "scale", "integer": "cat"}.get(sorts[0] if sorts else None)
    path = answer.path
    if (path in lib.ruled and lib.forms.get(path) not in gen_catalog.THROUGH_FIT and gen_catalog.gradient_inputs(m) == ["X"]
            and answer.reader == "scale" and "X" in answer.arguments and answer.tensors[0].dtype == "F32"):
        answer.leaves = [answer.arguments["X"]["@input"]]
    return Fitted(name, settings, fit, answer)


# ---- the text of a test

class Text:
    """The calls of one test, and the rows its report has."""

    def __init__(self):
        self.calls, self.rows, self.count = [], [], 0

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

    def again(self, name):
        """A tensor of the same numbers that an operation of the session made."""
        return self.operation("scale", {"key": "input", "ref": name}, {"key": "factor", "kind": "float", "number": 1.0})

    def node(self, path, arguments, inputs, answered=False):
        """A call of the library as a node of the session; the name of its first answer where it is asked for."""
        call = {"method": "function", "values": [
            {"key": "function", "kind": "str", "text": path}, {"key": "arguments", "kind": "str", "text": json.dumps(arguments)}]
            + [{"key": "inputs", "ref": n} for n in inputs]}
        name = self.name("a") if answered else None
        if answered:
            call["also"] = {name: "field:outputs#0"}
        self.calls.append(call)
        self.rows.append({"function": path, "uploads": 0, "downloads": 0})
        return name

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
        """The test's last call: a tensor of its own read back, which the tamper moves (the first float one; one more where every tensor
        holds whole numbers). `close`: the names whose gradient is read instead."""
        at = next((k for k, c in enumerate(self.calls) if c["method"] == "tensor"), None)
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
    return {"lane": name, "profile": "identity", "note": note,
            "expect": [{"name": "report", "contains": beginning} if begun else {"name": "report", "text": whole}],
            "expect_source": source, "estimator": "Session", "construct": {"record": record}, "fit": False, "calls": text.calls}


NOTE = ("%s at its default-settings case, on tensors of the session: called twice, the second time on tensors that an operation of the "
        "session made and with its answer read by one. No array crosses. A tensor of the test is read back, which the tamper moves.")
SOURCE = ("By definition: an array that a function reads where it lies is lent, and what it answers of a lent array stays there "
          "(src/core/device_lent.mojo). Fault arm %s on a GPU library: the first array of each call comes home, downloads 1 for 0.")
BACK_NOTE = ("The backward through %s at its default-settings case: the sum of the answer in %s. No array crosses, in the call or in the "
             "functions its rule calls, whose rows follow and are in the digest: the CPU library's record, the reference, copies nothing. "
             "The gradient is read back after it.")
BACK_SOURCE = ("By definition, as identity.residency.%s; a rule's own functions are nodes like any other. Fault arm %s on a GPU library: "
               "the first array of each call comes home, downloads 1 for 0.")


def arm_of(domain):
    return "residency-%s" % domain.replace("_", "-")


def forward_lane(name, calls, arm):
    """The test of the functions of `calls`, each called twice."""
    t = Text()
    for call in calls:
        given = [t.tensor(x) for x in call.tensors]
        t.node(call.path, call.arguments, given)
        made = [t.again(n) if x.dtype == "F32" else n for x, n in zip(call.tensors, given)]
        answer = t.node(call.path, call.arguments, made, answered=call.reader is not None)
        t.read(call.reader, answer)
    t.calls.append(FIELDS)
    t.tampered([])
    return lane("identity.residency." + name, NOTE % ", ".join(c.path for c in calls), t, False, SOURCE % arm, False)


def backward_of(t, answers):
    """The backward of the sum of every answer, and the report after it."""
    total = None
    for name in answers:
        one = t.operation("sum", {"key": "input", "ref": name})
        total = one if total is None else t.operation("add", {"key": "input", "ref": total}, {"key": "other", "ref": one})
    t.calls.append({"method": "backward", "values": [{"key": "loss", "ref": total}]})
    t.calls.append(FIELDS)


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
    return lane("identity.residency.backward." + name, BACK_NOTE % (", ".join(c.path for c in calls), leaves_said(calls)), t, True,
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
        return lane("identity.residency.backward." + name, BACK_NOTE % (x.name, leaves_said([x.answer])), t, True,
                    BACK_SOURCE % (name, arm), True)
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


def made(lib, listed):
    """({a domain: [its tests]}, [(a path, what, why)] of the operations without one)."""
    operations = [(path, function_call, (lib, path)) for path in lib.functions if public(lib, path) and not path[0].isupper()]
    for e in lib.classes.values():
        path = gen_catalog.Source.class_path(e, e.get("py_def") or e["name"])
        if public(lib, path) and not e.get("constructs"):
            operations.append((path, fitted, (lib, e)))
    operations.sort(key=lambda o: o[0].encode())

    def one(operation):
        path, make, given = operation
        if (path, "all") in listed:
            return None, ("listed", listed[path, "all"])
        try:
            return make(*given), None
        except Untested as why:
            return None, (why.what, why.why)
    left, functions, classes = [], {}, {}
    for (path, make, _), (x, why) in zip(operations, fork_map.fork_map(one, operations)):
        domain = views.domain(path)
        if x is None:
            left.append((path, *why))
        elif make is function_call:
            functions.setdefault(domain, []).append(x)
        else:
            classes.setdefault(domain, []).append((path, x))
    out, used = {}, {key for key in listed if key[1] == "all" and any(o[0] == key[0] for o in operations)}
    for domain in sorted(set(functions) | set(classes)):
        arm, calls = arm_of(domain), functions.get(domain, [])
        backs = [c for c in calls if c.leaves and (c.path, "backward") not in listed]
        used |= {(c.path, "backward") for c in calls if c.leaves and (c.path, "backward") in listed}
        lanes = [forward_lane(name, held, arm) for name, held in groups(calls)]
        lanes += [backward_lane(name, held, arm) for name, held in groups(backs)]
        for path, x in classes.get(domain, []):
            lanes.append(fitted_lane(path, x, arm))
            if x.answer is not None and x.answer.leaves:
                if (path, "backward") in listed:
                    used.add((path, "backward"))
                else:
                    lanes.append(fitted_lane(path, x, arm, back=True))
        out[domain] = lanes
    idle = sorted(set(listed) - used)
    if idle:
        raise SystemExit("gen_residency_tests: %s: no operation has a test that these rows leave out: %s" % (
            LISTED, ", ".join("%s (%s)" % key for key in idle)))
    return out, left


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
        calls = [("   \"calls\": [" if j == 0 else "             ") + text(c) for j, c in enumerate(x["calls"])]
        out.append(",\n".join(calls) + "]}" + ("," if k + 1 < len(lanes) else ""))
    return "\n".join(out) + "\n ]}\n"


def arm_rows(tests):
    """The rows of ARMS: a domain a row, which names its first test of each form."""
    rows = []
    for domain, lanes in sorted(tests.items()):
        names = [x["lane"] for x in lanes]
        first = [n for n in names if not n.startswith("identity.residency.backward.")][:1]
        first += [n for n in names if n.startswith("identity.residency.backward.")][:1]
        rows.append("\t".join((arm_of(domain), PATCH, "capi", "gpu", ",".join("core:" + n for n in first), (
            "Every call of a session brings its first array home (the patch: src/autograd/ops_api.mojo `_function_lend`), those of `%s` among "
            "them: downloads 1 where the tests state 0: REFUSED." % domain))))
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
    lanes = [x for held in tests.values() for x in held]
    backs = sum(x["lane"].startswith("identity.residency.backward.") for x in lanes)
    why = {}
    for _, word, _ in left:
        why[word] = why.get(word, 0) + 1
    print("gen_residency_tests: %d tests (%d of a backward) in %d domains; without a test: %s" % (
        len(lanes), backs, len(tests), ", ".join("%d %s" % (n, w) for w, n in sorted(why.items())) or "none"))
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
