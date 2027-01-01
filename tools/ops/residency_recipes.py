# SPDX-License-Identifier: Apache-2.0
"""THE CALLS THAT NEED SOMETHING MADE FIRST, for tools/ops/gen_residency_tests.py: a layer in its model, a search over its estimator, an
optimizer bound to its parameters, a solver with the saved program of its function.

A RECIPE is a text of the repository that makes such a call already and that the library admits: the class's case at its default settings
(src/capi/tests, the lane "defaults"), else a hand-written verify test (src/core/schema/verify_lanes.d; the generated ones are none). It is
read into states (what is made, with which settings) and steps (the calls, in order); a call that the test expects to be refused is no step.

A CHAIN (`Builder.chain`) is one of its calls as nodes of a session, with what it needs before it and nothing else:
  an object that no call changed   {"@make": <class>, <settings>} in the arguments that take it
  one that a call changed          its own nodes: made, then each call that changes it (a fit, a layer added, the parameters bound); the
                                   later node names the state the last one answered
  an array a function answered     that function's node, where the later one reads its answer's width on the device: the bits, codes and
                                   float64 records that no tensor of a test holds (`Builder.answered`)
  a program of the caller's        the session calls that make it, save it and the calls they need: on a session of their own, so that no
                                   row of the test's report is theirs
Weights that a test loads (LOADED) are left out: a test of the copies needs no number, and the model's own first weights do."""
import json
import math
import re

import capability_facts
import conformance_cases as CC
import gen_catalog
import gen_member_schema
import gen_verify_table
from residency_calls import (
    NODE, PLAIN, Call, Untested, construct_json, function_answer, host_record, lend_arrays, method_answer, read_on_host, tensor_of, value_json, whole)

SELF = CC.CASE_STATE
SESSION = "Session"
#: a scratch file's path in a test
FILE = re.compile(r"\{verify_dir\}/[\w.\-]+")
#: the methods that give an object numbers it can do without here
LOADED = {"load_state_dict", "set_weights", "pin_weights", "unpin_weights", "eval", "train", "to", "to_device"}
#: the most recipes of an operation that are tried, the shortest first
TRIED = 12
#: a construction's list in a verify test's text: the word of its kind
LISTS = ("integers", "numbers", "texts", "tuple")


class Made:
    """An object that a recipe makes: its class and its settings, each (its name, its value as JSON or a `Ref`)."""

    def __init__(self, cls, settings):
        self.cls, self.settings = cls, settings


class Ref:
    """A setting or a value that is other objects of the recipe: their names, the labels beside them (a Pipeline's steps), whether it is a
    list."""

    def __init__(self, names, labels=(), many=False):
        self.names, self.labels, self.many = list(names), list(labels), many


class Step:
    """One call: its kind (method | function), its name, the state it is made on, its values and arrays, the name of its answer, and its own
    text (`raw`)."""

    def __init__(self, kind, name, on, values, arrays, answer, raw):
        self.kind, self.name, self.on, self.values, self.arrays, self.answer, self.raw = kind, name, on, values, arrays, answer, raw


class Recipe:
    def __init__(self, source):
        self.source, self.states, self.steps = source, {}, []


# ---- a case at the default settings

def case_settings(items):
    """The settings of a construction in a case's normal form, each read when it is asked for: (its name, the function that answers it)."""
    def one(c):
        if c.get("ref"):
            return Ref([c["ref"]])
        if c.get("kind") == "estimators":
            return Ref(c["refs"], c.get("names") or (), True)
        return construct_json(c)
    return [(c["param"], one, c) for c in items]


def of_record(r):
    """The Recipe of a case, None for one that expects a refusal, writes a file, or holds a call of another form."""
    if r["refusal"] or r["files"] or r["column"] != "any" or r["estimator"] == SESSION:
        return None
    out = Recipe("its default-settings case")
    if r["estimator"] is not None:
        out.states[SELF] = Made(r["estimator"], case_settings(r["construct"]))
    for c in r["calls"]:
        if c["refusal"] or c["op"] not in ("make", "method", "function"):
            return None
        if c["op"] == "make":
            out.states[c["as"]] = Made(c["name"], case_settings(c["construct"]))
        else:
            out.steps.append(Step(c["op"], c["name"], c["on"], c["values"], c["arrays"], c["as"], c))
    return out


def class_of_record(r):
    """The class whose method a case's last call is, None for another case."""
    last = r["calls"][-1] if r["calls"] else {}
    if last.get("op") != "method":
        return None
    if last["on"] == SELF:
        return r["estimator"]
    return next((c["name"] for c in r["calls"] if c["op"] == "make" and c["as"] == last["on"]), None)


# ---- a verify test

def lane_value(value):
    """A setting as a verify test writes it: JSON, or a list under the word of its kind."""
    if isinstance(value, dict):
        if len(value) != 1 or next(iter(value)) not in LISTS:
            raise Untested("form", "a setting in a form of the verify tests' own (%s)" % ", ".join(sorted(value)))
        value = next(iter(value.values()))
    try:
        json.dumps(value, allow_nan=False)
    except ValueError as why:
        raise Untested("form", "a number that JSON has not") from why
    return value


def lane_settings(m):
    """The same of a verify test's construction (`construct`, `refs`)."""
    def ref(value):
        def name(k):
            return "#%d" % k if isinstance(k, int) else k
        if isinstance(value, dict):
            return Ref(map(name, value["makes"]), value["names"], True)
        return Ref(map(name, value), (), True) if isinstance(value, list) else Ref([name(value)])
    return ([(k, lane_value, v) for k, v in (m.get("construct") or {}).items()] + [(k, ref, v) for k, v in (m.get("refs") or {}).items()])


def call_settings(c):
    """The same of a call that makes an object: its values and keywords."""
    def one(v):
        if "ref" in v:
            return Ref([v["ref"]])
        if "refs" in v:
            return Ref(v["refs"], v.get("names") or (), True)
        return v["text"] if v.get("kind") == "str" and FILE.fullmatch(v.get("text", "")) else value_json(v["key"], v.get("kind"), v)
    return [(v["key"], one, v) for v in c.get("values") or []] + [(k, lane_value, v) for k, v in (c.get("keywords") or {}).items()]


def lane_array(a):
    """An array of a verify test in a case's normal form; what this does not know stays in it, and `tensor_of` refuses it. A CSR or a CSC matrix
    is a case's sparse parts."""
    for word, layout in (("csr", 1), ("csc", 2)):
        m = a.get(word)
        if isinstance(m, dict) and set(a) <= {"key", "name", "dtype", "index", word, "tamper", "note"} and set(m) == {
                "rows", "cols", "data", "indices", "indptr"}:
            index = a.get("index", "I64")  # (gen_verify_table.py's own default)
            return {"key": a.get("key", a.get("name")), "ref": "", "sparse": {
                "layout": layout, "rows": m["rows"], "cols": m["cols"], "data": {"dtype": a.get("dtype", "F32"), "data": m["data"]},
                "indices": {"dtype": index, "data": m["indices"]}, "indptr": {"dtype": index, "data": m["indptr"]}}}
    data, left = a.get("data", a.get("values")), {"name", "values", "tamper", "note"}
    shape = a.get("shape")
    if isinstance(a.get("rows"), int):  # (the older word for the extents, `cols` 0 a vector: beside "shape" it says nothing more)
        shape, left = [a["rows"]] + ([a["cols"]] if a.get("cols") else []) if shape is None else shape, left | {"rows", "cols"}
    out = {"key": a.get("key", a.get("name")), "to": "block", "dtype": a.get("dtype", "F32"),
           "shape": [len(data or ())] if shape is None else shape, "data": data, "ref": a.get("ref", "")}
    return dict(out, **{k: v for k, v in a.items() if k not in out and k not in left})


def usable(x):
    """Whether a verify test can be a recipe: its objects are made by its own text (no fixture, no file), and it runs where it is asked to."""
    return (not x.get("expect_refusal") and not x.get("files") and (x.get("fit", True) is False or "estimator" not in x)
            and not gen_verify_table._cpu_route_lane(x))


def of_lane(x):
    """The Recipe of a usable verify test."""
    out = Recipe("the verify test %s" % x["lane"])
    for k, m in enumerate(x.get("make") or []):
        plain = isinstance(m, dict) and set(m) <= {"estimator", "construct", "refs", "note"} and m.get("estimator")
        out.states["#%d" % k] = Made(m["estimator"], lane_settings(m)) if plain else None
    if x.get("estimator"):
        out.states[SELF] = Made(x["estimator"], lane_settings(x))

    def step(kind, name, on, c):
        values = [dict(v) for v in c.get("values") or []] + [{"key": k, "json": v} for k, v in (c.get("keywords") or {}).items()]
        arrays = [lane_array(a) for a in c.get("arrays") or [] if not a.get("absent")]
        out.steps.append(Step(kind, name, on, values, arrays, c.get("as"), c))
    if isinstance(x.get("function"), str):
        step("function", x["function"], "", x)
    for c in x.get("calls") or []:
        if not isinstance(c, dict) or c.get("refusal") or c.get("expect_refusal"):
            continue
        if "make" in c:
            out.states[c.get("as")] = None if c.get("fit") else Made(c["make"], call_settings(c))
        elif "function" in c:
            step("function", c["function"], "", c)
        elif "method" in c:
            on = c.get("on", -1)
            step("method", c["method"], on if isinstance(on, str) else SELF if on < 0 else "#%d" % on, c)
    return out


def names_in(x):
    """Every function a verify test calls directly and every class it makes."""
    out = {x.get("function"), x.get("estimator")}
    out |= {m.get("estimator") for m in x.get("make") or [] if isinstance(m, dict)}
    for c in x.get("calls") or []:
        if isinstance(c, dict):
            out |= {c.get("make"), c.get("function")}
    return {n for n in out if isinstance(n, str)} - {SESSION}


def recipes_read(path, wanted):
    """[(a name of `wanted`, how long the test is, the test)] of a file of verify tests, the shortest TRIED a name."""
    held = {}
    for x in json.loads(path.read_text(encoding="utf-8")).get("lanes") or []:
        if isinstance(x, dict) and usable(x):
            names = names_in(x) & wanted
            if names:
                kept = {k: v for k, v in x.items() if k not in ("note", "expect", "expect_source", "old_case")}
                size = len(json.dumps(kept))
                for name in names:
                    held.setdefault(name, []).append((size, x["lane"], kept))
    return [(name, *one) for name, found in held.items() for one in sorted(found, key=lambda f: f[:2])[:TRIED]]


def settings_read(path, wanted):
    """[(a function of `wanted`, the arrays of `wanted[function]` that a call of the test gives it, how long the test is, its name, the
    test)] of a file of verify tests."""
    held = []
    for x in json.loads(path.read_text(encoding="utf-8")).get("lanes") or []:
        if not isinstance(x, dict) or not usable(x):
            continue
        given = {}
        for c in [x] + [c for c in x.get("calls") or [] if isinstance(c, dict) and not c.get("refusal") and not c.get("expect_refusal")]:
            name = c.get("function")
            if isinstance(name, str) and name in wanted:
                keys = {a.get("key", a.get("name")) for a in c.get("arrays") or [] if not a.get("absent")}
                given.setdefault(name, set()).update(keys & set(wanted[name]))
        if any(given.values()):
            kept = {k: v for k, v in x.items() if k not in ("note", "expect", "expect_source", "old_case")}
            held += [(name, sorted(keys), len(json.dumps(kept)), x["lane"], kept) for name, keys in given.items() if keys]
    return held


# ---- a chain

class Chain:
    """The nodes of a call, the last its own, and the session calls that make the programs they name."""

    def __init__(self, nodes, setup, source):
        self.nodes, self.setup, self.source = nodes, setup, source
        self.counted = False  # (whether a hand-written verify test counts its copies: the generator says)

    def uses(self, name):
        """Whether the chain makes or calls an object of class `name`."""
        return any(n.path == name or n.path.startswith(name + ".") or '"@make": "%s"' % name in json.dumps(n.arguments) for n in self.nodes)


def changes(m):
    """Whether a method (its plan) answers its object changed, as the first of what it answers. One that changes it and answers numbers
    before it is not read here."""
    if m["op"] in ("FIT", "PARTIAL_FIT") or m["output_form"] == "self" or any(o.get("kind") == "self" for o in m["outputs"]):
        if len(m["outputs"]) > 1:
            raise Untested("form", "%s answers more than its object" % m["name"])
        return True
    if not gen_member_schema.CHANGES_STATE_NAMES.match(m["name"]):
        return False
    if m["outputs"] or m["output_dtype"]:
        raise Untested("form", "%s changes its object and answers numbers before it" % m["name"])
    return True


class Builder:
    """The chain of one step of a recipe."""

    def __init__(self, lib, recipe, at, home=False):
        """`home`: the last call, a function's, is given as tensors the arrays too that its docs say are read on the host."""
        self.lib, self.recipe, self.at, self.home = lib, recipe, at, home
        self.nodes, self.states, self.files, self.makers = [], {}, [], {}

    def chain(self):
        step = self.recipe.steps[self.at]
        call = self.function(step, home=self.home) if step.kind == "function" else self.method(step, self.method_of(step))
        if not call.tensors and not call.taken:
            # (a solver of one number, given a program and numbers alone: what its docs say is made on the host is in host memory, and goes up
            # once when an operation reads it)
            f = self.lib.functions.get(step.name) or {} if step.kind == "function" else {}
            if (self.home or call.reader is None or "device_answers" in (self.lib.schema.get(step.name) or {})
                    or not capability_facts.stated_host(f.get("doc"))):
                raise Untested("value", "its call is lent no array")
            call.up, call.leaves = True, []
        self.nodes.append(call)
        return Chain(self.nodes, self.programs(), self.recipe.source)

    def add(self, call):
        self.nodes.append(call)
        return len(self.nodes) - 1

    # -- the objects

    def made(self, name):
        made = self.recipe.states.get(name)
        if made is None or made.cls == SESSION:
            raise Untested("form", "it takes what another call answered")
        return made

    def settings(self, made):
        out = {}
        for key, read, given in made.settings:
            value = read(given)
            out[key] = self.objects(value) if isinstance(value, Ref) else self.seen(value)
        if out.get("device") is not None:
            raise Untested("form", "its case names a device")
        return out

    def seen(self, value):
        """A setting; the scratch files it names are the programs of this chain."""
        self.files += FILE.findall(value) if isinstance(value, str) else []
        return value

    def objects(self, ref):
        if not ref.many:
            return self.object(ref.names[0])
        given = [name if name in ("passthrough", "drop") else self.object(name) for name in ref.names]
        return [[label, x] for label, x in zip(ref.labels, given)] if ref.labels else given

    def object(self, name):
        """The object `name` as the argument of a call: made there, or the state its own nodes answer."""
        product = next((s for s in self.recipe.steps[:self.at] if s.answer == name and s.kind == "function"), None) if name not in (
            self.recipe.states) else None
        if product is not None:
            call = self.function(product, True)
            return {"@state": {NODE: self.add(call)}}
        if self.changed(name):
            return {"@state": {NODE: self.state(name)}}
        made = self.made(name)
        return dict({"@make": made.cls}, **self.settings(made))

    def method_of(self, step):
        cls = self.lib.classes.get(self.made(step.on).cls)
        m = next((m for m in cls["methods"] if m["name"] == step.name), None) if cls else None
        if m is None:
            raise Untested("form", "%s is no method the package offers" % step.name)
        return m

    def changed(self, name):
        """The steps before this one that change object `name`, with their methods."""
        out = []
        for step in self.recipe.steps[:self.at]:
            if step.kind == "method" and step.on == name and step.name not in LOADED and self.made(name):
                m = self.method_of(step)
                if changes(m):
                    out.append((step, m))
        return out

    def state(self, name):
        """The node whose first answer is object `name` as the last step before this one left it."""
        if name not in self.states:
            made = self.made(name)
            call = Call(made.cls)
            call.arguments["@new"] = self.settings(made)
            self.states[name] = self.add(call)
            for step, m in self.changed(name):
                self.states[name] = self.add(self.method(step, m))
        return self.states[name]

    # -- the calls

    def values(self, step, call):
        for v in step.values:
            key = v["key"]
            if v.get("ref"):
                call.arguments[key] = self.objects(Ref([v["ref"]]))
            elif v.get("refs"):
                call.arguments[key] = self.objects(Ref(v["refs"], v.get("names") or (), True))
            elif "json" in v:
                call.arguments[key] = lane_value(v["json"])
            elif v.get("from") or set(v) & {"text_of", "saved", "json_dict"}:
                raise Untested("form", "%s is what another call answered" % key)
            elif v.get("kind") == "str" and FILE.fullmatch(v["text"]):
                call.arguments[key] = self.seen(v["text"])
            else:
                call.arguments[key] = value_json(key, v.get("kind"), v)
        if call.arguments.get("device") is not None:
            raise Untested("form", "its case names a device")

    def function(self, step, product=False, home=False):
        """The call of a function; `product`: one whose whole answer is the object that a later call takes; `home`: as `Builder`'s."""
        f = self.lib.functions.get(step.name)
        if f is None or (product and [o.get("kind") for o in f["outputs"]] != ["state"]):
            raise Untested("form", "it takes what another call answered" if f else "%s is no function the package offers" % step.name)
        self.lib.callable(f, product)
        call, row = Call(step.name), self.lib.schema.get(step.name) or {}
        self.values(step, call)
        for a in step.arrays:
            if a.get("ref"):
                listed = any(s["name"] == a["key"] and s.get("list") for s in f["arrays"])
                beside = [b for b in step.arrays if b["key"] == a["key"]]
                if len(beside) > 1 and not (listed and all(b.get("ref") for b in beside)):
                    raise Untested("form", "%s is a list of what another call answered" % a["key"])
                mark = self.answered(call, f, step, a, next((s for s in row.get("arrays") or [] if isinstance(s, dict) and s["name"] == a["key"]), {}))
                if listed:  # (a list of answers, each an input of its own)
                    call.arguments.setdefault(a["key"], []).append(mark)
                else:
                    call.arguments[a["key"]] = mark
                call.taken.append(a["key"])
        call.down = 0 if home else None
        lend_arrays(call, f, row, [a for a in step.arrays if not a.get("ref")], home, home)
        function_answer(self.lib, call, f)
        if (home or call.taken) and not call.lies() and "device_answers" not in row:
            # (nothing is lent where it lies, and no answer is declared to stay on the device: it is in host memory)
            call.up, call.leaves = call.reader is not None, []
        return whole(f, call)

    def answered(self, call, f, taker, a, spec):
        """The mark of array `a` of `call`, of function `f` (the step `taker`; `spec`: the array's row of the schema), which an earlier function
        of the recipe answered: that function is a node of the chain, made once, and its answer is read where it lies, in the width it has (a
        float64, a whole number, a half). One that the docs give to the host comes home from the device, but for a record that its function
        always answers in host memory (residency_calls.py `host_record`), which is read there. A record that was made in host
        memory, of numbers alone, is read there; the test gives it a second time as a tensor (`Call.hosted`), of which only what the
        schema's "head_home" says comes home (none of a fit's first state, infer.svi_init's)."""
        key, steps = a["key"], self.recipe.steps
        at = next((k for k in reversed(range(steps.index(taker))) if (steps[k].answer or "").lstrip("$") == a["ref"].lstrip("$")), None)
        if at is None or steps[at].kind != "function" or set(a) - PLAIN != {"field"}:
            raise Untested("form", "%s is what another call answered, no function" % key)
        step = steps[at]
        made_by = self.lib.functions.get(step.name)
        outputs = made_by["outputs"] if made_by else []
        k = next((k for k, o in enumerate(outputs) if o["name"] == a["field"]), None)
        # (a node's answers are numbered as the function's outputs are where each of those before it is an array of numbers, always there)
        if k is None or any(capability_facts.answer_sort(o) not in ("real", "integer") or o.get("when") or o.get("conditional") or o.get(
                "optional") or o.get("list") for o in outputs[:k + 1]) or outputs[:k + 1] != gen_catalog.answers(made_by)[:k + 1]:
            raise Untested("form", "%s is the output %s of %s, in a form not read here" % (key, a["field"], step.name))
        dtype, reads = outputs[k].get("dtype"), spec.get("device_read") or []
        stated = not reads and read_on_host(key, spec.get("doc"), f.get("doc"))
        if dtype not in reads and not stated:
            raise Untested("crosses", "%s, which %s answers as %s, is read in host memory (device_read: %s)" % (
                key, step.name, dtype, ", ".join(reads) or "none"))
        if step.name in self.lib.brings:
            raise Untested("form", "%s is what %s answered, whose own call brings numbers home" % (key, step.name))
        if at not in self.makers:
            self.makers[at] = self.add(self.function(step))
        node, copies = self.makers[at], spec.get("head_home") or 0
        maker, made_by = self.nodes[node], self.lib.schema.get(step.name) or {}
        held = host_record(made_by, a["field"])
        if held or maker.up or not (maker.lies() or "device_answers" in made_by):
            if not k and "F32" in reads and not held:  # (read there; as a tensor it goes up once, and `copies` of it come home)
                call.hosted[node] = call.hosted.get(node, 0) + copies
            elif not stated:
                raise Untested("crosses", "%s, which %s answers, is formed in host memory" % (key, step.name))
        elif stated:
            call.heads += 1
        else:
            call.fields, call.heads = call.fields + 1, call.heads + copies
        return {NODE: (node, k) if k else node}

    def method(self, step, m):
        state = self.state(step.on)
        call = Call("%s.%s" % (self.made(step.on).cls, step.name))
        call.arguments["@state"] = {NODE: state}
        lists, grouped = {a["name"] for a in m["arrays"] if a["variadic"]}, {}
        for a in step.arrays:
            grouped.setdefault(a["key"], []).append(a)
        for key, given in grouped.items():
            if len(given) > 1 and key not in lists:
                raise Untested("form", "%s is a list of arrays" % key)
            tensors = [tensor_of(a, ["F32", "I32"]) for a in given]
            first = len(call.tensors)
            call.lend(key, tensors, False)
            if key in lists:  # (each an argument of its own in the list, as the binding writes them)
                call.arguments[key] = [{"@input": first + k} for k in range(len(tensors))]
        self.values(step, call)
        method_answer(self.lib, call, m)
        return call

    # -- the programs

    def programs(self):
        """The session calls of the recipe that save the files this chain names, and those they need, in the recipe's order."""
        steps, wanted = self.recipe.steps, set()
        answered = {name: k for k, s in enumerate(steps) for name in (s.raw.get("as"), *(s.raw.get("also") or ())) if name}
        left = [self.saver(path) for path in self.files]
        while left:
            k = left.pop()
            if k in wanted:
                continue
            wanted.add(k)
            step, needs = steps[k], [v["ref"] for v in steps[k].raw.get("values") or [] if "ref" in v]
            if isinstance(step.raw.get("on"), str):
                needs.append(step.raw["on"])
            if step.kind != "method" or any(n not in answered for n in needs) or any("ref" in a for a in step.raw.get("arrays") or []) or any(
                    v.get("key") == "requires_grad" and v.get("integer") for v in step.raw.get("values") or []):
                raise Untested("form", "its program is made in a form not read here")
            if not isinstance(step.raw.get("on"), str) and getattr(self.recipe.states.get(step.on), "cls", None) != SESSION:
                raise Untested("form", "its program is no session's")
            left += [answered[n] for n in needs]
            left += [self.saver(path) for v in step.raw.get("values") or [] for path in FILE.findall(v.get("text") or "") if step.name != "save"]
        return [steps[k].raw for k in sorted(wanted)]

    def saver(self, path):
        for k, step in enumerate(self.recipe.steps):
            if step.kind == "method" and step.name == "save" and any(v.get("text") == path for v in step.raw.get("values") or []):
                return k
        raise Untested("form", "no call of the test saves its program")


def named_apart(text, slug):
    """A text with its scratch files under a test's own names: two tests that run at once write two files."""
    return text.replace("{verify_dir}/", "{verify_dir}/%s-" % slug)


def setup_calls(chain, slug):
    """The calls of the chain's programs on the test's second session, every name apart from the test's own."""
    def name(n):
        return "$m_" + n.lstrip("$")

    def value(v):
        v = dict(v)
        if "ref" in v:
            v["ref"] = name(v["ref"])
        if isinstance(v.get("text"), str):
            v["text"] = named_apart(v["text"], slug)
        return v
    out = []
    for raw in chain.setup:
        call = {"on": name(raw["on"]) if isinstance(raw.get("on"), str) else 0, "method": raw["method"]}
        if raw.get("arrays"):
            call["arrays"] = [{k: v for k, v in a.items() if k != "tamper"} for a in raw["arrays"]]
        if raw.get("values"):
            call["values"] = [value(v) for v in raw["values"]]
        if raw.get("as"):
            call["as"] = name(raw["as"])
        if raw.get("also"):
            call["also"] = {name(n): field for n, field in raw["also"].items()}
        out.append(call)
    return out


#: x log(e), which is x, and whose derivative in x is 1: what a program answers is the same when it answers it through the library
THROUGH = ("special.xlogy", [{"@input": 0}, math.e])


def through_the_library(calls):
    """The calls of `setup_calls` with a call of a function of the library (THROUGH) before each program's one answer, in the program."""
    out = []
    for c in calls:
        answers = [v for v in c.get("values", ()) if v["key"] == "outputs"] if c["method"] == "capture" else []
        if len(answers) == 1:
            answer, name = answers[0]["ref"], answers[0]["ref"] + "_through"
            out.append({"on": c["on"], "method": "function", "values": [
                {"key": "function", "kind": "str", "text": THROUGH[0]}, {"key": "positional", "kind": "str", "text": json.dumps(THROUGH[1])},
                {"key": "inputs", "ref": answer}], "also": {name: "field:outputs#0"}})
            c = dict(c, values=[dict(v, ref=name) if v["key"] == "outputs" else v for v in c["values"]])
        out.append(c)
    return out


def setting_chain(lib, recipe, name, key):
    """The Chain of the last call of function `name` in `recipe` that is given `key`, an array its docs say is read on the host, every such array
    a tensor that comes home (`Call.down`, `Call.home`)."""
    said = Untested("form", "%s gives it no %s" % (recipe.source, key))
    for k in reversed(range(len(recipe.steps))):
        step = recipe.steps[k]
        if step.kind != "function" or step.name != name or all(a["key"] != key for a in step.arrays):
            continue
        try:
            chain = Builder(lib, recipe, k, True).chain()
        except Untested as why:
            said = why
            continue
        if key in chain.nodes[-1].home:
            return chain
        said = Untested("form", "%s holds a number that float32 has not" % key)
    raise said


def chain_of(lib, recipe, name, wanted=()):
    """The Chain of the last call of `recipe` that is lent an array and uses `name` (a function's path or a class); of `wanted`, the methods
    asked for first, in that order."""
    order = sorted(range(len(recipe.steps)), key=lambda k: (wanted.index(recipe.steps[k].name) if recipe.steps[k].name in wanted else len(wanted), -k))
    said = Untested("form", "%s lends it no array" % recipe.source)
    for k in order:
        step = recipe.steps[k]
        if step.kind == "function" and name in lib.functions and step.name != name:
            continue
        if step.kind == "method" and (name in lib.functions or getattr(recipe.states.get(step.on), "cls", SESSION) == SESSION):
            continue
        try:
            chain = Builder(lib, recipe, k).chain()
        except Untested as why:
            said = why if why.what == "crosses" or said.what != "crosses" else said
            continue
        if chain.uses(name):
            return chain
    raise said
