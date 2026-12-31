# SPDX-License-Identifier: Apache-2.0
"""ONE CALL OF A GENERATED RESIDENCY TEST: its tensors and its arguments, from the arrays and values of a conformance case or of a verify
test (tools/ops/gen_residency_tests.py writes the tests; tools/ops/residency_recipes.py finds the calls that need objects before them)."""
import math

import capability_facts
import gen_catalog
import gen_verify_table

WHOLE = {"I32", "I64", "U8", "U32", "I8", "BOOL"}


class Untested(Exception):
    """Why an operation has no test: `what`, a word of gen_residency_tests.py's note, and the words."""

    def __init__(self, what, why):
        super().__init__(why)
        self.what, self.why = what, why

    def __reduce__(self):  # (a worker of fork_map.py hands it back)
        return Untested, (self.what, self.why)


# ---- the values

def number(v):
    if isinstance(v, str) or not math.isfinite(v):
        raise Untested("form", "a number that JSON has not (%s)" % v)
    return v


def laid_out(flat, shape):
    """The elements `flat` as lists in lists, row by row."""
    if len(shape) < 2:
        return list(flat)
    step = math.prod(shape[1:])
    return [laid_out(flat[k * step:(k + 1) * step], shape[1:]) for k in range(shape[0])]


def tree_json(nodes):
    """A nested value from its nodes in pre-order (conformance_cases.py `_tree`): a search's grid, a table of settings."""
    left = iter(nodes)

    def one():
        n = next(left)
        kind = n["kind"]
        if kind == "dict":
            out = {}
            for _ in range(n["count"]):
                key = one()
                if not isinstance(key, str):
                    raise Untested("form", "a mapping whose keys are no text")
                out[key] = one()
            return out
        if kind in ("list", "tuple"):
            return [one() for _ in range(n["count"])]
        if kind == "None":
            return None
        if kind in ("int", "bool"):
            return (int if kind == "int" else bool)(n["integer"])
        if kind == "float":
            return float(number(n["number"]))
        if kind == "str":
            return n["text"]
        raise Untested("form", "a nested value holds %s" % kind)
    return one()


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
    if kind == "array":
        flat, cols = [number(x) for x in v["tuple"]], v.get("cols") or 0
        return laid_out(flat, v.get("shape") or ([len(flat) // cols, cols] if cols else [len(flat)]))
    if kind == "tree" and v.get("nodes"):
        return tree_json(v["nodes"])
    raise Untested("form", "%s is given as a value of the kind %s" % (key, kind))


def construct_json(c):
    """A construction's parameter as JSON."""
    kind, v = c.get("kind"), c.get("value")
    if kind == "tree":
        return tree_json(c["nodes"])
    if kind not in ("int", "float", "bool", "str", "None", "numbers", "integers", "texts", "array") or c.get("ref") or c.get("refs"):
        raise Untested("form", "its construction gives %s as %s" % (c["param"], kind or "another object"))
    if kind == "str" and "{" in v:
        raise Untested("form", "its construction gives %s as a file's path" % c["param"])
    left = [v]
    while left:
        x = left.pop()
        if isinstance(x, list):
            left += x
        elif isinstance(x, float) or (isinstance(x, str) and kind in ("float", "numbers", "array")):
            number(x)
    return bool(v) if kind == "bool" else v


# ---- the tensors

class Tensor:
    """One tensor of a test: its session dtype, extents and elements; `pairs`: complex numbers as (re, im) along a last axis."""

    def __init__(self, dtype, shape, data, pairs=False):
        self.dtype, self.shape, self.data, self.pairs = dtype, list(shape), list(data), pairs


def element(x):
    """A float element as a test writes it: "nan", "inf" and "-inf" are words there."""
    x = float(x)
    return x if math.isfinite(x) else "nan" if x != x else "inf" if x > 0 else "-inf"


def filled(a):
    """Array `a` of a case with its fill rule's elements written out: the ramp alone, which is what a default case is filled by."""
    fill, count = a.get("fill"), math.prod(a["shape"])
    if not fill or fill["rule"] != "linspace" or count > 4096:
        return a
    step = (fill["stop"] - fill["start"]) / max(count - 1, 1)
    return dict({k: v for k, v in a.items() if k != "fill"}, data=[round(fill["start"] + step * k, 6) for k in range(count)])


def tensor_of(a, reads):
    """The tensor that holds array `a` of a case, in a dtype of `reads` (what is read in device memory)."""
    a = filled(a)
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
        if any(isinstance(x, (int, float)) and x == x and abs(x) not in (float("inf"),) and abs(x) > 3.4028234663852886e38 for x in a["data"]):
            raise Untested("form", "%s holds a number past float32" % key)
        return Tensor("F32", a["shape"], map(element, a["data"]))
    if dtype in ("TEXT", "BF16", "F16", "DATETIME_NS"):
        raise Untested("form", "%s holds %s" % (key, dtype))
    raise Untested("crosses", "%s, given as %s, is read in host memory (device_read: %s)" % (key, dtype, ", ".join(reads) or "none"))


# ---- the call

#: the mark, inside a chain alone, of the state that an earlier node of it answered: {"@node": which}
NODE = "@node"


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

    def numbered(self):
        """(its arguments with every NODE mark an input after its tensors, the nodes those inputs are, in order)."""
        nodes = []

        def one(v):
            if isinstance(v, list):
                return [one(x) for x in v]
            if not isinstance(v, dict):
                return v
            if set(v) != {NODE}:
                return {k: one(x) for k, x in v.items()}
            if v[NODE] not in nodes:
                nodes.append(v[NODE])
            return {"@input": len(self.tensors) + nodes.index(v[NODE])}
        return one(self.arguments), nodes


def places(value):
    """The tensors that an argument of a node names, by their numbers, in its order: one, a list of them, or shards of them."""
    if isinstance(value, list):
        return [k for v in value for k in places(v)]
    if not isinstance(value, dict) or "@input" not in value:
        return []
    return value["@input"] if isinstance(value["@input"], list) else [value["@input"]]


def leaves_in(call, names):
    """The tensors of `call` that a gradient is taken in: the real ones of the arguments `names`."""
    return [k for key, mark in call.arguments.items() if key in names or key.split(".")[0] in names for k in places(mark)
            if call.tensors[k].dtype == "F32" and not call.tensors[k].pairs]


def reader_of(o):
    """The session's operation that reads output `o` of a call: any real array is scaled, whole numbers with an axis are joined."""
    if o is None or o.get("kind") == "scalar" or o.get("conditional") or o.get("when"):
        return None
    sort = capability_facts.answer_sort(o)
    if sort == "real":
        return "scale"
    return "cat" if sort == "integer" and str(o.get("shape") or "[]")[:2] not in ("[]", "[.") else None


def lend_arrays(call, f, row, arrays):
    """The arrays of a call of function `f` (its plan; `row`: its schema) into `call`, whose values are in its arguments already."""
    specs = {a["name"]: a for a in row.get("arrays") or [] if isinstance(a, dict)}
    lists = {a["name"] for a in f["arrays"] if a.get("list")}
    #: {an array list that a caller writes as shards: the value that counts each shard's arrays, which no caller writes}
    shards = {a["name"]: a["python_shards"]["counts"] for a in f["arrays"] if isinstance(a.get("python_shards"), dict)}
    grouped = {}
    for a in arrays:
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


def lend_values(call, row):
    """The numbers of a function's call that it reads in device memory (the schema's "device_value" of a param), each given as a tensor."""
    for p in row.get("params") or []:
        v = call.arguments.get(p["name"]) if isinstance(p, dict) and "device_value" in p else None
        several = isinstance(v, list) and v and "count" in p["device_value"]
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (v if several else [v])):
            continue
        call.tensors.append(Tensor("F32", [len(v)] if several else [], map(element, v if several else [v])))
        call.arguments[p["name"]] = {"@value": len(call.tensors) - 1}


def lend_defaults(call, row):
    """The optional arrays of a function that its default case leaves out and it reads in device memory, each a tensor of the one number that
    stands for it (a law's loc 0 and scale 1): for a call that is lent nothing else."""
    for a in row.get("arrays") or []:
        if not isinstance(a, dict) or not a.get("optional") or a.get("host_read") or "F32" not in (a.get("device_read") or ()) or (
                a["name"] in call.arguments):
            continue
        try:
            stands = float(a.get("default_python"))
        except (TypeError, ValueError):
            continue
        call.lend(a["name"], [Tensor("F32", [1], [element(stands)])], False)


def function_answer(lib, call, f):
    """What reads the answer of the call of function `f`, and the tensors its rule gives a gradient in, into `call`."""
    out = next((o for o in gen_catalog.answers(f) if capability_facts.answer_sort(o) in ("real", "integer")), None)
    # (an answer that the doc says is formed on the host goes up at its first reading: the test reads none)
    call.reader = None if "formed on the host" in (f.get("doc") or "") else reader_of(out)
    if call.reader == "scale":  # (a sum of whole numbers has no gradient, nor has one the host made)
        call.leaves = leaves_in(call, lib.served(call.path, [s["name"] for s in f["signature"]]))


def method_answer(lib, call, m):
    """The same of a method `m` (its plan): a rule through the fit alone gives none in what the method takes."""
    first = m["outputs"][0] if m["outputs"] else {"dtype": m["output_dtype"], "positions": m["output_positions"], "shape": m["output_shape"],
                                                  "kind": "scalar" if m["output_form"] in ("scalar", "self") else "data"}
    call.reader = reader_of(dict(first, shape=first.get("shape") or "[n]"))  # (one whose extents are not stated has the rows of X)
    if call.reader == "scale" and call.path in lib.ruled and lib.forms.get(call.path) not in gen_catalog.THROUGH_FIT:
        call.leaves = leaves_in(call, set(gen_catalog.gradient_inputs(m)))
