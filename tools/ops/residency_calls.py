# SPDX-License-Identifier: Apache-2.0
"""ONE CALL OF A GENERATED RESIDENCY TEST: its tensors and its arguments, from the arrays and values of a conformance case or of a verify
test (tools/ops/gen_residency_tests.py writes the tests; tools/ops/residency_recipes.py finds the calls that need objects before them)."""
import math
import re
import struct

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
    """A number of a call's arguments; an infinity is one (an eps of no bound; "inf" in a verify test's text), which the library reads as
    Python's json writes it (src/core/native_json_value.mojo)."""
    if v in ("inf", "-inf"):
        return float(v)
    if isinstance(v, str) or v != v:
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
    if kind in ("None", "none"):  # (a verify test writes either)
        return None
    if kind == "dict" and isinstance(v.get("dict"), dict) and all(isinstance(x, (int, float)) or x in ("inf", "-inf") for x in v["dict"].values()):
        return {name: x if isinstance(x, bool) else number(x) for name, x in v["dict"].items()}  # (a solver's options)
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
    if kind in ("integers", "texts"):
        return laid_out(v[kind], v.get("shape") or [len(v[kind])])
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
        elif isinstance(x, str) and kind in ("float", "numbers", "array"):  # (the settings are answered as they are written)
            raise Untested("form", "a number that JSON has not (%s)" % x)
        elif isinstance(x, float):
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
    """Array `a` of a case with its fill rule's elements written out: the ramp, and the random numbers in [lo, hi) ("lcg"). In their place
    stand as many numbers of that range that all differ: a test of the copies needs no number of the case's."""
    fill, count = a.get("fill"), math.prod(a["shape"])
    if not fill or fill["rule"] not in ("linspace", "lcg") or count > 4096:
        return a
    if fill["rule"] == "lcg":
        data = [round(fill["lo"] + (fill["hi"] - fill["lo"]) * (((k + fill["seed"]) * 0.6180339887) % 1.0), 6) for k in range(count)]
    else:
        step = (fill["stop"] - fill["start"]) / max(count - 1, 1)
        data = [round(fill["start"] + step * k, 6) for k in range(count)]
    return dict({k: v for k, v in a.items() if k != "fill"}, data=data)


#: the keys of an array that is numbers and extents alone
PLAIN = {"key", "to", "dtype", "shape", "data", "ref"}


def tensor_of(a, reads):
    """The tensor that holds array `a` of a case, in a dtype of `reads` (what is read in device memory)."""
    a = filled(a)
    key, dtype = a["key"], a["dtype"]
    if not a.get("data") or set(a) - PLAIN or a["ref"] or 0 in a["shape"]:
        raise Untested("form", "%s is no plain array of numbers with an element" % key)
    if dtype in ("C64", "C128") and "C64" in reads:  # (a complex128 array as the complex64 a session holds, as a float64 one is its float32)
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


def written(a):
    """Array `a` of a case as numbers of the call, in its own dtype and extents, as a caller's own array is written in a node's arguments
    (src/autograd/function_args.mojo); a vector of texts as texts. An array of no element is one too: no kernel reads it. A complex element
    is its two numbers there as it is in a case; a float16 one, a number in a case, is its 16 bits there, and a bfloat16 one is them in
    both."""
    a = filled(a)
    key, dtype, data = a["key"], a["dtype"], a.get("data")
    if data is None or set(a) - PLAIN or a["ref"] or (not data and 0 not in a["shape"]):
        raise Untested("form", "%s is no plain array of numbers" % key)
    if dtype == "TEXT":
        if len(a["shape"]) != 1 or not all(isinstance(x, str) for x in data):
            raise Untested("form", "%s is no line of texts" % key)
        return {"@text": list(data)}
    if dtype not in WHOLE | {"F32", "F64", "C64", "C128", "BF16", "F16"}:
        raise Untested("form", "%s holds %s" % (key, dtype))
    if dtype == "F16":
        data = [struct.unpack("<H", struct.pack("<e", float(x)))[0] for x in data]
    return {"@array": [int(x) if dtype in WHOLE | {"BF16", "F16"} else float(number(x)) for x in data], "@dtype": gen_verify_table.DTYPE_CODES[dtype],
            "@shape": a["shape"]}


#: how a doc states that an array is read in host memory
READ_ON_HOST = re.compile(r"\bon the host\b|\b(?:in|to) host memory\b")
#: of an array whose name is an article (A, a), what follows the name where it is one
NOT_ARTICLE = r"(?:'s\b| is\b| and [A-Z]\b|,)"


def read_on_host(name, doc, whole):
    """Whether the docs state that array `name` is read in host memory: its own row's doc, or a sentence of the function's (`whole`) that names
    it, or that speaks of them all ("The arrays are read on the host")."""
    if READ_ON_HOST.search(doc or ""):
        return True
    named = re.compile(r"(?<![\w.'])%s%s" % (re.escape(name), NOT_ARTICLE if name in ("A", "a") else r"(?!\w)"))
    return any(READ_ON_HOST.search(s) and (named.search(s) or s.startswith("The arrays are read on the host"))
               for s in re.split(r"(?<=[.;]) ", whole or ""))


# ---- the call

#: the mark, inside a chain alone, of what an earlier node of it answered: {"@node": which}, its first answer (a state, or an array), or
#: {"@node": (which, k)}, its answer number k
NODE = "@node"


class Call:
    """One call of a test: the node's path, its tensors, and its arguments with {"@input": k} for tensor k of them. `leaves`: the tensors
    whose gradient its rule gives; `reader`: the operation of the session that reads its first answer, None for one that no such
    operation reads (a number the host makes, a text). `stated`: the arrays given as numbers of the call because the docs say that the host
    reads them. `up`: whether its answer lies in host memory and goes up when it is read. `down`, of a call whose docs give its tensors to
    the host too (`counted_call`, residency_recipes.py `setting_chain`): those that come home; None for every other. `home`: the names of
    the arguments they are. `taken`: the arrays that an earlier function of its chain answered (residency_recipes.py
    `Builder.answered`), `fields` of them read where they lie on the device. `heads`: the copies of the settings of the records it is given
    there (the schema's "head_home"). `hosted`: {the node that made a record in host memory: the copies a call makes of one on the device}."""

    def __init__(self, path):
        self.path, self.tensors, self.arguments, self.leaves, self.reader = path, [], {}, [], None
        self.stated, self.down, self.up, self.taken, self.home = [], None, False, [], []
        self.fields, self.heads, self.hosted, self.formed = 0, 0, {}, False  # (formed: the docs say that its answer is made on the host)

    def lies(self):
        """Whether an array it is given lies on the device and is read there: what it answers then stays there."""
        return len(self.tensors) - (self.down or 0) + self.fields > 0

    def moves(self):
        """Whether a copy is stated of it that is no answer's."""
        return bool(self.down or self.heads or self.hosted)

    def lend(self, key, tensors, several):
        first = len(self.tensors)
        self.tensors += tensors
        at = list(range(first, first + len(tensors)))
        mark = {"@input": at if several else at[0]}
        if any(t.pairs for t in tensors):
            # (of a list, each array under a mark of its own: the list's one mark says nothing of its items)
            mark = [dict({"@input": k}, **({"@complex": True} if t.pairs else {})) for k, t in zip(at, tensors)]
            mark = mark if several else mark[0]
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

    def lend_sparse(self, key, s, reads, stated=False):
        """A sparse matrix (`s`: a case's parts): its values a tensor, and so its two index arrays where the function reads whole numbers on the
        device; where it does not, those are the host's, numbers of the call (src/autograd/ops_api.mojo `_function_lend_form`). One that the
        function reads on the host alone, as its docs say (`stated`), is numbers of the call, every part."""
        if s["layout"] not in (1, 2) or not s["data"]["data"] or s["data"]["dtype"] not in ("F32", "F64"):
            raise Untested("form", "%s is a sparse matrix in a form not read here" % key)
        if stated and not reads:
            self.arguments[key] = dict({"@sparse": ("csr", "csc")[s["layout"] - 1]}, **{
                name: written(dict(s[name], key=key + "." + name, shape=[len(s[name]["data"])], ref="")) for name in ("data", "indices", "indptr")},
                shape=[s["rows"], s["cols"]])
            self.stated.append(key)
            return
        if "F32" not in reads:
            raise Untested("crosses", "%s, a sparse matrix, is read in host memory (device_read: %s)" % (key, ", ".join(reads) or "none"))
        mark = {"@sparse": ("csr", "csc")[s["layout"] - 1]}
        for name in ("data", "indices", "indptr"):
            part = dict(s[name], key=key + "." + name, shape=[len(s[name]["data"])], ref="")
            if name == "data" or "I32" in reads:
                mark[name] = {"@input": len(self.tensors)}
                self.tensors.append(tensor_of(part, reads))
            else:
                mark[name] = written(part)
        if "I32" not in reads:
            self.stated.append("the index arrays of %s" % key)
        self.arguments[key] = dict(mark, shape=[s["rows"], s["cols"]])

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


def float32_holds(a):
    """Whether float32 holds every number of array `a` as it is, an infinity (a bound of no side) among them: the library then reads the
    caller's numbers in the tensor that stands for them."""
    def holds(x):
        if isinstance(x, str) or (isinstance(x, float) and math.isinf(x)):
            return str(x) in ("inf", "-inf")
        return abs(x) < 3.4e38 and struct.unpack("<f", struct.pack("<f", x))[0] == x
    return all(map(holds, a["data"]))


def float32_takes(a, spec):
    """Whether the float32 numbers nearest to those of array `a` can stand for them in a count of copies: its schema row `spec` says that the
    entry takes float32 there (its "dtypes", or its "cast_from"), and every number is a real one of float32's range, an infinity among them.
    What the call then answers is no test's business here (gen_residency_tests.py's note: the numbers are judged by the operation's own)."""
    def near(x):
        if isinstance(x, str) or (isinstance(x, float) and not math.isfinite(x)):
            return str(x) in ("inf", "-inf")
        return abs(x) < 3.4e38
    return a["dtype"] in ("F32", "F64") and "F32" in (spec.get("dtypes") or []) + (spec.get("cast_from") or []) and all(map(near, a["data"]))


def left_out(f, arguments):
    """The arguments that function `f` (its plan) requires and a call's `arguments` do not name, by the rule that check_verify_test_words.py
    refuses a node by; none of a function that takes any name."""
    if f.get("named") is True or any(f.get(w) for w in ("python_kwargs_to", "python_var_kwargs", "arrays_named", "python_ragged")) or any(
            p.get("python_var_kwargs") for p in f.get("params") or []):
        return []
    needed = [a["name"] for a in f.get("arrays") or [] if a.get("optional") is False and not a.get("inplace") and a.get("min_items") != 0]
    needed += [p["name"] for p in f.get("params") or [] if p.get("required") and p.get("adapter_filled") is None]
    return [n for n in needed if n not in arguments and not any(k.startswith(n + ".") for k in arguments)]


def whole(f, call):
    """`call` of function `f`, refused where it leaves out an argument that the function requires: what gave it (a case, a verify test) makes
    its call in a form that is not read here (a fitted estimator under the test's "verify"), and a half of it is no test."""
    lost = left_out(f, call.arguments)
    if lost:
        raise Untested("form", "its call is read without %s, which it requires" % ", ".join(lost))
    return call


def host_settings(f, row):
    """The arrays of function `f` (its plan; `row`: its schema) that its docs say are read on the host and that a float tensor can stand for,
    by name, in the schema's order."""
    return [a["name"] for a in row.get("arrays") or [] if isinstance(a, dict) and not a.get("device_read") and not a.get("device_write")
            and {"F32", "F64"} & set(a.get("dtypes") or ["F32"]) and read_on_host(a["name"], a.get("doc"), f.get("doc"))]


def lend_arrays(call, f, row, arrays, home=False, loose=False):
    """The arrays of a call of function `f` (its plan; `row`: its schema) into `call`, whose values are in its arguments already. An array that
    the docs say is read on the host is a number of the call, as a caller writes it; with `home` a tensor all the same, which comes home
    at each call (`call.down`; its name: `call.home`). One that no float32 tensor stands for is then refused, or, with `loose`, a number of
    the call as without `home`."""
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
        if "sparse" in given[0]:
            call.lend_sparse(key, given[0]["sparse"], reads, read_on_host(name, spec.get("doc"), f.get("doc")))
            continue
        if spec.get("inplace") and spec.get("device_write"):
            # (an array that the function writes where it lies: torch.nn.init's tensor)
            call.lend(key, [tensor_of(given[0], ["F32"])], False)
            call.arguments[key]["@inplace"] = True
            continue
        single = key not in lists and len(given) == 1
        if single and (given[0]["dtype"] == "TEXT" or (0 in given[0]["shape"] and not given[0]["ref"])):
            call.arguments[key] = written(given[0])
            continue
        if single and not {"I32", "F32"} & set(reads) and set(spec.get("dtypes") or ["F32"]) <= WHOLE and given[0].get("data"):
            # (whole numbers that no kernel reads, a grid's counts, or that one reads in a width that no tensor of a session has, the int64
            # simplices of a triangulation: numbers of the call, as a caller writes them)
            call.arguments[key] = written(given[0])
            continue
        if not reads and key not in shards and read_on_host(name, spec.get("doc"), f.get("doc")):
            several = key in lists
            numbers = [filled(a) for a in given] if home else []
            stands = home and all(a.get("data") and (float32_holds(a) or float32_takes(a, spec)) for a in numbers)
            if home and not stands and not loose:
                raise Untested("form", "%s holds a number that float32 has not" % key)
            if stands:
                call.lend(key, [tensor_of(a, ["F32"]) for a in numbers], several)
                call.down += len(numbers)
                call.home.append(name)
            else:
                call.arguments[key] = [written(a) for a in given] if several else written(given[0])
                call.stated.append(key)
            continue
        if key in shards:
            call.lend_shards(key, [tensor_of(a, reads) for a in given], call.arguments.pop(shards[key], None))
            continue
        call.lend(key, [tensor_of(a, reads) for a in given], name in lists and key == name)
        call.heads += spec.get("head_home") or 0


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


def host_record(row, name):
    """Whether output `name` of a function (`row`: its schema) is a record that it always answers in host memory (the schema's "host_record"):
    nothing of it comes home for a later function that reads it there."""
    return any(isinstance(o, dict) and o.get("name") == name and o.get("host_record") is True for o in row.get("outputs") or [])


def as_answered(o, expect):
    """Output `o` as a case says that it is answered: its dtype and how many axes it has, where the schema leaves them to the entry ("entry",
    "[...]") and the case's own expectation states both; else `o` itself."""
    said = next((x for x in expect if x["of"] == o["name"] and x.get("dtype") and x.get("shape") is not None), None)
    if said is None:
        return o
    return dict(o, dtype=said["dtype"] if o.get("dtype") in (None, "entry") else o["dtype"],
                shape="[%s]" % ",".join("n" for _ in said["shape"]) if str(o.get("shape") or "[...]") == "[...]" else o["shape"])


def first_answered(f, expect):
    """The first output of function `f` that holds numbers and that a case answers, by what the case expects (`expect`: an output that a
    setting leaves out is "absent" there); None for none."""
    said = {x["of"]: not x.get("absent") for x in expect}
    out = next((o for o in (as_answered(o, expect) for o in gen_catalog.answers(f)) if capability_facts.answer_sort(o) in ("real", "integer")
                and said.get(o["name"], not (o.get("when") or o.get("conditional")))), None)
    return out and {k: v for k, v in out.items() if k not in ("when", "conditional")}


def function_answer(lib, call, f, expect=()):
    """What reads the answer of the call of function `f`, and the tensors its rule gives a gradient in, into `call`. `expect`: what the case
    of a call that is lent nothing expects, which says the dtype and the axes of an answer whose schema row leaves them open."""
    out = next((o for o in (as_answered(o, expect) for o in gen_catalog.answers(f)) if capability_facts.answer_sort(o) in ("real", "integer")), None)
    call.reader = reader_of(out)
    # (an answer that the doc says is formed on the host, whatever the function was lent, goes up once when it is read: the test states it)
    call.formed = "formed on the host" in (f.get("doc") or "")
    call.up = call.reader is not None and call.formed
    if call.reader == "scale" and not call.up:  # (a sum of whole numbers has no gradient, nor has one the host made)
        call.leaves = leaves_in(call, lib.served(call.path, [s["name"] for s in f["signature"]]))


def counted_call(f, row, values, case):
    """The Call of function `f` at a case (its call; `values`: its values as JSON) whose copies are stated and are not none: it is lent
    nothing where that lies. Its docs say that the host reads what it is given, which comes home once a tensor and a call; or that it
    computes on the host, and, lent nothing and declaring no answer of its own on the device ("device_answers"), it answers in host memory,
    which goes up once when an operation reads it."""
    call = Call(f["path"])
    call.down = 0
    call.arguments.update(values)
    lend_arrays(call, f, row, case["arrays"], home=True)
    call.reader = None if "device_answers" in row else reader_of(first_answered(f, case.get("expect") or []))
    call.up = call.reader is not None
    if len(call.tensors) != call.down or not (call.down or (call.up and capability_facts.stated_host(f.get("doc")))):
        raise Untested("value", "it is lent no array, and its docs state no work on the host")
    return whole(f, call)


def method_answer(lib, call, m):
    """The same of a method `m` (its plan): a rule through the fit alone gives none in what the method takes."""
    first = m["outputs"][0] if m["outputs"] else {"dtype": m["output_dtype"], "positions": m["output_positions"], "shape": m["output_shape"],
                                                  "kind": "scalar" if m["output_form"] in ("scalar", "self") else "data"}
    call.reader = reader_of(dict(first, shape=first.get("shape") or "[n]"))  # (one whose extents are not stated has the rows of X)
    if call.reader == "scale" and call.path in lib.ruled and lib.forms.get(call.path) not in gen_catalog.THROUGH_FIT:
        call.leaves = leaves_in(call, set(gen_catalog.gradient_inputs(m)))
