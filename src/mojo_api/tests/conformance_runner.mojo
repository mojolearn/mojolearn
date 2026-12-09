# SPDX-License-Identifier: Apache-2.0
"""THE MOJO RUNNER OF THE ONE CASE FILE (lane adapters-thin Layer 3, 2026-12-09; adapters-dedup-PLAN.md Layer 3):
src/capi/tests/conformance.cases (tools/ops/conformance_cases.py writes it; MOJOLEARN_CASES names another, the sabotage
copy) replayed through the Mojo adapter, as its generated predecessors did (mojo_api/function_conformance_generated.mojo
and estimators_generated.mojo `run_split_conformance`, both deleted with their template emitters):

  X  every public function's unknown keyword, stated refusal and inline cases: each refused with its exact text, or each
     expected output within its tolerance (0: the same bits) and the same call twice the same bits
  S  every split case: THE LIST FORM (a fit of several outputs answers one array per output, `list_float32` /
     `list_float64`; its one-array form refused by the core; a fit of one output one part)
  D  every estimator record's DEVICE case on this column (lane mojo-over-c): device='cpu' on a GPU build SERVED (the
     entries forward it), device='gpu' on the CPU build refused at construction in the core's words
  E, V, F  otherwise not replayed by Mojo (SKIP_KINDS below: the Mojo smoke checks its estimators by hand; the verify
     lanes are the core verify's; F is the estimator cases' fixtures)

FORMAT (tools/ops/conformance_cases.py): one record per line, TAB-separated tokens, the kind then the JSON value in
pre-order (n, t, f, i<int>, d<repr>, s<text>, a<n>, o<n> with k<key> before each entry's value). The runner prints
`cases <kind> <n>` and `skipped <n>` and raises when it read a different record count of a kind than the header states.
Serial by nature: one test process over a small file (the cases are independent; a host splits them by process).
"""
from std.os import getenv
from std.math import inf, nan
from core.member_schema_types import SchemaValue
from core.member_abi import MemberMatrix, MEMBER_F64, MEMBER_OP_PREDICT_PROBA
from core.member_labels import MEMBER_CLASSES_GIVEN
from core.result_store import RESULT_DTYPE_TEXT
from core.verify_scratch import verify_scratch_dir, verify_scratch_write
from capi.mojolearn_core_capi import mojolearn_core_column  # lane mojo-over-c: this binary's column (the device cases)
from mojo_api.member import (
    Member, f32_matrix, labels_matrix, apply_float64, list_float32, list_float64, named_int, named_float, named_bool,
    named_text, named_none, named_numbers, named_texts, named_integers,
)
from mojo_api.functions import FunctionArray, FunctionOutputs, function_id, function_call

#: the default case file, from the repository root the smoke runs in
comptime CASES_PATH = "src/capi/tests/conformance.cases"

#: THE MOJO RUNNER'S SKIP RULES (the data its template's rule tables held: mojo_template.py function_cases_text /
#: split_cases_text replayed kinds X and S only; moved here so the case file stays language-free): a record kind Mojo
#: does not replay, with the reason printed once per kind
comptime SKIP_E = "an estimator case: the Mojo smoke checks its estimators by hand (mojo_api_smoke.mojo)"
comptime SKIP_V = "a verify lane: the core verify runs them"


# ---- the record: one JSON value as an arena of nodes (children follow their parent in pre-order)


struct CaseRecord(Movable):
    """One record's value: per node its tag byte (n t f i d s a o), item count, the node after its subtree, its
    integer, number and text, and its key in its object ("" elsewhere). Node 0 is the root."""

    var kind: Int
    var tags: List[Int]
    var counts: List[Int]
    var nexts: List[Int]
    var ints: List[Int64]
    var nums: List[Float64]
    var texts: List[String]
    var keys: List[String]

    def __init__(out self, kind: Int):
        self.kind = kind
        self.tags = List[Int]()
        self.counts = List[Int]()
        self.nexts = List[Int]()
        self.ints = List[Int64]()
        self.nums = List[Float64]()
        self.texts = List[String]()
        self.keys = List[String]()

    def parse(mut self, toks: List[String], mut at: Int, key: String) raises -> Int:
        """The value starting at token `at` as node(s); `at` moves past it. The node's index."""
        if at >= len(toks):
            raise Error("conformance cases: a record ends early")
        var t = toks[at]
        at += 1
        var tag = Int(t.as_bytes()[0]) if t.byte_length() > 0 else 0
        var body = String(t[byte = 1 : t.byte_length()]) if t.byte_length() > 0 else String("")
        var node = len(self.tags)
        self.tags.append(tag)
        self.counts.append(0)
        self.nexts.append(0)
        self.ints.append(0)
        self.nums.append(0.0)
        self.texts.append(String(""))
        self.keys.append(key.copy())
        if tag == ord("i"):
            self.ints[node] = Int64(atol(body))
            self.nums[node] = Float64(atol(body))
        elif tag == ord("d"):
            self.nums[node] = _number_word(body)
        elif tag == ord("s"):
            self.texts[node] = unescape(body)
        elif tag == ord("a") or tag == ord("o"):
            var n = atol(body)
            self.counts[node] = n
            for _ in range(n):  # driver-loop: over the value's items (one parse each)
                var k = String("")
                if tag == ord("o"):
                    if at >= len(toks) or not toks[at].startswith("k"):
                        raise Error("conformance cases: an object entry without its key")
                    k = unescape(String(toks[at][byte = 1 : toks[at].byte_length()]))
                    at += 1
                _ = self.parse(toks, at, k)
        elif tag != ord("n") and tag != ord("t") and tag != ord("f"):
            raise Error("conformance cases: an unknown token " + t)
        self.nexts[node] = len(self.tags)
        return node

    def get(self, node: Int, key: String) -> Int:
        """An object's entry `key`, -1 none."""
        if node < 0 or self.tags[node] != ord("o"):
            return -1
        var c = node + 1
        for _ in range(self.counts[node]):  # small-loop(an object's entries)
            if self.keys[c] == key:
                return c
            c = self.nexts[c]
        return -1

    def at(self, node: Int, i: Int) -> Int:
        """An array's item `i`, -1 none."""
        if node < 0 or self.tags[node] != ord("a") or i >= self.counts[node]:
            return -1
        var c = node + 1
        for _ in range(i):  # small-loop(an array's items before i)
            c = self.nexts[c]
        return c

    def size(self, node: Int) -> Int:
        return self.counts[node] if node >= 0 and (self.tags[node] == ord("a") or self.tags[node] == ord("o")) else 0

    def tag(self, node: Int) -> Int:
        return self.tags[node] if node >= 0 else ord("n")

    def text(self, node: Int) -> String:
        return self.texts[node].copy() if node >= 0 and self.tags[node] == ord("s") else String("")

    def number(self, node: Int) -> Float64:
        """An int or a number (a text "nan" / "inf" / "-inf" too: plan.stated_value's words)."""
        if node < 0:
            return 0.0
        if self.tags[node] == ord("s"):
            return _number_word(self.texts[node])
        return self.nums[node]

    def is_number(self, node: Int) -> Bool:
        var t = self.tag(node)
        return t == ord("i") or t == ord("d")

    def flag(self, node: Int, default: Bool) -> Bool:
        var t = self.tag(node)
        if t == ord("t"):
            return True
        if t == ord("f"):
            return False
        return default


def unescape(s: String) -> String:
    """A token's <text>: \\\\ \\t \\n \\r \\xNN (tools/ops/conformance_cases.py)."""
    var b = s.as_bytes()
    var out = List[UInt8](capacity=len(b))
    var i = 0
    while i < len(b):  # small-loop(one token's bytes)
        if b[i] == UInt8(ord("\\")) and i + 1 < len(b):
            var c = Int(b[i + 1])
            if c == ord("t"):
                out.append(UInt8(9))
            elif c == ord("n"):
                out.append(UInt8(10))
            elif c == ord("r"):
                out.append(UInt8(13))
            elif c == ord("x") and i + 3 < len(b):
                out.append(UInt8(_hex(Int(b[i + 2])) * 16 + _hex(Int(b[i + 3]))))
                i += 2
            else:
                out.append(b[i + 1])
            i += 2
            continue
        out.append(b[i])
        i += 1
    try:
        return String(from_utf8=out)
    except:
        return String("")


def _hex(c: Int) -> Int:
    if c >= ord("0") and c <= ord("9"):
        return c - ord("0")
    if c >= ord("a") and c <= ord("f"):
        return c - ord("a") + 10
    if c >= ord("A") and c <= ord("F"):
        return c - ord("A") + 10
    return 0


def _number_word(word: String) -> Float64:
    """Python's repr of a float, or "nan" / "inf" / "-inf"."""
    var w = String(word.strip()).lower()
    if w == "nan":
        return nan[DType.float64]()
    if w == "inf" or w == "infinity":
        return inf[DType.float64]()
    if w == "-inf" or w == "-infinity":
        return -inf[DType.float64]()
    try:
        return atof(w)
    except:
        return nan[DType.float64]()


# ---- the case file


struct CaseFile(Movable):
    """The records and the header's counts (`# count <kind> <n>`) and function schema hash."""

    var records: List[CaseRecord]
    var count_kinds: List[Int]
    var count_values: List[Int]
    var function_schema_hash: Int
    var root: String

    def __init__(out self):
        self.records = List[CaseRecord]()
        self.count_kinds = List[Int]()
        self.count_values = List[Int]()
        self.function_schema_hash = 0
        self.root = String("")


def _tokens(line: String) -> List[String]:
    """A line's TAB-separated tokens (escaped as written)."""
    var out = List[String]()
    var b = line.as_bytes()
    var start = 0
    for i in range(len(b) + 1):  # small-loop(one line's bytes)
        if i == len(b) or b[i] == UInt8(9):
            out.append(String(line[byte = start : i]))
            start = i + 1
    return out^


def read_cases() raises -> CaseFile:
    """MOJOLEARN_CASES, else CASES_PATH; its records parsed. The repository root (for a case's file) is the path before
    CASES_PATH."""
    var path = String(getenv("MOJOLEARN_CASES", ""))
    if path.byte_length() == 0:
        path = String(CASES_PATH)
    var text: String
    with open(path, "r") as fh:
        text = fh.read()
    var f = CaseFile()
    if path.endswith(CASES_PATH):
        f.root = String(path[byte = 0 : path.byte_length() - len(CASES_PATH)])
    var b = text.as_bytes()
    var start = 0
    for i in range(len(b) + 1):  # driver-loop: over the file's lines (one record each)
        if i < len(b) and b[i] != UInt8(10):
            continue
        var line = String(text[byte = start : i])
        start = i + 1
        if line.byte_length() == 0:
            continue
        var toks = _tokens(line)
        if line.startswith("#"):
            var words = line.split(" ")
            if len(words) == 4 and words[1] == "count":
                f.count_kinds.append(Int(String(words[2]).as_bytes()[0]))
                f.count_values.append(atol(String(words[3])))
            elif len(words) >= 4 and words[1] == "schema_hash":
                f.function_schema_hash = atol(String(words[4])) if len(words) >= 5 else 0
            continue
        var rec = CaseRecord(Int(toks[0].as_bytes()[0]))
        var at = 1
        _ = rec.parse(toks, at, String(""))
        f.records.append(rec^)
    return f^


# ---- the function cases (kind X): the replay mojo_template.py function_cases_text generated, read at run time


def _value(r: CaseRecord, v: Int, root: String) raises -> SchemaValue:
    """A case's named value (its kind's own field read as that kind; plan.stated_value's reading)."""
    var kind = r.text(r.get(v, "kind"))
    if kind == "texts":
        var items = List[String]()
        var node = r.get(v, "texts")
        for i in range(r.size(node)):  # small-loop(the value's texts)
            items.append(r.text(r.at(node, i)))
        return named_texts(items)
    if kind == "integers":
        var items = List[Int64]()
        var node = r.get(v, "integers")
        for i in range(r.size(node)):  # small-loop(the value's integers)
            items.append(Int64(Int(r.number(r.at(node, i)))))
        return named_integers(items, 0)
    if kind == "None":
        return named_none()
    if kind == "numbers":
        var items = List[Float64]()
        var node = r.get(v, "tuple")
        for i in range(r.size(node)):  # small-loop(the value's numbers)
            items.append(r.number(r.at(node, i)))
        return named_numbers(items)
    if kind == "int" or kind == "bool":
        var node = r.get(v, "integer")
        if node < 0:
            node = r.get(v, "number")
        var x = r.number(node)
        if kind == "bool":
            return named_bool(x != 0.0)
        return named_int(Int(x))
    if kind == "float":
        return named_float(r.number(r.get(v, "number")))
    if kind == "str":
        return named_text(_case_text(r.text(r.get(v, "text")), root))
    raise Error("a case value of kind " + kind + " has no named-value helper in mojo_api/member.mojo")


def _case_text(text: String, root: String) raises -> String:
    """A case text naming a repository file (src/...): the file written into the scratch directory, its path (the replay
    reads the file from the checkout the case file is in); an output directory (build/...): a scratch directory; else
    the text."""
    if text.startswith("src/"):
        var bytes: List[UInt8]
        with open(root + text, "r") as fh:
            bytes = fh.read_bytes()
        return verify_scratch_write(text.replace("/", "_"), bytes)
    if text.startswith("build/"):
        return verify_scratch_dir() + "/" + text.replace("/", "_")
    return text.copy()


def _stated(r: CaseRecord, param: String, kind: String, v: Int) raises -> SchemaValue:
    """A function's stated refusal value read as its kind (plan.stated_case_value: kind int, value "3", the int 3)."""
    if kind == "None" or kind == "none":
        return named_none()
    var t = r.tag(v)
    if kind == "int":
        if t == ord("s"):
            return named_int(atol(String(r.text(v).strip())))
        return named_int(Int(r.number(v)))
    if kind == "float":
        return named_float(r.number(v))
    if kind == "bool":
        if t == ord("t") or t == ord("f"):
            return named_bool(t == ord("t"))
        if t == ord("s"):
            var w = String(r.text(v).strip()).lower()
            return named_bool(w == "true" or w == "1" or w == "yes")
        return named_bool(r.number(v) != 0.0)
    if kind == "str":
        return named_text(r.text(v))
    raise Error(param + ": a stated value of kind " + kind + " this runner does not read")


struct CaseCall(Movable):
    """One call's keys, values, array keys and arrays."""

    var keys: List[String]
    var values: List[SchemaValue]
    var akeys: List[String]
    var arrays: List[FunctionArray]

    def __init__(out self):
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.akeys = List[String]()
        self.arrays = List[FunctionArray]()


def _call_of(r: CaseRecord, which: Int, skip_key: String, root: String) raises -> CaseCall:
    """A case's values (but `skip_key`) and arrays as a call; raises for one Mojo cannot pass (the case is LEFT).
    (thin-g3 audit: `which`, not `case`: a reserved word, AGENTS.md part 6.)"""
    var call = CaseCall()
    var values = r.get(which, "values")
    for i in range(r.size(values)):  # small-loop(the case's values)
        var v = r.at(values, i)
        var key = r.text(r.get(v, "key"))
        if key == skip_key:
            continue
        call.keys.append(key)
        call.values.append(_value(r, v, root))
    var arrays = r.get(which, "arrays")
    for j in range(r.size(arrays)):  # small-loop(the case's arrays)
        var a = r.at(arrays, j)
        var shape = r.get(a, "shape")
        if r.size(shape) > 2:
            raise Error("array of rank " + String(r.size(shape)) + ": FunctionArray has no rank above 2")
        var dtype = r.text(r.get(a, "dtype"))
        var data = r.get(a, "data")
        var rows = Int(r.number(r.get(a, "rows")))
        var cols = Int(r.number(r.get(a, "cols")))
        call.akeys.append(r.text(r.get(a, "key")))
        if dtype == "TEXT" or dtype == "text":
            var texts = List[String]()
            for k in range(r.size(data)):  # small-loop(the array's texts)
                texts.append(r.text(r.at(data, k)))
            call.arrays.append(FunctionArray.text(texts))
            continue
        var n = r.size(data)
        if dtype == "F32":
            var xs = List[Float32](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(Float32(r.number(r.at(data, k))))
            call.arrays.append(FunctionArray.f32(xs^, rows, cols))
        elif dtype == "F64":
            var xs = List[Float64](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(r.number(r.at(data, k)))
            call.arrays.append(FunctionArray.f64(xs^, rows, cols))
        elif dtype == "I32":
            var xs = List[Int32](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(Int32(Int(r.number(r.at(data, k)))))
            call.arrays.append(FunctionArray.i32(xs^, rows, cols))
        elif dtype == "I64":
            var xs = List[Int64](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(Int64(Int(r.number(r.at(data, k)))))
            call.arrays.append(FunctionArray.i64(xs^, rows, cols))
        else:
            raise Error("array of dtype " + dtype + ": FunctionArray has no such element type")
    return call^


def _same(a: Float64, b: Float64) -> Bool:
    """The same value (NaN equals NaN)."""
    return a == b or (a != a and b != b)


def _refused(fid: Int, call: CaseCall, text: String, what: String) raises:
    var got = String("")
    try:
        _ = function_call(fid, call.keys, call.values, call.akeys, call.arrays)
    except error:
        got = String(error)
    if got.byte_length() == 0:
        raise Error("function conformance: " + what + " was not refused (expected: " + text + ")")
    if got != text:
        raise Error("function conformance: " + what + " refused with \"" + got + "\", expected \"" + text + "\"")


def _expect(r: CaseRecord, outs: FunctionOutputs, x: Int, what: String) raises:
    """One expectation: a TEXT output value for value, else the output's rows x cols and its elements within the
    tolerance (0: the same bits; a NaN expectation met by a NaN)."""
    var name = r.text(r.get(x, "name"))
    var dtype = r.text(r.get(x, "dtype"))
    var text = r.get(x, "text")
    if r.tag(text) != ord("n") and text >= 0 or dtype == "TEXT":
        var want = List[String]()
        if r.tag(text) == ord("s"):
            var parts = r.text(text).split(chr(0))
            for k in range(len(parts)):  # small-loop(the expected values)
                if k == len(parts) - 1 and len(parts) > 1 and String(parts[k]).byte_length() == 0:
                    break
                want.append(String(parts[k]))
        else:
            var node = text if r.tag(text) == ord("a") else r.get(x, "values")
            for k in range(r.size(node)):  # small-loop(the expected values)
                want.append(r.text(r.at(node, k)))
        var got = outs.text(name)
        if len(got) != len(want):
            raise Error("function conformance: " + what + " " + name + ": " + String(len(got)) + " texts, expected "
                + String(len(want)))
        for i in range(len(want)):  # small-loop(one expectation's texts)
            if got[i] != want[i]:
                raise Error("function conformance: " + what + " " + name + "[" + String(i) + "] = " + got[i]
                    + ", expected " + want[i])
        return
    var shape = r.get(x, "shape")
    if r.size(shape) == 1 or r.size(shape) == 2:
        var rows = Int(r.number(r.at(shape, 0)))
        var cols = Int(r.number(r.at(shape, 1))) if r.size(shape) == 2 else 0
        var k = outs.index(name)
        if k < 0 or not outs.present[k]:
            raise Error("function conformance: " + what + ": no output " + name)
        if outs.rows[k] != rows or outs.cols[k] != cols:
            raise Error("function conformance: " + what + " " + name + " is " + String(outs.rows[k]) + " x "
                + String(outs.cols[k]) + ", expected " + String(rows) + " x " + String(cols))
    var values = r.get(x, "values")
    var tolerance = r.number(r.get(x, "tolerance"))
    var got = outs.get(name)
    if len(got) != r.size(values):
        raise Error("function conformance: " + what + " " + name + ": " + String(len(got)) + " elements, expected "
            + String(r.size(values)))
    for i in range(len(got)):  # small-loop(one expectation's elements)
        var want = r.number(r.at(values, i))
        var good: Bool
        if tolerance == 0.0 or want != want:
            good = _same(got[i], want)
        elif want == inf[DType.float64]() or want == -inf[DType.float64]():
            good = got[i] == want
        else:
            good = abs(got[i] - want) <= tolerance
        if not good:
            raise Error("function conformance: " + what + " " + name + "[" + String(i) + "] = " + String(got[i])
                + ", expected " + String(want) + " (tolerance " + String(tolerance) + ")")


def _twice(a: FunctionOutputs, b: FunctionOutputs, what: String) raises:
    """The same call twice: the same outputs, bit for bit."""
    for k in range(len(a.names)):  # small-loop(the outputs)
        if a.present[k] != b.present[k] or len(a.values[k]) != len(b.values[k]):
            raise Error("function conformance: " + what + ": two calls differ in " + a.names[k])
        for i in range(len(a.values[k])):  # small-loop(one output's elements)
            if not _same(a.values[k][i], b.values[k][i]):
                raise Error("function conformance: " + what + ": two calls differ in " + a.names[k] + "["
                    + String(i) + "]")


def replay_function(r: CaseRecord, root: String) raises -> Int:
    """One function record (kind X): the cases replayed (0 for a skipped function; a LEFT case printed)."""
    var path = r.text(r.get(0, "function"))
    var skip = r.text(r.get(0, "skip"))
    if skip.byte_length() > 0:
        print("function conformance: skip " + path + ": " + skip)
        return 0
    var fid: Int
    try:
        fid = function_id(path)
    except:
        print("function conformance: skip " + path + ": not served by the core in process")
        return 0
    var cases = r.get(0, "cases")
    var base = -1
    var good = List[Int]()
    for k in range(r.size(cases)):  # driver-loop: over the function's cases (each checked once)
        var c = r.at(cases, k)
        try:
            _ = _call_of(r, c, String(""), root)
            var ok = True
            var expects = r.get(c, "expect")
            for j in range(r.size(expects)):  # small-loop(the case's expectations)
                var x = r.at(expects, j)
                var dt = r.text(r.get(x, "dtype"))
                if dt.byte_length() > 0 and dt != "F32" and dt != "F64" and dt != "I32" and dt != "I64" and dt != "U8" \
                        and dt != "U32" and dt != "I8" and dt != "TEXT":
                    print("function conformance: LEFT: " + path + ": case " + String(k)
                        + ": expectation of dtype " + dt + ": FunctionOutputs holds float64 values")
                    ok = False
                if r.size(r.get(x, "shape")) > 2:
                    print("function conformance: LEFT: " + path + ": case " + String(k) + ": an expectation of rank > 2")
                    ok = False
            if ok:
                good.append(c)
                if base < 0 and r.tag(r.get(c, "refusal")) != ord("s"):
                    base = c
        except error:
            print("function conformance: LEFT: " + path + ": case " + String(k) + ": " + String(error))
    # the unknown keyword and the stated refusal, on the first succeeding case's values (none: no arrays needed)
    if base >= 0 or r.size(cases) == 0:
        var kw = _call_of(r, base, String(""), root) if base >= 0 else CaseCall()
        kw.keys.append(String("bogus"))
        kw.values.append(named_bool(True))
        _refused(fid, kw, r.text(r.get(0, "unknown_keyword")), path + " unknown keyword")
        var st = r.get(0, "refusal")
        if r.tag(st) == ord("o"):
            var param = r.text(r.get(st, "param"))
            try:
                var call = _call_of(r, base, param, root) if base >= 0 else CaseCall()
                call.keys.append(param)
                call.values.append(_stated(r, param, r.text(r.get(st, "kind")), r.get(st, "value")))
                _refused(fid, call, r.text(r.get(st, "text")), path + " stated refusal")
            except error:
                if String(error).startswith("function conformance:"):
                    raise error^
                print("function conformance: LEFT: " + path + ": its stated refusal: " + String(error))
    else:
        print("function conformance: " + path + " has no succeeding case: the unknown keyword and the stated "
            + "refusal are not replayed")
    var replayed = 0
    var twice = r.flag(r.get(0, "twice"), True)
    for g in range(len(good)):  # driver-loop: over the function's cases
        var c = good[g]
        var what = path + " case " + String(g) + " (" + r.text(r.get(c, "source")) + ")"
        var call = _call_of(r, c, String(""), root)
        var refusal = r.get(c, "refusal")
        if r.tag(refusal) == ord("s"):
            _refused(fid, call, r.text(refusal), what)
        else:
            var outs = function_call(fid, call.keys, call.values, call.akeys, call.arrays)
            var expects = r.get(c, "expect")
            for j in range(r.size(expects)):  # small-loop(the case's expectations)
                _expect(r, outs, r.at(expects, j), what)
            if twice:
                _twice(outs, function_call(fid, call.keys, call.values, call.akeys, call.arrays), what)
        replayed += 1
    if r.flag(r.get(0, "owes_case"), False):
        print("function conformance: " + path + " owes a case (no inline case in the schema)")
    return replayed


# ---- the split cases (kind S): THE LIST FORM through Member by name


def _list_sizes(mut m: Member, x: List[Float32], rows: Int, cols: Int) raises -> List[Int]:
    """THE LIST FORM IN PLACE (lane thin3-g3: mojo_api/member.mojo `list_float32` / `list_float64`, the output's dtype as
    the core sizes it): each output's element count. (Deleted: `_list_name`, the RESULT form's output name.)"""
    var sized = m.outputs(MEMBER_OP_PREDICT_PROBA, -1, rows, cols, 1)
    var out = List[Int]()
    if sized[2] == MEMBER_F64:
        var parts = list_float64(m, MEMBER_OP_PREDICT_PROBA, x, rows, cols)
        for j in range(len(parts)):  # small-loop(the fit's outputs)
            out.append(len(parts[j]))
    else:
        var parts32 = list_float32(m, MEMBER_OP_PREDICT_PROBA, x, rows, cols)
        for j in range(len(parts32)):  # small-loop(the fit's outputs)
            out.append(len(parts32[j]))
    return out^


def replay_split(r: CaseRecord) raises -> Int:
    """One split record (kind S): 1 replayed, 0 LEFT."""
    var est = r.text(r.get(0, "estimator"))
    var method = r.text(r.get(0, "method"))
    if method != "predict_proba":
        print("split conformance: LEFT: " + est + "." + method + ": only predict_proba has a list form")
        return 0
    var rows = Int(r.number(r.get(0, "rows")))
    var cols = Int(r.number(r.get(0, "cols")))
    var t = Int(r.number(r.get(0, "outputs")))
    var xs = r.get(0, "x")
    var ys = r.get(0, "y")
    var x = List[Float32](capacity=rows * cols)
    for i in range(r.size(xs)):  # small-loop(the case's X)
        x.append(Float32(r.number(r.at(xs, i))))
    var y = List[Float64](capacity=rows * t)
    for i in range(r.size(ys)):  # small-loop(the case's y)
        y.append(r.number(r.at(ys, i)))
    var counts = r.get(0, "counts")
    var what = est + "." + method
    var keys = List[String]()
    var values = List[SchemaValue]()
    var nested = r.get(0, "nested")
    var base = Member(String("StandardScaler"), List[String](), List[SchemaValue]())  # (replaced below when nested)
    if r.tag(nested) == ord("o"):
        base = Member(r.text(r.get(nested, "estimator")), List[String](), List[SchemaValue]())
        keys.append(r.text(r.get(nested, "param")))
        values.append(base.estimator_value())
    var m = Member(est, keys^, values^)
    m.fit(f32_matrix(x, rows, cols, "X"), MemberMatrix(Int(y.unsafe_ptr()), rows, t, MEMBER_F64), MemberMatrix(),
          MEMBER_CLASSES_GIVEN)
    _ = len(y)  # (read through its address above)
    var parts = _list_sizes(m, x, rows, cols)
    var refused = False
    try:
        _ = apply_float64(m, MEMBER_OP_PREDICT_PROBA, x, rows, cols)
    except:
        refused = True
    if not refused:
        raise Error(what + ": the one-array form answered a fit of several outputs")
    if len(parts) != r.size(counts):
        raise Error(what + ": " + String(len(parts)) + " parts, want " + String(r.size(counts)))
    for j in range(len(parts)):  # small-loop(the fit's outputs)
        if parts[j] != rows * Int(r.number(r.at(counts, j))):
            raise Error(what + ": part " + String(j) + " holds " + String(parts[j]) + " values")
    if r.flag(r.get(0, "whole"), True):
        var first = List[Float64](capacity=rows)
        for i in range(rows):  # small-loop(the first output's labels)
            first.append(y[i * t])
        var one = Member(est, List[String](), List[SchemaValue]())
        one.fit(f32_matrix(x, rows, cols, "X"), labels_matrix(first, rows, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN)
        _ = len(first)  # (thin-g3 audit: read through labels_matrix's view during the fit: named again, AGENTS.md part 6)
        var whole = _list_sizes(one, x, rows, cols)
        if len(whole) != 1 or whole[0] != rows * Int(r.number(r.at(counts, 0))):
            raise Error(what + ": one output gives " + String(len(whole)) + " parts")
    _ = len(x)  # (thin-g3 audit: read through the f32_matrix views during the calls above: named again)
    _ = base.handle  # the nested base lives as long as the META that names it
    return 1


def replay_device(r: CaseRecord, cpu_column: Bool) raises -> Int:
    """THE DEVICE CASE of one estimator record (kind E; lane mojo-over-c, decided item 8; tools/ops/gen_member_schema.py
    `column_cases`), on THIS binary's column: on a GPU build device='cpu' is SERVED (the Mojo API reaches the core
    through the C entries, which forward it to libmojolearn_core beside the program: core/column_forward.mojo), so the
    construction succeeds; on the CPU build device='gpu' is refused at its stage in the core's words. A construct-stage
    case only (the fit's fixtures are the estimator cases', which this runner does not replay): 1 replayed, 0 LEFT."""
    var d = r.get(0, "device")
    if d < 0:
        return 0
    var on = r.get(d, String("on_cpu") if cpu_column else String("on_gpu"))
    if on < 0:
        return 0
    var name = r.text(r.get(0, "name"))
    var param = r.text(r.get(d, "param"))
    var asked = r.text(r.get(on, "value"))
    var served = r.flag(r.get(on, "served"), False)
    if not served and r.text(r.get(d, "stage")) != "construct":
        print("device conformance: LEFT: " + name + ": refused at stage " + r.text(r.get(d, "stage")))
        return 0
    var keys = List[String]()
    var values = List[SchemaValue]()
    var construct = r.get(0, "construct")
    try:
        for i in range(r.size(construct)):  # small-loop(the case's construct values)
            var e = r.at(construct, i)
            var p = r.text(r.get(e, "param"))
            if p == param:
                continue
            values.append(_stated(r, p, r.text(r.get(e, "kind")), r.get(e, "value")))
            keys.append(p^)
    except error:
        print("device conformance: LEFT: " + name + ": " + String(error))
        return 0
    keys.append(param.copy())
    values.append(named_text(asked))
    var what = name + ": " + param + "='" + asked + "'"
    var refused = String("")
    try:
        var made = Member(name, keys^, values^)
        _ = made.handle  # (freed here: the construction is the case)
    except error:
        refused = String(error)
    if served:
        if refused.byte_length() > 0:
            raise Error(what + " is served on this column, refused: " + refused)
        return 1
    var text = r.text(r.get(on, "text"))
    if refused != text:
        raise Error(what + " refused with \"" + refused + "\", want \"" + text + "\"")
    return 1


# ---- the run


def run_conformance_cases(schema_hash: Int) raises -> Int:
    """Every record of the case file this runner replays (module note); `schema_hash` the core's (the file's function
    schema hash must be it). Prints `cases <kind> <n>` and `skipped <n>`; raises at the first difference or a count the
    header does not state. The cases replayed."""
    var f = read_cases()
    if f.function_schema_hash != 0 and f.function_schema_hash != schema_hash:
        raise Error("conformance cases: the case file is of function schema " + String(f.function_schema_hash)
            + ", the core of " + String(schema_hash))
    var kinds = List[Int]()
    var tally = List[Int]()  # (thin-g3 audit: not `read`, a reserved word: AGENTS.md part 6)
    var replayed_x = 0
    var replayed_s = 0
    var replayed_d = 0
    var skipped = 0
    # this binary's column (mojolearn_core_column: MOJOLEARN_DEVICE_CPU 1), for the device cases
    var column = Array[Int64, 1](fill=Int64(-1))
    _ = mojolearn_core_column(Int(column.unsafe_ptr()), 0, 0)
    var cpu_column = Int(column[0]) == 1
    for i in range(len(f.records)):  # driver-loop: over the file's records
        ref rec = f.records[i]
        var seen = -1
        for k in range(len(kinds)):  # small-loop(the record kinds: five)
            if kinds[k] == rec.kind:
                seen = k
        if seen < 0:
            kinds.append(rec.kind)
            tally.append(1)
        else:
            tally[seen] += 1
        if rec.kind == ord("X"):
            replayed_x += replay_function(rec, f.root)
        elif rec.kind == ord("S"):
            var done = replay_split(rec)
            replayed_s += done
            skipped += 1 - done
        elif rec.kind == ord("E"):
            replayed_d += replay_device(rec, cpu_column)  # (the device case; the rest of the record is the smoke's)
            skipped += 1
        elif rec.kind == ord("V"):
            skipped += 1
    print("cases X " + String(replayed_x))
    print("cases S " + String(replayed_s))
    print("cases D " + String(replayed_d) + " (the device case of the estimator records, this column)")
    print("skipped " + String(skipped) + " (E: " + String(SKIP_E) + "; V: " + String(SKIP_V) + ")")
    for c in range(len(f.count_kinds)):  # small-loop(the header's counts)
        var got = 0
        for k in range(len(kinds)):  # small-loop(the record kinds)
            if kinds[k] == f.count_kinds[c]:
                got = tally[k]
        if got != f.count_values[c]:
            raise Error("conformance cases: read " + String(got) + " records of kind " + chr(f.count_kinds[c])
                + ", the header counts " + String(f.count_values[c]))
    return replayed_x + replayed_s + replayed_d
