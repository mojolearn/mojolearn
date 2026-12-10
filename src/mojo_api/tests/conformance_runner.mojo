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
  M  every MEMBER CASE (lane mrun-g3): the C interpreter capi/tests/member_cases_run.h's fixed interpreter through the
     public `Member` (`replay_member`, its section below)
  E, V, F  otherwise not replayed by Mojo (SKIP_KINDS below: the Mojo smoke checks its estimators by hand; the verify
     lanes are the core verify's; F is the estimator cases' fixtures)
  any other kind: an error naming it (a kind added to the case file later is never skipped silently)

FORMAT (tools/ops/conformance_cases.py): one record per line, TAB-separated tokens, the kind then the JSON value in
pre-order (n, t, f, i<int>, d<repr>, s<text>, a<n>, o<n> with k<key> before each entry's value). The runner prints
`cases <kind> <n>` and `skipped <n>` and raises when it read a different record count of a kind than the header states.
Serial by nature: one test process over a small file (the cases are independent; a host splits them by process).
"""
from std.os import getenv
from std.math import inf, nan
from core.member_schema_types import SchemaValue
from core.member_abi import MemberMatrix, MEMBER_F64, MEMBER_OP_PREDICT_PROBA
from core.member_abi import (
    MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_BF16, MEMBER_U32, MEMBER_I8, MEMBER_C64, MEMBER_C128,
    MEMBER_F16, MEMBER_BOOL, MEMBER_I16, MEMBER_U16, MEMBER_U64, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, member_dtype_bytes,
)
from core.member_labels import MEMBER_CLASSES_GIVEN
from core.result_store import RESULT_DTYPE_TEXT
from core.verify_scratch import verify_scratch_dir, verify_scratch_write
from core.member_schema_types import SCHEMA_OUTPUT_RESULT
from core.member_route_rule import MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE
from core.device_route import DEVICE_GPU, VENDOR_CUDA, VENDOR_HIP
from capi.mojolearn_core_capi import mojolearn_core_column  # lane mojo-over-c: this binary's column (the device cases)
# (lane mojo-audit: the member cases read a method's words and a RESULT's fields through the C entries, as every other
# language's runner; was the core schema read in place and the RESULT's fields as the core's ResultArray list)
from capi.mojolearn_core_capi import (
    mojolearn_estimator_method, mojolearn_estimator_method_output, mojolearn_result_get, mojolearn_result_shape,
)
from mojo_api.capi_pack import c_text, text_of, capi_check, capi_error, result_size, result_text_bytes
from mojo_api.member import (
    Member, f32_matrix, labels_matrix, apply_float64, list_float32, list_float64, named_int, named_float, named_bool,
    named_text, named_none, named_numbers, named_texts, named_integers, named_array, NamedOutputs, text_values,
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


# ---- THE MEMBER CASES (kind M; lane mrun-g3, 2026-12-09): the C interpreter src/capi/tests/member_cases_run.h (its
# function named beside each piece below) through the Mojo API's PUBLIC `Member`: made by name (mc_make), a method by
# its schema words (mc_method: `fit` / `partial_fit`; a fit output kept as a RESULT `fit_result`, else written into the
# core-sized dst `fit_output`; a method with an array block `call_admit_named`; any other `call_result`, every output
# kept by the core), `attribute` (mc_attribute_field), `save` + `Member.format`, `Member.load`, `clone`, `set_params`,
# `digest`. No per-case code (docs/plans/CONFORMANCE_MEMBER_CASES.md). Every expectation word the C implements is
# implemented with its meaning; what this API cannot run is reported SKIPPED with the case's name, never passed:
#   - `dtype` of an attribute: the Mojo API reads an attribute by name as its values (attribute_as_f64) and its raw
#     bytes, never with its stored dtype (the generated accessors carry it); the check is skipped, the rest run;
#   - a method taking X / y / sample_weight beside an array block, or a block array of rank above 2: the admit call
#     (`call_admit_named`) takes no X and views of rank 1 or 2 (the rest of the case is skipped).
# A failure prints `FAIL member case <lane>.<name> call <k> (<op>): ...`; the run raises after the counts when any case
# failed. Serial by nature: one case's calls are one walk of its states (the cases are independent records).
# (Lane mojo-audit, after mojo-over-c: a method's words come from the C entries mojolearn_estimator_method / _output, as
# the C runner reads them, and a RESULT's fields are read by name through mojolearn_result_get / _shape: NamedOutputs
# holds a RESULT handle now, no `fields` list.)

comptime MC_OK = 0
comptime MC_REFUSED = 1
comptime MC_BROKEN = 2
#: the Mojo API's own argument refusal (mojo_api/member.mojo `mojo_api_error`): the runner's problem, never the core's
comptime _MOJO_API_WORDS = "ValueError: mojolearn Mojo API: "


struct MField(Copyable, Movable):
    """One output read as data (mc_field): its dtype (MEMBER_* / RESULT_DTYPE_TEXT; -1 not answered: an attribute read
    by name), extents, elements as float64 (a complex dtype's parts), its texts (a TEXT output; an attribute's bytes
    read as NUL-ended text when they are UTF-8) and its raw bytes as stored (an input of a later call)."""

    var name: String
    var dtype: Int
    var shape: List[Int]
    var values: List[Float64]
    var texts: List[String]
    var is_text: Bool
    var raw: List[UInt8]

    def __init__(out self, var name: String):
        self.name = name^
        self.dtype = -1
        self.shape = List[Int]()
        self.values = List[Float64]()
        self.texts = List[String]()
        self.is_text = False
        self.raw = List[UInt8]()


struct MOut(Copyable, Movable):
    """What a call answered (mc_slot's RESULT / FIELDS): its fields by name; a method's `*value`; a save's bytes."""

    var fields: List[MField]
    var value: Float64
    var method: Bool
    var bytes: List[UInt8]

    def __init__(out self):
        self.fields = List[MField]()
        self.value = nan[DType.float64]()
        self.method = False
        self.bytes = List[UInt8]()


struct MOutcome(Movable):
    """A call's outcome: MC_OK (its answer, or `state` the index of the state it made), MC_REFUSED (the core's words) or
    MC_BROKEN (the runner could not make the call: printed as a failure, never read as a refusal; MC_BROKEN in C)."""

    var status: Int
    var text: String
    var answer: MOut  # (not `out`: an argument convention's word, AGENTS.md part 6)
    var has_out: Bool
    var state: Int

    def __init__(out self, status: Int):
        self.status = status
        self.text = String("")
        self.answer = MOut()
        self.has_out = False
        self.state = -1


struct MCase(Movable):
    """One case being run (mc_case): its named results (`names` -> kind 1 a state in `states`, 2 an answer in `outs`),
    the input buffers kept to its end (the header's BORROWED INPUTS rule: GCNConv's forward reads x until its
    backward), its failure and skip counts, and where it is."""

    var lane: String
    var name: String
    var dir: String
    var names: List[String]
    var kinds: List[Int]
    var slot_at: List[Int]
    var states: List[Member]
    var outs: List[MOut]
    var keep: List[List[UInt8]]
    var fails: Int
    var skips: Int
    var stop: Bool
    var call: Int
    var op: String

    def __init__(out self, var lane: String, var name: String, var dir: String):
        self.lane = lane^
        self.name = name^
        self.dir = dir^
        self.names = List[String]()
        self.kinds = List[Int]()
        self.slot_at = List[Int]()
        self.states = List[Member]()
        self.outs = List[MOut]()
        self.keep = List[List[UInt8]]()
        self.fails = 0
        self.skips = 0
        self.stop = False
        self.call = -1
        self.op = String("make")


def _mc_where(c: MCase) -> String:
    if c.call < 0:
        return "member case " + c.lane + "." + c.name + " (the make)"
    return "member case " + c.lane + "." + c.name + " call " + String(c.call) + " (" + c.op + ")"


def _mc_fail(mut c: MCase, text: String):
    """mc_fail"""
    print("FAIL " + _mc_where(c) + ": " + text)
    c.fails += 1


def _mc_skip(mut c: MCase, text: String):
    """A word this API cannot run: SKIPPED with the case's name."""
    print("SKIP " + _mc_where(c) + ": " + text)
    c.skips += 1


def _mc_slot(c: MCase, name: String) -> Int:
    """mc_slot_named: the slot of `name`, -1 none."""
    for k in range(len(c.names)):  # small-loop(the case's named results: a few)
        if c.names[k] == name:
            return k
    return -1


def _mc_state(c: MCase, name: String) -> Int:
    """The index in `states` of the state named `name`, -1 none."""
    var k = _mc_slot(c, name)
    if k < 0 or c.kinds[k] != 1:
        return -1
    return c.slot_at[k]


def _mc_name(mut c: MCase, name: String, kind: Int, at: Int):
    if name.byte_length() > 0:
        c.names.append(name.copy())
        c.kinds.append(kind)
        c.slot_at.append(at)


def _mc_int(r: CaseRecord, node: Int) -> Int:
    """cr_integer"""
    var t = r.tag(node)
    if t == ord("i"):
        return Int(r.ints[node])
    if t == ord("t"):
        return 1
    if t == ord("f") or t == ord("n"):
        return 0
    return Int(r.number(node))


def _mc_column(word: String) -> Int:
    """mc_column_matches: 1 this library's column, 0 another, -1 a word this runner does not know (the case fails)."""
    var gpu = MEMBER_ROUTE_DEVICE == DEVICE_GPU
    var fast = MEMBER_ROUTE_MODE == 0
    var good = False
    if word == "any":
        good = True
    elif word == "cpu":
        good = not gpu
    elif word == "gpu":
        good = gpu
    elif word == "identical":
        good = not fast
    elif word == "fast":
        good = fast
    elif word == "gpu_identical":
        good = gpu and not fast
    elif word == "gpu_fast":
        good = gpu and fast
    elif word == "gpu_fast_cuda_hip":
        good = gpu and fast and (MEMBER_ROUTE_VENDOR == VENDOR_CUDA or MEMBER_ROUTE_VENDOR == VENDOR_HIP)
    else:
        return -1
    return 1 if good else 0


def _mc_column_here(mut c: MCase, word: String) -> Bool:
    var here = _mc_column(word)
    if here < 0:
        _mc_fail(c, "a column word this runner does not know: " + word)
        return False
    return here == 1


def _mc_case_dir() raises -> String:
    """mc_case_dir: $MOJOLEARN_CASE_DIR, else this process's scratch directory (a writable directory the core reads the
    case's files from by the path the case names)."""
    var d = String(getenv("MOJOLEARN_CASE_DIR", ""))
    if d.byte_length() > 0:
        return d^
    return verify_scratch_dir()


def _mc_text(dir: String, text: String) raises -> String:
    """mc_text: `text` with every "{case_dir}" replaced."""
    return text.replace("{case_dir}", dir)


def _mc_dtype_code(word: String) -> Int:
    """mc_dtype_code (conformance_cases.py DTYPES)."""
    if word == "F32":
        return MEMBER_F32
    if word == "F64":
        return MEMBER_F64
    if word == "I32":
        return MEMBER_I32
    if word == "I64":
        return MEMBER_I64
    if word == "U8":
        return MEMBER_U8
    if word == "BF16":
        return MEMBER_BF16
    if word == "U32":
        return MEMBER_U32
    if word == "I8":
        return MEMBER_I8
    if word == "C64":
        return MEMBER_C64
    if word == "C128":
        return MEMBER_C128
    if word == "TEXT":
        return RESULT_DTYPE_TEXT
    if word == "BOOL":
        return MEMBER_BOOL
    return -1


def _mc_element(data: List[UInt8], dtype: Int, i: Int) -> Float64:
    """mc_element: element (a complex dtype's part) `i` of bytes stored as `dtype`, as float64."""
    var p = data.unsafe_ptr()
    if dtype == MEMBER_F32 or dtype == MEMBER_C64:
        return p.bitcast[Float32]()[i].cast[DType.float64]()
    if dtype == MEMBER_F64 or dtype == MEMBER_C128:
        return p.bitcast[Float64]()[i]
    if dtype == MEMBER_I32:
        return p.bitcast[Int32]()[i].cast[DType.float64]()
    if dtype == MEMBER_U32:
        return p.bitcast[UInt32]()[i].cast[DType.float64]()
    if dtype == MEMBER_I64:
        return p.bitcast[Int64]()[i].cast[DType.float64]()
    if dtype == MEMBER_U64:
        return p.bitcast[UInt64]()[i].cast[DType.float64]()
    if dtype == MEMBER_U8 or dtype == MEMBER_BOOL:
        return p[i].cast[DType.float64]()
    if dtype == MEMBER_I8:
        return p.bitcast[Int8]()[i].cast[DType.float64]()
    if dtype == MEMBER_I16:
        return p.bitcast[Int16]()[i].cast[DType.float64]()
    if dtype == MEMBER_U16:
        return p.bitcast[UInt16]()[i].cast[DType.float64]()
    if dtype == MEMBER_F16:
        return p.bitcast[Float16]()[i].cast[DType.float64]()
    if dtype == MEMBER_BF16:
        var bits = List[UInt32](length=1, fill=p.bitcast[UInt16]()[i].cast[DType.uint32]() << 16)
        var v = bits.unsafe_ptr().bitcast[Float32]()[0].cast[DType.float64]()
        _ = len(bits)
        return v
    return nan[DType.float64]()


def _mc_bits(x: Float64) -> UInt64:
    var tmp = List[Float64](length=1, fill=x)
    var bits = tmp.unsafe_ptr().bitcast[UInt64]()[0]
    _ = len(tmp)
    return bits


def _mc_close(got: Float64, want: Float64, tol: Float64, rtol: Float64, absolute: Bool) -> Bool:
    """mc_close: NaN matches NaN; tolerance = rtol = 0: the same float64 bits; an infinite want exactly; else
    |got - want| <= tolerance + rtol * |want| (abs: both taken sign-free first)."""
    var g = abs(got) if absolute else got
    var w = abs(want) if absolute else want
    if w != w:
        return g != g
    if tol == 0.0 and rtol == 0.0:
        return _mc_bits(g) == _mc_bits(w)
    if w == inf[DType.float64]() or w == -inf[DType.float64]():
        return g == w
    return abs(g - w) <= tol + rtol * abs(w)


def _mc_scalar(var name: String, value: Float64) -> MField:
    """mc_scalar_field"""
    var f = MField(name^)
    f.dtype = MEMBER_F64
    f.values.append(value)
    var raw = List[Float64](length=1, fill=value)
    var p = raw.unsafe_ptr().bitcast[UInt8]()
    for k in range(8):  # small-loop(one float64's bytes)
        f.raw.append(p[k])
    _ = len(raw)
    return f^


def _mc_text_field(var name: String, text: String) -> MField:
    """mc_text_field"""
    var f = MField(name^)
    f.dtype = RESULT_DTYPE_TEXT
    f.is_text = True
    f.texts.append(text.copy())
    var b = text.as_bytes()
    for k in range(len(b)):  # small-loop(one text's bytes)
        f.raw.append(b[k])
    f.raw.append(0)
    return f^


def _mc_result_field(result: Int, name: String) raises -> MField:
    """mc_result_field: RESULT field `name` as stored (its dtype, rank and extents: mojolearn_result_get / _shape; its
    bytes copied once as stored) and its elements as float64. (Lane mojo-audit: was the core's ResultArray read in
    place; NamedOutputs holds a RESULT handle since mojo-over-c.)"""
    var m = MField(name.copy())
    var size = result_size(result, name)  # [rows, cols, dtype]
    m.dtype = size[2]
    var rank = Array[Int64, 1](fill=Int64(0))
    var extents = Array[Int64, 8](fill=Int64(0))
    var key = c_text(name)
    capi_check(mojolearn_result_shape(result, Int(key.unsafe_ptr()), Int(rank.unsafe_ptr()),
                                      Int(extents.unsafe_ptr())))
    var count = 1
    for a in range(min(Int(rank[0]), 8)):  # small-loop(the field's axes: at most 8)
        m.shape.append(Int(extents[a]))
        count *= Int(extents[a])
    if m.dtype == RESULT_DTYPE_TEXT:
        m.is_text = True
        m.raw = result_text_bytes(result, name)
        if len(m.raw) > 0:
            m.texts = text_values(m.raw)
        _ = len(key)
        return m^
    var nb = count * member_dtype_bytes(m.dtype)
    if nb > 0:
        m.raw = List[UInt8](length=nb, fill=0)
        capi_check(mojolearn_result_get(result, Int(key.unsafe_ptr()), Int(m.raw.unsafe_ptr()), nb, -1, 0, 0, 0))
    _ = len(key)
    var parts = 2 if (m.dtype == MEMBER_C64 or m.dtype == MEMBER_C128) else 1
    for i in range(count * parts):  # small-loop(one field's elements, once per read)
        m.values.append(_mc_element(m.raw, m.dtype, i))
    return m^


def _mc_take(mut o: MOut, answer: NamedOutputs) raises:
    """A method's answer: its value and every public RESULT field (mojolearn_result_count / _name: the reserved "@..."
    and notice fields are not public)."""
    o.method = True
    o.value = answer.value
    var names = answer.names()
    for k in range(len(names)):  # small-loop(the result's fields)
        o.fields.append(_mc_result_field(answer.result, names[k]))


def _mc_out_read(o: MOut, of_name: String) raises -> MField:
    """mc_read: output `of_name` of an answer ("" its one output: a method's one public field, or its value when it kept
    none; "value" the field so named, else the call's value)."""
    if o.method:
        if of_name.byte_length() == 0:
            if len(o.fields) == 0:
                return _mc_scalar(String("value"), o.value)
            if len(o.fields) != 1:
                raise Error("the call answers " + String(len(o.fields)) + " outputs: the expectation names one (of)")
            return o.fields[0].copy()
        for k in range(len(o.fields)):  # small-loop(the answer's fields)
            if o.fields[k].name == of_name:
                return o.fields[k].copy()
        if of_name == "value":
            return _mc_scalar(String("value"), o.value)
        raise Error("no output " + of_name)
    for k in range(len(o.fields)):  # small-loop(the answer's fields)
        if of_name.byte_length() == 0 or o.fields[k].name == of_name:
            return o.fields[k].copy()
    raise Error("holds no output " + of_name)


def _mc_read_ref(c: MCase, path: String) raises -> MField:
    """mc_read_ref: "$k" or "$k.field" of an earlier call."""
    var dot = path.find(".")
    var head = String(path[byte = 0 : dot]) if dot >= 0 else path.copy()
    var field = String(path[byte = dot + 1 : path.byte_length()]) if dot >= 0 else String("")
    var k = _mc_slot(c, head)
    if k < 0 or c.kinds[k] != 2:
        raise Error(path + ": no earlier result " + head + " (refused, or never made)")
    return _mc_out_read(c.outs[c.slot_at[k]], field)


def _mc_values(c: MCase, r: CaseRecord, node: Int, mut keys: List[String], mut values: List[SchemaValue]) raises:
    """mc_values: a call's values (normalized: key, kind, number, integer, text, tuple, texts, integers, ref) by name; a
    ref is the state made earlier (its estimator value)."""
    for i in range(r.size(node)):  # small-loop(the call's values)
        var v = r.at(node, i)
        var key = r.text(r.get(v, "key"))
        var kind = r.text(r.get(v, "kind"))
        keys.append(key.copy())
        if kind == "int":
            values.append(named_int(_mc_int(r, r.get(v, "integer"))))
        elif kind == "float":
            values.append(named_float(r.number(r.get(v, "number"))))
        elif kind == "bool":
            values.append(named_bool(_mc_int(r, r.get(v, "integer")) != 0 or r.number(r.get(v, "number")) != 0.0))
        elif kind == "str":
            values.append(named_text(_mc_text(c.dir, r.text(r.get(v, "text")))))
        elif kind == "None":
            values.append(named_none())
        elif kind == "numbers":
            var t = r.get(v, "tuple")
            var items = List[Float64]()
            for k in range(r.size(t)):  # small-loop(the value's numbers)
                items.append(r.number(r.at(t, k)))
            values.append(named_numbers(items))
        elif kind == "integers":
            var t = r.get(v, "integers")
            var items = List[Int64]()
            for k in range(r.size(t)):  # small-loop(the value's integers)
                items.append(Int64(_mc_int(r, r.at(t, k))))
            values.append(named_integers(items, 0))
        elif kind == "texts":
            var t = r.get(v, "texts")
            var items = List[String]()
            for k in range(r.size(t)):  # small-loop(the value's texts)
                items.append(_mc_text(c.dir, r.text(r.at(t, k))))
            values.append(named_texts(items))
        elif kind == "estimator":
            var name = r.text(r.get(v, "ref"))
            var s = _mc_state(c, name)
            if s < 0:
                raise Error("value " + key + ": " + name + " is no state of this case")
            values.append(c.states[s].estimator_value())
        else:
            raise Error("a value of kind " + kind + " this runner does not know")


def _mc_construct(c: MCase, r: CaseRecord, node: Int, mut keys: List[String], mut values: List[SchemaValue]) raises:
    """cr_construct_values: construct values in the E records' form ({param, kind, value, cols})."""
    for i in range(r.size(node)):  # small-loop(the construct values)
        var e = r.at(node, i)
        var kind = r.text(r.get(e, "kind"))
        var v = r.get(e, "value")
        keys.append(r.text(r.get(e, "param")))
        if kind == "int":
            values.append(named_int(_mc_int(r, v)))
        elif kind == "float":
            values.append(named_float(r.number(v)))
        elif kind == "bool":
            values.append(named_bool(r.flag(v, False)))
        elif kind == "str":
            values.append(named_text(_mc_text(c.dir, r.text(v))))
        elif kind == "None":
            values.append(named_none())
        elif kind == "numbers":
            var items = List[Float64]()
            for k in range(r.size(v)):  # small-loop(the value's numbers)
                items.append(r.number(r.at(v, k)))
            values.append(named_numbers(items))
        elif kind == "array":
            var flat = List[Float64]()
            for k in range(r.size(v)):  # small-loop(the value's rows)
                var row = r.at(v, k)
                for j in range(r.size(row)):  # small-loop(one row's numbers)
                    flat.append(r.number(r.at(row, j)))
            values.append(named_array(flat, _mc_int(r, r.get(e, "cols"))))
        else:
            raise Error("a construct value of kind " + kind + " this runner does not know")


def _mc_bytes(r: CaseRecord, data: Int, dtype: Int) -> List[UInt8]:
    """mc_arrays' literal data in `dtype` (BF16 data are its bits; C64 / C128 data are (re, im) parts)."""
    var n = r.size(data)
    var part = 1
    if dtype == MEMBER_F32 or dtype == MEMBER_C64 or dtype == MEMBER_I32 or dtype == MEMBER_U32:
        part = 4
    elif dtype == MEMBER_F64 or dtype == MEMBER_C128 or dtype == MEMBER_I64:
        part = 8
    elif dtype == MEMBER_BF16:
        part = 2
    var buf = List[UInt8](length=max(n * part, 1), fill=0)
    var p = buf.unsafe_ptr()
    for i in range(n):  # small-loop(the array's elements)
        var x = r.at(data, i)
        if dtype == MEMBER_F32 or dtype == MEMBER_C64:
            p.bitcast[Float32]()[i] = Float32(r.number(x))
        elif dtype == MEMBER_F64 or dtype == MEMBER_C128:
            p.bitcast[Float64]()[i] = r.number(x)
        elif dtype == MEMBER_I32:
            p.bitcast[Int32]()[i] = Int32(_mc_int(r, x))
        elif dtype == MEMBER_U32:
            p.bitcast[UInt32]()[i] = UInt32(_mc_int(r, x))
        elif dtype == MEMBER_I64:
            p.bitcast[Int64]()[i] = Int64(_mc_int(r, x))
        elif dtype == MEMBER_BF16:
            p.bitcast[UInt16]()[i] = UInt16(_mc_int(r, x))
        elif dtype == MEMBER_I8:
            p.bitcast[Int8]()[i] = Int8(_mc_int(r, x))
        else:
            p[i] = UInt8(_mc_int(r, x))
    return buf^


def _mc_texts_bytes(r: CaseRecord, data: Int) -> List[UInt8]:
    """A TEXT array: its texts back to back, each NUL-ended."""
    var out = List[UInt8]()
    for k in range(r.size(data)):  # small-loop(the array's texts)
        var t = r.text(r.at(data, k))
        var b = t.as_bytes()
        for j in range(len(b)):  # small-loop(one text's bytes)
            out.append(b[j])
        out.append(0)
    return out^


def _mc_array(mut c: MCase, r: CaseRecord, a: Int, to: String) raises -> MemberMatrix:
    """mc_arrays: one input array as the view its place takes (x: rank 1 n x 1, rank 2 r x c, rank 3 n x t*f with t
    steps; y: rank 1 n x 1, rank 2 r x c; weights: its count; the block: rank 1 (cols 0) or 2), its bytes kept by the
    case to its end. A ref "$k.field" is that output's bytes as stored, its dtype and shape (an attribute's, whose
    dtype the API does not answer: its float64 values). A raise starting "SKIP " is a form this API cannot take."""
    var key = r.text(r.get(a, "key"))
    var source = r.text(r.get(a, "ref"))
    var dtype = -1
    var shape = List[Int]()
    var buf = List[UInt8]()
    if source.byte_length() > 0:
        var f = _mc_read_ref(c, source)
        if f.is_text:
            dtype = RESULT_DTYPE_TEXT
            shape = List[Int](length=1, fill=len(f.texts))
            buf = f.raw.copy()
        elif f.dtype < 0:
            dtype = MEMBER_F64
            shape = f.shape.copy()
            buf = List[UInt8](length=max(len(f.values) * 8, 1), fill=0)
            var p = buf.unsafe_ptr()
            for k in range(len(f.values)):  # small-loop(the attribute's values)
                p.bitcast[Float64]()[k] = f.values[k]
        else:
            dtype = f.dtype
            shape = f.shape.copy()
            buf = f.raw.copy()
    else:
        var word = r.text(r.get(a, "dtype"))
        dtype = _mc_dtype_code(word)
        if dtype < 0:
            raise Error("array " + key + ": a dtype this runner does not know (" + word + ")")
        var sh = r.get(a, "shape")
        for k in range(r.size(sh)):  # small-loop(the array's extents)
            shape.append(_mc_int(r, r.at(sh, k)))
        if dtype == RESULT_DTYPE_TEXT:
            buf = _mc_texts_bytes(r, r.get(a, "data"))
        else:
            buf = _mc_bytes(r, r.get(a, "data"), dtype)
    var rank = len(shape)
    var count = 1
    for k in range(rank):  # small-loop(the array's extents)
        count *= shape[k]
    var rows = shape[0] if rank > 0 else 1
    var cols = 1
    var steps = 0
    if to == "block":
        if rank > 2:
            raise Error("SKIP array " + key + " of rank " + String(rank) + ": the Mojo admit call takes block views "
                + "of rank 1 or 2")
        cols = shape[1] if rank == 2 else 0
    elif to == "weights":
        rows = count
    elif dtype != RESULT_DTYPE_TEXT and rank >= 2:
        cols = shape[1]
        if rank == 3 and to == "x":
            cols = shape[1] * shape[2]
            steps = shape[1]
    var view = MemberMatrix(Int(buf.unsafe_ptr()) if len(buf) > 0 else 0, rows, cols, dtype)
    if steps > 1:
        view.steps = steps
    c.keep.append(buf^)  # (the heap buffer the view points at does not move with the List value)
    return view


def _mc_error(mut c: MCase, text: String) -> MOutcome:
    """A raise of the call: the Mojo API's own argument refusal is the runner's problem (MC_BROKEN, printed), any other
    is the core's refusal."""
    if text.startswith(_MOJO_API_WORDS):
        _mc_fail(c, "the Mojo API could not make the call (not the core's refusal): " + text)
        return MOutcome(MC_BROKEN)
    var o = MOutcome(MC_REFUSED)
    o.text = text.copy()
    return o^


def _mc_broken_or_skip(mut c: MCase, text: String) -> MOutcome:
    """A runner-side problem: a "SKIP " form this API cannot take (the rest of the case is skipped), else a failure."""
    if text.startswith("SKIP "):
        _mc_skip(c, String(text[byte = 5 : text.byte_length()]) + " (the rest of the case is skipped)")
        c.stop = True
    else:
        _mc_fail(c, text)
    return MOutcome(MC_BROKEN)


def _mc_method(mut c: MCase, r: CaseRecord, call: Int, k: Int, name: String) raises -> MOutcome:
    """mc_method: the method's op, fit output, output form and query from the C entry mojolearn_estimator_method (an
    unknown method refused there in Python's AttributeError words), X / y / sample_weight to the call's views, the
    method's declared arrays to its block."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    var x = MemberMatrix()
    var y = MemberMatrix()
    var w = MemberMatrix()
    var blocks = List[MemberMatrix]()
    var block_keys = List[String]()
    try:
        _mc_values(c, r, r.get(call, "values"), keys, values)
        var arrays = r.get(call, "arrays")
        for j in range(r.size(arrays)):  # small-loop(the call's arrays)
            var a = r.at(arrays, j)
            var to = r.text(r.get(a, "to"))
            var view = _mc_array(c, r, a, to)
            if to == "x":
                x = view
            elif to == "y":
                y = view
            elif to == "weights":
                w = view
            else:
                blocks.append(view)
                block_keys.append(r.text(r.get(a, "key")))
    except err:
        return _mc_broken_or_skip(c, String(err))
    var classes = _mc_int(r, r.get(call, "classes"))
    var cls = c.states[k].estimator()
    if cls.byte_length() == 0:
        _mc_fail(c, "the state has no class to read method " + name + " of")
        return MOutcome(MC_BROKEN)
    # (lane mojo-audit) the method's words through the C entry, as the C runner reads them: op, fit_output, output, query
    var words = Array[Int64, 4](fill=Int64(-1))
    var at = Int(words.unsafe_ptr())
    var cls_c = c_text(cls)
    var name_c = c_text(name)
    if mojolearn_estimator_method(Int(cls_c.unsafe_ptr()), Int(name_c.unsafe_ptr()), -1, 0, 0, 0, at, at + 8, 0,
                                  at + 16, 0, 0, at + 24) != 0:
        # (an unknown method: the entry's AttributeError words, the core's refusal of the call)
        var refused = MOutcome(MC_REFUSED)
        refused.text = String(capi_error())
        return refused^
    var op = Int(words[0])
    var fit_output = Int(words[1])
    var result_form = Int(words[2]) == SCHEMA_OUTPUT_RESULT
    var query = Int(words[3])
    # the method's first output name (mojolearn_estimator_method_output: a method of one output is named as the method)
    var out_name = String("")
    var name_buf = List[UInt8](length=256, fill=0)
    if mojolearn_estimator_method_output(Int(cls_c.unsafe_ptr()), Int(name_c.unsafe_ptr()), 0,
                                         Int(name_buf.unsafe_ptr()), 256, 0, 0, 0) == 0:
        var n = 0
        while n < 255 and name_buf[n] != 0:  # small-loop(one output name's bytes)
            n += 1
        out_name = text_of(name_buf, n)
    _ = len(cls_c)
    _ = len(name_c)
    _ = len(name_buf)
    if len(blocks) > 0 and (x.given() or y.given() or w.given()):
        return _mc_broken_or_skip(c, "SKIP " + name + ": X / y / sample_weight beside an array block: the Mojo admit "
            + "call takes no X")
    var o = MOutcome(MC_OK)
    o.has_out = True
    o.answer.method = True
    try:
        if len(blocks) > 0:
            var answered = List[Int64]()
            _mc_take(o.answer, c.states[k].call_admit_named(op, query, keys, values, blocks, block_keys, List[Bool](),
                                                         answered))
        elif op == MEMBER_OP_PARTIAL_FIT:
            c.states[k].partial_fit(x, y, w, classes, keys, values)
        elif op == MEMBER_OP_FIT and fit_output == 0:
            c.states[k].fit(x, y, w, classes, keys, values)
        elif op == MEMBER_OP_FIT and result_form:
            # (lane mojo-audit: decided by the method's output form, the schema's; was a fall-back on the Mojo API's own
            # "not a RESULT" refusal, which mojo-over-c moved into the core's words)
            _mc_take(o.answer, c.states[k].fit_result(x, y, w, fit_output, keys, values))
        elif op == MEMBER_OP_FIT:
            # a fit output the core writes into a dst (fit_transform of a fixed width): THE TWO-CALL PROTOCOL, the
            # dst sized by the core for this input, then the fit writes it
            var targets = 0
            if y.given():
                targets = y.cols if y.cols > 0 else 1
            var sized = c.states[k].fit_outputs(fit_output, x.rows, x.cols, targets)
            var buf = List[UInt8](length=max(sized[0] * max(sized[1], 1) * member_dtype_bytes(sized[2]), 1), fill=0)
            var dst = MemberMatrix(Int(buf.unsafe_ptr()), sized[0], sized[1], sized[2])
            c.states[k].fit_output(x, y, w, classes, fit_output, dst)
            var f = MField(out_name.copy())
            f.dtype = sized[2]
            f.shape.append(sized[0])
            if sized[1] > 0:
                f.shape.append(sized[1])
            var n = sized[0] * max(sized[1], 1) * member_dtype_bytes(sized[2])
            for b in range(n):  # small-loop(the output's bytes, once)
                f.raw.append(buf[b])
            for i in range(sized[0] * max(sized[1], 1)):  # small-loop(the output's elements, once)
                f.values.append(_mc_element(buf, sized[2], i))
            o.answer.fields.append(f^)
        else:
            _mc_take(o.answer, c.states[k].call_result(op, query, x, y, w, keys, values))
    except err:
        return _mc_error(c, String(err))
    _ = len(c.keep)  # (the input buffers the views point at: kept to the case's end)
    return o^


def _mc_refusal_here(mut c: MCase, r: CaseRecord, node: Int) -> Int:
    """mc_refusal_here: the first refusal whose column matches this library's, -1 none."""
    for k in range(r.size(node)):  # small-loop(the refusals: one per column)
        var e = r.at(node, k)
        if _mc_column_here(c, r.text(r.get(e, "column"))):
            return e
    return -1


def _mc_check_refusal(mut c: MCase, r: CaseRecord, o: MOutcome, e: Int):
    """mc_check_refusal: refused, and the core's words match (text exact / prefix / contains / not_contains / any)."""
    var how = r.text(r.get(e, "match"))
    var want = r.text(r.get(e, "text"))
    if o.status != MC_REFUSED:
        _mc_fail(c, "was not refused (expected " + how + " \"" + want + "\")")
        return
    var good = False
    if how == "text":
        good = o.text == want
    elif how == "prefix":
        good = o.text.startswith(want)
    elif how == "contains":
        good = o.text.find(want) >= 0
    elif how == "not_contains":
        good = o.text.byte_length() > 0 and o.text.find(want) < 0
    elif how == "any":
        good = o.text.byte_length() > 0
    if not good:
        _mc_fail(c, "refused with\n  got:  " + o.text + "\n  want (" + how + "): " + want)


def _mc_expect(mut c: MCase, r: CaseRecord, o: MOut, x: Int) raises:
    """mc_expect: one expectation of a call's answer."""
    if not _mc_column_here(c, r.text(r.get(x, "column"))):
        return
    var of_name = r.text(r.get(x, "of"))
    var what = of_name.copy() if of_name.byte_length() > 0 else String("its output")
    var tol = r.number(r.get(x, "tolerance"))
    var rtol = r.number(r.get(x, "rtol"))
    var absolute = r.flag(r.get(x, "abs"), False)
    var f = MField(String(""))
    try:
        f = _mc_out_read(o, of_name)
    except err:
        _mc_fail(c, what + ": " + String(err))
        return
    var node = r.get(x, "dtype")
    if r.tag(node) == ord("s"):
        var want = r.text(node)
        if f.dtype == -1:
            _mc_skip(c, what + ": dtype " + want + ": the Mojo API reads an attribute by name as its values, not its "
                + "stored dtype")
        elif f.dtype != _mc_dtype_code(want):
            _mc_fail(c, what + ": dtype " + String(f.dtype) + ", expected " + want)
    node = r.get(x, "shape")
    if r.tag(node) == ord("a"):
        var same = len(f.shape) == r.size(node)
        for k in range(min(len(f.shape), r.size(node))):  # small-loop(the extents)
            if f.shape[k] != _mc_int(r, r.at(node, k)):
                same = False
        if not same:
            var got = String("[")
            for k in range(len(f.shape)):  # small-loop(the extents)
                got += (String(", ") if k > 0 else String("")) + String(f.shape[k])
            _mc_fail(c, what + ": shape " + got + "] differs from the expected shape")
    node = r.get(x, "text")
    if r.tag(node) == ord("s"):
        var want = r.text(node)
        if len(f.texts) == 0 or f.texts[0] != want:
            var got = f.texts[0].copy() if len(f.texts) > 0 else String("(no text)")
            _mc_fail(c, what + ": text\n  got:  " + got + "\n  want: " + want)
    for neg in range(2):  # contains, then not_contains
        var key = String("contains")
        if neg == 1:
            key = String("not_contains")
        node = r.get(x, key)
        if r.tag(node) != ord("a"):
            continue
        var joined = String("")
        for k in range(len(f.texts)):  # small-loop(the output's texts)
            if k > 0:
                joined += "\n"
            joined += f.texts[k]
        for k in range(r.size(node)):  # small-loop(the phrases)
            var phrase = r.text(r.at(node, k))
            var has = len(f.texts) > 0 and joined.find(phrase) >= 0
            if has == (neg == 1):
                var verb = String("holds") if neg == 1 else String("lacks")
                _mc_fail(c, what + ": the text " + verb + " \"" + phrase + "\"")
    node = r.get(x, "values")
    if r.tag(node) == ord("a"):
        var n = r.size(node)
        if len(f.values) != n:
            _mc_fail(c, what + ": " + String(len(f.values)) + " elements, expected " + String(n))
        for i in range(min(n, len(f.values))):  # small-loop(the expected values)
            var want = r.number(r.at(node, i))
            if not _mc_close(f.values[i], want, tol, rtol, absolute):
                _mc_fail(c, what + "[" + String(i) + "] = " + String(f.values[i]) + ", expected " + String(want)
                    + " (tolerance " + String(tol) + ", rtol " + String(rtol)
                    + (String(", sign-free") if absolute else String("")) + ")")
    for differ in range(2):  # same_as, then differs_from
        var key = String("same_as")
        if differ == 1:
            key = String("differs_from")
        node = r.get(x, key)
        if r.tag(node) != ord("s"):
            continue
        var path = r.text(node)
        var g = MField(String(""))
        try:
            g = _mc_read_ref(c, path)
        except err:
            _mc_fail(c, String(err))
            continue
        var same = len(g.values) == len(f.values) and g.is_text == f.is_text
        if same and f.is_text:
            same = len(g.texts) == len(f.texts)
            for k in range(min(len(g.texts), len(f.texts))):  # small-loop(the texts)
                if g.texts[k] != f.texts[k]:
                    same = False
        elif same:
            var t = Float64(0.0) if differ == 1 else tol
            var rt = Float64(0.0) if differ == 1 else rtol
            for k in range(len(f.values)):  # small-loop(the elements)
                if same and not _mc_close(f.values[k], g.values[k], t, rt, absolute):
                    same = False
        if same == (differ == 1):
            var verb = String("is the same as") if differ == 1 else String("differs from")
            _mc_fail(c, what + " " + verb + " " + path)
    if r.tag(r.get(x, "finite")) == ord("t"):
        for i in range(len(f.values)):  # small-loop(the elements)
            var v = f.values[i]
            if v != v or v == inf[DType.float64]() or v == -inf[DType.float64]():
                _mc_fail(c, what + "[" + String(i) + "] = " + String(v) + " is not finite")
                break
    node = r.get(x, "range")
    if r.tag(node) == ord("a"):
        var lo = r.number(r.at(node, 0))
        var hi = r.number(r.at(node, 1))
        for i in range(len(f.values)):  # small-loop(the elements)
            if not (f.values[i] >= lo and f.values[i] <= hi):
                _mc_fail(c, what + "[" + String(i) + "] = " + String(f.values[i]) + " is outside [" + String(lo) + ", "
                    + String(hi) + "]")
                break
    node = r.get(x, "rows_sum")
    if node >= 0 and r.tag(node) != ord("n"):
        var want = r.number(node)
        var rows = f.shape[0] if len(f.shape) == 2 else 1
        var cols = len(f.values) // rows if rows > 0 and len(f.values) > 0 else 0
        for i in range(rows):  # small-loop(the rows)
            var total = Float64(0.0)
            for j in range(cols):  # small-loop(one row's elements)
                total += f.values[i * cols + j]
            if not (abs(total - want) <= tol + rtol * abs(want)):
                _mc_fail(c, what + " row " + String(i) + " sums to " + String(total) + ", expected " + String(want)
                    + " (tolerance " + String(tol) + ", rtol " + String(rtol) + ")")
    node = r.get(x, "monotone")
    if r.tag(node) == ord("s"):
        var up = r.text(node) == "up"
        for i in range(1, len(f.values)):  # small-loop(the elements)
            var bad = f.values[i] < f.values[i - 1] if up else f.values[i] > f.values[i - 1]
            if bad:
                _mc_fail(c, what + " is not monotone " + r.text(node) + " at " + String(i))
                break
    node = r.get(x, "in_set")
    if r.tag(node) == ord("a"):
        for i in range(len(f.values)):  # small-loop(the elements)
            var found = False
            for k in range(r.size(node)):  # small-loop(the set)
                if not found and _mc_close(f.values[i], r.number(r.at(node, k)), tol, rtol, absolute):
                    found = True
            if not found:
                _mc_fail(c, what + "[" + String(i) + "] = " + String(f.values[i]) + " is in none of the expected values")
                break


def _mc_call(mut c: MCase, r: CaseRecord, call: Int) raises:
    """mc_call: one call of the case; its answer kept under `as` (a state it made: the case's, refused or not)."""
    var op = r.text(r.get(call, "op"))
    var name = r.text(r.get(call, "name"))
    var on_name = r.text(r.get(call, "on"))
    var as_name = r.text(r.get(call, "as"))
    c.op = op.copy()
    var k = _mc_state(c, on_name)
    if op != "make" and op != "load" and k < 0:
        _mc_fail(c, "on " + on_name + ": no such state (refused, or never made)")
        return
    var o = MOutcome(MC_OK)
    if op == "method":
        o = _mc_method(c, r, call, k, name)
    elif op == "attribute":
        try:
            var raw = c.states[k].attribute(name)
            var f = MField(name.copy())
            f.raw = raw.copy()
            try:
                f.values = c.states[k].attribute_as_f64(name)
            except:
                pass  # (values only for a numeric attribute; a check on them reports the count)
            try:
                var s = c.states[k].attribute_shape(name)
                for j in range(1, len(s)):  # small-loop(the extents)
                    f.shape.append(s[j])
            except:
                pass
            try:
                var t = String(from_utf8=raw)
                var parts = t.split(chr(0))
                for j in range(len(parts)):  # small-loop(the texts)
                    if j == len(parts) - 1 and String(parts[j]).byte_length() == 0:
                        break
                    f.texts.append(String(parts[j]))
            except:
                pass  # (bytes that are not UTF-8: no text)
            o.has_out = True
            o.answer.fields.append(f^)
        except err:
            o = _mc_error(c, String(err))
    elif op == "digest":
        try:
            var d = c.states[k].digest()
            o.has_out = True
            o.answer.fields.append(_mc_text_field(String("digest"), d))
        except err:
            o = _mc_error(c, String(err))
    elif op == "save":
        try:
            var bytes = c.states[k].save()
            var tag = Member.format(bytes)
            o.has_out = True
            o.answer.fields.append(_mc_text_field(String("format"), tag))
            o.answer.fields.append(_mc_scalar(String("length"), Float64(len(bytes))))
            o.answer.bytes = bytes^
        except err:
            o = _mc_error(c, String(err))
    elif op == "load":
        var s = _mc_slot(c, on_name)
        if s < 0 or c.kinds[s] != 2 or len(c.outs[c.slot_at[s]].bytes) == 0:
            _mc_fail(c, "load " + on_name + ": no saved bytes (the save refused, or never made)")
            return
        try:
            var made = Member.load(c.outs[c.slot_at[s]].bytes)
            c.states.append(made^)
            o.state = len(c.states) - 1
        except err:
            o = _mc_error(c, String(err))
    elif op == "make":
        var keys = List[String]()
        var values = List[SchemaValue]()
        try:
            _mc_construct(c, r, r.get(call, "construct"), keys, values)
        except err:
            _mc_fail(c, String(err))
            return
        try:
            var made = Member(name, keys^, values^)
            c.states.append(made^)
            o.state = len(c.states) - 1
        except err:
            o = _mc_error(c, String(err))
    elif op == "clone":
        try:
            var made = c.states[k].clone()
            c.states.append(made^)
            o.state = len(c.states) - 1
        except err:
            o = _mc_error(c, String(err))
    elif op == "set_params":
        var keys = List[String]()
        var values = List[SchemaValue]()
        try:
            _mc_values(c, r, r.get(call, "values"), keys, values)
        except err:
            _mc_fail(c, String(err))
            return
        try:
            c.states[k].set_params(keys, values)
        except err:
            o = _mc_error(c, String(err))
    else:
        _mc_fail(c, "an op this runner does not know: " + op)
        return
    if o.status == MC_BROKEN:
        return
    var refusal = _mc_refusal_here(c, r, r.get(call, "refusal"))
    if refusal >= 0:
        _mc_check_refusal(c, r, o, refusal)
    elif o.status == MC_REFUSED:
        _mc_fail(c, (name.copy() if name.byte_length() > 0 else op.copy()) + " refused: " + o.text)
    else:
        var expects = r.get(call, "expect")
        for j in range(r.size(expects)):  # small-loop(the call's expectations)
            _mc_expect(c, r, o.answer, r.at(expects, j))
    if o.status == MC_OK:
        if o.state >= 0:
            _mc_name(c, as_name, 1, o.state)
        elif o.has_out and refusal < 0 and as_name.byte_length() > 0:
            c.outs.append(o.answer.copy())
            _mc_name(c, as_name, 2, len(c.outs) - 1)


def _mc_make_self(mut c: MCase, r: CaseRecord) raises -> Bool:
    """The case's $self (mc_run_case's make): True when its calls run."""
    var est = r.get(0, "estimator")
    if r.tag(est) != ord("s"):
        return True
    var cls = r.text(est)
    var keys = List[String]()
    var values = List[SchemaValue]()
    try:
        _mc_construct(c, r, r.get(0, "construct"), keys, values)
    except err:
        _mc_fail(c, String(err))
        return False
    var o = MOutcome(MC_OK)
    try:
        var made = Member(cls, keys^, values^)
        c.states.append(made^)
        o.state = len(c.states) - 1
    except err:
        o = _mc_error(c, String(err))
    if o.status == MC_BROKEN:
        return False
    var refusal = _mc_refusal_here(c, r, r.get(0, "refusal"))
    if refusal >= 0:
        _mc_check_refusal(c, r, o, refusal)
        return False
    if o.status == MC_REFUSED:
        _mc_fail(c, cls + " refused: " + o.text)
        return False
    _mc_name(c, String("$self"), 1, o.state)
    return True


def replay_member(r: CaseRecord) raises -> Int:
    """One member record (kind M), mc_run_case: 1 replayed and passed, -1 failed (FAIL lines printed), 0 skipped
    (another column, or a word this API cannot run: SKIP lines printed)."""
    var c = MCase(r.text(r.get(0, "lane")), r.text(r.get(0, "name")), _mc_case_dir())
    var column = r.text(r.get(0, "column"))
    var here = _mc_column(column)
    if here < 0:
        _mc_fail(c, "a column word this runner does not know: " + column)
        return -1
    if here == 0:
        print("SKIP member case " + c.lane + "." + c.name + ": another column")
        return 0
    try:
        var files = r.get(0, "files")
        for k in range(r.size(files)):  # small-loop(the case's files)
            var entry = r.at(files, k)
            with open(c.dir + "/" + r.text(r.get(entry, "name")), "w") as fh:
                fh.write(r.text(r.get(entry, "text")))
    except err:
        _mc_fail(c, "the case's files could not be written: " + String(err))
    if c.fails == 0:
        try:
            if _mc_make_self(c, r):
                var calls = r.get(0, "calls")
                for k in range(r.size(calls)):  # driver-loop: over the case's calls (one walk of its states)
                    if c.stop:
                        break
                    c.call = k
                    _mc_call(c, r, r.at(calls, k))
        except err:
            _mc_fail(c, "the runner stopped: " + String(err))
    _ = len(c.keep)  # (every input buffer alive to the case's end; the states are freed with `c`)
    if c.fails > 0:
        return -1
    if c.skips > 0:
        return 0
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
    var replayed_m = 0
    var failed_m = 0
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
        elif rec.kind == ord("M"):
            var outcome = replay_member(rec)
            if outcome > 0:
                replayed_m += 1
            elif outcome < 0:
                failed_m += 1
            else:
                skipped += 1
        elif rec.kind == ord("V"):
            skipped += 1
        elif rec.kind != ord("F"):
            # (lane mrun-g3) a record kind this runner does not know: an error naming it, never skipped silently
            raise Error("conformance cases: a record of kind " + chr(rec.kind) + " this runner does not know (the case "
                + "file is newer than the runner)")
    print("cases X " + String(replayed_x))
    print("cases S " + String(replayed_s))
    print("cases D " + String(replayed_d) + " (the device case of the estimator records, this column)")
    print("cases M " + String(replayed_m) + " (failed " + String(failed_m) + ")")
    print("skipped " + String(skipped) + " (E: " + String(SKIP_E) + "; V: " + String(SKIP_V) + ")")
    for c in range(len(f.count_kinds)):  # small-loop(the header's counts)
        var got = 0
        for k in range(len(kinds)):  # small-loop(the record kinds)
            if kinds[k] == f.count_kinds[c]:
                got = tally[k]
        if got != f.count_values[c]:
            raise Error("conformance cases: read " + String(got) + " records of kind " + chr(f.count_kinds[c])
                + ", the header counts " + String(f.count_values[c]))
    if failed_m > 0:
        raise Error("conformance cases: " + String(failed_m) + " member case(s) failed (the FAIL lines above)")
    return replayed_x + replayed_s + replayed_d + replayed_m
