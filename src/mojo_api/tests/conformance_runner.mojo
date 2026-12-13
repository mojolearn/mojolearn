# SPDX-License-Identifier: Apache-2.0
"""THE MOJO RUNNER OF THE ONE CASE FILE (lane adapters-thin Layer 3, 2026-12-09; adapters-dedup-PLAN.md Layer 3):
src/capi/tests/conformance.cases (tools/ops/conformance_cases.py writes it; MOJOLEARN_CASES names another, the sabotage
copy) replayed through the Mojo adapter, as its generated predecessors did (mojo_api/function_conformance_generated.mojo
and estimators_generated.mojo `run_split_conformance`, both deleted with their template emitters):

  X  every public function's unknown keyword, stated refusal and inline cases: each refused with its exact text, or each
     expected output within its tolerance (0: the same bits) and the same call twice the same bits
  S  every split case: THE LIST FORM (a fit of several outputs answers one array per output, `list_float32` /
     `list_float64`; its one-array form refused by the core; a fit of one output one part)
  E  every estimator record, every case of it (lane last-g3; was its device case alone): the C smoke's
     conformance_case and column_conformance_case through `Member` by name (`replay_estimator`, its section below),
     on the record's fixture (kind F) as its fit takes it, after its X-less first stage called by name
  M  every MEMBER CASE (lane mrun-g3; VERSION 2, lane mrun2-g3): the C interpreter capi/tests/member_cases_run.h's
     fixed interpreter through the public `Member` (`replay_member`, its section below), every version-2 word included
     (a case naming a word this runner does not implement fails naming it)
  V  not replayed by Mojo (SKIP_V below: the verify lanes are the core verify's); F is the estimator cases' fixtures
  any other kind: an error naming it (a kind added to the case file later is never skipped silently)

FORMAT (tools/ops/conformance_cases.py): one record per line, TAB-separated tokens, the kind then the JSON value in
pre-order (n, t, f, i<int>, d<repr>, s<text>, a<n>, o<n> with k<key> before each entry's value). The runner prints
`cases <kind> <n>` and `skipped <n>` and raises when it read a different record count of a kind than the header states.
Serial by nature: one test process over a small file (the cases are independent; a host splits them by process).
"""
from std.os import getenv, mkdir
from std.os.path import isdir
from std.ffi import c_int, external_call
from std.math import inf, nan, log, sqrt
from std.memory import bitcast
# lane mojo-link-c: the header's words and the library's entries (mojo_api/capi_extern.mojo, generated from the
# headers), the adapter's values and its one dtype table (mojo_api/values.mojo); were the core's modules
# (core/member_abi.mojo, core/member_schema_types.mojo, core/member_labels.mojo, core/result_store.mojo,
# core/verify_scratch.mojo, core/member_route_rule.mojo's compiled column, core/device_route.mojo) and the C root itself
from mojo_api.capi_extern import (
    SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR_LIST, MEMBER_F64, MEMBER_OP_PREDICT_PROBA, MEMBER_ESTIMATOR,
    MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_BF16, MEMBER_U32, MEMBER_I8, MEMBER_C64, MEMBER_C128,
    MEMBER_F16, MEMBER_BOOL, MEMBER_I16, MEMBER_U16, MEMBER_U64, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT,
    MEMBER_DATETIME_NS, MEMBER_CLASSES_GIVEN, CAPI_DTYPE_TEXT, CAPI_DTYPE_NONE_WORD, SCHEMA_OUTPUT_RESULT,
    DEVICE_GPU, DEVICE_CPU, VENDOR_CUDA, VENDOR_HIP, MODE_FAST,
    MEMBER_OP_PREDICT, MEMBER_CLASSES_LABELS,
    SCHEMA_INPUT_X, SCHEMA_INPUT_Y, SCHEMA_INPUT_Y_CODES, SCHEMA_INPUT_NO_X, SCHEMA_INPUT_X3,
    # (lane mojo-audit: the member cases read a method's words and a RESULT's fields through the C entries, as every
    # other language's runner)
    mojolearn_estimator_method, mojolearn_estimator_method_output, mojolearn_result_get, mojolearn_result_shape,
    # (lane mrun2-g3, version 2: the entries the C runner calls for a public function, a framework make and get_param's
    # five words, called as the C runner calls them)
    mojolearn_function_call, mojolearn_function_describe, mojolearn_function_output, mojolearn_estimator_new_framework,
    mojolearn_estimator_get_param,
    # (lane adopt-rust-mojo: the closed words as a refusal read as its RESULT (B8b), and the column-major attribute
    # read (B6), called as the C runner calls them)
    mojolearn_estimator_closed_text, mojolearn_core_last_error_result, mojolearn_estimator_attribute,
)
from mojo_api.values import MemberMatrix, SchemaValue, dtype_bytes
from mojo_api.capi_pack import (
    c_text, text_of, capi_check, capi_error, result_size, result_text_bytes, core_column,
)
from mojo_api.capi_pack import c_named, CArrays, result_names, result_free
from mojo_api.member import (
    Member, f32_matrix, labels_matrix, apply_float64, list_float32, list_float64, named_int, named_float, named_bool,
    named_text, named_none, named_numbers, named_texts, named_integers, named_array, NamedOutputs, text_values,
)
from mojo_api.member import named_tensors
from mojo_api.member import _family_of  # (lane fix-conv-ab: a family-less state output's family, by its class)
from mojo_api.member import _class_of  # (audit fix-conv-ab: a scalar handle is a live state before a Member owns it)
# (lane last-g3: the estimator cases, replayed in full)
from mojo_api.member import named_dict, named_bytes
from mojo_api.functions import FunctionArray, FunctionOutputs, function_id, function_call, function_call_by_key
# lane mojo-runner-fix: the state-handle outputs (generated from the manifest's "handle_family")
from mojo_api.functions_generated import FN_STATE_HANDLE_OUTPUTS

#: the default case file, from the repository root the smoke runs in
comptime CASES_PATH = "src/capi/tests/conformance.cases"

#: THE MOJO RUNNER'S SKIP RULE (the data its template's rule tables held; moved here so the case file stays
#: language-free): the record kind Mojo does not replay, with the reason printed once. (Lane last-g3: SKIP_E deleted,
#: the estimator cases are replayed: `replay_estimator`.)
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
            # an int of any size (the format's ints are Python's): one beyond Int64 (a scale of 2^121) keeps its digits
            # whole in `texts` and its nearest Float64 in `nums` (what `number` reads), `ints` 0; never a parse stop
            try:
                var whole = atol(body)
                self.ints[node] = Int64(whole)
                self.nums[node] = Float64(whole)
            except:
                self.texts[node] = body.copy()
                self.nums[node] = _number_word(body)
                if self.nums[node] != self.nums[node]:  # NaN: no int at all, a malformed token
                    raise Error("conformance cases: an int token i" + body)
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

    def exact_int(self, node: Int) raises -> Int:
        """An int node's value, exact. An int beyond Int64 (its digits kept in `texts`) has no exact Int: refused in
        words, never 0 or its rounded Float64."""
        if self.texts[node].byte_length() > 0:
            raise Error(
                "the stated integer " + self.texts[node] + " is beyond Int64; this reader has no exact Int64 form of it"
            )
        return Int(self.ints[node])

    def integer(self, node: Int) raises -> Int:
        """A count, extent, index or integer element: an int exactly (exact_int: beyond Int64 refused, never rounded
        through Float64); any other node as before, its number truncated."""
        if node >= 0 and self.tags[node] == ord("i"):
            return self.exact_int(node)
        return Int(self.number(node))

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
        f.root = String(path[byte = 0 : path.byte_length() - StringSlice(CASES_PATH).byte_length()])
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
            items.append(Int64(r.integer(r.at(node, i))))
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


def _scratch_dir() raises -> String:
    """This process's scratch directory under $TMPDIR (else /tmp), `mojolearn-verify-<pid>`, made at its first use: the
    writable directory the replay writes a case's files into and the core reads them from by path (lane mojo-link-c: the
    runner's own, the rule of core/verify_scratch.mojo `verify_scratch_dir`, which this program no longer compiles)."""
    var raw = getenv("TMPDIR", "/tmp")
    var end = raw.byte_length()
    var raw_bytes = raw.as_bytes()
    while end > 1 and raw_bytes[end - 1] == UInt8(ord("/")):  # small-loop(trailing slashes of one path)
        end -= 1
    var directory = String(raw[byte=0:end]) + "/mojolearn-verify-" + String(Int(external_call["getpid", c_int]()))
    if not isdir(directory):
        mkdir(directory, 0o700)
    return directory^


def _scratch_write(name: String, bytes: List[UInt8]) raises -> String:
    """Write `bytes` to file `name` of the scratch directory; its path."""
    var path = _scratch_dir() + "/" + name
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))
    return path^


def _case_text(text: String, root: String) raises -> String:
    """A case text naming a repository file (src/...): the file written into the scratch directory, its path (the replay
    reads the file from the checkout the case file is in); an output directory (build/...): a scratch directory; else
    the text."""
    if text.startswith("src/"):
        var bytes: List[UInt8]
        with open(root + text, "r") as fh:
            bytes = fh.read_bytes()
        return _scratch_write(text.replace("/", "_"), bytes)
    if text.startswith("build/"):
        return _scratch_dir() + "/" + text.replace("/", "_")
    return text.copy()


def _stated(r: CaseRecord, param: String, kind: String, v: Int) raises -> SchemaValue:
    """A function's stated refusal value read as its kind (plan.stated_case_value: kind int, value "3", the int 3)."""
    if kind == "None" or kind == "none":
        return named_none()
    var t = r.tag(v)
    if kind == "int":
        if t == ord("s"):
            return named_int(atol(String(r.text(v).strip())))
        return named_int(r.integer(v))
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
        var dtype = r.text(r.get(a, "dtype"))
        var data = r.get(a, "data")
        # THE CASE'S SHAPE WHEN IT STATES ONE (its "shape" a list, [] included; the C and Rust runners' rule), else rows
        # x cols: [] a RANK-0 array (Python's float: was a (1,) vector, so astro answered (1, 4) for (4,) and portfolio
        # read weight_bounds[0] as of length 1), [n] a vector (was rows x cols n x 1: pretokenize "data must be
        # 1-dimensional, got 2"), [r, c] a matrix, rank 3 .. 8 its elements as one vector then FunctionArray.with_shape
        # (lane thin9-g3)
        var stated = r.tag(shape) == ord("a")
        var extents = List[Int]()
        if stated and (r.size(shape) == 0 or r.size(shape) > 2):
            for e in range(r.size(shape)):  # small-loop(the array's axes)
                extents.append(r.integer(r.at(shape, e)))
        var rows: Int
        var cols: Int
        if stated and r.size(shape) == 1:
            rows = r.integer(r.at(shape, 0))
            cols = 0
        elif stated and r.size(shape) == 2:
            rows = r.integer(r.at(shape, 0))
            cols = r.integer(r.at(shape, 1))
        elif stated:
            rows = r.size(data) // 2 if dtype == "C64" or dtype == "C128" else r.size(data)  # (complex: (re, im) parts)
            cols = 0
        else:
            rows = r.integer(r.get(a, "rows"))
            cols = r.integer(r.get(a, "cols"))
        call.akeys.append(r.text(r.get(a, "key")))
        if dtype == "TEXT" or dtype == "text":
            var texts = List[String]()
            for k in range(r.size(data)):  # small-loop(the array's texts)
                texts.append(r.text(r.at(data, k)))
            call.arrays.append(FunctionArray.text(texts))
            continue
        var n = r.size(data)
        var made: FunctionArray
        if dtype == "F32":
            var xs = List[Float32](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(Float32(r.number(r.at(data, k))))
            made = FunctionArray.f32(xs^, rows, cols)
        elif dtype == "F64":
            var xs = List[Float64](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(r.number(r.at(data, k)))
            made = FunctionArray.f64(xs^, rows, cols)
        elif dtype == "I32":
            var xs = List[Int32](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(Int32(r.integer(r.at(data, k))))
            made = FunctionArray.i32(xs^, rows, cols)
        elif dtype == "I64":
            var xs = List[Int64](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(Int64(r.integer(r.at(data, k))))
            made = FunctionArray.i64(xs^, rows, cols)
        elif dtype == "U8":
            # (lane thin9-g3: the element types FunctionArray holds beside the four; were LEFT)
            var xs = List[UInt8](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(UInt8(r.integer(r.at(data, k))))
            made = FunctionArray.u8(xs^, rows, cols)
        elif dtype == "I8":
            var xs = List[Int8](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(Int8(r.integer(r.at(data, k))))
            made = FunctionArray.i8(xs^, rows, cols)
        elif dtype == "U32":
            var xs = List[UInt32](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(UInt32(r.integer(r.at(data, k))))
            made = FunctionArray.u32(xs^, rows, cols)
        elif dtype == "DATETIME_NS":
            # lane arrow-y: int64 nanoseconds since 1970, passed as datetimes (FunctionArray.datetime_ns)
            var xs = List[Int64](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(Int64(r.integer(r.at(data, k))))
            made = FunctionArray.datetime_ns(xs^, rows, cols)
        elif dtype == "BF16":
            # lane r8-cpp-rust: the case's integers are the raw bits (as the C stores them); every dtype of the format
            var xs = List[UInt16](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(UInt16(r.integer(r.at(data, k))))
            made = FunctionArray.bf16(xs^, rows, cols)
        elif dtype == "F16":
            # lane w10-glcm: a F16 case array is given as its values (widen_f16's verify-lane case); encoded once to
            # the IEEE half words FunctionArray.f16 passes (MOJOLEARN_DTYPE_F16)
            var xs = List[UInt16](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(_f16_bits(r.number(r.at(data, k))))
            made = FunctionArray.f16(xs^, rows, cols)
        elif dtype == "BOOL":
            # lane r8-cpp-rust: one byte 0 / 1 each, MOJOLEARN_DTYPE_BOOL (the C runner's form)
            var xs = List[UInt8](capacity=n)
            for k in range(n):  # small-loop(the array's elements)
                xs.append(UInt8(1) if r.integer(r.at(data, k)) != 0 else UInt8(0))
            made = FunctionArray.bools(xs^, rows, cols)
        elif dtype == "C64":
            # (wave2 w2-mojo) complex64 as the case lays it out and function_cases_load.h reads it: interleaved (re, im)
            # float32 parts, rows / cols counting elements (FunctionArray.c64; was LEFT: fft's complex inputs)
            var xs = List[Float32](capacity=n)
            for k in range(n):  # small-loop(the array's parts)
                xs.append(Float32(r.number(r.at(data, k))))
            made = FunctionArray.c64(xs^, rows, cols)
        elif dtype == "C128":
            var xs = List[Float64](capacity=n)
            for k in range(n):  # small-loop(the array's parts)
                xs.append(r.number(r.at(data, k)))
            made = FunctionArray.c128(xs^, rows, cols)
        else:
            raise Error("array of dtype " + dtype + ": FunctionArray has no such element type")
        if stated and (r.size(shape) == 0 or r.size(shape) > 2):
            made = made^.with_shape(extents)
        call.arrays.append(made^)
    return call^


def _f16_round(m: UInt64, shift: UInt64) -> UInt64:
    """`m` >> `shift` rounded to nearest, ties to even (shift 1 .. 53)."""
    var q = m >> shift
    var rem = m & ((UInt64(1) << shift) - 1)
    var half = UInt64(1) << (shift - 1)
    if rem > half or (rem == half and (q & 1) == 1):
        q += 1
    return q


def _f16_bits(v: Float64) -> UInt16:
    """The IEEE binary16 bits of `v`, rounded to nearest even from the Float64 itself (no Float32 step, so no double
    rounding); inf / nan / overflow and subnormals as IEEE says. Test data only (lane w10-glcm: a F16 case array is
    given as its values)."""
    var b = bitcast[DType.uint64](v)
    var sign = (b >> 48) & 0x8000
    var exp = Int((b >> 52) & 0x7FF)
    var man = b & 0x000FFFFFFFFFFFFF
    if exp == 0x7FF:
        return UInt16(sign | (UInt64(0x7E00) if man != 0 else UInt64(0x7C00)))
    var e = exp - 1023 + 15
    if e >= 0x1F:
        return UInt16(sign | 0x7C00)
    if e <= 0:
        if e < -10:
            return UInt16(sign)
        # a subnormal half: the 53-bit significand in units of 2^-24 (a carry to 0x400 is the smallest normal)
        return UInt16(sign | _f16_round(man | (UInt64(1) << 52), UInt64(43 - e)))
    # a normal half: exponent and the top 10 fraction bits (a carry into the exponent is right, up to inf)
    return UInt16(sign | _f16_round((UInt64(e) << 52) | man, 42))


def _same(a: Float64, b: Float64) -> Bool:
    """The same value (NaN equals NaN)."""
    return a == b or (a != a and b != b)


def _lines(texts: List[String]) -> String:
    """A TEXT output as the C runners search it (`contains` / `not_contains`): each value's NUL read as a newline, so
    every value ends in one ("x0\\nx1\\n"; was joined with no newline after the last, and every phrase ending in one
    was missing). The one rule of the function and the member cases."""
    var out = String("")
    for k in range(len(texts)):  # small-loop(the output's texts)
        out += texts[k]
        out += "\n"
    return out^


def _call_all(fid: Int, call: CaseCall) raises -> FunctionOutputs:
    """The case's call, every RESULT field read under its own name (`every_field`: an expectation names any field, as
    the C runner reads it by name: a nested output's "members.0", a per-key output's "w")."""
    return function_call_by_key(fid, call.keys, call.values, call.akeys, call.arrays, String(""), True)


def _refusal_text(fid: Int, call: CaseCall) -> String:
    """The call's refusal text ("" when it was served)."""
    try:
        _ = function_call(fid, call.keys, call.values, call.akeys, call.arrays)
    except error:
        return String(error)
    return String("")


def _refused(fid: Int, call: CaseCall, text: String, what: String) raises:
    """The call refused in exactly `text` (the one refusal compare: `_expect_text`, the estimator cases' too)."""
    _expect_text("function conformance: " + what, _refusal_text(fid, call), text)


#: the core's words for a function this library's column has no kernel for (parallel_classical on a CPU library): it
#: comes before every keyword and value check
comptime _OTHER_COLUMN_WORDS = "has no kernel on this library's column"


def _unreachable(got: String, text: String) -> Bool:
    """A refusal that stands before the one the case states, when the call has no values of a succeeding case to give
    (the Rust and C++ runners' rule): the core's order is keys, then missing required arguments, then each value; or
    the column refusal of a function this library does not run."""
    if got == text:
        return False
    return (got.find("() missing ") >= 0 and got.find(" required ") >= 0) or got.find(_OTHER_COLUMN_WORDS) >= 0


def _state_output(path: String, name: String) -> Bool:
    """Whether output `name` of `path` is a state handle (FN_STATE_HANDLE_OUTPUTS, from the manifest's "handle_family"):
    a NEW object each call, so two equal calls answer two handles."""
    var want = path + " " + name
    var rows = String(FN_STATE_HANDLE_OUTPUTS).split("\n")
    for k in range(len(rows)):  # small-loop(the handle outputs: a few)
        if String(rows[k]) == want:
            return True
    return False


def _expect(r: CaseRecord, outs: FunctionOutputs, x: Int, what: String) raises:
    """One expectation: a TEXT output value for value, else the output's rows x cols and its elements within the
    tolerance (0: the same bits; a NaN expectation met by a NaN)."""
    var name = r.text(r.get(x, "name"))
    var dtype = r.text(r.get(x, "dtype"))
    var text = r.get(x, "text")
    var contains = r.get(x, "contains")
    if text < 0 and (r.tag(contains) == ord("s") or r.tag(contains) == ord("a")):
        # lane mrun2-g3 (cases2's function-case `contains`, function_smoke.c): a TEXT output holding each phrase (its
        # values read as lines). A "nan" value below matches any NaN (`_same`), as function_smoke.c.
        var joined = _lines(outs.text(name))
        var phrases = List[String]()
        if r.tag(contains) == ord("s"):
            phrases.append(r.text(contains))
        else:
            for k in range(r.size(contains)):  # small-loop(the phrases)
                phrases.append(r.text(r.at(contains, k)))
        for k in range(len(phrases)):  # small-loop(the phrases)
            if joined.find(phrases[k]) < 0:
                raise Error("function conformance: " + what + " " + name + ": the text lacks \"" + phrases[k] + "\"")
        return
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
    if r.size(shape) >= 1:
        # rank 1 [n] (cols 0), rank 2 [r, c], rank 3 .. 8 its first extent x the product of the rest, as the RESULT's
        # sizing answers it (ResultDir.size; wave2 w2-mojo: rank > 2 was LEFT, "an expectation of rank > 2": astro's
        # quaternion stacks, kepler_propagate, pde.heat, one_hot ...); its elements are compared row-major below
        var rows = r.integer(r.at(shape, 0))
        var cols = 0
        if r.size(shape) >= 2:
            cols = 1
            for e in range(1, r.size(shape)):  # small-loop(the expectation's axes: at most 8)
                cols *= r.integer(r.at(shape, e))
        var k = outs.index(name)
        if k < 0 or not outs.present[k]:
            raise Error("function conformance: " + what + ": no output " + name)
        if outs.rows[k] != rows or outs.cols[k] != cols:
            raise Error("function conformance: " + what + " " + name + " is " + String(outs.rows[k]) + " x "
                + String(outs.cols[k]) + ", expected " + String(rows) + " x " + String(cols))
    var values = r.get(x, "values")
    var tolerance = r.number(r.get(x, "tolerance"))
    if dtype == "DATETIME_NS":
        # (wave2 w2-mojo) a datetime64[ns] output's int64 nanoseconds, exact (FunctionOutputs.words; float64 rounds
        # nanoseconds past 2**53), as function_smoke.c reads the DATETIME_NS field's int64 words
        var words = outs.words(name)
        if len(words) != r.size(values):
            raise Error("function conformance: " + what + " " + name + ": " + String(len(words)) + " datetimes, "
                + "expected " + String(r.size(values)))
        for i in range(len(words)):  # small-loop(one expectation's elements)
            var want_ns = r.integer(r.at(values, i))
            if abs(Int(words[i]) - want_ns) > Int(tolerance):
                raise Error("function conformance: " + what + " " + name + "[" + String(i) + "] = " + String(words[i])
                    + " ns, expected " + String(want_ns) + " (tolerance " + String(tolerance) + ")")
        return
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


def _twice(a: FunctionOutputs, b: FunctionOutputs, path: String, what: String) raises:
    """The same call twice: the same outputs, bit for bit; a state handle (`_state_output`: lm_corpus.prepare's corpus,
    check_cv's cv) only present in both, as Python's two calls answer two objects (the Rust runner's States rule)."""
    if len(a.names) != len(b.names):
        raise Error("function conformance: " + what + ": two calls answer " + String(len(a.names)) + " and "
            + String(len(b.names)) + " outputs")
    for k in range(len(a.names)):  # small-loop(the outputs)
        if a.present[k] != b.present[k] or len(a.values[k]) != len(b.values[k]):
            raise Error("function conformance: " + what + ": two calls differ in " + a.names[k])
        if _state_output(path, a.names[k]):
            continue
        if len(a.values[k]) == 0 and len(a.exact[k]) > 0 and a.exact[k] != b.exact[k]:
            # (wave2 w2-mojo) a datetime64[ns] output: its int64 words, no float64 values
            raise Error("function conformance: " + what + ": two calls differ in " + a.names[k])
        for i in range(len(a.values[k])):  # small-loop(one output's elements)
            if not _same(a.values[k][i], b.values[k][i]):
                raise Error("function conformance: " + what + ": two calls differ in " + a.names[k] + "["
                    + String(i) + "]")


def _left(mut left: Int, text: String):
    """A function case or check this runner cannot replay: shown (`function conformance: LEFT: <text>`) and counted in
    `left`, the run's `left X` line; never a failure (wave2 w2-mojo: was printed and counted nowhere)."""
    print("function conformance: LEFT: " + text)
    left += 1


def replay_function(r: CaseRecord, root: String, mut left: Int) raises -> Int:
    """One function record (kind X): the cases replayed (0 for a skipped function; a LEFT case or check printed and
    counted in `left`)."""
    var path = r.text(r.get(0, "function"))
    var skip = r.text(r.get(0, "skip"))
    if skip.byte_length() > 0:
        print("function conformance: skip " + path + ": " + skip)
        return 0
    var fid: Int
    try:
        fid = function_id(path)
    except:
        print("function conformance: skip " + path + ": not served by the linked core library")
        return 0
    var cases = r.get(0, "cases")
    var base = -1
    var good = List[Int]()
    var good_k = List[Int]()  # (each good case's own index, for its FAIL line)
    var refused_cases = List[Int]()  # (the refused cases whose values this runner passes)
    var other_column = 0
    for k in range(r.size(cases)):  # driver-loop: over the function's cases (each checked once)
        var c = r.at(cases, k)
        # a case of another column is not replayed (the C runner's case_skip, the Rust runner's column_matches: a
        # gpu_fast case on a CPU library); counted and printed below; an unknown column word fails the record
        var column = r.text(r.get(c, "column"))
        var here = _mc_column(column if column.byte_length() > 0 else String("any"))
        if here < 0:
            raise Error("function conformance: " + path + " case " + String(k) + ": a column word this runner does "
                + "not know: " + column)
        if here == 0:
            other_column += 1
            continue
        try:
            _ = _call_of(r, c, String(""), root)
            # (wave2 w2-mojo) a case whose values this runner passes gives the unknown keyword and the stated refusal
            # their values even when its expectation is LEFT below (rank > 2, a complex dtype): the Rust and C++
            # runners' first succeeding case (was: only a fully checked case, so astro.quaternion_to_matrix,
            # kepler_propagate, propagate_orbits, mcrisk.simulate_heston ... left their stated refusal unreached)
            if r.tag(r.get(c, "refusal")) != ord("s"):
                if base < 0:
                    base = c
            else:
                refused_cases.append(c)
            var ok = True
            var expects = r.get(c, "expect")
            for j in range(r.size(expects)):  # small-loop(the case's expectations)
                var x = r.at(expects, j)
                var dt = r.text(r.get(x, "dtype"))
                if dt.byte_length() > 0 and dt != "F32" and dt != "F64" and dt != "I32" and dt != "I64" and dt != "U8" \
                        and dt != "U32" and dt != "I8" and dt != "TEXT" and dt != "DATETIME_NS" and dt != "C64" \
                        and dt != "C128":  # (a complex output: its float64 (re, im) parts, as the expectation lists them)
                    _left(left, path + ": case " + String(k) + ": expectation of dtype " + dt
                        + ": FunctionOutputs holds float64 values")
                    ok = False
            if ok:
                good.append(c)
                good_k.append(k)
        except error:
            _left(left, path + ": case " + String(k) + ": " + String(error))
    if other_column > 0:
        print("function conformance: " + path + ": " + String(other_column) + " case(s) of another column, not "
            + "replayed on this library")
    # the values the unknown keyword and the stated refusal are given beside (the Rust and C++ runners' order): the
    # first succeeding case of this column; else a refused case of this column refused in the stated refusal's very
    # words (its values reach that check); else the verify lane's values when they make no state and take no array;
    # else none (an empty call: the core checks the keys first)
    var stated = r.get(0, "refusal")
    var stated_text = r.text(r.get(stated, "text")) if r.tag(stated) == ord("o") else String("")
    if base < 0 and stated_text.byte_length() > 0:
        for g in range(len(refused_cases)):  # small-loop(the function's refused cases)
            if r.text(r.get(refused_cases[g], "refusal")) == stated_text:
                base = refused_cases[g]
                break
    if base < 0:
        var v = r.get(0, "verify")
        # (wave2 w2-mojo) "makes" is the verify lane's LIST of states it constructs (gen_verify_table.py), never a flag:
        # read as a flag it was always false, so a verify lane making a state was taken and its `ref` values ("make:0",
        # no "kind") raised out of the record (records slm_corpus.tokenizer_for, manifold.diffusion_pseudotime). A
        # verify lane whose values this runner cannot pass is not taken either (no values: the keys checked first).
        if (v >= 0 and r.size(r.get(v, "makes")) == 0 and r.get(v, "make") < 0 and r.size(r.get(v, "arrays")) == 0
                and r.size(r.get(v, "values")) > 0):
            try:
                _ = _call_of(r, v, String(""), root)
                base = v
            except:
                pass
    var kw = _call_of(r, base, String(""), root) if base >= 0 else CaseCall()
    kw.keys.append(String("bogus"))
    kw.values.append(named_bool(True))
    var kw_got = _refusal_text(fid, kw)
    var kw_text = r.text(r.get(0, "unknown_keyword"))
    if base < 0 and _unreachable(kw_got, kw_text):
        # no values to give and a refusal before the keys' (a function this column does not run, parallel_classical on
        # a CPU library; or one that checks its required arguments first): neither check is reachable here
        _left(left, path + ": the unknown keyword and the stated refusal are not reachable without a succeeding case ("
            + kw_got + ")")
    else:
        _expect_text("function conformance: " + path + " unknown keyword", kw_got, kw_text)
        if stated_text.byte_length() > 0:
            var param = r.text(r.get(stated, "param"))
            try:
                var call = _call_of(r, base, param, root) if base >= 0 else CaseCall()
                call.keys.append(param)
                call.values.append(_stated(r, param, r.text(r.get(stated, "kind")), r.get(stated, "value")))
                var got = _refusal_text(fid, call)
                if base < 0 and _unreachable(got, stated_text):
                    # no succeeding case gives the function's other values: a missing argument is refused first
                    _left(left, path + ": its stated refusal needs values no succeeding case gives (" + got + ")")
                else:
                    _expect_text("function conformance: " + path + " stated refusal", got, stated_text)
            except error:
                if String(error).startswith("function conformance:"):
                    raise error^
                _left(left, path + ": its stated refusal: " + String(error))
    var replayed = 0
    var twice = r.flag(r.get(0, "twice"), True)
    for g in range(len(good)):  # driver-loop: over the function's cases
        var c = good[g]
        var what = path + " case " + String(good_k[g]) + " (" + r.text(r.get(c, "source")) + ")"
        var call = _call_of(r, c, String(""), root)
        var refusal = r.get(c, "refusal")
        if r.tag(refusal) == ord("s"):
            _refused(fid, call, r.text(refusal), what)
        else:
            var outs = _call_all(fid, call)
            var expects = r.get(c, "expect")
            for j in range(r.size(expects)):  # small-loop(the case's expectations)
                _expect(r, outs, r.at(expects, j), what)
            if twice:
                _twice(outs, _call_all(fid, call), path, what)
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
    var rows = r.integer(r.get(0, "rows"))
    var cols = r.integer(r.get(0, "cols"))
    var t = r.integer(r.get(0, "outputs"))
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
        if parts[j] != rows * r.integer(r.at(counts, j)):
            raise Error(what + ": part " + String(j) + " holds " + String(parts[j]) + " values")
    if r.flag(r.get(0, "whole"), True):
        var first = List[Float64](capacity=rows)
        for i in range(rows):  # small-loop(the first output's labels)
            first.append(y[i * t])
        var one = Member(est, List[String](), List[SchemaValue]())
        one.fit(f32_matrix(x, rows, cols, "X"), labels_matrix(first, rows, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN)
        _ = len(first)  # (thin-g3 audit: read through labels_matrix's view during the fit: named again, AGENTS.md part 6)
        var whole = _list_sizes(one, x, rows, cols)
        if len(whole) != 1 or whole[0] != rows * r.integer(r.at(counts, 0)):
            raise Error(what + ": one output gives " + String(len(whole)) + " parts")
    _ = len(x)  # (thin-g3 audit: read through the f32_matrix views during the calls above: named again)
    _ = base.handle  # the nested base lives as long as the META that names it
    return 1


# ---- THE ESTIMATOR CASES (kind E; lane last-g3): every case of the record through Member by name, as the C smoke's
# conformance_case + column_conformance_case (src/capi/tests/capi_smoke.c) and the Lean runner's replayCase replay it:
# the refusal by name (c_pending / unrouted), a SPEC construction, the defaults, the one parameter refusal at its stage,
# the unknown fit keyword, numeric labels predicted back with classes_, a target axis, a GPU-only fit refused on the CPU
# library, the device and mode cases of this column, the fitted digest; every fit after the case's X-less first stage
# called BY NAME (`before_fit_method`: AutoARIMA's search) with the case's fit keywords. (Was the device case alone,
# `replay_device`, deleted: its construction is the device case below, with the fit after it.)


def _case_value(r: CaseRecord, param: String, kind: String, v: Int) raises -> SchemaValue:
    """A construct value / fit keyword / refused value of its case kind (gen_member_schema.py `_construct_kind`): the
    scalars as `_stated` reads them, numbers / integers / texts tuples, an ARRAY (a vector, or rows of equal length),
    a DICT of text keys (numbers; NaN with the text beside it for a text or None value, as `_mc_dict` lays it out) or of
    numeric keys, BYTES. Raises for a kind Mojo cannot pass (the case is LEFT, printed)."""
    if kind == "numbers":
        var xs = List[Float64]()
        for i in range(r.size(v)):  # small-loop(the tuple's items)
            xs.append(r.number(r.at(v, i)))
        return named_numbers(xs)
    if kind == "integers":
        var items = r.get(v, "integers")
        var xs = List[Int64]()
        for i in range(r.size(items)):  # small-loop(the tuple's items)
            var node = r.at(items, i)
            if r.tag(node) == ord("i") and r.texts[node].byte_length() > 0:
                raise Error("an integers value " + r.texts[node] + " is beyond Int64")
            xs.append(r.ints[node] if r.tag(node) == ord("i") else Int64(Int(r.number(node))))
        return named_integers(xs, 0)
    if kind == "texts":
        var xs = List[String]()
        for i in range(r.size(v)):  # small-loop(the tuple's items)
            xs.append(r.text(r.at(v, i)))
        return named_texts(xs)
    if kind == "array":
        var xs = List[Float64]()
        var cols = 0
        for i in range(r.size(v)):  # small-loop(the array's rows or items)
            var row = r.at(v, i)
            if r.tag(row) == ord("a"):
                cols = r.size(row)
                for j in range(r.size(row)):  # small-loop(one row's values)
                    xs.append(r.number(r.at(row, j)))
            else:
                xs.append(r.number(row))
        return named_array(xs, cols)
    if kind == "numeric_dict":
        var pairs = r.get(v, "numeric_dict")
        var dict_keys = List[Float64]()
        var dict_values = List[Float64]()
        for i in range(r.size(pairs)):  # small-loop(the dict's entries)
            var kv = r.at(pairs, i)
            dict_keys.append(r.number(r.at(kv, 0)))
            dict_values.append(r.number(r.at(kv, 1)))
        return named_dict(dict_keys, dict_values)
    if kind == "dict":
        var names = List[String]()
        var numbers = List[Float64]()
        var texts = List[String]()
        var any_text = False
        var c = v + 1
        for _ in range(r.size(v)):  # small-loop(the dict's entries)
            names.append(r.keys[c].copy())
            if r.tag(c) == ord("s"):
                numbers.append(nan[DType.float64]())
                texts.append(r.text(c))
                any_text = True
            elif r.tag(c) == ord("n"):
                numbers.append(nan[DType.float64]())
                texts.append(String(""))
            else:
                numbers.append(r.number(c))
                texts.append(String(""))
            c = r.nexts[c]
        var value = SchemaValue(SCHEMA_VALUE_DICT, numbers^, 0, names^)
        if any_text:
            value.texts = texts^
        return value^
    if kind == "bytes":
        var hexes = r.get(v, "bytes")
        var items = List[List[UInt8]]()
        for i in range(r.size(hexes)):  # small-loop(the byte strings)
            items.append(_mc_hex_bytes(r.text(r.at(hexes, i))))
        return named_bytes(items)
    if kind == "int" and r.tag(v) == ord("i"):
        return named_int(r.exact_int(v))  # (exact: an int64 above 2**53 stays whole; beyond Int64 refused)
    return _stated(r, param, kind, v)


def _case_values(r: CaseRecord, entries: Int, skip: String, mut keys: List[String],
                 mut values: List[SchemaValue]) raises:
    """A list of {param, kind, value} entries (the construct values, the fit keywords) by name, but `skip`."""
    for i in range(r.size(entries)):  # small-loop(the case's values)
        var e = r.at(entries, i)
        var p = r.text(r.get(e, "param"))
        if p == skip:
            continue
        values.append(_case_value(r, p, r.text(r.get(e, "kind")), r.get(e, "value")))
        keys.append(p^)


def _case_made(r: CaseRecord, name: String, param: String, value: SchemaValue, given: Bool) raises -> Member:
    """The case's estimator by name with its construct values; `given`: `param` set to `value` (replacing the case's)."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    _case_values(r, r.get(0, "construct"), param if given else String(""), keys, values)
    if given:
        keys.append(param.copy())
        values.append(value.copy())
    return Member(name, keys^, values^)


def _make_refusal(r: CaseRecord, name: String, param: String, value: SchemaValue) -> String:
    """The construction's refusal text with `param` = `value` ("" when it was made)."""
    try:
        var made = _case_made(r, name, param, value, True)
        _ = made.handle  # (freed here: the construction is the case)
    except error:
        return String(error)
    return String("")


def _expect_text(what: String, got: String, want: String) raises:
    """A refusal in the core's exact words (capi_smoke.c EXPECT_TEXT: the whole text); `got` "" when it was served."""
    if got != want:
        if got.byte_length() == 0:
            raise Error(what + ": served, want the refusal \"" + want + "\"")
        raise Error(what + ": refused with \"" + got + "\", want \"" + want + "\"")


struct CaseFit(Movable):
    """The case's fit as its fit takes it (capi_smoke.c `case_fit_of`): the buffers (X or a column of ones, the
    fixture's float y and class codes, the (code, y) pairs) and the views into them, the class count, the fit's
    keywords, and the X-less first stage's method name ("" none). The views read the Lists' heap storage, which a move
    of this struct does not move."""

    var xs: List[Float32]
    var fy: List[Float32]
    var codes: List[Int32]
    var pairs: List[Float32]
    var x: MemberMatrix
    var y: MemberMatrix
    var classes: Int
    var rows: Int
    var before: String
    var keys: List[String]
    var values: List[SchemaValue]

    def __init__(out self):
        self.xs = List[Float32]()
        self.fy = List[Float32]()
        self.codes = List[Int32]()
        self.pairs = List[Float32]()
        self.x = MemberMatrix()
        self.y = MemberMatrix()
        self.classes = 0
        self.rows = 0
        self.before = String("")
        self.keys = List[String]()
        self.values = List[SchemaValue]()


def _method_words(cls: String, method: String) raises -> List[Int]:
    """[op, query, inputs] of method `method` of `cls` (mojolearn_estimator_method; an unknown one refused in Python's
    AttributeError words)."""
    var words = Array[Int64, 3](fill=Int64(-1))
    var at = Int(words.unsafe_ptr())
    var cls_c = c_text(cls)
    var name_c = c_text(method)
    capi_check(mojolearn_estimator_method(Int(cls_c.unsafe_ptr()), Int(name_c.unsafe_ptr()), -1, 0, 0, 0, at, 0,
                                          at + 16, 0, 0, 0, at + 8))
    _ = len(cls_c)
    _ = len(name_c)
    var out: List[Int] = [Int(words[0]), Int(words[1]), Int(words[2])]
    return out^


def _case_fit(r: CaseRecord, fixtures: CaseRecord, name: String) raises -> CaseFit:
    """capi_smoke.c `case_fit_of`, rule for rule, from the fit's inputs (no estimator name read): y the codes (and the
    fixture's class count) or the float y; a label-only fit without X; "label_counts" X a column of ones; an X-less fit
    of a float y one series 1 x rows; a fit of no data none; the "series_times" fixture's y one series; "y_column" no X,
    y rows x 1; "y_pairs" y rows x 2 (code, y); a rank-3 X n x cols x 1 (`steps` cols), "epochs" n x 1 x cols."""
    var fx_name = r.text(r.get(0, "fixture"))
    if fx_name.byte_length() == 0:
        fx_name = String("shared")
    var fx = fixtures.get(0, fx_name)
    if fx < 0:
        raise Error("no fixture " + fx_name + " in the case file")
    var f = CaseFit()
    f.rows = Int(fixtures.number(fixtures.get(fx, "rows")))
    var cols = Int(fixtures.number(fixtures.get(fx, "cols")))
    var node = fixtures.get(fx, "x")
    for i in range(fixtures.size(node)):  # small-loop(the fixture's X)
        f.xs.append(Float32(fixtures.number(fixtures.at(node, i))))
    node = fixtures.get(fx, "y")
    for i in range(fixtures.size(node)):  # small-loop(the fixture's y)
        f.fy.append(Float32(fixtures.number(fixtures.at(node, i))))
    node = fixtures.get(fx, "y_codes")
    for i in range(fixtures.size(node)):  # small-loop(the fixture's codes)
        f.codes.append(Int32(Int(fixtures.number(fixtures.at(node, i)))))
    var inputs = _method_words(name, String("fit"))[2]
    var form = r.text(r.get(0, "fit_form"))
    var has_x = (inputs & SCHEMA_INPUT_X) != 0
    var has_y = (inputs & SCHEMA_INPUT_Y) != 0
    var has_codes = (inputs & SCHEMA_INPUT_Y_CODES) != 0
    var no_x = (inputs & SCHEMA_INPUT_NO_X) != 0
    var x_form = 1  # 0 none, 1 the fixture's X, 2 a column of ones
    var y_form = 0  # 0 none, 1 the codes, 2 the float y, 3 the pairs
    var y_rows = f.rows
    var y_cols = 1
    if has_codes:
        y_form = 1
        f.classes = Int(fixtures.number(fixtures.get(fx, "classes")))
    elif has_y:
        y_form = 2
    if no_x and not has_x and has_codes:
        x_form = 0
    if form == "label_counts":
        x_form = 2
    if no_x and not has_x and has_y and not has_codes:
        x_form = 0
        y_rows = 1
        y_cols = f.rows
    if no_x and not has_x and not has_y and not has_codes:
        x_form = 0
        y_form = 0
    if has_x and has_y and not has_codes and fx_name == "series_times":
        y_rows = 1
        y_cols = f.rows
    if form == "y_column":
        x_form = 0
        y_form = 2
        y_rows = f.rows
        y_cols = 1
        f.classes = 0
    elif form == "y_pairs":
        for i in range(f.rows):  # small-loop(the fixture's rows)
            f.pairs.append(Float32(f.codes[i]))
            f.pairs.append(f.fy[i])
        y_form = 3
        y_rows = f.rows
        y_cols = 2
        f.classes = 0
    if x_form == 2:
        f.xs = List[Float32](length=f.rows, fill=1.0)
        cols = 1
    if x_form > 0:
        f.x = MemberMatrix(Int(f.xs.unsafe_ptr()), f.rows, cols, MEMBER_F32)
        if (inputs & SCHEMA_INPUT_X3) != 0:
            f.x.steps = 1 if form == "epochs" else cols
    if y_form == 1:
        f.y = MemberMatrix(Int(f.codes.unsafe_ptr()), y_rows, y_cols, MEMBER_I32)
    elif y_form == 2:
        f.y = MemberMatrix(Int(f.fy.unsafe_ptr()), y_rows, y_cols, MEMBER_F32)
    elif y_form == 3:
        f.y = MemberMatrix(Int(f.pairs.unsafe_ptr()), y_rows, y_cols, MEMBER_F32)
    # the X-less first stage by its method name (the C smoke runs its op): a case that states one names it
    # (`replay_estimator` fails a case that states a first stage and names no method, before this)
    if r.tag(r.get(0, "before_fit")) == ord("s"):
        f.before = r.text(r.get(0, "before_fit_method"))
    _case_values(r, r.get(0, "fit_keywords"), String(""), f.keys, f.values)
    return f^


def _fit_case(mut m: Member, mut f: CaseFit, bogus: Bool) -> String:
    """`_fit_y` of the case's own y and class count (copied first: `f` is passed mutably beside them)."""
    var y = f.y
    var classes = f.classes
    return _fit_y(m, f, y, classes, bogus)


def _fit_y(mut m: Member, mut f: CaseFit, y: MemberMatrix, classes: Int, bogus: Bool) -> String:
    """capi_smoke.c `case_fit_call`: the case's first stage by name (op and query from the C entry; a PARTIAL_FIT
    through the fit entry, X-less and keyword-free), then the fit of X and `y` with the case's fit keywords (and the
    unknown keyword `bogus`=True when `bogus`). "" when served, else the refusal text."""
    var text = String("")
    if bogus:
        f.keys.append(String("bogus"))
        f.values.append(named_bool(True))
    try:
        if f.before.byte_length() > 0:
            var words = _method_words(m.estimator(), f.before)
            if words[0] == MEMBER_OP_PARTIAL_FIT:
                m.partial_fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), 0, List[String](), List[SchemaValue]())
            else:
                _ = m.call_result(words[0], words[1], MemberMatrix(), MemberMatrix(), MemberMatrix(), List[String](),
                                  List[SchemaValue]())
        m.fit(f.x, y, MemberMatrix(), classes, f.keys, f.values)
    except error:
        text = String(error)
    if bogus:
        _ = f.keys.pop()
        _ = f.values.pop()
    _ = len(f.xs)  # (read through the views during the calls above: named again, AGENTS.md part 6)
    _ = len(f.fy)
    _ = len(f.codes)
    _ = len(f.pairs)
    return text^


def _column_case(r: CaseRecord, name: String, mut f: CaseFit, node: Int, on: Int) raises:
    """One column case (gen_member_schema.py `column_cases`): `node` the record's "device" / "mode" entry, `on` this
    column's side of it. Served (a GPU library forwards device='cpu' to the CPU library beside it; a fast library
    forwards numeric_mode='identical'): made and fitted. Else refused at its stage in the core's words."""
    var param = r.text(r.get(node, "param"))
    var asked = r.text(r.get(on, "value"))
    var what = name + ": " + param + "='" + asked + "'"
    var value = named_text(asked)
    if r.flag(r.get(on, "served"), False):
        var got = _made_fit_refusal(r, name, param, value, f)
        if got.byte_length() > 0:
            raise Error(what + " is served on this column, refused: " + got)
        return
    var want = r.text(r.get(on, "text"))
    if r.text(r.get(node, "stage")) == "construct":
        _expect_text(what, _make_refusal(r, name, param, value), want)
        return
    _expect_text(what, _made_fit_refusal(r, name, param, value, f), want)


def _made_fit_refusal(r: CaseRecord, name: String, param: String, value: SchemaValue, mut f: CaseFit) -> String:
    """The refusal of the case's estimator made with `param` = `value` and fitted ("" when both were served): a
    refusal at its construction counts with its text, as the Rust, R, C++ and Julia replays take make and fit as one
    step (adapters-fix G2: on a CPU library the core refuses device='gpu' already at construction, a fit-stage case
    included: GEE, MixedLM, MixedGLM raised it bare from the make, FAIL E 178-180). The one make-then-fit of a fit-stage
    refusal and a column case."""
    var m: Member
    try:
        m = _case_made(r, name, param, value, True)
    except error:
        return String(error)
    return _fit_case(m, f, False)


def replay_estimator(r: CaseRecord, fixtures: CaseRecord, cpu_column: Bool, fast_column: Bool) raises -> Int:
    """One estimator record (kind E), every case of it (module note above): 1 replayed, 0 LEFT or skipped (a line
    printed). Raises at the first difference."""
    var name = r.text(r.get(0, "name"))
    var skip = r.text(r.get(0, "skip"))
    if skip == "c_pending" or skip == "unrouted":
        # refused by name at its construction, before any parameter check: that refusal is the whole case
        var made_it = True
        try:
            var made = Member(name, List[String](), List[SchemaValue]())
            _ = made.handle
        except:
            made_it = False
        if made_it:
            raise Error(name + ": made by name, though the case says it is refused by name (" + skip + ")")
        return 1
    if skip == "nested" or skip == "own_smoke":
        print("estimator conformance: SKIP " + name + ": " + skip + " (a META's or a no-fit estimator's own part tests "
            + "it, as the C smoke skips it)")
        return 0
    var none = named_none()
    try:
        var defaults = _case_made(r, name, String(""), none, False)
        _ = defaults.handle  # the defaults, with the case's construct values (freed here)
    except error:
        if String(error).startswith(_MOJO_API_WORDS) or String(error).find("this runner does not read") >= 0:
            print("estimator conformance: LEFT: " + name + ": " + String(error))
            return 0
        raise Error(name + ": made with its defaults, refused: " + String(error))
    if skip == "spec":
        return 1  # a SPEC estimator's case is its construction by name with its construct values
    if r.tag(r.get(0, "before_fit")) == ord("s") and r.text(r.get(0, "before_fit_method")).byte_length() == 0:
        raise Error(name + ": the case states a first stage and names no method (`before_fit_method`): the case file is "
            + "older than the runner")
    var f = CaseFit()
    try:
        f = _case_fit(r, fixtures, name)
    except error:
        print("estimator conformance: LEFT: " + name + ": " + String(error))
        return 0
    if r.flag(r.get(0, "gpu_only"), False) and cpu_column:
        # kernels on a GPU column only (the case's gpu_only; IVFIndex was, until lane nf-pa served its CPU build): made on the CPU library, its fit refused ("needs a GPU"), nothing after
        var g = _case_made(r, name, String(""), none, False)
        var got = _fit_case(g, f, False)
        if got.find("needs a GPU") < 0:
            raise Error(name + " on a CPU library: its fit gave \"" + got + "\", not the needs-a-GPU refusal")
        return 1
    # the one refusal, at its stage, with the exact text (none for a no_refusal estimator)
    var refusal = r.get(0, "refusal")
    if refusal >= 0:
        var param = r.text(r.get(refusal, "param"))
        var want = r.text(r.get(refusal, "text"))
        var value = named_none()
        var readable = True
        try:
            value = _case_value(r, param, r.text(r.get(refusal, "kind")), r.get(refusal, "value"))
        except error:
            readable = False
            print("estimator conformance: LEFT: " + name + " refusal: " + String(error))
        if readable:
            var what = name + ": refuses " + param + " at its stage"
            if r.text(r.get(refusal, "stage")) == "construct":
                _expect_text(what, _make_refusal(r, name, param, value), want)
            else:
                _expect_text(what, _made_fit_refusal(r, name, param, value, f), want)
    # an unknown fit keyword, refused with Python's words before anything is read
    var m = _case_made(r, name, String(""), none, False)
    _expect_text(name + ": an unknown fit keyword", _fit_case(m, f, True),
                 r.text(r.get(0, "unknown_keyword")))
    # numeric labels (the codes x 10, float64): predicted back as labels, classes_ [0, 10] float64
    if r.flag(r.get(0, "labels"), False):
        var labels = List[Float64](capacity=f.rows)
        for i in range(f.rows):  # small-loop(the fixture's rows)
            labels.append(10.0 * Float64(f.codes[i]))
        var labels_y = MemberMatrix(Int(labels.unsafe_ptr()), f.rows, 1, MEMBER_F64)
        var got = _fit_y(m, f, labels_y, MEMBER_CLASSES_LABELS, False)
        _ = len(labels)  # (read through the view during the fit: named again)
        if got.byte_length() > 0:
            raise Error(name + ": a fit on numeric labels refused: " + got)
        var predicted = List[Float64](length=f.rows, fill=-1.0)
        _ = m.apply(MEMBER_OP_PREDICT, f.x, MemberMatrix(Int(predicted.unsafe_ptr()), f.rows, 1, MEMBER_F64))
        _ = len(f.xs)
        for i in range(f.rows):  # small-loop(the fixture's rows)
            if predicted[i] != 0.0 and predicted[i] != 10.0:
                raise Error(name + ": labelled predict row " + String(i) + ": " + String(predicted[i]))
        var classes = m.attribute_stored("classes_")
        var values = m.attribute_as_f64("classes_")
        if classes.dtype != MEMBER_F64 or len(values) != 2 or values[0] != 0.0 or values[1] != 10.0:
            raise Error(name + ": classes_ of numeric labels is not [0, 10] float64")
    # a target axis: two targets (y and 2 y), predicted as two columns
    var targets = r.integer(r.get(0, "targets"))
    if targets > 0:
        var y2 = List[Float32](capacity=2 * f.rows)
        for i in range(f.rows):  # small-loop(the fixture's rows)
            y2.append(f.fy[i])
            y2.append(2.0 * f.fy[i])
        var targets_y = MemberMatrix(Int(y2.unsafe_ptr()), f.rows, targets, MEMBER_F32)
        var got = _fit_y(m, f, targets_y, 0, False)
        _ = len(y2)  # (read through the view during the fit: named again)
        if got.byte_length() > 0:
            raise Error(name + ": a fit of " + String(targets) + " targets refused: " + got)
        # predict's width where the core has predict (adapters-fix C3: `targets` says the fit takes a target axis;
        # UMAP's supervised fit does and has no predict, as in Python: FAIL E 177 "a UMAP member has no predict"; the
        # C++, Rust, Go and Julia replays ask the core for the method first)
        var has_predict = True
        try:
            _ = _method_words(name, String("predict"))
        except:
            has_predict = False
        if has_predict:
            var sized = m.outputs(MEMBER_OP_PREDICT, -1, 0, f.x.cols, targets)
            if sized[1] != targets:
                raise Error(name + ": predict width " + String(sized[1]) + " (expected " + String(targets) + ")")
    # the device case of THIS column (a GPU library serves device='cpu'; the CPU library refuses device='gpu')
    var d = r.get(0, "device")
    if d >= 0:
        var on = r.get(d, String("on_cpu") if cpu_column else String("on_gpu"))
        if on >= 0:
            _column_case(r, name, f, d, on)
    # the mode case: a fast library's side is the case's `on_fast`; an identical library answers 'fast'
    var md = r.get(0, "mode")
    if md >= 0:
        var on_fast = r.get(md, "on_fast")
        if fast_column and on_fast >= 0:
            _column_case(r, name, f, md, on_fast)
        elif not fast_column:
            var param = r.text(r.get(md, "param"))
            var fm = _case_made(r, name, param, named_text(String("fast")), True)
            var got = _fit_case(fm, f, False)
            if got.byte_length() > 0:
                raise Error(name + ": " + param + "='fast' on an identical library refused: " + got)
    # the fitted digest (an identical column: 64 hex digits)
    if r.flag(r.get(0, "digest"), False) and not fast_column:
        var dm = _case_made(r, name, String(""), none, False)
        var got = _fit_case(dm, f, False)
        if got.byte_length() > 0:
            raise Error(name + ": its fit for the digest refused: " + got)
        var digest = dm.digest()
        if digest.byte_length() != 64:
            raise Error(name + ": digest " + digest)
    return 1


# ---- THE MEMBER CASES (kind M; lane mrun-g3, 2026-12-09): the C interpreter src/capi/tests/member_cases_run.h (its
# function named beside each piece below) through the Mojo API's PUBLIC `Member`: made by name (mc_make), a method by
# its schema words (mc_method: `fit` / `partial_fit`; a fit output kept as a RESULT `fit_result`, else written into the
# core-sized dst `fit_output`; a method with an array block `call_admit_arrays`, X / y / sample_weight beside it and
# block arrays of any rank; any other `call_result`, every output kept by the core), `attribute` (mc_attribute_field:
# `attribute_stored`, its dtype answered), `save` + `Member.format`, `Member.load`, `clone`, `set_params`, `digest`.
# No per-case code (docs/plans/CONFORMANCE_MEMBER_CASES.md). Every expectation word the C implements is implemented
# with its meaning; nothing is skipped (lane mojo-fix closed the two SKIP forms: an attribute's dtype, and X beside a
# block or a block array above rank 2). A failure prints `FAIL member case <lane>.<name> call <k> (<op>): ...`; the run raises after the counts when any case
# failed. Serial by nature: one case's calls are one walk of its states (the cases are independent records).
# (Lane mojo-audit, after mojo-over-c: a method's words come from the C entries mojolearn_estimator_method / _output, as
# the C runner reads them, and a RESULT's fields are read by name through mojolearn_result_get / _shape: NamedOutputs
# holds a RESULT handle now, no `fields` list.)
# VERSION 2 (lane mrun2-g3; docs/plans/CONFORMANCE_MEMBER_CASES.md section 8; the C reference's function named beside
# each piece): the words check (mc_word_known), a public function (mc_function: the C entries, every array in the block
# at its rank), a handle attribute's RESULT (Member.attribute_result), the training digest, get_param's five words (the
# C entry, as mc_call), a framework make (mojolearn_estimator_new_framework, the state adopted by Member), state outputs
# taken as states (mc_take_states), values and construct values of states (ref, refs), dicts, arrays and earlier
# outputs (from), arrays as IEEE words (bits), a fill rule (mc_fill_bytes) or a reshape, an expectation's view
# (mc_view_of: at / row / col, apply) and the other side of a relation (mc_other_side), or_served, contains_all, hex
# files. An output's `positions` mark (core8) asks a 1-based language to shift its expected values; Mojo's index base
# is 0, so it shifts nothing here.

comptime MC_OK = 0
comptime MC_REFUSED = 1
comptime MC_BROKEN = 2
#: the Mojo API's own argument refusal (mojo_api/member.mojo `mojo_api_error`): the runner's problem, never the core's
comptime _MOJO_API_WORDS = "ValueError: mojolearn Mojo API: "


struct MField(Copyable, Movable):
    """One output read as data (mc_field): its dtype (MEMBER_* / CAPI_DTYPE_TEXT; -1 not answered: an attribute read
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
    # version 2 (mc_function): the function's visible scalar outputs, the first `n_scalar` fields (the RESULT's fields
    # follow them): "" reads the one scalar when the RESULT holds no field
    var n_scalar: Int

    def __init__(out self):
        self.fields = List[MField]()
        self.value = nan[DType.float64]()
        self.method = False
        self.bytes = List[UInt8]()
        self.n_scalar = 0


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
    backward), its failure count, and where it is."""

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


def _mc_int(r: CaseRecord, node: Int) raises -> Int:
    """cr_integer (an int beyond Int64 refused in words, as cr_integer does)"""
    var t = r.tag(node)
    if t == ord("i"):
        return r.exact_int(node)
    if t == ord("t"):
        return 1
    if t == ord("f") or t == ord("n"):
        return 0
    return Int(r.number(node))


def _mc_column(word: String) -> Int:
    """mc_column_matches: 1 this library's column, 0 another, -1 a word this runner does not know (the case fails).
    The column is the linked library's (mojolearn_core_column, one call per case that names one; lane mojo-link-c: was
    the compiled-in core/member_route_rule.mojo MEMBER_ROUTE_*)."""
    var column: List[Int]
    try:
        column = core_column()
    except:
        return -1  # (the library refused to say its column: the case fails)
    var gpu = column[0] == DEVICE_GPU
    var fast = column[2] == MODE_FAST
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
        good = gpu and fast and (column[1] == VENDOR_CUDA or column[1] == VENDOR_HIP)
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
    return _scratch_dir()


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
        return CAPI_DTYPE_TEXT
    if word == "BOOL":
        return MEMBER_BOOL
    if word == "DATETIME_NS":  # (lane arrow-y: int64 nanoseconds, 8 bytes)
        return MEMBER_DATETIME_NS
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
    if dtype == MEMBER_I64 or dtype == MEMBER_ESTIMATOR or dtype == MEMBER_DATETIME_NS:  # (version 2: a state handle field, int64 words)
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


# ---- version 2 (lane mrun2-g3): stored words, hexadecimal words, fill rules


# (lane mojo-link-c: `_mc_elem_bytes`, mc_element_bytes over the core's member_dtype_bytes with the state handle word
# added, is mojo_api/values.mojo `dtype_bytes`, the adapter's one dtype table, which answers that word's 8 itself)


def _mc_part_bytes(dtype: Int) -> Int:
    """The bytes of one stored PART: a complex dtype's re or im, any other dtype's element."""
    if dtype == MEMBER_C64:
        return 4
    if dtype == MEMBER_C128:
        return 8
    return dtype_bytes(dtype)


def _mc_word(f: MField, i: Int) -> Int64:
    """mc_word: element `i` of a field as an exact int64 (a handle, a family, a tensor id: never through a float64 when
    stored as int64)."""
    if (f.dtype == MEMBER_I64 or f.dtype == MEMBER_ESTIMATOR) and i >= 0 and (i + 1) * 8 <= len(f.raw):
        return f.raw.unsafe_ptr().bitcast[Int64]()[i]
    if i >= 0 and i < len(f.values):
        return Int64(Int(f.values[i]))
    return Int64(0)


def _mc_hex_ok(word: String, digits: Int) -> Bool:
    """A `bits` word of exactly `digits` hexadecimal digits (mc_bits_bytes' check)."""
    var b = word.as_bytes()
    if len(b) != digits or digits == 0:
        return False
    for k in range(len(b)):  # small-loop(one word's digits)
        var ch = Int(b[k])
        var good = (ch >= ord("0") and ch <= ord("9")) or (ch >= ord("a") and ch <= ord("f")) or (
            ch >= ord("A") and ch <= ord("F"))
        if not good:
            return False
    return True


def _mc_hex_u64(word: String) -> UInt64:
    """A checked `bits` word's value, most significant digit first."""
    var b = word.as_bytes()
    var u = UInt64(0)
    for k in range(len(b)):  # small-loop(one word's digits)
        u = (u << UInt64(4)) | UInt64(_hex(Int(b[k])))
    return u


def _mc_hex_bytes(text: String) -> List[UInt8]:
    """Version 2 `hex` (mc_files): a case file's bytes, two hexadecimal digits a byte."""
    var b = text.as_bytes()
    var out = List[UInt8](capacity=len(b) // 2)
    for k in range(len(b) // 2):  # small-loop(one file's bytes)
        out.append(UInt8(_hex(Int(b[2 * k])) * 16 + _hex(Int(b[2 * k + 1]))))
    return out^


def _mc_bits_bytes(r: CaseRecord, node: Int, size: Int, n: Int, key: String) raises -> List[UInt8]:
    """Version 2 `bits` (mc_bits_bytes): n words of 2 x size digits, each into its part's bytes in the host's (little-
    endian) order, the order the library reads."""
    if r.size(node) != n or size < 1 or size > 8:
        raise Error("array " + key + ": its bits hold " + String(r.size(node)) + " words of " + String(size)
            + " bytes, its shape needs " + String(n))
    var buf = List[UInt8](length=max(n * size, 1), fill=0)
    for i in range(n):  # small-loop(the array's words)
        var word = r.text(r.at(node, i))
        if not _mc_hex_ok(word, 2 * size):
            raise Error("array " + key + ": its bits word " + word + " is not " + String(2 * size) + " hexadecimal digits")
        var u = _mc_hex_u64(word)
        for b in range(size):  # small-loop(one word's bytes)
            buf[i * size + b] = ((u >> UInt64(8 * b)) & UInt64(255)).cast[DType.uint8]()
    return buf^


def _mc_store(mut buf: List[UInt8], dtype: Int, i: Int, d: Float64, w: Int):
    """mc_store: element (a complex dtype's part) `i` of `dtype` from `d` (a float dtype) or `w` (an integer dtype; BF16
    its bits)."""
    var p = buf.unsafe_ptr()
    if dtype == MEMBER_F32 or dtype == MEMBER_C64:
        p.bitcast[Float32]()[i] = Float32(d)
    elif dtype == MEMBER_F64 or dtype == MEMBER_C128:
        p.bitcast[Float64]()[i] = d
    elif dtype == MEMBER_I32:
        p.bitcast[Int32]()[i] = Int32(w)
    elif dtype == MEMBER_U32:
        p.bitcast[UInt32]()[i] = UInt32(w)
    elif dtype == MEMBER_I64 or dtype == MEMBER_DATETIME_NS:
        p.bitcast[Int64]()[i] = Int64(w)
    elif dtype == MEMBER_BF16:
        p.bitcast[UInt16]()[i] = UInt16(w)
    elif dtype == MEMBER_I8:
        p.bitcast[Int8]()[i] = Int8(w)
    else:
        p[i] = UInt8(w)  # U8, BOOL


def _mc_fill(r: CaseRecord, fill: Int, dtype: Int, n: Int, key: String) raises -> List[UInt8]:
    """Version 2 `fill` (mc_fill_bytes; docs/plans/CONFORMANCE_MEMBER_CASES.md 8.2): n elements of `dtype` generated by
    the record's rule. Every operation is its own statement (rounded on its own: no fused multiply-add), so every
    language makes the same words."""
    var rule = r.text(r.get(fill, "rule"))
    var real = dtype == MEMBER_F32 or dtype == MEMBER_F64
    var start = r.number(r.get(fill, "start"))
    var step = r.number(r.get(fill, "step"))
    var stop = r.number(r.get(fill, "stop"))
    var lo = r.number(r.get(fill, "lo"))
    var hi = r.number(r.get(fill, "hi"))
    var values = r.get(fill, "values")
    var count = r.size(values)
    var times = _mc_int(r, r.get(fill, "times"))
    var x = _mc_int(r, r.get(fill, "seed"))
    var size = _mc_part_bytes(dtype)
    if size < 1:
        raise Error("array " + key + ": a fill of a dtype this runner does not know")
    var buf = List[UInt8](length=max(n * size, 1), fill=0)
    var d = Float64(0.0)
    if rule == "linspace" and n > 1:
        var span = stop - start
        d = span / Float64(n - 1)
    for i in range(n):  # the array's generated elements (at most 1,048,576 a case), once
        var v = Float64(0.0)
        var w = 0
        var exact = False
        if rule == "arange":
            var p = Float64(i) * step
            v = start + p
        elif rule == "linspace":
            var p = Float64(i) * d
            v = stop if (i == n - 1 and n > 1) else start + p
        elif rule == "lcg":
            x = (48271 * x) % 2147483647  # exact in an Int (and in a float64: below 2**47)
            if real:
                var u = Float64(x) / 2147483647.0
                var span = hi - lo
                var p = span * u
                v = lo + p
            else:
                var ilo = Int(lo)
                var ihi = Int(hi)
                w = ilo + x % (ihi - ilo + 1)
                v = Float64(w)
                exact = True
        elif rule == "tile" and count > 0:
            v = r.number(r.at(values, i % count))
        elif rule == "repeat" and count > 0 and times > 0:
            v = r.number(r.at(values, (i // times) % count))
        else:
            raise Error("array " + key + ": a fill rule this runner does not know (" + rule + ")")
        if not exact:
            w = Int(v)
        _mc_store(buf, dtype, i, v, w)
    return buf^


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
    f.dtype = CAPI_DTYPE_TEXT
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
    if m.dtype == CAPI_DTYPE_TEXT:
        m.is_text = True
        m.raw = result_text_bytes(result, name)
        if len(m.raw) > 0:
            m.texts = text_values(m.raw)
        _ = len(key)
        return m^
    var nb = count * dtype_bytes(m.dtype)  # (version 2: a state handle field's int64 words too)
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
            # (version 2, mc_read_quiet: a function's one scalar output when its RESULT holds no field; else the
            # RESULT's one field)
            if o.n_scalar == 1 and len(o.fields) == 1:
                return o.fields[0].copy()
            if o.n_scalar > 0 and len(o.fields) - o.n_scalar == 1:
                return o.fields[o.n_scalar].copy()
            if len(o.fields) == 0:
                return _mc_scalar(String("value"), o.value)
            if len(o.fields) != 1 or o.n_scalar > 0:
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


def _mc_refs(c: MCase, r: CaseRecord, refs: Int, names: Int, what: String) raises -> SchemaValue:
    """Version 2 `refs` (mc_ref_handles, mc_joined): an ESTIMATOR_LIST of the states the refs name ("drop" /
    "passthrough": MOJOLEARN_HANDLE_DROP -1 / _PASSTHROUGH -2) and its names (none: a plain list)."""
    var handles = List[Int64]()
    for k in range(r.size(refs)):  # small-loop(the list's members)
        var ref_name = r.text(r.at(refs, k))
        if ref_name == "drop":
            handles.append(Int64(-1))
        elif ref_name == "passthrough":
            handles.append(Int64(-2))
        else:
            var s = _mc_state(c, ref_name)
            if s < 0:
                raise Error(what + ": refs: " + ref_name + " is no state of this case")
            handles.append(Int64(c.states[s].handle))
    var listed = List[String]()
    for k in range(r.size(names)):  # small-loop(the list's names)
        listed.append(r.text(r.at(names, k)))
    return SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, handles^, listed^)


def _mc_dict(r: CaseRecord, e: Int) -> SchemaValue:
    """Version 2 `dict` (mc_value_dict): MOJOLEARN_VALUE_DICT as capi/mojolearn_core.h lays it out (mojo_api/capi_pack
    CNamed.add): text keys and the values (a text value's number "nan", its text after the record separator when any
    value is a text); numeric keys: the keys then the values."""
    var keys = r.get(e, "dict_keys")
    var numbers = r.get(e, "dict_numbers")
    var texts = r.get(e, "dict_texts")
    var n = r.size(keys)
    var both = List[Float64]()
    var numeric = r.flag(r.get(e, "numeric_keys"), False)
    if numeric:
        for k in range(n):  # small-loop(the dict's keys)
            both.append(_number_word(r.text(r.at(keys, k))))
    for k in range(r.size(numbers)):  # small-loop(the dict's values)
        both.append(r.number(r.at(numbers, k)))
    if numeric:
        return SchemaValue(SCHEMA_VALUE_DICT, both^, 0, List[String]())
    var names = List[String]()
    for k in range(n):  # small-loop(the dict's keys)
        names.append(r.text(r.at(keys, k)))
    var value = SchemaValue(SCHEMA_VALUE_DICT, both^, 0, names^)
    var any_text = False
    for k in range(r.size(texts)):  # small-loop(the dict's values)
        if r.text(r.at(texts, k)).byte_length() > 0:
            any_text = True
    if any_text:
        for k in range(r.size(texts)):  # small-loop(the dict's values)
            value.texts.append(r.text(r.at(texts, k)))
    return value^


def _mc_values(c: MCase, r: CaseRecord, node: Int, mut keys: List[String], mut values: List[SchemaValue]) raises:
    """mc_values (mc_values_h): a call's values (normalized: key, kind, number, integer, text, tuple, texts, integers,
    ref) by name; a ref is the state made earlier (its estimator value). Version 2: kind "estimators" (refs), "dict",
    "array" (array_value: MOJOLEARN_VALUE_ARRAY, cols 0 a vector), and `from` (an earlier output read as a value: int /
    float its first element, integers its elements as exact int64, tensors the ids as the Mojo API's tensor list,
    `named_tensors`)."""
    for i in range(r.size(node)):  # small-loop(the call's values)
        var v = r.at(node, i)
        var key = r.text(r.get(v, "key"))
        var kind = r.text(r.get(v, "kind"))
        keys.append(key.copy())
        var source = r.text(r.get(v, "from"))
        if source.byte_length() > 0:
            var f = _mc_read_ref(c, source)
            var words = List[Int64]()
            for k in range(len(f.values)):  # small-loop(the output's elements, once per value)
                words.append(_mc_word(f, k))
            if (kind == "int" or kind == "float") and len(f.values) < 1:
                raise Error("value " + key + ": " + source + " holds no element")
            if kind == "int":
                values.append(named_int(Int(words[0])))
            elif kind == "float":
                values.append(named_float(f.values[0]))
            elif kind == "integers":
                values.append(named_integers(words, 0))
            elif kind == "tensors":
                values.append(named_tensors(words))
            else:
                raise Error("value " + key + ": a from value of kind " + kind + " this runner does not know")
        elif kind == "estimators":
            values.append(_mc_refs(c, r, r.get(v, "refs"), r.get(v, "names"), "value " + key))
        elif kind == "dict":
            values.append(_mc_dict(r, v))
        elif kind == "array":
            var t = r.get(v, "tuple")
            var items = List[Float64]()
            for k in range(r.size(t)):  # small-loop(the value's elements)
                items.append(r.number(r.at(t, k)))
            values.append(named_array(items, _mc_int(r, r.get(v, "cols"))))
        elif kind == "int":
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
    """cr_construct_values (mc_construct): construct values in the E records' form ({param, kind, value, cols}); version
    2: kinds estimator (ref), estimators (refs, names), dict, integers / texts, and a 1-D array (vector, cols 0). A
    construction with a state value goes through mojolearn_estimator_new_with_handles (the Member constructor's entry,
    as the C runner's mc_make)."""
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
            var cols = _mc_int(r, r.get(e, "cols"))
            for k in range(r.size(v)):  # small-loop(the value's rows; version 2 `vector`: its numbers, cols 0)
                var row = r.at(v, k)
                if cols == 0:
                    flat.append(r.number(row))
                else:
                    for j in range(r.size(row)):  # small-loop(one row's numbers)
                        flat.append(r.number(r.at(row, j)))
            values.append(named_array(flat, cols))
        elif kind == "dict":
            values.append(_mc_dict(r, e))  # version 2 `dict`
        elif kind == "integers":
            # version 2 `construct_lists`: MOJOLEARN_VALUE_INTEGERS / _TEXTS as the call values lay them out
            var items = List[Int64]()
            for k in range(r.size(v)):  # small-loop(the value's integers)
                items.append(Int64(_mc_int(r, r.at(v, k))))
            values.append(named_integers(items, 0))
        elif kind == "texts":
            var items = List[String]()
            for k in range(r.size(v)):  # small-loop(the value's texts)
                items.append(_mc_text(c.dir, r.text(r.at(v, k))))
            values.append(named_texts(items))
        elif kind == "estimator":
            # version 2 `ref`: the state's own handle (the entry resolves it, as the C make's new_with_handles)
            var name = r.text(r.get(e, "ref"))
            var s = _mc_state(c, name)
            if s < 0:
                raise Error("construct " + r.text(r.get(e, "param")) + ": " + name + " is no state of this case")
            values.append(c.states[s].estimator_value())
        elif kind == "estimators":
            values.append(_mc_refs(c, r, r.get(e, "refs"), r.get(e, "names"), "construct " + r.text(r.get(e, "param"))))
        else:
            raise Error("a construct value of kind " + kind + " this runner does not know")


def _mc_bytes(r: CaseRecord, data: Int, dtype: Int) raises -> List[UInt8]:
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


struct MBuf(Movable):
    """One input array of a call (mc_array): its first element's address (0: no elements), extents and dtype word; its
    bytes are kept by the case (`MCase.keep`) to its end."""

    var data: Int
    var shape: List[Int]
    var dtype: Int

    def __init__(out self, data: Int, var shape: List[Int], dtype: Int):
        self.data = data
        self.shape = shape^
        self.dtype = dtype


def _mc_buffer(mut c: MCase, r: CaseRecord, a: Int) raises -> MBuf:
    """mc_arrays: one input array's bytes, extents and dtype, kept by the case to its end. A ref "$k.field" is that
    output's bytes as stored, its dtype and shape (an attribute's too: Member.attribute_stored answers its dtype)."""
    var key = r.text(r.get(a, "key"))
    var source = r.text(r.get(a, "ref"))
    var dtype = -1
    var shape = List[Int]()
    var buf = List[UInt8]()
    if source.byte_length() > 0:
        var f = _mc_read_ref(c, source)
        var count = 0
        if f.is_text:
            dtype = CAPI_DTYPE_TEXT
            shape = List[Int](length=1, fill=len(f.texts))
            buf = f.raw.copy()
            count = len(f.texts)
        else:
            dtype = f.dtype
            shape = f.shape.copy()
            buf = f.raw.copy()
            count = len(buf) // max(dtype_bytes(dtype), 1)
        # version 2 `reshape`: the same elements under another shape
        var reshape = r.get(a, "shape")
        if r.size(reshape) > 0:
            var extents = List[Int]()
            var want = 1
            for k in range(r.size(reshape)):  # small-loop(the reshape's extents)
                extents.append(_mc_int(r, r.at(reshape, k)))
                want *= extents[k]
            if want != count:
                raise Error("array " + key + ": " + source + " holds " + String(count) + " elements, the reshape asks "
                    + String(want))
            shape = extents^
    else:
        var word = r.text(r.get(a, "dtype"))
        dtype = _mc_dtype_code(word)
        if dtype < 0:
            raise Error("array " + key + ": a dtype this runner does not know (" + word + ")")
        var sh = r.get(a, "shape")
        for k in range(r.size(sh)):  # small-loop(the array's extents)
            shape.append(_mc_int(r, r.at(sh, k)))
        var bits = r.get(a, "bits")
        var fill = r.get(a, "fill")
        if bits >= 0 or fill >= 0:
            # version 2: the elements as IEEE / integer words (mc_bits_bytes) or generated by a fill rule (mc_fill_bytes)
            var n = 2 if (dtype == MEMBER_C64 or dtype == MEMBER_C128) else 1
            for k in range(len(shape)):  # small-loop(the array's extents)
                n *= shape[k]
            if bits >= 0:
                buf = _mc_bits_bytes(r, bits, _mc_part_bytes(dtype), n, key)
            else:
                buf = _mc_fill(r, fill, dtype, n, key)
        elif dtype == CAPI_DTYPE_TEXT:
            buf = _mc_texts_bytes(r, r.get(a, "data"))
        else:
            buf = _mc_bytes(r, r.get(a, "data"), dtype)
    # an EMPTY given array (read_smiles' smiles of shape [0]) never goes as NULL data, the C header's ABSENT array: one
    # byte held, of which the core reads no element (lane mojo-runner-fix: the C runner's buffers are never NULL). A
    # rank-0 value of no bytes (a None output passed on by ref) keeps NULL: the header's one None form.
    if len(buf) == 0 and len(shape) > 0:
        buf.append(0)
    var data = Int(buf.unsafe_ptr()) if len(buf) > 0 else 0
    c.keep.append(buf^)  # (the heap buffer `data` points at does not move with the List value)
    return MBuf(data, shape^, dtype)


def _mc_array(mut c: MCase, r: CaseRecord, a: Int, to: String) raises -> MemberMatrix:
    """mc_arrays: one input array as the view its place takes (x: rank 1 n x 1, rank 2 r x c, rank 3 n x t*f with t
    steps; y: rank 1 n x 1, rank 2 r x c; weights: its count). A block array is not a view: `_mc_buffer` (any rank)."""
    var b = _mc_buffer(c, r, a)
    var rank = len(b.shape)
    var count = 1
    for k in range(rank):  # small-loop(the array's extents)
        count *= b.shape[k]
    var rows = b.shape[0] if rank > 0 else 1
    var cols = 1
    var steps = 0
    if to == "weights":
        rows = count
    elif b.dtype != CAPI_DTYPE_TEXT and rank >= 2:
        cols = b.shape[1]
        if rank == 3 and to == "x":
            cols = b.shape[1] * b.shape[2]
            steps = b.shape[1]
    var view = MemberMatrix(b.data, rows, cols, b.dtype)
    if steps > 1:
        view.steps = steps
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


def _mc_broken(mut c: MCase, text: String) -> MOutcome:
    """A runner-side problem (MC_BROKEN): a failure, never read as the core's refusal. (Lane mojo-fix: the SKIP forms
    went: the API takes X beside a block and block arrays of any rank.)"""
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
    # the method's declared arrays (the block): any rank, laid out by the Mojo API's one packer (lane mojo-fix)
    var datas = List[Int]()
    var shapes = List[List[Int]]()
    var dtypes = List[Int]()
    var block_keys = List[String]()
    try:
        _mc_values(c, r, r.get(call, "values"), keys, values)
        var arrays = r.get(call, "arrays")
        for j in range(r.size(arrays)):  # small-loop(the call's arrays)
            var a = r.at(arrays, j)
            var to = r.text(r.get(a, "to"))
            if to == "x":
                x = _mc_array(c, r, a, to)
            elif to == "y":
                y = _mc_array(c, r, a, to)
            elif to == "weights":
                w = _mc_array(c, r, a, to)
            else:
                var b = _mc_buffer(c, r, a)
                datas.append(b.data)
                shapes.append(b.shape.copy())
                dtypes.append(b.dtype)
                block_keys.append(r.text(r.get(a, "key")))
    except err:
        return _mc_broken(c, String(err))
    var classes = _mc_int(r, r.get(call, "classes"))
    var cls = c.states[k].estimator()
    if cls.byte_length() == 0:
        _mc_fail(c, "the state has no class to read method " + name + " of")
        return MOutcome(MC_BROKEN)
    # (lane mojo-audit) the method's words through the C entry, as the C runner reads them: op, fit_output, query.
    # (Lane mojo-runner-fix: the output form and the first output's name are no longer read: every fit output is the
    # RESULT's, named by the core, as in the C runner)
    var words = Array[Int64, 3](fill=Int64(-1))
    var at = Int(words.unsafe_ptr())
    var cls_c = c_text(cls)
    var name_c = c_text(name)
    if mojolearn_estimator_method(Int(cls_c.unsafe_ptr()), Int(name_c.unsafe_ptr()), -1, 0, 0, 0, at, at + 8, 0,
                                  0, 0, 0, at + 16) != 0:
        # (an unknown method: the entry's AttributeError words, the core's refusal of the call)
        var refused = MOutcome(MC_REFUSED)
        refused.text = String(capi_error())
        return refused^
    var op = Int(words[0])
    var fit_output = Int(words[1])
    var query = Int(words[2])
    _ = len(cls_c)
    _ = len(name_c)
    var o = MOutcome(MC_OK)
    o.has_out = True
    o.answer.method = True
    # lane adopt-rust-mojo (B2, member_cases_run.h `named_fit`): a plain fit through mojolearn_member_call_named with a
    # RESULT asked (Member.fit_result), so a fit that answers Python's result object (STL.fit's DecomposeResult) gives
    # its fields and "@result_class"
    var named_fit = r.flag(r.get(call, "named_fit"), False)
    if classes > 0 and op == MEMBER_OP_FIT and (len(datas) > 0 or fit_output != 0 or named_fit):
        # lane del-g3 (core12 last-g3 4): a FIT that goes through mojolearn_member_call_named (block arrays, a RESULT
        # fit output) passes the class codes' count as its reserved keyword "__classes__"; it was dropped here
        keys.append(String("__classes__"))
        values.append(named_int(classes))
    try:
        if len(datas) > 0 and op != MEMBER_OP_PARTIAL_FIT:
            # mc_method: a method with block arrays (a partial step is the fit entry's, as C) is one call_named with X / y / sample_weight beside the block, no
            # dst, the RESULT kept; its flags the method's query + 1, a FIT's its fit output (query = fit_output - 1)
            var answered = List[Int64]()
            var made = List[Int]()
            var q = fit_output - 1 if op == MEMBER_OP_FIT else query
            _mc_take(o.answer, c.states[k].call_admit_arrays(op, q, x, y, w, keys, values, datas, shapes, dtypes,
                                                          block_keys, List[Bool](), List[String](), answered, made))
        elif op == MEMBER_OP_PARTIAL_FIT:
            c.states[k].partial_fit(x, y, w, classes, keys, values)
        elif op == MEMBER_OP_FIT and fit_output == 0 and named_fit:
            var answered = c.states[k].fit_result(x, y, w, 0, keys, values)
            _mc_take(o.answer, answered)
            if answered.has(String("@result_class")):
                o.answer.fields.append(_mc_text_field(String("@result_class"), answered.text(String("@result_class"))))
        elif op == MEMBER_OP_FIT and fit_output == 0:
            c.states[k].fit(x, y, w, classes, keys, values)
        elif op == MEMBER_OP_FIT:
            # a FIT OUTPUT (fit_transform, fit_predict) of any form: the one fit through call_named with no dst, the
            # output kept in the RESULT and read in the shape the core presents (member_cases_run.h mc_method: every fit
            # with a fit output is mojolearn_member_call_named, flags its fit output). Lane mojo-runner-fix: was, for a
            # dst form, a dst sized from X's rows and presented rows x cols: a y-only fit had no X rows (LabelEncoder
            # "writes 4 x 1 int32 values into dst") and a vector output read as [n, 1] (GaussianMixture fit_predict's
            # [96, 1]); the dst form stays the generated structs' (Member.fit_output)
            _mc_take(o.answer, c.states[k].fit_result(x, y, w, fit_output, keys, values))
        else:
            _mc_take(o.answer, c.states[k].call_result(op, query, x, y, w, keys, values))
    except err:
        return _mc_error(c, String(err))
    _ = len(c.keep)  # (the input buffers the views point at: kept to the case's end)
    return o^


def _mc_function(mut c: MCase, r: CaseRecord, call: Int, path: String) raises -> MOutcome:
    """Version 2 `function` (mc_function): the public function at `path` (mojolearn_function_find: an unknown one the
    core's refusal), then mojolearn_function_call with every array in the block at its rank (each kept to the case's
    end), no dst, a RESULT asked; the answer is each visible SCALAR output as a field of its name (from the values
    buffer, in the order of the scalar outputs: mojolearn_function_describe / _output), then every RESULT field. The
    RESULT is freed once its fields are copied."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    var datas = List[Int]()
    var shapes = List[List[Int]]()
    var dtypes = List[Int]()
    var array_keys = List[String]()
    try:
        _mc_values(c, r, r.get(call, "values"), keys, values)
        var arrays = r.get(call, "arrays")
        for j in range(r.size(arrays)):  # small-loop(the call's arrays: every one to the block)
            var a = r.at(arrays, j)
            var b = _mc_buffer(c, r, a)
            datas.append(b.data)
            shapes.append(b.shape.copy())
            dtypes.append(b.dtype)
            array_keys.append(r.text(r.get(a, "key")))
    except err:
        return _mc_broken(c, String(err))
    var o = MOutcome(MC_OK)
    o.has_out = True
    o.answer.method = True
    try:
        var fid = function_id(path)
        var cn = c_named(keys, values)
        var block = CArrays(datas=datas, shapes=shapes, dtypes=dtypes, array_keys=array_keys)
        var scalars = List[Float64](length=64, fill=0.0)
        var result = Array[Int64, 1](fill=Int64(0))
        capi_check(mojolearn_function_call(
            fid, cn.n, cn.keys_at(), cn.kinds_at(), cn.numbers_at(), cn.integers_at(), cn.texts_at(), cn.tuples_at(),
            cn.handles_at(), block.n, block.keys_at(), block.ptrs_at(), block.ranks_at(), block.shapes_at(),
            block.dtypes_at(), 0, 0, 0, 0, 0, Int(scalars.unsafe_ptr()), 64, Int(result.unsafe_ptr())))
        # (named again after the call: the entry read them through their addresses, AGENTS.md part 6)
        _ = len(values)
        _ = cn.n
        _ = block.n
        _ = len(c.keep)
        var handle = Int(result[0])
        try:
            var counts = Array[Int64, 3](fill=Int64(0))  # n_params, n_arrays, n_outputs
            var at = Int(counts.unsafe_ptr())
            if mojolearn_function_describe(fid, at, at + 8, at + 16, 0, 0, 0) == 0:
                var s = 0
                for k in range(Int(counts[2])):  # small-loop(the function's visible outputs)
                    var words = Array[Int64, 2](fill=Int64(-1))  # length, kind
                    var w = Int(words.unsafe_ptr())
                    if mojolearn_function_output(fid, k, 0, 0, w, w + 8, 0, 0) == 0 and Int(words[1]) == 0 and s < 64:
                        var m = Int(words[0])
                        var buf = List[UInt8](length=m + 1, fill=0)
                        capi_check(mojolearn_function_output(fid, k, Int(buf.unsafe_ptr()), m + 1, w, w + 8, 0, 0))
                        o.answer.fields.append(_mc_scalar(text_of(buf, m), scalars[s]))
                        s += 1
                    _ = words^
            o.answer.n_scalar = len(o.answer.fields)
            if handle != 0:
                var names = result_names(handle)
                for j in range(len(names)):  # small-loop(the RESULT's public fields)
                    o.answer.fields.append(_mc_result_field(handle, names[j]))
        finally:
            result_free(handle)
        _ = len(scalars)
    except err:
        return _mc_error(c, String(err))
    return o^


def _mc_get_param(handle: Int, name: String, mut answer: MOut) raises:
    """Version 2 `get_param` (mc_call's get_param): get_params()[key] by the C entry mojolearn_estimator_get_param
    (length first, then the text), its five words as fields: kind, number, integer, handle (numbers) and text."""
    var key = c_text(name)
    var words = Array[Int64, 4](fill=Int64(0))  # kind, integer, text length, handle
    var number = Array[Float64, 1](fill=0.0)
    var at = Int(words.unsafe_ptr())
    capi_check(mojolearn_estimator_get_param(handle, Int(key.unsafe_ptr()), at, Int(number.unsafe_ptr()), at + 8, 0, 0,
                                             at + 16, at + 24))
    var text = String("")
    var length = Int(words[2])
    if length > 0:
        var buf = List[UInt8](length=length + 1, fill=0)
        capi_check(mojolearn_estimator_get_param(handle, Int(key.unsafe_ptr()), at, Int(number.unsafe_ptr()), at + 8,
                                                 Int(buf.unsafe_ptr()), length + 1, at + 16, at + 24))
        text = text_of(buf, Int(words[2]))
    _ = len(key)
    answer.fields.append(_mc_scalar(String("kind"), Float64(Int(words[0]))))
    answer.fields.append(_mc_scalar(String("number"), number[0]))
    answer.fields.append(_mc_scalar(String("integer"), Float64(Int(words[1]))))
    answer.fields.append(_mc_scalar(String("handle"), Float64(Int(words[3]))))
    answer.fields.append(_mc_text_field(String("text"), text))


def _mc_framework(r: CaseRecord, fw: Int, keys: List[String], values: List[SchemaValue]) raises -> Member:
    """Version 2 `framework` (mc_make): a state from another framework's model description
    (mojolearn_estimator_new_framework: framework, model, mode, the construct values), owned by a Member (its class the
    core's answer, mojolearn_estimator_class). Lane thin9-g3: through the Mojo API's public `Member.framework` (the
    entry call moved there; was laid out here)."""
    return Member.framework(r.text(r.get(fw, "framework")), r.text(r.get(fw, "model")), r.text(r.get(fw, "mode")),
                            keys, values)


def _mc_take_states(mut c: MCase, r: CaseRecord, o: MOut, node: Int) raises:
    """Version 2 `states` (mc_take_states): each {of, at, as} of a served call's answer taken as a state of the case,
    owned by a Member (freed at the case's end). A RESULT with a "family" field: handle = of[at], family = family[at];
    an ESTIMATOR-dtype field without one: handle = of[at]; else of's int64 pairs: family = of[2 at], handle =
    of[2 at + 1]; the words read exact (mc_word)."""
    for j in range(r.size(node)):  # small-loop(the states taken)
        var e = r.at(node, j)
        var of_name = r.text(r.get(e, "of"))
        var item = _mc_int(r, r.get(e, "at"))
        var as_name = r.text(r.get(e, "as"))
        var family = -1
        var state = 0
        var scalar_handle = False
        var why = String("")
        try:
            var f = _mc_out_read(o, of_name)
            var has_family = False
            var fam = MField(String(""))
            try:
                fam = _mc_out_read(o, String("family"))
                has_family = True
            except:
                has_family = False
            if has_family and item < len(f.values) and item < len(fam.values):
                state = Int(_mc_word(f, item))
                family = Int(_mc_word(fam, item))
            elif not has_family and f.dtype == MEMBER_ESTIMATOR and item < len(f.values):
                state = Int(_mc_word(f, item))  # a function's ESTIMATOR output: the handle alone
            elif not has_family and 2 * item + 1 < len(f.values):
                family = Int(_mc_word(f, 2 * item))
                state = Int(_mc_word(f, 2 * item + 1))
            elif not has_family and item == 0 and len(f.values) == 1:
                # lane fix-conv-ab (mc_take_states): a function's SCALAR state output (lm_corpus.prepare's corpus,
                # check_cv's cv: the schema's handle_of); its scalar field is the values buffer's double, the exact
                # int64 word the RESULT's field of that name. audit fix-conv-ab: only that exact int64 word is a handle
                # (every handle_of output is a RESULT I64 scalar); a scalar of any other dtype, or one not in the
                # RESULT, is no state (a number read through a double is never taken as one)
                scalar_handle = True
                for k in range(o.n_scalar, len(o.fields)):  # small-loop(the answer's RESULT fields)
                    if o.fields[k].name == of_name and o.fields[k].dtype == MEMBER_I64:
                        state = Int(_mc_word(o.fields[k], 0))
                        break
        except err:
            why = String(err)
        if why.byte_length() > 0:
            _mc_fail(c, "states: " + why)
        elif state == 0:
            _mc_fail(c, "states: " + of_name + " holds no state at " + String(item))
        elif scalar_handle and len(_class_of(state)) <= 1:
            # audit fix-conv-ab: a scalar taken as a handle must be a live state (it answers its class); anything else
            # is a wrong handle and fails here, never owned (and freed) by a Member of family -1
            _mc_fail(c, "states: " + of_name + " = " + String(state) + " is not a live state handle (no class)")
        else:
            var made = Member(family=family, minted=state)
            if family < 0 and len(made.class_bytes) > 1:
                # lane fix-conv-ab (mc_take_states): a handle answered without its family (an ESTIMATOR output, a
                # scalar handle): the family of its class (mojolearn_estimator_describe), which every later call names
                try:
                    made.state_family = _family_of(text_of(made.class_bytes, len(made.class_bytes) - 1))
                except:
                    pass
            c.states.append(made^)
            _mc_name(c, as_name, 1, len(c.states) - 1)


struct MView(Movable):
    """Version 2: one side of an expectation as a view (mc_view): the selected elements, each one's flat index in the
    stored output (`bits` reads its stored words), and its rows x cols."""

    var v: List[Float64]
    var idx: List[Int]
    var rows: Int
    var cols: Int

    def __init__(out self):
        self.v = List[Float64]()
        self.idx = List[Int]()
        self.rows = 0
        self.cols = 1


def _exp64(x: Float64) -> Float64:
    """`exp` of a float64 to about 1 ulp: src/checks/numerics.mojo `portable_exp64` (Cephes), the one arithmetic the
    checks use, copied here because this program links the built library and compiles nothing of the core
    (src/mojo_api/LINKING.md; checks/numerics.mojo imports core modules). (wave2 w2-mojo: the std `exp` was off by more
    than rtol 1e-12, so cases2_biomed_cox_tv_relations' hazard_ratios_ = exp(params_) failed here and passed in the C
    runner, whose libm exp is within an ulp.)"""
    from std.math import floor, fma
    from std.memory import bitcast

    if x != x:
        return x
    if x > 709.782712893384:
        return bitcast[DType.float64](UInt64(0x7FF0000000000000))  # +inf
    if x < -708.3964185322641:
        return Float64(0.0)
    var k = floor(fma(x, 1.4426950408889634, 0.5))
    var r = fma(k, -6.93145751953125e-1, x)
    r = fma(k, -1.42860682030941723212e-6, r)
    var xx = r * r
    var px = fma(1.26177193074810590878e-4, xx, 3.02994407707441961300e-2)
    px = fma(px, xx, 9.99999999999999999910e-1)
    px = px * r
    var qx = fma(3.00198505138664455042e-6, xx, 2.52448340349684104192e-3)
    qx = fma(qx, xx, 2.27265548208155028766e-1)
    qx = fma(qx, xx, 2.00000000000000000009e0)
    var y = px / (qx - px)
    y = fma(2.0, y, 1.0)
    var ki = Int(k)
    var k1 = ki >> 1
    var k2 = ki - k1
    y = y * bitcast[DType.float64](UInt64(k1 + 1023) << 52)
    y = y * bitcast[DType.float64](UInt64(k2 + 1023) << 52)
    return y


def _mc_apply(mut w: MView, apply: String):
    """Version 2 `apply` (mc_view_of's transformations): exp log sqrt neg abs (each element), sort_rows (each row
    ascending), transpose, the reductions sum mean count count_nonzero (one element) and sum_rows argmax_rows (one a
    row; argmax the first maximum). "" leaves the view as it is."""
    if apply.byte_length() == 0:
        return
    var n = len(w.v)
    if apply == "exp" or apply == "log" or apply == "sqrt" or apply == "neg" or apply == "abs":
        for i in range(n):  # small-loop(the view's elements)
            var a = w.v[i]
            if apply == "exp":
                w.v[i] = _exp64(a)
            elif apply == "log":
                w.v[i] = log(a)
            elif apply == "sqrt":
                w.v[i] = sqrt(a)
            elif apply == "neg":
                w.v[i] = -a
            else:
                w.v[i] = abs(a)
        return
    if apply == "sort_rows":
        for i in range(w.rows):  # small-loop(the view's rows)
            var base = i * w.cols
            for j in range(1, w.cols):  # an insertion sort of one row (a few elements; no comparator closure)
                var held = w.v[base + j]
                var k = j - 1
                while k >= 0 and w.v[base + k] > held:
                    w.v[base + k + 1] = w.v[base + k]
                    k -= 1
                w.v[base + k + 1] = held
        return
    if apply == "transpose":
        var t = List[Float64](length=max(n, 1), fill=0.0)
        for i in range(w.rows):  # small-loop(the view's rows)
            for j in range(w.cols):  # small-loop(one row's elements)
                t[j * w.rows + i] = w.v[i * w.cols + j]
        if n == 0:
            t = List[Float64]()
        w.v = t^
        var rows = w.rows
        w.rows = w.cols
        w.cols = rows
        return
    # the reductions: one element (sum, mean, count, count_nonzero) or one a row (sum_rows, argmax_rows)
    var per_row = apply == "sum_rows" or apply == "argmax_rows"
    var m = w.rows if per_row else 1
    var span = w.cols if per_row else n
    var out_v = List[Float64](capacity=m)
    for i in range(m):  # small-loop(the reduced rows)
        var acc = Float64(0.0)
        var best = 0
        for j in range(span):  # small-loop(one row's elements)
            var p = w.v[i * span + j]
            if apply == "argmax_rows":
                if p > w.v[i * span + best]:
                    best = j
            elif apply == "count_nonzero":
                acc += 1.0 if p != 0.0 else 0.0
            else:
                acc += p
        if apply == "argmax_rows":
            out_v.append(Float64(best))
        elif apply == "count":
            out_v.append(Float64(span))
        elif apply == "mean":
            out_v.append(acc / Float64(span) if span > 0 else nan[DType.float64]())
        else:
            out_v.append(acc)
    w.v = out_v^
    w.rows = m
    w.cols = 1


def _mc_view_of(r: CaseRecord, f: MField, x: Int, prefix: String, what: String) raises -> MView:
    """Version 2 (mc_view_of): field `f` under the expectation's `<prefix>at / row / col / apply` (prefix "" its own
    output, "ref_" the other side): rows x cols are a rank-2 output's extents, else the first axis and the rest (rank 0
    / 1: cols 1); `at` flat indices (negative from the end), `row` the r-th slab, `col` element c of every row, both one
    element. An index outside the output raises naming it."""
    var w = MView()
    var n = len(f.values)
    w.rows = f.shape[0] if (len(f.shape) >= 1 and f.shape[0] > 0) else n
    w.cols = n // w.rows if w.rows > 0 else 1
    if w.cols < 1:
        w.cols = 1
    w.v = f.values.copy()
    for i in range(n):  # small-loop(the output's elements, once per expectation)
        w.idx.append(i)
    var at_node = r.get(x, prefix + "at")
    var row_node = r.get(x, prefix + "row")
    var col_node = r.get(x, prefix + "col")
    if at_node >= 0 or row_node >= 0 or col_node >= 0:
        var rr = _mc_int(r, row_node) if row_node >= 0 else 0
        var cc = _mc_int(r, col_node) if col_node >= 0 else 0
        if rr < 0:
            rr += w.rows
        if cc < 0:
            cc += w.cols
        if (row_node >= 0 and (rr < 0 or rr >= w.rows)) or (col_node >= 0 and (cc < 0 or cc >= w.cols)):
            raise Error(what + ": " + prefix + "row / " + prefix + "col outside its " + String(w.rows) + " x "
                + String(w.cols))
        var m = w.rows
        if at_node >= 0:
            m = r.size(at_node)
        elif row_node >= 0 and col_node >= 0:
            m = 1
        elif row_node >= 0:
            m = w.cols
        var v = List[Float64](capacity=m)
        var idx = List[Int](capacity=m)
        for i in range(m):  # small-loop(the selected elements)
            var flat = i * w.cols + cc
            if at_node >= 0:
                flat = _mc_int(r, r.at(at_node, i))
                if flat < 0:
                    flat += n
            elif row_node >= 0 and col_node >= 0:
                flat = rr * w.cols + cc
            elif row_node >= 0:
                flat = rr * w.cols + i
            if flat < 0 or flat >= n:
                raise Error(what + ": element " + String(flat) + " is outside its " + String(n))
            v.append(w.v[flat])
            idx.append(flat)
        w.v = v^
        w.idx = idx^
        w.rows = m
        w.cols = 1
    _mc_apply(w, r.text(r.get(x, prefix + "apply")))
    return w^


def _mc_other_side(c: MCase, r: CaseRecord, x: Int, path: String, what: String) raises -> MView:
    """Version 2 (mc_other_side): the other side of a relation: the output `path` names, its ref_* view, then
    ref_scale a and ref_shift b (each element a * g + b, two rounded operations), then ref_plus / ref_minus another
    output element by element (one element broadcast)."""
    var g = _mc_read_ref(c, path)
    var w = _mc_view_of(r, g, x, String("ref_"), what)
    var e = r.get(x, "ref_scale")
    if e >= 0:
        var a = r.number(e)
        for i in range(len(w.v)):  # small-loop(the side's elements)
            w.v[i] = a * w.v[i]
    e = r.get(x, "ref_shift")
    if e >= 0:
        var b = r.number(e)
        for i in range(len(w.v)):  # small-loop(the side's elements)
            w.v[i] = w.v[i] + b
    for minus in range(2):  # ref_plus, then ref_minus
        e = r.get(x, String("ref_minus") if minus == 1 else String("ref_plus"))
        if e < 0:
            continue
        var h = _mc_read_ref(c, r.text(e))
        if len(h.values) != len(w.v) and len(h.values) != 1:
            raise Error(what + ": " + r.text(e) + " holds " + String(len(h.values)) + " elements, the other side "
                + String(len(w.v)))
        for i in range(len(w.v)):  # small-loop(the side's elements)
            var d = h.values[0 if len(h.values) == 1 else i]
            w.v[i] = w.v[i] - d if minus == 1 else w.v[i] + d
    return w^


def _mc_word_known(word: String) -> Bool:
    """mc_word_known: the version-2 words this runner implements (tools/ops/conformance_cases.py V2_WORDS: every one),
    and (lane adopt-rust-mojo) the core-forms words of src/capi/tests/member_cases_core_forms.json (were SKIPPED by the
    audit's `_mc_core_forms_pending`, deleted)."""
    var known: List[String] = [
        "ref", "refs", "dict", "array_value", "vector", "construct_lists", "from", "bits", "fill", "reshape",
        "function", "result", "states", "training_digest", "get_param", "framework", "ctor", "make_only", "at", "row",
        "col", "apply", "nan", "absent", "count", "partition", "distinct", "not_in", "less_than", "at_most",
        "ratio_to", "shape_any", "ref_at", "ref_row", "ref_col", "ref_apply", "ref_scale", "ref_shift", "ref_plus",
        "ref_minus", "case_dir_expect", "or_served", "contains_all", "hex",
        "present", "get_params", "closed", "items_refuse", "state_save", "state_load", "attribute_cm", "named_fit",
    ]
    for k in range(len(known)):  # small-loop(the known words)
        if known[k] == word:
            return True
    return False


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
    var also = r.get(e, "also")
    for k in range(r.size(also)):  # small-loop(version 2 `contains_all`: the list's other phrases are in the words too)
        if good and o.text.find(r.text(r.at(also, k))) < 0:
            good = False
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
    if r.get(x, "absent") >= 0:
        # version 2 `absent`: the call answers no output of that name (mc_read_quiet)
        var answered = True
        try:
            _ = _mc_out_read(o, of_name)
        except:
            answered = False
        if answered:
            _mc_fail(c, what + ": answered, expected absent")
        return
    var f = MField(String(""))
    try:
        f = _mc_out_read(o, of_name)
    except err:
        _mc_fail(c, what + ": " + String(err))
        return
    var node = r.get(x, "dtype")
    if r.tag(node) == ord("s"):
        var want = r.text(node)
        if f.dtype != _mc_dtype_code(want):
            _mc_fail(c, what + ": dtype " + String(f.dtype) + ", expected " + want)
    node = r.get(x, "shape")
    if r.tag(node) == ord("a"):
        var same = len(f.shape) == r.size(node)
        for k in range(min(len(f.shape), r.size(node))):  # small-loop(the extents)
            var want = _mc_int(r, r.at(node, k))
            if want >= 0 and f.shape[k] != want:  # (version 2 `shape_any`: -1 any extent)
                same = False
        if not same:
            var got = String("[")
            for k in range(len(f.shape)):  # small-loop(the extents)
                got += (String(", ") if k > 0 else String("")) + String(f.shape[k])
            _mc_fail(c, what + ": shape " + got + "] differs from the expected shape")
    if f.is_text and (r.get(x, "at") >= 0 or r.get(x, "count") >= 0):
        # lane fix-convc-audit (the C runner's TEXT rules, src/capi/tests/member_cases_run.h): a TEXT output's values
        # are its texts, never a numeric view, which a TEXT field does not have: `count` counts them, `at` selects them
        # for `text` (WaveletPacket.get_level's paths, woe_binning's dtype)
        var count_node = r.get(x, "count")
        if count_node >= 0 and len(f.texts) != _mc_int(r, count_node):
            _mc_fail(c, what + ": " + String(len(f.texts)) + " elements, expected " + String(_mc_int(r, count_node)))
        var at_node = r.get(x, "at")
        if at_node >= 0:
            var text_node = r.get(x, "text")
            for j in range(r.size(at_node)):  # small-loop(the selected values)
                var pick = _mc_int(r, r.at(at_node, j))
                if pick < 0 or pick >= len(f.texts):
                    _mc_fail(c, what + ": value " + String(pick) + " is outside its text")
                elif r.tag(text_node) == ord("s"):
                    var want_k = _mc_text(c.dir, r.text(text_node))
                    if f.texts[pick] != want_k:
                        _mc_fail(c, what + "[" + String(pick) + "]: text\n  got:  " + f.texts[pick] + "\n  want: "
                                 + want_k)
            return
    node = r.get(x, "text")
    if r.tag(node) == ord("s"):
        var want = _mc_text(c.dir, r.text(node))  # (version 2 `case_dir_expect`)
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
        var joined = _lines(f.texts)
        for k in range(r.size(node)):  # small-loop(the phrases)
            var phrase = _mc_text(c.dir, r.text(r.at(node, k)))  # (version 2 `case_dir_expect`)
            var has = len(f.texts) > 0 and joined.find(phrase) >= 0
            if has == (neg == 1):
                var verb = String("holds") if neg == 1 else String("lacks")
                _mc_fail(c, what + ": the text " + verb + " \"" + phrase + "\"")
    # every check below reads the expectation's view (version 2: at / row / col, then apply; mc_view_of)
    var w = MView()
    try:
        w = _mc_view_of(r, f, x, String(""), what)
    except err:
        _mc_fail(c, String(err))
        return
    var n = len(w.v)
    node = r.get(x, "values")
    if r.tag(node) == ord("a"):
        var count = r.size(node)
        if n != count:
            _mc_fail(c, what + ": " + String(n) + " elements, expected " + String(count))
        for i in range(min(n, count)):  # small-loop(the expected values)
            var want = r.number(r.at(node, i))
            if not _mc_close(w.v[i], want, tol, rtol, absolute):
                _mc_fail(c, what + "[" + String(i) + "] = " + String(w.v[i]) + ", expected " + String(want)
                    + " (tolerance " + String(tol) + ", rtol " + String(rtol)
                    + (String(", sign-free") if absolute else String("")) + ")")
    node = r.get(x, "bits")
    if r.tag(node) == ord("a"):
        # version 2 `bits`: the selected elements' stored words (a complex output: its parts)
        var size = _mc_part_bytes(f.dtype)
        if n != r.size(node):
            _mc_fail(c, what + ": " + String(n) + " elements, expected " + String(r.size(node)) + " words")
        for i in range(min(n, r.size(node))):  # small-loop(the expected words)
            var word = r.text(r.at(node, i))
            var good = size >= 1 and size <= 8 and _mc_hex_ok(word, 2 * size) and (w.idx[i] + 1) * size <= len(f.raw)
            if good:
                var u = _mc_hex_u64(word)
                for b in range(size):  # small-loop(one word's bytes)
                    if f.raw[w.idx[i] * size + b] != ((u >> UInt64(8 * b)) & UInt64(255)).cast[DType.uint8]():
                        good = False
            if not good:
                _mc_fail(c, what + "[" + String(i) + "]: stored word differs from " + word)
    for differ in range(2):  # same_as, then differs_from
        var key = String("same_as")
        if differ == 1:
            key = String("differs_from")
        node = r.get(x, key)
        if r.tag(node) != ord("s"):
            continue
        var path = r.text(node)
        if f.is_text and r.get(x, "ref_apply") < 0 and r.get(x, "at") < 0:
            # a TEXT output against another: value for value
            var g = MField(String(""))
            try:
                g = _mc_read_ref(c, path)
            except err:
                _mc_fail(c, String(err))
                continue
            var same = g.is_text and len(g.texts) == len(f.texts)
            for k in range(min(len(g.texts), len(f.texts))):  # small-loop(the texts)
                if g.texts[k] != f.texts[k]:
                    same = False
            if same == (differ == 1):
                var verb = String("is the same as") if differ == 1 else String("differs from")
                _mc_fail(c, what + " " + verb + " " + path)
            continue
        var other = MView()
        try:
            other = _mc_other_side(c, r, x, path, what)
        except err:
            _mc_fail(c, String(err))
            continue
        var m = len(other.v)
        var same = m == n or m == 1 or n == 1
        var t = Float64(0.0) if differ == 1 else tol
        var rt = Float64(0.0) if differ == 1 else rtol
        for i in range(max(n, m)):  # small-loop(the elements; a one-element side broadcast)
            if same and not _mc_close(w.v[0 if n == 1 else i], other.v[0 if m == 1 else i], t, rt, absolute):
                same = False
        if same == (differ == 1):
            var verb = String("is the same as") if differ == 1 else String("differs from")
            _mc_fail(c, what + " " + verb + " " + path)
    for which in range(3):  # version 2 relations: less_than (<), at_most (<= + tolerance), ratio_to (got / other = ratio)
        var rel = String("less_than")
        if which == 1:
            rel = String("at_most")
        elif which == 2:
            rel = String("ratio_to")
        node = r.get(x, rel)
        if r.tag(node) != ord("s"):
            continue
        var path = r.text(node)
        var other = MView()
        try:
            other = _mc_other_side(c, r, x, path, what)
        except err:
            _mc_fail(c, String(err))
            continue
        var m = len(other.v)
        if m != n and m != 1 and n != 1:
            _mc_fail(c, what + ": " + String(n) + " elements against " + path + "'s " + String(m))
            continue
        var ratio = r.number(r.get(x, "ratio"))
        for i in range(max(n, m)):  # small-loop(the elements)
            var a = w.v[0 if n == 1 else i]
            var b = other.v[0 if m == 1 else i]
            var good: Bool
            if which == 0:
                good = a < b
            elif which == 1:
                good = a <= b + tol
            else:
                good = abs(a / b - ratio) <= tol + rtol * abs(ratio)
            if not good:
                _mc_fail(c, what + "[" + String(i) + "] = " + String(a) + " is not " + rel + " " + path + " ("
                    + String(b) + ")")
                break
    if r.tag(r.get(x, "finite")) == ord("t"):
        for i in range(n):  # small-loop(the elements)
            var v = w.v[i]
            if v != v or v == inf[DType.float64]() or v == -inf[DType.float64]():
                _mc_fail(c, what + "[" + String(i) + "] = " + String(v) + " is not finite")
                break
    if r.tag(r.get(x, "nan")) == ord("t"):
        # version 2 `nan`: every selected element is NaN
        for i in range(n):  # small-loop(the elements)
            if w.v[i] == w.v[i]:
                _mc_fail(c, what + "[" + String(i) + "] = " + String(w.v[i]) + " is not NaN")
                break
    node = r.get(x, "count")
    if not f.is_text and node >= 0 and n != _mc_int(r, node):
        # version 2 `count`: the selected element count
        _mc_fail(c, what + ": " + String(n) + " elements, expected " + String(_mc_int(r, node)))
    if r.tag(r.get(x, "distinct")) == ord("t"):
        # version 2 `distinct`: no two selected elements are equal
        var dup = -1
        for i in range(n):  # small-loop(the elements)
            for j in range(i + 1, n):  # small-loop(the later elements)
                if dup < 0 and w.v[i] == w.v[j]:
                    dup = i
        if dup >= 0:
            _mc_fail(c, what + "[" + String(dup) + "] = " + String(w.v[dup]) + ": not distinct")
    node = r.get(x, "partition")
    if r.tag(node) == ord("a"):
        # version 2 `partition`: the same grouping as the labels (equal here iff equal there: labels up to renaming)
        if n != r.size(node):
            _mc_fail(c, what + ": " + String(n) + " elements, the partition " + String(r.size(node)))
        else:
            var labels = List[Float64](capacity=n)
            for i in range(n):  # small-loop(the labels)
                labels.append(r.number(r.at(node, i)))
            var bad = -1
            for a in range(n):  # small-loop(the elements)
                for b in range(a + 1, n):  # small-loop(the later elements)
                    if bad < 0 and (w.v[a] == w.v[b]) != (labels[a] == labels[b]):
                        bad = a
            if bad >= 0:
                _mc_fail(c, what + ": element " + String(bad) + " is grouped otherwise than the partition")
    node = r.get(x, "range")
    if r.tag(node) == ord("a"):
        var lo = r.number(r.at(node, 0))
        var hi = r.number(r.at(node, 1))
        for i in range(n):  # small-loop(the elements)
            if not (w.v[i] >= lo and w.v[i] <= hi):
                _mc_fail(c, what + "[" + String(i) + "] = " + String(w.v[i]) + " is outside [" + String(lo) + ", "
                    + String(hi) + "]")
                break
    node = r.get(x, "rows_sum")
    if node >= 0 and r.tag(node) != ord("n"):
        var want = r.number(node)
        var rows = f.shape[0] if (len(f.shape) == 2 and n == len(f.values)) else 1
        var cols = n // rows if rows > 0 and n > 0 else 0
        for i in range(rows):  # small-loop(the rows)
            var total = Float64(0.0)
            for j in range(cols):  # small-loop(one row's elements)
                total += w.v[i * cols + j]
            if not (abs(total - want) <= tol + rtol * abs(want)):
                _mc_fail(c, what + " row " + String(i) + " sums to " + String(total) + ", expected " + String(want)
                    + " (tolerance " + String(tol) + ", rtol " + String(rtol) + ")")
    node = r.get(x, "monotone")
    if r.tag(node) == ord("s"):
        var up = r.text(node) == "up"
        for i in range(1, n):  # small-loop(the elements)
            var bad = w.v[i] < w.v[i - 1] if up else w.v[i] > w.v[i - 1]
            if bad:
                _mc_fail(c, what + " is not monotone " + r.text(node) + " at " + String(i))
                break
    for negate in range(2):  # in_set: every element is one of these; not_in (version 2): none is
        node = r.get(x, String("not_in") if negate == 1 else String("in_set"))
        if r.tag(node) != ord("a"):
            continue
        for i in range(n):  # small-loop(the elements)
            var found = False
            for k in range(r.size(node)):  # small-loop(the set)
                if not found and _mc_close(w.v[i], r.number(r.at(node, k)), tol, rtol, absolute):
                    found = True
            if found == (negate == 1):
                var verdict = String("one of") if negate == 1 else String("in none of")
                _mc_fail(c, what + "[" + String(i) + "] = " + String(w.v[i]) + " is " + verdict + " the expected values")
                break


#: capi/mojolearn_core.h MOJOLEARN_LAYOUT_COLUMN_MAJOR (a dst written first axis fastest, at any rank: core-forms B6)
comptime _MC_LAYOUT_COLUMN_MAJOR = 256


def _mc_attribute_cm(m: Member, name: String) raises -> MField:
    """lane adopt-rust-mojo (B6, member_cases_run.h `attribute_cm`): attribute `name` read COLUMN-MAJOR as float64 at
    its full rank (mojolearn_estimator_attribute with MOJOLEARN_LAYOUT_COLUMN_MAJOR), turned back to row-major HERE, so
    `same_as` against the row-major read holds only if the core wrote the exact column-major order."""
    var s = m.attribute_shape(name)  # [rank, extents...]
    var rank = len(s) - 1
    var n = 1
    var steps = List[Int](capacity=rank)  # each axis's column-major step (first axis fastest)
    for a in range(rank):  # small-loop(the attribute's axes: at most 8)
        steps.append(n)
        n *= s[a + 1]
    var cm = List[Float64](length=max(n, 1), fill=0.0)
    var cls_c = c_text(m.estimator())
    var key = c_text(name)
    var words = Array[Int64, 3](fill=Int64(0))
    var at = Int(words.unsafe_ptr())
    capi_check(mojolearn_estimator_attribute(Int(cls_c.unsafe_ptr()), m.handle, Int(key.unsafe_ptr()),
                                             Int(cm.unsafe_ptr()), n * 8, MEMBER_F64 | _MC_LAYOUT_COLUMN_MAJOR,
                                             at, at + 8, at + 16))
    _ = words^
    _ = len(cls_c)
    _ = len(key)
    var f = MField(name.copy())
    f.dtype = MEMBER_F64
    for a in range(rank):  # small-loop(the extents)
        f.shape.append(s[a + 1])
    var rm = List[Float64](capacity=max(n, 1))
    for q in range(n):  # small-loop(the attribute's elements, once): row-major element q's column-major index
        var rest = q
        var pos = 0
        for a in range(rank - 1, -1, -1):  # small-loop(the axes, last fastest)
            var extent = max(s[a + 1], 1)
            pos += (rest % extent) * steps[a]
            rest //= extent
        rm.append(cm[pos])
    for q in range(n):  # small-loop(the elements)
        f.values.append(rm[q])
    var p = rm.unsafe_ptr().bitcast[UInt8]()
    for b in range(n * 8):  # small-loop(the elements' bytes, once)
        f.raw.append(p[b])
    _ = len(rm)  # read through its address above (AGENTS.md part 6)
    return f^


def _mc_call(mut c: MCase, r: CaseRecord, call: Int) raises:
    """mc_call: one call of the case; its answer kept under `as` (a state it made: the case's, refused or not)."""
    var op = r.text(r.get(call, "op"))
    var name = r.text(r.get(call, "name"))
    var on_name = r.text(r.get(call, "on"))
    var as_name = r.text(r.get(call, "as"))
    c.op = op.copy()
    var k = _mc_state(c, on_name)
    # (lane adopt-rust-mojo: state_load's `on` names a saved blob, not a state)
    if op != "make" and op != "load" and op != "function" and op != "state_load" and k < 0:
        _mc_fail(c, "on " + on_name + ": no such state (refused, or never made)")
        return
    var o = MOutcome(MC_OK)
    if op == "method":
        o = _mc_method(c, r, call, k, name)
    elif op == "function":
        o = _mc_function(c, r, call, name)  # version 2
    elif op == "result":
        # version 2: the RESULT of a handle-valued attribute (mojolearn_estimator_result, Member.attribute_result)
        try:
            var answered = c.states[k].attribute_result(name)
            o.has_out = True
            _mc_take(o.answer, answered)
        except err:
            o = _mc_error(c, String(err))
    elif op == "training_digest":
        try:
            var d = c.states[k].training_digest()  # version 2 (mojolearn_member_training_digest)
            o.has_out = True
            o.answer.fields.append(_mc_text_field(String("digest"), d))
        except err:
            o = _mc_error(c, String(err))
    elif op == "get_param":
        try:
            _mc_get_param(c.states[k].handle, name, o.answer)  # version 2
            o.has_out = True
        except err:
            o = _mc_error(c, String(err))
    elif op == "attribute":
        try:
            # mc_attribute_field: the attribute AS STORED (its dtype word, lane mojo-fix: Member.attribute_stored), its
            # extents (attribute_shape), its elements as float64 from the stored bytes (mc_field_values)
            var stored = c.states[k].attribute_stored(name)
            var f = MField(name.copy())
            f.dtype = stored.dtype
            f.raw = stored.bytes.copy()
            if stored.dtype == CAPI_DTYPE_TEXT:
                f.is_text = True  # (rank 0, as C: its NUL-ended values)
                if len(f.raw) > 0:
                    f.texts = text_values(f.raw)
            elif stored.dtype != CAPI_DTYPE_NONE_WORD:
                var s = c.states[k].attribute_shape(name)
                for j in range(1, len(s)):  # small-loop(the extents)
                    f.shape.append(s[j])
                var parts = 2 if (stored.dtype == MEMBER_C64 or stored.dtype == MEMBER_C128) else 1
                for i in range(stored.rows * stored.cols * parts):  # small-loop(the attribute's elements, once)
                    f.values.append(_mc_element(f.raw, stored.dtype, i))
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
        var fw = r.get(call, "framework")
        try:
            if r.tag(fw) == ord("o"):
                # version 2 `framework` (mojolearn_estimator_new_framework; the class is the core's answer)
                var made = _mc_framework(r, fw, keys, values)
                c.states.append(made^)
            else:
                # (version 2 `ctor`: a named constructor's class is the core's answer, Member reads it)
                var made = Member(name, keys.copy(), values.copy())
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
    # ---- lane adopt-rust-mojo: the core-forms words [member_cases_run.h], each through the Mojo API's Member where it
    # has the call (present, get_params, attribute_items, state_save / state_class / state_load), the C entries as the C
    # runner calls them for the closed words (B8b) and the column-major read (B6)
    elif op == "present":
        try:
            var answered = c.states[k].present(name)  # B1: the attribute's answer whole, one RESULT
            o.has_out = True
            _mc_take(o.answer, answered)
        except err:
            o = _mc_error(c, String(err))
    elif op == "get_params":
        try:
            var answered = c.states[k].get_params(name == "deep")  # B4: get_params(deep) whole, one RESULT
            o.has_out = True
            _mc_take(o.answer, answered)
        except err:
            o = _mc_error(c, String(err))
    elif op == "closed":
        # B8b: the class's closed words left as the thread's refusal (buf NULL, cap -1), read as its RESULT
        var cls_c = c_text(c.states[k].estimator())
        var length = Array[Int64, 1](fill=Int64(0))
        var rc = mojolearn_estimator_closed_text(Int(cls_c.unsafe_ptr()), 0, -1, Int(length.unsafe_ptr()))
        _ = length^
        _ = len(cls_c)
        if rc == 0:
            _mc_fail(c, "mojolearn_estimator_closed_text(buf NULL, cap -1) answered, not refused")
            return
        var held = Array[Int64, 1](fill=Int64(0))
        if mojolearn_core_last_error_result(Int(held.unsafe_ptr())) != 0 or Int(held[0]) == 0:
            _mc_fail(c, "the closed words left no refusal on the thread")
            return
        try:
            var answered = NamedOutputs(0.0, Int(held[0]))
            o.has_out = True
            _mc_take(o.answer, answered)
        except err:
            _mc_fail(c, String(err))
            return
    elif op == "items_refuse":
        try:
            var n = c.states[k].attribute_items(name)  # R13: a list's count, else the core's refusal
            o.has_out = True
            o.answer.fields.append(_mc_scalar(String("items"), Float64(n)))
        except err:
            o = _mc_error(c, String(err))
    elif op == "state_save":
        try:
            # R15: the state blob and the class the CORE reads from it (Member.state_class)
            var bytes = c.states[k].state_save()
            var cls = Member.state_class(bytes)
            o.has_out = True
            o.answer.fields.append(_mc_text_field(String("class"), cls))
            o.answer.fields.append(_mc_scalar(String("length"), Float64(len(bytes))))
            o.answer.bytes = bytes^
        except err:
            o = _mc_error(c, String(err))
    elif op == "state_load":
        # R15: a state from an earlier state_save's blob, NO class expected ("")
        var s = _mc_slot(c, on_name)
        if s < 0 or c.kinds[s] != 2 or len(c.outs[c.slot_at[s]].bytes) == 0:
            _mc_fail(c, "state_load " + on_name + ": no saved blob (the state_save refused, or never made)")
            return
        try:
            var made = Member.state_load(c.outs[c.slot_at[s]].bytes, String(""))
            c.states.append(made^)
            o.state = len(c.states) - 1
        except err:
            o = _mc_error(c, String(err))
    elif op == "attribute_cm":
        try:
            o.answer.fields.append(_mc_attribute_cm(c.states[k], name))  # B6
            o.has_out = True
        except err:
            o = _mc_error(c, String(err))
    else:
        _mc_fail(c, "an op this runner does not know: " + op)
        return
    if o.status == MC_BROKEN:
        return
    var refusal = _mc_refusal_here(c, r, r.get(call, "refusal"))
    if refusal >= 0 and o.status == MC_OK and r.flag(r.get(refusal, "or_served"), False):
        refusal = -1  # version 2 `or_served`: served, so its expectations are checked (mc_or_served)
    if refusal >= 0:
        _mc_check_refusal(c, r, o, refusal)
    elif o.status == MC_REFUSED:
        _mc_fail(c, (name.copy() if name.byte_length() > 0 else op.copy()) + " refused: " + o.text)
    else:
        var expects = r.get(call, "expect")
        for j in range(r.size(expects)):  # small-loop(the call's expectations)
            _mc_expect(c, r, o.answer, r.at(expects, j))
        var taken = r.get(call, "states")
        if r.tag(taken) == ord("a"):
            _mc_take_states(c, r, o.answer, taken)  # version 2 (mc_take_states)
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
    if refusal >= 0 and o.status == MC_OK and r.flag(r.get(refusal, "or_served"), False):
        refusal = -1  # version 2 `or_served`: made, so the case's calls run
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
    (another column: a SKIP line printed)."""
    var c = MCase(r.text(r.get(0, "lane")), r.text(r.get(0, "name")), _mc_case_dir())
    var column = r.text(r.get(0, "column"))
    var here = _mc_column(column)
    if here < 0:
        _mc_fail(c, "a column word this runner does not know: " + column)
        return -1
    if here == 0:
        print("SKIP member case " + c.lane + "." + c.name + ": another column")
        return 0
    # version 2 (mc_word_known): every word the case uses must be one this runner implements (a partly updated runner
    # never passes a case by ignoring a key)
    var words = r.get(0, "words")
    for k in range(r.size(words)):  # small-loop(the case's version-2 words)
        var word = r.text(r.at(words, k))
        if not _mc_word_known(word):
            _mc_fail(c, "a word this runner does not implement: " + word)
            return -1
    try:
        var files = r.get(0, "files")
        for k in range(r.size(files)):  # small-loop(the case's files)
            var entry = r.at(files, k)
            var hex_node = r.get(entry, "hex")
            if hex_node >= 0:
                var bytes = _mc_hex_bytes(r.text(hex_node))  # version 2 `hex`: the file's bytes
                with open(c.dir + "/" + r.text(r.get(entry, "name")), "w") as fh:
                    fh.write_bytes(Span(bytes))
                _ = len(bytes)
            else:
                with open(c.dir + "/" + r.text(r.get(entry, "name")), "w") as fh:
                    fh.write(r.text(r.get(entry, "text")))
    except err:
        _mc_fail(c, "the case's files could not be written: " + String(err))
    if c.fails == 0:
        try:
            if _mc_make_self(c, r):
                var calls = r.get(0, "calls")
                for k in range(r.size(calls)):  # driver-loop: over the case's calls (one walk of its states)
                    c.call = k
                    _mc_call(c, r, r.at(calls, k))
        except err:
            _mc_fail(c, "the runner stopped: " + String(err))
    _ = len(c.keep)  # (every input buffer alive to the case's end; the states are freed with `c`)
    if c.fails > 0:
        return -1
    return 1


# ---- the run


def run_conformance_cases(schema_hash: Int) raises -> Int:
    """Every record of the case file this runner replays (module note); `schema_hash` the core's (the file's function
    schema hash must be it). Prints `cases <kind> <n>` and `skipped <n>`, a FAIL line per failing record; replays every
    record, then raises when any failed or a count is not the header's. The cases replayed."""
    var f = read_cases()
    if f.function_schema_hash != 0 and f.function_schema_hash != schema_hash:
        raise Error("conformance cases: the case file is of function schema " + String(f.function_schema_hash)
            + ", the core of " + String(schema_hash))
    var kinds = List[Int]()
    var tally = List[Int]()  # (thin-g3 audit: not `read`, a reserved word: AGENTS.md part 6)
    var replayed_x = 0
    var replayed_s = 0
    var replayed_e = 0
    var replayed_m = 0
    var failed_m = 0
    var failed_xse = 0  # X, S and E records that failed (their FAIL lines printed)
    var skipped = 0
    var left_x = 0  # the function cases and checks LEFT (`_left`): shown and counted, never failed
    # the linked library's column (mojolearn_core_column), for the device cases, and its mode, for the mode and digest
    # cases (lane mojo-link-c: the mode was the compiled-in MEMBER_ROUTE_MODE)
    var column = core_column()
    var cpu_column = column[0] == DEVICE_CPU
    var fast_column = column[2] == MODE_FAST
    # the estimator cases' fixtures (kind F, one record: each fixture by name)
    var fixtures_at = -1
    for i in range(len(f.records)):  # small-loop(the records, to the F record)
        if f.records[i].kind == ord("F"):
            fixtures_at = i
            break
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
        if rec.kind == ord("X") or rec.kind == ord("S") or rec.kind == ord("E"):
            if rec.kind == ord("E") and fixtures_at < 0:
                raise Error("conformance cases: estimator records and no fixtures record (kind F)")
            # cxa-mojo-link: a failing record prints its FAIL line and the run goes on (was: the first difference raised
            # out of the whole run, hiding every later record); counted and raised once at the end, as the M records
            try:
                if rec.kind == ord("X"):
                    replayed_x += replay_function(rec, f.root, left_x)
                elif rec.kind == ord("S"):
                    var done = replay_split(rec)
                    replayed_s += done
                    skipped += 1 - done
                else:
                    var done = replay_estimator(rec, f.records[fixtures_at], cpu_column, fast_column)
                    replayed_e += done
                    skipped += 1 - done
            except err:
                failed_xse += 1
                print("FAIL " + chr(rec.kind) + " record " + String(i) + ": " + String(err))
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
    print("left X " + String(left_x) + " (function cases and checks this runner cannot replay: the LEFT lines above)")
    print("cases S " + String(replayed_s))
    print("cases E " + String(replayed_e) + " (every case of the estimator records, this column)")
    print("cases M " + String(replayed_m) + " (failed " + String(failed_m) + ")")
    print("skipped " + String(skipped) + " (E: LEFT or SKIP lines above; V: " + String(SKIP_V) + ")")
    for c in range(len(f.count_kinds)):  # small-loop(the header's counts)
        var got = 0
        for k in range(len(kinds)):  # small-loop(the record kinds)
            if kinds[k] == f.count_kinds[c]:
                got = tally[k]
        if got != f.count_values[c]:
            raise Error("conformance cases: read " + String(got) + " records of kind " + chr(f.count_kinds[c])
                + ", the header counts " + String(f.count_values[c]))
    print("failed X/S/E " + String(failed_xse))
    # lane w50-core (wave50-cross.md T1): the adapters' one comparable unit, printed by every conformance runner at
    # its end, success or failure (tools/ops/adapter_tests_job.sh sums it): the cases this process replayed, a failed
    # one included, and how many of them failed
    print("CONFORMANCE replayed " + String(replayed_x + replayed_s + replayed_e + replayed_m + failed_m + failed_xse)
          + " failed " + String(failed_m + failed_xse))
    if failed_m > 0 or failed_xse > 0:
        raise Error("conformance cases: " + String(failed_xse) + " function / split / estimator record(s) and "
            + String(failed_m) + " member case(s) failed (the FAIL lines above)")
    return replayed_x + replayed_s + replayed_e + replayed_m
