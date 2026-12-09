# SPDX-License-Identifier: Apache-2.0
"""The public call path the parity_a_* public suites share (lane checks-a, 2026-12-09; helper module, no `main`).

Every behaviour these suites check is reached the way a caller reaches it: an estimator made BY NAME from named
values (mojo_api/member.mojo `Member`, the C root's construction by name, `member_state_new_named`) or a typed
estimator of mojo_api/estimators_generated.mojo over it, and a public function called by its path
(mojo_api/functions.mojo `function_id` / `function_call`, the C library's mojolearn_function_call body). So the
words compared are the core's own, the same every language adapter shows.

A Mojo API call is one call at a time per process (mojo_api/functions.mojo "THREADS"): the suites run their cases
with `check_cases_serial`.

Fixtures are small fixed inputs built here (no generator): `blobs` two separated groups, `line` y = 1 + 2 x0 - 3 x1.
"""
from mojo_api.member import Member
from mojo_api.functions import FunctionArray, FunctionOutputs, function_id, function_call
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT


def has(text: String, word: String) -> Bool:
    """`word` occurs in `text` (refusal texts are compared by their words, never by their class prefix alone)."""
    return text.find(word) >= 0


def expect_words(problem: String, word: String, what: String) raises:
    """Raise naming `what` when `problem` is empty or does not carry `word`."""
    if problem.byte_length() == 0:
        raise Error(what + ": admitted, expected a refusal carrying \"" + word + "\"")
    if not has(problem, word):
        raise Error(what + ": refused in other words: \"" + problem + "\" (expected \"" + word + "\")")


def expect_none(problem: String, what: String) raises:
    """Raise naming `what` when `problem` is a refusal."""
    if problem.byte_length() > 0:
        raise Error(what + ": refused: " + problem)


def new_refusal(estimator: String, keys: List[String], values: List[SchemaValue]) -> String:
    """The construction refusal of `estimator` made by name from (keys, values), "" when it is made."""
    try:
        var made = Member(estimator, keys.copy(), values.copy())
        _ = made.family()
    except problem:
        return String(problem)
    return String("")


def one_key(key: String) -> List[String]:
    var keys: List[String] = [key]
    return keys^


def one_value(var value: SchemaValue) -> List[SchemaValue]:
    var values = List[SchemaValue]()
    values.append(value^)
    return values^


def call_refusal(path: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                 arrays: List[FunctionArray]) -> String:
    """The refusal of one call of the public function at `path`, "" when it answers."""
    try:
        var answer = function_call(function_id(path), keys, values, array_keys, arrays)
        _ = len(answer.names)
    except problem:
        return String(problem)
    return String("")


def call(path: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
         arrays: List[FunctionArray]) raises -> FunctionOutputs:
    """One call of the public function at `path` (its id resolved per call: a check makes a few calls)."""
    return function_call(function_id(path), keys, values, array_keys, arrays)


def is_none(value: SchemaValue) -> Bool:
    return value.kind == SCHEMA_VALUE_NONE


def is_text(value: SchemaValue, word: String) -> Bool:
    return value.kind == SCHEMA_VALUE_TEXT and value.text == word


def blobs_x() -> List[Float32]:
    """12 rows x 2: rows 0-5 near (0, 0), rows 6-11 near (10, 10) (fixed offsets, no generator)."""
    var x = List[Float32](length=24, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        var base = Float32(0.0) if i < 6 else Float32(10.0)
        x[i * 2] = base + Float32((i * 7) % 5) * Float32(0.1)
        x[i * 2 + 1] = base + Float32((i * 3) % 4) * Float32(0.1)
    return x^


def blobs_codes() -> List[Int32]:
    """The class codes of `blobs_x`: 0 for rows 0-5, 1 for rows 6-11."""
    var y = List[Int32](length=12, fill=0)
    for i in range(6, 12):  # small-loop(fixture rows)
        y[i] = 1
    return y^


def blobs_codes3() -> List[Int32]:
    """Three classes over `blobs_x`: 0 rows 0-5, 1 rows 6-8, 2 rows 9-11."""
    var y = blobs_codes()
    for i in range(9, 12):  # small-loop(fixture rows)
        y[i] = 2
    return y^


def line_x() -> List[Float32]:
    """8 rows x 2 (x0 = i, x1 = (i * 3) % 5)."""
    var x = List[Float32](length=16, fill=0.0)
    for i in range(8):  # small-loop(fixture rows)
        x[i * 2] = Float32(i)
        x[i * 2 + 1] = Float32((i * 3) % 5)
    return x^


def line_y() -> List[Float32]:
    """y = 1 + 2 x0 - 3 x1 over `line_x` (exact in float32)."""
    var x = line_x()
    var y = List[Float32](length=8, fill=0.0)
    for i in range(8):  # small-loop(fixture rows)
        y[i] = Float32(1.0) + Float32(2.0) * x[i * 2] - Float32(3.0) * x[i * 2 + 1]
    return y^


def same_bytes(a: List[UInt8], b: List[UInt8]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a small model file's bytes)
        if a[i] != b[i]:
            return False
    return True


def same_f32(a: List[Float32], b: List[Float32]) -> Bool:
    """Bit-equal float32 lists (NaN compares by its bits)."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a small output)
        if a[i] != b[i] and not (a[i] != a[i] and b[i] != b[i]):
            return False
    return True


def same_i32(a: List[Int32], b: List[Int32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a small output)
        if a[i] != b[i]:
            return False
    return True
