# SPDX-License-Identifier: Apache-2.0
"""A VERIFY COMMAND CALLED BY ITS PUBLIC NAME, AND ITS ANSWER READ: the steps verify_commands_public_check.mojo (the CPU
library) and release_cross_check.mojo (a GPU library) share. Helper module, no `main`. One mojolearn_function_call
a call (mojo_api/functions.mojo `function_call`, the path every adapter takes)."""
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw
from mojo_api.functions import function_id, function_call, FunctionArray


def _answer(path: String, kw: Kw) raises -> String:
    """The JSON answer {lines, exit, report} of the verify command at `path`, or its refusal raised."""
    return _answer_of(path, kw, List[String](), List[FunctionArray]())


def _answer_of(path: String, kw: Kw, keys: List[String], arrays: List[FunctionArray]) raises -> String:
    """The JSON text the function at `path` answers for its named values and arrays, or its refusal raised."""
    var out = function_call(function_id(path), kw.keys, kw.values, keys, arrays)
    var k = out.index(String("value"))
    if k < 0 or not out.present[k]:
        raise Error(path + " answered no value")
    if len(out.texts[k]) > 0:
        return out.texts[k][0].copy()
    var bytes = List[UInt8](capacity=len(out.values[k]))
    for i in range(len(out.values[k])):  # small-loop(the answer's bytes)
        var b = Int(out.values[k][i])
        if b == 0:
            break
        bytes.append(UInt8(b))
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _head(text: String) -> String:
    return String(text[byte=0:min(text.byte_length(), 600)])


def _exit(answer: String) raises -> Int:
    """The answer's exit code (the number after the lines)."""
    var key = String('], "exit": ')
    var at = answer.find(key)
    require(at >= 0, "the answer has no exit: " + _head(answer))
    var bytes = answer.as_bytes()
    var i = at + key.byte_length()
    var v = 0
    while i < len(bytes) and bytes[i] >= UInt8(48) and bytes[i] <= UInt8(57):  # small-loop(a few digits)
        v = v * 10 + Int(bytes[i]) - 48
        i += 1
    return v


def _value(text: String, key: String, start: Int = 0) -> String:
    """The string value of the first `"key": "..."` at or after `start` ("" when there is none)."""
    var k = String('"') + key + '": "'
    var at = text.find(k, max(start, 0))
    if at < 0:
        return String("")
    var bytes = text.as_bytes()
    var i = at + k.byte_length()
    var j = i
    while j < len(bytes) and bytes[j] != UInt8(34):  # small-loop(one value's bytes)
        j += 1
    return String(text[byte=i:j])


def _is_hex(text: String, digits: Int) -> Bool:
    var bytes = text.as_bytes()
    if len(bytes) != digits:
        return False
    for i in range(len(bytes)):  # small-loop(one digest's digits)
        var c = Int(bytes[i])
        if not ((c >= 48 and c <= 57) or (c >= 97 and c <= 102)):
            return False
    return True
