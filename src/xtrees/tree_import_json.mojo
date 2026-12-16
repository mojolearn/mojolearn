# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Tokenize tree-model JSON and read model numbers directly at their stored precision."""

from std.math import isnan, isinf, nan, inf
from core.native_json_value import JsonReader, _json_text
from xtrees.tree_import_decimal import imp_decimal_to_f64, imp_decimal_to_f32

def _substr(text: String, a: Int, b: Int) -> String:
    var bs = text.as_bytes()
    return String(StringSlice(unsafe_from_utf8=bs[a:b]))


def _is_digit(c: UInt8) -> Bool:
    return c >= 48 and c <= 57


def imp_parse_int(text: String, a: Int, b: Int) raises -> Int:
    """An optionally signed decimal integer in bytes [a, b); a float token
    (`3.0`, `1E0`) is accepted when its value is integral."""
    var bs = text.as_bytes()
    var i = a
    var neg = False
    if i < b and (bs[i] == 45 or bs[i] == 43):
        neg = bs[i] == 45
        i += 1
    if i >= b:
        raise Error("ValueError: imported model: empty integer")
    # Accumulate in the negative half so Int.MIN is representable. Check
    # the last digit before multiplying or subtracting in signed arithmetic.
    var v = 0
    var last = 8 if neg else 7
    var j = i
    while j < b and _is_digit(bs[j]):
        var digit = Int(bs[j]) - 48
        if v < -922337203685477580 or (v == -922337203685477580 and digit > last):
            raise Error("ValueError: imported model: integer out of range")
        v = v * 10 - digit
        j += 1
    if j == b:
        return v if neg else -v
    var f = imp_parse_f64(text, a, b)
    if not (f >= -9223372036854775808.0 and f < 9223372036854775808.0) or Float64(Int(f)) != f:
        raise Error("ValueError: imported model: expected an integer, got " + _substr(text, a, b))
    return Int(f)


def imp_parse_f64(text: String, a: Int, b: Int) raises -> Float64:
    """A decimal number in bytes [a, b) (JSON or C `%g` spelling, `nan`,
    `inf`, `-inf`, `NaN`, `Infinity`, `-Infinity`)."""
    var bs = text.as_bytes()
    var i = a
    var neg = False
    if i < b and (bs[i] == 45 or bs[i] == 43):
        neg = bs[i] == 45
        i += 1
    if i < b and not _is_digit(bs[i]) and bs[i] != 46:
        var word = _substr(text, i, b).lower()
        if word == "nan":
            return nan[DType.float64]()
        if word == "inf" or word == "infinity":
            return -inf[DType.float64]() if neg else inf[DType.float64]()
        raise Error("ValueError: imported model: not a number: " + _substr(text, a, b))
    if i >= b:
        raise Error("ValueError: imported model: empty number")
    return imp_decimal_to_f64(text, a, b)


def imp_parse_f32(text: String, a: Int, b: Int) raises -> Float32:
    """`imp_parse_f64`'s float32 form: the float32 nearest to the decimal
    number, by ONE rounding (xtrees/tree_import_decimal.mojo), so a
    shortest round-trip float32 string reads back as its own float32."""
    return imp_decimal_to_f32(text, a, b)


# ------------------------------------------------------------------- JSON --
# A flat document: node i has a kind, a byte span (numbers and strings: the
# token; containers: unused), its first child and next sibling, and, inside
# an object, its member key's span. Built by one iterative scan (an explicit
# stack: no recursion on the binding's import path).

comptime J_NULL = 0
comptime J_TRUE = 1
comptime J_FALSE = 2
comptime J_NUM = 3
comptime J_STR = 4
comptime J_ARR = 5
comptime J_OBJ = 6


struct JsonDoc(Movable):
    var text: String
    var kind: List[Int8]
    var a: List[Int]
    var b: List[Int]
    var first: List[Int]
    var last: List[Int]
    var next: List[Int]
    var count: List[Int]
    var ka: List[Int]
    var kb: List[Int]

    def __init__(out self, text: String):
        self.text = text
        self.kind = List[Int8]()
        self.a = List[Int]()
        self.b = List[Int]()
        self.first = List[Int]()
        self.last = List[Int]()
        self.next = List[Int]()
        self.count = List[Int]()
        self.ka = List[Int]()
        self.kb = List[Int]()

    def add(mut self, parent: Int, kind: Int, a: Int, b: Int, ka: Int, kb: Int) -> Int:
        var i = len(self.kind)
        self.kind.append(Int8(kind))
        self.a.append(a)
        self.b.append(b)
        self.first.append(-1)
        self.last.append(-1)
        self.next.append(-1)
        self.count.append(0)
        self.ka.append(ka)
        self.kb.append(kb)
        if parent >= 0:
            if self.last[parent] < 0:
                self.first[parent] = i
            else:
                self.next[self.last[parent]] = i
            self.last[parent] = i
            self.count[parent] += 1
        return i

    def get(self, obj: Int, key: String) -> Int:
        """The member `key` of object `obj`, or -1."""
        if obj < 0 or Int(self.kind[obj]) != J_OBJ:
            return -1
        var kbytes = key.as_bytes()
        var tb = self.text.as_bytes()
        var n = len(kbytes)
        var c = self.first[obj]
        while c >= 0:  # driver-loop: over one object's members (model structure, not data)
            if self.kb[c] - self.ka[c] == n:
                var same = True
                for j in range(n):  # small-loop(key bytes)
                    if tb[self.ka[c] + j] != kbytes[j]:
                        same = False
                        break
                if same:
                    return c
            c = self.next[c]
        return -1

    def need(self, obj: Int, key: String, where: String) raises -> Int:
        var c = self.get(obj, key)
        if c < 0:
            raise Error("ValueError: tree model JSON: " + where + " has no '" + key + "'")
        return c

    def string(self, i: Int) raises -> String:
        if i < 0 or Int(self.kind[i]) != J_STR:
            raise Error("ValueError: tree model JSON: expected a string")
        return _substr(self.text, self.a[i], self.b[i])

    def decoded_string(self, i: Int) raises -> String:
        """UTF-8 field text, including JSON escapes in stored feature names."""
        var raw = self.string(i)
        if raw.find("\\") < 0:
            return raw
        var token = List[UInt8]()
        var bs = self.text.as_bytes()
        for j in range(self.a[i] - 1, self.b[i] + 1):  # driver-loop: one escaped model field, at import
            token.append(bs[j])
        var reader = JsonReader()
        return _json_text(token, reader)

    def number(self, i: Int) raises -> Float64:
        """A number, a boolean (1 or 0), or a string holding one number
        (XGBoost writes parameters as strings, `"5E-1"` or `"[5E-1]"`)."""
        var k = Int(self.kind[i])
        if k == J_NUM:
            return imp_parse_f64(self.text, self.a[i], self.b[i])
        if k == J_TRUE:
            return 1.0
        if k == J_FALSE:
            return 0.0
        if k == J_STR:
            var a = self.a[i]
            var b = self.b[i]
            var tb = self.text.as_bytes()
            if b - a >= 2 and tb[a] == 91 and tb[b - 1] == 93:
                a += 1
                b -= 1
            return imp_parse_f64(self.text, a, b)
        raise Error("ValueError: tree model JSON: expected a number")

    def number32(self, i: Int) raises -> Float32:
        """`number` read directly to the nearest float32 (one rounding):
        XGBoost's float32 values (split conditions, leaf values, hessian
        sums, DART weights, base_score) are written as shortest round-trip
        float32 strings, so each reads back as the source's own float32."""
        var k = Int(self.kind[i])
        if k == J_NUM:
            return imp_parse_f32(self.text, self.a[i], self.b[i])
        if k == J_TRUE:
            return 1.0
        if k == J_FALSE:
            return 0.0
        if k == J_STR:
            var a = self.a[i]
            var b = self.b[i]
            var tb = self.text.as_bytes()
            if b - a >= 2 and tb[a] == 91 and tb[b - 1] == 93:
                a += 1
                b -= 1
            return imp_parse_f32(self.text, a, b)
        raise Error("ValueError: tree model JSON: expected a number")

    def floats32(self, arr: Int) raises -> List[Float32]:
        """`floats` read directly to float32 (`number32`)."""
        var out = List[Float32]()
        if arr < 0:
            return out^
        var k = Int(self.kind[arr])
        if k == J_STR:
            var a = self.a[arr]
            var b = self.b[arr]
            var tb = self.text.as_bytes()
            if b - a >= 2 and tb[a] == 91 and tb[b - 1] == 93:
                a += 1
                b -= 1
            var s = a
            for j in range(a, b + 1):  # driver-loop: over one parameter string, once per load
                if j == b or tb[j] == 44:
                    if j > s:
                        out.append(imp_parse_f32(self.text, s, j))
                    s = j + 1
            return out^
        if k != J_ARR:
            out.append(self.number32(arr))
            return out^
        var c = self.first[arr]
        while c >= 0:  # driver-loop: over one array's elements, once per load
            out.append(self.number32(c))
            c = self.next[c]
        return out^

    def integer(self, i: Int) raises -> Int:
        var k = Int(self.kind[i])
        if k == J_NUM or k == J_STR:
            return imp_parse_int(self.text, self.a[i], self.b[i])
        if k == J_TRUE:
            return 1
        if k == J_FALSE:
            return 0
        raise Error("ValueError: tree model JSON: expected an integer")

    def strings(self, arr: Int) raises -> List[String]:
        """An array of strings, as written between the quotes (lane
        gbdt-gaps-1: XGBoost's `feature_names`); empty when absent."""
        var out = List[String]()
        if arr < 0:
            return out^
        if Int(self.kind[arr]) != J_ARR:
            raise Error("ValueError: tree model JSON: expected an array")
        var c = self.first[arr]
        while c >= 0:  # driver-loop: over one array's elements, once per load
            out.append(self.string(c))
            c = self.next[c]
        return out^

    def ints(self, arr: Int) raises -> List[Int]:
        var out = List[Int]()
        if arr < 0:
            return out^
        if Int(self.kind[arr]) != J_ARR:
            raise Error("ValueError: tree model JSON: expected an array")
        var c = self.first[arr]
        while c >= 0:  # driver-loop: over one array's elements, once per load
            out.append(self.integer(c))
            c = self.next[c]
        return out^

    def floats(self, arr: Int) raises -> List[Float64]:
        var out = List[Float64]()
        if arr < 0:
            return out^
        var k = Int(self.kind[arr])
        if k == J_STR:
            # a vector parameter in one string: "[a,b,...]"
            var a = self.a[arr]
            var b = self.b[arr]
            var tb = self.text.as_bytes()
            if b - a >= 2 and tb[a] == 91 and tb[b - 1] == 93:
                a += 1
                b -= 1
            var s = a
            for j in range(a, b + 1):  # driver-loop: over one parameter string, once per load
                if j == b or tb[j] == 44:
                    if j > s:
                        out.append(imp_parse_f64(self.text, s, j))
                    s = j + 1
            return out^
        if k != J_ARR:
            out.append(self.number(arr))
            return out^
        var c = self.first[arr]
        while c >= 0:  # driver-loop: over one array's elements, once per load
            out.append(self.number(c))
            c = self.next[c]
        return out^


def _ws(text: String, i: Int, n: Int) -> Int:
    var bs = text.as_bytes()
    var j = i
    while j < n and (bs[j] == 32 or bs[j] == 9 or bs[j] == 10 or bs[j] == 13):
        j += 1
    return j


def _str_end(text: String, i: Int, n: Int) raises -> Int:
    """The index of the closing quote of the string whose content starts at i."""
    var bs = text.as_bytes()
    var j = i
    while j < n:
        if bs[j] == 92:
            j += 2
            continue
        if bs[j] == 34:
            return j
        j += 1
    raise Error("ValueError: tree model JSON: unterminated string")


def json_parse(text: String) raises -> JsonDoc:
    """The document of one JSON text (a UTF-8 byte-order mark is skipped)."""
    var doc = JsonDoc(text)
    # the argument's bytes (the document keeps its own copy for the
    # accessors), so `doc` is mutable while they are read
    var bs = text.as_bytes()
    var n = len(bs)
    var i = 0
    if n >= 3 and bs[0] == 0xEF and bs[1] == 0xBB and bs[2] == 0xBF:
        i = 3
    var stack = List[Int]()
    var want_value = True
    while True:  # driver-loop: one left-to-right scan of the model text (serial by nature)
        i = _ws(text, i, n)
        var top = stack[len(stack) - 1] if len(stack) > 0 else -1
        if want_value:
            if i >= n:
                raise Error("ValueError: tree model JSON: unexpected end of text")
            var c = bs[i]
            var ka = -1
            var kb = -1
            if top >= 0 and Int(doc.kind[top]) == J_OBJ:
                if c == 125 and doc.count[top] == 0:
                    _ = stack.pop()
                    i += 1
                    want_value = False
                    continue
                if c != 34:
                    raise Error("ValueError: tree model JSON: expected a member name at byte " + String(i))
                ka = i + 1
                kb = _str_end(text, ka, n)
                i = _ws(text, kb + 1, n)
                if i >= n or bs[i] != 58:
                    raise Error("ValueError: tree model JSON: expected ':' at byte " + String(i))
                i = _ws(text, i + 1, n)
                if i >= n:
                    raise Error("ValueError: tree model JSON: unexpected end of text")
                c = bs[i]
            elif top >= 0 and c == 93 and doc.count[top] == 0:
                _ = stack.pop()
                i += 1
                want_value = False
                continue
            if c == 123:
                stack.append(doc.add(top, J_OBJ, i, i, ka, kb))
                i += 1
                continue
            if c == 91:
                stack.append(doc.add(top, J_ARR, i, i, ka, kb))
                i += 1
                continue
            if c == 34:
                var e = _str_end(text, i + 1, n)
                _ = doc.add(top, J_STR, i + 1, e, ka, kb)
                i = e + 1
                want_value = False
                continue
            if c == 116 and i + 4 <= n and _substr(doc.text, i, i + 4) == "true":
                _ = doc.add(top, J_TRUE, i, i + 4, ka, kb)
                i += 4
                want_value = False
                continue
            if c == 102 and i + 5 <= n and _substr(doc.text, i, i + 5) == "false":
                _ = doc.add(top, J_FALSE, i, i + 5, ka, kb)
                i += 5
                want_value = False
                continue
            if c == 110 and i + 4 <= n and _substr(doc.text, i, i + 4) == "null":
                _ = doc.add(top, J_NULL, i, i + 4, ka, kb)
                i += 4
                want_value = False
                continue
            # a number token: digits, sign, point, exponent, or NaN / Infinity
            var e = i
            while e < n and (_is_digit(bs[e]) or bs[e] == 45 or bs[e] == 43 or bs[e] == 46
                             or (bs[e] >= 65 and bs[e] <= 90) or (bs[e] >= 97 and bs[e] <= 122)):
                e += 1
            if e == i:
                raise Error("ValueError: tree model JSON: unexpected byte at " + String(i))
            _ = doc.add(top, J_NUM, i, e, ka, kb)
            i = e
            want_value = False
            continue
        # after a value
        if top < 0:
            if i < n:
                raise Error("ValueError: tree model JSON: text after the document at byte " + String(i))
            break
        if i >= n:
            raise Error("ValueError: tree model JSON: unexpected end of text")
        var c = bs[i]
        if c == 44:
            i += 1
            want_value = True
            continue
        if (c == 125 and Int(doc.kind[top]) == J_OBJ) or (c == 93 and Int(doc.kind[top]) == J_ARR):
            _ = stack.pop()
            i += 1
            continue
        raise Error("ValueError: tree model JSON: expected ',' or a closing bracket at byte " + String(i))
    if len(doc.kind) == 0:
        raise Error("ValueError: tree model JSON: empty text")
    return doc^
