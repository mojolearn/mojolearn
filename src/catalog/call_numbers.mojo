# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NUMBERS OF ONE CALL, AND THE LENGTHS THEY DECIDE (lane w1420): what a step of a composition gives its operation beside the tensors
(a stride, a list of pads, the word 'same'), its own or the entry's defaults; and the OPERATORS, the lengths of an axis that no sum or
product of symbols says. An entry's shape writes one as a word of a formula, its parts joined by ":" (src/core/schema/session_operations.tsv;
tools/ops/gen_catalog.py SHAPE_WORDS says each to a reader):

  conv:l:k:a:n      a window of k taps slid over l positions, spatial axis a of n: stride, padding (a count, 'valid' or 'same'), dilation
  deconv:l:k:a:n    the length that a transposed convolution gives: stride, padding, output_padding, dilation
  pool:l:a:n        a pooled axis: kernel_size, stride (the window where it is left out), padding, dilation, ceil_mode
  adaptive:l:a:n    output_size, or l where it is None (-1)
  resize:l:a:n      size, or l * scale_factor rounded down
  multiple:x:g      x, which g must divide
  heads:h:g         the heads of a query, h, which those of the keys, g, must equal; under enable_gqa they must divide it

The arithmetic is the operations' own (autograd/session_ops_conv.mojo, session_ops_pool.mojo and x_cnn/shape_words.mojo `_pool_out`,
session_ops_resize.mojo `_up_out`, nn_qkv.mojo), and so is what they refuse. Serial by nature: a few numbers a step. No state."""
from core.float_text import decimal_float64
from core.native_json_value import (
    JSON_ARRAY, JSON_FALSE, JSON_NULL, JSON_NUMBER, JSON_STRING, JSON_TRUE, JsonDoc, json_count, json_item, json_kind, json_string,
)

#: a number past it is no count
comptime _MOST = Float64(9007199254740992.0)


struct CallNumbers(Movable):
    """What a call gives its arguments: a number by the argument's name, True 1 and False 0; a word; of a list its count ("stride.count")
    and its items ("stride.0"), a None among them -1. An argument that is None, or not given and without a default, is not there."""
    var names: List[String]
    var numbers: List[Float64]
    var words: List[String]

    def __init__(out self):
        self.names = List[String]()
        self.numbers = List[Float64]()
        self.words = List[String]()

    def put(mut self, var name: String, number: Float64, var word: String):
        self.names.append(name^)
        self.numbers.append(number)
        self.words.append(word^)

    def take(mut self, doc: JsonDoc, node: Int, name: String) raises:
        """Keeps the JSON value `node` as the argument `name`."""
        var kind = json_kind(doc, node)
        if kind == JSON_NUMBER:
            self.put(name.copy(), decimal_float64(doc.text[node]), String(""))
        elif kind == JSON_TRUE or kind == JSON_FALSE:
            self.put(name.copy(), Float64(1) if kind == JSON_TRUE else Float64(0), String(""))
        elif kind == JSON_STRING:
            self.put(name.copy(), Float64(0), json_string(doc, node))
        elif kind == JSON_ARRAY:
            self.put(name + ".count", Float64(json_count(doc, node)), String(""))
            for k in range(json_count(doc, node)):  # small-loop(a list of an axis's numbers)
                var item = json_item(doc, node, k)
                if json_kind(doc, item) == JSON_NUMBER:
                    self.put(name + "." + String(k), decimal_float64(doc.text[item]), String(""))
                elif json_kind(doc, item) == JSON_NULL:
                    self.put(name + "." + String(k), Float64(-1), String(""))

    def at(self, name: String) -> Int:
        for k in range(len(self.names)):  # small-loop(one call's arguments)
            if self.names[k] == name:
                return k
        return -1

    def given(self, name: String) -> Bool:
        return self.at(name) >= 0 or self.at(name + ".count") >= 0

    def word(self, name: String) -> String:
        var at = self.at(name)
        return self.words[at].copy() if at >= 0 else String("")

    def count(self, name: String) -> Int:
        """How many items the list `name` has; -1 where it is no list."""
        var at = self.at(name + ".count")
        return Int(self.numbers[at]) if at >= 0 else -1

    def real(self, name: String, k: Int, default: Float64) raises -> Float64:
        """Item `k` of the list `name`, or the one number that stands for every item; `default` where the call gives neither."""
        var at = self.at(name)
        if at < 0:
            var listed = self.count(name)
            if listed < 0:
                return default
            at = self.at(name + "." + String(k))
            if at < 0:
                raise Error(name + " lists " + String(listed) + " numbers, and item " + String(k) + " is asked")
        return self.numbers[at]

    def whole(self, name: String, k: Int, default: Int) raises -> Int:
        """`real`, of a whole number."""
        var value = self.real(name, k, Float64(default))
        if value - value != Float64(0) or abs(value) > _MOST or Float64(Int(value)) != value:
            raise Error(name + " must be a whole number")
        return Int(value)

    def wholes(self, name: String) raises -> List[Int]:
        """Every item of the list `name`, or its one number alone; none where it is not given."""
        var listed = List[Int]()
        var count = self.count(name) if self.at(name) < 0 else 1
        for k in range(count):  # small-loop(a list of an axis's numbers)
            listed.append(self.whole(name, k, 0))
        return listed^

    def either(self, name: String, other: String) -> String:
        """Which of an argument's two names the call gives: `name` where it gives neither."""
        return other.copy() if not self.given(name) and self.given(other) else name.copy()

    def axis(self, name: String, k: Int, axes: Int, default: Int, least: Int) raises -> Int:
        """The number of spatial axis `k` of `axes`: of a list with an item for each, or one number for all; `least` or more."""
        var listed = self.count(name)
        if listed >= 0 and listed != axes:
            raise Error(name + " lists " + String(listed) + " numbers, and there are " + String(axes) + " spatial axes")
        var value = self.whole(name, k, default)
        if value < least:
            raise Error(name + " must be at least " + String(least) + ", got " + String(value))
        return value


def _convolved(size: Int, kernel: Int, k: Int, axes: Int, call: CallNumbers) raises -> Int:
    var stride = call.axis("stride", k, axes, 1, 1)
    var span = call.axis("dilation", k, axes, 1, 1) * (kernel - 1) + 1
    var word = call.word("padding")
    var pad = 0
    if word == "same":
        if stride != 1:
            raise Error("padding='same' needs stride 1 on every axis")
        if (span - 1) % 2 != 0:
            raise Error("padding='same' needs dilation * (kernel_size - 1) even on every axis, and it is " + String(span - 1) + " on spatial axis "
                        + String(k))
        pad = (span - 1) // 2
    elif word.byte_length() == 0:
        pad = call.axis("padding", k, axes, 0, 0)
    elif word != "valid":
        raise Error("padding must be a whole number, a list of them, 'valid' or 'same', got '" + word + "'")
    if size + 2 * pad < span:
        raise Error("the dilated kernel, " + String(span) + " long, is longer than the padded input, " + String(size + 2 * pad)
                    + ", on spatial axis " + String(k))
    return (size + 2 * pad - span) // stride + 1


def _deconvolved(size: Int, kernel: Int, k: Int, axes: Int, call: CallNumbers) raises -> Int:
    var stride = call.axis("stride", k, axes, 1, 1)
    var pad = call.axis("padding", k, axes, 0, 0)
    var more = call.axis("output_padding", k, axes, 0, 0)
    var span = call.axis("dilation", k, axes, 1, 1) * (kernel - 1) + 1
    if more >= stride:
        raise Error("output_padding must be smaller than stride on every axis, got " + String(more) + " and " + String(stride))
    var length = (size - 1) * stride - 2 * pad + span + more
    if length < 1:
        raise Error("the padding takes more off than there is: spatial axis " + String(k) + " would be " + String(length) + " long")
    return length


def _pooled(size: Int, k: Int, axes: Int, call: CallNumbers) raises -> Int:
    var window = call.axis("kernel_size", k, axes, 1, 1)
    var stride = call.axis("stride", k, axes, window, 1)
    var pad = call.axis("padding", k, axes, 0, 0)
    var gap = call.axis("dilation", k, axes, 1, 1)
    var up = call.whole("ceil_mode", 0, 0) != 0
    if 2 * pad > window:
        raise Error("padding must be at most half of kernel_size, got " + String(pad) + " and " + String(window))
    var room = size + 2 * pad - gap * (window - 1) - 1
    var length = (room + (stride - 1 if up else 0)) // stride + 1
    if up and (length - 1) * stride >= size + pad:
        length -= 1
    if length < 1:
        raise Error("the window, " + String(gap * (window - 1) + 1) + " long, does not fit the padded input, " + String(size + 2 * pad)
                    + ", on spatial axis " + String(k))
    return length


def _resized(size: Int, k: Int, axes: Int, call: CallNumbers) raises -> Int:
    if call.given("size") == call.given("scale_factor"):
        raise Error("give exactly one of size or scale_factor")
    if call.given("size"):
        return call.axis("size", k, axes, 1, 1)
    var listed = call.count("scale_factor")
    if listed >= 0 and listed != axes:
        raise Error("scale_factor lists " + String(listed) + " numbers, and there are " + String(axes) + " spatial axes")
    # (the operation's own: the factor as a float32, the product in float64, rounded down)
    var length = Int(Float64(size) * Float64(Float32(call.real("scale_factor", k, Float64(1)))))
    if length < 1:
        raise Error("scale_factor gives an empty output for an axis of " + String(size))
    return length


def operated(parts: List[String], lengths: List[Int], call: CallNumbers, mut known: Bool) raises -> Int:
    """The length that the operator parts[0] (module note) gives of `lengths`, those of its other parts; raises what the operation
    refuses. `known` False for an operator that is none, or where the call leaves out what decides it."""
    ref word = parts[0]
    var count = len(lengths)
    if word == "multiple" and count == 2:
        if lengths[1] < 1 or lengths[0] % lengths[1] != 0:
            raise Error(parts[1] + ", " + String(lengths[0]) + " long, must be a multiple of " + String(parts[2]).replace("=", "") + ", "
                        + String(lengths[1]))
        return lengths[0]
    if word == "heads" and count == 2:
        if lengths[0] != lengths[1] and call.whole("enable_gqa", 0, 0) == 0:
            raise Error("the query has " + String(lengths[0]) + " heads and the keys " + String(lengths[1])
                        + ": give enable_gqa=True for grouped-query attention")
        if lengths[1] < 1 or lengths[0] % lengths[1] != 0:
            raise Error("the heads of the query, " + String(lengths[0]) + ", must be a multiple of those of the keys, " + String(lengths[1]))
        return lengths[0]
    if word == "conv" and count == 4:
        return _convolved(lengths[0], lengths[1], lengths[2], lengths[3], call)
    if word == "deconv" and count == 4:
        return _deconvolved(lengths[0], lengths[1], lengths[2], lengths[3], call)
    if word == "pool" and count == 3 and call.given("kernel_size"):
        return _pooled(lengths[0], lengths[1], lengths[2], call)
    if word == "adaptive" and count == 3 and call.given("output_size"):
        var length = call.axis("output_size", lengths[1], lengths[2], -1, -1)
        if length == 0:
            raise Error("output_size must be at least 1, or None to keep the input's")
        return lengths[0] if length == -1 else length
    if word == "resize" and count == 3:
        return _resized(lengths[0], lengths[1], lengths[2], call)
    known = False
    return 0
