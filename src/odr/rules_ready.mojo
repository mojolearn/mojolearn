# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE READY MODELS AS SAVED PROGRAMS (audit w1268a): what odr.unilinear_model, quadratic_model, exponential_model, multilinear_model and
polynomial_model hold, SciPy's closed forms, written as the words of a program of one observation (usermodel/lower.mojo THE RECORD), which
odr.odr takes as its fcn. A fit of packed data is differentiated as odr.odr of the arrays the data were packed from
(autograd/member_compose.mojo `_packed_fit`), which asks for the program through the rule door (autograd/rule_door.mojo
RULE_COMPOSED_PROGRAM); the fit itself runs its own plan (odr/packed.mojo `ready_plan`), and the two answers are compared there.

  over beta (p,) and x (m,), a value for each of `q`
  unilinear    b0 x + b1             quadratic   (b0 x + b1) x + b2          exponential   b0 + exp(b1 x)        each number of x by itself
  multilinear  b0 + sum b_j x_j      polynomial  b0 + sum b_k x^(power k)    one value

Parameter k of beta is read by a product with a column of 0 and 1: the record's language has no slice.

CARE: once per recorded fit whose data require a gradient; the loops are over a few parameters. State: none. Unsafe memory operations: none."""
from core.json_schema_value import json_number_value
from core.native_json_value import (
    JSON_ARRAY, JSON_NUMBER, JSON_OBJECT, JsonDoc, json_count, json_float_text, json_item, json_kind, json_member,
)
from autograd.rule_door import RuleAsk, RuleMade
from optimize.rule_arguments import rule_opened

# the record's operation codes (usermodel/lower.mojo _OPS_*)
comptime _MATMUL = 1
comptime _ADD = 2
comptime _MUL = 4
comptime _EXP = 9
comptime _RESHAPE = 14
comptime _RESHAPE_N = 33
comptime _POW = 65
comptime _BETA = 0
comptime _X = 1


struct _Record(Movable):
    """A record of two inputs, beta and x, being written."""
    var nodes: List[Int]
    var count: Int
    var shapes: List[Int]
    var constants: Int
    var numbers: List[Float64]

    def __init__(out self):
        self.nodes = List[Int]()
        self.count = 0
        self.shapes = List[Int]()
        self.constants = 0
        self.numbers = List[Float64]()

    def node(mut self, code: Int, refs: List[Int], ints: List[Int]) -> Int:
        """One more operation; its reference."""
        self.nodes.append(code)
        self.nodes.append(len(refs))
        self.nodes.extend(refs.copy())
        self.nodes.append(len(ints))
        self.nodes.extend(ints.copy())
        self.nodes.append(0)
        self.count += 1
        return 1 + self.count

    def constant(mut self, rows: Int, cols: Int, var values: List[Float64]) -> Int:
        """A matrix of numbers, row by row; its reference."""
        self.shapes.append(2)
        self.shapes.append(rows)
        self.shapes.append(cols)
        self.numbers.extend(values^)
        self.constants += 1
        return -self.constants

    def parameters(mut self, row: Int, p: Int, first: Int, count: Int) -> Int:
        """beta_first .. as a row (1, count), of beta as the row (1, p)."""
        var cut = List[Float64](length=p * count, fill=0.0)
        for j in range(count):  # small-loop(the parameters)
            cut[(first + j) * count + j] = 1.0
        var lay = self.constant(p, count, cut^)
        return self.node(_MATMUL, [row, lay], List[Int]())

    def text(self, p: Int, m: Int, answer: Int, q: Int) -> String:
        """The JSON of the three lists: the record's whole numbers, its nodes' numbers (none), its constants'."""
        var ints: List[Int] = [1, 2, 1, p, 1, m, self.constants]
        ints.extend(self.shapes.copy())
        ints.append(self.count)
        ints.extend(self.nodes.copy())
        var tail: List[Int] = [1, answer, 1, q]
        ints.extend(tail^)
        var made = String("[[")
        for k in range(len(ints)):  # small-loop(a small program's words)
            made += (", " if k > 0 else "") + String(ints[k])
        made += "], [], ["
        for k in range(len(self.numbers)):  # small-loop(as above)
            made += (", " if k > 0 else "") + json_float_text(self.numbers[k])
        return made + "]]"


def _powers(arguments: String) raises -> List[Float64]:
    """polynomial_model's powers: 1 to a whole number, or the ones listed; none where its `order` is neither."""
    var powers = List[Float64]()
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    var at = json_member(doc, root, "order")
    if json_kind(doc, at) == JSON_OBJECT:
        at = json_member(doc, at, "@array")
    if json_kind(doc, at) == JSON_NUMBER:
        for k in range(Int(json_number_value(doc.text[at].copy()))):  # small-loop(the powers: at most 64)
            powers.append(Float64(k + 1))
        return powers^
    if json_kind(doc, at) != JSON_ARRAY:
        return powers^
    for k in range(json_count(doc, at)):  # small-loop(as above)
        var item = json_item(doc, at, k)
        if json_kind(doc, item) != JSON_NUMBER:
            return List[Float64]()
        powers.append(json_number_value(doc.text[item].copy()))
    return powers^


def ready_answered(ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The program and the parameters' count of the ready model function `ask.name` answers (module note), over observations of
    `ask.extent` numbers. False: `ask.name` is no such function."""
    var m = ask.extent
    var name = ask.name.copy()
    var several = name == "odr.multilinear_model"
    var powered = name == "odr.polynomial_model"
    var line = name == "odr.unilinear_model"
    var square = name == "odr.quadratic_model"
    if not (several or powered or line or square or name == "odr.exponential_model"):
        return False
    var powers = _powers(ask.arguments) if powered else List[Float64]()
    var p = m + 1 if several else (len(powers) + 1 if powered else (3 if square else 2))
    if m < 1 or p < 2 or (powered and m != 1):
        return True  # (the fit itself refuses these)
    var none = List[Int]()
    var w = _Record()
    var row = w.node(_RESHAPE, [_BETA], [1, p])
    var first = w.parameters(row, p, 0, 1)  # (1, 1)
    var last: Int
    var q = m
    if several or powered:
        q = 1
        var rest = w.parameters(row, p, 1, p - 1)  # (1, p - 1)
        var terms: Int
        if several:
            terms = w.node(_RESHAPE, [_X], [m, 1])
        else:
            var x = w.node(_RESHAPE, [_X], [1, 1])
            var by = w.constant(1, p - 1, powers.copy())
            var raised = w.node(_POW, [x, by], none)
            terms = w.node(_RESHAPE, [raised], [p - 1, 1])
        var product = w.node(_MATMUL, [rest, terms], none)
        last = w.node(_ADD, [product, first], none)
    else:
        var x = w.node(_RESHAPE, [_X], [1, m])
        var second = w.parameters(row, p, 1, 1)
        if line or square:
            last = w.node(_MUL, [x, first], none)
            last = w.node(_ADD, [last, second], none)
            if square:
                var third = w.parameters(row, p, 2, 1)
                last = w.node(_MUL, [last, x], none)
                last = w.node(_ADD, [last, third], none)
        else:
            last = w.node(_MUL, [x, second], none)
            last = w.node(_EXP, [last], none)
            last = w.node(_ADD, [last, first], none)
    last = w.node(_RESHAPE_N, [last], [0, q])
    made.text = w.text(p, m, last, q)
    made.number = p
    return True
