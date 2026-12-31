# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF THE SPARSE MATRIX TYPES (lane w1238, 2026-12-31) in the numbers a matrix stores, its pattern fixed (PyTorch's
convention), and in the dense block of a product; with the rows of the family for the rule door (autograd/rule_door.mojo).

With g the gradient in the function's answer, A stored as numbers d_e at places (r_e, c_e):
  array_dot            Y = A X      X: A' g                      d_e: sum over v of X[c_e, v] g[r_e, v]     (array_dot_gradient)
  array_dot_adjoint    Y = A' X     X: A g                       d_e: sum over v of X[r_e, v] g[c_e, v]
  array_matmul         C = A B      A's: sum over j of g(r, j) B(c, j); B's: sum over i of A(i, r) g(i, c)  (array_matmul_gradient)
  array_add, subtract, multiply,    g at the number's own place, times 1, -1, the other's number there, or whether this one is the
  maximum, minimum                  one answered (half where the two are equal)                             (array_sample)
  array_sum, mean      a product with ones, so array_dot_gradient again
  array_abs, negative, power, scale, divide      number by number
  what moves numbers   each number answered IS one of d (a conversion, the transpose, toarray, values_at, select, reshape, resize,
                       diagonal, trace, sum_duplicates, eliminate_zeros): which one is the function's to say, so the function is asked
                       with 1, 2, 3, .. in the numbers' place, as formats/rules_sparse_make.mojo asks the constructors
WHAT IS NO ENTRY. A result that comes to zero is left out of a sum's or a product's answer, so no gradient passes through it.
REFUSED in words: a matrix that stores a place twice where the answer adds the two; more than 16,777,216 numbers where they are asked
for by their places; the arithmetic of two matrices answered as bsr or dia; a factor that is not one number (`other`).

CARE: once per node, output and set of shapes; the loops are over a call's arguments. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_NONE
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark, RULE_GT, RULE_LT, RULE_NE
from autograd.function_rule_parts import SPARSE_MAKE_FIRST
from autograd.function_rule_steps import _add_at, _counting, _formula, _spread
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.rule_sparse import SPARSE_MOST
from core.native_json_value import (
    JSON_ARRAY, JSON_NULL, JSON_STRING, JsonDoc, json_count, json_item, json_kind, json_member, json_number_int, json_string, json_write,
)
from optimize.rule_arguments import rule_opened

comptime ARRAYS_RULE = SPARSE_MAKE_FIRST + 1

comptime _HEAD: StaticString = "sparse.array_"
#: the arguments that say where a matrix' numbers stand
comptime _PLACES: StaticString = "shape,format,indices,indptr,row,col,offsets"
#: what moves numbers and answers a matrix (its `data` is output 2), and what moves them and answers one array
comptime _MOVES: StaticString = ",tocsr,tocsc,tocoo,tobsr,todia,todok,tolil,transpose,select,reshape,resize,sum_duplicates,eliminate_zeros,"
comptime _READS: StaticString = ",toarray,values_at,diagonal,trace,"
comptime _NUMBERS: StaticString = ",abs,negative,power,scale,divide,"
comptime _JOINS: StaticString = ",add,subtract,multiply,maximum,minimum,"
comptime _FOLDS: StaticString = ",sum,mean,"
comptime _PRODUCTS: StaticString = ",dot,dot_adjoint,matmul,"
#: the arguments of the moves and the reads beside the matrix, as the call wrote them
comptime _MORE: StaticString = "rows,columns,new_shape,k,blocksize"

comptime _DATA = 2


def _among(table: StaticString, short: String) -> Bool:
    return String(table).find(String(",") + short + ",") >= 0


def _short(name: String) raises -> String:
    """The function's name without the module and the prefix; "" for another module's."""
    var head = String(_HEAD)
    if not name.startswith(head):
        return String("")
    return String(name[byte=head.byte_length():])


struct _Handed(Movable):
    """Arguments of the node handed on to a call of a rule's program: an array of the session by its value there, anything else as the
    call wrote it."""
    var names: List[String]
    var values: List[Int]  # -1: `texts`
    var texts: List[String]

    def __init__(out self):
        self.names = List[String]()
        self.values = List[Int]()
        self.texts = List[String]()

    def put(mut self, var name: String, value: Int, var text: String):
        self.names.append(name^)
        self.values.append(value)
        self.texts.append(text^)

    def members(self, mut feeds: List[Int]) -> String:
        """The arguments as JSON members, each with a comma before it, the arrays put behind `feeds`."""
        var words = String("")
        for k in range(len(self.names)):  # small-loop(the arguments)
            words += ", "
            if self.values[k] >= 0:
                feeds.append(self.values[k])
                words += rule_mark(self.names[k], len(feeds) - 1)
            else:
                words += String("\"") + self.names[k] + "\": " + self.texts[k]
        return words^


def _as_written(doc: JsonDoc, node: Int) raises -> String:
    var bytes = List[UInt8]()
    json_write(doc, node, bytes)
    return String(from_utf8=Span(bytes))


def _taken(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, names: String, prefix: String, onto: String, guard: Bool,
           mut handed: _Handed) raises:
    """Puts the node's arguments `prefix` + each of `names` into `handed` under `onto` + the name. `guard`: for the guard's program, whose
    values are the node's inputs themselves; else each array is kept for the backward."""
    var start = 0
    while start <= names.byte_length():  # small-loop(the names)
        var end = names.find(",", start)
        if end < 0:
            end = names.byte_length()
        var name = String(names[byte=start:end])
        start = end + 1
        var i = call.array(prefix + name)
        if i >= 0:
            handed.put(onto + name, i if guard else r.keep_input(i), String(""))
            continue
        var node = json_member(doc, root, prefix + name)
        if node >= 0 and json_kind(doc, node) != JSON_NULL:
            handed.put(onto + name, -1, _as_written(doc, node))


def _extents(doc: JsonDoc, root: Int, name: String) raises -> List[Int]:
    """The two numbers of a shape the call wrote; none where it is a tensor, whose numbers a rule cannot read."""
    var none = List[Int]()
    var node = json_member(doc, root, name)
    if node < 0:
        return none^
    if json_kind(doc, node) != JSON_ARRAY:
        node = json_member(doc, node, "@array")
        if node < 0 or json_kind(doc, node) != JSON_ARRAY:
            return none^
    if json_count(doc, node) != 2:
        return none^
    return [json_number_int(doc, json_item(doc, node, 0)), json_number_int(doc, json_item(doc, node, 1))]


def _word(doc: JsonDoc, root: Int, name: String, default: String) raises -> String:
    var node = json_member(doc, root, name)
    if node < 0 or json_kind(doc, node) != JSON_STRING:
        return default.copy()
    return json_string(doc, node)


def _asked(mut p: RuleProgram, name: String, data: Int, handed: _Handed, matrix: Bool, dims: List[Int]) raises -> Int:
    """The numbers function `name` answers for the numbers `data`: its output `_DATA` where it answers a matrix."""
    var feeds: List[Int] = [data]
    var words = rule_mark(String("data"), 0) + handed.members(feeds)
    if not matrix:
        return p.call(name, feeds, words, dims)
    var made = p.call(name, feeds, words, [2])  # (its first array of numbers is the shape)
    return p.output(made, _DATA, dims)


# ================================================================================================ the rules


def _dot(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, turned: Bool) raises -> Bool:
    var x_at = call.array("x")
    var data_at = call.array("data")
    var x = -1
    var y = String("")
    if r.wants(data_at):
        if x_at >= 0:
            x = r.keep_input(x_at)
        else:
            y = _as_written(doc, json_member(doc, root, "x"))
    var a = _Handed()
    _taken(call, r, doc, root, String("data,") + _PLACES, String(""), String(""), False, a)
    var g = r.gradient()
    if r.wants(x_at):
        var feeds: List[Int] = [g]
        var words = rule_mark(String("x"), 0) + a.members(feeds)
        r.give(x_at, r.backward.call(String("sparse.array_dot") if turned else String("sparse.array_dot_adjoint"), feeds, words,
                                     call.in_shapes[x_at].dims()))
    if r.wants(data_at):
        var feeds: List[Int] = [g]
        var words = rule_mark(String("y"), 0) + a.members(feeds)
        if x >= 0:
            feeds.append(x)
            words += String(", ") + rule_mark(String("x"), len(feeds) - 1)
        else:
            words += String(", \"x\": ") + y
        r.give(data_at, r.backward.call(String("sparse.array_dot_adjoint_gradient") if turned else String("sparse.array_dot_gradient"),
                                        feeds, words, call.in_shapes[data_at].dims()))
    return True


def _keep_ids(mut r: RuleBuild, k: Int, dims: List[Int]) raises -> Int:
    """Visible output k of the call, an array of whole numbers, for the backward."""
    var v = r.forward.output(r.n, k, dims)
    r.forward.answer(v)
    r.saved.append(len(r.forward.p.outs) - 1)
    return r.backward.input(r.forward.shapes[v], True)


def _pattern(call: RuleCall, mut r: RuleBuild, lines: Int) raises -> Tuple[Int, Int]:
    """The answer's own indices and indptr (its outputs 3 and 4), kept for the backward."""
    var indices = _keep_ids(r, 3, [call.out_shape.count()])
    var pointers = _keep_ids(r, 4, [lines + 1])
    return (indices, pointers)


def _matmul(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    var a_at = call.array("data")
    var b_at = call.array("other_data")
    var shape = _extents(doc, root, String("shape"))
    var format = _word(doc, root, String("format"), String("csr"))
    if len(shape) != 2 or (format != "csr" and format != "coo"):
        return False  # (the product's own pattern is read as csr's)
    var both = _Handed()
    _taken(call, r, doc, root, String("data,") + _PLACES, String(""), String(""), False, both)
    _taken(call, r, doc, root, String("data,") + _PLACES, String("other_"), String("other_"), False, both)
    var pattern = _pattern(call, r, shape[0])
    var g = r.gradient()
    for side in range(2):  # small-loop(the two matrices)
        var at = a_at if side == 0 else b_at
        if not r.wants(at):
            continue
        var feeds: List[Int] = [g, pattern[0], pattern[1]]
        var words = rule_mark(String("y"), 0) + ", " + rule_mark(String("y_indices"), 1) + ", " + rule_mark(String("y_indptr"), 2)
        words += both.members(feeds) + (", \"side\": \"left\"" if side == 0 else ", \"side\": \"right\"")
        r.give(at, r.backward.call(String("sparse.array_matmul_gradient"), feeds, words, call.in_shapes[at].dims()))
    return True


def _join(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, short: String) raises -> Bool:
    var a_at = call.array("data")
    var b_at = call.array("other_data")
    var shape = _extents(doc, root, String("shape"))
    var format = _word(doc, root, String("format"), String("csr"))
    if len(shape) != 2 or (format != "csr" and format != "coo" and format != "csc"):
        return False
    var by_column = format == "csc"
    var numbers = short != "add" and short != "subtract"  # (whether the slope reads the two matrices' numbers)
    var a = _Handed()
    var b = _Handed()
    var a_other = _Handed()  # each under the other's names
    var b_first = _Handed()
    var all = String("data,") + _PLACES
    _taken(call, r, doc, root, all, String(""), String(""), False, a)
    _taken(call, r, doc, root, all, String("other_"), String("other_"), False, b)
    _taken(call, r, doc, root, all, String(""), String("other_"), False, a_other)
    _taken(call, r, doc, root, all, String("other_"), String(""), False, b_first)
    var a_numbers = r.keep_input(a_at) if a_at >= 0 and numbers else -1
    var b_numbers = r.keep_input(b_at) if b_at >= 0 and numbers else -1
    var pattern = _pattern(call, r, shape[1] if by_column else shape[0])
    var g = r.gradient()
    for side in range(2):  # small-loop(the two matrices)
        var at = a_at if side == 0 else b_at
        if not r.wants(at):
            continue
        var dims = call.in_shapes[at].dims()
        # g where this matrix' numbers stand
        var feeds: List[Int] = [g, pattern[0], pattern[1]]
        var words = rule_mark(String("other_data"), 0) + ", " + rule_mark(String("other_indices"), 1) + ", " + rule_mark(
            String("other_indptr"), 2) + ", \"other_shape\": [" + String(shape[0]) + ", " + String(shape[1]) + "], \"other_format\": \"" + (
            "csc" if by_column else "csr") + "\""
        words += a.members(feeds) if side == 0 else b_first.members(feeds)
        var here = r.backward.call(String("sparse.array_sample"), feeds, words, dims)
        if short == "subtract" and side == 1:
            here = r.backward.scale(here, Float32(-1))
        elif numbers:
            var asked = List[Int]()
            var said = a.members(asked) + b.members(asked) if side == 0 else b_first.members(asked) + a_other.members(asked)
            var clean = String(said[byte=2:])  # (without the first comma)
            var other = r.backward.call(String("sparse.array_sample"), asked, clean, dims)
            if short == "multiply":
                here = r.backward.mul(here, other)
            else:
                var mine = a_numbers if side == 0 else b_numbers
                var kept = String("where(gt(m,o),1,where(eq(m,o),0.5,0))") if short == "maximum" else String(
                    "where(lt(m,o),1,where(eq(m,o),0.5,0))")
                var slope = _formula(r.backward, kept, [String("m"), String("o")], [mine, other], List[String]())[0]
                here = r.backward.mul(here, slope)
        r.give(at, here)
    return True


def _fold(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, mean: Bool) raises -> Bool:
    """A sum is a product with ones."""
    var data_at = call.array("data")
    var shape = _extents(doc, root, String("shape"))
    if len(shape) != 2 or call.array("axis") >= 0:
        return False
    var a = _Handed()
    _taken(call, r, doc, root, String("data,") + _PLACES, String(""), String(""), False, a)
    var whole = call.at("axis") < 0
    var axis = (call.whole("axis", 0) + 2) % 2
    var g = r.gradient()
    var over = shape[0] * shape[1] if whole else shape[axis]
    var gs = r.backward.reshape(g, [1 if whole else shape[1 - axis]])
    if mean:
        gs = r.backward.scale(gs, Float32(1.0 / Float64(max(over, 1))))
    var x: Int
    var y: Int
    if whole or axis == 1:  # A 1: a number a row
        x = r.backward.full([shape[1]], Float32(1))
        y = _spread(r.backward, gs, [shape[0]]) if whole else gs
    else:  # A' 1: the numbers of X are g's
        x = gs
        y = r.backward.full([shape[0]], Float32(1))
    var feeds: List[Int] = [x, y]
    var words = rule_mark(String("x"), 0) + ", " + rule_mark(String("y"), 1) + a.members(feeds)
    r.give(data_at, r.backward.call(String("sparse.array_dot_gradient"), feeds, words, call.in_shapes[data_at].dims()))
    return True


def _numbers(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, short: String) raises -> Bool:
    var data_at = call.array("data")
    var other_at = call.array("other")
    var dims = call.out_shape.dims()
    if data_at < 0:
        return False
    var given = call.in_shapes[data_at].dims()
    if len(given) != len(dims):
        return False
    for k in range(len(dims)):  # small-loop(the array's axes)
        if dims[k] != given[k]:
            return False  # (a table of diagonals made again)
    if short == "negative":
        var g = r.gradient()
        r.give(data_at, r.backward.scale(g, Float32(-1)))
        return True
    var d = r.keep_input(data_at) if short != "scale" or r.wants(other_at) else -1
    if short == "abs":
        var g = r.gradient()
        r.give(data_at, r.backward.mul(g, r.backward.sign(d)))
        return True
    if short == "power":
        var n = call.real("n", 1.0)
        if call.array("n") >= 0:
            return False
        var g = r.gradient()
        if n == 1.0:
            r.give(data_at, r.backward.scale(g, Float32(1)))
            return True
        r.give(data_at, r.backward.mul(g, r.backward.scale(r.backward.power(d, Float32(n - 1.0)), Float32(n))))
        if n < 1.0:
            var size = r.guard.abs(r.guard.line(data_at))
            r.refuse_if(r.guard.compare(RULE_LT, size, r.guard.number(size, Float32(1e-30))), String("a stored zero has an infinite slope under a power below 1"))
        return True
    var a = _Handed()
    _taken(call, r, doc, root, String(_PLACES) + ",other", String(""), String(""), False, a)
    var one = other_at >= 0 and call.in_shapes[other_at].count() == 1
    var by = r.keep_input(other_at) if r.wants(other_at) and one else -1
    var g = r.gradient()
    if r.wants(data_at):  # (linear in the numbers: the same factor times g)
        r.give(data_at, _asked(r.backward, call.name, g, a, True, dims))
    if by >= 0:
        var total = r.backward.sum(r.backward.line(r.backward.mul(g, d)), [0])
        if short == "divide":
            var squared = r.backward.line(r.backward.mul(by, by))
            total = r.backward.scale(r.backward.div(total, squared), Float32(-1))
        r.give(other_at, r.backward.reshape(total, call.in_shapes[other_at].dims()))
    return True


def _moved(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, short: String) raises -> Bool:
    """The functions that move numbers (module note)."""
    var data_at = call.array("data")
    if data_at < 0:
        return False
    var given = call.in_shapes[data_at].dims()
    var count = call.in_shapes[data_at].count()
    if count >= SPARSE_MOST or count < 1:
        return False
    var matrix = _among(_MOVES, short)
    var name = call.name.copy()
    var dims = call.out_shape.dims()
    if short == "trace":  # (the sum of the diagonal, whose numbers are asked for)
        var shape = _extents(doc, root, String("shape"))
        if len(shape) != 2 or call.array("k") >= 0:
            return False
        var k = call.whole("k", 0)
        name = String("sparse.array_diagonal")
        dims = [max(min(shape[0] + min(k, 0), shape[1] - max(k, 0)), 0)]
        if dims[0] == 0:
            return False
    # (a conversion of a table of diagonals, and eliminate_zeros, leave the zeros out: they are asked with 0 there)
    var zeros_out = short == "eliminate_zeros" or _word(doc, root, String("format"), String("csr")) == "dia"
    for guard in range(2):  # small-loop(the backward, then the guard)
        var handed = _Handed()
        _taken(call, r, doc, root, String(_PLACES) + "," + _MORE, String(""), String(""), guard == 1, handed)
        if guard == 0:
            var d = r.keep_input(data_at) if zeros_out else -1
            var g = r.gradient()
            ref p = r.backward
            var places = p.reshape(p.add(_counting(p, count), p.full([1], Float32(1))), given)
            if zeros_out:
                places = p.mul(places, p.compare(RULE_NE, d, p.number(d, Float32(0))))
            var shown = p.line(_asked(p, name, places, handed, matrix, dims))
            var n = p.dim(shown, 0)
            var line = _spread(p, p.reshape(g, [1]), [n]) if short == "trace" else p.line(g)
            var weights = p.mul(line, p.compare(RULE_NE, shown, p.number(shown, Float32(0))))
            var at = _formula(p, String("where(gt(u,0),where(lt(u,n),u,n)-1,0)"), [String("u"), String("n")],
                              [shown, p.full([1], Float32(count))], List[String]())[0]
            var back = _add_at(p, [count], [at], [n], weights)
            r.give(data_at, r.backward.reshape(back, given))
            continue
        # (two places added are a third one's name: with 1 for every number a sum shows)
        var ones = r.guard.full(given, Float32(1))
        var times = r.guard.line(_asked(r.guard, name, ones, handed, matrix, dims))
        r.refuse_if(r.guard.compare(RULE_GT, times, r.guard.number(times, Float32(1))),
                    String("two numbers stored at one place are added"))
    return True


def arrays_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The programs of the rule of a function here; False: none for these arguments."""
    var short = _short(call.name)
    var matrix = _among(_MOVES, short) or _among(_NUMBERS, short) or _among(_JOINS, short) or short == "matmul"
    if call.output != (_DATA if matrix else 0):
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    if short == "dot" or short == "dot_adjoint":
        return _dot(call, r, doc, root, short == "dot_adjoint")
    if short == "matmul":
        return _matmul(call, r, doc, root)
    if _among(_JOINS, short):
        return _join(call, r, doc, root, short)
    if _among(_FOLDS, short):
        return _fold(call, r, doc, root, short == "mean")
    if _among(_NUMBERS, short):
        return _numbers(call, r, doc, root, short)
    return _moved(call, r, doc, root, short)


struct SparseArraysRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var short = _short(name)
        if short.byte_length() == 0:
            return -1
        var known = _among(_MOVES, short) or _among(_READS, short) or _among(_NUMBERS, short) or _among(_JOINS, short) or _among(
            _FOLDS, short) or _among(_PRODUCTS, short)
        return ARRAYS_RULE if known else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == ARRAYS_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if _short(name).byte_length() == 0:
            return String("")
        return String(". A sparse matrix' functions have a gradient in the numbers it stores (`data`), its pattern fixed, and a product in "
                      + "the dense block (`x`); the arithmetic of two matrices where the answer is csr or csc, a scale's `other` where it is "
                      + "one number. A greatest or least, a count, and what a constructor makes of arrays have none")

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_NONE

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return arrays_rule(call, r, arguments)


def rule_rows_sparse_arrays(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the matrix types' rules to one question of the rule door (module note)."""
    return rule_rows_of[SparseArraysRules](operation, ask, made)
