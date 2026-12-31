# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A MATRIX ARGUMENT IN A RULE'S STATEMENT, DENSE OR SPARSE (lane w1106e, 2026-12-30; a leaf of the rule kit since lane w1110b):
`SparseArg`, its values and where each stands, and the steps the statements over one are written with. The families that take a
sparse matrix (sparse.linalg, the constructions of sparse, sparse.csgraph, utils.sparsefuncs, the embeddings of a graph) import
this and no other family. With them, the two steps of an eigenproblem that three of those families write: the refusal of two
equal values and a vector's own equations. Moved here unchanged from the module of sparse.linalg.

A SPARSE ARGUMENT is differentiated with respect to its STORED VALUES, its pattern fixed (spectral/rules_sparse.mojo says why).

CARE: once per node, output and set of shapes; the loops are over a call's arguments. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleCall, RuleProgram, RULE_EQ, RULE_LT
from autograd.function_rule_parts import SPARSE_NUMBERS, sparse_marker, sparse_turned
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _add_at, _counting, _index
from autograd.rule_text import rule_value_text as _value_text
from core.c_array_block import C_SPARSE_CSC, C_SPARSE_COO

#: whole numbers a float32 holds exactly: a row, a column or an entry's place above it has none
comptime SPARSE_MOST = 16777216


struct SparseArg(Copyable, Movable):
    """A matrix argument: `values` its numbers in a line, `row` and `col` where each stands, for a dense one every cell. `parts`:
    the three inputs of a sparse one as the node holds them; `table`: a dense one itself."""
    var dense: Bool
    var layout: Int
    var rows: Int
    var cols: Int
    var count: Int
    var values: Int
    var row: Int
    var col: Int
    var parts: List[Int]
    var table: Int

    def __init__(out self):
        self.dense = False
        self.layout = 0
        self.rows = -1
        self.cols = -1
        self.count = 0
        self.values = -1
        self.row = -1
        self.col = -1
        self.parts = List[Int]()
        self.table = -1

    def marker(self, first: Int, turned: Bool) -> String:
        """The argument of a call whose inputs from `first` on are `feeds`."""
        if self.dense:
            return String("{\"@input\": ") + String(first) + "}"
        if turned:
            return sparse_marker(sparse_turned(self.layout), self.cols, self.rows, first)
        return sparse_marker(self.layout, self.rows, self.cols, first)

    def feeds(self, mut s: RuleStatement, turned: Bool) raises -> List[Int]:
        """The inputs of a call that takes the matrix, or its transpose, as a constant."""
        if self.dense:
            var held = s.hold(self.table)
            return [s.p.transpose(held) if turned else held]
        var data = s.hold(self.values)
        if turned and self.layout == C_SPARSE_COO:
            return [data, self.parts[2], self.parts[1]]
        return [data, self.parts[1], self.parts[2]]


# ================================================================================================ the arguments
def sparse_args(call: RuleCall, mut s: RuleStatement, key: String) raises -> List[SparseArg]:
    """The matrices argument `key` gives (one, or a list's, in order); a vector is one row and a number one cell. Empty where one has a
    shape or a size no rule here reads."""
    var found = List[SparseArg]()
    var none = List[SparseArg]()
    var told = call.at(SPARSE_NUMBERS)
    var place = 0
    var k = 0
    while k < len(call.array_keys):  # small-loop(the node's array arguments)
        ref name = call.array_keys[k]
        if name == key:
            var a = SparseArg()
            a.dense = True
            var rank = s.p.rank(s.given[k])
            if rank > 2:
                return none^
            a.rows = s.p.dim(s.given[k], 0) if rank == 2 else 1
            a.cols = s.p.dim(s.given[k], -1) if rank > 0 else 1
            a.count = a.rows * a.cols
            if a.count < 1 or a.count > SPARSE_MOST:
                return none^
            a.table = s.p.reshape(s.given[k], [a.rows, a.cols])
            a.values = s.p.line(s.given[k])
            found.append(a^)
        elif name.endswith(".data"):
            var mine = String(name[byte=:name.byte_length() - 5]) == key
            var at = 3 * place
            place += 1
            if mine:
                if told < 0 or at + 2 >= len(call.values[told].numbers):
                    return none^
                var a = SparseArg()
                a.layout = Int(call.values[told].numbers[at])
                a.rows = Int(call.values[told].numbers[at + 1])
                a.cols = Int(call.values[told].numbers[at + 2])
                a.values = s.given[k]
                a.parts = [s.raw[k], s.raw[k + 1], s.raw[k + 2]]
                if s.p.rank(a.values) != 1 or a.rows < 1 or a.cols < 1 or max(a.rows, a.cols) >= SPARSE_MOST:
                    return none^
                a.count = s.p.dim(a.values, 0)
                if a.count < 1 or a.count >= SPARSE_MOST:
                    return none^
                var minor = s.given[k + 1]
                var major = s.given[k + 2]
                if a.layout != C_SPARSE_COO:
                    major = sparse_lines(s, major, a.count)
                a.row = minor if a.layout == C_SPARSE_CSC else major
                a.col = major if a.layout == C_SPARSE_CSC else minor
                found.append(a^)
            k += 2
        k += 1
    return found^


def sparse_lines(mut s: RuleStatement, pointers: Int, count: Int) raises -> Int:
    """`program_lines` in a statement's program."""
    return program_lines(s.p, pointers, count)


def program_lines(mut p: RuleProgram, pointers: Int, count: Int) raises -> Int:
    """The line (a csr matrix's row) of each of `count` entries: how many of the offsets are at or before it, less one."""
    var lines = p.dim(pointers, 0)
    var ones = p.full([lines], Float32(1))
    var marks = _add_at(p, [count + 1], [pointers], [lines], ones)
    var shape = p.shapes[marks]
    var seen = p.node(75, [marks], [0, 0, 0], List[Float32](), shape)  # (75: the session's cumsum)
    var here = p.narrow(seen, 0, 0, count)
    return p.sub(here, p.number(here, Float32(1)))


def sparse_cells(mut s: RuleStatement, mut a: SparseArg) raises:
    """`row` and `col` of a dense argument's cells, written where a statement asks for them."""
    if a.row >= 0:
        return
    var place = _counting(s.p, a.count)
    var width = s.constant(Float64(a.cols))
    a.row = s.hold(s.formula(String("floor((k+0.5)/w)"), [String("k"), String("w")], [place, width]))
    a.col = s.p.sub(place, s.p.scale(a.row, Float32(a.cols)))


def sparse_table(mut s: RuleStatement, a: SparseArg) raises -> Int:
    """The matrix as a dense one, repeated entries added."""
    if a.dense:
        return a.table
    return _add_at(s.p, [a.rows, a.cols], [a.row, a.col], [a.count], a.values)


def _is_list(key: String) -> Bool:
    """The arguments of the functions here that are lists of matrices."""
    return key == "blocks" or key == "mats" or key == "diagonals"


def sparse_members(call: RuleCall, s: RuleStatement, skip: List[String], mut args: List[Int]) raises -> String:
    """The node's own arguments as the members of a call of a rule's program, every array as the node holds it (`args`), without the
    ones `skip` names: the same function asked again."""
    return sparse_members_with(call, s, skip, List[String](), List[Int](), args)


def sparse_members_with(call: RuleCall, s: RuleStatement, skip: List[String], keys: List[String], data: List[Int],
                        mut args: List[Int]) raises -> String:
    """`sparse_members` with other numbers in the matrices the arguments `keys` give: `data`, one value a matrix in the order of the
    node's arguments, of the extents of what it stands for."""
    var words = String("")
    var listed = String("")
    var next = 0
    var told = call.at(SPARSE_NUMBERS)
    var place = 0
    var k = 0
    while k < len(call.array_keys):  # small-loop(the node's array arguments)
        var key = call.array_keys[k].copy()
        var first = len(args)
        var one: String
        if key.endswith(".data") and told >= 0:
            var short = String(key[byte=:key.byte_length() - 5])
            key = short^
            ref numbers = call.values[told].numbers
            one = sparse_marker(Int(numbers[3 * place]), Int(numbers[3 * place + 1]), Int(numbers[3 * place + 2]), first)
            place += 1
            for p in range(3):  # small-loop(the matrix's three parts)
                args.append(s.raw[k + p])
            k += 3
        else:
            one = String("{\"@input\": ") + String(first) + "}"
            args.append(s.raw[k])
            k += 1
        if key in keys:
            args[first] = data[next]
            next += 1
        # (a list's items follow one another: they are written as one list)
        if listed == key:
            var longer = String(words[byte=:words.byte_length() - 1])
            longer += ", " + one + "]"
            words = longer^
            continue
        if _is_list(key):
            listed = key.copy()
            one = String("[") + one + "]"
        if words.byte_length() > 0:
            words += ", "
        words += String("\"") + key + "\": " + one
    for j in range(len(call.keys)):  # small-loop(the call's named values)
        if call.keys[j] == SPARSE_NUMBERS or call.keys[j] == "device" or call.keys[j] in skip:
            continue
        var fine = True
        if words.byte_length() > 0:
            words += ", "
        words += String("\"") + call.keys[j] + "\": " + _value_text(call.values[j], fine)
    return words^


def sparse_extent(call: RuleCall, key: String, axis: Int) -> Int:
    """The rows (`axis` 0) or the columns (1) of matrix argument `key`, dense or sparse; -1 where they are not told."""
    var told = call.at(SPARSE_NUMBERS)
    var place = 0
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        ref name = call.array_keys[k]
        if name == key:
            var shape = call.in_shapes[call.array_inputs[k]]
            return shape.d[axis] if shape.ndim == 2 else -1
        if name.endswith(".data"):
            if name == key + ".data":
                return Int(call.values[told].numbers[3 * place + 1 + axis]) if told >= 0 else -1
            place += 1
    return -1


# ================================================================================================ eigenvalues
def eigen_apart(mut s: RuleStatement, values: Int, k: Int) raises:
    """Refuses two equal values among the k answered (k, 1 or 2 numbers each)."""
    if k < 2:
        return
    var wide = s.p.reshape(values, [k, s.p.shapes[values].count() // k])
    var c = s.p.dim(wide, 1)
    var same = s.p.compare(RULE_EQ, s.p.reshape(wide, [k, 1, c]), s.p.reshape(wide, [1, k, c]))
    var whole = s.p.sum(same, [2])
    var hit = s.p.compare(RULE_EQ, whole, s.p.number(whole, Float32(c)))
    s.refuse(s.p.mul(s.p.reshape(hit, [k, k]), s.p.pattern(k, RULE_LT)), String("two of the values answered are equal, and their vectors are any basis"))


def eigen_bordered(mut s: RuleStatement, table: Int, values: Int, vectors: Int, rest: Int) raises -> Int:
    """(n, k): how far each unit vector v_i of the symmetric `table` H (n, n) moves for the residual `rest` (n, k) of H v = w v:
    [[H - w_i I, -v_i], [v_i', 0]] [dv; dw] = [-rest_i; 0], everything but `rest` held."""
    var n = s.p.dim(vectors, 0)
    var k = s.p.dim(vectors, 1)
    var each = s.p.transpose(vectors)  # (k, n)
    var unit = s.p.reshape(s.p.pattern(n, RULE_EQ), [1, n, n])
    var core = s.p.sub(s.p.reshape(table, [1, n, n]), s.p.mul(unit, s.p.reshape(values, [k, 1, 1])))
    var above = s.p.join([core, s.p.scale(s.p.reshape(each, [k, n, 1]), Float32(-1))], 2)
    var below = s.p.pad(s.p.reshape(each, [k, 1, n]), 2, 0, 1)
    var system = s.hold(s.p.join([above, below], 1))
    var right = s.p.pad(s.p.reshape(s.p.scale(s.p.transpose(rest), Float32(-1)), [k, n, 1]), 1, 0, 1)
    var moved = s.call(String("linalg.solve"), [String("a"), String("b")], [system, right], [k, n + 1, 1])
    return s.p.transpose(s.p.reshape(s.p.narrow(moved, 1, 0, n), [k, n]))
