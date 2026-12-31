# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS OF sparse THAT PUT A MATRIX TOGETHER (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4): the
gradient of the values given, matrices sparse (their stored values, the pattern fixed: PyTorch's convention) or dense, through the
answer's `data`.

THE ONE IDEA. Each number answered IS one of the numbers given (a product of two for kron, a sum of two for kronsum): which one is
the function's to say, so the function is asked, with 1, 2, 3, .. in the place of the values. The answer's own numbers are then the
places its data reads, whatever the format, and the gradient is added back at those places. Nothing here knows a format's order.

  tril, triu, hstack, vstack, block_array, bmat, block_diag, diags, diags_array, spdiags,    y_j = v[place_j]
  swapaxes, permute_dims, matrix_transpose, expand_dims, find (its values)
  kron                                                                                       y_j = a[place_j] b[place'_j]
  kronsum                                                                                    y_j = a[place_j] + b[place'_j], either
                                                                                             may be missing: asked with 1/2 for it

WHAT IS NO ENTRY. A dense matrix' zeros are no entries (block_diag stores them), and find and kronsum leave out what comes to zero: a
number that is 0 there has the gradient 0, and a cell of the answer that no number fills (a 'dia' table, a block) none.
REFUSED in words: a matrix that stores one cell twice where the format adds the two (the answer is a sum no place names), more than
16,777,216 numbers (4,194,304 for kronsum), whose places float32 does not hold exactly.

CARE: once per node, output and set of shapes; the loops are over a call's matrices. One more call of the function (two for kron and
kronsum) when a gradient is asked, and one beside them in the guard where a matrix is sparse; none otherwise. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_GT, RULE_NE
from autograd.function_rule_parts import SPARSE_MAKE_FIRST
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _counting, _index
from autograd.rule_sparse import SPARSE_MOST, SparseArg, sparse_args, sparse_members_with
from autograd.rule_text import rule_row

comptime MAKE_NAMES: StaticString = """
sparse.kron,sparse.kronsum,sparse.tril,sparse.triu,sparse.hstack,sparse.vstack,sparse.block_array,sparse.bmat,sparse.block_diag
sparse.diags,sparse.diags_array,sparse.spdiags,sparse.swapaxes,sparse.permute_dims,sparse.matrix_transpose,sparse.expand_dims,sparse.find
"""

#: the output that holds the values: the fourth of a SparseMatrix (format, shape, nnz, data), the third of find
comptime _DATA = 3
comptime _FOUND = 2


def make_find(name: String) raises -> Int:
    var row = String("")
    return SPARSE_MAKE_FIRST if rule_row(MAKE_NAMES, name, row) >= 0 else -1


def make_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if make_find(name) < 0:
        return String("")
    return String(". Its rule serves the values it stores (`data`; find's V) in the numbers given, dense or by a sparse matrix's stored "
                  + "values, whose pattern is fixed; gradients are with respect to whichever of A, B, blocks, mats, diagonals and data it takes")


def _key_of(name: String) -> String:
    if name == "sparse.block_diag":
        return String("mats")
    if name == "sparse.diags" or name == "sparse.diags_array":
        return String("diagonals")
    if name == "sparse.spdiags":
        return String("data")
    if name.endswith("stack") or name == "sparse.block_array" or name == "sparse.bmat":
        return String("blocks")
    return String("A")


def _asked(call: RuleCall, mut s: RuleStatement, keys: List[String], data: List[Int]) raises -> Int:
    """The values the function answers for the numbers `data` in the place of its matrices'."""
    var args = List[Int]()
    var members = sparse_members_with(call, s, List[String](), keys, data, args)
    if call.name == "sparse.find":
        var found = s.p.call(call.name, args, members, call.out_shape.dims())  # (its first array of numbers is the rows)
        return s.p.output(found, _FOUND, call.out_shape.dims())
    var made = s.p.call(call.name, args, members, [2])  # (its first array of numbers is the shape)
    return s.p.output(made, _DATA, call.out_shape.dims())


def _shown(mut s: RuleStatement, a: SparseArg, zeros_out: Bool, first: Int, level: Float32) raises -> Int:
    """The numbers first + 1, first + 2, .. in the place of the matrix's own (`level` not 0: that number each), 0 where one that is 0
    is no entry."""
    var numbers: Int
    if level != Float32(0):
        numbers = s.p.full([a.count], level)
    else:
        var place = _counting(s.p, a.count)
        numbers = s.p.add(place, s.p.number(place, Float32(first + 1)))
    if zeros_out:
        numbers = s.p.mul(numbers, s.p.compare(RULE_NE, s.hold(a.values), s.p.number(numbers, Float32(0))))
    return numbers


def _like(mut s: RuleStatement, call: RuleCall, key: String, which: Int, numbers: Int) raises -> Int:
    """`numbers` in the extents of matrix `which` of argument `key` as the node holds it."""
    var seen = 0
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[k] != key and call.array_keys[k] != key + ".data":
            continue
        if seen == which:
            return s.p.reshape(numbers, s.p.dims(s.given[k]))
        seen += 1
    return numbers


def _read(mut s: RuleStatement, values: Int, shown: Int, count: Int) raises -> Int:
    """The values at the places `shown` names, counted from 1; 0 where it names none."""
    var line = s.p.line(shown)
    var names = s.formula(String("where(gt(u,0),where(lt(u,n),u,n)-1,0)"), [String("u"), String("n")], [line, s.constant(Float64(count))])
    var count_read = s.p.dim(line, 0)
    var held = s.hold(names)
    var there = _index(s.p, values, [held], [count_read])
    return s.p.mul(there, s.p.compare(RULE_NE, line, s.p.number(line, Float32(0))))


def make_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for its values, -1 where these arguments have none here."""
    if call.complex or call.output != (_FOUND if call.name == "sparse.find" else _DATA):
        return -1
    if call.name == "sparse.kron" or call.name == "sparse.kronsum":
        return _of_two(call, s, call.name == "sparse.kronsum")
    var key = _key_of(call.name)
    var given = sparse_args(call, s, key)
    if len(given) == 0:
        return -1
    var table = call.text("format", String("")) == "dia" and (key == "diagonals" or key == "data")
    var data = List[Int]()
    var ones = List[Int]()
    var values = List[Int]()
    var total = 0
    var stored = False
    for j in range(len(given)):  # small-loop(the call's matrices)
        # (the zeros of a dense matrix are no entries, but in block_diag's matrices and a table answered as it is)
        var zeros_out = given[j].dense and not table and call.name != "sparse.block_diag"
        if call.name == "sparse.find":
            zeros_out = True
        data.append(_like(s, call, key, j, _shown(s, given[j], zeros_out, total, Float32(0))))
        if s.side == 1:
            ones.append(_like(s, call, key, j, _shown(s, given[j], zeros_out, 0, Float32(1))))
        stored = stored or not given[j].dense
        values.append(given[j].values)
        total += given[j].count
    if total >= SPARSE_MOST:
        return -1
    var shown = _asked(call, s, [key], data)
    var made = _read(s, s.p.join(values, 0), shown, total)
    if stored and s.side == 1:
        # (two places added are a third one's name, and its value may be their sum: with 1 for every number a sum shows)
        var times = s.p.line(_asked(call, s, [key], ones))
        s.refuse(s.p.compare(RULE_GT, times, s.p.number(times, Float32(1))),
                 String("two numbers stored at one place are added"))
    s.refuse(s.p.compare(RULE_NE, s.hold(made), s.p.line(s.answer)),
             String("an entry of the answer is a sum of numbers stored at one place, or not one of the numbers given"))
    return made


def _of_two(call: RuleCall, mut s: RuleStatement, sum: Bool) raises -> Int:
    var first = sparse_args(call, s, String("A"))
    var second = sparse_args(call, s, String("B"))
    if len(first) != 1 or len(second) != 1 or max(first[0].count, second[0].count) >= SPARSE_MOST // (4 if sum else 1):
        return -1
    var keys: List[String] = [String("A"), String("B")]
    var parts = List[Int]()
    if s.side == 1 and not (first[0].dense and second[0].dense):
        # (as `make_state`: with 1 for each of A's numbers and 1/64 for each of B's, a product is 1/64 and a sum 1, 1/64 or both,
        # and nothing else where no two numbers stand at one place)
        var marks = List[Int]()
        marks.append(_like(s, call, keys[0], 0, _shown(s, first[0], sum or first[0].dense, 0, Float32(1))))
        marks.append(_like(s, call, keys[1], 0, _shown(s, second[0], sum or second[0].dense, 0, Float32(0.015625))))
        if _comes_first(call, String("B"), String("A")):
            marks.reverse()
        var times = s.p.line(_asked(call, s, keys, marks))
        var fine = String("1-eq(u,1)-eq(u,0.015625)-eq(u,1.015625)") if sum else String("1-eq(u,0.015625)-eq(u,0)")
        s.refuse(s.formula(fine, [String("u")], [times]), String("two numbers stored at one place are added"))
    for which in range(2):  # small-loop(A, then B: whose places are asked)
        var data = List[Int]()
        for j in range(2):  # small-loop(the two matrices)
            var a = first[0].copy() if j == 0 else second[0].copy()
            var numbers: Int
            if j == which:
                numbers = _shown(s, a, sum or a.dense, 0, Float32(0))
            elif sum:
                numbers = _shown(s, a, True, 0, Float32(0.5))
            else:  # (ones where the other has an entry: the product is the place)
                numbers = _shown(s, a, a.dense, 0, Float32(1))
            data.append(_like(s, call, keys[j], 0, numbers))
        if _comes_first(call, String("B"), String("A")):
            data.reverse()
        var shown = s.p.line(_asked(call, s, keys, data))
        if sum:
            shown = s.formula(String("floor(u)"), [String("u")], [shown])
        var mine = first[0].copy() if which == 0 else second[0].copy()
        parts.append(_read(s, mine.values, shown, mine.count))
    var made = s.p.add(parts[0], parts[1]) if sum else s.p.mul(parts[0], parts[1])
    s.refuse(s.formula(String("gt(abs(m-y),0.00001*abs(y))"), [String("m"), String("y")], [s.hold(made), s.p.line(s.answer)]),
             String("an entry of the answer is a sum of numbers stored at one place"))
    return made


def _comes_first(call: RuleCall, one: String, other: String) -> Bool:
    """Whether argument `one` is written before `other` in the node's arguments."""
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[k] == one or call.array_keys[k] == one + ".data":
            return True
        if call.array_keys[k] == other or call.array_keys[k] == other + ".data":
            return False
    return False
