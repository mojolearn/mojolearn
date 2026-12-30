# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS OF sparse.linalg AS THEIR OWN FORMULAS (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4),
over autograd/function_rule_state.mojo.

A SPARSE ARGUMENT is differentiated with respect to its STORED VALUES, its pattern fixed, as PyTorch differentiates a sparse
tensor: the gradient of A has one number a stored entry (the tensor given as "data"), and an entry that is not stored has none. A
dense argument has its ordinary gradient. `SparseArg` is either one: its values, and the row and the column of each.

  spsolve, spsolve_triangular, splu_solve,   the implicit rule of A x = b at the answer x*: x = x* + A^-1 (b - A x*), A^-1 held, so
  cg, bicgstab, gmres, minres, bicg, cgs,    the backward is ONE solve with the transpose (spsolve on the same three arrays read
  tfqmr, qmr, lgmres, gcrotmk                the other way) and one product an entry; no dense matrix
  lsqr, lsmr                                 one more solve of the same kind with the transposed operator (damped: of [A; d I]), and
                                             one with A itself for the gradient in A; no dense matrix, no A'A; a full rank
  splu, factorized                           L and U of B = Pr A Pc with the permutations held: M = L^-1 B U^-1 - I,
                                             L (I + the strict lower part of M), (I + the upper part of M) U
  inv, expm, matrix_power                    X + X (I - A X); the dense exponential; repeated products; then the entries answered
  expm_multiply, funm_multiply_krylov        in the vector alone the same function of A'; in A, the times or u the dense function
  norm, onenormest                           over the entries; onenormest is the greatest column sum where it attains it
  eigsh, lobpcg, svds                        w_i + v_i' dA v_i; a vector by the bordered system of its own equations, which is regular
  eigs                                       where the value is simple; eigs in real and imaginary parts
  laplacian_nd_apply                         a symmetric linear map: the same call of the gradient

THE CONDITIONS, refused in words before any gradient is written: a solver that did not converge (its own info or istop), two equal
eigenvalues among those answered, onenormest's estimate below the greatest column sum, a singular system.
REFUSED for these arguments: a sparse right side, a generalized problem (M, B), more rows than the dense forms serve, spilu (which
entries it drops changes with the values: a preconditioner). A solver's start and preconditioner do not move its answer
(autograd/function_rules.mojo RULE_CONSTANTS).

CARE: once per node, output and set of shapes; the loops are over a call's arguments, a power's bits and a grid of times. State:
none. Unsafe memory operations: none."""
from autograd.function_rule_kit import (
    RuleCall, rule_mark, RULE_EQ, RULE_GE, RULE_GT, RULE_LE, RULE_LT, RULE_NE,
)
from autograd.function_rule_parts import SPARSE_FIRST, SPARSE_NUMBERS, sparse_marker, sparse_turned
from autograd.function_rule_state import RuleStatement, STATED_WHOLE
from autograd.function_rules_expr import rule_row
from autograd.function_rules_maps import _add_at, _counting, _index, _value_text
from core.c_array_block import C_SPARSE_CSC, C_SPARSE_COO
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT

comptime SPARSE_NAMES: StaticString = """
sparse.linalg.spsolve,sparse.linalg.spsolve_triangular,sparse.linalg.splu_solve,sparse.linalg.splu,sparse.linalg.factorized
sparse.linalg.cg,sparse.linalg.bicgstab,sparse.linalg.gmres,sparse.linalg.minres,sparse.linalg.bicg,sparse.linalg.cgs,sparse.linalg.tfqmr,sparse.linalg.qmr,sparse.linalg.lgmres,sparse.linalg.gcrotmk
sparse.linalg.lsqr,sparse.linalg.lsmr
sparse.linalg.inv,sparse.linalg.expm,sparse.linalg.matrix_power,sparse.linalg.norm,sparse.linalg.onenormest
sparse.linalg.expm_multiply,sparse.linalg.funm_multiply_krylov,sparse.linalg.laplacian_nd_apply
sparse.linalg.eigsh,sparse.linalg.eigs,sparse.linalg.svds,sparse.linalg.lobpcg
"""

#: whole numbers a float32 holds exactly: a row, a column or an entry's place above it has none
comptime SPARSE_MOST = 16777216
#: the order of the dense forms: products and exponentials, and one system a vector
comptime _MOST_ORDER = 2048
comptime _MOST_BORDERED = 512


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
def sparse_find(name: String) raises -> Int:
    var row = String("")
    return SPARSE_FIRST if rule_row(SPARSE_NAMES, name, row) >= 0 else -1


def sparse_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "sparse.linalg.spilu":
        return String(". An incomplete factorization drops entries by their size, so its factors jump where one is dropped: it is "
                      + "a preconditioner, and a solve does not move with it. splu has a rule")
    if sparse_find(name) < 0:
        return String("")
    if name.endswith(".eigsh") or name.endswith(".eigs") or name.endswith(".svds") or name.endswith(".lobpcg"):
        return String(". Its rule serves the values of a standard problem (no M, B or Y), and the vectors for an order of at most 512")
    if name.endswith(".splu") or name.endswith(".factorized"):
        return String(". Its rule serves the values of L and U in the stored values of A, for an order of at most 2048")
    if name.endswith(".norm"):
        return String(". Its rule serves every ord but 0, which counts")
    return String(". Its rule serves the first answer, in the stored values of A (its pattern is fixed) and a dense right side")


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
    """The line (a csr matrix's row) of each of `count` entries: how many of the offsets are at or before it, less one."""
    var lines = s.p.dim(pointers, 0)
    var ones = s.p.full([lines], Float32(1))
    var marks = _add_at(s.p, [count + 1], [pointers], [lines], ones)
    var shape = s.p.shapes[marks]
    var seen = s.p.node(75, [marks], [0, 0, 0], List[Float32](), shape)  # (75: the session's cumsum)
    var here = s.p.narrow(seen, 0, 0, count)
    return s.p.sub(here, s.p.number(here, Float32(1)))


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


def sparse_times(mut s: RuleStatement, a: SparseArg, x: Int, turned: Bool) raises -> Int:
    """A x, or A' x, of the matrix x (n, k)."""
    if a.dense:
        return s.p.matmul(s.p.transpose(a.table) if turned else a.table, x)
    var k = s.p.dim(x, 1)
    var to = a.col if turned else a.row
    var of = a.row if turned else a.col
    var read_at = _index(s.p, x, [of], [a.count])
    var each = s.p.mul(s.p.reshape(a.values, [a.count, 1]), read_at)
    return _add_at(s.p, [a.cols if turned else a.rows, k], [to], [a.count], each)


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
            key = String(key[byte=:key.byte_length() - 5])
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
            words = String(words[byte=:words.byte_length() - 1]) + ", " + one + "]"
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


# ================================================================================================ what a rule reads beside the answer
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


def _iterates(name: String) -> Bool:
    return (name.endswith(".cg") or name.endswith(".bicgstab") or name.endswith(".gmres") or name.endswith(".minres")
            or name.endswith(".bicg") or name.endswith(".cgs") or name.endswith(".tfqmr") or name.endswith(".qmr")
            or name.endswith(".lgmres") or name.endswith(".gcrotmk") or name.endswith(".lsqr") or name.endswith(".lsmr"))


def sparse_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents."""
    var n = sparse_extent(call, String("A"), 0)
    if n < 1:
        return
    ref name = call.name
    var count = call.out_shape.count()
    if _iterates(name) and call.output == 0:
        outputs.append(STATED_WHOLE + 1)  # (info, istop)
        dims.append(List[Int]())
    elif (name.endswith(".splu") or name.endswith(".factorized")) and (call.output == 7 or call.output == 8):
        # (of seven outputs, part j of output k is number k + 7 (j + 1): L's values 7, its indices 14 and offsets 21; U's one more)
        outputs = [STATED_WHOLE + call.output + 7, STATED_WHOLE + call.output + 14, STATED_WHOLE + 2, STATED_WHOLE + 3]
        dims = [[count], [n + 1], [n], [n]]
    elif (name.endswith(".inv") or name.endswith(".expm") or name.endswith(".matrix_power")) and call.output == 1:
        outputs = [STATED_WHOLE + 2, STATED_WHOLE + 3]
        dims = [[count], [n + 1]]
    elif name.endswith(".onenormest") and call.output == 2 and call.truth("compute_v", False):
        outputs = [1]
        dims = [[n]]
    elif (name.endswith(".eigsh") or name.endswith(".eigs")) and call.truth("return_eigenvectors", True) or name.endswith(".lobpcg"):
        var pairs = name.endswith(".eigs")
        if call.output > 1 or call.out_shape.ndim < 1:
            return
        var k = call.out_shape.d[0] if call.output == 0 else call.out_shape.d[1]
        outputs = [1 - call.output]
        var values: List[Int] = [k]
        var vectors: List[Int] = [n, k]
        if pairs:
            values.append(2)
            vectors.append(2)
        if call.output == 0:
            dims.append(vectors^)
        else:
            dims.append(values^)
    elif name.endswith(".svds") and call.output <= 2 and call.out_shape.ndim >= 1:
        if call.text("return_singular_vectors", String("true")) != "true" or not call.truth("return_singular_vectors", True):
            return
        var k = call.out_shape.d[1] if call.output == 0 else call.out_shape.d[0]
        for j in range(3):  # small-loop(u, s and vh)
            if j == call.output:
                continue
            var extents: List[Int] = [k]
            if j == 0:
                extents = [n, k]
            elif j == 2:
                extents = [k, sparse_extent(call, String("A"), 1)]
            outputs.append(j)
            dims.append(extents^)


# ================================================================================================ the statements
def sparse_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    ref name = call.name
    if name.endswith(".laplacian_nd_apply"):
        var x = s.arg(String("x"))
        if call.output != 0 or x < 0 or s.p.rank(x) < 1 or call.out_shape.count() != s.p.shapes[x].count():
            return -1
        var args = List[Int]()
        var members = sparse_members(call, s, List[String](), args)
        if len(args) != 1:
            return -1  # (a grid given as a tensor)
        return s.linear(name, args, members, members, s.p.dims(x))
    if call.complex and not name.endswith(".eigs"):
        return -1
    if name.endswith(".splu_solve"):
        return _by_factors(call, s) if call.output == 0 else -1
    var given = sparse_args(call, s, String("x") if name.endswith(".norm") else String("A"))
    if name.endswith(".expm_multiply") and len(given) == 0:
        return _stacked_action(call, s)
    if len(given) != 1:
        return -1
    var a = given[0].copy()
    if name.endswith(".norm"):
        return _norm(call, s, a)
    if name.endswith(".svds"):
        return _singular(call, s, a)
    if a.rows != a.cols and not (name.endswith(".lsqr") or name.endswith(".lsmr")):
        return -1
    if name.endswith(".eigsh") or name.endswith(".lobpcg"):
        return _eigen(call, s, a)
    if name.endswith(".eigs"):
        return _eigen_pairs(call, s, a)
    if name.endswith(".splu") or name.endswith(".factorized"):
        return _factors(call, s, a)
    if name.endswith(".onenormest"):
        return _estimate(call, s, a)
    if name.endswith(".inv") or name.endswith(".expm") or name.endswith(".matrix_power"):
        return _of_matrix(call, s, a)
    if call.output != 0:
        return -1
    if name.endswith(".expm_multiply") or name.endswith(".funm_multiply_krylov"):
        return _action(call, s, a)
    return _solved(call, s, a)


# ================================================================================================ systems
def _solve(mut s: RuleStatement, a: SparseArg, b: Int, turned: Bool, triangle: Int, unit: Bool) raises -> Int:
    """A^-1 b, or A'^-1 b, of the matrix b (n, k), A held. `triangle`: 0 a general matrix, 1 a lower one, -1 an upper one."""
    var n = a.rows
    var k = s.p.dim(b, 1)
    var args = a.feeds(s, turned)
    if a.dense:
        return s.call(String("linalg.solve"), [String("a"), String("b")], [args[0], b], [n, k])
    var right = b if k > 1 else s.p.reshape(b, [n])
    var name = String("sparse.linalg.spsolve") if triangle == 0 else String("sparse.linalg.spsolve_triangular")
    var texts = List[String]()
    for side in range(2):  # small-loop(the call, then its adjoint)
        var other = turned if side == 0 else not turned
        var words = String("\"A\": ") + a.marker(0, other) + ", " + rule_mark(String("b"), 3)
        if triangle != 0:
            var lower = (triangle > 0) != other
            words += String(", \"lower\": ") + (String("true") if lower else String("false"))
            words += String(", \"unit_diagonal\": ") + (String("true") if unit else String("false"))
        texts.append(words^)
    if a.layout == C_SPARSE_COO:
        # (a coordinate matrix is turned by exchanging its rows and columns, which its marker names: "col" is the second input)
        texts[1] = _exchanged(texts[1])
    args.append(right)
    var made = s.linear(name, args, texts[0], texts[1], s.p.dims(right))
    return s.p.reshape(made, [n, k])


def _exchanged(words: String) -> String:
    """A coordinate matrix's marker with its rows read where its columns are."""
    return words.replace("\"col\"", "\"@\"").replace("\"row\"", "\"col\"").replace("\"@\"", "\"row\"")


def _solved(call: RuleCall, mut s: RuleStatement, a: SparseArg) raises -> Int:
    var b = s.arg(String("b"))
    var least = call.name.endswith(".lsqr") or call.name.endswith(".lsmr")
    if b < 0 or s.p.rank(b) < 1 or s.p.rank(b) > 2 or s.p.dim(b, 0) != a.rows:
        return -1
    var k = s.p.shapes[b].count() // a.rows
    var known = s.p.reshape(s.answer, [a.cols, k])
    var right = s.p.reshape(b, [a.rows, k])
    if _iterates(call.name):
        if len(s.others) != 1:
            return -1
        var state = s.p.reshape(s.others[0], [1])
        if least:
            # (3 and 6: the condition's limit; 7: the iterations'; the others ended at a solution)
            s.refuse(s.formula(String("eq(i,3)+eq(i,6)+eq(i,7)"), [String("i")], [state]), String("the solver stopped before a solution"))
        else:
            s.refuse(s.p.compare(RULE_NE, state, s.p.number(state, Float32(0))), String("the solver did not converge"))
    if least:
        return _least(call, s, a, right, known)
    var unit = call.truth("unit_diagonal", False)
    var triangle = 0
    if call.name.endswith(".spsolve_triangular"):
        triangle = 1 if call.truth("lower", True) else -1
    var b_ = a.copy()
    if triangle != 0 and unit:
        # (the diagonal is not read: its entries are ones that do not move)
        sparse_cells(s, b_)
        var off = s.p.compare(RULE_NE, b_.row, b_.col)
        b_.values = s.p.mul(b_.values, off)
        if b_.dense:
            b_.table = s.p.reshape(b_.values, [a.rows, a.cols])
    var reached = sparse_times(s, b_, known, False)
    if triangle != 0 and unit:
        reached = s.p.add(reached, known)
    var shift = call.real("shift", 0.0)
    if shift != 0.0:
        if a.rows > _MOST_ORDER:
            return -1
        reached = s.p.sub(reached, s.p.scale(known, Float32(shift)))
        var system = s.hold(s.p.sub(sparse_table(s, a), s.p.scale(s.p.pattern(a.rows, RULE_EQ), Float32(shift))))
        var moved = s.call(String("linalg.solve"), [String("a"), String("b")], [system, s.p.sub(right, reached)], [a.rows, k])
        return s.p.reshape(s.p.add(known, moved), call.out_shape.dims())
    var rest = s.p.sub(right, reached)
    if a.dense and triangle != 0:
        var system = s.hold(_with_ones(s, b_.table) if unit else a.table)
        var moved = s.call(String("linalg.solve"), [String("a"), String("b")], [system, rest], [a.rows, k])
        return s.p.reshape(s.p.add(known, moved), call.out_shape.dims())
    return s.p.reshape(s.p.add(known, _solve(s, a, rest, False, triangle, unit)), call.out_shape.dims())


def _with_ones(mut s: RuleStatement, table: Int) raises -> Int:
    return s.p.add(table, s.p.pattern(s.p.dim(table, 0), RULE_EQ))


def _least(call: RuleCall, mut s: RuleStatement, a: SparseArg, right: Int, known: Int) raises -> Int:
    """x = x0 + B+ (c - B x0), B+ the pseudoinverse of B = A, c = b (damped: B = [A; d I], c = [b; d x0]), whose derivative at a full
    rank is B+ (dc - dB x) + B+ B+' dB' r + (I - B+ B) dB' B+' (x - x0), r = c - B x. B+ and B+' are never formed: each product is
    ONE solve of the same kind, with B or with its transpose, so the gradient in b is one solve with the transposed operator and
    the one in A one more. No product A'A and no inverse (they would square A's condition)."""
    var m = a.rows
    var n = a.cols
    var damp = call.real("damp", 0.0)
    var start = s.arg(String("x0"))
    var from_start = -1
    if start >= 0:
        from_start = s.p.reshape(start, [n, 1])
    var base = a.copy()
    base.values = s.hold(a.values)
    if a.dense:
        base.table = s.hold(a.table)
    var reached = sparse_times(s, a, known, False)
    var lost = s.p.sub(right, reached)  # b - A x, x held
    var whole = lost
    if damp != 0.0:
        var short = s.p.scale(known, Float32(-1))
        if start >= 0:
            short = s.p.sub(from_start, known)
        short = s.p.scale(short, Float32(damp))
        whole = s.p.join([lost, short], 0)
        base = _damped(s, base, damp)
    var moved = _pseudo(call, s, base, s.p.line(whole), False)
    if _moves_matrix(s):
        var still = s.hold(lost)
        var pulled = sparse_times(s, a, still, True)  # A' r, A moving
        var turned = s.p.sub(pulled, s.hold(pulled))
        var up = _pseudo(call, s, base, s.p.line(turned), True)
        var bent = _pseudo(call, s, base, up, False)
        moved = s.p.add(moved, bent)
    if n > base.rows:
        # more unknowns than rows: x is the solution nearest to x0, and moves with the row space of A
        var out_of = known
        var step = -1
        if start >= 0:
            var held_start = s.hold(from_start)
            out_of = s.p.sub(known, held_start)
            step = s.p.sub(from_start, held_start)
        if _moves_matrix(s):
            var prices = s.hold(_pseudo(call, s, base, s.p.line(out_of), True))
            var pulled = sparse_times(s, a, s.p.reshape(prices, [m, 1]), True)
            var turned = s.p.sub(pulled, s.hold(pulled))
            step = turned if step < 0 else s.p.add(step, turned)
        if step >= 0:
            var seen = sparse_times(s, base, step, False)
            var within = _pseudo(call, s, base, s.p.line(seen), False)
            var beside = s.p.sub(s.p.line(step), within)
            moved = s.p.add(moved, beside)
    if s.side == 1:
        # A FULL RANK, asked of the solver itself: the shorter side's space is all of B's, so what B+ B (or its transpose) does to
        # an irregular vector is nothing. Where it does something the solution jumps with the smallest change of A
        var tall = n <= base.rows
        var length = min(n, base.rows)
        var place = _counting(s.p, length)
        var probe = s.formula(String("1.5+sin(1.7*k*k+0.6)"), [String("k")], [place])
        var seen = sparse_times(s, base, s.p.reshape(probe, [length, 1]), not tall)
        var again = _pseudo(call, s, base, s.p.line(seen), not tall)
        var off = s.formula(String("gt(abs(p-q),0.003)"), [String("p"), String("q")], [probe, again])
        s.refuse(off, String("the columns of A (or, where it has more of them than rows, its rows) depend on one another"))
    var line = s.p.line(known)
    return s.p.reshape(s.p.add(line, moved), call.out_shape.dims())


def _damped(mut s: RuleStatement, a: SparseArg, damp: Float64) raises -> SparseArg:
    """[A; d I] of the held matrix A, by the library's own vstack: its values, indices and offsets."""
    var n = a.cols
    var made = SparseArg()
    made.rows = a.rows + n
    made.cols = n
    if a.dense:
        var unit = s.p.scale(s.p.pattern(n, RULE_EQ), Float32(damp))
        made.dense = True
        made.table = s.hold(s.p.join([a.table, unit], 0))
        made.values = s.p.line(made.table)
        made.count = made.rows * n
        return made^
    # (the outputs of a SparseMatrix: its first array of numbers is the shape; 3 the values, 4 the indices, 5 the offsets)
    var line = s.p.full([n], Float32(damp))
    var square = s.p.call(String("sparse.diags"), [line], String("\"diagonals\": [{\"@input\": 0}], \"format\": \"csr\""), [2])
    var size = s.p.output(square, 3, [n])
    var places = s.p.output(square, 4, [n])
    var offsets = s.p.output(square, 5, [n + 1])
    var args = a.feeds(s, False)
    args.append(size)
    args.append(places)
    args.append(offsets)
    var words = String("\"blocks\": [") + a.marker(0, False) + ", " + sparse_marker(C_SPARSE_CSR, n, n, 3)
    words += "], \"format\": \"csr\", \"dtype\": \"float32\""
    var both = s.p.call(String("sparse.vstack"), args, words, [2])
    made.layout = C_SPARSE_CSR
    made.count = a.count + n
    made.values = s.p.output(both, 3, [made.count])
    var indices = s.p.output(both, 4, [made.count])
    var pointers = s.p.output(both, 5, [made.rows + 1])
    made.parts = [made.values, indices, pointers]
    made.col = s.p.values(indices, True)
    made.row = sparse_lines(s, s.p.values(pointers, True), made.count)
    return made^


def _pseudo(call: RuleCall, mut s: RuleStatement, a: SparseArg, v: Int, turned: Bool) raises -> Int:
    """The least-squares solution of least norm of A y = v (`turned`: of A' y = v) of the vector v, A held, by the call's own solver.
    Linear in v; its adjoint is the same solve with the other operator."""
    var own = a.feeds(s, turned)
    var after = own.copy()
    if a.dense:
        after = a.feeds(s, not turned)
    var limit = String("iter_lim") if call.name.endswith(".lsqr") else String("maxiter")
    var rest = String(", ") + rule_mark(String("b"), len(own)) + ", \"atol\": 1e-07, \"btol\": 1e-07, \"conlim\": 0.0, \"" + limit
    rest += String("\": ") + String(4 * (a.rows + a.cols) + 16)
    var first = String("\"A\": ") + a.marker(0, turned) + rest
    var second = String("\"A\": ") + a.marker(0, not turned) + rest
    if not a.dense and a.layout == C_SPARSE_COO:
        second = _exchanged(second)  # (as `_solve`: the marker names the rows where the columns were)
    var args = own.copy()
    args.append(v)
    return s.linear_by(call.name, args, first, after, second, [a.rows if turned else a.cols])


def _by_factors(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """Pr A Pc = L U: row i of A is row perm_r[i] of L U, and column j its column perm_c[j]."""
    var lower = sparse_args(call, s, String("L"))
    var upper = sparse_args(call, s, String("U"))
    var rhs = s.arg(String("rhs"))
    var rows = s.arg(String("perm_r"))
    var cols = s.arg(String("perm_c"))
    if len(lower) != 1 or len(upper) != 1 or rhs < 0 or rows < 0 or cols < 0 or s.p.rank(rhs) < 1 or lower[0].dense or upper[0].dense:
        return -1
    var n = lower[0].rows
    if lower[0].cols != n or upper[0].rows != n or upper[0].cols != n or s.p.dim(rhs, 0) != n:
        return -1
    var k = s.p.shapes[rhs].count() // n
    var turned = call.text("trans", String("N")) != "N"
    var l = lower[0].copy()
    # (L's diagonal is ones)
    l.values = s.p.mul(l.values, s.p.compare(RULE_NE, l.row, l.col))
    var u = upper[0].copy()
    var into = cols if turned else rows
    var back = rows if turned else cols
    var c = _add_at(s.p, [n, k], [into], [n], s.p.reshape(rhs, [n, k]))
    var z = _add_at(s.p, [n, k], [back], [n], s.p.reshape(s.answer, [n, k]))
    var w: Int
    if turned:  # U' w = c, L' z = w
        w = s.hold(s.p.add(sparse_times(s, l, z, True), z))
        w = s.p.add(w, _solve(s, u, s.p.sub(c, sparse_times(s, u, w, True)), True, -1, False))
        var reached = s.p.add(sparse_times(s, l, z, True), z)
        z = s.p.add(z, _solve(s, lower[0], s.p.sub(w, reached), True, 1, True))
    else:  # L w = c, U z = w
        w = s.hold(sparse_times(s, u, z, False))
        w = s.p.add(w, _solve(s, lower[0], s.p.sub(c, s.p.add(sparse_times(s, l, w, False), w)), False, 1, True))
        z = s.p.add(z, _solve(s, u, s.p.sub(w, sparse_times(s, u, z, False)), False, -1, False))
    return s.p.reshape(_index(s.p, z, [back], [n]), call.out_shape.dims())


# ================================================================================================ matrices answered
def sparse_picked(mut s: RuleStatement, table: Int, indices: Int, pointers: Int, count: Int) raises -> Int:
    """The entries of a dense matrix a csr answer stores."""
    var lines = sparse_lines(s, pointers, count)
    return _index(s.p, table, [lines, indices], [count])


def _factors(call: RuleCall, mut s: RuleStatement, a: SparseArg) raises -> Int:
    var n = a.rows
    if n > _MOST_ORDER or len(s.others) != 4:
        return -1
    var mine = a.copy()
    sparse_cells(s, mine)
    var count = call.out_shape.count()
    var row = _index(s.p, s.others[2], [mine.row], [mine.count])
    var col = _index(s.p, s.others[3], [mine.col], [mine.count])
    var b = _add_at(s.p, [n, n], [row, col], [mine.count], mine.values)
    var lines = sparse_lines(s, s.others[1], count)
    var own = s.hold(_add_at(s.p, [n, n], [lines, s.others[0]], [count], s.p.reshape(s.answer, [count])))
    var of_lower = call.output == 7
    var keys: List[String] = [String("a"), String("b")]
    var flag: List[String] = [String("lower")]
    var yes: List[SchemaValue] = [SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String(""))]
    var solver = String("linalg.solve_triangular")
    var dims: List[Int] = [n, n]
    var unit = s.p.pattern(n, RULE_EQ)
    var within: Int  # L^-1 B U^-1, the identity but for what moves
    var held = s.hold(b)
    var turned: Int
    if of_lower:
        var upper = s.hold(s.p.mul(s.call_with(solver, keys, [own, held], flag, yes, dims), s.p.pattern(n, RULE_LE)))
        turned = s.p.transpose(s.call_with(solver, keys, [own, b], flag, yes, dims))
        within = s.p.transpose(s.call_with(solver, keys, [s.p.transpose(upper), turned], flag, yes, dims))
        var part = s.p.mul(s.p.sub(within, unit), s.p.pattern(n, RULE_GT))
        return s.p.reshape(_index(s.p, s.p.add(own, s.p.matmul(own, part)), [lines, s.others[0]], [count]), call.out_shape.dims())
    var solved = s.call_with(solver, keys, [s.p.transpose(own), s.p.transpose(held)], flag, yes, dims)
    var lower = s.hold(s.p.mul(s.p.transpose(solved), s.p.pattern(n, RULE_GE)))
    turned = s.p.transpose(s.call_with(solver, keys, [lower, b], flag, yes, dims))
    within = s.p.transpose(s.call_with(solver, keys, [s.p.transpose(own), turned], flag, yes, dims))
    var part = s.p.mul(s.p.sub(within, unit), s.p.pattern(n, RULE_LE))
    return s.p.reshape(_index(s.p, s.p.add(own, s.p.matmul(part, own)), [lines, s.others[0]], [count]), call.out_shape.dims())


def _power(mut s: RuleStatement, table: Int, power: Int) raises -> Int:
    """The matrix to a whole power of 1 or more, by repeated squaring."""
    var made = -1
    var square = table
    var left = power
    while left > 0:  # small-loop(the bits of a whole power)
        if left % 2 == 1:
            made = square if made < 0 else s.p.matmul(made, square)
        left //= 2
        if left > 0:
            square = s.p.matmul(square, square)
    return made


def _of_matrix(call: RuleCall, mut s: RuleStatement, a: SparseArg) raises -> Int:
    """inv, expm and matrix_power: the dense answer, and of a sparse one the entries it stores."""
    var n = a.rows
    if n > _MOST_ORDER:
        return -1
    var parts = call.output == 1 and len(s.others) == 2
    if not parts and call.output != 0:
        return -1
    var table = sparse_table(s, a)
    var made: Int
    if call.name.endswith(".expm"):
        made = s.call(String("linalg.expm"), [String("A")], [table], [n, n])
    elif call.name.endswith(".matrix_power"):
        var power = call.whole("power", -1)
        if power < 1:
            return -1  # (the identity for 0: constant)
        made = _power(s, table, power)
    else:
        if not parts:
            return -1
        var count = call.out_shape.count()
        var lines = sparse_lines(s, s.others[1], count)
        var known = _add_at(s.p, [n, n], [lines, s.others[0]], [count], s.p.reshape(s.answer, [count]))
        var rest = s.p.sub(s.p.pattern(n, RULE_EQ), s.p.matmul(table, known))
        made = s.p.add(known, s.p.matmul(known, rest))
    if not parts:
        return made
    return s.p.reshape(sparse_picked(s, made, s.others[0], s.others[1], call.out_shape.count()), call.out_shape.dims())


# ================================================================================================ norms
def _greatest(mut s: RuleStatement, line: Int, least: Bool) raises -> Int:
    if least:
        return s.p.scale(s.p.worst(s.p.scale(line, Float32(-1))), Float32(-1))
    return s.p.worst(line)


def _norm(call: RuleCall, mut s: RuleStatement, given: SparseArg) raises -> Int:
    var a = given.copy()
    sparse_cells(s, a)
    var order = 2.0
    var frobenius = True  # (ord None or 'fro')
    var at = call.at("ord")
    if at >= 0:
        frobenius = False
        if call.values[at].kind == SCHEMA_VALUE_TEXT:
            ref word = call.values[at].text
            if word == "fro":
                frobenius = True
            elif word == "inf" or word == "-inf":
                order = 1e308 if word == "inf" else -1e308
            else:
                return -1
        else:
            order = max(min(call.values[at].number, 1e308), -1e308)
    var axes = call.whole_list("axis")
    var size = s.p.abs(a.values)
    var root = String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),0)")
    if len(axes) != 1:
        if frobenius:
            return s.formula(root, [String("q")], [s.total(s.p.mul(a.values, a.values))])
        if order == 2.0:
            if max(a.rows, a.cols) > _MOST_ORDER:
                return -1
            var every = s.call(String("linalg.svdvals"), [String("a")], [sparse_table(s, a)], [min(a.rows, a.cols)])
            return s.p.narrow(every, 0, 0, 1)
        var by_column = order == 1.0 or order == -1.0
        if not by_column and abs(order) != 1e308:
            return -1
        var sums = _add_at(s.p, [a.cols if by_column else a.rows], [a.col if by_column else a.row], [a.count], size)
        return _greatest(s, sums, order < 0.0)
    # the vectors along one axis: 0 the columns, 1 the rows
    var by_column = axes[0] == 0 or axes[0] == -2
    var lines = a.cols if by_column else a.rows
    var place = a.col if by_column else a.row
    if frobenius or order == 2.0:
        var squares = _add_at(s.p, [lines], [place], [a.count], s.p.mul(a.values, a.values))
        return s.formula(root, [String("q")], [squares])
    if order == 0.0:
        return -1
    if order == 1.0:
        return _add_at(s.p, [lines], [place], [a.count], size)
    if abs(order) == 1e308:
        if a.rows * a.cols > SPARSE_MOST:
            return -1
        var table = s.p.abs(sparse_table(s, a))
        var over: List[Int] = [0 if by_column else 1]
        if order < 0.0:
            return s.p.line(s.p.scale(s.p.largest(s.p.scale(table, Float32(-1)), over), Float32(-1)))
        return s.p.line(s.p.largest(table, over))
    var number = s.constant(order)
    var each = s.formula(String("where(gt(v,0),pow(where(gt(v,0),v,1),p),0)"), [String("v"), String("p")], [size, number])
    var sums = _add_at(s.p, [lines], [place], [a.count], each)
    return s.formula(String("where(gt(v,0),pow(where(gt(v,0),v,1),1/p),0)"), [String("v"), String("p")], [sums, number])


def _estimate(call: RuleCall, mut s: RuleStatement, given: SparseArg) raises -> Int:
    var a = given.copy()
    if call.output == 2:
        if len(s.others) != 1:
            return -1
        return s.p.reshape(sparse_times(s, a, s.p.reshape(s.others[0], [a.rows, 1]), False), call.out_shape.dims())
    if call.output != 0:
        return -1  # (v: a vector of signs or a unit vector, constant)
    sparse_cells(s, a)
    var sums = _add_at(s.p, [a.cols], [a.col], [a.count], s.p.abs(a.values))
    var most = s.p.worst(sums)
    s.refuse(s.formula(String("gt(m-y,0.0001*m)"), [String("m"), String("y")], [s.hold(most), s.p.reshape(s.answer, [1])]),
             String("the estimate is below the greatest column sum, and of which columns it is made is not told"))
    return most


# ================================================================================================ functions of a matrix by a vector
def _times_of(call: RuleCall) raises -> List[Float64]:
    """The times of an expm_multiply (one number, a list, or SciPy's grid); empty where they are not numbers of the call."""
    var times = List[Float64]()
    var at = call.at("t")
    if at >= 0:
        if len(call.values[at].numbers) > 0:
            return call.values[at].numbers.copy()
        times.append(call.values[at].number)
        return times^
    if call.at("start") < 0:
        times.append(1.0)
        return times^
    var first = call.real("start", 0.0)
    var last = call.real("stop", 0.0)
    var num = call.whole("num", 50)
    var steps = num - 1 if call.truth("endpoint", True) else num
    for j in range(num):  # small-loop(the grid of times: at most 64 are served)
        times.append(first + (last - first) * Float64(j) / Float64(max(steps, 1)))
    return times^


def _action(call: RuleCall, mut s: RuleStatement, a: SparseArg) raises -> Int:
    var krylov = call.name.endswith(".funm_multiply_krylov")
    var key = String("b") if krylov else String("B")
    var b = s.arg(key)
    if b < 0 or s.p.rank(b) < 1 or s.p.rank(b) > 2 or s.p.dim(b, 0) != a.rows:
        return -1
    var n = a.rows
    var k = s.p.shapes[b].count() // n
    var u = s.arg(String("u"))
    var times = _times_of(call)
    var single = call.out_shape.count() == n * k and len(times) == 1
    if single and u < 0 and not _moves_matrix(s) and not a.dense:
        # linear in the vector: the adjoint is the same function of the transpose
        var texts = List[String]()
        for side in range(2):  # small-loop(the call, then its adjoint)
            var words = String("\"A\": ") + a.marker(0, side == 1) + ", " + rule_mark(key, 3)
            for j in range(len(call.keys)):  # small-loop(the call's named values)
                if call.keys[j] != SPARSE_NUMBERS and call.keys[j] != "device":
                    var fine = True
                    words += String(", \"") + call.keys[j] + "\": " + _value_text(call.values[j], fine)
            texts.append(words^)
        if a.layout == C_SPARSE_COO:
            texts[1] = _exchanged(texts[1])
        var args = a.feeds(s, False)
        args.append(b)
        return s.linear(call.name, args, texts[0], texts[1], s.p.dims(b))
    if n > _MOST_ORDER or len(times) < 1 or len(times) > 64 or call.out_shape.count() != len(times) * n * k:
        return -1
    var table = sparse_table(s, a)
    var right = s.p.reshape(b, [n, k])
    if krylov:
        var made = _function_of(s, s.p.scale(table, Float32(times[0])), call.text("f", String("")))
        return s.p.matmul(made, right) if made >= 0 else -1
    var m = n
    if u >= 0:
        # exp of [[A, u], [0, 0]] holds the integral of exp(s A) u beside exp(A)
        if s.p.shapes[u].count() != n:
            return -1
        m = n + 1
        table = s.p.pad(s.p.join([table, s.p.reshape(u, [n, 1])], 1), 0, 0, 1)
        right = s.p.join([right, s.p.full([1, k], Float32(1))], 0)
    var answers = List[Int]()
    for j in range(len(times)):  # small-loop(the times: at most 64)
        var grown = s.call(String("linalg.expm"), [String("A")], [s.p.scale(table, Float32(times[j]))], [m, m])
        answers.append(s.p.reshape(s.p.narrow(s.p.matmul(grown, right), 0, 0, n), [1, n, k]))
    return s.p.reshape(s.p.join(answers, 0), call.out_shape.dims())


def _moves_matrix(s: RuleStatement) -> Bool:
    return s.wants(String("A")) or s.wants(String("A.data"))


def _stacked_action(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """A dense stack (b, n, n) by the vectors (b, n), at one time."""
    var a = s.arg(String("A"))
    var b = s.arg(String("B"))
    var times = _times_of(call)
    if (a < 0 or b < 0 or s.p.rank(a) != 3 or s.p.rank(b) != 2 or len(times) != 1 or s.arg(String("u")) >= 0
            or call.out_shape.count() != s.p.shapes[b].count() or s.p.dim(b, 0) != s.p.dim(a, 0) or s.p.dim(b, 1) != s.p.dim(a, 1)):
        return -1
    var grown = s.call(String("linalg.expm"), [String("A")], [s.p.scale(a, Float32(times[0]))], s.p.dims(a))
    return s.p.reshape(s.p.matmul(grown, s.p.reshape(b, [s.p.dim(b, 0), s.p.dim(b, 1), 1])), call.out_shape.dims())


def _function_of(mut s: RuleStatement, a: Int, word: String) raises -> Int:
    """The matrix function `word` of a: the exponential's, its logarithm and square root, and the four made of exponentials; sine and
    cosine are the blocks of exp([[0, -a], [a, 0]])."""
    var n = s.p.dim(a, 0)
    var dims: List[Int] = [n, n]
    var key: List[String] = [String("A")]
    if word == "exp":
        return s.call(String("linalg.expm"), key, [a], dims)
    if word == "log":
        return s.call(String("linalg.logm"), key, [a], dims)
    if word == "sqrt":
        return s.call(String("linalg.sqrtm"), key, [a], dims)
    if word == "sin" or word == "cos":
        var less = s.p.scale(a, Float32(-1))
        var both = s.p.join([s.p.pad(less, 1, n, 0), s.p.pad(a, 1, 0, n)], 0)
        var turned = s.call(String("linalg.expm"), key, [both], [2 * n, 2 * n])
        return s.p.narrow(s.p.narrow(turned, 1, 0, n), 0, n if word == "sin" else 0, n)
    if word != "sinh" and word != "cosh" and word != "tanh":
        return -1
    var up = s.call(String("linalg.expm"), key, [a], dims)
    var down = s.call(String("linalg.expm"), key, [s.p.scale(a, Float32(-1))], dims)
    var sinh = s.p.scale(s.p.sub(up, down), Float32(0.5))
    if word == "sinh":
        return sinh
    var cosh = s.p.scale(s.p.add(up, down), Float32(0.5))
    return cosh if word == "cosh" else s.call(String("linalg.solve"), [String("a"), String("b")], [cosh, sinh], dims)


# ================================================================================================ eigenvalues
def _apart(mut s: RuleStatement, values: Int, k: Int) raises:
    """Refuses two equal values among the k answered (k, 1 or 2 numbers each)."""
    if k < 2:
        return
    var wide = s.p.reshape(values, [k, s.p.shapes[values].count() // k])
    var c = s.p.dim(wide, 1)
    var same = s.p.compare(RULE_EQ, s.p.reshape(wide, [k, 1, c]), s.p.reshape(wide, [1, k, c]))
    var whole = s.p.sum(same, [2])
    var hit = s.p.compare(RULE_EQ, whole, s.p.number(whole, Float32(c)))
    s.refuse(s.p.mul(s.p.reshape(hit, [k, k]), s.p.pattern(k, RULE_LT)), String("two of the values answered are equal, and their vectors are any basis"))


def _by_entries(mut s: RuleStatement, given: SparseArg, left: Int, right: Int) raises -> Int:
    """(1, k): the sum over the entries of what each moved by, times left (rows, k) at its row and right (columns, k) at its column."""
    var a = given.copy()
    sparse_cells(s, a)
    var step = s.p.sub(a.values, s.hold(a.values))
    var weight = s.hold(s.p.mul(_index(s.p, left, [a.row], [a.count]), _index(s.p, right, [a.col], [a.count])))
    return s.p.matmul(s.p.reshape(step, [1, a.count]), weight)


def _bordered(mut s: RuleStatement, table: Int, values: Int, vectors: Int, rest: Int) raises -> Int:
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


def _again(call: RuleCall, mut s: RuleStatement, key: String, dims: List[Int]) raises -> Int:
    """The same call with its vectors asked for (`key` true), whose first output has extents `dims`."""
    var args = List[Int]()
    var members = sparse_members(call, s, [key], args)
    return s.p.call(call.name, args, members + ", \"" + key + "\": true", dims)


def _eigen(call: RuleCall, mut s: RuleStatement, a: SparseArg) raises -> Int:
    var n = a.rows
    if (call.output > 1 or call.array("M") >= 0 and not call.name.endswith(".lobpcg") or call.array("M.data") >= 0
            and not call.name.endswith(".lobpcg") or call.array("B") >= 0 or call.array("B.data") >= 0 or call.array("Y") >= 0
            or call.text("mode", String("normal")) != "normal"):
        return -1
    var k = call.out_shape.d[0] if call.output == 0 else call.out_shape.d[1]
    var values = s.answer
    var vectors: Int
    if call.output == 1:
        if len(s.others) != 1:
            return -1
        values = s.others[0]
        vectors = s.answer
    elif len(s.others) == 1:
        vectors = s.others[0]
    else:
        var called = _again(call, s, String("return_eigenvectors"), [k])
        vectors = s.p.output(called, 1, [n, k])
    values = s.p.reshape(values, [k])
    vectors = s.p.reshape(vectors, [n, k])
    _apart(s, values, k)
    if call.output == 0:
        return s.p.add(s.p.reshape(values, [1, k]), _by_entries(s, a, vectors, vectors))
    if n + 1 > _MOST_BORDERED:
        return -1
    var rest = s.p.sub(sparse_times(s, a, vectors, False), s.p.mul(vectors, s.p.reshape(values, [1, k])))
    return s.p.add(vectors, _bordered(s, s.hold(sparse_table(s, a)), values, vectors, rest))


def _singular(call: RuleCall, mut s: RuleStatement, a: SparseArg) raises -> Int:
    var n = a.rows
    var m = a.cols
    if call.output > 2 or call.out_shape.ndim < 1:
        return -1
    var k = call.out_shape.d[1] if call.output == 0 else call.out_shape.d[0]
    var parts = List[Int]()
    if len(s.others) == 2:
        var next = 0
        for j in range(3):  # small-loop(u, s and vh)
            if j == call.output:
                parts.append(s.answer)
            else:
                parts.append(s.others[next])
                next += 1
    else:
        if call.output != 1:
            return -1  # (one side alone: the other is not answered)
        var called = _again(call, s, String("return_singular_vectors"), [n, k])
        parts = [called, s.answer, s.p.output(called, 2, [k, m])]
    var left = s.p.reshape(parts[0], [n, k])
    var values = s.p.reshape(parts[1], [k])
    var right = s.p.transpose(s.p.reshape(parts[2], [k, m]))
    _apart(s, values, k)
    if call.output == 1:
        return s.p.add(s.p.reshape(values, [1, k]), _by_entries(s, a, left, right))
    if n + m + 1 > _MOST_BORDERED:
        return -1
    # [[0, A], [A', 0]] [u; v] = s [u; v]
    var table = s.hold(sparse_table(s, a))
    var both = s.p.join([s.p.pad(table, 1, n, 0), s.p.pad(s.p.transpose(table), 1, 0, m)], 0)
    var vectors = s.p.join([left, right], 0)
    var scaled = s.p.reshape(values, [1, k])
    var above = s.p.sub(sparse_times(s, a, right, False), s.p.mul(left, scaled))
    var below = s.p.sub(sparse_times(s, a, left, True), s.p.mul(right, scaled))
    var moved = s.p.add(vectors, _bordered(s, both, values, vectors, s.p.join([above, below], 0)))
    if call.output == 0:
        return s.p.narrow(moved, 0, 0, n)
    return s.p.transpose(s.p.narrow(moved, 0, n, m))


def _eigen_pairs(call: RuleCall, mut s: RuleStatement, a: SparseArg) raises -> Int:
    """A real matrix's complex pairs, w = x + i y and v = p + i q: A p = x p - y q, A q = y p + x q, |v| = 1, and the entry of largest
    magnitude real. The unknowns (p, q, x, y) solve one real system of order 2 n + 2 a pair."""
    var n = a.rows
    if (call.output > 1 or call.array("M") >= 0 or call.array("M.data") >= 0 or not call.complex or 2 * n + 2 > _MOST_BORDERED):
        return -1
    var k = call.out_shape.d[0] if call.output == 0 else call.out_shape.d[1]
    var values = s.answer
    var vectors: Int
    if len(s.others) == 1:
        vectors = s.others[0] if call.output == 0 else s.answer
        if call.output == 1:
            values = s.others[0]
    elif call.output == 0:
        var called = _again(call, s, String("return_eigenvectors"), [k, 2])
        vectors = s.p.output(called, 1, [n, k, 2])
    else:
        return -1
    values = s.p.reshape(values, [k, 2])
    vectors = s.p.reshape(vectors, [n, k, 2])
    _apart(s, values, k)
    var x = s.p.reshape(s.p.narrow(values, 1, 0, 1), [1, k])
    var y = s.p.reshape(s.p.narrow(values, 1, 1, 1), [1, k])
    var p = s.p.reshape(s.p.narrow(vectors, 2, 0, 1), [n, k])
    var q = s.p.reshape(s.p.narrow(vectors, 2, 1, 1), [n, k])
    var first = s.p.sub(sparse_times(s, a, p, False), s.p.sub(s.p.mul(p, x), s.p.mul(q, y)))
    var second = s.p.sub(sparse_times(s, a, q, False), s.p.add(s.p.mul(p, y), s.p.mul(q, x)))
    var size = s.p.add(s.p.mul(p, p), s.p.mul(q, q))
    var peak = s.p.compare(RULE_EQ, size, s.p.largest(size, [0]))
    var unit = s.p.reshape(s.p.pattern(n, RULE_EQ), [1, n, n])
    var table = s.p.reshape(s.hold(sparse_table(s, a)), [1, n, n])
    var core = s.p.sub(table, s.p.mul(unit, s.p.reshape(x, [k, 1, 1])))
    var cross = s.p.mul(unit, s.p.reshape(y, [k, 1, 1]))
    var pt = s.p.transpose(p)
    var qt = s.p.transpose(q)
    var pc = s.p.reshape(pt, [k, n, 1])
    var qc = s.p.reshape(qt, [k, n, 1])
    var one = s.p.join([core, cross, s.p.scale(pc, Float32(-1)), qc], 2)
    var two = s.p.join([s.p.scale(cross, Float32(-1)), core, s.p.scale(qc, Float32(-1)), s.p.scale(pc, Float32(-1))], 2)
    var three = s.p.pad(s.p.join([s.p.reshape(pt, [k, 1, n]), s.p.reshape(qt, [k, 1, n])], 2), 2, 0, 2)
    var four = s.p.pad(s.p.reshape(s.p.transpose(peak), [k, 1, n]), 2, n, 2)
    var system = s.hold(s.p.join([one, two, three, four], 1))
    var rest = s.p.scale(s.p.join([s.p.transpose(first), s.p.transpose(second)], 1), Float32(-1))  # (k, 2 n)
    var right = s.p.reshape(s.p.pad(rest, 1, 0, 2), [k, 2 * n + 2, 1])
    var moved = s.p.reshape(s.call(String("linalg.solve"), [String("a"), String("b")], [system, right], [k, 2 * n + 2, 1]), [k, 2 * n + 2])
    if call.output == 0:
        return s.p.add(values, s.p.narrow(moved, 1, 2 * n, 2))
    var real_part = s.p.add(p, s.p.transpose(s.p.narrow(moved, 1, 0, n)))
    var imaginary = s.p.add(q, s.p.transpose(s.p.narrow(moved, 1, n, n)))
    return s.p.pair_of(real_part, imaginary)
