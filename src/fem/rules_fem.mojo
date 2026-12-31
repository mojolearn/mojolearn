# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF THE FINITE ELEMENT FUNCTIONS inside a recorded program (lane w1234, 2026-12-31), with the rows of the
family for the rule door (autograd/rule_door.mojo).

fem.assemble_matrix (its stored values, `data`) and fem.assemble_vector (`b`) in the coefficient, lmbda, the velocity, the
points and the program's args: ONE call of fem.assemble_vjp with the node's own arguments and the gradient that reached the
answer. Every number of a matrix or a vector is a sum over cells of products the cell's step makes; fem.assemble_vjp runs the
same cells backward (fem/forms.mojo THE WAY BACK), so the rule keeps the tensors handed to the node and nothing of the cells.
The arguments are handed on as they were written. cells, facets, facet_tags and dofmap are whole numbers and have no gradient.

fem.dirichlet_bc (its `data` and its `b`) in A's stored values, b and values, written out: with D the held unknowns, d the
0 / 1 table of them, g the table of their values, (i, j) a stored entry of A,

    data'_ij = a_ij (1 - d_i)(1 - d_j) + [i = j] d_i          b'_i = (1 - d_i) (b_i - sum over j in D of a_ij g_j) + d_i g_i

so for what reached data':   a_ij gets (1 - d_i)(1 - d_j) of it
and for what reached b' (w): b_i gets (1 - d_i) w_i;  a_ij gets -(1 - d_i) w_i d_j g_j;
                             g_j gets d_j w_j - sum over the stored i of (1 - d_i) w_i a_ij d_j, read back at dofs.

THE SOLVE between them is sparse.linalg's own (its rule in b and A's stored values: spectral/rules_operator.mojo,
multigrid/rules_multigrid.mojo), so the gradient of a solution in the coefficients, the source, the boundary values and the
points is these rules and that one, chained by the session.

CARE: once per node, output and set of shapes; the loops are over a call's arguments. A call that asks no gradient pays
nothing. State: none. Unsafe memory operations: none."""
from core.c_array_block import C_SPARSE_CSR
from core.native_json_value import JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_node_words import FN_EXTENT_NONE, FN_EXTENT_PARTS
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.function_rule_parts import SPARSE_NUMBERS
from autograd.function_rule_steps import _add_at, _index
from autograd.rule_door import RULE_T_PARTS, RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.rule_sparse import program_lines
from optimize.rule_arguments import rule_opened

comptime FEM_MATRIX_RULE = 21880
comptime FEM_VECTOR_RULE = 21881
comptime FEM_DIRICHLET_RULE = 21882
comptime _MATRIX = "fem.assemble_matrix"
comptime _VECTOR = "fem.assemble_vector"
comptime _DIRICHLET = "fem.dirichlet_bc"
#: `data` among a SparseMatrix's outputs (format, shape, nnz, data)
comptime _DATA = 3


def fem_assembled_rule(call: RuleCall, mut r: RuleBuild, arguments: String, answered: Int) raises -> Bool:
    """The rule of assemble_matrix and assemble_vector (module note). False: none for these arguments."""
    if call.output != answered:
        return False
    var names: List[String] = [String("coefficient"), String("lmbda"), String("velocity"), String("points"), String("args")]
    var places = List[Int]()
    var wanted = False
    for k in range(5):  # small-loop(the arguments with a gradient)
        places.append(call.array(names[k]))
        wanted = wanted or r.wants(places[k])
    if not wanted:
        return True  # (whole numbers alone ask for a gradient: refused by their name)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var members = String("")
    var kept = List[Int]()  # the tensors handed on, in the order of the call's inputs
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "device" or name == "numeric_mode":
            continue  # (the device is the program's own word)
        var at = json_item(doc, root, k)
        if json_kind(doc, at) == JSON_OBJECT:
            if json_member(doc, at, "@value") >= 0:
                return False  # (a setting given as a tensor)
            if json_member(doc, at, "@input") >= 0:
                var which = call.array(name)
                if which < 0:
                    return False
                members += rule_mark(name, len(kept)) + ", "
                kept.append(r.keep_input(which))
                continue
        var bytes = List[UInt8]()
        json_write(doc, at, bytes)
        members += String("\"") + name + "\": " + String(from_utf8=Span(bytes)) + ", "
    var given = r.gradient()
    members += rule_mark(String("grad"), len(kept))
    kept.append(given)
    ref p = r.backward
    # the first gradient fem.assemble_vjp answers is the coefficient's: of its shape, or one number where none was given
    var first: List[Int] = [1]
    if places[0] >= 0:
        first = call.in_shapes[places[0]].dims()
    var called = p.call(String("fem.assemble_vjp"), kept, members, first)
    for k in range(5):  # small-loop(as above)
        if not r.wants(places[k]):
            continue
        var shape = call.in_shapes[places[k]].dims()
        r.give(places[k], called if k == 0 else p.output(called, k, shape))
    return True


def fem_dirichlet_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The rule of dirichlet_bc (module note). False: none for these arguments."""
    var data_at = call.array("A.data")
    var b_at = call.array("b")
    var dofs_at = call.array("dofs")
    var values_at = call.array("values")
    var told = call.at(SPARSE_NUMBERS)
    if data_at < 0 or b_at < 0 or dofs_at < 0 or told < 0 or call.output < 0 or call.output > 1:
        return False
    ref numbers = call.values[told].numbers
    if Int(numbers[0]) != C_SPARSE_CSR:
        return False
    var n = Int(numbers[1])
    var entries = call.in_shapes[data_at].count()
    var held = call.in_shapes[dofs_at].count()
    var parts = List[Int]()
    var whole = List[Bool]()
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[k] == "A.data":
            for j in range(3):  # small-loop(the matrix' three arrays)
                parts.append(r.keep_input(call.array_inputs[k + j]))
                whole.append(call.in_ids[call.array_inputs[k + j]])
            break
    if len(parts) != 3:
        return False
    var dofs = r.keep_input(dofs_at)
    var values = r.keep_input(values_at) if values_at >= 0 else -1
    var given = r.gradient()
    ref p = r.backward
    var column = p.values(parts[1], whole[1])
    var line = program_lines(p, p.values(parts[2], whole[2]), entries)
    var unknown = p.values(dofs, call.in_ids[dofs_at])
    var each = p.full([held], Float32(1))
    var is_held = _add_at(p, [n], [unknown], [held], each)
    var row_held = _index(p, is_held, [line], [entries])
    var column_held = _index(p, is_held, [column], [entries])
    var row_free = p.sub(p.full([entries], Float32(1)), row_held)
    if call.output == 0:
        var column_free = p.sub(p.full([entries], Float32(1)), column_held)
        r.give(data_at, p.mul(p.reshape(given, [entries]), p.mul(row_free, column_free)))
        r.give_zero(b_at)
        r.give_zero(values_at)
        return True
    var free = p.sub(p.full([n], Float32(1)), is_held)
    var reached = p.mul(p.reshape(given, [n]), free)
    r.give(b_at, p.reshape(reached, call.in_shapes[b_at].dims()))
    var reached_row = _index(p, reached, [line], [entries])
    if r.wants(data_at):
        var table = p.full([n], Float32(0))
        if values >= 0:
            table = _add_at(p, [n], [unknown], [held], p.mul(each, p.reshape(values, [call.in_shapes[values_at].count()])))
        var value_column = _index(p, table, [column], [entries])
        r.give(data_at, p.scale(p.mul(p.mul(reached_row, column_held), value_column), Float32(-1)))
    if r.wants(values_at):
        var taken = _add_at(p, [n], [column], [entries], p.mul(p.mul(parts[0], reached_row), column_held))
        var dense = p.sub(p.mul(p.reshape(given, [n]), is_held), taken)
        r.give(values_at, _index(p, dense, [unknown], [held]))
    return True


struct FemRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == _MATRIX:
            return FEM_MATRIX_RULE
        if name == _VECTOR:
            return FEM_VECTOR_RULE
        return FEM_DIRICHLET_RULE if name == _DIRICHLET else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= FEM_MATRIX_RULE and rule <= FEM_DIRICHLET_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if name == _MATRIX or name == _VECTOR:
            return String(". Its rule serves the stored values of the matrix (the vector) in coefficient, lmbda, velocity, points "
                          + "and args; cells, facets, facet_tags and dofmap are whole numbers")
        if name == _DIRICHLET:
            return String(". Its rule serves data and b in the stored values of A, in b and in values; dofs are whole numbers")
        if name == "fem.assemble_vjp":
            return String(". It is itself the gradient of fem.assemble_matrix and fem.assemble_vector, and a second "
                          + "derivative of a form is not offered")
        if name.startswith("fem."):
            return String(". A mesh's cells, facets and nodes are whole numbers; the points of a mesh get their gradient "
                          + "through fem.assemble_matrix and fem.assemble_vector")
        return String("")

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_PARTS if rule == FEM_DIRICHLET_RULE else 0

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_PARTS if rule == FEM_DIRICHLET_RULE else FN_EXTENT_NONE

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == FEM_DIRICHLET_RULE:
            return fem_dirichlet_rule(call, r)
        return fem_assembled_rule(call, r, arguments, _DATA if rule == FEM_MATRIX_RULE else 0)


def rule_rows_fem(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the finite element rules to one question of the rule door (module note)."""
    return rule_rows_of[FemRules](operation, ask, made)
