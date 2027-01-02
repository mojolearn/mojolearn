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

THE POINTS OF A MESH, in the points they are made from. fem.refine's and fem.function_space's nodes are the vertices themselves and, on
every edge, face and cell, the mean of its vertices, x_node = sum over v of N_v(node) x_v with N_v the geometry's functions, so

    x_v gets g_v + sum over the cells and their nodes a beyond the vertices of N_v(a) g_a / (the cells that hold node a)

(a node that m cells hold is met m times and is one node). Of fem.refine's intervals, triangles and tetrahedra each new point is the middle of a row of
its own answer cut_edges, whose two vertices get half of g each. fem.create_mesh answers the points it was given: x_v gets g_v. A generated
grid's vertex stands at low + (high - low) t on each axis, t = index / cells: the low corner gets the sum of (1 - t) g, the high
one the sum of t g.

fem.tabulate's `values` in the points: sum over the functions of g_a grad phi_a, its own second answer.

A FORM GIVEN AS PROGRAMS (lane S12): fem.assemble_residual's R and fem.residual_jvp's product by one call of fem.residual_vjp, fem.solve's u by one of
fem.solve_vjp, the adjoint at the solution (fem/solve.mojo): Newton's steps are neither kept nor run again. A solve whose own `success` is 0 is refused.
fem.estimate_error's eta by one of fem.estimate_error_vjp (lane w1484), its total, the root of the sum of eta^2, by the same: eta gets eta / total of what
reached it, 0 where the total is 0. fem.mark_cells answers a choice, which has no gradient: what is made on the cells it marks, a refined mesh and a solution
on it, is differentiated with those cells held.

A FLOAT64 CALL of the mesh makers, refine, function_space and tabulate has a float64 gradient too (lane w1484): the same text, but the nodes', whose parts
are added into the vertices by one call of fem.points_vjp.

THE SOLVE between them is sparse.linalg's own (its rule in b and A's stored values: spectral/rules_operator.mojo,
multigrid/rules_multigrid.mojo), so the gradient of a solution in the coefficients, the source, the boundary values and the
points is these rules and that one, chained by the session.

CARE: once per node, output and set of shapes; the loops are over a call's arguments. A call that asks no gradient pays
nothing. State: none. Unsafe memory operations: none."""
from core.c_array_block import C_SPARSE_CSR
from core.d64_words import dto_f32
from core.native_json_value import (
    JSON_ARRAY, JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_number_int, json_write,
)
from autograd.function_node_words import FN_EXTENT_NONE, FN_EXTENT_PARTS
from autograd.function_rule_kit import RULE_EQ, RuleBuild, RuleCall, RuleProgram, rule_mark
from autograd.function_rule_parts import SPARSE_NUMBERS
from autograd.function_rule_steps import _add_at, _counting, _index
from autograd.rule_door import RULE_T_PARTS, RULE_T_WIDE, RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.rule_sparse import program_lines
from fem.reference import fem_element, fem_is_simplex, fem_kind_of, fem_share
from optimize.rule_arguments import rule_opened

comptime FEM_MATRIX_RULE = 22300
comptime FEM_VECTOR_RULE = 22301
comptime FEM_DIRICHLET_RULE = 22302
comptime FEM_GRID_RULE = 22303
comptime FEM_NODES_RULE = 22304
comptime FEM_TABULATE_RULE = 22305
comptime FEM_FORM_RULE = 22306
comptime _MATRIX = "fem.assemble_matrix"
comptime _VECTOR = "fem.assemble_vector"
comptime _DIRICHLET = "fem.dirichlet_bc"
comptime _INTERVAL = "fem.create_interval"
comptime _RECTANGLE = "fem.create_rectangle"
comptime _BOX = "fem.create_box"
comptime _MESH = "fem.create_mesh"
comptime _REFINE = "fem.refine"
comptime _SPACE = "fem.function_space"
comptime _TABULATE = "fem.tabulate"
comptime _RESIDUAL = "fem.assemble_residual"
comptime _JVP = "fem.residual_jvp"
comptime _SOLVE = "fem.solve"
comptime _EVALUATE = "fem.evaluate"
comptime _ESTIMATE = "fem.estimate_error"
#: `cut_edges` among a RefinedMesh's outputs (points, cells, facets, facet_tags, cell_type, parents, cut_edges)
comptime _CUT_EDGES = 6
#: a rule's program reads whole numbers as float32 values, exact up to here: a larger mesh has no rule of this form
comptime _EXACT = 1 << 24
#: `data` among a SparseMatrix's outputs (format, shape, nnz, data)
comptime _DATA = 3
comptime _FLOAT64_WORDS = "; the gradients are computed in float32, and a call with dtype='float64' has none: leave dtype to its default to differentiate it"
#: lane w1457: assemble_matrix and assemble_vector, whose float64 call has a float64 gradient
comptime _FLOAT64_ASSEMBLED_WORDS = "; the gradient of a call with dtype='float64' is float64, and is served where the arrays that ask for it are float64 tensors of the session: cast them (Session.to(x, 'float64')), or leave dtype to its default to differentiate it"
#: `success` among a FormSolution's outputs (u, residual_norm, nit, success, message)
comptime _SUCCESS = 3
comptime _UNMET = "the solve did not converge (its message says why), and its gradient is that of a solution: raise maxiter, or start nearer with u"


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
    var members = String("")
    var kept = List[Int]()  # the tensors handed on, in the order of the call's inputs
    if not _handed_on(call, r, arguments, List[String](), members, kept):
        return False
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


def _handed_on(call: RuleCall, mut r: RuleBuild, arguments: String, left: List[String], mut members: String, mut kept: List[Int]) raises -> Bool:
    """The node's own arguments as the members of another call, as they were written, but the device's and those named in `left`: `kept` the tensors
    among them. False: an argument that no rule here hands on."""
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "device" or name == "numeric_mode" or name == "dtype":
            continue  # (the device is the program's own word; the dtype is written below)
        var skip = False
        for j in range(len(left)):  # small-loop(the arguments left out)
            skip = skip or left[j] == name
        if skip:
            continue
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
    if call.wide:
        # A FLOAT64 CALL (the family's `written` lets one in only where the call said dtype='float64' and its answer is a float64 tensor): the
        # `_vjp` computes by the same word and answers float64 gradients; the tensors are lent as the arrays they are. Once per binding
        members += "\"dtype\": \"float64\", "
    return True


def fem_form_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rules of a form given as programs: assemble_residual's R in u, fields, args, points and geometry by one fem.residual_vjp; residual_jvp's
    answer in v by the same, the product being linear in v; solve's u in values, fields, args, points and geometry by one fem.solve_vjp at the
    solution, which does not depend on where the iteration began; evaluate's values in u, x, points and geometry by one fem.evaluate_vjp; and
    estimate_error's eta and total in what R has a gradient in, by one fem.estimate_error_vjp. False: none for these arguments."""
    var estimated = call.name == _ESTIMATE
    if call.output != 0 and not (estimated and call.output == 1):
        return False
    var solved = call.name == _SOLVE
    var names: List[String] = [String("values") if solved else String("u"), String("fields"), String("args"), String("points"), String("geometry")]
    var left = List[String]()
    if solved:
        left = [String("u"), String("rtol"), String("atol"), String("xtol"), String("maxiter")]
    elif call.name == _JVP:
        names = [String("v")]
        left = [String("v")]
        var others: List[String] = [String("u"), String("fields"), String("args"), String("points"), String("geometry")]
        for k in range(len(others)):  # small-loop(the arguments whose gradient is a second derivative)
            if r.wants(call.array(others[k])):
                return False
    elif call.name == _EVALUATE:
        names = [String("u"), String("x"), String("points"), String("geometry")]
    var places = List[Int]()
    var wanted = False
    for k in range(len(names)):  # small-loop(the arguments with a gradient)
        places.append(call.array(names[k]))
        wanted = wanted or r.wants(places[k])
    var start = call.array("u") if solved else -1  # (where the iteration began: the solution does not depend on it)
    if not wanted:
        r.give_zero(start)
        return True
    var members = String("")
    var kept = List[Int]()
    if not _handed_on(call, r, arguments, left, members, kept):
        return False
    if solved:
        members += rule_mark(String("u"), len(kept)) + ", "
        kept.append(r.keep_answer())
    var eta = -1
    var total = -1
    var cells = 0
    if estimated and call.output == 1:  # (the total's: eta's own is what reaches it by eta / total)
        var cells_at = call.array("cells")
        if cells_at < 0:
            return False
        cells = call.in_shapes[cells_at].dims()[0]
        total = r.keep_answer()
        eta = r.keep_output(0, [cells])
    var given = r.gradient()
    ref p = r.backward
    if eta >= 0:
        var whole = p.reshape(total, [1])
        var nothing = p.compare(RULE_EQ, whole, p.number(whole, Float32(0)))
        given = p.mul(p.reshape(given, [1]), p.div(eta, p.add(whole, nothing)))
    members += rule_mark(String("grad"), len(kept))
    kept.append(given)
    # the first gradient answered is u's (v's is that one too) or the held values': of its shape, or one number where none were given
    var first: List[Int] = [1]
    if places[0] >= 0:
        first = call.in_shapes[places[0]].dims()
    var back = String("fem.residual_vjp")
    if solved:
        back = String("fem.solve_vjp")
    elif call.name == _EVALUATE:
        back = String("fem.evaluate_vjp")
    elif estimated:
        back = String("fem.estimate_error_vjp")
    var called = p.call(back, kept, members, first)
    for k in range(len(names)):  # small-loop(as above)
        if r.wants(places[k]):
            r.give(places[k], called if k == 0 else p.output(called, k, call.in_shapes[places[k]].dims()))
    r.give_zero(start)
    if solved:  # the adjoint is that of R(u) = 0: an iteration that ended elsewhere has no derivative
        ref c = r.guard
        var success = c.values(c.whole_output(r.n, _SUCCESS, List[Int]()), True)  # (lane w1463: whole numbers in both widths)
        r.refuse_if(c.compare(RULE_EQ, success, c.number(success, Float32(0))), String(_UNMET))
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
    if n > _EXACT:
        return False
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


def _row_of(mut p: RuleProgram, values: List[Float32], dims: List[Int]) raises -> Int:
    """A few constants as a tensor of extents `dims`: runs of equal numbers, one after another."""
    var parts = List[Int]()
    var at = 0
    while at < len(values):  # small-loop(the runs of an element's small table)
        var many = 1
        while at + many < len(values) and values[at + many] == values[at]:  # small-loop(a run)
            many += 1
        parts.append(p.full([many], values[at]))
        at += many
    return p.reshape(p.join(parts, 0), dims)


def fem_grid_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The points of create_interval, create_rectangle and create_box in the two corners (module note). False: none for these
    arguments (the counts are not written as numbers)."""
    if call.output != 0:
        return False
    var corners = call.array("points")
    if not r.wants(corners):
        return True
    var n = List[Int]()
    if call.name == _INTERVAL:
        n.append(call.whole("nx", 0))
    else:
        var doc = JsonDoc()
        var root = rule_opened(arguments, doc)
        var given_n = json_member(doc, root, "n") if root >= 0 else -1
        if given_n < 0 or json_kind(doc, given_n) != JSON_ARRAY:
            return False
        for k in range(json_count(doc, given_n)):  # small-loop(the axes)
            n.append(json_number_int(doc, json_item(doc, given_n, k)))
    var d = len(n)
    var vertices = 1
    var dims = List[Int]()  # the grid's axes, x the fastest, then the coordinate
    for k in range(d):  # small-loop(the axes)
        dims.append(n[d - 1 - k] + 1)
        vertices *= n[k] + 1
    dims.append(d)
    if d < 1 or d > 3 or vertices * d != call.out_shape.count() or call.in_shapes[corners].count() != 2 * d:
        return False
    var given = r.gradient()
    ref p = r.backward
    var g = p.reshape(given, dims)
    var lows = List[Int]()
    var highs = List[Int]()
    for k in range(d):  # small-loop(the axes)
        var others = List[Int]()
        for axis in range(d + 1):  # small-loop(the grid's axes and the coordinate's)
            if axis != d - 1 - k:
                others.append(axis)
        var along = p.reshape(p.sum(p.narrow(g, d, k, 1), others), [n[k] + 1])
        var was = p.float32_on()  # (small whole numbers: float32's in both widths, widened where they are divided)
        var index = _counting(p, n[k] + 1)
        p.float32_off(was)
        var t = p.div(index, p.full([n[k] + 1], Float32(n[k])))
        var upper = p.mul(along, t)
        lows.append(p.sum(p.sub(along, upper), [0]))
        highs.append(p.sum(upper, [0]))
    lows.extend(Span(highs))
    r.give(corners, p.reshape(p.join(lows, 0), call.in_shapes[corners].dims()))
    return True


def fem_nodes_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The points create_mesh, refine and function_space answer, in the points they were given (module note). False: none for
    these arguments."""
    if call.output != (1 if call.name == _SPACE else 0):
        return False  # (the others are whole numbers)
    var points_at = call.array("points")
    var cells_at = call.array("cells")
    if points_at < 0 or cells_at < 0:
        return False
    if not r.wants(points_at):
        return True
    var dims = call.in_shapes[points_at].dims()
    var degree = 2
    if call.name == _MESH:
        degree = 1
    elif call.name == _SPACE:
        degree = call.whole("degree", 1)
    if degree == 1:
        var same = r.gradient()
        r.give(points_at, r.backward.reshape(same, dims))
        return True
    var d = dims[1] if len(dims) == 2 else 1
    var vertices = dims[0]
    var nodes = call.out_shape.dims()[0]
    var table = call.in_shapes[cells_at].dims()
    var kind = fem_kind_of(d, table[1]) if len(table) == 2 else -1
    if kind < 0:
        return False
    if call.wide:
        return _wide_nodes(call, r, dims, d, degree, nodes - vertices, fem_is_simplex(kind) and call.name == _REFINE)
    if nodes > _EXACT:
        return False
    if call.name == _REFINE and fem_is_simplex(kind):  # every new point is the middle of an edge that was cut
        var middles = nodes - vertices
        var ends = r.keep_whole_output(_CUT_EDGES, [middles, 2]) if middles > 0 else -1
        var reached = r.gradient()
        ref b = r.backward
        var all = b.reshape(reached, [nodes, d])
        var own = b.narrow(all, 0, 0, vertices)
        if middles > 0:
            var half = b.scale(b.narrow(all, 0, vertices, middles), Float32(0.5))
            var both = b.reshape(b.join([half, half], 1), [middles, 2, d])
            own = b.add(own, _add_at(b, [vertices, d], [ends], [middles, 2], both))
        r.give(points_at, b.reshape(own, dims))
        return True
    var el = fem_element(kind, degree)
    var more = el.nb - el.nv  # the nodes that are no vertices
    var shares = List[Float32]()
    for v in range(el.nv):  # small-loop(the cell's vertices)
        for a in range(el.nv, el.nb):  # small-loop(those nodes)
            shares.append(dto_f32(fem_share(el, v, a)))
    var x = r.keep_input(points_at)
    var cells = r.keep_input(cells_at)
    var given = r.gradient()
    ref p = r.backward
    var members = rule_mark(String("points"), 0) + ", " + rule_mark(String("cells"), 1) + ", \"degree\": " + String(degree)
    if call.is_text("cell_type"):
        members += ", \"cell_type\": \"" + call.text("cell_type", "") + "\""
    # the numbers of the element's nodes, fem.function_space's first answer
    var numbered = p.values(p.call(String("fem.function_space"), [x, cells], members, [table[0], el.nb]), True)
    var held = p.narrow(numbered, 1, el.nv, more)
    var g = p.reshape(given, [nodes, d])
    var met = _add_at(p, [nodes], [held], [table[0], more], p.full([table[0], more], Float32(1)))
    var times = p.reshape(_index(p, met, [held], [table[0], more]), [table[0], more, 1])
    var rows = p.div(_index(p, g, [held], [table[0], more]), times)
    var parts = p.matmul(_row_of(p, shares, [el.nv, more]), rows)
    var added = _add_at(p, [vertices, d], [p.values(cells, call.in_ids[cells_at])], [table[0], el.nv], parts)
    r.give(points_at, p.reshape(p.add(p.narrow(g, 0, 0, vertices), added), dims))
    return True


def _wide_nodes(call: RuleCall, mut r: RuleBuild, dims: List[Int], d: Int, degree: Int, made: Int, cut: Bool) raises -> Bool:
    """The rule of refine's and function_space's points in a float64 call: one call of fem.points_vjp, of `made` points beside the vertices, the middles
    of the edges that were `cut` or the element's nodes."""
    var points_at = call.array("points")
    if made == 0:
        var same = r.gradient()
        r.give(points_at, r.backward.reshape(same, dims))
        return True
    var kept = List[Int]()  # the tensors handed on
    kept.append(r.keep_input(points_at))
    kept.append(r.keep_input(call.array("cells")))
    var members = rule_mark(String("points"), 0) + ", " + rule_mark(String("cells"), 1) + ", \"dtype\": \"float64\""
    if cut:
        members += ", " + rule_mark(String("cut_edges"), 2)
        kept.append(r.keep_ids(_CUT_EDGES, [made, 2]))  # (as the int32 numbers they are)
    else:
        members += ", \"degree\": " + String(degree)
    if call.is_text("cell_type"):
        members += ", \"cell_type\": \"" + call.text("cell_type", "") + "\""
    members += ", " + rule_mark(String("grad"), len(kept))
    kept.append(r.gradient())
    r.give(points_at, r.backward.call(String("fem.points_vjp"), kept, members, dims))
    return True


def fem_tabulate_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """tabulate's `values` in the points (module note). False: `gradients`, whose derivative is a second one."""
    if call.output != 0:
        return False
    var points_at = call.array("points")
    if not r.wants(points_at):
        return True
    var dims = call.in_shapes[points_at].dims()
    var shape = call.out_shape.dims()
    var slopes = r.keep_output(1, [shape[0], shape[1], dims[1] if len(dims) == 2 else 1])
    var given = r.gradient()
    ref p = r.backward
    var each = p.mul(p.reshape(given, [shape[0], shape[1], 1]), slopes)
    r.give(points_at, p.reshape(p.sum(each, [1]), dims))
    return True


struct FemRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == _MATRIX:
            return FEM_MATRIX_RULE
        if name == _VECTOR:
            return FEM_VECTOR_RULE
        if name == _INTERVAL or name == _RECTANGLE or name == _BOX:
            return FEM_GRID_RULE
        if name == _MESH or name == _REFINE or name == _SPACE:
            return FEM_NODES_RULE
        if name == _TABULATE:
            return FEM_TABULATE_RULE
        if name == _RESIDUAL or name == _JVP or name == _SOLVE or name == _EVALUATE or name == _ESTIMATE:
            return FEM_FORM_RULE
        return FEM_DIRICHLET_RULE if name == _DIRICHLET else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= FEM_MATRIX_RULE and rule <= FEM_FORM_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if name == _MATRIX:
            return String(". Its rule serves data in coefficient, lmbda, velocity, points and args; cells, facets, facet_tags and "
                          + "dofmap are whole numbers" + _FLOAT64_ASSEMBLED_WORDS)
        if name == _VECTOR:
            return String(". Its rule serves b in coefficient, points and args; cells, facets, facet_tags and dofmap are whole "
                          + "numbers" + _FLOAT64_ASSEMBLED_WORDS)
        if name == _DIRICHLET:
            return String(". Its rule serves data and b in A, b and values; A by its stored values, and dofs are whole numbers"
                          + _FLOAT64_WORDS)
        if name == _INTERVAL or name == _RECTANGLE or name == _BOX:
            return String(". Its rule serves the answer points in points; the counts are given as numbers, and cells, facets and "
                          + "facet_tags are whole numbers" + _FLOAT64_ASSEMBLED_WORDS)
        if name == _MESH or name == _REFINE or name == _SPACE:
            return String(". Its rule serves the new points in points; the other answers are whole numbers" + _FLOAT64_ASSEMBLED_WORDS)
        if name == _TABULATE:
            return String(". Its rule serves values in points; a derivative of gradients is a second one and is not offered"
                          + _FLOAT64_ASSEMBLED_WORDS)
        if name == _RESIDUAL:
            return String(". Its rule serves R in u, fields, args, points and geometry; cells, spaces, facets, facet_tags and dofmap are whole numbers"
                          + _FLOAT64_ASSEMBLED_WORDS)
        if name == _JVP:
            return String(". Its rule serves jv in v; in u, fields, args, points and geometry the product has second derivatives of the programs, which "
                          + "are not offered" + _FLOAT64_ASSEMBLED_WORDS)
        if name == _SOLVE:
            return String(". Its rule serves u in values, fields, args, points and geometry, of a solve that converged; dofs, cells, spaces, facets, "
                          + "facet_tags and dofmap are whole numbers, and residual_norm, nit and success say how the iteration ended" + _FLOAT64_ASSEMBLED_WORDS)
        if name == "fem.assemble_jacobian":
            return String(". Its derivative is a second one of the programs and is not offered; the gradient of a solution is fem.solve's own rule")
        if name == _EVALUATE:
            return String(". Its rule serves values in u, x, points and geometry; a derivative of gradients is a second one and is not offered"
                          + _FLOAT64_ASSEMBLED_WORDS)
        if name == "fem.residual_vjp" or name == "fem.solve_vjp" or name == "fem.evaluate_vjp":
            return String(". It is itself a gradient, and a second derivative of a form is not offered")
        if name == _ESTIMATE:
            return String(". Its rule serves eta and total in u, fields, args, points and geometry; cells, spaces, facets, facet_tags and dofmap are whole "
                          + "numbers" + _FLOAT64_ASSEMBLED_WORDS)
        if name == "fem.estimate_error_vjp":
            return String(". It is itself a gradient; eta's own is fem.estimate_error's rule")
        if name == "fem.points_vjp":
            return String(". It is itself the gradient of the points that fem.refine and fem.function_space make")
        if name == "fem.mark_cells":
            return String(". Its answer chooses the cells to cut, a step function of eta with no derivative; what is made on the marked cells is "
                          + "differentiated with them held, and return_margin says how far the choice is from another")
        if name == "fem.assemble_operator":
            return String(". Its answer is an operator's words; the gradient of a form passes through fem.assemble_matrix")
        if name == "fem.assemble_vjp":
            return String(". It is itself the gradient of fem.assemble_matrix and fem.assemble_vector, and a second "
                          + "derivative of a form is not offered")
        if name.startswith("fem."):
            return String(". Its answers are whole numbers, or the numbers of a rule that takes none")
        return String("")

    @staticmethod
    def traits(rule: Int) -> Int:
        # lane w1457 (lane w1456's task F6, fem): the rule of assemble_matrix and assemble_vector serves a FLOAT64 call
        # (`fem_assembled_rule`: one call of fem.assemble_vjp, which computes by the word its dtype names)
        # (lane w1463, lane w1466's hookup: the form rule too, whose fem.residual_vjp, solve_vjp and evaluate_vjp take dtype)
        # (lane w1484: and the meshes', the nodes' and tabulate's, every rule but dirichlet_bc's)
        return RULE_T_PARTS if rule == FEM_DIRICHLET_RULE else RULE_T_WIDE

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_PARTS if rule == FEM_DIRICHLET_RULE else FN_EXTENT_NONE

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        # A call with dtype='float64' has a rule where it is a float64 call (its answer a float64 tensor of the session:
        # `RuleCall.wide`); dirichlet_bc's rule is float32's, and float64 tensors given to a float32 call have none
        # (`_FLOAT64_WORDS`, `_FLOAT64_ASSEMBLED_WORDS`)
        var said = call.text("dtype", String("")) == "float64"
        if said != call.wide or (said and rule == FEM_DIRICHLET_RULE):
            return False
        if rule == FEM_DIRICHLET_RULE:
            return fem_dirichlet_rule(call, r)
        if rule == FEM_GRID_RULE:
            return fem_grid_rule(call, r, arguments)
        if rule == FEM_NODES_RULE:
            return fem_nodes_rule(call, r)
        if rule == FEM_TABULATE_RULE:
            return fem_tabulate_rule(call, r)
        if rule == FEM_FORM_RULE:
            return fem_form_rule(call, r, arguments)
        return fem_assembled_rule(call, r, arguments, _DATA if rule == FEM_MATRIX_RULE else 0)


def rule_rows_fem(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the finite element rules to one question of the rule door (module note)."""
    return rule_rows_of[FemRules](operation, ask, made)
