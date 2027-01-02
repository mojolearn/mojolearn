# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TRANSFORMS OF A PROGRAM AS METHODS OF A PROGRAM (lane w1301, 2026-12-31; the design: ~/mojolearn-evidence/w1301/
design.md sections 3 and 4). A Program's method that answers ANOTHER Program of the same session:

  vmap(in_axes=0, out_axes=0, *, axis_size=None)   the program on `axis_size` units at once (autograd/program_vmap.mojo);
                                              None: on as many as the arrays of each run hold (program_vmap_open.mojo)
  vmap_report(the same arguments)             the rule each operation of the program takes when it is mapped so (JSON;
                                              no program is made): what is truly batched, said before anything runs
  grad(argnums=0)                           the gradient of the program's one number (autograd/program_derive.mojo)
  jacrev(argnums=0)                           the Jacobian, a row an output number: the pullback mapped over the
                                              basis of the output
  jacfwd(argnums=0)                           the Jacobian, a column an input number: the pushforward mapped over the
                                              basis of the input
  hessian(argnums=0)                          the second derivative: the pullback of the pullback, mapped over the
                                              basis of the input and then over the basis of the output
  jvp(argnums=None)                           (inputs, a tangent an asked input) -> the output, J t
  vjp(argnums=None)                           (inputs, a cotangent) -> the output, J^T u in each asked input

The names and parameters are JAX's (docs.jax.dev, "latest", read 2027-01-02), with the function the RECEIVER:
`program.vmap(...)` for `jax.vmap(program, ...)`:
  vmap(fun, in_axes=0, out_axes=0, axis_name=None, axis_size=None, spmd_axis_name=None, sum_match=False)
  grad(fun, argnums=0, has_aux=False, holomorphic=False, allow_int=False, reduce_axes=())
  jacrev(fun, argnums=0, has_aux=False, holomorphic=False, allow_int=False)
  jacfwd(fun, argnums=0, has_aux=False, holomorphic=False), hessian(fun, argnums=0, has_aux=False, holomorphic=False)
`argnums` is an int or a sequence of ints in all four. What a Program has no meaning for is no parameter here, so a call
that names it is refused by its name: has_aux (every output of a program is an output), holomorphic (a program's numbers
are real), allow_int (grad and jacrev alone have it there; an input of integer ids has no gradient), and the names of
axes. One difference a caller sees, stated in the methods' documentation: jvp and vjp answer PROGRAMS of (inputs,
tangents) and (inputs, cotangent), which a caller then runs, where JAX's evaluate at once.

WHY THE COMPOSITIONS ARE WRITTEN THIS WAY. JAX's jacrev is vmap of the pullback over the basis of the output, and so is
this one: the cotangent is the one mapped input, so the forward nodes are not mapped (autograd/program_vmap.mojo THE
HOIST) and run once, and the backward nodes run on all rows at once. jacfwd is vmap of the pushforward over the basis of
the input, the units' axis last. JAX's hessian is jacfwd(jacrev(f)); the reverse pass that writes a derivative reads
tensors of at most two dimensions (usermodel/lower.mojo), and jacrev's program holds three, so the SAME matrix is
written in the other order: differentiate twice first (`program_hvp_form`: h(x, u, w) = the gradient in x of
sum((J^T u) * w)), then map over the bases of w and of u. A derivative in x commutes with a map over u and w.

THE ANSWER'S SHAPE is the output's recorded shape, then the input's (twice for the Hessian), as JAX's: a program whose
output was recorded as (1, 1) (a sum over every element) has a Jacobian of shape (1, 1, input's dims).

EVERY ANSWER IS A PROGRAM OF THE SAME SESSION with the same parameter tensors (read in place at each run, as the
source's are): it is run, saved, inspected, validated, optimized, replayed through the solvers' door, run inside a
Session (Session.checkpoint, Session.scan) and transformed again.

CARE: eight methods, reached by their own numbers alone, behind every other method's test of
autograd/session_program_member.mojo `_program_method` (one range test there). Once a call: host words; no launch, no
wait, no device allocation. State: none. Unsafe memory operations: none."""
from std.memory import bitcast
from core.member_schema_types import (
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS,
)
from core.schedule_words import SCHEMA_NONE_NAN_BITS
from autograd.function_tree import ARG_TREE, arg_tree_items, arg_tree_kind, arg_tree_listed
from core.native_json_value import (
    JsonDoc, json_add_array, json_add_bool, json_add_int, json_add_object, json_add_string, json_push, json_put,
)
from sequence.exec_trait import Exec
from autograd.ops_api import OpsSession
from autograd.program import OpsProgram
from autograd.program_derive import program_grad, program_hvp_form, program_jvp, program_vjp
# lane w1418 (`_jacrev_by_pull`): what a program that calls the library is differentiated with
from autograd.program_derive import _calls, _pull_admit, _pull_operands, _FUNCTION
from autograd.program_pull import OPS_PROGRAM_PULL, pull_lifted, pull_words
from autograd.program_vmap import (
    VMAP_MAX_NODES, VMAP_UNMAPPED, RULE_E, VmapResult, _node_name, program_copy_node, program_prune, program_put,
    program_vmap, vmap_rule_word,
)
# lane w1341: vmap without axis_size
from autograd.program_vmap_open import vmap_applied, vmap_first_sizes, vmap_steps_with
from autograd.rankn import RN_MAX_RANK, ShapeN, rn_shape
from autograd.session_op_admit import SessionArgs, SessionSink
from autograd.session_parts import _json_text, _sized_alone
from autograd.session_store import _STORE, _SlotPtr, SessionSlot
from autograd.session_words import SESSION_KIND_PROGRAM

#: the methods' queries (core/schema/nn_session.json, class Program), behind SESSION_Q_PROGRAM_VALIDATE (2023)
comptime SESSION_Q_PROGRAM_VMAP = 2024
comptime SESSION_Q_PROGRAM_GRAD = 2025
comptime SESSION_Q_PROGRAM_JACREV = 2026
comptime SESSION_Q_PROGRAM_JACFWD = 2027
comptime SESSION_Q_PROGRAM_HESSIAN = 2028
comptime SESSION_Q_PROGRAM_JVP = 2029
comptime SESSION_Q_PROGRAM_VJP = 2030
comptime SESSION_Q_PROGRAM_VMAP_REPORT = 2031
comptime SESSION_Q_TRANSFORM_FIRST = SESSION_Q_PROGRAM_VMAP
comptime SESSION_Q_TRANSFORM_LAST = SESSION_Q_PROGRAM_VMAP_REPORT

comptime _RESHAPE_N = 33
# (lane w1418, `_jacrev_by_pull`: the session's codes of a constant, a running sum, a comparison and an expansion)
comptime _FULL = 30
comptime _COMPARE = 69
comptime _EXPAND = 71
comptime _CUMSUM = 75


def _axis_item(x: Float64, none: Bool, j: Int, name: String, unmapped: Bool) raises -> Int:
    """One item of a list of axes: a whole number, or None (`none`) where the list is `in_axes`."""
    if none:
        if not unmapped:
            raise Error("TypeError: vmap: out_axes takes an axis for every output; item " + String(j) + " is None")
        return VMAP_UNMAPPED
    if x != x or x > 8.0 or x < -8.0 or x != Float64(Int(x)):
        raise Error("TypeError: vmap: " + name + " item " + String(j) + " must be an axis (a whole number)"
                    + (" or None" if unmapped else ""))
    return Int(x)


def _axes(a: SessionArgs, k: Int, count: Int, name: String, unmapped: Bool) raises -> List[Int]:
    """`in_axes` / `out_axes`: one int for every input (output), or a list of one an input; in a list of `in_axes` an
    item that is None says "not mapped" (JAX's None).

    HOW A None ITEM ARRIVES THROUGH THE C FUNCTIONS (audit w1301b; the first pass read ANY NaN, and any whole number of
    -9 or below, as None, and refused the form a Python list takes): the two TYPED forms the interface has for it, and
    nothing else:
      a TREE list or tuple whose leaves are whole numbers and None   what a language with None in a list sends (Python's
                                                                    [0, None]: python_capi `_pack_tree`)
      a list of numbers with MOJOLEARN_NONE_NAN_BITS for each None   capi/mojolearn_core.h's one spelling of "None
                                                                    inside numbers" (core/schedule_words.mojo
                                                                    SCHEMA_NONE_NAN_BITS), for a caller whose lists
                                                                    are numbers alone
    Any other NaN, a fraction and a number that is no axis are refused in words naming the item."""
    var axes = List[Int]()
    var kind = a.kind(k)
    if kind == SCHEMA_VALUE_NONE:
        if not unmapped:
            raise Error("TypeError: vmap: " + name + " is an int or a list of ints")
        for _ in range(count):  # small-loop(the program's inputs)
            axes.append(VMAP_UNMAPPED)
        return axes^
    if kind == SCHEMA_VALUE_INT:
        var axis = a.integer(k, name)
        for _ in range(count):  # small-loop(the program's inputs or outputs)
            axes.append(axis)
        return axes^
    var given = a.value(k)
    if kind == ARG_TREE:
        if len(given.numbers) < 1 or not arg_tree_listed(given, 0):
            raise Error("TypeError: vmap: " + name + " is an int or a list of ints" + (" and None" if unmapped else ""))
        var items = arg_tree_items(given, 0)
        if len(items) != count:
            raise Error("ValueError: vmap: " + name + " lists " + String(len(items)) + " axes; the program has "
                        + String(count) + (" inputs" if unmapped else " outputs"))
        for j in range(len(items)):  # small-loop(the program's inputs or outputs)
            var leaf = arg_tree_kind(given, items[j])
            if leaf == SCHEMA_VALUE_NONE:
                axes.append(_axis_item(0.0, True, j, name, unmapped))
            elif leaf == SCHEMA_VALUE_INT:
                axes.append(_axis_item(Float64(Int(given.exact[2 * items[j] + 1])), False, j, name, unmapped))
            elif leaf == SCHEMA_VALUE_FLOAT:
                axes.append(_axis_item(given.numbers[items[j]], False, j, name, unmapped))
            else:
                raise Error("TypeError: vmap: " + name + " item " + String(j) + " must be an axis (a whole number)"
                            + (" or None" if unmapped else ""))
        return axes^
    if kind != SCHEMA_VALUE_NUMBERS and kind != SCHEMA_VALUE_ARRAY:
        raise Error("TypeError: vmap: " + name + " is an int or a list of ints" + (" and None" if unmapped else ""))
    var n = len(given.exact) if len(given.exact) > 0 else len(given.numbers)
    if n != count:
        raise Error("ValueError: vmap: " + name + " lists " + String(n) + " axes; the program has " + String(count)
                    + (" inputs" if unmapped else " outputs"))
    for j in range(n):  # small-loop(the program's inputs or outputs)
        if len(given.exact) > 0:
            axes.append(_axis_item(Float64(Int(given.exact[j])), False, j, name, unmapped))
        else:
            var x = given.numbers[j]
            axes.append(_axis_item(x, bitcast[DType.uint64](x) == SCHEMA_NONE_NAN_BITS, j, name, unmapped))
    return axes^


def _argnums(a: SessionArgs, k: Int, otherwise: Int, several: Bool, what: String) raises -> List[Int]:
    """`argnums`: an int, or (where `several`) a list of ints; None: `otherwise` (-1: every input, an empty list)."""
    var asked = List[Int]()
    if a.nil(k):
        if otherwise >= 0:
            asked.append(otherwise)
        return asked^
    if a.is_int(k):
        asked.append(a.integer(k, "argnums", 0))
        return asked^
    if not several:
        raise Error("TypeError: " + what + ": argnums is one input's number here; call the method once an input")
    if a.kind(k) == SCHEMA_VALUE_BOOL:
        raise Error("TypeError: " + what + ": argnums is an int or a list of ints")
    asked = a.ints(k, "argnums", 0)
    if len(asked) == 0:
        raise Error("ValueError: " + what + ": argnums names no input")
    return asked^


def _all_unmapped(count: Int) -> List[Int]:
    var axes = List[Int](capacity=count)
    for _ in range(count):  # small-loop(a program's inputs)
        axes.append(VMAP_UNMAPPED)
    return axes^


def _output_as(mut q: OpsProgram, parts: List[ShapeN], what: String) raises:
    """q's one output in the shape that is `parts`' dims one behind another (the same words: a reshape)."""
    var dims = List[Int]()
    for j in range(len(parts)):  # small-loop(the answer's parts: two or three shapes)
        for e in range(parts[j].ndim):  # small-loop(a shape's axes)
            dims.append(parts[j].d[e])
    if len(dims) > RN_MAX_RANK:
        raise Error("ValueError: " + what + ": the answer would have " + String(len(dims)) + " dimensions (the output's, "
                    + "then the input's); a tensor has at most " + String(RN_MAX_RANK) + ". Flatten the input or the "
                    + "output in the program first")
    var words: List[Int] = [0]
    for j in range(len(dims)):  # small-loop(the answer's axes)
        words.append(dims[j])
    var operand: List[Int] = [q.outs[0]]
    var laid = program_put(q, _RESHAPE_N, operand, words, List[Float32]())
    q.outs[0] = laid
    q.out_shapes[0] = rn_shape(dims, what)


def _checked_argnums(p: OpsProgram, asked: List[Int], what: String) raises:
    """Each asked input is an input of p, and p answers one output."""
    for j in range(len(asked)):  # small-loop(the asked inputs)
        if asked[j] < 0 or asked[j] >= p.n_in:
            raise Error("ValueError: " + what + ": argnums names input " + String(asked[j]) + "; the program takes "
                        + "inputs 0 to " + String(p.n_in - 1))
    if len(p.outs) != 1:
        raise Error("ValueError: " + what + ": the program answers " + String(len(p.outs)) + " outputs; a program is "
                    + "differentiated into a program where it answers one")


def _joined(var parts: List[OpsProgram]) raises -> OpsProgram:
    """ONE PROGRAM THAT ANSWERS EVERY PART'S OUTPUTS, in the parts' order (a Jacobian for each input of a list of
    `argnums`, as JAX answers a tuple): the parts are programs of the same inputs and parameters; each later part's
    nodes are written behind the first's with their references moved. The forward operations each part holds are
    written once a part: Program.run(optimize=True) makes equal nodes one (the planner's duplicate elimination)."""
    var q = parts[0].copy()
    for s in range(1, len(parts)):  # small-loop(the asked inputs, or their pairs)
        var base = q.n_nodes()
        if base + parts[s].n_nodes() > VMAP_MAX_NODES:
            raise Error("ValueError: the derivatives asked for together are more than a program holds ("
                        + String(VMAP_MAX_NODES) + " operations): ask for one input a call")
        var n_in = parts[s].n_in
        for k in range(parts[s].n_nodes()):  # driver-loop: over a part's nodes, once a transform
            var args = List[Int]()
            for j in range(parts[s].a_at[k], parts[s].a_at[k + 1]):  # small-loop(a node's operands)
                var rf = parts[s].args[j]
                args.append(rf + base if rf >= n_in else rf)
            _ = program_copy_node(parts[s], k, q, args)
        for j in range(len(parts[s].outs)):  # small-loop(a part's outputs: one)
            var rf = parts[s].outs[j]
            q.outs.append(rf + base if rf >= n_in else rf)
            q.out_shapes.append(parts[s].out_shapes[j])
    return q^


def _identity_laid(mut q: OpsProgram, rows: Int, shape: ShapeN) -> Int:
    """More nodes of q: the identity of `rows` rows laid as (rows, `shape`'s dims), `rows` the count of `shape`: row i
    is basis tensor i of that shape. The running count down a column of ones equals the running count along a row of
    ones on the diagonal alone (program_vmap.mojo, a bound basis). (`_jacrev_by_pull`'s statements, cut out unchanged
    by lane w1439 for its second reader, `_jacobian_by_units`.)"""
    var none = List[Int]()
    var no_floats = List[Float32]()
    var column: List[Int] = [rows, 1]
    var row: List[Int] = [1, rows]
    var unit_word: List[Float32] = [Float32(1.0)]
    var ones_down = program_put(q, _FULL, none, column, unit_word)
    var down_operand: List[Int] = [ones_down]
    var down_words: List[Int] = [0, 0, 0]
    var down = program_put(q, _CUMSUM, down_operand, down_words, no_floats)
    var ones_along = program_put(q, _FULL, none, row, unit_word)
    var along_operand: List[Int] = [ones_along]
    var along_words: List[Int] = [1, 0, 0]
    var along = program_put(q, _CUMSUM, along_operand, along_words, no_floats)
    var both: List[Int] = [down, along]
    var equal_word: List[Int] = [0]
    var eye = program_put(q, _COMPARE, both, equal_word, no_floats)
    var eye_operand: List[Int] = [eye]
    var laid: List[Int] = [0, rows]
    for a in range(shape.ndim):  # small-loop(a shape's axes)
        laid.append(shape.d[a])
    return program_put(q, _RESHAPE_N, eye_operand, laid, no_floats)


def _units_fit(p: OpsProgram, argnum: Int) -> Bool:
    """Whether `_jacobian_by_units` can lay p's Jacobian in input `argnum`: the cotangents (rows, the output's dims)
    and the answer (rows, the input's dims) are tensors (RN_MAX_RANK axes at most)."""
    return p.out_shapes[0].ndim + 1 <= RN_MAX_RANK and p.in_shapes[argnum].ndim + 1 <= RN_MAX_RANK


def _jacobian_by_units(p: OpsProgram, argnum: Int, parts: List[ShapeN], what: String) raises -> OpsProgram:
    """THE JACOBIAN OF A PROGRAM THAT CALLS THE LIBRARY BY ONE REPLAY AND A BACKWARD A ROW (lane w1439; lane w1418's
    task T11): one pull node that takes the identity as `rows` cotangents (autograd/program_pull.mojo PULL_UNITS_BASE;
    autograd/ops_api.mojo `_pull_many`),
        J = PULL_many[p, argnum](p's inputs, the identity laid as (rows, the output's dims)),   rows = the output's count
    whose row i is the pull of basis cotangent i: row i of the Jacobian. Nothing is mapped: no call has to serve a
    stack of problems or be known independent a unit (what `_jacrev_by_pull` asks), and every rule is asked once more
    than a first derivative asks it, never twice (what the pushforward by two pulls asks). The answer is laid as
    `parts`' dims one behind another (the Jacobian: the output's, the input's). Once a transform."""
    var one: List[Int] = [argnum]
    _pull_admit(p, one, what)
    var rows = p.out_shapes[0].count()
    var held = pull_lifted(p)
    var q = OpsProgram()
    q.live = p.live
    q.params = p.params.copy()
    q.param_shapes = p.param_shapes.copy()
    q.param_kinds = p.param_kinds.copy()
    q.n_in = p.n_in
    q.in_shapes = p.in_shapes.copy()
    q.in_kinds = p.in_kinds.copy()
    var basis = _identity_laid(q, rows, p.out_shapes[0])
    var operands = _pull_operands(p)
    operands.append(basis)
    var w = pull_words(held, argnum, rows)
    var rows_pull = program_put(q, OPS_PROGRAM_PULL, operands, w[0], w[1])  # (a local first: the put and the append both change q)
    q.outs.append(rows_pull)
    var dims: List[Int] = [rows]
    for a in range(p.in_shapes[argnum].ndim):  # small-loop(a shape's axes)
        dims.append(p.in_shapes[argnum].d[a])
    q.out_shapes.append(rn_shape(dims, what))
    _output_as(q, parts, what)
    return q^


def _jacrev_by_pull(p: OpsProgram, argnum: Int, what: String, mut once_a_unit: Bool) raises -> OpsProgram:
    """THE JACOBIAN BY ROWS OF A PROGRAM THAT CALLS THE LIBRARY, BY ONE PULL (lane w1418, task T3). The pullback of such
    a program is one operation that replays the program when it runs (autograd/program_pull.mojo), and mapped over the
    basis of the output it was written once a row: m replays and m backwards for m output numbers. Here the FORWARD is
    mapped and the pull is one: with rows = the output's count,
        P(X, ...) = the program on `rows` units, input `argnum` mapped (autograd/program_vmap.mojo: a call of the library
                    is ONE call where its function has a body of many problems, and is written once a unit otherwise)
        J = PULL[P, X](x repeated to the units, the other inputs, the identity laid as the units' cotangents)
    Unit i's output depends on unit i's copy of x alone, and its cotangent is row i of the identity, so the gradient in
    copy i is row i of the Jacobian: ONE recorded replay of P and ONE backward. The bits a unit are the mapped
    program's (program_vmap.mojo BITS). A program the map refuses (a call whose units are not known to be independent)
    keeps the pullback mapped over the basis, which refuses it in the same words."""
    var one: List[Int] = [argnum]
    _pull_admit(p, one, what)
    var rows = p.out_shapes[0].count()
    var held = pull_lifted(p)
    var axes = _all_unmapped(held.n_in)
    axes[argnum] = 0
    var each: List[Int] = [0]
    var units = program_vmap(held, axes, each, rows)
    # lane w1439: into `once_a_unit`, whether the map wrote a call of the library or a pull once a unit (RULE_E): the
    # one pull below then replays that call or pull once a row (`program_jacrev` reads it). One walk of the rules
    once_a_unit = False
    for k in range(len(units.rule)):  # driver-loop: over the held program's nodes, once a transform
        if units.rule[k] == RULE_E and (held.code[k] == _FUNCTION or held.code[k] == OPS_PROGRAM_PULL):
            once_a_unit = True
    var q = OpsProgram()
    q.live = p.live
    q.params = p.params.copy()
    q.param_shapes = p.param_shapes.copy()
    q.param_kinds = p.param_kinds.copy()
    q.n_in = p.n_in
    q.in_shapes = p.in_shapes.copy()
    q.in_kinds = p.in_kinds.copy()
    var none = List[Int]()
    var no_floats = List[Float32]()
    # x repeated to the units: an unsqueeze, then an expansion along the new first axis (program_vmap.mojo `lifted`)
    var own: List[Int] = [argnum]
    var front: List[Int] = [3, 0]
    var single = program_put(q, _RESHAPE_N, own, front, no_floats)
    var times: List[Int] = [rows]
    for _ in range(p.in_shapes[argnum].ndim):  # small-loop(a shape's axes)
        times.append(1)
    var single_operand: List[Int] = [single]
    var repeated = program_put(q, _EXPAND, single_operand, times, no_floats)
    var basis = _identity_laid(q, rows, p.out_shapes[0])
    var operands = _pull_operands(p)
    operands[argnum] = repeated
    operands.append(basis)
    var w = pull_words(units.program, argnum)
    var units_pull = program_put(q, OPS_PROGRAM_PULL, operands, w[0], w[1])  # (a local first: as above)
    q.outs.append(units_pull)
    var dims: List[Int] = [rows]
    for a in range(p.in_shapes[argnum].ndim):  # small-loop(a shape's axes)
        dims.append(p.in_shapes[argnum].d[a])
    q.out_shapes.append(rn_shape(dims, what))
    var parts: List[ShapeN] = [p.out_shapes[0], p.in_shapes[argnum]]
    _output_as(q, parts, what)
    return q^


def program_jacrev(p: OpsProgram, argnum: Int, what: String) raises -> OpsProgram:
    """THE JACOBIAN BY ROWS (the module note): the program of p's inputs that answers d output / d input `argnum`, of
    shape (the output's, the input's): the pullback mapped over the basis of the output (one forward, the backward on
    every row at once). A program that calls the library: `_jacrev_by_pull`, one pull of the program mapped over the
    rows (lane w1418)."""
    var one: List[Int] = [argnum]
    if _calls(p) and p.in_shapes[argnum].ndim + 1 <= RN_MAX_RANK:
        # (one walk of the program's nodes a transform; a program that calls nothing is derived as it was)
        var served = True
        var once_a_unit = False
        var by_pull = OpsProgram()
        try:
            by_pull = _jacrev_by_pull(p, argnum, what, once_a_unit)
        except refused:
            # the map of the forward is refused (a call whose units are not known to be independent; more units than a
            # program holds): the pull of many cotangents, below, answers or refuses in its own words
            served = String(refused).find("vmap") < 0
            if served:
                raise refused^
        # lane w1439 (lane w1418's task T11): where the map is refused, or wrote a call or a pull once a unit (a replay
        # a row inside the one pull), ONE replay and a backward a row (`_jacobian_by_units`) does less: the rows'
        # forwards are one. A program whose every call is one call of many problems keeps the mapped form (one
        # stacked call and one backward)
        if (not served or once_a_unit) and _units_fit(p, argnum):
            var laid: List[ShapeN] = [p.out_shapes[0], p.in_shapes[argnum]]
            return _jacobian_by_units(p, argnum, laid, what)
        if served:
            return by_pull^
    var pulled = program_vjp(p, one, False, what)
    var rows = p.out_shapes[0].count()
    var each: List[Int] = [0]
    var mapped = program_vmap(pulled, _all_unmapped(p.n_in + 1), each, rows, p.n_in)
    var q = mapped.program.copy()
    var parts: List[ShapeN] = [p.out_shapes[0], p.in_shapes[argnum]]
    _output_as(q, parts, what)
    return q^


def program_jacfwd(p: OpsProgram, argnum: Int, what: String) raises -> OpsProgram:
    """THE JACOBIAN BY COLUMNS (the module note): the same matrix as `program_jacrev`, by the pushforward mapped over
    the basis of the input, the units' axis last. The pushforward is the transposed pullback (autograd/program_derive.mojo
    FORWARD MODE): served for the same operations."""
    var one: List[Int] = [argnum]
    # lane w1439 (lane w1418's task T11): A PROGRAM THAT CALLS THE LIBRARY has no forward mode of its own: its
    # pushforward is two pulls (a replay, a recorded pull and a backward, each rule differentiated twice), mapped once
    # a column: about 3 n forwards' work for n input numbers. The same matrix by ONE replay and a backward a row
    # (`_jacobian_by_units`) is about 1 + m for m output numbers and asks every rule once. Taken where it is no more
    # work, 1 + m <= 3 n: a rule of the two counts alone, whatever the program; the columns' form below otherwise
    # (many outputs of few inputs)
    if (_calls(p) and _units_fit(p, argnum)
            and 1 + p.out_shapes[0].count() <= 3 * p.in_shapes[argnum].count()):
        var laid: List[ShapeN] = [p.out_shapes[0], p.in_shapes[argnum]]
        return _jacobian_by_units(p, argnum, laid, what)
    # (lane w1418: the pushforward alone, asked of the transform; before, its program answered the value too and the
    # value's nodes were pruned here (`_only_output`, removed with its one caller): a call of the library is not
    # pruned, and would be run for a value nobody reads)
    var pushed = program_jvp(p, one, what, False)
    var columns = p.in_shapes[argnum].count()
    var last: List[Int] = [p.out_shapes[0].ndim]
    var mapped = program_vmap(pushed, _all_unmapped(p.n_in + 1), last, columns, p.n_in)
    var q = mapped.program.copy()
    var parts: List[ShapeN] = [p.out_shapes[0], p.in_shapes[argnum]]
    _output_as(q, parts, what)
    return q^


def program_hessian(p: OpsProgram, first: Int, second: Int, what: String) raises -> OpsProgram:
    """THE SECOND DERIVATIVE (the module note): the program of p's inputs that answers d2 output / d input `first` d
    input `second`, of shape (the output's, input `first`'s, input `second`'s) (JAX's hessian(f, argnums)[i][j] for
    i = `first`, j = `second`; the two the same input: its Hessian): the second-order form (the derivative in
    `second` of the pullback in `first`) mapped over the basis of w (input `first`'s count), then over the basis of u
    (the output's count). A program of ONE number that calls the library (lane w1439; lane w1418's task T11): the
    Jacobian in `second` of its gradient in `first`, by one replay of the gradient's program and a backward a row
    (`_jacobian_by_units`), where the form mapped twice replayed the program once a row."""
    if _calls(p) and p.out_shapes[0].count() == 1 and first >= 0 and first < p.n_in and second >= 0 and second < p.n_in:
        # (one walk of the program's nodes a transform; a program that calls nothing is derived as it was)
        var inner: List[Int] = [first]
        var gradient = program_grad(p, inner, what)
        if _units_fit(gradient, second):
            var laid: List[ShapeN] = [p.out_shapes[0], p.in_shapes[first], p.in_shapes[second]]
            return _jacobian_by_units(gradient, second, laid, what)
    var form = program_hvp_form(p, second, what, first)
    var n = p.in_shapes[first].count()
    var m = p.out_shapes[0].count()
    var each: List[Int] = [0]
    var over_w = program_vmap(form, _all_unmapped(p.n_in + 2), each, n, p.n_in + 1)
    var over_u = program_vmap(over_w.program, _all_unmapped(p.n_in + 1), each, m, p.n_in)
    var q = over_u.program.copy()
    var parts: List[ShapeN] = [p.out_shapes[0], p.in_shapes[first], p.in_shapes[second]]
    _output_as(q, parts, what)
    return q^


def vmap_report_json(p: OpsProgram, r: VmapResult, size: Int) raises -> String:
    """Program.vmap's report: the count of units, the totals by rule, and by operation of the SOURCE program its name
    (a function's path), the rule it took and, for an operation written once a unit, the count of units."""
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, "format", json_add_string(doc, "mojolearn-vmap-report/1"))
    json_put(doc, root, "axis_size", json_add_int(doc, size))
    json_put(doc, root, "operations", json_add_int(doc, p.n_nodes()))
    json_put(doc, root, "mapped_operations", json_add_int(doc, r.program.n_nodes()))
    var counts = List[Int](length=RULE_E + 1, fill=0)
    for k in range(len(r.rule)):  # driver-loop: over the source's nodes (the report, once a call)
        counts[r.rule[k]] += 1
    var totals = json_add_object(doc)
    for rule in range(RULE_E + 1):  # small-loop(the six rules)
        json_put(doc, totals, vmap_rule_word(rule), json_add_int(doc, counts[rule]))
    json_put(doc, root, "rules", totals)
    json_put(doc, root, "repeated_to_units", json_add_int(doc, r.repeated))
    json_put(doc, root, "holds_axis_size", json_add_bool(doc, r.sized))
    # audit w1333: THE BITS A UNIT, SAID. "same_bits" of an operation: a unit of its mapped value is, bit for bit, what
    # the operation answers on that unit alone (autograd/program_vmap.mojo BITS, decided for this program's shapes and
    # this count of units); false: a product of matrices, a linear layer or a convolution of more than 64 terms a cell
    # whose mapped launch folds them in another order than the unit's own launch, or the class loss of ids reduced a
    # unit. The report's own "same_bits": every operation's
    var every = True
    for k in range(len(r.exact)):  # driver-loop: over the source's nodes (the report, once a call)
        every = every and r.exact[k]
    json_put(doc, root, "same_bits", json_add_bool(doc, every))
    var rows = json_add_array(doc)
    for k in range(len(r.rule)):  # driver-loop: over the source's nodes (the report, once a call)
        var row = json_add_object(doc)
        json_put(doc, row, "node", json_add_int(doc, k))
        json_put(doc, row, "op", json_add_string(doc, _node_name(p, k)))
        json_put(doc, row, "rule", json_add_string(doc, vmap_rule_word(r.rule[k])))
        if r.rule[k] == RULE_E:
            json_put(doc, row, "units", json_add_int(doc, r.units[k]))
        json_put(doc, row, "same_bits", json_add_bool(doc, r.exact[k]))
        json_push(doc, rows, row)
    json_put(doc, root, "nodes", rows)
    return _json_text(doc, root)


def program_transform[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], slot: _SlotPtr, query: Int, a: SessionArgs, mut sink: SessionSink,
) raises:
    """One transform method of the Program in `slot` (the module note): the new Program is registered in the same
    session and answered as a state of the family that holds that session (`sink.out_state`), as Session.capture
    answers one."""
    if s[].tape.is_recording():
        raise Error("ValueError: programs live in an inference session (Session(record=False))")
    if query != SESSION_Q_PROGRAM_VMAP:
        _sized_alone(slot, "a transform of a Program")  # (a map of a program mapped without axis_size is one more map)
    var p = s[].program(slot[].pid)  # (a copy of the description: the session's list of programs grows below)
    var made = OpsProgram()
    if query == SESSION_Q_PROGRAM_VMAP or query == SESSION_Q_PROGRAM_VMAP_REPORT:
        # vmap(in_axes=0, out_axes=0, *, axis_size=None) and vmap_report of the same arguments
        var in_axes = _axes(a, 0, p.n_in, "in_axes", True)
        var out_axes = _axes(a, 1, len(p.outs), "out_axes", False)
        if a.nil(2):
            var some = False
            for k in range(len(in_axes)):  # small-loop(the program's inputs)
                some = some or in_axes[k] != VMAP_UNMAPPED
            if not some:
                raise Error("TypeError: vmap: axis_size is needed: no input is mapped (every in_axes is None), so no array "
                            + "says the count of units")
            if query == SESSION_Q_PROGRAM_VMAP_REPORT:
                raise Error("TypeError: vmap_report: axis_size is needed: the report is of one count of units, and it is "
                            + "given no arrays to read the count from")
        var size = 0 if a.nil(2) else a.integer(2, "axis_size", 1)
        if size == 0 or len(slot[].vmap_steps) > 0:
            # lane w1341: THE COUNT OF UNITS IS READ FROM THE ARRAYS OF EACH RUN (autograd/program_vmap_open.mojo): the
            # program before the maps is registered, and the new Program holds the maps. The maps are applied here once,
            # over one unit, so that every refusal of the transform is given now and not at a run
            var steps = vmap_steps_with(slot, size, in_axes, out_axes)
            _ = vmap_applied(p, steps, vmap_first_sizes(steps, p.n_in, len(p.outs)))
            _registered[E](s, slot, p^, steps^, sink)
            return
        var mapped = program_vmap(p, in_axes, out_axes, size)
        if query == SESSION_Q_PROGRAM_VMAP_REPORT:
            # the report alone: no program is registered
            sink.put_text("report", vmap_report_json(p, mapped, size))
            return
        made = mapped.program.copy()
    elif query == SESSION_Q_PROGRAM_GRAD:
        made = program_grad(p, _argnums(a, 0, 0, True, "Program.grad"), "Program.grad")
    elif query == SESSION_Q_PROGRAM_JACREV or query == SESSION_Q_PROGRAM_JACFWD:
        # one input, or a list of them (JAX answers a tuple: here one output an input, in the list's order)
        var reverse = query == SESSION_Q_PROGRAM_JACREV
        var what = String("Program.jacrev") if reverse else String("Program.jacfwd")
        var asked = _argnums(a, 0, 0, True, what)
        _checked_argnums(p, asked, what)
        var parts = List[OpsProgram]()
        for j in range(len(asked)):  # small-loop(the asked inputs)
            if reverse:
                parts.append(program_jacrev(p, asked[j], what))
            else:
                parts.append(program_jacfwd(p, asked[j], what))
        made = _joined(parts^)
    elif query == SESSION_Q_PROGRAM_HESSIAN:
        # one input: its Hessian; a list: every block d2 / d first d second, one output a pair, the first input the
        # outer one (JAX's tuple of tuples, row by row)
        var asked = _argnums(a, 0, 0, True, "Program.hessian")
        _checked_argnums(p, asked, "Program.hessian")
        var parts = List[OpsProgram]()
        for i in range(len(asked)):  # small-loop(the asked inputs)
            for j in range(len(asked)):  # small-loop(the asked inputs)
                parts.append(program_hessian(p, asked[i], asked[j], "Program.hessian"))
        made = _joined(parts^)
    elif query == SESSION_Q_PROGRAM_JVP:
        made = program_jvp(p, _argnums(a, 0, -1, True, "Program.jvp"), "Program.jvp")
    elif query == SESSION_Q_PROGRAM_VJP:
        made = program_vjp(p, _argnums(a, 0, -1, True, "Program.vjp"), True, "Program.vjp")
    else:
        raise Error("NotImplementedError: mojolearn core: Program method number " + String(query)
                    + " is not one of a Program's transforms")
    _registered[E](s, slot, made^, List[Int](), sink)


def _registered[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], slot: _SlotPtr, var made: OpsProgram, var steps: List[Int],
    mut sink: SessionSink,
) raises:
    """`made` as a new Program of `slot`'s session, answered as a state; `steps`: the maps it holds (`vmap_steps`; empty for
    a program whose shapes are known)."""
    # audit w1333 (lane w1301's doubt 13, settled): a program loaded from a file with estimators' states names those
    # states by their handles, and they are freed with the program that brought them (autograd/function_node.mojo
    # `FnNodes.free_program`). A transformed program holds the same nodes (a call that reads no mapped value is copied
    # as it is), so it would name freed states once its source is freed: the states stay until the session closes, as
    # they do for a scan's cell and a checkpoint's segment (`pin_states`: one length test in a session that loaded none)
    s[].fnn.pin_states(slot[].pid)
    var pid = s[].add_program(made^)
    var state = SessionSlot()
    state.kind = SESSION_KIND_PROGRAM
    state.owner = slot[].owner
    state.pid = pid
    state.vmap_steps = steps^
    sink.out_state = _STORE.mint(state^)
    sink.out_state_kind = SESSION_KIND_PROGRAM
