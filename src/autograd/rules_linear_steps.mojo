# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EXACT ADJOINTS OF THE LINEAR TIME-STEPPERS (audit w1100b, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d),
task T5): the finite-difference and spectral solvers of `pde` whose equation is linear, and the linear systems of `signal`.
Each answer is a LINEAR map M of its start field or its input, so its derivative is M's transpose, exact to rounding and
with nothing kept of the forward. And M's transpose is THE FUNCTION ITSELF called once or a few times more, on the incoming
gradient G: there is no second kernel here, and no step is unrolled. Written with autograd/function_rule_kit.mojo.

THE GRID (pde/pde_body.mojo). Let S be one step without its boundary, r_a = D dt / dx_a^2.
  periodic   S = I + sum r_a (left + right - 2) is symmetric, so (S^n)^T G = heat(G). The implicit steps are S = A^-1 (cg)
             or a polynomial in the neighbours' sum (jacobi), symmetric too. The wave's leapfrog u_1 = C u_0 + dt v,
             u_(k+1) = 2 C u_k - u_(k-1), C = I + sum s_a (left + right - 2) / 2, is u_n = T_n(C) u_0 + dt U_(n-1)(C) v
             (Chebyshev's polynomials of a symmetric matrix): u_0 gets wave(G, v0=0) and v0 gets wave(0, v0=G). A step of
             the advection of velocity c, upwind or Lax and Wendroff's, has the transpose of velocity -c: its first
             differences change sign under a transpose and its second differences do not.
  neumann    the mirrored difference is symmetric in the trapezoid's weights W (1/2 at an end of an axis: pde_weight), so
             M^T G = W M(W^-1 G), W^-1 and W exact (powers of two). Not for the advection: its first difference is not.
  dirichlet  every step writes the boundary's value on the edges, and only the FIRST step reads the edges u0 came with. With
             P the interior and S symmetric (or S(-c)): M = (P S)^n, M^T G = (S^T P)^n G = S^T (P S^T)^(n-1) P G: n - 1
             steps from P G with the boundary value 0, and one step whose edges are free, which is a step on the grid with a
             ring of zeros around it. The wave: P C P in the place of C, and the edges of u0 get one step's reach of what v0
             gets, over dt. The implicit cg puts the boundary's value on the edges before it reads them: they get 0. The
             implicit jacobi reads them in its first sweep alone: no rule (False).
  spectral   spectral_poisson and spectral_heat multiply each Fourier mode by a real number that is the same for k and -k: a
             symmetric map, its own transpose.
THE IMPLICIT cg IS THE ONE THAT IS NOT LINEAR IN ITS START: its steps depend on it. The rule takes the step as solved, as
every implicit rule here does (the implicit function theorem on A u = b), so it agrees with the answer's own differences to
what `iterations` leaves of the residual.
NOT SERVED: pde.shallow_water and pde.spectral_burgers, which are not linear: the transpose of a step depends on the state
it was taken at, which the functions neither answer nor have a kernel for. The numbers of a call (diffusivity, dt, velocity,
dx) are no tensors.

THE SYSTEMS, of one input and one output, U of N values (signal/lti_fn.mojo):
  dlsim, system_output with a dt   y_k = D u_k + sum_(j < k) C A^(k-1-j) B u_j: y = H u with H constant along its diagonals and
             0 above, so H^T G is the system's own response to G read backwards, read backwards.
  lsim, system_output without one  the input is a line between two times (or held): the coefficient of u_j in y_k is
             c(k - j) for j >= 1, and that of u_0 is another, h(k), since no line ends there. c is the answer to an input
             of 1 at the second time alone, from there on, and h that to one at the first. With Z the response to G read
             backwards, the gradient of u_(N-1-m), m < N - 1, is Z_m + (c(m) - h(m)) G_(N-1), and that of u_0 is h . G.
The first state adds what does not depend on u. More inputs or outputs need the transposed system, and a `t` of dlsim that
is not its own steps resamples u: False. The system's own coefficients take no gradient here (refused by name).

CARE: bound once per node and set of shapes; nothing here runs per call or per element, and a call that asks no gradient
never enters this module. State: none. UNSAFE MEMORY OPERATIONS: none."""
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_FALSE, JSON_NULL, JSON_NUMBER, JSON_OBJECT, JSON_STRING, JSON_TRUE, json_count, json_item,
    json_kind, json_member, json_number_int, json_parse, json_string, json_write,
)
from core.json_schema_value import json_schema_value
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, rule_mark

#: the rule's number in the table of autograd/function_rules.mojo: the last of 8960 .. 8967, which no other module took
comptime FN_RULE_STEPS = 8967


def fn_steps_find(name: String) -> Int:
    """The rule of function `name` here, -1 for none. Once per function node per session."""
    if (name == "pde.heat" or name == "pde.advection" or name == "pde.wave" or name == "pde.spectral_poisson"
            or name == "pde.spectral_heat" or name == "signal.lsim" or name == "signal.dlsim"
            or name == "signal.system_output"):
        return FN_RULE_STEPS
    return -1


struct _Again(Movable):
    """What the function is called with once more: the members of its JSON arguments as they were written, each behind a
    comma, and the values (of the backward program) of the arrays that are tensors, with the names they go by."""
    var fine: Bool
    var members: String
    var names: List[String]
    var values: List[Int]

    def __init__(out self):
        self.fine = True
        self.members = String("")
        self.names = List[String]()
        self.values = List[Int]()


def _again(mut r: RuleBuild, doc: JsonDoc, root: Int, without: List[String]) raises -> _Again:
    """The call's arguments but the device (the kit's `tail` has it) and those of `without`; a tensor among them is kept
    for the backward, so this comes before `RuleBuild.gradient`. `fine` False: a tensor marked as something else than an
    array of numbers."""
    var g = _Again()
    for k in range(json_count(doc, root)):  # small-loop(the call's arguments, once per binding)
        var name = doc.names[root][k].copy()
        var node = doc.kids[root][k]
        if name == "device" or name in without:
            continue
        if json_member(doc, node, "@input") >= 0:
            if json_count(doc, node) != 1:
                g.fine = False
                return g^
            g.names.append(name^)
            g.values.append(r.keep_input(json_number_int(doc, json_member(doc, node, "@input"))))
            continue
        var bytes = List[UInt8]()
        json_write(doc, node, bytes)
        g.members += String(", \"") + name + "\": " + String(from_utf8=Span(bytes))
    return g^


def _run(mut p: RuleProgram, name: String, again: _Again, fields: List[Int], field_names: List[String], extra: String,
         dims: List[Int]) raises -> Int:
    """Function `name` on `fields`, the arrays `field_names` names, with what `again` hands on and the members `extra`."""
    var args = List[Int]()
    var members = String("")
    for k in range(len(fields)):  # small-loop(one or two fields)
        members += (String(", ") if k > 0 else String("")) + rule_mark(field_names[k], len(args))
        args.append(fields[k])
    for k in range(len(again.values)):  # small-loop(a system's arrays: at most five)
        members += String(", ") + rule_mark(again.names[k], len(args))
        args.append(again.values[k])
    return p.call(name, args, members + again.members + extra, dims)


def fn_steps_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of the rule for this node into `r`; False: no rule for these arguments (module note)."""
    if call.complex:
        return False
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=max(call.arguments.byte_length(), 1))
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_OBJECT:
        return False
    if call.name.startswith("pde.spectral"):
        return _spectral(call, r, doc, root)
    if call.name.startswith("pde."):
        return _grid(call, r, doc, root)
    return _system(call, r, doc, root)


def _spectral(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """spectral_poisson and spectral_heat: the function of G."""
    var field = String("f") if call.name == "pde.spectral_poisson" else String("u0")
    var x = call.array(field)
    if x < 0 or call.output != 0 or call.in_ids[x] or call.in_shapes[x].count() != call.out_shape.count():
        return False
    var again = _again(r, doc, root, [field.copy()])
    if not again.fine:
        return False
    var g = r.gradient()
    var back = _run(r.backward, call.name, again, [g], [field.copy()], String(""), call.in_shapes[x].dims())
    r.give(x, back)
    return True


# ---------------------------------------------------------------- the finite differences


def _negated(doc: JsonDoc, at: Int, mut fine: Bool) raises -> String:
    """A number or a list of numbers of the call with the other sign, as JSON; `fine` False for anything else."""
    if json_kind(doc, at) == JSON_NUMBER:
        var token = doc.text[at].copy()
        return String(token[byte=1:]) if token.startswith("-") else String("-") + token
    if json_kind(doc, at) != JSON_ARRAY:
        fine = False
        return String("")
    var text = String("[")
    for k in range(json_count(doc, at)):  # small-loop(a number an axis: at most three)
        var item = json_item(doc, at, k)
        if json_kind(doc, item) != JSON_NUMBER:
            fine = False
            return String("")
        var token = doc.text[item].copy()
        text += (String(", ") if k > 0 else String("")) + (String(token[byte=1:]) if token.startswith("-")
                                                            else String("-") + token)
    return text + "]"


def _weighed(mut p: RuleProgram, v: Int, ends: Float32) raises -> Int:
    """v times `ends` once for each axis on which a point is an end: the trapezoid's weights (1/2) or their inverse (2)."""
    var w = v
    for a in range(p.rank(v)):  # small-loop(the field's axes: at most three)
        w = p.ends(w, a, ends, Float32(1), ends)
    return w


def _ringed(mut p: RuleProgram, v: Int, width: Int) raises -> Int:
    """v with a ring of `width` zeros around it; -1: without its outer ring."""
    var w = v
    for a in range(p.rank(v)):  # small-loop(the field's axes: at most three)
        w = p.pad(w, a, width, width)
    return w


def _grid(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """heat, advection and wave (module note THE GRID)."""
    var x = call.array("u0")
    var v = call.array("v0")
    if x < 0 or call.output != 0 or call.in_ids[x] or (v >= 0 and call.in_ids[v]):
        return False
    var dims = call.in_shapes[x].dims()
    if call.in_shapes[x].count() != call.out_shape.count() or call.out_shape.ndim != len(dims):
        return False
    var steps_at = json_member(doc, root, "steps")
    if json_kind(doc, steps_at) != JSON_NUMBER:
        return False
    var steps = json_number_int(doc, steps_at)
    var edge = String("periodic")
    if json_kind(doc, json_member(doc, root, "bc")) == JSON_STRING:
        edge = json_string(doc, json_member(doc, root, "bc"))
    var method = String("explicit")
    if json_kind(doc, json_member(doc, root, "method")) == JSON_STRING:
        method = json_string(doc, json_member(doc, root, "method"))
    var flows = call.name == "pde.advection"
    var waves = call.name == "pde.wave"
    if edge != "periodic" and edge != "neumann" and edge != "dirichlet":
        return False
    if (edge == "neumann" and flows) or (edge == "dirichlet" and method == "jacobi"):
        return False
    var turned = String("")   # the advection's other velocity
    if flows:
        var fine = True
        turned = String(", \"velocity\": ") + _negated(doc, json_member(doc, root, "velocity"), fine)
        if not fine:
            return False
    # what every call has: the start fields are its own, the steps are said by each call, the boundary's value is 0
    var again = _again(r, doc, root, [String("u0"), String("v0"), String("steps"), String("bc_value"), String("velocity")])
    if not again.fine or len(again.values) > 0:
        return False
    again.members += turned
    var g_in = r.gradient()
    if steps == 0:  # (the answer is the start field)
        r.give(x, g_in)
        r.give_zero(v)
        return True
    var all_steps = String(", \"steps\": ") + String(steps)
    var one_step = String(", \"steps\": 1")
    var of_v = r.wants(v)
    var x_bar = -1
    var v_bar = -1
    ref p = r.backward
    var g = p.reshape(g_in, dims)
    var none = -1             # the wave's start field where it has none
    if waves and (of_v or edge == "dirichlet"):
        none = p.full(dims, Float32(0))
    if edge != "dirichlet":
        var start = g
        if edge == "neumann":
            start = _weighed(p, g, Float32(2))
        x_bar = _run(p, call.name, again, [start], [String("u0")], all_steps, dims)
        if edge == "neumann":
            x_bar = _weighed(p, x_bar, Float32(0.5))
        if of_v:
            v_bar = _run(p, call.name, again, [none, start], [String("u0"), String("v0")], all_steps, dims)
            if edge == "neumann":
                v_bar = _weighed(p, v_bar, Float32(0.5))
    else:
        var inner = List[Int]()
        var wide = List[Int]()
        for a in range(len(dims)):  # small-loop(the field's axes: at most three)
            if dims[a] < 3:
                return False  # (the function takes three points or more an axis)
            inner.append(dims[a] - 2)
            wide.append(dims[a] + 2)
        var ones = p.full(inner, Float32(1))
        var inside = _ringed(p, ones, 1)              # P: 1 on the interior, 0 on the edges
        var start = p.mul(g, inside)
        if waves:
            var whole = _run(p, call.name, again, [start], [String("u0")], all_steps, dims)
            var at_inside = p.mul(whole, inside)
            v_bar = _run(p, call.name, again, [none, start], [String("u0"), String("v0")], all_steps, dims)
            var per_time = p.scale(v_bar, Float32(1) / Float32(call.real("dt", 1.0)))
            var ringed = _ringed(p, per_time, 1)
            var reached = _run(p, call.name, again, [ringed], [String("u0")], one_step, wide)
            var back = _ringed(p, reached, -1)
            var one = p.number(inside, Float32(1))
            var edges = p.sub(one, inside)
            var at_edges = p.mul(back, edges)
            x_bar = p.add(at_inside, at_edges)
        elif method == "cg":
            var solved = _run(p, call.name, again, [start], [String("u0")], all_steps, dims)
            x_bar = p.mul(solved, inside)
        else:
            var before = start
            if steps > 1:
                before = _run(p, call.name, again, [start], [String("u0")],
                              String(", \"steps\": ") + String(steps - 1), dims)
            var ringed = _ringed(p, before, 1)
            var reached = _run(p, call.name, again, [ringed], [String("u0")], one_step, wide)
            x_bar = _ringed(p, reached, -1)
    r.give(x, x_bar)
    if of_v:
        r.give(v, v_bar)
    return True


# ---------------------------------------------------------------- the linear systems


def _system(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """lsim, dlsim and system_output (module note THE SYSTEMS)."""
    var small = call.name == "signal.dlsim"
    var field = String("u") if small else String("U")
    var first_state = String("x0") if small else String("X0")
    var times = String("t") if small else String("T")
    var u = call.array(field)
    if u < 0 or call.output != 1 or call.in_ids[u]:
        return False  # (the outputs, `yout`; the times do not move with u, and the states have no rule)
    var steps = call.in_shapes[u].count()
    if call.out_shape.count() != steps or call.in_shapes[u].d[0] != steps or call.out_shape.d[0] != steps or steps < 3:
        return False  # (one input and one output, a value a time)
    var discrete = small
    if call.name == "signal.system_output":
        var dt = json_member(doc, root, "dt")
        if json_member(doc, dt, "@array") >= 0:
            dt = json_member(doc, dt, "@array")
        var kind = json_kind(doc, dt)
        if kind == JSON_NUMBER:
            var value = json_schema_value(doc, dt, String("Session.function"), String("dt"))
            discrete = value.number != 0.0
        elif kind == JSON_TRUE:
            discrete = True
        elif kind != JSON_NULL and kind != JSON_FALSE:
            return False  # (a step given as an array or a tensor)
    if discrete and json_kind(doc, json_member(doc, root, times)) != JSON_NULL:
        return False  # (times of its own: u is resampled)
    var again = _again(r, doc, root, [field.copy(), first_state.copy()])
    if not again.fine:
        return False
    var g_in = r.gradient()
    ref p = r.backward
    var line = p.reshape(g_in, [steps])
    var shape = call.in_shapes[u].dims()
    var answer = call.out_shape.dims()
    var names: List[String] = [field.copy()]
    var backwards = p.flip(line, [0])
    var fed = p.reshape(backwards, shape)
    var called = _run(p, call.name, again, [fed], names, String(""), [steps])
    var response = p.output(called, 1, answer)
    var z = p.reshape(response, [steps])
    if discrete:
        var ordered = p.flip(z, [0])
        var bar = p.reshape(ordered, shape)
        r.give(u, bar)
        return True
    # the answers to an input of 1 at the first time alone (h) and at the second (c, from there on)
    var one = p.full([1], Float32(1))
    var at_first = p.pad(one, 0, 0, steps - 1)
    var at_second = p.pad(one, 0, 1, steps - 2)
    var fed_first = p.reshape(at_first, shape)
    var fed_second = p.reshape(at_second, shape)
    var called_first = _run(p, call.name, again, [fed_first], names, String(""), [steps])
    var called_second = _run(p, call.name, again, [fed_second], names, String(""), [steps])
    var out_first = p.output(called_first, 1, answer)
    var out_second = p.output(called_second, 1, answer)
    var h = p.reshape(out_first, [steps])
    var c_late = p.reshape(out_second, [steps])
    var c = p.narrow(c_late, 0, 1, steps - 1)
    var h_part = p.narrow(h, 0, 0, steps - 1)
    var apart = p.sub(c, h_part)
    var last = p.narrow(line, 0, steps - 1, 1)
    var more = p.mul(apart, last)
    var z_part = p.narrow(z, 0, 0, steps - 1)
    var late = p.add(z_part, more)               # the gradients of u_(N-1) .. u_1
    var ordered = p.flip(late, [0])
    var products = p.mul(h, line)
    var start_bar = p.sum(products, [0])
    var all = p.join([start_bar, ordered], 0)
    var bar = p.reshape(all, shape)
    r.give(u, bar)
    return True
