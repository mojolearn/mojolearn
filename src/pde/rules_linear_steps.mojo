# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EXACT ADJOINTS OF THE LINEAR TIME-STEPPERS (audit w1100b, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d),
task T5): the finite-difference and spectral solvers of `pde` whose equation is linear, in the functions' own directory
since lane w1110b (the linear systems of `signal`, written the same way, are signal/rules_system_input.mojo).
Each answer is a LINEAR map M of its start field, so its derivative is M's transpose, exact to rounding and
with nothing kept of the forward. And M's transpose is THE FUNCTION ITSELF called once or a few times more, on the incoming
gradient G (autograd/rule_again.mojo): there is no second kernel here, and no step is unrolled.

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
             implicit jacobi reads them in its first sweep alone: no such map (its backward function: below).
  spectral   spectral_poisson and spectral_heat multiply each Fourier mode by a real number that is the same for k and -k: a
             symmetric map, its own transpose.
THE IMPLICIT cg IS THE ONE THAT IS NOT LINEAR IN ITS START: its steps depend on it. The rule takes the step as solved, as
every implicit rule here does (the implicit function theorem on A u = b), so it agrees with the answer's own differences to
what `iterations` leaves of the residual.
NOT HERE: pde.shallow_water and pde.spectral_burgers, which are not linear: the transpose of a step depends on the state
it was taken at. Their rule writes the steps again (pde/rules_field_steps.mojo).

THE COEFFICIENTS (lane w1187; `_by_rates`): the answer is linear in u0 and NOT in the diffusivity, the speed or the velocity, so
their gradient reads the forward's states. pde.heat_backward, advection_backward and wave_backward are the transposes of the
steps with the states kept every so often and made again between (pde/pde_rates.mojo, pde/device/pde_adjoint.mojo); each
answers the gradient in the RATE q_a(i) of axis a at point i, and here the chain rule takes it to what the caller gave:
  heat        q_a = D k dt / dx_a^2         D: sum_a dt / dx_a^2 sum_i k R_a          k: sum_a dt / dx_a^2 D R_a
  advection   q_a = v_a k_a dt / dx_a       v_a: dt / dx_a sum_i k_a R_a              k_a: dt / dx_a v_a R_a
  wave        q_a = (c k dt / dx_a)^2       c: sum_a 2 c (dt / dx_a)^2 sum_i k^2 R_a   k: sum_a 2 c^2 (dt / dx_a)^2 k R_a
A scalar and a field, one velocity for every axis and one an axis, are the same line. The same call answers u0's and v0's
gradient, so the rule runs it once and none of the maps above; and a call whose u0 has no map above (the mirrored advection, the
held implicit jacobi) takes it too. The boundary's value has the gradient that call answers.
  spectral_heat   u(t) = exp(-D t |k|^2) u0, so du / dD = t lap u(t): one real transform an axis of the answer, times
                  -(2 pi m / L)^2, and back (`_spectral_rate`).
A tensor given for dt, dx, t or length has no rule, and is refused by its name.

A FLOAT64 CALL (lane w1465; `RuleCall.wide`: dtype='float64' of float64 tensors): the same programs over float64 values, for the kit
writes them so and the function called once more is handed its dtype as it was written; a number of the chain rule is the float64 one
(`scale_exact`). Not spectral_heat's gradient in the diffusivity, whose transforms (fft.rfft, fft.irfft) are float32's.

CARE: bound once per node and set of shapes; nothing here runs per call or per element, and a call that asks no gradient
never enters this module. State: none. UNSAFE MEMORY OPERATIONS: none."""
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_NUMBER, JSON_OBJECT, JSON_STRING, json_count, json_item, json_kind, json_member,
    json_number_int, json_parse, json_string,
)
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, rule_mark
from autograd.function_rule_steps import _counting
from autograd.rule_again import rule_again as _again, rule_run_again as _run  # the function called once more (lane w1110b)
from autograd.solver_node import SOLVER_ASKED_ONLY

#: the rule's number in the table of autograd/function_rules.mojo: the last of 8960 .. 8967, which no other module took
comptime FN_RULE_STEPS = 8967


def fn_steps_find(name: String) -> Int:
    """The rule of function `name` here, -1 for none. Once per function node per session. (The backward functions are listed so
    that a session reads a tensor given for one of their settings as the forward's is read, autograd/rule_door.mojo
    RULE_T_VALUES; they have no rule: `fn_steps_rule`.)"""
    if (name == "pde.heat" or name == "pde.advection" or name == "pde.wave" or name == "pde.spectral_poisson"
            or name == "pde.spectral_heat" or _is_backward(name)):
        return FN_RULE_STEPS
    return -1


def _is_backward(name: String) -> Bool:
    return name == "pde.heat_backward" or name == "pde.advection_backward" or name == "pde.wave_backward"


#: what the refusal of a gradient that is float32's alone says of a float64 call: pde/rules_field_steps.mojo's (spectral_burgers and
#: shallow_water; spectral_heat's in the diffusivity says its own, `fn_steps_words`)
comptime PDE_FLOAT64_WORDS = "; the gradients are computed in float32, and a call with dtype='float64' has none: leave dtype to its default to differentiate it"

#: and that of a gradient computed in the call's own word (lane w1465)
comptime _WIDE_WORDS = ". A call with dtype='float64' has float64 gradients where a field it is given is a float64 tensor: cast it, Session.to(x, 'float64'), or leave dtype to its default to differentiate it"


def fn_steps_words(name: String) -> String:
    """What the rule of `name` serves, for the refusal of what it does not. Error path only."""
    if name == "pde.heat":
        return String(". Its rule serves u0, diffusivity, coefficient and bc_value, with dt and dx given as numbers" + _WIDE_WORDS)
    if name == "pde.wave":
        return String(". Its rule serves u0, v0, speed, coefficient and bc_value, with dt and dx given as numbers" + _WIDE_WORDS)
    if name == "pde.advection":
        return String(". Its rule serves u0, velocity, coefficient and bc_value, with dt and dx given as numbers" + _WIDE_WORDS)
    if name == "pde.spectral_heat":
        return String(". Its rule serves u0 and diffusivity, with t and length given as numbers" + _WIDE_WORDS
                      + ". The gradient in diffusivity has no float64 form: it is taken by fft.rfft and fft.irfft, which compute in float32")
    if name == "pde.spectral_poisson":
        return String(". Its rule serves f, with length given as a number" + _WIDE_WORDS)
    if _is_backward(name):
        return String(". It is itself a gradient: a second derivative through the solver has no rule, so its rule serves no argument")
    return String("")


def fn_steps_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of the rule for this node into `r`; False: no rule for these arguments (module note)."""
    if call.complex or _is_backward(call.name):
        return False
    if (call.text("dtype", String("")) == "float64") != call.wide:  # (a float64 call's answer is a float64 tensor: _WIDE_WORDS)
        return False
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=max(call.arguments.byte_length(), 1))
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_OBJECT:
        return False
    if call.name.startswith("pde.spectral"):
        return _spectral(call, r, doc, root)
    return _grid(call, r, doc, root)


def _spectral(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """spectral_poisson and spectral_heat: the function of G."""
    var field = String("f") if call.name == "pde.spectral_poisson" else String("u0")
    var x = call.array(field)
    if x < 0 or call.output != 0 or call.in_ids[x] or call.in_shapes[x].count() != call.out_shape.count():
        return False
    if len(call.array_keys) > 1:  # (a setting given as a tensor)
        var d = call.array("diffusivity")
        if not call.wide or r.wants(d):
            return _spectral_rate(call, r, doc, root, x)
        # (a float64 call whose diffusivity is data: u0's gradient alone, which takes no transform of `_spectral_rate`'s)
        if d < 0 or len(call.array_keys) != 2:
            return False
    var again = _again(r, doc, root, [field.copy()])
    if not again.fine:
        return False
    var g = r.gradient()
    var back = _run(r.backward, call.name, again, [g], [field.copy()], String(""), call.in_shapes[x].dims())
    r.give(x, back)
    return True


def _spectral_rate(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, x: Int) raises -> Bool:
    """spectral_heat whose diffusivity is a tensor (module note THE COEFFICIENTS). None of a float64 call: fft.rfft and fft.irfft are float32's."""
    if call.wide:
        return False
    var d = call.array("diffusivity")
    if call.name != "pde.spectral_heat" or d < 0 or len(call.array_keys) != 2:
        return False
    var dims = call.in_shapes[x].dims()
    var length = _each_axis(call, "length", len(dims), 6.283185307179586)
    if len(length) != len(dims):
        return False
    var again = _again(r, doc, root, [String("u0")])
    if not again.fine:
        return False
    var answer = r.keep_answer()
    var g_in = r.gradient()
    ref p = r.backward
    var x_bar = -1
    if r.wants(x):
        x_bar = _run(p, call.name, again, [g_in], [String("u0")], String(""), dims)
    var d_bar = -1
    if r.wants(d):
        var u = p.reshape(answer, dims)
        var spread = -1  # the Laplacian of the answer, by its own Fourier modes
        for a in range(len(dims)):  # small-loop(the field's axes: at most three)
            var n = dims[a]
            if n == 1:
                continue  # (the one mode of an axis of one point is the mean)
            var modes = dims.copy()
            modes[a] = n // 2 + 1
            modes.append(2)
            var along = String(", \"axis\": ") + String(a) + ", \"pairs\": true"
            var spectrum = p.call(String("fft.rfft"), [u], rule_mark(String("x"), 0) + along, modes)
            var m = _counting(p, n // 2 + 1)
            var kf = 6.283185307179586476925 / length[a]
            var weight = p.scale(p.mul(m, m), Float32(-(kf * kf)))
            var at = List[Int](length=len(dims) + 1, fill=1)
            at[a] = n // 2 + 1
            var bent = p.mul(spectrum, p.reshape(weight, at))
            var part = p.call(String("fft.irfft"), [bent], rule_mark(String("x"), 0) + along + ", \"n\": " + String(n), dims)
            spread = part if spread < 0 else p.add(spread, part)
        if spread < 0:
            d_bar = p.full([1], Float32(0))
        else:
            var each = p.mul(p.reshape(g_in, dims), spread)
            d_bar = p.scale(p.sum(p.line(each), [0]), Float32(call.real("t", 0.0)))
        d_bar = p.reshape(d_bar, call.in_shapes[d].dims())
    if x_bar >= 0:
        r.give(x, x_bar)
    if d_bar >= 0:
        r.give(d, d_bar)
    return True


# ---------------------------------------------------------------- the coefficients of the finite differences


def _each_axis(call: RuleCall, name: String, rank: Int, default: Float64) -> List[Float64]:
    """Setting `name` as one number an axis: a number for every one, or the call's list of them."""
    var k = call.at(name)
    if k >= 0 and len(call.values[k].numbers) > 0:
        return call.values[k].numbers.copy()
    return List[Float64](length=rank, fill=call.real(name, default))


def _served(call: RuleCall, mut given: Bool) -> Bool:
    """Whether every tensor of the call is one the rules read; `given`: one of them is a coefficient's or the boundary's."""
    for k in range(len(call.array_keys)):  # small-loop(the call's arrays: at most six)
        ref key = call.array_keys[k]
        if key == "u0" or key == "v0":
            continue
        if (key != "coefficient" and key != "diffusivity" and key != "speed" and key != "velocity" and key != "bc_value"):
            return False
        given = True
    return True


def _by_rates(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, dims: List[Int]) raises -> Bool:
    """The gradients of a finite-difference solver by its backward function (module note THE COEFFICIENTS)."""
    var rank = len(dims)
    var flows = call.name == "pde.advection"
    var waves = call.name == "pde.wave"
    var setting = String("diffusivity")
    if flows:
        setting = String("velocity")
    elif waves:
        setting = String("speed")
    var dt = call.real("dt", 0.0)
    var dx = _each_axis(call, "dx", rank, 1.0)
    var said = _each_axis(call, setting, rank, 0.0)
    var x = call.array("u0")
    var v = call.array("v0")
    var s = call.array(setting)
    var f = call.array("coefficient")
    var b = call.array("bc_value")
    if len(dx) != rank or (s < 0 and len(said) != rank):
        return False
    var again = _again(r, doc, root, List[String]())
    if not again.fine:
        return False
    var strength = again.value(setting)
    var field = again.value("coefficient")
    if field < 0 and f >= 0:
        field = r.keep_input(f)  # (numbers of the call itself: the call is handed them as they were written)
    var g_in = r.gradient()
    ref p = r.backward
    var g = p.reshape(g_in, dims)
    # THE GRADIENT ASKED DECIDES THE WORK (lane w1224; autograd/solver_node.mojo): the rates' gradient is what reads the
    # forward's states. Where neither the setting's nor the field's gradient is wanted (a coefficient that is data beside
    # a start field that is learned) the backward is asked for the start fields' and the boundary value's alone: it
    # keeps no state and makes no step again, and those gradients are the same words (pde/device/pde_adjoint.mojo WHAT
    # READS A STATE)
    var asked = String("")
    comptime if SOLVER_ASKED_ONLY:
        if not (r.wants(s) or r.wants(f)):
            asked = String(", \"u0_only\": true")
    var x_bar = _run(p, call.name + "_backward", again, [g], [String("grad")], asked, dims)
    var v_bar = -1
    if waves and r.wants(v):
        v_bar = p.output(x_bar, 1, dims)
    var b_bar = -1
    if r.wants(b):
        var none = List[Int]()
        b_bar = p.reshape(p.output(x_bar, 3 if waves else 2, none), call.in_shapes[b].dims())
    var s_bar = -1
    var f_bar = -1
    if r.wants(s) or r.wants(f):
        var by_axis: List[Int] = [rank]
        by_axis.extend(dims.copy())
        var rates = p.output(x_bar, 2 if waves else 1, by_axis)
        var ones = List[Int](length=rank, fill=1)
        var own_axis = s >= 0 and call.in_shapes[s].count() > 1     # one velocity an axis
        var planes = field >= 0 and p.rank(field) == rank + 1       # one field an axis
        var of_setting = List[Int]()
        var of_field = List[Int]()
        for a in range(rank):  # small-loop(the field's axes: at most three)
            var rate = p.reshape(p.narrow(rates, 0, a, 1), dims)
            var step = dt / dx[a]
            if waves:
                step = 2.0 * step * step
            elif not flows:
                step = step / dx[a]
            var here = field
            if planes:
                here = p.reshape(p.narrow(field, 0, a, 1), dims)
            var strong = -1  # the axis's number, where it is a tensor
            if strength >= 0:
                var line = p.line(strength)
                strong = p.reshape(p.narrow(line, 0, a, 1) if own_axis else line, ones)
            if r.wants(s):
                var part = rate
                if here >= 0:
                    part = p.mul(part, here)
                    if waves:
                        part = p.mul(part, here)
                var total = p.scale_exact(p.sum(p.line(part), [0]), Float32(step), step)
                if waves:
                    total = p.mul(total, p.line(strong))
                of_setting.append(total)
            if r.wants(f):
                var part = rate
                if waves:
                    part = p.mul(part, here)
                if strong >= 0:
                    part = p.scale_exact(p.mul(part, strong), Float32(step), step)
                    if waves:
                        part = p.mul(part, strong)
                else:
                    var by = step * said[a] * (said[a] if waves else 1.0)
                    part = p.scale_exact(part, Float32(by), by)
                of_field.append(part)
        if r.wants(s):
            s_bar = of_setting[0]
            if own_axis:
                s_bar = p.join(of_setting, 0)
            else:
                for a in range(1, rank):  # small-loop(as above)
                    s_bar = p.add(s_bar, of_setting[a])
            s_bar = p.reshape(s_bar, call.in_shapes[s].dims())
        if r.wants(f):
            if planes:
                var stacked = List[Int]()
                var one: List[Int] = [1]
                one.extend(dims.copy())
                for a in range(rank):  # small-loop(as above)
                    stacked.append(p.reshape(of_field[a], one))
                f_bar = p.join(stacked, 0)
            else:
                f_bar = of_field[0]
                for a in range(1, rank):  # small-loop(as above)
                    f_bar = p.add(f_bar, of_field[a])
    r.give(x, x_bar)
    if v_bar >= 0:
        r.give(v, v_bar)
    if b_bar >= 0:
        r.give(b, b_bar)
    if s_bar >= 0:
        r.give(s, s_bar)
    if f_bar >= 0:
        r.give(f, f_bar)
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
    var given = False
    if not _served(call, given):
        return False
    if given or (edge == "neumann" and flows) or (edge == "dirichlet" and method == "jacobi"):
        return _by_rates(call, r, doc, root, dims)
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
            var dt = call.real("dt", 1.0)
            var per_time = p.scale_exact(v_bar, Float32(1) / Float32(dt), 1.0 / dt)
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
