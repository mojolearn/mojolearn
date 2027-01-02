# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF A FIELD WHOSE EQUATION IS NOT LINEAR, AS THEIR OWN FORMULAS (lane w1106g, 2026-12-30;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4), over autograd/function_rule_state.mojo; beside the solvers they
differentiate since lane w1110b, out of the module they shared with the images' rules (image/rules_fields.mojo).

  pde.shallow_water                  the steps written again: Rusanov's flux through each face, the step the greatest speed allows
  pde.spectral_burgers               the steps on the coefficients of the modes kept (|m| <= n / 3), their cosines and sines written out
  (the linear steppers: pde/rules_linear_steps.mojo)
The gravity and the viscosity may be tensors (lane w1187; pde/rule_rows_pde.mojo `traits`): the formulas read them where they
read the number, so the same differentiation gives their gradient.

THE CHECK: where a formula does not give the function's own answer to 0.002 of the field's size, the backward is refused in words.
REFUSED in words: more than 256 steps of the shallow water and 1,024 of Burgers' equation, a line above 4,096.

IN FLOAT64 (lane w1478, 2027-01-02; autograd/function_rule_state.mojo THE FLOAT64 WIDTH). A call with dtype='float64' whose fields are float64
tensors of the session (`RuleCall.wide`) has THE SAME TEXT as its rule: the statement's steps are then the wide operation's, and every number of
the call is held as the float64 number it is and no longer as its float32 nearest: the time step, the step over dx and dy, the reach of the
Courant number (`full_exact`, `scale_exact`), gravity, the viscosity and the length (`constant`: exact already). The step the greatest speed allows
is divided by the greatest speed found in float64 (`RuleStatement.greatest`: the kit's own reduction would round it), and Burgers' cosines and
sines are the wide operation's (autograd/wide_ops.mojo OP_WIDE_MORE_FIRST). So the derivative is that of the steps written again in float64, to
float64's rounding. Float32 tensors given to a float64 call, and float64 ones to a float32 call, have no rule (`pde_fields_words`). A float32
call writes the statements it wrote.

CARE: once per node, output and set of shapes; the loops are over a solver's steps, each a few operations. State: none. Unsafe
memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_checked_by_size
from autograd.function_rule_steps import _counting

#: the rule's number: the last of the four that steps of a field took (image/rules_fields.mojo holds the first)
comptime PDE_FIELDS_FIRST = 21783
#: what a refusal adds of a float64 call (lane w1478: the words of the families whose rule serves one, dde/rules_dde.mojo's)
comptime _FLOAT64_WORDS = "; the gradient of a call with dtype='float64' is float64, and is served where the arrays that ask for it are float64 tensors of the session: cast them (Session.to(x, 'float64')), or leave dtype to its default to differentiate it"

comptime _MOST_LINE = 4096
comptime _MOST_WATER = 256
comptime _MOST_BURGERS = 1024


def pde_fields_find(name: String) -> Int:
    """The rule of function `name` here, -1 for none. Once per function node per session."""
    return PDE_FIELDS_FIRST if name == "pde.shallow_water" or name == "pde.spectral_burgers" else -1


def pde_fields_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if pde_fields_find(name) < 0:
        return String("")
    return String(". Its rule serves the fields at the start and the coefficient (grav, viscosity), for at most 256 steps of the shallow "
                  + "water and 1,024 of Burgers' equation" + _FLOAT64_WORDS)


def pde_fields_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    # lane w1478 (module note IN FLOAT64): a call with dtype='float64' has its rule where it is a float64 call (its answer a
    # float64 tensor of the session); float32 tensors given to one, and float64 ones to a float32 call, have none
    if (call.text("dtype", String("")) == "float64") != call.wide:
        return -1
    if call.name == "pde.shallow_water":
        return _water(call, s)
    return _burgers(call, s) if call.output == 0 else -1


# ================================================================================================ the shallow water
def _faces(mut s: RuleStatement, state: List[Int], axis: Int, bc: String, gravity: Int) raises -> List[Int]:
    """What each cell loses along `axis` (the flux through its later face less the one through its earlier), of its depth, of the
    momentum along the axis and of the other: `state` holds the three in that order (pde/pde_body.mojo `pde_sw_face`)."""
    var n = s.p.dim(state[0], axis)
    var sides = List[Int]()  # the three of the cell before each of the n + 1 faces, then of the one after
    for later in range(2):  # small-loop(the earlier cells, then the later)
        for k in range(3):  # small-loop(the depth and the two momenta)
            var at = 0 if later == 0 else n - 1
            var beyond: Int
            if bc == "periodic":
                beyond = s.p.narrow(state[k], axis, n - 1 - at, 1)
            else:
                beyond = s.p.narrow(state[k], axis, at, 1)
                if bc == "wall" and k == 1:
                    beyond = s.p.scale(beyond, Float32(-1))
            if later == 0:
                sides.append(s.p.join([beyond, state[k]], axis))
            else:
                sides.append(s.p.join([state[k], beyond], axis))
    sides.append(gravity)
    var names: List[String] = [String("h"), String("m"), String("t"), String("k"), String("p"), String("r"), String("g")]
    var head = String("U=where(gt(h,0),m/where(gt(h,0),h,1),0); V=where(gt(k,0),p/where(gt(k,0),k,1),0); ")
    head += "L=abs(U)+where(gt(h,0),sqrt(g*where(gt(h,0),h,1)),0); R=abs(V)+where(gt(k,0),sqrt(g*where(gt(k,0),k,1)),0); "
    head += "A=where(ge(L,R),L,R); "
    var through: List[String] = [
        String("0.5*(m+p-A*(k-h))"),
        String("0.5*(m*U+0.5*g*h*h+p*V+0.5*g*k*k-A*(p-m))"),
        String("0.5*(U*t+V*r-A*(r-t))"),
    ]
    var lost = List[Int]()
    for k in range(3):  # small-loop(as above)
        var flux = s.formula(head + through[k], names, sides)
        lost.append(s.p.sub(s.p.narrow(flux, axis, 1, n), s.p.narrow(flux, axis, 0, n)))
    return lost^


def _water(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var state: List[Int] = [s.arg(String("h")), s.arg(String("hu")), s.arg(String("hv"))]
    var steps = call.whole("steps", 0)
    if state[0] < 0 or state[1] < 0 or state[2] < 0 or s.p.rank(state[0]) != 2 or steps < 1 or steps > _MOST_WATER:
        return -1
    if len(call.array_keys) != (4 if s.arg(String("grav")) >= 0 else 3):
        return -1  # (a tensor given for a setting other than grav has no rule)
    var bc = call.text("bc", String("periodic"))
    var gravity = s.p.reshape(s.number_or(call, String("grav"), 9.81), [1, 1])  # lane w1187: the number, or its tensor
    var dx = call.real("dx", 1.0)
    var dy = call.real("dy", 1.0)
    var fixed = call.at("dt") >= 0
    # (lane w1478: the call's numbers in both widths: a float32 statement reads the float32 it read, a float64 one the number)
    var step = s.p.full_exact([1, 1], Float32(call.real("dt", 0.0)), call.real("dt", 0.0))
    var reach = s.p.full_exact([1, 1], Float32(call.real("cfl", 0.45) * min(dx, dy)), call.real("cfl", 0.45) * min(dx, dy))
    var time = -1
    for _ in range(steps):  # driver-loop: over the solver's steps, each of which reads the field the one before it left
        if not fixed:
            var speed = s.formula(String("P=where(gt(h,0),h,1); C=where(gt(h,0),sqrt(g*P),0); X=where(gt(h,0),abs(u)/P,0)+C; "
                                         + "Y=where(gt(h,0),abs(v)/P,0)+C; where(ge(X,Y),X,Y)"),
                                  [String("h"), String("u"), String("v"), String("g")], [state[0], state[1], state[2], gravity])
            var most = s.p.reshape(s.greatest(speed), [1, 1])  # (lane w1478: in float64 the greatest found in float64)
            step = s.formula(String("where(gt(m,0),c/where(gt(m,0),m,1),0)"), [String("m"), String("c")], [most, reach])
            time = step if time < 0 else s.p.add(time, step)
        var down = _faces(s, [state[0], state[2], state[1]], 0, bc, gravity)  # (its momentum along the axis is hv)
        var across = _faces(s, state, 1, bc, gravity)
        var by_y = s.p.scale_exact(step, Float32(1.0 / dy), 1.0 / dy)
        var by_x = s.p.scale_exact(step, Float32(1.0 / dx), 1.0 / dx)
        var after = List[Int]()
        for k in range(3):  # small-loop(the depth and the two momenta)
            var first = down[0 if k == 0 else 3 - k]
            var left = s.p.sub(state[k], s.p.mul(by_y, first))
            after.append(s.p.sub(left, s.p.mul(by_x, across[k])))
        state = after^
    if call.output == 3 and time < 0:
        return -1  # (the time a fixed step reaches is no function of the fields)
    var made = time if call.output == 3 else state[call.output]
    stated_checked_by_size(s, made, s.answer)
    return made


# ================================================================================================ Burgers' equation
def _burgers(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The state is the coefficients a_m, b_m of cos and sin of the modes m = 0 .. n / 3; a step takes u^2's back into them:
    a' = (a - c qb) / e, b' = (b + c qa) / e, c = dt k / 2, e = 1 + nu dt k^2, k = 2 pi m / L (pde/pde_body.mojo
    `pde_burgers_point`)."""
    var u = s.arg(String("u0"))
    var steps = call.whole("steps", 0)
    var viscous = s.arg(String("viscosity")) >= 0  # lane w1187: the viscosity is a tensor
    if u < 0 or s.p.rank(u) != 1 or steps < 1 or steps > _MOST_BURGERS or len(call.array_keys) != (2 if viscous else 1):
        return -1  # (a tensor given for dt, steps or length has no rule)
    var n = s.p.dim(u, 0)
    var modes = n // 3 + 1
    if n < 2 or n > _MOST_LINE:
        return -1
    var mode = s.p.reshape(_counting(s.p, modes), [modes, 1])
    var place = s.p.reshape(_counting(s.p, n), [1, n])
    var length = s.constant(Float64(n))
    var names: List[String] = [String("m"), String("j"), String("n")]
    # (the product m j less its whole turns, exact in float32: the angle is below one turn)
    var angle = String("Q=m*j; T=Q-n*floor((Q+0.5)/n); ")
    var cosines = s.hold(s.formula(angle + "cos(6.283185307179586*T/n)", names, [mode, place, length]))
    var sines = s.hold(s.formula(angle + "sin(6.283185307179586*T/n)", names, [mode, place, length]))
    var share = s.hold(s.formula(String("where(gt(m,0),2,1)/n"), [String("m"), String("n")], [mode, length]))
    var wave: List[String] = [String("m"), String("f"), String("d"), String("v")]
    var given: List[Int] = [mode, s.constant(6.283185307179586 / call.real("length", 6.283185307179586)), s.constant(call.real("dt", 0.0)),
                            s.p.reshape(s.number_or(call, String("viscosity"), 0.0), [1])]
    var pull = s.formula(String("0.5*d*m*f/(1+v*d*m*m*f*f)"), wave, given)
    var kept = s.formula(String("1/(1+v*d*m*m*f*f)"), wave, given)
    if not viscous:  # (numbers of the call: no gradient passes them)
        pull = s.hold(pull)
        kept = s.hold(kept)
    var column = s.p.reshape(u, [n, 1])
    var a = s.p.mul(share, s.p.matmul(cosines, column))
    var b = s.p.mul(share, s.p.matmul(sines, column))
    var to_cos = s.p.transpose(cosines)
    var to_sin = s.p.transpose(sines)
    for _ in range(steps):  # driver-loop: over the solver's steps, each of which reads the field the one before it left
        var y = s.p.add(s.p.matmul(to_cos, a), s.p.matmul(to_sin, b))
        var square = s.p.mul(y, y)
        var qa = s.p.mul(share, s.p.matmul(cosines, square))
        var qb = s.p.mul(share, s.p.matmul(sines, square))
        a = s.p.sub(s.p.mul(kept, a), s.p.mul(pull, qb))
        b = s.p.add(s.p.mul(kept, b), s.p.mul(pull, qa))
    var made = s.p.line(s.p.add(s.p.matmul(to_cos, a), s.p.matmul(to_sin, b)))
    stated_checked_by_size(s, made, s.answer)
    return made
