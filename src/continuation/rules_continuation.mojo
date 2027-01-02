# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF integrate.bifurcation_point (23660), of y, parameter and period in args, by the implicit function theorem. The point's unknowns x
solve the square system that defines it, G(x; args) = 0, and the function answers dx / dargs = - G_x^-1 G_args beside them (dy, dparameter, dperiod:
continuation/cells_form.mojo `ct_moves`). So the backward is one product with that matrix and runs nothing again. The number of args that is the
parameter itself is a guess, and has the gradient 0, as y0 and period have.

NOT SERVED: the normal form, the null vectors and the derivatives themselves, which move with the second and third derivatives' own derivatives.
integrate.continuation has no rule: where its points stand is the step control's choice; a point at a given parameter is optimize.root's, a bifurcation
this function's.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

comptime BIFURCATION_RULE = 23660  # this family's: 23660

comptime _NAME = "integrate.bifurcation_point"
# the function's visible outputs (core/schema/functions/integrate_continuation.json, in its order)
comptime _Y = 0
comptime _PARAMETER = 1
comptime _DY = 4
comptime _DPARAMETER = 5
comptime _FOUND = 6
comptime _PERIOD = 7
comptime _DPERIOD = 9


def _moved(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The backward's program; False: none for these arguments."""
    var args = call.array("args")
    if args < 0 or (call.output != _Y and call.output != _PARAMETER and call.output != _PERIOD):
        return False
    var k = call.in_shapes[args].d[call.in_shapes[args].ndim - 1]
    var dims = call.out_shape.dims()
    var n = 1
    var which = _DPARAMETER if call.output == _PARAMETER else _DPERIOD
    if call.output == _Y:
        n = dims.pop()
        which = _DY
    var batch = call.out_shape.count() // n
    var kept_dims = dims.copy()
    if call.output == _Y:
        kept_dims.append(n)
    kept_dims.append(k)
    var moves = r.keep_output(which, kept_dims)
    var g = r.gradient()
    ref p = r.backward
    var line = p.reshape(g, [batch, 1, n])
    var table = p.reshape(moves, [batch, n, k])
    var pulled = p.reshape(p.matmul(line, table), [batch, k])
    if call.in_shapes[args].ndim == 1:  # (one row of args for every branch)
        r.give(args, p.reshape(p.sum(pulled, [0]), [k]))
    else:
        r.give(args, pulled)
    ref c = r.guard
    var found = c.values(c.output(r.n, _FOUND, dims), True)
    var none = c.number(found, Float32(0))
    r.refuse_if(c.compare(RULE_EQ, found, none), String("a point was not found from its guess, and has no derivative: start nearer"))
    return True


struct ContinuationRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return BIFURCATION_RULE if name == _NAME else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == BIFURCATION_RULE

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds. Error path only."""
        if name == _NAME:
            return String(". Its rule serves y, parameter and period in args, a tensor; the normal form, the vectors and the derivatives have none")
        if name == "integrate.continuation":
            return String(". Where its points stand is the step control's choice: integrate.bifurcation_point has the gradient of a fold or a Hopf point "
                          + "in args, and optimize.root that of an equilibrium")
        return String("")

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        """Where the search starts is no part of its answer."""
        var names: List[String] = [String("y0"), String("period")]
        return names^

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return _moved(call, r)


def rule_rows_continuation(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the family's rule to one question of the rule door (module note)."""
    return rule_rows_of[ContinuationRules](operation, ask, made)
