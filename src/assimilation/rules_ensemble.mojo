# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF THE ENSEMBLE KALMAN METHODS inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE):

  ensemble_kalman_filter, ensemble_kalman_smoother   one call of ensemble_kalman_filter_vjp with the node's own arguments, in X, initial_ensemble,
        observation_covariance, transition_covariance and args. A gradient in the means is one in the ensembles, its N-th part a member
  ensemble_kalman_inversion   ensemble_kalman_inversion_vjp, in y, initial_ensemble, observation_covariance and args, of its answers x and ensemble, the
        lengths that the misfits choose among what moves
  gaspari_cohn   its own formula, which the session differentiates as often as asked

What the caller's programs hold inside is a constant to these rules; what they take as args moves.
CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RuleBuild, RuleCall, rule_mark
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from assimilation.rules_variational import VariationalRules
from core.native_json_value import JsonDoc
from optimize.rule_arguments import rule_handed, rule_opened

comptime ENSEMBLE_FILTER_RULE = 23640  # this family's: 23640 .. 23643
comptime ENSEMBLE_SMOOTHER_RULE = 23641
comptime ENSEMBLE_INVERSION_RULE = 23642
comptime ENSEMBLE_TAPER_RULE = 23643

comptime _PATH = "statespace."
#: the taper at the distance d and the radius c; q stands off 0, where the outer part is not taken but is still worked out. The even powers of the inner
#: part are written in u = d / c, not in its size: abs has the slope 0 at 0, and a square of it would have no second derivative there, for -10 / (3 c^2)
comptime _TAPER: StaticString = "u=d/c; r=abs(u); s=u*u; q=where(lt(r,1),1,r); where(lt(r,1),1+s*(r*5/8+s*(1/2-r/4)-5/3),where(lt(r,2),4-5*r+r*r*(5/3+r*(5/8+r*(r/12-1/2)))-2/(3*q),0))"


def _pulled(call: RuleCall, mut r: RuleBuild, arguments: String, inverts: Bool, smooth: Bool) raises -> Bool:
    """The call of the gradient's function. False: an argument is given in a form it does not take."""
    var seen_name = String("y") if inverts else String("X")
    var seen = call.array(seen_name)
    var first = call.array("initial_ensemble")
    if seen < 0 or first < 0:
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var members = String("")
    var kept = List[Int]()
    var none = List[String]()
    if not rule_handed(call, r, doc, root, none, none, False, kept, members):
        return False
    # the ensembles' extents: the filters' axis and the steps', then the members and the state
    var dims = List[Int]()
    var ones = List[Int]()
    var observed = call.in_shapes[seen].dims()
    if not inverts:
        if len(observed) == 3:
            dims.append(observed[0])
        dims.append(observed[len(observed) - 2] if len(observed) > 1 else observed[0])
    ones = dims.copy()
    var start = call.in_shapes[first].dims()
    var size = start[len(start) - 2]
    var n = start[len(start) - 1]
    dims.append(size)
    dims.append(n)
    ones.append(1)
    ones.append(n)
    var g = r.gradient()
    ref p = r.backward
    var given: Int
    if call.output == 0:  # (the mean: each member has its share)
        given = p.mul(p.reshape(g, ones), p.full(dims, Float32(1.0 / Float64(size))))
    else:
        given = p.reshape(g, dims)
    members += rule_mark(String("grad_ensemble") if inverts else String("grad_ensembles"), len(kept))
    kept.append(given)
    if smooth:
        members += ", \"smooth\": true"
    var called = p.call(String("statespace.ensemble_kalman_inversion_vjp") if inverts else String("statespace.ensemble_kalman_filter_vjp"), kept,
                        members, observed)
    # (the function's outputs 1 on, in their order; an inversion has no transition)
    var names: List[String] = [String("initial_ensemble"), String("observation_covariance")]
    if not inverts:
        names.append(String("transition_covariance"))
    names.append(String("args"))
    var wanted = List[Int]()
    var bars = List[Int]()
    for k in range(len(names)):  # small-loop(what may ask for a gradient)
        var at = call.array(names[k])
        if at >= 0 and r.wants(at):
            wanted.append(at)
            bars.append(r.backward.output(called, 1 + k, call.in_shapes[at].dims()))
    if r.wants(seen):
        r.give(seen, called)
    for k in range(len(wanted)):  # small-loop(as above)
        r.give(wanted[k], bars[k])
    var wrong = r.bad_answer(False)
    var words = String("the ensembles are not finite, and have no derivative there")
    var noise = call.array("transition_covariance")
    if r.wants(noise) and call.in_shapes[noise].ndim < 2:
        # (a variance enters by its root; a matrix that has none the gradient's own function refuses)
        var line = r.guard.line(noise)
        var still = r.guard.compare(RULE_EQ, line, r.guard.number(line, Float32(0)))
        wrong = r.guard.join([wrong, still], 0)
        words += ", or a variance of transition_covariance is 0, where its root has no derivative"
    r.refuse_if(wrong, words)
    return True


def _tapered(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """gaspari_cohn's own formula; -1: the distances are no tensor."""
    var d = s.arg(String("distances"))
    if d < 0:
        return -1
    return s.formula(String(_TAPER), [String("d"), String("c")], [d, s.constant(call.real("radius", 1.0))])


struct EnsembleRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "statespace.ensemble_kalman_filter":
            return ENSEMBLE_FILTER_RULE
        if name == "statespace.ensemble_kalman_smoother":
            return ENSEMBLE_SMOOTHER_RULE
        if name == "statespace.ensemble_kalman_inversion":
            return ENSEMBLE_INVERSION_RULE
        return ENSEMBLE_TAPER_RULE if name == "statespace.gaspari_cohn" else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= ENSEMBLE_FILTER_RULE and rule <= ENSEMBLE_TAPER_RULE

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds. Error path only."""
        if not name.startswith(String(_PATH)):
            return String("")
        if name == "statespace.ensemble_kalman_inversion":
            return String(". Its rule serves x and ensemble, in y, initial_ensemble, observation_covariance and args, y and initial_ensemble tensors; the record "
                          + "of the iterations has none")
        if name == "statespace.ensemble_kalman_filter" or name == "statespace.ensemble_kalman_smoother":
            return String(". Its rule serves the means and the ensembles, in X, initial_ensemble, observation_covariance, transition_covariance and args, "
                          + "X and initial_ensemble tensors; the distances of a localization are constants")
        if name == "statespace.gaspari_cohn":
            return String(". Its rule serves gradients with respect to distances")
        if name.endswith("_vjp"):  # (the variational methods' too)
            return String(". It is itself a gradient, and a second derivative is not offered")
        return String("")

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == ENSEMBLE_TAPER_RULE

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return rule == ENSEMBLE_TAPER_RULE

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if call.output > 1:  # (an inversion's record of its steps)
            return False
        if rule == ENSEMBLE_INVERSION_RULE:
            return _pulled(call, r, arguments, True, False)
        return _pulled(call, r, arguments, False, rule == ENSEMBLE_SMOOTHER_RULE)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return _tapered(call, s)


def rule_rows_ensemble(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the family's rules to one question of the rule door: the ensemble's (module note), then the variational methods'
    (assimilation/rules_variational.mojo)."""
    if rule_rows_of[EnsembleRules](operation, ask, made):
        return True
    return rule_rows_of[VariationalRules](operation, ask, made)
