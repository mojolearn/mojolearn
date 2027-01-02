# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF integrate.system_fit (23670), of the fitted `values` in the observations y and their errors sigma, with the rows of the family for the rule
door (autograd/rule_door.mojo). One call of the function's own product, integrate.system_fit_vjp, with the node's arguments, the numbers the fit ended at
and the gradient that reached them: what it computes is equations/estimate.mojo `fit_pulled`, the implicit function theorem at the fit, by
integrate.multiple_shooting's own second derivatives, or for a fit by optimize.least_squares by those of its residuals' program.

The other answers of a fit have no rule of their own: y at the fit, the curvature and the covariance are functions of the values, and a program that
differentiates them takes the system's program (integrate.system_program with `free`) to integrate.solve_ivp, integrate.forward_sensitivity and
sensitivity.fisher_information, which have theirs.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_LE, RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from core.native_json_value import JsonDoc
from optimize.rule_arguments import rule_handed, rule_opened

comptime SYSTEM_FIT_RULE = 23670  # this family's: 23670 .. 23679
comptime _FIT = "integrate.system_fit"
#: the places of `values` and `status` among the function's answers (equations/estimate_entry.mojo `_fit`)
comptime _VALUES = 0
comptime _STATUS = 1


def system_fit_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The backward's program (module note). False: none for these arguments."""
    if call.output != _VALUES:
        return False
    var y_at = call.array("y")
    var s_at = call.array("sigma")
    if not (r.wants(y_at) or r.wants(s_at)):
        return True  # (another argument alone asks for a gradient: refused by its name)
    if y_at < 0:
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var kept = List[Int]()
    var members = String("")
    var left: List[String] = [String("start"), String("n_segments"), String("max_nfev"), String("absolute_sigma"), String("identifiability"),
                              String("num"), String("reach"), String("conf_level"), String("rank_tol")]
    if not rule_handed(call, r, doc, root, left, List[String](), False, kept, members):
        return False
    members += rule_mark(String("values"), len(kept)) + ", "
    kept.append(r.keep_answer())
    var given = r.gradient()
    members += rule_mark(String("grad"), len(kept))
    kept.append(given)
    ref p = r.backward
    var called = p.call(String("integrate.system_fit_vjp"), kept, members, call.in_shapes[y_at].dims())
    if r.wants(s_at):
        r.give(s_at, p.output(called, 1, call.in_shapes[s_at].dims()))
    r.give(y_at, called)
    ref c = r.guard
    var status = c.values(c.output(r.n, _STATUS, List[Int]()), True)
    var flag = c.compare(RULE_LE, status, c.number(status, Float32(0)))
    r.refuse_if(flag, String("the fit did not converge, and its gradient is that of the solution: raise max_nfev, or start nearer"))
    return True


struct EstimateRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return SYSTEM_FIT_RULE if name == _FIT else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == SYSTEM_FIT_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if name == _FIT:
            return String(". Its rule serves the answer values in y and sigma, y given as a tensor, of a fit that converged; the start, the "
                          + "bounds, the numbers that are fixed and the times have no gradient")
        if name == "integrate.system_fit_vjp":
            return String(". It is itself a gradient, and a second derivative is not offered")
        if name == "integrate.system_identifiability":
            return String(". Its verdicts are decisions; the numbers beside them are sensitivity.fisher_information's, confidence_region's and "
                          + "profile_likelihood's, which have gradients, over the program integrate.system_program writes")
        if name == "integrate.system_design":
            return String(". Which candidates it takes is a decision; the criterion of a set is sensitivity.design.optimality's and "
                          + "expected_information_gain's, which have gradients")
        return String("")

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        """Where a fit started is no part of its answer."""
        var names: List[String] = [String("start")]
        return names^

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return system_fit_rule(call, r, arguments)


def rule_rows_equations(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the equation systems' rules to one question of the rule door (module note)."""
    return rule_rows_of[EstimateRules](operation, ask, made)
