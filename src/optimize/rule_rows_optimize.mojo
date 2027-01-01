# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE OPTIMIZERS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_optimize(operation, ask, made)`, the answers of the derivative rules of optimize, as
autograd/rule_family.mojo asks a family for them.

  optimize/rules_solvers.mojo   root, minimize, least_squares, curve_fit: the implicit function theorem at the solution
                                (8880 .. 8883)
  optimize/rules_optima.mojo    constrained problems at their active set, quasi-Newton formulas (20900)
  optimize/rules_finders.mojo   the finders that take a program (21765)
  optimize/rules_searches.mojo  bracket and line_search by the steps they took (22314), a matching's value (22315)
  optimize/rules_rosenbrock.mojo   rosen and its derivatives, each by the next (8962)
  optimize/rules_robust.mojo    minimize_robust's value, by the envelope theorem with the scenarios' own weights, and its x, by the implicit function theorem (22873)

WHICH UNIT COMPILES IT: `optimize`, which holds the table mojolearn.optimize.functions.v1; it answers for the functions of the
unit `optsearch` too (mojolearn.optimize.search.v1; capi/split/front/autograd/rule_rows.mojo `_beside`). The single library calls
it from autograd/rule_rows.mojo. The solvers of an initial value problem,
whose table is optimize's too, have rows of their own (optimize/rule_rows_ivp.mojo).

A SOLVER'S OWN QUESTIONS (`solver_question`): the condition a call did not meet (it did not converge) and what an error of the
rule's forward program means.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_DET, FN_EXTENT_NONE
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_constants_of
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.function_rule_parts import FINDERS_FIRST
from autograd.rule_door import (
    RuleAsk, RuleMade, RULE_OP_EXTENT, RULE_OP_FAILED, RULE_OP_UNMET, RULE_T_SOLVER, RULE_T_VALUES,
    rule_record_names, rule_record_notices, rule_record_numbers, rule_record_outs,
)
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.rule_record import rule_record_count
from optimize.rules_finders import finders_find, finders_outputs, finders_state, finders_words
from optimize.rules_optima import OPTIMA_FIRST, fn_optima_find, fn_optima_outputs, fn_optima_state, fn_optima_words
from optimize.rules_robust import ROBUST_RULE, robust_find, robust_outputs, robust_state, robust_words
from optimize.rules_rosenbrock import ROSENBROCK_RULE, rosenbrock_find, rosenbrock_rule, rosenbrock_words
from optimize.rules_searches import (
    MATCHING_RULE, SEARCHES_RULE, searches_find, searches_outputs, searches_state, searches_words,
)
from optimize.rules_solvers import (
    FN_RULE_CURVE_FIT, FN_RULE_ROOT, fn_solver_extent, fn_solver_failed, fn_solver_rule, fn_solver_rule_find, fn_solver_unmet,
    fn_solver_words,
)

#: THE ARGUMENTS AN ANSWER DOES NOT DEPEND ON (lane w906): a converged solve does not depend on where it started, on its scaling
#: or on its starting matrices
comptime OPTIMIZE_CONSTANTS: StaticString = """
optimize.root|x0,diag
optimize.minimize|x0,hess_inv0,hess_init_matrix,direc,initial_simplex,scale,offset
optimize.least_squares|x0
optimize.curve_fit|p0
optimize.minimize_robust|x0
optimize.linprog|c
"""


struct OptimizeRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("optimize."):
            return -1
        var rule = fn_solver_rule_find(name)
        if rule < 0:
            rule = fn_optima_find(name)
        if rule < 0:
            rule = rosenbrock_find(name)
        if rule < 0:
            rule = searches_find(name)
        if rule < 0:
            rule = robust_find(name)
        return rule if rule >= 0 else finders_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return ((rule >= FN_RULE_ROOT and rule <= FN_RULE_CURVE_FIT) or rule == OPTIMA_FIRST or rule == FINDERS_FIRST
                or rule == ROSENBROCK_RULE or rule == SEARCHES_RULE or rule == MATCHING_RULE or rule == ROBUST_RULE)

    @staticmethod
    def words(name: String) raises -> String:
        # (`fn_solver_words` says integrate's solvers and steppers too, whose tables are these units')
        return fn_solver_words(name) + fn_optima_words(name) + finders_words(name) + rosenbrock_words(name) + searches_words(name) + robust_words(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        if rule == FINDERS_FIRST or rule == SEARCHES_RULE:
            return RULE_T_VALUES  # (args given as a tensor for a value is an array of the finder's rule)
        return RULE_T_SOLVER if rule <= FN_RULE_CURVE_FIT else 0

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_DET if rule == SEARCHES_RULE else FN_EXTENT_NONE  # (how many evaluations the search made)

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        return rule_constants_of(OPTIMIZE_CONSTANTS, call)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == ROSENBROCK_RULE:
            return rosenbrock_rule(call, r)
        return fn_solver_rule(rule, call, r, arguments, extent)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == OPTIMA_FIRST or rule == FINDERS_FIRST or rule == SEARCHES_RULE or rule == MATCHING_RULE or rule == ROBUST_RULE

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        # (the constrained problems read numbers and programs of the call in ways of their own; a finder's setting given as a
        # tensor: the refusal names it)
        return rule == OPTIMA_FIRST or stated_reads_all(call, False)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == OPTIMA_FIRST:
            fn_optima_outputs(call, outputs, dims)
        elif rule == SEARCHES_RULE or rule == MATCHING_RULE:
            searches_outputs(call, outputs, dims)
        elif rule == ROBUST_RULE:
            robust_outputs(call, outputs, dims)
        else:
            finders_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == SEARCHES_RULE or rule == MATCHING_RULE:
            return searches_state(call, s)
        if rule == ROBUST_RULE:
            return robust_state(call, s)
        return fn_optima_state(call, s) if rule == OPTIMA_FIRST else finders_state(call, s)


def solver_question(operation: Int, ask: RuleAsk, mut made: RuleMade) raises:
    """RULE_OP_EXTENT, RULE_OP_UNMET and RULE_OP_FAILED of a solver's rule (module note), its own or
    optimize/rule_rows_ivp.mojo's. The call's record is read in place: four lists of the session's, autograd/rule_door.mojo
    `rule_record_*`. Once per recorded solver node that carries a gradient."""
    if operation == RULE_OP_EXTENT:
        made.number = fn_solver_extent(ask.rule, rule_record_names(ask)[], rule_record_outs(ask)[], rule_record_numbers(ask)[])
    elif operation == RULE_OP_UNMET:
        made.text = fn_solver_unmet(ask.rule, rule_record_names(ask)[], rule_record_outs(ask)[], rule_record_notices(ask)[])
    else:
        made.text = fn_solver_failed(ask.text)


def is_solver_question(operation: Int) -> Bool:
    return operation == RULE_OP_EXTENT or operation == RULE_OP_UNMET or operation == RULE_OP_FAILED


def rule_rows_optimize(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the optimizers' rules to one question of the rule door (module note)."""
    if is_solver_question(operation):
        if operation == RULE_OP_EXTENT and ask.rule == SEARCHES_RULE:
            # (the question names no function: a bracket counts in funcalls, and its fc is a value; a line search counts in fc)
            made.number = rule_record_count(ask, String("funcalls"))
            if made.number == 0:
                made.number = rule_record_count(ask, String("fc"))
            return True
        if ask.rule < FN_RULE_ROOT or ask.rule > FN_RULE_CURVE_FIT:
            return False
        solver_question(operation, ask, made)
        return True
    return rule_rows_of[OptimizeRules](operation, ask, made)
