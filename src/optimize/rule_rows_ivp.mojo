# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE INITIAL VALUE PROBLEMS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo
THE RULE INTERFACE): `rule_rows_ivp(operation, ask, made)`, the answers of the derivative rules of integrate.solve_ivp and
integrate.odeint, as autograd/rule_family.mojo asks a family for them.

  optimize/rules_solvers.mojo        the explicit methods: the derivative of the solver's own steps (8884)
  optimize/rules_implicit_ivp.mojo   'Radau', and which adjoint a call takes
  optimize/rules_adjoint_ivp.mojo    the continuous adjoint, events, odeint (8885)
  optimize/rules_hybrid_ivp.mojo     the continuous adjoint across events that reset the state, and across scheduled times
  optimize/rules_stiff_ivp.mojo      solve_ivp of one large state: one call of solve_ivp_vjp
  optimize/rules_steppers.mojo       the solver objects: a step, ode's integrate, the dense outputs (23210, 23211)
  optimize/rules_sensitivity.mojo   forward_sensitivity: the adjoint of the equation of a solution and its derivative (22872)
  optimize/rules_shooting.mojo      multiple_shooting: the implicit function theorem at the fit (22874)

WHICH UNIT COMPILES IT: `optimize`, the one that holds the table mojolearn.optimize.functions.v1 (the differential equations are
operations of it: core/schema/functions/integrate_ivp.json); the single library calls it from autograd/rule_rows.mojo. What a refusal
says of integrate's solvers and steppers is optimize/rule_rows_optimize.mojo's to say (the steppers' table is optsearch's).

THE KEPT OUTPUT (lane w1026; core/function_call.mojo FUNCTION_KEEPS_OUTPUT): an array a function makes on its way to its answer
and answers only to a recording call, which the rule reads in place of making it again: the steps of a 'Radau' solve (lane
w1100, audit w1100a), whose stages its rule reads off their interpolants; the function keeps them for that method alone
(optimize/ivp_fn_entry.mojo); and the events of a solve, or of a forward_sensitivity, whose state they reset (lanes S5, S5a). Such a function has the slot (its schema's "kept_output"): a node of one without it is refused by
its own call ("got an unexpected keyword argument '@kept'").

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_KEPT, FN_EXTENT_NONE
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import RuleAsk, RuleMade, RULE_T_PAIRS, RULE_T_SOLVER, RULE_T_VALUES
from autograd.rule_door import RULE_T_WIDE  # lane w1456
from autograd.rule_family import RuleFamily, rule_rows_of
from optimize.rule_rows_optimize import is_solver_question, solver_question
from optimize.rules_implicit_ivp import fn_implicit_solver_rule
from optimize.rules_sensitivity import SENSITIVITY_RULE, sensitivity_rule, sensitivity_words
from optimize.rules_shooting import SHOOTING_RULE, shooting_constants, shooting_rule, shooting_words
from optimize.rules_solvers import FN_RULE_ODEINT, FN_RULE_SOLVE_IVP, _refuse_always, fn_solver_rule_find
from optimize.rules_steppers import (
    STEPPERS_FLOW, STEPPERS_FORMULA, steppers_find, steppers_rule, steppers_state, steppers_words,
)

#: of forward_sensitivity with dtype='float64' given float32 tensors (lane w1478: given float64 tensors its gradient is served,
#: optimize/rules_sensitivity.mojo IN FLOAT64), and of float64 tensors given to one in float32
comptime _FLOAT64_SENSITIVITY_WORDS = "this solution and its derivatives were integrated in float64 and answered to float32 tensors, whose gradients are float32 and would hold fewer digits than were asked for: give y0 (and args) as float64 tensors (Session.tensor(x, dtype='float64'), Session.to(x, 'float64')) for a float64 gradient, or leave dtype to its default to differentiate it"
comptime _FLOAT64_SENSITIVITY_GIVEN_WORDS = "a tensor of float64 numbers was given to a forward_sensitivity in float32: say dtype='float64' for a float64 solution and its float64 gradient, or cast the tensor (Session.to(x, 'float32'))"


struct IvpRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("integrate."):
            return -1
        if name == "integrate.forward_sensitivity":
            return SENSITIVITY_RULE
        if name == "integrate.multiple_shooting":
            return SHOOTING_RULE
        var rule = fn_solver_rule_find(name)
        return rule if rule >= 0 else steppers_find(name)  # (lane w1248)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return (rule == FN_RULE_SOLVE_IVP or rule == FN_RULE_ODEINT or rule == STEPPERS_FORMULA or rule == STEPPERS_FLOW or rule == SENSITIVITY_RULE
                or rule == SHOOTING_RULE)

    @staticmethod
    def words(name: String) raises -> String:
        if name == "integrate.forward_sensitivity":
            return sensitivity_words()
        if name == "integrate.multiple_shooting":
            return shooting_words()
        return steppers_words(name)  # (solve_ivp's and odeint's: optimize/rule_rows_optimize.mojo, in this unit too)

    @staticmethod
    def traits(rule: Int) -> Int:
        # (a solver object's numbers, its status and its counts, are answers of the step before: tensors given for values; the state of
        # an ode may be complex)
        # (forward_sensitivity's binding depends on how many events reset the state, and its condition is solve_ivp's: lane S5a)
        if rule == SHOOTING_RULE:
            return 0
        if rule == FN_RULE_SOLVE_IVP or rule == SENSITIVITY_RULE:
            # lane w1456: integrate.solve_ivp's rule serves a FLOAT64 call (a solve with dtype='float64' given float64 tensors:
            # optimize/rules_implicit_ivp.mojo `_float64_rule`, the continuous adjoint in float64), and says in words what
            # of one it does not serve yet. Lane w1478: integrate.forward_sensitivity's does too (optimize/rules_sensitivity.mojo
            # IN FLOAT64); its word beside this one is what it was (RULE_T_SOLVER)
            return RULE_T_SOLVER | RULE_T_WIDE
        # (lane w1478: the solver objects' rules serve a float64 call too: optimize/rules_steppers.mojo IN FLOAT64)
        return RULE_T_VALUES | RULE_T_PAIRS | RULE_T_WIDE if rule == STEPPERS_FORMULA or rule == STEPPERS_FLOW else RULE_T_SOLVER

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_KEPT if rule == FN_RULE_SOLVE_IVP or rule == SENSITIVITY_RULE else FN_EXTENT_NONE

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        return shooting_constants(call) if call.name == "integrate.multiple_shooting" else List[String]()

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == SHOOTING_RULE:
            return shooting_rule(call, r)
        if rule == STEPPERS_FLOW:
            return steppers_rule(call, r)
        if rule == SENSITIVITY_RULE:
            # lane w1467, lane w1478: the call's word and its tensors' must be one: a float64 call (`RuleCall.wide`: its answer
            # is a float64 tensor) has the rule in float64; float32 tensors given to a float64 solution, and float64 ones to
            # a float32 one, are refused in words
            if (call.text("dtype", "") == "float64") != call.wide:
                _refuse_always(r, String(_FLOAT64_SENSITIVITY_GIVEN_WORDS) if call.wide else String(_FLOAT64_SENSITIVITY_WORDS))
                return True
            return sensitivity_rule(call, r, extent)
        return fn_implicit_solver_rule(rule, call, r, arguments, extent)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == STEPPERS_FORMULA

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return steppers_state(call, s)


def rule_rows_ivp(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the initial value problems' rules to one question of the rule door (module note)."""
    if is_solver_question(operation):
        if not IvpRules.holds(ask.rule):
            return False
        solver_question(operation, ask, made)
        return True
    return rule_rows_of[IvpRules](operation, ask, made)
