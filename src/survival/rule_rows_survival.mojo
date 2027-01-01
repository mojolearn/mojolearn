# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF SURVIVAL, THE BEATS AND THE SCORECARD (lane w1110d; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE
RULE INTERFACE): `rule_rows_survival(operation, ask, made)`, as autograd/rule_family.mojo asks a family for them.

  survival/rules_survival.mojo    scores, residuals and curves; survival/rules_cox_path.mojo  the penalized Cox path;
                                  ecg/rules_beats.mojo  beats; survival/rules_scorecard.mojo  the points of a scorecard, what a table of
                                  bins gives a value, and the limits of its coefficients; survival/rules_timeline.mojo  the split
                                  table of changes (21786, one number: the name tells)
  survival/rules_times.mojo       the log-rank tests (22311): the binding depends on how many groups the call told apart, which the
                                  record says (RULE_OP_EXTENT)
  ecg/rules_beats.mojo            hrv_time_domain in fs (22312: it reads a tensor given for a number)

WHICH UNIT COMPILES IT: `survival`, the one that holds the tables mojolearn.survival.functions.v1,
mojolearn.preprocessing.scorecard.functions.v1 (survival/function_rows_f2b.mojo), mojolearn.survival.timevarying.v1, .coxpath.v1 and
mojolearn.ecg.v1 (biomed/function_rows_biomed.mojo); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_DET, FN_EXTENT_NONE
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_parts import RECORDS_FIRST
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_EXTENT, RULE_T_VALUES
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.rule_record import rule_record_count
from ecg.rules_beats import beats_state, beats_words
from survival.rules_cox_path import cox_path_outputs, cox_path_state, cox_path_words
from survival.rules_scorecard import scorecard_has, scorecard_outputs, scorecard_state, scorecard_words
from survival.rules_survival import survival_has, survival_outputs, survival_state, survival_words
from survival.rules_timeline import timeline_outputs, timeline_state
from survival.rules_times import logrank_has, logrank_state, logrank_words

comptime SURVIVAL_RULE = RECORDS_FIRST + 2
comptime LOGRANK_RULE = 22311
comptime HEART_RATE_RULE = 22312


struct SurvivalRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if logrank_has(name):
            return LOGRANK_RULE
        if name == "ecg.hrv_time_domain":
            return HEART_RATE_RULE
        var found = (survival_has(name) or scorecard_has(name) or name == "ecg.calc_rr" or name == "ecg.calc_mean_hr"
                     or name == "survival.cox_elastic_net_path" or name == "survival.add_covariate_to_timeline")
        return SURVIVAL_RULE if found else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == SURVIVAL_RULE or rule == LOGRANK_RULE or rule == HEART_RATE_RULE

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_VALUES if rule == HEART_RATE_RULE else 0  # (fs, a number of the call, given as a tensor)

    @staticmethod
    def first_alone(name: String) raises -> Bool:
        # lane w1439 (audit w1430, T8): logistic_inference's rule holds the fitted coefficients still (survival/
        # rules_scorecard.mojo `_inference`): the derivative of its answers at those coefficients, whose own derivative
        # leaves out how the coefficients move
        return name == "logistic_inference"

    @staticmethod
    def words(name: String) raises -> String:
        return survival_words(name) + beats_words(name) + scorecard_words(name) + cox_path_words(name) + logrank_words(name)

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_DET if rule == LOGRANK_RULE else FN_EXTENT_NONE  # (a number of the call's own record)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return not call.complex and stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if call.name == "survival.cox_elastic_net_path":
            cox_path_outputs(call, outputs, dims)
        elif call.name == "survival.add_covariate_to_timeline":
            timeline_outputs(call, outputs, dims)
        elif scorecard_has(call.name):
            scorecard_outputs(call, outputs, dims)
        else:
            survival_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == LOGRANK_RULE:
            return logrank_state(call, s)
        if call.name.startswith("ecg."):
            return beats_state(call, s)
        if call.name == "survival.cox_elastic_net_path":
            return cox_path_state(call, s)
        if call.name == "survival.add_covariate_to_timeline":
            return timeline_state(call, s)
        return scorecard_state(call, s) if scorecard_has(call.name) else survival_state(call, s)


def rule_rows_survival(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of survival's rules to one question of the rule door (module note)."""
    if operation == RULE_OP_EXTENT:
        if ask.rule != LOGRANK_RULE:
            return False
        made.number = rule_record_count(ask, String("n_groups"))
        return True
    return rule_rows_of[SurvivalRules](operation, ask, made)
