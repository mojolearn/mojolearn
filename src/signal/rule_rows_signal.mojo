# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE TRANSFORMS, THE FILTERS AND THE SYSTEMS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives";
autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_signal(operation, ask, made)`, the answers of the derivative rules of
fft and signal, as autograd/rule_family.mojo asks a family for them.

  signal/rules_linear.mojo         the Fourier family, lfilter, sosfilt and the convolutions (8840 .. 8847)
  signal/rules_signal2.mojo        zero phase, 2-D, resampling, short-time, densities, chirp, smoothing, wavelets (8930 .. 8949)
  signal/rules_systems.mojo        filters as numbers, their responses, state spaces and waves, by their own formulas (20400 .. 20402)
  signal/rules_designs.mojo        the recursive designs, their prototypes, changes of band and orders, in their settings (20410; its complex
                                   numbers, roots and sections: signal/rules_roots.mojo)
  signal/rules_system_input.mojo   the input of lsim, dlsim and system_output (20450)
  x_fft/fft_rule.mojo              the derivative of one pass of a Fourier transform: the numbers the first two's programs hold and
                                   the session's own transforms are handed (RULE_OP_TAPE)

WHICH UNIT COMPILES IT: `signal`, which holds mojolearn.fft.functions.v1, .fft.real.v1, .signal.functions.v1, .signal.spectral.v1
and .signal.cross.v1; it answers for the functions of the unit `filters` too (mojolearn.signal.filters.v1, .samples.v1, .more.v1,
.extra.v1, .systems.v1; capi/split/front/autograd/rule_rows.mojo `_beside`). The single library calls it from autograd/rule_rows.mojo. A statement of any family that calls a
filter, a convolution or a transform has the rule through RULE_OP_INLINE.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_KEPT, FN_EXTENT_NONE, FN_EXTENT_PAIRS
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_TAPE, RULE_T_PAIRS, RULE_T_VALUES
from autograd.rule_family import RuleFamily, rule_rows_of
from signal.rules_designs import (
    FN_RULE_DESIGNS, fn_designs_find, fn_designs_outputs, fn_designs_state, fn_designs_words,
)
from signal.rules_linear import FN_RULE_LINEAR_FIRST, FN_RULE_LINEAR_LAST, fn_linear_find, fn_linear_rule, fn_linear_words
from signal.rules_signal2 import (
    FN_RULE_SIGNAL2_FIRST, FN_RULE_SIGNAL2_LAST, fn_signal2_find, fn_signal2_kept, fn_signal2_rule, fn_signal2_words,
)
from signal.rules_system_input import (
    FN_RULE_SYSTEM_INPUT, fn_system_input_find, fn_system_input_rule, fn_system_input_words,
)
from signal.rules_systems import (
    fn_systems_find, fn_systems_holds, fn_systems_outputs, fn_systems_state, fn_systems_traits, fn_systems_words,
)
from x_fft.fft_rule import fft_adjoint_words


struct SignalRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not (name.startswith("signal.") or name.startswith("fft.")):
            return -1
        var rule = fn_linear_find(name)
        if rule < 0:
            rule = fn_signal2_find(name)  # lane w917
        if rule < 0:
            rule = fn_system_input_find(name)  # audit w1100b
        if rule < 0:
            rule = fn_systems_find(name)  # lane w1106
        if rule < 0:
            rule = fn_designs_find(name)  # lane w1246
        return rule

    @staticmethod
    def holds(rule: Int) -> Bool:
        return ((rule >= FN_RULE_LINEAR_FIRST and rule <= FN_RULE_LINEAR_LAST)
                or (rule >= FN_RULE_SIGNAL2_FIRST and rule <= FN_RULE_SIGNAL2_LAST)
                or fn_systems_holds(rule) or rule == FN_RULE_DESIGNS or rule == FN_RULE_SYSTEM_INPUT)

    @staticmethod
    def words(name: String) raises -> String:
        # (each name has words in one of the five only)
        return (fn_linear_words(name) + fn_signal2_words(name) + fn_system_input_words(name) + fn_systems_words(name)
                + fn_designs_words(name))

    @staticmethod
    def traits(rule: Int) -> Int:
        if rule == FN_RULE_DESIGNS:  # (its settings may be tensors, its roots pairs)
            return RULE_T_VALUES | RULE_T_PAIRS
        return fn_systems_traits(rule)  # (0 for every other rule but the smoother's and the analog responses')

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        """The densities read the spectra their function kept (lane w1026; core/function_call.mojo FUNCTION_KEEPS_OUTPUT): welch,
        periodogram, spectrogram and csd. The designs' roots are real numbers or pairs."""
        if rule == FN_RULE_DESIGNS:
            return FN_EXTENT_PAIRS
        var kept = rule >= FN_RULE_SIGNAL2_FIRST and rule <= FN_RULE_SIGNAL2_LAST and fn_signal2_kept(rule)
        return FN_EXTENT_KEPT if kept else FN_EXTENT_NONE

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return rule >= FN_RULE_LINEAR_FIRST and rule <= FN_RULE_LINEAR_LAST

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == FN_RULE_SYSTEM_INPUT:
            return fn_system_input_rule(call, r)
        if rule >= FN_RULE_SIGNAL2_FIRST:
            return fn_signal2_rule(rule, call, r, arguments)
        return fn_linear_rule(rule, call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return fn_systems_holds(rule) or rule == FN_RULE_DESIGNS

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == FN_RULE_DESIGNS:
            fn_designs_outputs(call, outputs, dims)
        else:
            fn_systems_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == FN_RULE_DESIGNS:
            return fn_designs_state(call, s)
        return fn_systems_state(rule, call, s)


def rule_rows_signal(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the transforms', filters' and systems' rules to one question of the rule door (module note)."""
    if operation == RULE_OP_TAPE:
        if ask.name != "fft.fft":
            return False
        var words = fft_adjoint_words()
        for k in range(len(words)):  # small-loop(the nine numbers)
            made.value.numbers.append(Float64(words[k]))
        return True
    return rule_rows_of[SignalRules](operation, ask, made)
