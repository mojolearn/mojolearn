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
  signal/rules_forms.mojo          a filter's forms, partial fractions, grouped roots, a filter's state, pole placement (20411)
  signal/rules_lti.mojo            the systems' responses in frequency and time (20412) and their sampled form (20413)
  signal/rules_windows.mojo        the windows and the finite designs, in their parameters (20414)
  signal/rules_spectra.mojo        Lomb-Scargle, coherence, the multitaper family, covariances, envelopes, dual windows (20415)
  signal/rules_picks.mojo          peaks, order filters, running sums, change points, spline evaluation (20416)
  signal/rules_objects.mojo        the functions behind CZT, ZoomFFT and ShortTimeFFT (20417)
  x_fft/rules_grids.mojo           the frequencies and the Hankel transform's offset, in their settings (20418)
  x_fft/rules_fftpack.mojo         scipy.fftpack's transforms and operators (22520 .. 22523)
  signal/rules_system_input.mojo   the input of lsim, dlsim and system_output (20450)
  x_fft/fft_rule.mojo              the derivative of one pass of a Fourier transform: the numbers the first two's programs hold and
                                   the session's own transforms are handed (RULE_OP_TAPE)

WHICH UNIT COMPILES IT: `signal`, which holds mojolearn.fft.functions.v1, .fft.real.v1, .fftpack.v1, .signal.functions.v1, .signal.spectral.v1
and .signal.cross.v1; it answers for the functions of the unit `filters` too (mojolearn.signal.filters.v1, .samples.v1, .more.v1,
.extra.v1, .systems.v1; capi/split/front/autograd/rule_rows.mojo `_beside`). The single library calls it from autograd/rule_rows.mojo. A statement of any family that calls a
filter, a convolution or a transform has the rule through RULE_OP_INLINE.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_KEPT, FN_EXTENT_NONE, FN_EXTENT_PAIRS
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_TAPE, RULE_T_LINES, RULE_T_PAIRS, RULE_T_VALUES, RULE_T_WIDE
from autograd.rule_family import RuleFamily, rule_rows_of
from signal.rules_designs import (
    FN_RULE_DESIGNS, fn_designs_find, fn_designs_outputs, fn_designs_state, fn_designs_words,
)
from signal.rules_forms import fn_forms_find, fn_forms_outputs, fn_forms_state, fn_forms_words, FN_RULE_FORMS
from signal.rules_linear import (
    FN_RULE_LINEAR_FIRST, FN_RULE_LINEAR_LAST, fn_linear_find, fn_linear_rule, fn_linear_wide, fn_linear_words,
)
from signal.rules_lti import fn_lti_find, fn_lti_outputs, fn_lti_state, fn_lti_words, FN_RULE_RESPONSES, FN_RULE_SAMPLED
from signal.rules_objects import fn_objects_find, fn_objects_state, fn_objects_words, FN_RULE_OBJECTS
from signal.rules_picks import fn_picks_find, fn_picks_outputs, fn_picks_state, fn_picks_words, FN_RULE_PICKS
from signal.rules_signal2 import (
    FN_RULE_SIGNAL2_FIRST, FN_RULE_SIGNAL2_LAST, fn_signal2_find, fn_signal2_kept, fn_signal2_rule, fn_signal2_words,
)
from signal.rules_spectra import fn_spectra_find, fn_spectra_state, fn_spectra_words, FN_RULE_SPECTRA
from signal.rules_system_input import (
    FN_RULE_SYSTEM_INPUT, fn_system_input_find, fn_system_input_rule, fn_system_input_words,
)
from signal.rules_systems import (
    fn_systems_find, fn_systems_holds, fn_systems_outputs, fn_systems_state, fn_systems_traits, fn_systems_words, SYSTEMS_FIRST,
)
from signal.rules_windows import fn_windows_find, fn_windows_state, fn_windows_words, FN_RULE_WINDOWS
from x_fft.fft_rule import fft_adjoint_words
from x_fft.rules_fftpack import fn_pack_find, fn_pack_holds, fn_pack_rule, fn_pack_traits, fn_pack_words
from x_fft.rules_grids import FN_RULE_GRIDS, fn_grids_find, fn_grids_state, fn_grids_words


struct SignalRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name.startswith("fftpack."):  # lane w1288
            var packed = fn_pack_find(name)
            return packed if packed >= 0 else fn_grids_find(name)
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
            rule = fn_designs_find(name)  # lane w1246, and the six below
        if rule < 0:
            rule = fn_forms_find(name)
        if rule < 0:
            rule = fn_lti_find(name)
        if rule < 0:
            rule = fn_windows_find(name)
        if rule < 0:
            rule = fn_spectra_find(name)
        if rule < 0:
            rule = fn_picks_find(name)
        if rule < 0:
            rule = fn_objects_find(name)
        if rule < 0:
            rule = fn_grids_find(name)  # lane w1268
        return rule

    @staticmethod
    def holds(rule: Int) -> Bool:
        return ((rule >= FN_RULE_LINEAR_FIRST and rule <= FN_RULE_LINEAR_LAST)
                or (rule >= FN_RULE_SIGNAL2_FIRST and rule <= FN_RULE_SIGNAL2_LAST)
                or fn_systems_holds(rule) or (rule >= FN_RULE_DESIGNS and rule <= FN_RULE_OBJECTS) or rule == FN_RULE_SYSTEM_INPUT
                or rule == FN_RULE_GRIDS or fn_pack_holds(rule))

    @staticmethod
    def words(name: String) raises -> String:
        # (each name has words in one of the thirteen only)
        return (fn_linear_words(name) + fn_signal2_words(name) + fn_system_input_words(name) + fn_systems_words(name)
                + fn_designs_words(name) + fn_forms_words(name) + fn_lti_words(name) + fn_windows_words(name)
                + fn_spectra_words(name) + fn_picks_words(name) + fn_objects_words(name) + fn_grids_words(name)
                + fn_pack_words(name))

    @staticmethod
    def first_alone(name: String) raises -> Bool:
        # lane w1439 (audit w1430, T8): remez's rule differentiates the linear system at the points where the weighted
        # error is level (signal/rules_windows.mojo); those points move with the settings, which a first derivative
        # need not know and a second does
        return name == "signal.remez"

    @staticmethod
    def traits(rule: Int) -> Int:
        if rule == FN_RULE_RESPONSES:  # (its times and frequencies are lines, of one number too)
            return RULE_T_VALUES | RULE_T_PAIRS | RULE_T_LINES
        if rule >= FN_RULE_DESIGNS and rule <= FN_RULE_OBJECTS:  # (their settings may be tensors, their roots and samples pairs)
            return RULE_T_VALUES | RULE_T_PAIRS
        if rule == FN_RULE_GRIDS:  # (all it serves are settings)
            return RULE_T_VALUES
        if fn_pack_holds(rule):  # (the operators' numbers)
            return fn_pack_traits(rule)
        if fn_linear_wide(rule):  # lane w1471
            return RULE_T_WIDE
        return fn_systems_traits(rule)  # (0 for every other rule but the smoother's and the analog responses')

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        """The densities read the spectra their function kept (lane w1026; core/function_call.mojo FUNCTION_KEEPS_OUTPUT): welch,
        periodogram, spectrogram and csd. The designs' roots are real numbers or pairs."""
        if rule >= FN_RULE_DESIGNS and rule <= FN_RULE_OBJECTS:
            return FN_EXTENT_PAIRS
        var kept = rule >= FN_RULE_SIGNAL2_FIRST and rule <= FN_RULE_SIGNAL2_LAST and fn_signal2_kept(rule)
        return FN_EXTENT_KEPT if kept else FN_EXTENT_NONE

    @staticmethod
    def inlines(rule: Int) -> Bool:
        # (and what control's rules call: the arithmetic of systems, a system sampled)
        return ((rule >= FN_RULE_LINEAR_FIRST and rule <= FN_RULE_LINEAR_LAST) or fn_pack_holds(rule) or rule == SYSTEMS_FIRST
                or rule == FN_RULE_SAMPLED)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if fn_pack_holds(rule):
            return fn_pack_rule(rule, call, r)
        if rule == FN_RULE_SYSTEM_INPUT:
            return fn_system_input_rule(call, r)
        if rule >= FN_RULE_SIGNAL2_FIRST:
            return fn_signal2_rule(rule, call, r, arguments)
        return fn_linear_rule(rule, call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return fn_systems_holds(rule) or (rule >= FN_RULE_DESIGNS and rule <= FN_RULE_OBJECTS) or rule == FN_RULE_GRIDS

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == FN_RULE_DESIGNS:
            fn_designs_outputs(call, outputs, dims)
        elif rule == FN_RULE_FORMS:
            fn_forms_outputs(call, outputs, dims)
        elif rule == FN_RULE_RESPONSES or rule == FN_RULE_SAMPLED:
            fn_lti_outputs(call, outputs, dims)
        elif rule == FN_RULE_PICKS:
            fn_picks_outputs(call, outputs, dims)
        elif rule < FN_RULE_DESIGNS:
            fn_systems_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == FN_RULE_DESIGNS:
            return fn_designs_state(call, s)
        if rule == FN_RULE_FORMS:
            return fn_forms_state(call, s)
        if rule == FN_RULE_RESPONSES or rule == FN_RULE_SAMPLED:
            return fn_lti_state(call, s)
        if rule == FN_RULE_WINDOWS:
            return fn_windows_state(call, s)
        if rule == FN_RULE_SPECTRA:
            return fn_spectra_state(call, s)
        if rule == FN_RULE_PICKS:
            return fn_picks_state(call, s)
        if rule == FN_RULE_OBJECTS:
            return fn_objects_state(call, s)
        if rule == FN_RULE_GRIDS:
            return fn_grids_state(call, s)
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
