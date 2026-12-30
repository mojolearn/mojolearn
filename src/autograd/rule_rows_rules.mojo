# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE `rules` UNIT (lane w1110, 2026-12-30; AGENTS.md "Where a body lives"; docs/ARCHITECTURE.md;
autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_rules(operation, ask, made)`, the answers of every rule family
that has not yet moved to the unit of the operations it differentiates, as autograd/rule_family.mojo asks a family for them
(lane w1110b: this module's own table of finds, ladder and builds were that module's statements, written first). This file is
autograd/function_rules.mojo as lane w877 wrote it and the lanes after it filled it (`git mv`: its history is this file's).
Beside the functions' rules it answers what the session asked an estimator's families directly: a rule's parameters, a fit's
keys, what a state alone shows.
THE SESSION'S UNITS IMPORT NONE OF IT: they ask through autograd/function_rules.mojo, the door's caller. In the split
library this module is compiled into the unit `rules` alone (capi/split/unit_rules.mojo); in the single library
autograd/rule_rows.mojo imports it.

A FAMILY THAT MOVES OUT takes its lines with it: its import, its `find`, its step of the ladder, its lines of
RULE_CONSTANTS and its words go to `<family>/rule_rows_<name>.mojo`, one struct of `RuleFamily`; the unit's root answers
SPLIT_OP_RULE with it, capi/split/front/autograd/rule_rows.mojo `_holds_rules` names the unit, and autograd/rule_rows.mojo
(the single library) calls it before this module. ~/mojolearn-evidence/w1110/reach.tsv is the count of what is where.

WHAT FOLLOWS IS LANE w877's NOTE, of the rules themselves (docs/plans/SCIENTIFIC_COMPOSITION.md part (b), "backward meets
a function node"). A table keyed by the function's public path. A rule is the vector-Jacobian product
of the function written as a PROGRAM of the session's own operations, and it is carried by the mechanism that already
differentiates a user's operation: a custom operation (autograd/nn_cbw.mojo: a forward program, a backward program,
one tape node, CbwRules). So a function node adds no tape tag, no BackwardRules implementation and no branch to any
backward entry.

HOW A RECORDING SESSION USES IT (autograd/ops_api.mojo `_function_graph`). The function runs once, as in an inference
session (the single call). When one of its inputs requires a gradient and its output holds float values, the output is
passed through ONE custom operation whose forward program answers that output unchanged (and the inputs the rule
reads, saved) and whose backward program is:
  - the function's RULE, when the table has one for these arguments (`fn_rule_programs` answers True), or
  - ONE node that REFUSES in words naming the function (OPS_FUNCTION_OUTPUT with the words of
    autograd/function_node.mojo `fn_refusal_words`). The refusal a caller meets comes earlier: the session lists such a
    tensor and asks, before a backward writes any gradient, whether the loss depends on it through a differentiable
    input (autograd/ops_api.mojo `_function_refuse`), so it is raised exactly when a backward would have needed the
    missing derivative, and never for a function whose result is used as a constant or not used at all.

THE RULES (each bound once per node and input shapes; float32, the session's width; the same operations on every
vendor and the host column, so the same bits):
  the metrics, the distances and the pairwise kernels       autograd/function_rules_metrics.mojo (lane w918)
  the maps (interpolate, ndimage, integrate over samples,   autograd/function_rules_maps.mojo (lane w919)
  astro, utils.extmath)
  what the library differentiates under another name        autograd/function_rules_served.mojo (audit w1097a)
  (a layer's _backward, the Greeks, rosen_der, ...)
  fits, tables, simulated paths, ..                         autograd/function_rules_stated.mojo (lane w1106): each rule is the
                                                            function's own formula, differentiated by function_rule_state.mojo
  the fitted maps of an ESTIMATOR ("PCA.transform")         autograd/member_rules.mojo (lane w887): the gradient in X
                                                            of a method on a fitted state, a line a method
  MOVED OUT, each answered by the rows of its own family's units (lanes w1110, w1110b): linear algebra
  (decomposition/rule_rows_linalg.mojo), the special functions (signal/rule_rows_special.mojo), spatial's points
  (spatial/rule_rows_spatial.mojo), the rotations (astro/rule_rows_rotations.mojo), fft and signal
  (signal/rule_rows_signal.mojo), images and ndimage's windows (image/rule_rows_image.mojo), pde (pde/rule_rows_pde.mojo),
  the distributions (metricsfn/rule_rows_laws.mojo), the statistics (metricsfn/rule_rows_samples.mojo), sparse.linalg
  (spectral/rule_rows_sparse.mojo), sparse's constructions (formats/rule_rows_sparse_make.mojo), graphs
  (decomposition/rule_rows_graphs.mojo), utils.sparsefuncs (x_prep/rule_rows_utils.mojo), sums of shards
  (training/rule_rows_shards.mojo), optimize (optimize/rule_rows_optimize.mojo), the initial value problems
  (optimize/rule_rows_ivp.mojo), the isotonic fit (x_linear/rule_rows_linear.mojo)
They are written with autograd/function_rule_kit.mojo: they answer any visible output of their function, only the gradients
that are needed, and a GUARD where the derivative exists under a condition on the numbers. A rule that serves only some
arguments, or only the function's first output, answers False for the others: `needs` says which inputs require a gradient,
`output` which output this is.

CARE: a `find` is a few string compares and one pass over a table's text, once per function node per session; a rule is
written once per node and set of input shapes (the session keeps the bound operation). Nothing here runs per call or per
element. State: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_constants_of
from autograd.function_rule_parts import VALUES_FIRST, VALUES_LAST  # lane w1106g
from autograd.rule_door import (
    RuleAsk, RuleMade, RULE_OP_WORDS, RULE_OP_MEMBER, RULE_OP_FIT_KEYS, RULE_OP_STATE, RULE_T_VALUES, RULE_T_MOVES,
    RULE_STATE_KERNEL, RULE_STATE_KERNEL_LIST, RULE_STATE_KERNEL_HELD, RULE_STATE_THETA, RULE_WORDS_NET_MOVED,
)
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.member_rules import fn_member_params, member_rule_words
from autograd.member_rules_nets import member_net_mark, member_net_admits, member_net_moves, member_net_moved
from autograd.rules_implicit_fit import implicit_fit_params
# the words the session writes by the door's names and these families read by their own: asserted equal in
# `rule_rows_rules`, at compile time
from autograd.rule_door import (
    RULE_NET_NEEDS, RULE_NET_REPLACES, RULE_NET_AFTER, RULE_NET_MOVES, RULE_FIT_OTHER, RULE_FIT_X, RULE_FIT_XY,
    RULE_FIT_XL, RULE_FIT_XYW, RULE_FIT_XLW, RULE_FIT_Y, RULE_FIT_SETTINGS,
)
from autograd.member_rules_nets import MEMBER_NET_NEEDS, MEMBER_NET_REPLACES, MEMBER_NET_AFTER, MEMBER_NET_MOVES
from autograd.member_rules_fit import MEMBER_FIT_OTHER, MEMBER_FIT_X, MEMBER_FIT_XY, MEMBER_FIT_SETTINGS
from autograd.rules_implicit_fit import MEMBER_FIT_XL, MEMBER_FIT_XYW, MEMBER_FIT_XLW
from autograd.member_rules_series import MEMBER_FIT_Y
from autograd.member_kernel_text import member_theta_text, member_kernel_text, member_kernel_list_text
from autograd.member_kernel_held import member_kernel_held
# lane w918: the metrics and the distances (8886 .. 8899)
from autograd.function_rules_metrics import FN_RULE_METRICS_FIRST, fn_metrics_find, fn_metrics_rule, fn_metrics_words
# audit w1097a: the derivatives the library has under another name (8960 .. 8966)
from autograd.function_rules_served import FN_RULE_SERVED_FIRST, fn_served_find, fn_served_rule, fn_served_words
# lane w919: the maps (8970 .. 8988)
from autograd.function_rules_maps import FN_RULE_MAPS_FIRST, fn_maps_find, fn_maps_rule, fn_maps_words
# lane w887: an estimator's methods on a fitted state
from autograd.member_rules import FN_RULE_MEMBER_FIRST, FN_RULE_MEMBER_LAST, fn_member_find, fn_member_rule
# lane w1106: the functions whose rule is their own formula, differentiated step by step (20000 .. 29999)
from autograd.function_rules_stated import FN_RULE_STATED_FIRST, FN_RULE_STATED_LAST, fn_stated_find, fn_stated_rule

# (a family that moved keeps its numbers, and this module is never asked for one: autograd/rule_rows.mojo asks the family's
# rows first, and the split form asks the unit that answered FIND)

#: THE ARGUMENTS AN ANSWER DOES NOT DEPEND ON (lane w906), a line a function ("path#k" for its output k): the gradient of
#: each is 0 and its rule gives none. Any other argument a rule gives no gradient for is refused by name
#: (autograd/function_rule_kit.mojo `rule_built`). Asked only where the rule gave none, so a line also holds for a function
#: whose answer is constant in SOME cases, its rule giving a gradient in every other (lane w906a: these were refused): a
#: constant or a white kernel, alone, inside another or as a process', and "@fit", the rows a scaler was fitted on that
#: neither centres nor divides. (A family that moved has its own lines in its rows: linalg, the statistics, sparse.linalg,
#: optimize)
comptime RULE_CONSTANTS: StaticString = """
ConstantKernel.__call__,WhiteKernel.__call__,Sum.__call__,Product.__call__,Exponentiation.__call__,CompoundKernel.__call__|X,Y
GaussianProcessRegressor.predict|X
StandardScaler.transform|@fit
training.linear_backward|input
training.linear_backward#1,training.rms_norm_backward#1|weight
layer_norm_backward|bias
layer_norm_backward#1|weight,bias
layer_norm_backward#2|input,weight,bias
neuralops.gcn_conv_backward,neuralops.sage_conv_backward,neuralops.spectral_conv1d_backward,neuralops.spectral_conv2d_backward|x
neuralops.gcn_conv_backward#1,neuralops.spectral_conv1d_backward#1,neuralops.spectral_conv2d_backward#1|weight
neuralops.sage_conv_backward#1,neuralops.sage_conv_backward#3|lin_l_weight,lin_r_weight
neuralops.gcn_conv_backward#2,neuralops.sage_conv_backward#2|x,weight,edge_weight,lin_l_weight,lin_r_weight
"""


struct RemainingRules(RuleFamily):
    """The families that have not moved, as one (module note)."""
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = fn_metrics_find(name)
        if rule < 0:
            rule = fn_member_find(name)
        if rule < 0:
            rule = fn_maps_find(name)
        if rule < 0:
            rule = fn_served_find(name)
        if rule < 0:
            rule = fn_stated_find(name)
        return rule

    @staticmethod
    def holds(rule: Int) -> Bool:
        return ((rule >= FN_RULE_METRICS_FIRST and rule <= FN_RULE_MEMBER_LAST)
                or (rule >= FN_RULE_STATED_FIRST and rule <= FN_RULE_STATED_LAST))

    @staticmethod
    def words(name: String) raises -> String:
        var text = String("")
        if name.startswith("metrics.") or name.startswith("spatial."):
            text = fn_metrics_words(name)
        return text + fn_maps_words(name) + fn_served_words(name) + member_rule_words(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        # a rule that reads a tensor given for a VALUE of its function ({"@value": i}: the S, r or sigma of a simulated price)
        # as an array of its own under the value's name (lane w1106g): a gradient in a setting. Its statement asks for the
        # array first (`RuleStatement.arg`) and for the number only where none was given, so nothing of one call's number
        # stays in a binding
        return RULE_T_VALUES if rule >= VALUES_FIRST and rule <= VALUES_LAST else 0

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        return rule_constants_of(RULE_CONSTANTS, call)

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return rule >= FN_RULE_MAPS_FIRST and rule < FN_RULE_MEMBER_FIRST  # (a statement may call the maps')

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        # THE LADDER (lane w927, the join): one test a family, from the largest first number down, so each range ends where
        # the one above it begins and no two tests can take one number: the formulas 20000 .. 29999, members 9000 .. 9999,
        # maps 8970 .. 8988, served 8960 .. 8966, metrics 8886 .. 8899. The numbers between are those of the families that
        # moved. A `find` answers numbers of its own range only
        if rule >= FN_RULE_STATED_FIRST:
            return fn_stated_rule(rule, call, r)
        if rule >= FN_RULE_MEMBER_FIRST:
            return fn_member_rule(rule, call, r)
        if rule >= FN_RULE_MAPS_FIRST:
            return fn_maps_rule(rule, call, r)
        if rule >= FN_RULE_SERVED_FIRST:
            return fn_served_rule(rule, call, r)
        return fn_metrics_rule(rule, call, r)


def rule_rows_rules(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the `rules` unit to one question of the rule door (autograd/rule_door.mojo THE OPERATIONS). True: the
    question was this module's to answer (a FIND that found, a BUILD of a number it holds, an estimator's questions), so
    that autograd/rule_rows.mojo and the split form stop asking; RULE_OP_WORDS appends and answers False, every unit's
    words being joined. Each operation as often as the door's note says; nothing per element."""
    comptime assert MEMBER_NET_NEEDS == RULE_NET_NEEDS, "autograd/rule_door.mojo RULE_NET_NEEDS is the layers' word"
    comptime assert MEMBER_NET_REPLACES == RULE_NET_REPLACES, "autograd/rule_door.mojo RULE_NET_REPLACES is the layers' word"
    comptime assert MEMBER_NET_AFTER == RULE_NET_AFTER, "autograd/rule_door.mojo RULE_NET_AFTER is the layers' word"
    comptime assert MEMBER_NET_MOVES == RULE_NET_MOVES, "autograd/rule_door.mojo RULE_NET_MOVES is the layers' word"
    comptime assert MEMBER_FIT_OTHER == RULE_FIT_OTHER, "autograd/rule_door.mojo RULE_FIT_OTHER is the fits' word"
    comptime assert MEMBER_FIT_X == RULE_FIT_X, "autograd/rule_door.mojo RULE_FIT_X is the fits' word"
    comptime assert MEMBER_FIT_XY == RULE_FIT_XY, "autograd/rule_door.mojo RULE_FIT_XY is the fits' word"
    comptime assert MEMBER_FIT_XL == RULE_FIT_XL, "autograd/rule_door.mojo RULE_FIT_XL is the fits' word"
    comptime assert MEMBER_FIT_XYW == RULE_FIT_XYW, "autograd/rule_door.mojo RULE_FIT_XYW is the fits' word"
    comptime assert MEMBER_FIT_XLW == RULE_FIT_XLW, "autograd/rule_door.mojo RULE_FIT_XLW is the fits' word"
    comptime assert MEMBER_FIT_Y == RULE_FIT_Y, "autograd/rule_door.mojo RULE_FIT_Y is the forecasts' word"
    comptime assert MEMBER_FIT_SETTINGS == RULE_FIT_SETTINGS, "autograd/rule_door.mojo RULE_FIT_SETTINGS is the fits' word"
    if operation == RULE_OP_WORDS and ask.name == RULE_WORDS_NET_MOVED:
        made.text += member_net_moved()
        return False
    if operation == RULE_OP_MEMBER:
        # (`ask.table` 1: a saved layer, of which the session asks whether a forward moves what it holds too: lane w941)
        if ask.table == 1 and member_net_moves(ask.name):
            made.traits |= RULE_T_MOVES
        made.ruled = member_net_admits(ask.name, ask.keys, ask.values)
        made.names = fn_member_params(ask.rule if made.ruled else -1, ask.keys, ask.values)
        made.number = member_net_mark(ask.name, ask.array_keys)
        return True
    if operation == RULE_OP_FIT_KEYS:
        made.names = implicit_fit_params(ask.name)
        return True
    if operation == RULE_OP_STATE:
        if ask.table == RULE_STATE_KERNEL:
            made.text = member_kernel_text(ask.state, ask.text)
        elif ask.table == RULE_STATE_KERNEL_LIST:
            var numbers = -1  # (every number is written: autograd/member_kernel_text.mojo `_object_text`)
            made.text = member_kernel_list_text(ask.state, ask.text, numbers)
        elif ask.table == RULE_STATE_KERNEL_HELD:
            made.value = member_kernel_held(ask.state)
        elif ask.table == RULE_STATE_THETA:
            made.text = member_theta_text(ask.state)
        return True
    # (a solver's extent, conditions and errors, and a matrix equation's: their families' rows, which answered FIND)
    return rule_rows_of[RemainingRules](operation, ask, made)
