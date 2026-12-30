# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE `rules` UNIT (lane w1110, 2026-12-30; AGENTS.md "Where a body lives"; docs/ARCHITECTURE.md;
autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_rules(operation, ask, made)`, the answers of every rule family
that has not yet moved to the unit of the operations it differentiates. This file is autograd/function_rules.mojo as lane
w877 wrote it and the lanes after it filled it (`git mv`: its history is this file's), behind the door: the table of
finds, the ladder of builds, the arguments an answer does not depend on, and, moved here from the session
(autograd/ops_api.mojo), what the session asked the families directly: a solver's extent and conditions, a determinant's
form, a matrix equation's warning, the words of a refusal, an estimator's rule parameters, what a state alone shows.
THE SESSION'S UNITS IMPORT NONE OF IT: they ask through autograd/function_rules.mojo, the door's caller. In the split
library this module is compiled into the unit `rules` alone (capi/split/unit_rules.mojo); in the single library
autograd/rule_rows.mojo imports it.

A FAMILY THAT MOVES OUT takes its lines with it: its import, its `find`, its step of the ladder, its lines of
RULE_CONSTANTS and its words go to `<family>/rule_rows_<unit>.mojo`, written the same way; the unit's root answers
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
  special.logsumexp(a, axis, keepdims), softmax and         autograd/row_adjoint.mojo: the kernels of the session's own
  log_softmax                                               operations' backward; logsumexp's `b` and return_sign have
                                                            no rule
  the elementwise functions of special                      autograd/function_rules_special.mojo, a row a function
  logpdf, pdf, cdf, logcdf, sf and logsf of the             autograd/function_rules_laws.mojo, one rule and a row a law
  continuous distributions of stats
  their ppf, isf, mean, var, std and entropy                autograd/function_rules_quantiles.mojo (lane w915)
The last three are read by autograd/function_rules_expr.mojo, with arrays of any shapes that broadcast.
  linear algebra by adjoints                                autograd/function_rules_linalg.mojo
  products, triangular, LU, QR, banded, Toeplitz and        autograd/function_rules_linalg2.mojo (lane w916)
  circulant systems, matrix functions and equations
  the Fourier family and the linear filters                 autograd/function_rules_linear.mojo
  the other signal functions (zero phase, 2-D, resampling,  autograd/function_rules_signal2.mojo (lane w917)
  short-time, densities, chirp, smoothing, wavelets)
  the summary statistics                                    autograd/function_rules_stats.mojo
  the solvers over a saved program (root, minimize,          autograd/function_rules_solvers.mojo (lane w883), which
  least_squares, curve_fit, solve_ivp)                      derives them: the implicit function theorem at the
                                                            solution, the sensitivity of the solver's own steps
  the metrics, the distances and the pairwise kernels       autograd/function_rules_metrics.mojo (lane w918)
  the maps (interpolate, ndimage, integrate over samples,   autograd/function_rules_maps.mojo (lane w919)
  astro, utils.extmath, special.zetac and voigt_profile)
  what the library differentiates under another name          autograd/function_rules_served.mojo (audit w1097a)
  (a layer's _backward, the Greeks, rosen_der, ...)
  the linear steppers of pde, and lsim and dlsim            autograd/rules_linear_steps.mojo (audit w1100b)
  statistics, tests, likelihoods, fits, laws of vectors     autograd/function_rules_stated.mojo (lane w1106): each rule is the
  and matrices, discrete laws' cdf and summaries            function's own formula, differentiated by function_rule_state.mojo
  the fitted maps of an ESTIMATOR ("PCA.transform")         autograd/member_rules.mojo (lane w887): the gradient in X
                                                            of a method on a fitted state, a line a method
These (lanes w882, w883, w887) are written with autograd/function_rule_kit.mojo: they answer any visible output of their
function, only the gradients that are needed, and a GUARD where the derivative exists under a condition on the numbers.
A FAMILY LANE ADDS A RULE by adding its path to `fn_rule_find` and its programs to `_build` (lane w877's
`fn_rule_programs`, whose name the session's side keeps: autograd/function_rules.mojo), each a call into
a module of its own; nothing else changes (the conversion list of SCIENTIFIC_COMPOSITION.md part (d), group C3). A
rule that serves only some arguments, or only the function's first output, answers False for the others: `needs` says
which inputs require a gradient, `output` which output this is.

CARE: `fn_rule_find` is a few string compares and one pass over a table's text, once per function node per session;
`fn_rule_programs` runs once per node and set of input shapes (the session keeps the bound operation). Nothing here
runs per call or per element. State: none."""
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE
from core.member_dtypes import MEMBER_C64, MEMBER_C128
from core.native_json_value import JsonDoc, json_count, json_member, json_number_int, json_parse
from autograd.program import OpsProgram
from autograd.rankn import ShapeN
from autograd.function_args import FN_VALUE_MARK, fn_value_marker
from autograd.function_node_words import FnGuard
from autograd.function_node_words import FN_EXTENT_NONE, FN_EXTENT_DET, FN_EXTENT_KEPT, FN_EXTENT_PAIRS  # lane w1026
from autograd.function_rules_build import rule_input as _input, rule_output as _output
from autograd.function_rules_expr import (
    fn_special_rule, fn_special_programs, fn_row_programs, fn_law_rule, fn_law_programs, rule_cut, rule_row,
    fn_rule_words,
)
# lane w1110: the door this module answers behind, and what the session asked the families directly before it
from autograd.rule_door import (
    RuleAsk, RuleMade, RULE_OP_FIND, RULE_OP_BUILD, RULE_OP_INLINE, RULE_OP_EXTENT, RULE_OP_UNMET, RULE_OP_FAILED,
    RULE_OP_WORDS, RULE_OP_MEMBER, RULE_OP_FIT_KEYS, RULE_OP_STATE, RULE_OP_ROW, RULE_T_PAIRS, RULE_T_PARTS,
    RULE_T_VALUES, RULE_T_SOLVER, RULE_T_WARNED, RULE_T_MOVES, RULE_STATE_KERNEL, RULE_STATE_KERNEL_LIST,
    RULE_STATE_KERNEL_HELD, RULE_STATE_THETA, RULE_TABLE_SPECIAL, RULE_TABLE_SPECIAL_GUARDS, RULE_TABLE_LAW,
    RULE_TABLE_MASS, RULE_WORDS_NET_MOVED,
)
from autograd.rule_door import rule_record_names, rule_record_outs, rule_record_numbers, rule_record_notices
from autograd.function_rules_special import SPECIAL_RULES, SPECIAL_GUARDS
from autograd.function_rules_laws import LAW_RULES, MASS_RULES
from autograd.function_rules_solvers import (
    FN_RULE_SOLVERS_LAST, fn_solver_unmet, fn_solver_failed, fn_solver_extent, fn_solver_words,
)
from autograd.function_rules_linalg import fn_det_extent, fn_linalg_words
from autograd.function_rules_linalg2 import fn_linalg2_unmet, fn_linalg2_words
from autograd.function_rules_linear import fn_linear_words
from autograd.function_rules_metrics import fn_metrics_words
from autograd.function_rules_signal2 import fn_signal2_words
from autograd.function_rules_quantiles import fn_quantile_words
from autograd.function_rules_maps import fn_maps_words
from autograd.function_rules_served import fn_served_words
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
from autograd.row_adjoint import ROW_ADJOINT_LOGSUMEXP
# lane w882: the rules of linear algebra, the linear transforms and the summary statistics
from autograd.nn_cbw import _split_nodes
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rules_linalg import FN_RULE_LINALG_FIRST, FN_RULE_DET, fn_linalg_find, fn_linalg_rule
# lane w916: the other linear algebra functions (8900 .. 8929)
from autograd.function_rules_linalg2 import FN_RULE_LINALG2_FIRST, fn_linalg2_find, fn_linalg2_rule, fn_linalg2_pairs
from autograd.function_rules_linear import FN_RULE_LINEAR_FIRST, fn_linear_find, fn_linear_rule
from autograd.function_rules_stats import FN_RULE_STATS_FIRST, fn_stats_find, fn_stats_rule
# lane w883: the solvers' rules (the numbers after the statistics')
from autograd.function_rules_solvers import FN_RULE_SOLVERS, FN_RULE_SOLVE_IVP, fn_solver_rule_find, fn_solver_rule
# lane w918: the metrics and the distances (8886 .. 8899, the numbers after the solvers')
from autograd.function_rules_metrics import FN_RULE_METRICS_FIRST, fn_metrics_find, fn_metrics_rule
# lane w917: the other signal functions (8930 .. 8949)
from autograd.function_rules_signal2 import FN_RULE_SIGNAL2_FIRST, fn_signal2_find, fn_signal2_rule, fn_signal2_kept
# lane w887: an estimator's methods on a fitted state (the numbers after the solvers')
from autograd.member_rules import FN_RULE_MEMBER_FIRST, FN_RULE_MEMBER_LAST, fn_member_find, fn_member_rule
# lane w919: the maps (8968 .. 8989)
from autograd.function_rules_maps import FN_RULE_MAPS_FIRST, fn_maps_find, fn_maps_rule
# audit w1097a: the derivatives the library has under another name (8960 .. 8966)
from autograd.function_rules_served import FN_RULE_SERVED_FIRST, fn_served_find, fn_served_rule
# lane w915: the continuous distributions' quantiles and summaries (8950 .. 8959)
from autograd.function_rules_quantiles import (
    FN_RULE_QUANTILES, FN_RULE_QUANTILES_LAST, fn_quantile_find, fn_quantile_programs,
)
# lane w1100: the implicit steps of solve_ivp (autograd/rules_implicit_ivp.mojo), which hands every other solver rule on
from autograd.rules_implicit_ivp import fn_implicit_solver_rule
# audit w1100b: the linear time-steppers of pde and the linear systems of signal (8967)
from autograd.rules_linear_steps import FN_RULE_STEPS, fn_steps_find, fn_steps_rule

# lane w1106: the functions whose rule is their own formula, differentiated step by step (20000 .. 29999)
from autograd.function_rules_stated import FN_RULE_STATED_FIRST, FN_RULE_STATED_LAST, fn_stated_find, fn_stated_rule
# lane w1106e: the rules that read a sparse argument by its parts (21600 .. 21749)
from autograd.function_node_words import FN_EXTENT_PARTS
from autograd.function_rule_parts import SPARSE_FIRST, SPARSE_LAST, VALUES_FIRST, VALUES_LAST

comptime FN_RULE_NONE = -1
comptime FN_RULE_LOGSUMEXP = 0
#: the special functions' rows from here, the distributions' from FN_RULE_LAW (lane w881)
comptime FN_RULE_SPECIAL = 1000000
comptime FN_RULE_LAW = 2000000

#: THE ARGUMENTS AN ANSWER DOES NOT DEPEND ON (lane w906), a line a function ("path#k" for its output k): the gradient of
#: each is 0 and its rule gives none. Any other argument a rule gives no gradient for is refused by name (`_built`). A
#: converged solve does not depend on where it started, on its scaling or on its starting matrices
#: (autograd/function_rules_solvers.mojo); the singular values lstsq answers are those of `a`. Asked only where the rule gave
#: none, so a line also holds for a function whose answer is constant in SOME cases, its rule giving a gradient in every
#: other (lane w906a: these were refused): the sign of a determinant, a central moment of order 1 (and of order 0), a
#: constant or a white kernel, alone, inside another or as a process', and "@fit", the rows a scaler was fitted on that
#: neither centres nor divides
comptime RULE_CONSTANTS: StaticString = """
optimize.root|x0,diag
optimize.minimize|x0,hess_inv0,hess_init_matrix,direc,initial_simplex,scale,offset
optimize.least_squares|x0
optimize.curve_fit|p0
linalg.lstsq#3|b
linalg.slogdet|a
linalg.expm_frechet|E
optimize.linprog|c
sparse.linalg.cg,sparse.linalg.bicgstab,sparse.linalg.gmres,sparse.linalg.minres,sparse.linalg.bicg,sparse.linalg.cgs,sparse.linalg.tfqmr,sparse.linalg.qmr,sparse.linalg.lgmres,sparse.linalg.gcrotmk|x0,M,M.data,M1,M1.data,M2,M2.data
sparse.linalg.lsqr,sparse.linalg.lsmr|x0
sparse.linalg.eigsh,sparse.linalg.eigs,sparse.linalg.svds,sparse.linalg.eigsh#1,sparse.linalg.eigs#1,sparse.linalg.svds#1,sparse.linalg.svds#2|v0,Minv,Minv.data,OPinv,OPinv.data
sparse.linalg.lobpcg,sparse.linalg.lobpcg#1|X,M,M.data
stats.moment|a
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


def fn_rule_find(name: String) raises -> Int:
    """The rule of function `name`, FN_RULE_NONE when the table has none. Once per function node per session."""
    if name == "special.logsumexp":
        return FN_RULE_LOGSUMEXP
    if name.startswith("special."):
        var row = fn_special_rule(name)
        if row >= 0:
            return FN_RULE_SPECIAL + row
    if name.startswith("stats."):
        var row = fn_law_rule(name)
        if row >= 0:
            return FN_RULE_LAW + row
    return _built_find(name)  # lane w882: the rules written with autograd/function_rule_kit.mojo


def fn_rule_kept(rule: Int) -> Bool:
    """Whether `rule` reads its function's KEPT OUTPUT (lane w1026; core/function_call.mojo FUNCTION_KEEPS_OUTPUT): an array
    the function makes on its way to its answer and answers only to a recording call, which the rule reads in place of
    making it again. Today the spectra of the segments of welch, periodogram, spectrogram and csd
    (autograd/function_rules_signal2.mojo). One range compare; asked once per function node per session and once per
    binding. Such a function has the slot (its schema's "kept_output"): a node of one without it is refused by its own call
    ("got an unexpected keyword argument '@kept'"), never served by a second transform."""
    if rule == FN_RULE_SOLVE_IVP:
        # lane w1100 (audit w1100a): the steps of a 'Radau' solve, whose stages its rule reads off their interpolants
        # (autograd/rules_implicit_ivp.mojo); the function keeps them for that method alone (optimize/ivp_fn_entry.mojo)
        return True
    return rule >= FN_RULE_SIGNAL2_FIRST and rule < FN_RULE_QUANTILES and fn_signal2_kept(rule)


def fn_rule_pairs(rule: Int) -> Bool:
    """Whether `rule` serves COMPLEX arrays (lane w1026; autograd/function_rule_kit.mojo `RuleCall.in_complex` and the
    steps on pairs): today linalg.expm and linalg.solve_sylvester (autograd/function_rules_linalg2.mojo). The session asks
    which inputs hold pairs of such a node alone (one range compare for every other rule), and a node whose argument is
    marked "@complex" has a rule only where this holds."""
    return rule >= FN_RULE_LINALG2_FIRST and rule < FN_RULE_SIGNAL2_FIRST and fn_linalg2_pairs(rule)


def fn_rule_parts(rule: Int) -> Bool:
    """Whether `rule` reads a SPARSE ARGUMENT, by its parts (lane w1106e; autograd/function_rules_sparse.mojo): argument A reaches it
    as the arrays "A.data" (the values a gradient is taken in), "A.indices" and "A.indptr" (or "A.col" and "A.row"), and the
    layouts and shapes of them all as the named numbers SPARSE_NUMBERS. Every other rule has none for a node with a sparse
    argument. One range compare; once per function node per session."""
    return rule >= SPARSE_FIRST and rule <= SPARSE_LAST


def fn_rule_values(rule: Int) -> Bool:
    """Whether `rule` reads a tensor given for a VALUE of its function ({"@value": i}: the S, r or sigma of a simulated price) as an
    array of its own under the value's name (lane w1106g): a gradient in a setting. Its statement asks for the array first
    (`RuleStatement.arg`) and for the number only where none was given, so nothing of one call's number stays in a binding. A few
    range compares; asked for a node with such a tensor alone."""
    return rule >= VALUES_FIRST and rule <= VALUES_LAST


def fn_rule_extent(rule: Int) -> Int:
    """What the binding of `rule` depends on beside its shapes (lane w1026; autograd/function_node.mojo FN_EXTENT_*;
    autograd/ops_api.mojo `_function_extent` reads it at a call). A solver's extent is asked by its own range. Once per
    function node per session."""
    if rule == FN_RULE_DET:
        return FN_EXTENT_DET
    if fn_rule_kept(rule):
        return FN_EXTENT_KEPT
    if fn_rule_pairs(rule):
        return FN_EXTENT_PAIRS
    if fn_rule_parts(rule):
        return FN_EXTENT_PARTS
    return FN_EXTENT_NONE


def _value_of(keys: List[String], name: String) -> Int:
    for k in range(len(keys)):  # small-loop(the node's named values)
        if keys[k] == name:
            return k
    return -1


def _opened(ask: RuleAsk, mut forward: OpsProgram):
    """The forward program every rule starts from: the node's inputs in order, then the function's output, which it
    answers (autograd/function_rules.mojo `fn_rule_programs` writes the same for the refusal)."""
    forward = OpsProgram()
    var n = len(ask.in_shapes)
    for i in range(n):  # small-loop(the node's inputs)
        _input(forward, ask.in_shapes[i], ask.in_ids[i])
    _input(forward, ask.out_shape, False)
    _output(forward, n, ask.out_shape)


def _build(ask: RuleAsk, mut made: RuleMade) raises:
    """RULE_OP_BUILD: the custom operation that carries the gradient of one function node (module note): its forward
    program over (the node's inputs in order, then the function's output), its backward program and the forward outputs it
    saves, into `made`, with `made.ruled`. `ask.arguments` (lane w883): the node's arguments as their JSON text, for a rule
    that asks the library about the same saved program again; `ask.extent` (lane w883): an extent of the call that no shape
    here holds and the rule's program is built from (autograd/function_rules_solvers.mojo `fn_solver_extent`: solve_ivp's
    own step count; 0 for every other rule); `ask.needs`: which inputs require a gradient; `ask.output`: which visible
    output of the function this one is; `ask.out_dtype`: its dtype word (a complex answer is a tensor with a last axis of
    2); `made.guard`: the rule's condition on the numbers (lane w882: autograd/function_rule_kit.mojo, THE GUARD), left
    empty by a rule without one. `made.ruled` False: no rule for these arguments (the session then writes the refusal:
    autograd/function_rules.mojo `fn_rule_programs`), and `made.guard.text` says why where the rule itself does (lane w906:
    an argument it gives no gradient for). Once per node and set of shapes. (The statements of lane w877's
    `fn_rule_programs`, which stood here; the refusal's program went with the session's side.)"""
    var rule = ask.rule
    var n = len(ask.in_shapes)
    # (the four are locals, handed to `made` whole at the end: one mutable borrow of `made` at a time)
    var forward = OpsProgram()
    var backward = OpsProgram()
    var saved = List[Int]()
    var guard = FnGuard()
    _opened(ask, forward)
    var ruled = False
    if rule == FN_RULE_LOGSUMEXP:
        if ask.output == 0 and ask.out_dtype != MEMBER_C64 and ask.out_dtype != MEMBER_C128:
            ruled = _logsumexp(ask.keys, ask.values, ask.array_keys, ask.in_shapes, ask.in_ids, ask.out_shape,
                               forward, backward, saved)
    elif rule >= FN_RULE_LAW:
        ruled = fn_law_programs(ask.name, ask.keys, ask.values, ask.array_keys, ask.array_inputs, ask.in_shapes,
                                ask.in_ids, ask.needs, ask.out_shape, forward, backward, saved)
    elif rule >= FN_RULE_SPECIAL:
        # lane w893: the rule's guard, where a finite value has no derivative (function_rules_special.mojo SPECIAL_GUARDS)
        var condition = OpsProgram()
        var words = String("")
        ruled = fn_special_programs(ask.name, ask.keys, ask.values, ask.array_keys, ask.array_inputs, ask.in_shapes,
                                    ask.in_ids, ask.needs, ask.output, ask.out_dtype, ask.out_shape, forward,
                                    backward, saved, condition, words)
        if ruled and words.byte_length() > 0:
            guard = FnGuard()
            guard.text = words^
            swap(guard.program, condition)
            _split_nodes(guard.program, guard.ints, guard.fs)
    elif ((rule >= FN_RULE_LINALG_FIRST and rule <= FN_RULE_MEMBER_LAST)  # lanes w882, w883, w887
          or (rule >= FN_RULE_STATED_FIRST and rule <= FN_RULE_STATED_LAST)):  # lane w1106
        var complex = ask.out_dtype == MEMBER_C64 or ask.out_dtype == MEMBER_C128
        var call = RuleCall(ask.name, ask.keys, ask.values, ask.array_keys, ask.array_inputs, ask.in_shapes, ask.in_ids,
                            ask.out_shape, ask.output, complex)
        call.door = ask.door  # lane w1110: a statement of this rule asks for another family's rule through it
        call.arguments = ask.arguments.copy()  # lane w937: once per binding
        call.kept = ask.extent != 0 and fn_rule_kept(rule)  # lane w1026 (`extent`: 1 where the call kept its kept output)
        if ask.extent != 0 and fn_rule_pairs(rule):
            # lane w1026 (`extent`: bit i for an input that holds complex numbers as pairs; `RuleCall.in_complex`)
            for i in range(min(n, 62)):  # small-loop(the node's inputs)
                call.in_complex[i] = ((ask.extent >> i) & 1) != 0
        ruled = _built(rule, call, ask.needs, ask.arguments, ask.extent, forward, backward, saved, guard)
    made.forward = forward^
    made.backward = backward^
    made.saved = saved^
    made.guard = guard^
    made.ruled = ruled


def _inline(ask: RuleAsk, mut made: RuleMade) raises:
    """RULE_OP_INLINE: the rule of a function that a STATEMENT of another rule calls (autograd/function_rule_state.mojo
    `_pull_call`, whose statements these are, moved here whole by lane w1110 so that the deriver imports no family): the
    rule's three programs and, in `made.guard`, its own condition as a program and its words (not split: the deriver writes
    it into the statement's guard). The families a statement may call are the ones it could before: the quantiles' and the
    laws' for a function of stats, linear algebra's for one of linalg, else the filters', convolutions' and transforms',
    then the maps'. `ask.tail`: the device the statement's own calls carry. `made.ruled` False: no rule in what moves;
    `made.text` then names the array a rule gave no gradient (" in 'a'"), where that is why. Once per call of a statement
    per binding."""
    var call = RuleCall(ask.name, ask.keys, ask.values, ask.array_keys, ask.array_inputs, ask.in_shapes, ask.in_ids,
                        ask.out_shape, ask.output, False)
    call.door = ask.door
    # (locals, handed to `made` whole at the end: one mutable borrow of `made` at a time)
    var forward = OpsProgram()
    var backward = OpsProgram()
    var saved = List[Int]()
    var condition = OpsProgram()
    var condition_words = String("")
    var ruled = False
    if ask.name.startswith("stats."):
        _opened(ask, forward)
        var quantile = fn_quantile_find(ask.name)
        if quantile >= 0:
            var own = FnGuard()
            ruled = fn_quantile_programs(quantile, call, ask.needs, forward, backward, saved, own)
            if ruled and own.text.byte_length() > 0:
                condition_words = own.text.copy()
                swap(condition, own.program)
        else:
            ruled = fn_law_programs(ask.name, ask.keys, ask.values, ask.array_keys, ask.array_inputs, ask.in_shapes,
                                    ask.in_ids, ask.needs, ask.out_shape, forward, backward, saved)
    else:
        var build = RuleBuild(call, ask.needs)
        build.backward.tail = ask.tail.copy()
        if ask.name.startswith("linalg."):
            var rule = fn_linalg_find(ask.name)
            if rule >= 0:
                ruled = fn_linalg_rule(rule, call, build)
            else:
                rule = fn_linalg2_find(ask.name)
                if rule >= 0:
                    ruled = fn_linalg2_rule(rule, call, build)
        else:
            var rule = fn_linear_find(ask.name)  # (the filters, convolutions and transforms)
            if rule >= 0:
                ruled = fn_linear_rule(rule, call, build)
            else:
                rule = fn_maps_find(ask.name)
                if rule >= 0:
                    ruled = fn_maps_rule(rule, call, build)
        if ruled:
            # an array that moves and that the rule gave no gradient has none here either: `finish` would answer zeros for it
            var nothing = List[String]()
            var left_out = String("")
            if build.forgotten(call, nothing, left_out) >= 0:
                made.text = String(" in '") + left_out + "'"
                made.ruled = False
                return
            build.finish()
            swap(forward, build.forward.p)
            swap(backward, build.backward.p)
            swap(saved, build.saved)
            if build.guard_text.byte_length() > 0:
                condition_words = build.guard_text.copy()
                swap(condition, build.guard.p)
    var guard = FnGuard()
    guard.text = condition_words^
    swap(guard.program, condition)
    made.forward = forward^
    made.backward = backward^
    made.saved = saved^
    made.guard = guard^
    made.ruled = ruled


def _find(ask: RuleAsk, mut made: RuleMade) raises:
    """RULE_OP_FIND: the rule of function `ask.name` (-1: none), what its binding depends on beside its shapes
    (FN_EXTENT_*, `fn_rule_extent`) and what it is beside its programs (RULE_T_*), each the range compare the session made
    itself before lane w1110. Once per function node per session."""
    var rule = fn_rule_find(ask.name)
    made.rule = rule
    if rule < 0:
        return
    made.number = fn_rule_extent(rule)
    var traits = 0
    if fn_rule_pairs(rule):
        traits |= RULE_T_PAIRS
    if fn_rule_parts(rule):
        traits |= RULE_T_PARTS
    if fn_rule_values(rule):
        traits |= RULE_T_VALUES
    if rule >= FN_RULE_SOLVERS and rule <= FN_RULE_SOLVERS_LAST:
        traits |= RULE_T_SOLVER
    if rule >= FN_RULE_LINALG2_FIRST and rule < FN_RULE_SIGNAL2_FIRST:
        traits |= RULE_T_WARNED  # (a matrix equation whose call warned: `fn_linalg2_unmet`, which answers "" for the rest)
    made.traits = traits


def _family_words(name: String) raises -> String:
    """What autograd/function_rules_expr.mojo `fn_rule_words` joined for the names of linear algebra, the transforms and the
    metrics before lane w1110 (its three first branches, unchanged). Error path only."""
    if name.startswith("linalg."):
        return fn_linalg_words(name) + fn_linalg2_words(name)  # lane w916 (each answers nothing for the other's functions)
    if name.startswith("fft.") or name.startswith("signal."):
        return fn_linear_words(name) + fn_signal2_words(name)  # lane w917 (each name has words in one of the two only)
    if name.startswith("metrics.") or name.startswith("spatial."):
        return fn_metrics_words(name)  # lane w918
    return String("")


def _row(ask: RuleAsk, mut made: RuleMade) raises:
    """RULE_OP_ROW: the row of one of the expression differentiator's tables that names `ask.name`, and its line."""
    var row = String("")
    var line = -1
    if ask.table == RULE_TABLE_SPECIAL:
        line = rule_row(SPECIAL_RULES, ask.name, row)
    elif ask.table == RULE_TABLE_SPECIAL_GUARDS:
        line = rule_row(SPECIAL_GUARDS, ask.name, row)
    elif ask.table == RULE_TABLE_LAW:
        line = rule_row(LAW_RULES, ask.name, row)
    elif ask.table == RULE_TABLE_MASS:
        line = rule_row(MASS_RULES, ask.name, row)
    made.number = line
    made.text = row^


def rule_rows_rules(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the `rules` unit to one question of the rule door (autograd/rule_door.mojo THE OPERATIONS). True: the
    question was this module's to answer (a FIND that found, a BUILD of a number it holds, every other operation), so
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
    if operation == RULE_OP_FIND:
        _find(ask, made)
        return made.rule >= 0
    if operation == RULE_OP_BUILD:
        _build(ask, made)
        return True
    if operation == RULE_OP_INLINE:
        _inline(ask, made)
        return made.ruled or made.text.byte_length() > 0
    if operation == RULE_OP_EXTENT:
        # (what the session computed itself: a solver's extent by its own range, else the determinant's form)
        # (the call's record is read in place: four lists of the session's, autograd/rule_door.mojo `rule_record_*`)
        if ask.rule >= FN_RULE_SOLVERS and ask.rule <= FN_RULE_SOLVERS_LAST:
            made.number = fn_solver_extent(ask.rule, rule_record_names(ask)[], rule_record_outs(ask)[],
                                           rule_record_numbers(ask)[])
        else:
            made.number = fn_det_extent(rule_record_names(ask)[], rule_record_outs(ask)[])
        return True
    if operation == RULE_OP_UNMET:
        if ask.rule >= FN_RULE_SOLVERS and ask.rule <= FN_RULE_SOLVERS_LAST:
            made.text = fn_solver_unmet(ask.rule, rule_record_names(ask)[], rule_record_outs(ask)[],
                                        rule_record_notices(ask)[])
        else:
            made.text = fn_linalg2_unmet(ask.rule, rule_record_notices(ask)[])
        return True
    if operation == RULE_OP_FAILED:
        made.text = fn_solver_failed(ask.text)
        return True
    if operation == RULE_OP_WORDS:
        if ask.name == RULE_WORDS_NET_MOVED:
            made.text += member_net_moved()
            return False
        made.text += (_family_words(ask.name) + fn_rule_words(ask.name) + fn_quantile_words(ask.name)
                      + fn_maps_words(ask.name) + fn_served_words(ask.name) + member_rule_words(ask.name)
                      + fn_solver_words(ask.name))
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
    if operation == RULE_OP_ROW:
        _row(ask, made)
        return made.number >= 0
    raise Error("RuntimeError: mojolearn: internal error: the rule door has no operation " + String(operation))


def _built_find(name: String) raises -> Int:
    """The rule of `name` among those written with autograd/function_rule_kit.mojo, FN_RULE_NONE when none has it."""
    var rule = fn_linalg_find(name)
    if rule < 0:
        rule = fn_linalg2_find(name)  # lane w916
    if rule < 0:
        rule = fn_linear_find(name)
    if rule < 0:
        rule = fn_stats_find(name)
    if rule < 0:
        rule = fn_solver_rule_find(name)  # lane w883
    if rule < 0:
        rule = fn_metrics_find(name)  # lane w918
    if rule < 0:
        rule = fn_signal2_find(name)  # lane w917
    if rule < 0:
        rule = fn_member_find(name)  # lane w887
    if rule < 0:
        rule = fn_quantile_find(name)  # lane w915
    if rule < 0:
        rule = fn_maps_find(name)  # lane w919
    if rule < 0:
        rule = fn_served_find(name)  # audit w1097a
    if rule < 0:
        rule = fn_steps_find(name)  # audit w1100b
    if rule < 0:
        rule = fn_stated_find(name)  # lane w1106
    return rule


def _constants_of(call: RuleCall) raises -> List[String]:
    """The arguments of `call` that its answer does not depend on (RULE_CONSTANTS); none for most functions."""
    var path = call.name.copy()
    if call.output != 0:
        path += "#" + String(call.output)
    var row = String("")
    if rule_row(RULE_CONSTANTS, path, row) < 0:
        return List[String]()
    var columns = rule_cut(row, ord("|"))
    return rule_cut(columns[1], ord(","))


def _unnamed_words(arguments: String, which: Int) raises -> String:
    """The refusal of a rule that left out input `which`, which no array argument names: a tensor given where the function
    takes a value ({"@value": i}), by its argument's name, or one an estimator was fitted on."""
    if arguments.byte_length() > 0:
        var doc = JsonDoc()
        var raw = List[UInt8](capacity=arguments.byte_length())
        raw.extend(arguments.as_bytes())
        var root = json_parse(doc, raw)
        for k in range(json_count(doc, root)):  # small-loop(the function's arguments, on the way to a refusal)
            var node = doc.kids[root][k]
            if fn_value_marker(doc, node) and json_number_int(doc, json_member(doc, node, FN_VALUE_MARK)) == which:
                return String("the rule gives no gradient with respect to '") + doc.names[root][k] + "', which requires one"
    return String("the rule gives no gradient with respect to a tensor the estimator was fitted on, which requires one")


def _built(rule: Int, call: RuleCall, needs: List[Bool], arguments: String, extent: Int, mut forward: OpsProgram,
           mut backward: OpsProgram, mut saved: List[Int], mut guard: FnGuard) raises -> Bool:
    """One rule of autograd/function_rule_kit.mojo: its three programs into `forward`, `backward`, `saved` and `guard`,
    which keep what they hold when the rule has none for these arguments (False); `guard.text` then says why, where the
    rule left out a gradient that is asked."""
    if call.has_empty_list():
        return False
    if rule >= FN_RULE_QUANTILES and rule <= FN_RULE_QUANTILES_LAST:  # lane w915 (it writes its programs itself, as a law's)
        return fn_quantile_programs(rule, call, needs, forward, backward, saved, guard)
    var build = RuleBuild(call, needs)
    var ruled: Bool
    # THE LADDER (lane w927, the join): one test a family, from the largest first number down, so each range ends where
    # the one above it begins and no two tests can take one number: members 9000 .. 9999, maps 8968 .. 8989, quantiles
    # 8950 .. 8959 (answered above), served 8960 .. 8966, the linear steppers 8967, signal2 8930 .. 8949, linalg2
    # 8900 .. 8929, metrics 8886 .. 8899, solvers 8880 .. 8885, statistics 8860, linear 8840, linalg 8820. A `find` answers numbers of its own range only
    if rule >= FN_RULE_STATED_FIRST:  # lane w1106: 20000 .. 29999, past the members'
        ruled = fn_stated_rule(rule, call, build)
    elif rule >= FN_RULE_MEMBER_FIRST:  # lane w887
        ruled = fn_member_rule(rule, call, build)
    elif rule >= FN_RULE_MAPS_FIRST:  # lane w919
        ruled = fn_maps_rule(rule, call, build)
    elif rule == FN_RULE_STEPS:  # audit w1100b: the last number under the maps' first, before the served ones' range
        ruled = fn_steps_rule(call, build)
    elif rule >= FN_RULE_SERVED_FIRST:  # audit w1097a
        ruled = fn_served_rule(rule, call, build)
    elif rule >= FN_RULE_SIGNAL2_FIRST:  # lane w917
        ruled = fn_signal2_rule(rule, call, build, arguments)
    elif rule >= FN_RULE_LINALG2_FIRST:  # lane w916
        ruled = fn_linalg2_rule(rule, call, build)
    elif rule >= FN_RULE_METRICS_FIRST:  # lane w918
        ruled = fn_metrics_rule(rule, call, build)
    elif rule >= FN_RULE_SOLVERS:  # lane w883 (lane w1100: solve_ivp's implicit method first, every other as it was)
        ruled = fn_implicit_solver_rule(rule, call, build, arguments, extent)
    elif rule >= FN_RULE_STATS_FIRST:
        ruled = fn_stats_rule(rule, call, build)
    elif rule >= FN_RULE_LINEAR_FIRST:
        ruled = fn_linear_rule(rule, call, build)
    else:
        ruled = fn_linalg_rule(rule, call, build, extent)  # lane w921: a determinant's form (`fn_det_extent`)
    if not ruled:
        return False
    # EVERY GRADIENT THAT IS ASKED IS GIVEN, OR THE BACKWARD IS REFUSED BY NAME (lane w906): an argument a rule left out had
    # the gradient 0, and nothing said so. The refusal's words go in the guard's place (`fn_rule_programs`)
    var left_out = String("")
    var which = build.forgotten(call, _constants_of(call), left_out)
    if which >= 0:
        if build.gives_nothing() and build.guard_text.byte_length() > 0:
            guard.text = build.guard_text.copy()  # (a rule that refuses these arguments whatever the numbers says why)
        elif left_out.byte_length() > 0:
            guard.text = String("the rule gives no gradient with respect to '") + left_out + "', which requires one"
        else:
            guard.text = _unnamed_words(arguments, which)
        return False
    build.finish()
    swap(forward, build.forward.p)
    swap(backward, build.backward.p)
    swap(saved, build.saved)
    guard = FnGuard()
    guard.failed = build.failed.copy()
    if build.guard_text.byte_length() > 0:
        guard.text = build.guard_text.copy()
        swap(guard.program, build.guard.p)
        _split_nodes(guard.program, guard.ints, guard.fs)
    return True


def _logsumexp(keys: List[String], values: List[SchemaValue], array_keys: List[String], in_shapes: List[ShapeN],
               in_ids: List[Bool], out_shape: ShapeN, mut forward: OpsProgram, mut backward: OpsProgram,
               mut saved: List[Int]) raises -> Bool:
    """special.logsumexp(a, axis, keepdims): the gradient of a is g times softmax(a) along the reduced axes, by the kernels
    of the session's own logsumexp (autograd/row_adjoint.mojo): 0 on a line whose sum is infinite or not a number. No rule
    (False): weights `b`, return_sign, a scalar a."""
    if len(in_shapes) != 1 or len(array_keys) != 1 or array_keys[0] != "a" or in_ids[0]:
        return False
    var sign = _value_of(keys, "return_sign")
    if sign >= 0 and values[sign].kind != SCHEMA_VALUE_NONE and values[sign].integer != 0:
        return False
    return fn_row_programs(ROW_ADJOINT_LOGSUMEXP, keys, values, in_shapes, out_shape, forward, backward, saved)
