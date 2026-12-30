# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF FUNCTION NODES (lane w877, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (b),
"backward meets a function node"). A table keyed by the function's public path. A rule is the vector-Jacobian product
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
A FAMILY LANE ADDS A RULE by adding its path to `fn_rule_find` and its programs to `fn_rule_programs`, each a call into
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
from autograd.function_node import OPS_FUNCTION_OUTPUT, FnGuard, fn_refusal_words
from autograd.function_node import FN_EXTENT_NONE, FN_EXTENT_DET, FN_EXTENT_KEPT, FN_EXTENT_PAIRS  # lane w1026
from autograd.function_rules_build import (
    rule_unary as _unary, rule_input as _input, rule_output as _output,
)
from autograd.function_rules_expr import (
    fn_special_rule, fn_special_programs, fn_row_programs, fn_law_rule, fn_law_programs, rule_cut, rule_row,
)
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
from autograd.function_node import FN_EXTENT_PARTS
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


def fn_rule_programs(rule: Int, name: String, arguments: String, keys: List[String], values: List[SchemaValue],
                     array_keys: List[String],
                     array_inputs: List[Int], in_shapes: List[ShapeN], in_ids: List[Bool], needs: List[Bool],
                     output: Int, out_dtype: Int, out_shape: ShapeN, extent: Int, mut forward: OpsProgram,
                     mut backward: OpsProgram, mut saved: List[Int], mut guard: FnGuard) raises -> Bool:
    """The custom operation that carries the gradient of one function node (module note): its forward program over
    (the node's inputs in order, then the function's output), its backward program and the forward outputs it saves.
    `arguments` (lane w883): the node's arguments as their JSON text, for a rule that asks the library about the same
    saved program again; `extent` (lane w883): an extent of the call that no shape here holds and the rule's program
    is built from (autograd/function_rules_solvers.mojo `fn_solver_extent`: solve_ivp's own step count; 0 for every
    other rule); `needs`: which inputs require a gradient; `output`: which visible output of the function this one is; `out_dtype`:
    its dtype word (a complex answer is a tensor with a last axis of 2); `guard`: the rule's condition on the numbers
    (lane w882: autograd/function_rule_kit.mojo, THE GUARD), left empty by a rule without one. True: the backward is the
    function's rule. False: it is the refusal (no rule for this function, or none for these arguments), and `guard.text`
    says why where the rule itself does (lane w906: an argument it gives no gradient for). Once per node and set of
    shapes."""
    forward = OpsProgram()
    backward = OpsProgram()
    saved.clear()
    var n = len(in_shapes)
    for i in range(n):  # small-loop(the node's inputs)
        _input(forward, in_shapes[i], in_ids[i])
    _input(forward, out_shape, False)
    _output(forward, n, out_shape)
    var ruled = False
    if rule == FN_RULE_LOGSUMEXP:
        if output == 0 and out_dtype != MEMBER_C64 and out_dtype != MEMBER_C128:
            ruled = _logsumexp(keys, values, array_keys, in_shapes, in_ids, out_shape, forward, backward, saved)
    elif rule >= FN_RULE_LAW:
        ruled = fn_law_programs(name, keys, values, array_keys, array_inputs, in_shapes, in_ids, needs, out_shape,
                                forward, backward, saved)
    elif rule >= FN_RULE_SPECIAL:
        # lane w893: the rule's guard, where a finite value has no derivative (function_rules_special.mojo SPECIAL_GUARDS)
        var condition = OpsProgram()
        var words = String("")
        ruled = fn_special_programs(name, keys, values, array_keys, array_inputs, in_shapes, in_ids, needs, output,
                                    out_dtype, out_shape, forward, backward, saved, condition, words)
        if ruled and words.byte_length() > 0:
            guard = FnGuard()
            guard.text = words^
            swap(guard.program, condition)
            _split_nodes(guard.program, guard.ints, guard.fs)
    elif ((rule >= FN_RULE_LINALG_FIRST and rule <= FN_RULE_MEMBER_LAST)  # lanes w882, w883, w887
          or (rule >= FN_RULE_STATED_FIRST and rule <= FN_RULE_STATED_LAST)):  # lane w1106
        var complex = out_dtype == MEMBER_C64 or out_dtype == MEMBER_C128
        var call = RuleCall(name, keys, values, array_keys, array_inputs, in_shapes, in_ids, out_shape, output, complex)
        call.arguments = arguments.copy()  # lane w937: once per binding
        call.kept = extent != 0 and fn_rule_kept(rule)  # lane w1026 (`extent`: 1 where the call kept its kept output)
        if extent != 0 and fn_rule_pairs(rule):
            # lane w1026 (`extent`: bit i for an input that holds complex numbers as pairs; `RuleCall.in_complex`)
            for i in range(min(n, 62)):  # small-loop(the node's inputs)
                call.in_complex[i] = ((extent >> i) & 1) != 0
        ruled = _built(rule, call, needs, arguments, extent, forward, backward, saved, guard)
    if ruled:
        return True
    # THE REFUSAL (a rule that answers False has written nothing to `forward`): the backward's one node raises, naming
    # the function, when the tape runs this node's rule
    backward = OpsProgram()
    saved.clear()
    _input(backward, out_shape, False)
    var refuse = _unary(backward, OPS_FUNCTION_OUTPUT, 0, fn_refusal_words(name))
    for i in range(n):  # small-loop(the node's inputs)
        if not in_ids[i]:
            _output(backward, refuse, in_shapes[i])
    _output(backward, refuse, out_shape)
    return False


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
