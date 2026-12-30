# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS WHOSE RULE IS THEIR OWN FORMULA (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4): the
one frame (autograd/function_rule_state.mojo) around the families' statements, a hundred numbers a family from 20000 on:

  autograd/function_rules_likelihood.mojo   nnlf, moment, expect and fit of the continuous laws
  autograd/function_rules_discrete.mojo     cdf, sf, mean, var, std and stats of the discrete laws
  autograd/function_rules_samples.mojo      the statistics of samples
  autograd/function_rules_matrix_laws.mojo  the laws of vectors and matrices
  autograd/function_rules_systems.mojo      filters as numbers, their responses, state spaces and waves
  autograd/function_rules_matrices.mojo     matrix functions, banded matrices, matrix equations
  autograd/function_rules_curves.mojo       fits and calculus of interpolate
  autograd/function_rules_optima.mojo       constrained problems at their active set, quasi-Newton formulas
  autograd/function_rules_windows.mojo      extremes and ranks of ndimage's windows
  autograd/function_rules_tables.mojo       scores of columns and clusterings, covariances, points, heights, symmetric maps
  autograd/function_rules_choices.mojo      codes on a support, tails, rankings, counts, patches, conformal intervals
  autograd/function_rules_sparse.mojo       sparse.linalg, in the stored values of a matrix and in the vectors (from 21600)
  autograd/function_rules_sparse_make.mojo  the constructions of sparse (from 21650)
  autograd/function_rules_graphs.mojo       lengths, trees and Laplacians of sparse.csgraph (from 21700)
  autograd/function_rules_columns.mojo      columns and rows of a matrix, dense or sparse, sums of shards (from 21740)
  autograd/function_rules_studies.mojo      portfolios, drug studies, marker genes (from 21750)
  autograd/function_rules_paths.mojo        simulated paths and prices, in their settings too (from 21760)
  autograd/function_rules_finders.mojo      the finders of optimize that take a program (from 21765)
  autograd/function_rules_fields.mojo       steps of a field, resized and warped images (from 21780)
  autograd/function_rules_records.mojo      heights, intervals, scores and summaries (from 21784)
  autograd/function_rules_fits.mojo         fits by their optimality conditions (from 21788)
  autograd/function_rules_embeddings.mojo   embeddings, splits, orbits and solvers of a line (from 21792)
  autograd/function_rules_rotations.mojo  rotations and rigid transforms
  autograd/function_rules_orders.mojo       special functions with a complex answer, or one for every order
  autograd/function_rules_networks.mojo     the losses and backwards of training and neuralops (22000 on; its own `rule`)

A family answers three questions: `find` (its number of a function, -1), `state` (the function's formula, -1 where these
arguments have none) and `words` (what a refusal adds). CARE: `fn_stated_find` runs once per function node per session, the rest
once per binding. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement, STATED_NO_RULE, stated_close, stated_open
from autograd.function_rules_likelihood import (
    fn_likelihood_find, fn_likelihood_outputs, fn_likelihood_state, fn_likelihood_words,
)
from autograd.function_rules_discrete import DISCRETE_FIRST, fn_discrete_find, fn_discrete_state, fn_discrete_words
from autograd.function_rules_samples import SAMPLES_FIRST, fn_samples_find, fn_samples_state, fn_samples_words
from autograd.function_rules_matrix_laws import (
    MATRIX_LAWS_FIRST, fn_matrix_laws_find, fn_matrix_laws_state, fn_matrix_laws_words,
)
from autograd.function_rules_systems import (
    SYSTEMS_FIRST, fn_systems_find, fn_systems_outputs, fn_systems_state, fn_systems_words,
)
from autograd.function_rules_rotations import ROTATIONS_FIRST, fn_rotations_find, fn_rotations_state, fn_rotations_words
from autograd.function_rules_orders import (
    ORDERS_FIRST, fn_orders_find, fn_orders_outputs, fn_orders_state, fn_orders_words,
)
from autograd.function_rules_choices import CHOICES_FIRST, fn_choices_find, fn_choices_state, fn_choices_words
from autograd.function_rules_tables import TABLES_FIRST, fn_tables_find, fn_tables_state, fn_tables_words
from autograd.function_rules_windows import WINDOWS_FIRST, fn_windows_find, fn_windows_state, fn_windows_words
from autograd.function_rules_optima import OPTIMA_FIRST, fn_optima_find, fn_optima_outputs, fn_optima_state, fn_optima_words
from autograd.function_rules_curves import CURVES_FIRST, fn_curves_find, fn_curves_outputs, fn_curves_state, fn_curves_words
from autograd.function_rule_parts import SPARSE_FIRST, SPARSE_MAKE_FIRST, GRAPHS_FIRST, SPARSE_LAST
from autograd.function_rules_sparse import sparse_find, sparse_outputs, sparse_state, sparse_words
from autograd.function_rules_sparse_make import make_find, make_state, make_words
from autograd.function_rules_graphs import graphs_find, graphs_outputs, graphs_state, graphs_words
from autograd.function_rule_parts import COLUMNS_FIRST, STUDIES_FIRST, STUDIES_LAST
from autograd.function_rules_columns import columns_find, columns_outputs, columns_state, columns_words
from autograd.function_rules_studies import studies_find, studies_outputs, studies_state, studies_words
from autograd.function_rule_parts import (
    PATHS_FIRST, FINDERS_FIRST, FIELDS_FIRST, RECORDS_FIRST, FITS_FIRST, EMBEDDINGS_FIRST, EMBEDDINGS_LAST,
)
from autograd.function_rules_finders import finders_find, finders_outputs, finders_state, finders_words
from autograd.function_rules_paths import paths_find, paths_state, paths_words
from autograd.function_rules_fields import fields_find, fields_state, fields_words
from autograd.function_rules_records import records_find, records_outputs, records_state, records_words
from autograd.function_rules_fits import fits_find, fits_outputs, fits_state, fits_words
from autograd.function_rules_embeddings import embeddings_find, embeddings_outputs, embeddings_state, embeddings_words
from autograd.function_rules_matrices import (
    MATRICES_FIRST, fn_matrices_find, fn_matrices_outputs, fn_matrices_state, fn_matrices_words,
)
from autograd.function_rules_networks import (  # lane w1106i
    NETWORKS_FIRST, fn_networks_find, fn_networks_rule, fn_networks_words,
)
from autograd.function_rules_expr import rule_cut
from core.member_schema_types import SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_NUMBERS
from core.verify_c import verify_c_function_find, verify_c_function_signature

#: the families' numbers in the table of autograd/function_rules.mojo: past the estimators' (9999), before the special functions'
comptime FN_RULE_STATED_FIRST = 20000
comptime FN_RULE_STATED_LAST = 29999


def fn_stated_find(name: String) raises -> Int:
    """The rule of function `name` here, -1 for none. Once per function node per session."""
    if name.startswith("linalg."):
        return fn_matrices_find(name)
    if name.startswith("optimize.") or name.startswith("isotonic."):
        var solved = fn_optima_find(name)
        return solved if solved >= 0 else finders_find(name)  # lane w1106g
    if name.startswith("interpolate."):
        return fn_curves_find(name)
    if name.startswith("signal."):
        return fn_systems_find(name)
    if name.startswith("spatial."):
        var turned = fn_rotations_find(name)
        return turned if turned >= 0 else fn_tables_find(name)
    if name.startswith("special."):
        return fn_orders_find(name)
    if name.startswith("ndimage."):
        return fn_windows_find(name)
    var network = fn_networks_find(name)  # lane w1106i (a few compares of the name's start for every other function)
    if network >= 0:
        return network
    if name.startswith("sparse."):  # lane w1106e
        if name.startswith("sparse.csgraph."):
            return graphs_find(name)
        return sparse_find(name) if name.startswith("sparse.linalg.") else make_find(name)
    var table = paths_find(name)  # lane w1106g
    if table < 0:
        table = fields_find(name)
    if table < 0:
        table = records_find(name)
    if table < 0:
        table = fits_find(name)
    if table < 0:
        table = embeddings_find(name)
    if table < 0:
        table = fn_tables_find(name)
    if table < 0:
        table = fn_choices_find(name)
    if table < 0:
        table = studies_find(name)  # lane w1106e
    if table < 0:
        table = columns_find(name)
    if table >= 0:
        return table
    var rule = fn_likelihood_find(name)
    if rule < 0:
        rule = fn_discrete_find(name)
    if rule < 0:
        rule = fn_samples_find(name)
    if rule < 0:
        rule = fn_matrix_laws_find(name)
    return rule


def fn_stated_words(name: String) raises -> String:
    """What the rule of `name` serves, for the refusal of what it does not; empty: nothing to add. Error path only."""
    return (fn_likelihood_words(name) + fn_discrete_words(name) + fn_samples_words(name) + fn_matrix_laws_words(name)
            + fn_systems_words(name) + fn_rotations_words(name) + fn_orders_words(name)
            + fn_matrices_words(name) + fn_curves_words(name) + fn_optima_words(name)
            + fn_windows_words(name) + fn_tables_words(name) + fn_choices_words(name) + fn_networks_words(name)
            + sparse_words(name) + make_words(name) + graphs_words(name) + studies_words(name)
            + columns_words(name) + paths_words(name) + fields_words(name) + records_words(name)
            + fits_words(name) + embeddings_words(name) + finders_words(name))


def _state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    if rule >= SPARSE_FIRST and rule <= SPARSE_LAST:  # lane w1106e
        if rule >= COLUMNS_FIRST:
            return columns_state(call, s)
        if rule >= GRAPHS_FIRST:
            return graphs_state(call, s)
        return make_state(call, s) if rule >= SPARSE_MAKE_FIRST else sparse_state(call, s)
    if rule >= STUDIES_FIRST and rule <= STUDIES_LAST:
        return studies_state(call, s)
    if rule >= PATHS_FIRST and rule <= EMBEDDINGS_LAST:  # lane w1106g
        if rule >= EMBEDDINGS_FIRST:
            return embeddings_state(call, s)
        if rule >= FITS_FIRST:
            return fits_state(call, s)
        if rule >= RECORDS_FIRST:
            return records_state(call, s)
        if rule >= FIELDS_FIRST:
            return fields_state(call, s)
        return finders_state(call, s) if rule >= FINDERS_FIRST else paths_state(call, s)
    if rule >= CHOICES_FIRST:
        return fn_choices_state(call, s)
    if rule >= TABLES_FIRST:
        return fn_tables_state(call, s)
    if rule >= WINDOWS_FIRST:
        return fn_windows_state(call, s)
    if rule >= OPTIMA_FIRST:
        return fn_optima_state(call, s)
    if rule >= CURVES_FIRST:
        return fn_curves_state(call, s)
    if rule >= MATRICES_FIRST:
        return fn_matrices_state(rule, call, s)
    if rule >= ORDERS_FIRST:
        return fn_orders_state(rule, call, s)
    if rule >= ROTATIONS_FIRST:
        return fn_rotations_state(rule, call, s)
    if rule >= SYSTEMS_FIRST:
        return fn_systems_state(rule, call, s)
    if rule >= MATRIX_LAWS_FIRST:
        return fn_matrix_laws_state(rule, call, s)
    if rule >= SAMPLES_FIRST:
        return fn_samples_state(rule, call, s)
    if rule >= DISCRETE_FIRST:
        return fn_discrete_state(rule, call, s)
    return fn_likelihood_state(rule, call, s)


def _takes_array(signature: String, name: String) raises -> Bool:
    """Argument `name` is an array of the function whose signature this is (autograd/function_bind.mojo THE SIGNATURE: "@"
    before its name, with "+", "|", "*" or "&" between them)."""
    var entries = rule_cut(rule_cut(signature, ord(";"))[0], ord(","))
    for k in range(len(entries)):  # small-loop(the function's arguments)
        var words = rule_cut(entries[k], ord(":"))
        for j in range(len(words)):  # small-loop(one argument's C names)
            var at = words[j].rfind("@")
            if at < 0:
                continue
            var said = String(words[j][byte=at + 1:])
            while said.startswith("+") or said.startswith("|") or said.startswith("*") or said.startswith("&"):  # small-loop(marks)
                var less = String(said[byte=1:])
                said = less^
            if said == name:
                return True
    return False


def _reads_all(call: RuleCall, settled: Bool) raises -> Bool:
    """Every argument stands where a statement reads it. Two do not: an ARRAY the call wrote as a plain JSON list (a named value:
    `RuleStatement.arg` answers -1 for it, as for one that was not given, and the formula would take the default in its place), and
    a tensor given for a SETTING ({"@value": i}: its number is this call's alone, and the rule is bound once for a set of shapes).
    `settled`: the family reads no setting that is a tensor. Once per binding; the signature is asked only where a value is a
    list."""
    if settled:
        for i in range(len(call.in_shapes)):  # small-loop(the node's inputs)
            if i not in call.array_inputs:
                return False
    var signature = String("")
    for k in range(len(call.values)):  # small-loop(the node's named values)
        if call.values[k].kind != SCHEMA_VALUE_NUMBERS and call.values[k].kind != SCHEMA_VALUE_ARRAY:
            continue
        if signature.byte_length() == 0:
            signature = verify_c_function_signature(verify_c_function_find(call.name))
        if _takes_array(signature, call.keys[k]):
            return False
    return True


def fn_stated_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments."""
    if rule >= NETWORKS_FIRST:  # lane w1106i: a family with rules of its own beside its formulas
        return fn_networks_rule(rule, call, r)
    if call.complex and rule < SYSTEMS_FIRST:
        return False
    # (the laws' fits and the solvers read numbers and programs of the call in ways of their own)
    if rule >= SAMPLES_FIRST and (rule < OPTIMA_FIRST or rule >= WINDOWS_FIRST):
        if not _reads_all(call, rule < CHOICES_FIRST + 100):
            return False
    # the function's other outputs its statement reads, and their extents (none: one number)
    var outputs = List[Int]()
    var dims = List[List[Int]]()
    if rule < DISCRETE_FIRST:
        outputs = fn_likelihood_outputs(rule, call)
        for _ in range(len(outputs)):  # small-loop(a fit's parameters)
            dims.append(List[Int]())
    elif (call.name == "stats.boxcox" or call.name == "stats.yeojohnson") and call.output == 0 and call.at("lmbda") < 0:
        outputs.append(1)  # (the lambda the function chose)
        dims.append(List[Int]())
    elif rule >= SPARSE_FIRST and rule <= SPARSE_LAST:  # lane w1106e
        if rule >= COLUMNS_FIRST:
            columns_outputs(call, outputs, dims)
        elif rule >= GRAPHS_FIRST:
            graphs_outputs(call, outputs, dims)
        elif rule < SPARSE_MAKE_FIRST:
            sparse_outputs(call, outputs, dims)
    elif rule >= STUDIES_FIRST and rule <= STUDIES_LAST:
        studies_outputs(call, outputs, dims)
    elif rule >= PATHS_FIRST and rule <= EMBEDDINGS_LAST:  # lane w1106g
        if rule >= EMBEDDINGS_FIRST:
            embeddings_outputs(call, outputs, dims)
        elif rule >= FITS_FIRST:
            fits_outputs(call, outputs, dims)
        elif rule >= RECORDS_FIRST:
            records_outputs(call, outputs, dims)
        elif rule >= FINDERS_FIRST and rule < FIELDS_FIRST:
            finders_outputs(call, outputs, dims)
    elif rule >= WINDOWS_FIRST:
        pass # (the windows and the tables read no other output)
    elif rule >= OPTIMA_FIRST:
        fn_optima_outputs(call, outputs, dims)
    elif rule >= CURVES_FIRST:
        fn_curves_outputs(call, outputs, dims)
    elif rule >= MATRICES_FIRST:
        fn_matrices_outputs(call, outputs, dims)
    elif rule >= ORDERS_FIRST:
        fn_orders_outputs(call, outputs, dims)
    elif rule >= SYSTEMS_FIRST and rule < ROTATIONS_FIRST:
        fn_systems_outputs(call, outputs, dims)
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = stated_open(call, r, side, outputs, dims)
        var y = _state(rule, call, s)
        if y < 0:
            return False
        try:
            stated_close(call, r, s, y)
        except e:
            if String(e).startswith(STATED_NO_RULE):
                return False  # (a function the formula calls has no derivative in what moves here)
            raise e^
    return True
