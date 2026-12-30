# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS WHOSE RULE IS THEIR OWN FORMULA (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4) and
whose family has not moved to its own unit: the ladder of the families' statements, a hundred numbers a family from 20000 on,
each around the one frame (autograd/function_rule_state.mojo; autograd/rule_family.mojo `family_stated`, which writes a rule's
two programs from what this module answers):

  autograd/function_rules_tables.mojo       scores of columns and clusterings, covariances, points, heights, symmetric maps
  autograd/function_rules_choices.mojo      codes on a support, tails, rankings, counts, patches, conformal intervals
  autograd/function_rules_studies.mojo      portfolios, drug studies, marker genes (from 21750)
  autograd/function_rules_records.mojo      heights, intervals, scores and summaries (from 21784)
  autograd/function_rules_fits.mojo         fits by their optimality conditions (from 21788)
  autograd/function_rules_embeddings.mojo   embeddings, splits, orbits and solvers of a line (from 21792)
  (MOVED OUT to their own units' rows, lanes w1110 and w1110b: autograd/rule_rows_rules.mojo lists them)

A family answers three questions: `find` (its number of a function, -1), `state` (the function's formula, -1 where these
arguments have none) and `words` (what a refusal adds). CARE: `fn_stated_find` runs once per function node per session, the rest
once per binding. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_parts import (
    STUDIES_FIRST, STUDIES_LAST, RECORDS_FIRST, FITS_FIRST, EMBEDDINGS_FIRST, EMBEDDINGS_LAST,
)
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.function_rules_choices import CHOICES_FIRST, fn_choices_find, fn_choices_state, fn_choices_words
from autograd.function_rules_embeddings import embeddings_find, embeddings_outputs, embeddings_state, embeddings_words
from autograd.function_rules_fits import fits_find, fits_outputs, fits_state, fits_words
from autograd.function_rules_records import records_find, records_outputs, records_state, records_words
from autograd.function_rules_studies import studies_find, studies_outputs, studies_state, studies_words
from autograd.function_rules_tables import fn_tables_find, fn_tables_state, fn_tables_words

#: the families' numbers: past the estimators' (9999), before the special functions'
comptime FN_RULE_STATED_FIRST = 20000
comptime FN_RULE_STATED_LAST = 29999


def fn_stated_find(name: String) raises -> Int:
    """The rule of function `name` here, -1 for none. Once per function node per session."""
    if name.startswith("spatial."):
        return fn_tables_find(name)
    var table = records_find(name)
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
    return table


def fn_stated_words(name: String) raises -> String:
    """What the rule of `name` serves, for the refusal of what it does not; empty: nothing to add. Error path only."""
    return (fn_tables_words(name) + fn_choices_words(name) + studies_words(name) + records_words(name) + fits_words(name)
            + embeddings_words(name))


def fn_stated_admits(rule: Int, call: RuleCall) raises -> Bool:
    """Whether rule `rule` serves these arguments, asked before anything is written (a setting given as a tensor: the tables
    and the choices have no rule then, the others' refusal names it)."""
    return stated_reads_all(call, rule < CHOICES_FIRST + 100)


def fn_stated_outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The function's other outputs its statement reads, and their extents (the tables and the choices read none)."""
    if rule >= STUDIES_FIRST and rule <= STUDIES_LAST:
        studies_outputs(call, outputs, dims)
    elif rule >= RECORDS_FIRST and rule <= EMBEDDINGS_LAST:  # lane w1106g
        if rule >= EMBEDDINGS_FIRST:
            embeddings_outputs(call, outputs, dims)
        elif rule >= FITS_FIRST:
            fits_outputs(call, outputs, dims)
        else:
            records_outputs(call, outputs, dims)


def fn_stated_state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if rule >= STUDIES_FIRST and rule <= STUDIES_LAST:
        return studies_state(call, s)
    if rule >= RECORDS_FIRST and rule <= EMBEDDINGS_LAST:  # lane w1106g
        if rule >= EMBEDDINGS_FIRST:
            return embeddings_state(call, s)
        return fits_state(call, s) if rule >= FITS_FIRST else records_state(call, s)
    return fn_choices_state(call, s) if rule >= CHOICES_FIRST else fn_tables_state(call, s)
