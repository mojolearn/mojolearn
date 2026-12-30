# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS WHOSE RULE IS THEIR OWN FORMULA (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4) and
whose family has not moved to its own unit: the ladder of the families' statements, each around the one frame (autograd/
function_rule_state.mojo; autograd/rule_family.mojo `family_stated`, which writes a rule's two programs from what this module
answers):

  autograd/function_rules_fits.mojo         fits by their optimality conditions (from 21788)
  autograd/function_rules_embeddings.mojo   embeddings, splits, orbits and solvers of a line (from 21792)
  (MOVED OUT to their own units' rows, lanes w1110 to w1110d: autograd/rule_rows_rules.mojo lists them)

A family answers three questions: `find` (its number of a function, -1), `state` (the function's formula, -1 where these
arguments have none) and `words` (what a refusal adds). CARE: `fn_stated_find` runs once per function node per session, the rest
once per binding. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_parts import FITS_FIRST, EMBEDDINGS_FIRST, EMBEDDINGS_LAST
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.function_rules_embeddings import embeddings_find, embeddings_outputs, embeddings_state, embeddings_words
from autograd.function_rules_fits import fits_find, fits_outputs, fits_state, fits_words

#: the families' numbers: past every number of a family that moved
comptime FN_RULE_STATED_FIRST = FITS_FIRST
comptime FN_RULE_STATED_LAST = EMBEDDINGS_LAST


def fn_stated_find(name: String) raises -> Int:
    """The rule of function `name` here, -1 for none. Once per function node per session."""
    var table = fits_find(name)
    return table if table >= 0 else embeddings_find(name)


def fn_stated_words(name: String) raises -> String:
    """What the rule of `name` serves, for the refusal of what it does not; empty: nothing to add. Error path only."""
    return fits_words(name) + embeddings_words(name)


def fn_stated_admits(rule: Int, call: RuleCall) raises -> Bool:
    """Whether rule `rule` serves these arguments, asked before anything is written (a setting given as a tensor: the refusal
    names it)."""
    return stated_reads_all(call, False)


def fn_stated_outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The function's other outputs its statement reads, and their extents."""
    if rule >= EMBEDDINGS_FIRST:
        embeddings_outputs(call, outputs, dims)
    else:
        fits_outputs(call, outputs, dims)


def fn_stated_state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    return embeddings_state(call, s) if rule >= EMBEDDINGS_FIRST else fits_state(call, s)
