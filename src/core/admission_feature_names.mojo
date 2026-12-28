# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FEATURE NAMES KEPT WITH THE STATE, CHECKED AND MATCHED BY NAME IN CORE (lane core-admission, 2026-12-07;
docs/plans/NOT_IN_CORE_2026-12-07.md row 32). Python-free; no call into any language.

Before this file the R package kept a fitted model's column names in the R object (r/mojolearn/R/frames.R
`.ml_feature_names`) and, at every later call with a named table, matched the table's columns to them BY NAME and
reordered them (`.ml_by_name`), refusing in its own words: a decision, a validation and a reordering, the core's.
The core now does all three, with R's rules and words, for every adapter that hands it names (an R data.frame's or
matrix's colnames, a pandas DataFrame's columns, a Julia DataFrame's names: layout):

THE CONVENTION (lane audit-move-a): the rules below are R's, FEATURE_NAMES_BY_NAME; a Python caller (and every
adapter that does not ask for R's rule) keeps the old Python package's, FEATURE_NAMES_EXACT (see the constants).

  - AT FIT (`feature_names_kept`): the names are kept only when every one is non-empty and they are distinct (R:
    `anyNA`, `nzchar`, `anyDuplicated`; an adapter passes a missing name, R's NA, as the empty text); otherwise the
    state is used by position, as an unnamed matrix always is.
  - AT A LATER CALL (`feature_names_order`): by position (nothing done, no copy) when the state or the call has no
    names, or the method's X is not in the fit's feature space (inverse_transform, solve: `feature_names_positional`);
    nothing done when the names are already in the fitted order; a permutation when they are the same set in another
    order; refused otherwise, naming every duplicated, missing and unseen column in R's words.
  - THE REORDER (`feature_names_reorder`): ONE column gather of the call's X into the core's buffer, in X's own dtype
    and layout (a column-major R matrix stays column-major, so the door's one float32 cast reads it as before).

WIRING (lane WIRE; core/member_schema_state.mojo MemberSchemaRecord and core/member_host_door.mojo are not this lane's
files): the record keeps `feature_names: List[String]` (set at fit from the call's reserved TEXTS keyword
"feature_names_in" by `feature_names_kept`, cleared by a fit without it); a call's same keyword runs
`feature_names_order` and, when it answers a permutation, `feature_names_reorder` before `member_host_cast`; the
attribute "feature_names_in_" answers the kept names (a TEXT list), absent (Python's AttributeError words) when none.

CARE: at fit, one pass over the names (a Dict of at most `cols` short strings), once per fit. At a call, nothing for a
call or a state without names (one length test); with names, one name compare per column (and a Dict only when the
order differs), once per call; the reorder is one copy of X split over the host's cores (columns of a column-major
X, rows of a row-major one), the copy R's `X[, idx]` made. Nothing runs inside a member loop.
"""
from std.collections import Dict
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


#: THE CALLER'S CONVENTION, a word fixed at fit and kept with the names (lane audit-move-a, 2026-12-07; the move
#: audit's item "feature names follow the OLD PYTHON package for Python callers"). The two adapters that kept names
#: differed BY DESIGN, so one rule with the convention as a word:
#:   FEATURE_NAMES_EXACT 0 (the default; the old Python package, bindings/mojolearn/_sk_validate.py `after_fit` /
#:     `_check_width`, scikit-learn's): kept whole at fit; a later call's names must equal the fit's, in order, else
#:     "ValueError: The feature names should match those that were passed during fit."; a call of another width is
#:     left to the core's width refusal (Python checked the width first); never reordered.
#:   FEATURE_NAMES_BY_NAME 1 (the R package, r/mojolearn/R/frames.R `.ml_feature_names` / `.ml_by_name`): kept only
#:     when non-empty and distinct; a later call's columns matched BY NAME and reordered, refused in R's words.
comptime FEATURE_NAMES_EXACT = 0
comptime FEATURE_NAMES_BY_NAME = 1


def feature_names_kept(given: List[String], mode: Int = FEATURE_NAMES_EXACT) -> List[String]:
    """The names a fit keeps: under FEATURE_NAMES_EXACT (Python's `after_fit`) every given name as it is; under
    FEATURE_NAMES_BY_NAME (R `.ml_feature_names`) `given` when every one is non-empty and they are distinct, else
    none (the state is then used by position)."""
    if mode == FEATURE_NAMES_EXACT:
        return given.copy()
    var seen = Dict[String, Int]()
    for i in range(len(given)):  # small-loop(the fit's column names, once per fit)
        if given[i].byte_length() == 0 or given[i] in seen:
            return List[String]()
        seen[given[i]] = i
    return given.copy()


def feature_names_call_notice(fitted: List[String], fitted_mode: Int, given_count: Int, given_mode: Int,
                              state_fitted: Bool, estimator: String, method: String) -> String:
    """THE TWO FEATURE-NAME WARNINGS of a later call (lane wire6; the old Python package's `_check_width`,
    bindings/mojolearn/_sk_validate.py:406-415, scikit-learn's `_check_feature_names`): "" none. Only under the
    old Python package's convention (FEATURE_NAMES_EXACT: R never warned), only for a method whose X is in the fit's
    feature space, only for a fitted state:
      - the call names its columns and the fit kept none: "X has feature names, but <Class> was fitted without
        feature names";
      - the fit kept names and the call names none: "X does not have valid feature names, but <Class> was fitted with
        feature names".
    The caller asks only when one side has names (two length tests for every other call)."""
    if not state_fitted or feature_names_positional(method):
        return String("")
    if len(fitted) == 0 and given_count > 0 and given_mode == FEATURE_NAMES_EXACT:
        return "X has feature names, but " + estimator + " was fitted without feature names"
    if len(fitted) > 0 and given_count == 0 and fitted_mode == FEATURE_NAMES_EXACT:
        return "X does not have valid feature names, but " + estimator + " was fitted with feature names"
    return String("")


def feature_names_positional(method: String) -> Bool:
    """The methods whose X is NOT in the fit's feature space (R `.ml_positional_methods`): never matched by name."""
    return method == "inverse_transform" or method == "solve"


def _quoted(names: List[String]) -> String:
    """R's paste(sprintf("'%s'", names), collapse = ", ")."""
    var text = String("")
    for i in range(len(names)):  # small-loop(the names of one refusal)
        if i > 0:
            text += ", "
        text += "'" + names[i] + "'"
    return text^


def feature_names_order(fitted: List[String], given: List[String], estimator: String, method: String,
                        mode: Int = FEATURE_NAMES_EXACT) raises -> List[Int]:
    """For each fitted name, the position of its column in the call's X: EMPTY when X is used as it is (no names on
    either side, a positional method, or the names already in the fitted order). Under FEATURE_NAMES_EXACT (Python's
    `_check_width`) any other order or set of the same width is refused in Python's words (a different width is the
    core's width refusal, as Python checked the width first); under FEATURE_NAMES_BY_NAME (R `.ml_by_name`) the
    permutation `feature_names_reorder` applies, refused in R's words when a column is named twice or the sets
    differ. `mode` is the word the fit kept with the names."""
    var none = List[Int]()
    if len(fitted) == 0 or len(given) == 0 or feature_names_positional(method):
        return none^
    if len(fitted) == len(given):
        var same = True
        for i in range(len(fitted)):  # small-loop(one compare per column, once per call)
            if fitted[i] != given[i]:
                same = False
                break
        if same:
            return none^
    if mode == FEATURE_NAMES_EXACT:
        if len(fitted) != len(given):
            return none^  # the width refusal ("X has 3 features, but ... is expecting 4 features as input.")
        raise Error("ValueError: The feature names should match those that were passed during fit.")
    # duplicated names of the call (unique(given[duplicated(given)]): in the order of their second sighting)
    var where = Dict[String, Int]()
    var dup = List[String]()
    var dup_seen = Dict[String, Int]()
    for i in range(len(given)):  # small-loop(the call's column names)
        if given[i] in where:
            if given[i] not in dup_seen:
                dup_seen[given[i]] = i
                dup.append(given[i])
        else:
            where[given[i]] = i
    if len(dup) > 0:
        raise Error("ValueError: newdata names the column" + (String("") if len(dup) == 1 else String("s")) + " "
            + _quoted(dup) + " more than once")
    var order = List[Int](capacity=len(fitted))
    var missing = List[String]()
    var fitted_set = Dict[String, Int]()
    for i in range(len(fitted)):  # small-loop(the fitted names)
        fitted_set[fitted[i]] = i
        var at = where.get(fitted[i])
        if at:
            order.append(at.value())
        else:
            missing.append(fitted[i])
    var unseen = List[String]()
    for i in range(len(given)):  # small-loop(the call's column names)
        if given[i] not in fitted_set:
            unseen.append(given[i])
    if len(missing) > 0 or len(unseen) > 0:
        var parts = String("")
        if len(missing) > 0:
            parts += "missing: " + _quoted(missing)
        if len(unseen) > 0:
            if parts.byte_length() > 0:
                parts += "; "
            parts += "not seen at fit: " + _quoted(unseen)
        raise Error("ValueError: newdata's columns do not match the names this " + estimator + " was fitted with ("
            + parts + ")")
    return order^


def feature_names_reorder(src: Int, rows: Int, cols: Int, item: Int, column_major: Bool, order: List[Int],
                          mut held: List[UInt64]) raises -> Int:
    """X (`rows` x `cols` dense elements of `item` bytes, row- or column-major) with its columns in `order`
    (`feature_names_order`'s permutation; len(order) == cols), copied ONCE into `held` (sized here) in the same
    dtype and layout; its address. The caller names `held` again after the member call that reads it."""
    if len(order) != cols:
        raise Error("ValueError: the column order names " + String(len(order)) + " columns of " + String(cols))
    held = List[UInt64](unsafe_uninit_length=max(1, (rows * cols * item + 7) // 8))
    var dst = Int(held.unsafe_ptr())
    if rows <= 0 or cols <= 0:
        return dst
    var perm = Int(order.unsafe_ptr())
    # parallel: columns (column-major) or rows (row-major) across host cores; each output element written once
    var units = cols if column_major else rows
    var tasks = host_predict_task_count_work(units, rows * cols)
    var chunk = host_predict_chunk(units, tasks)

    def _part(t: Int) {imm src, imm rows, imm cols, imm item, imm column_major, imm perm, imm dst, imm units, imm chunk}:
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=perm)
        var lo = t * chunk
        var hi = min(lo + chunk, units)
        for u in range(lo, hi):  # native input marshaling: this task's columns or rows
            if column_major:
                # column u of the output is column perm[u] of X: one contiguous run
                unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + u * rows * item),
                              src=_U8P(unsafe_from_address=src + p[unsafe_offset=u] * rows * item), count=rows * item)
            else:
                for j in range(cols):  # native input marshaling: one row's columns
                    unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + (u * cols + j) * item),
                                  src=_U8P(unsafe_from_address=src + (u * cols + p[unsafe_offset=j]) * item), count=item)

    host_parallelize(_part, tasks)
    _ = order  # the tasks read the permutation through its address up to here
    return dst
