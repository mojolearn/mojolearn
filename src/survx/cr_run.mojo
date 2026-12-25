# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the competing-risks fitters (lane typed-core-L2, wave 2, 2026-12-04; docs/plans/TYPED_CORE.md): every
decision the doors of `AalenJohansenFitter` (bindings/survx_aj_door.mojo), `FineGrayFitter` and
`CauseSpecificCoxFitter` (bindings/survx_cr_door.mojo) made on admitted words, on typed values only. Each function is
the expression the door had at the same point, with the same refusal words, so no value changes.

    survx_check_count        an operand's length against the subjects ("<name> has k values for n <unit>")
    survx_check_codes        the event codes: their length, whole numbers >= 0
    survx_check_cause        the cause of interest present among the codes
    survx_cause_code         the cause as the integer the fitted attribute holds
    survx_cause_list         the distinct causes, copied into the fitted column
    survx_check_subjects     X has at least one covariate and two subjects
    survx_check_columns      X's columns against the fitted coefficients
    survx_sorted_times       a caller's times (or AJ timeline), refused when empty, sorted ascending
    survx_words_copy         fitted words (the timeline, the causes) copied once (empty for none)
    survx_read_result        the read's values, or none when the read wrote no word
    aj_check_jitter / aj_check_count / aj_check_entry, aj_fit_plan, aj_fit_columns, aj_fit_words, aj_out_rows,
    aj_at_empty, aj_read_words
    fg_check_durations, fg_rows_words, fg_rows_take, fg_read_words
    cs_check_causes, cs_check_entry, cs_take_cause, csh_which, csh_blocks, csh_take_cause, csh_read_words

The request words are built here once for the door and the native checks (survx/checks/survx_checks.mojo), so a
check runs the request the door runs. No Python object.
"""
from std.memory import bitcast, unsafe_memcpy
from survival.common import F64P, any_not_positive, any_after, any_at_or_after
from survival.km import km_sorted
from survx.common import codes_admissible
from core.host_finite_scan import host_all_finite_f64
from survx.aj import (
    RUN_AJ_FIT, AJW_LEN, AJW_OP, AJW_N, AJW_HAS_ENTRY, AJW_DUR, AJW_CODES, AJW_WT, AJW_ENTRY, AJW_CAUSE, AJW_TIMELINE,
    AJW_NT, AJW_ALPHA, AJW_TIMES, AJW_OSCALARS,
)
from survx.finegray import (
    FgRows, RUN_FG_ROWS, FGW_LEN, FGW_OP, FGW_N, FGW_P, FGW_DUR, FGW_CODES, FGW_WT, FGW_X, FGW_CAUSE, FGW_CAP,
    FGW_OX, FGW_OSTART, FGW_OSTOP, FGW_OSTATUS, FGW_OWEIGHT, FGW_OSUBJECT, FGW_OSCALARS,
)
from survx.reads import (
    ReadWords, READ_AJ, READ_FG, READ_CSH, R_M, R_P, R_NT, R_K, R_WHICH, R_NB, R_X, R_PARAMS, R_MEAN, R_TIMES, R_BASE,
    R_CURVE, R_DST, R_KIND, R_NPARAMS, R_NDST, AJ_STEP, CSH_ALL_CAUSES,
)

#: The output columns of the AJ fit request: the seven table columns, then the five output columns.
comptime AJ_FIT_COLUMNS = 12


# ---------------------------------------------------------------- shared


def survx_check_count(got: Int, n: Int, who: String, name: String, unit: String) raises:
    if got != n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(got) + " values for " + String(n) + " "
                    + unit)


def survx_check_codes(codes: F64P, got: Int, n: Int, who: String) raises:
    """The event codes: one word per subject, each a whole number >= 0 (0 censored, k > 0 the cause)."""
    survx_check_count(got, n, who, "event_observed", "durations")
    if not codes_admissible(codes, n):
        raise Error("ValueError: " + who + ": event_observed must hold whole numbers >= 0 (0 for censored, k > 0 "
                    + "for an event of cause k)")


def survx_check_cause(cause: Float64, causes: List[Float64], who: String) raises -> Float64:
    """The cause of interest: a whole number > 0 among the event codes."""
    var found = False
    for c in range(len(causes)):  # small-loop(the distinct causes: a handful)
        if causes[c] == cause:
            found = True
    if not found:
        raise Error("ValueError: " + who + ": event_of_interest " + String(cause) + " is not among the event codes")
    return cause


@always_inline
def survx_cause_code(cause: Float64) -> Int:
    return Int(cause)


def survx_cause_list(causes: List[Float64]) -> List[Float64]:
    var out = List[Float64](length=len(causes), fill=0.0)
    for c in range(len(causes)):  # small-loop(the distinct causes: a handful)
        out[c] = causes[c]
    return out^


def survx_check_subjects(rows: Int, cols: Int, who: String) raises:
    if cols < 1:
        raise Error("ValueError: " + who + ": X must hold at least one covariate (column)")
    if rows < 2:
        raise Error("ValueError: " + who + ": X must hold at least two subjects")


def survx_check_columns(cols: Int, p: Int, who: String) raises:
    if cols != p:
        raise Error("ValueError: " + who + ": X has " + String(cols) + " columns; the model was fitted on "
                    + String(p))


def survx_sorted_times(given: F64P, n: Int, who: String, name: String) raises -> List[Float64]:
    if n < 1:
        raise Error("ValueError: " + who + ": " + name + " must hold at least one time")
    return km_sorted(given, n)


def survx_words_copy(fitted: F64P, n: Int) -> List[Float64]:
    """Fitted words (the timeline, already ascending; the causes), one copy."""
    var out = List[Float64](length=max(n, 1), fill=0.0)
    unsafe_memcpy(dest=out.unsafe_ptr(), src=fitted, count=n)
    if n < 1:
        return List[Float64]()
    return out^


def survx_read_result(var values: List[Float64], count: Int) -> List[Float64]:
    """The read's words, or none when the read wrote no word (its room holds one placeholder word)."""
    if count < 1:
        return List[Float64]()
    return values^


# ---------------------------------------------------------------- Aalen-Johansen


def aj_check_jitter(jitter: Float64) raises:
    # jitter_level and seed: accepted and fixed (ties are handled exactly, nothing is drawn: survx/aj.mojo)
    if not (jitter >= 0.0):
        raise Error("ValueError: AalenJohansenFitter: jitter_level must be non-negative")


def aj_check_count(n: Int) raises:
    if n < 1:
        raise Error("ValueError: AalenJohansenFitter: durations must hold at least one subject")


def aj_check_entry(entry: F64P, got: Int, dur: F64P, n: Int) raises:
    survx_check_count(got, n, "AalenJohansenFitter", "entry", "durations")
    if any_after(entry, dur, n):
        raise Error("ValueError: AalenJohansenFitter: an entry time is after its duration")


@fieldwise_init
struct AjFitPlan(ImplicitlyCopyable, Movable):
    """The room of the AJ fit request on the GPU image: the most table rows there can be (every duration and entry
    key distinct) and the output timeline's."""
    var n: Int
    var has_entry: Bool
    var n_timeline: Int
    var cap: Int
    var m_cap: Int


def aj_fit_plan(n: Int, has_entry: Bool, n_timeline: Int) -> AjFitPlan:
    var cap = n + (n if has_entry else 1)
    var m_cap = n_timeline if n_timeline > 0 else cap
    return AjFitPlan(n, has_entry, n_timeline, cap, m_cap)


def aj_fit_columns(plan: AjFitPlan) -> List[List[Float64]]:
    var cols = List[List[Float64]]()
    for c in range(AJ_FIT_COLUMNS):  # driver-loop: the seven table columns, then the five output columns
        cols.append(List[Float64](length=max(plan.cap if c < 7 else plan.m_cap, 1), fill=0.0))
    return cols^


def aj_fit_words(plan: AjFitPlan, dur: F64P, codes: F64P, wt: F64P, entry: F64P, cause: Float64, timeline: F64P,
                 alpha: Float64, cols: List[List[Float64]], scalars: Int) -> List[Int]:
    var words = List[Int](length=AJW_LEN, fill=0)
    words[AJW_OP] = RUN_AJ_FIT
    words[AJW_N] = plan.n
    words[AJW_HAS_ENTRY] = 1 if plan.has_entry else 0
    words[AJW_DUR] = Int(dur)
    words[AJW_CODES] = Int(codes)
    words[AJW_WT] = Int(wt)
    words[AJW_ENTRY] = Int(entry)
    words[AJW_CAUSE] = Int(bitcast[DType.int64](cause))
    words[AJW_TIMELINE] = Int(timeline)
    words[AJW_NT] = plan.n_timeline
    words[AJW_ALPHA] = Int(bitcast[DType.int64](alpha))
    for c in range(AJ_FIT_COLUMNS):  # driver-loop: the twelve output columns' addresses
        words[AJW_TIMES + c] = Int(cols[c].unsafe_ptr())
    words[AJW_OSCALARS] = scalars
    return words^


@always_inline
def aj_out_rows(t_count: Int, n_timeline: Int) -> Int:
    """The rows of the published curve: the table's times, or the caller's timeline."""
    return t_count if n_timeline == 0 else n_timeline


@always_inline
def aj_at_empty(n_x: Int, scalar: Bool) -> Bool:
    return n_x < 1 and not scalar


def aj_read_words(times: Int, count: Int, curve: Int, xs: Int, n_x: Int, dst: Int,
                  kind: Int = AJ_STEP) -> ReadWords:
    """The AJ read request (survx/reads.mojo READ_AJ): n_x read times over the fitted curve of `count` times, read as
    `kind` says. `xs`: host float64 words, or on a GPU column THE FOLD X WORD of a slot that holds the times."""
    var words = ReadWords(READ_AJ)
    words.set(R_KIND, kind)
    words.set(R_M, n_x)
    words.set(R_NB, count)
    words.set(R_BASE, times)
    words.set(R_CURVE, curve)
    words.set(R_TIMES, xs)
    words.set(R_DST, dst)
    words.set(R_NDST, n_x)
    return words^


# ---------------------------------------------------------------- Fine-Gray


def fg_check_durations(dur: F64P, got: Int, n: Int) raises:
    survx_check_count(got, n, "FineGrayFitter", "durations", "rows")
    if any_not_positive(dur, n):
        raise Error("ValueError: FineGrayFitter: durations must be positive")


def fg_rows_words(n: Int, p: Int, dur: F64P, codes: F64P, wt: F64P, x: F64P, cause: Float64, cap: Int,
                  rows: FgRows, scalars: Int) -> List[Int]:
    """The Fine-Gray rows request (survx/finegray.mojo FGW_*) with room for `cap` rows in `rows`."""
    var words = List[Int](length=FGW_LEN, fill=0)
    words[FGW_OP] = RUN_FG_ROWS
    words[FGW_N] = n
    words[FGW_P] = p
    words[FGW_DUR] = Int(dur)
    words[FGW_CODES] = Int(codes)
    words[FGW_WT] = Int(wt)
    words[FGW_X] = Int(x)
    words[FGW_CAUSE] = Int(bitcast[DType.int64](cause))
    words[FGW_CAP] = cap
    words[FGW_OX] = Int(rows.x.unsafe_ptr())
    words[FGW_OSTART] = Int(rows.start.unsafe_ptr())
    words[FGW_OSTOP] = Int(rows.stop.unsafe_ptr())
    words[FGW_OSTATUS] = Int(rows.status.unsafe_ptr())
    words[FGW_OWEIGHT] = Int(rows.weight.unsafe_ptr())
    words[FGW_OSUBJECT] = Int(rows.subject.unsafe_ptr())
    words[FGW_OSCALARS] = scalars
    return words^


def fg_rows_take(mut rows: FgRows, scalars: List[Float64], cap: Int) -> Int:
    """0 when the expansion fitted its room (`rows` takes the count, the last time and the jumps), else the exact
    room it needs (more than `cap`)."""
    var count = Int(scalars[0])
    if count <= cap:
        rows.count = count
        rows.t_max = scalars[1]
        rows.jumps = Int(scalars[2])
        return 0
    return count


def fg_read_words(m: Int, p: Int, nt: Int, nb: Int, x: Int, params: Int, mean: Int, times: Int, base: Int, curve: Int,
                  dst: Int) -> ReadWords:
    """The Fine-Gray read request (survx/reads.mojo READ_FG): nt x m words."""
    var words = ReadWords(READ_FG)
    words.set(R_M, m)
    words.set(R_P, p)
    words.set(R_NT, nt)
    words.set(R_NB, nb)
    words.set(R_X, x)
    words.set(R_PARAMS, params)
    words.set(R_NPARAMS, p)
    words.set(R_MEAN, mean)
    words.set(R_TIMES, times)
    words.set(R_BASE, base)
    words.set(R_CURVE, curve)
    words.set(R_DST, dst)
    words.set(R_NDST, nt * m)
    return words^


# ---------------------------------------------------------------- cause-specific Cox


def cs_check_causes(k_count: Int) raises:
    if k_count < 1:
        raise Error("ValueError: CauseSpecificCoxFitter: event_observed holds no event (every code is 0)")


def cs_check_entry(entry: F64P, got: Int, dur: F64P, n: Int) raises:
    survx_check_count(got, n, "CauseSpecificCoxFitter", "entry", "rows")
    if any_at_or_after(entry, dur, n):
        raise Error("ValueError: CauseSpecificCoxFitter: every entry time must be before its duration")


def cs_check_fitted(got: F64P, se: F64P, p: Int, who: String) raises:
    """One cause's fitted coefficients, then standard errors, refused when any is NaN or infinite, in the words the
    door's read-back of `params_` / `standard_errors_` (bindings/survival_unpack.mojo `_vec`) raised (lane
    typed-core-L9 wave 6: the door now takes them from the Cox PACK's summary instead of reading them back)."""
    if not host_all_finite_f64(got, p):
        raise Error("ValueError: " + who + ": params_ must be finite (NaN or infinity found)")
    if not host_all_finite_f64(se, p):
        raise Error("ValueError: " + who + ": standard_errors_ must be finite (NaN or infinity found)")


def cs_take_cause(mut params: List[Float64], mut errors: List[Float64], c: Int, p: Int, got: F64P, se: F64P):
    """Cause c's fitted coefficients and standard errors into row c of the K x p tables."""
    for j in range(p):  # small-loop(p: the cause's coefficients)
        params[c * p + j] = got[j]
        errors[c * p + j] = se[j]


def csh_which(causes: List[Float64], cause: Float64) -> Int:
    """The index of the (checked) cause of interest among the fitted causes."""
    var which = 0
    for c in range(len(causes)):  # small-loop(the distinct causes: a handful)
        if causes[c] == cause:
            which = c
    return which


@always_inline
def csh_blocks(k_count: Int, which: Int) -> Int:
    """The (n_times, n_rows) blocks of the read: every cause for CSH_ALL_CAUSES, else one."""
    return k_count if which == CSH_ALL_CAUSES else 1


def csh_take_cause(mut params: List[Float64], mut hazard: List[Float64], c: Int, p: Int, u_count: Int, got: F64P,
                   got_n: Int, hz: F64P, hz_n: Int) raises:
    """Cause c's fitted coefficients and baseline hazard into row c of the K x p and K x U tables."""
    if got_n != p or hz_n != u_count:
        raise Error("ValueError: CauseSpecificCoxFitter: the fitted models do not share one baseline grid")
    for j in range(p):  # small-loop(p: the cause's coefficients)
        params[c * p + j] = got[j]
    for u in range(u_count):  # small-loop(the cause's baseline hazard: a copy into the K x U table)
        hazard[c * u_count + u] = hz[u]


def csh_read_words(m: Int, p: Int, nt: Int, k_count: Int, which: Int, u_count: Int, x: Int, mean: Int, params: Int,
                   base: Int, hazard: Int, times: Int, dst: Int) -> ReadWords:
    """The cause-specific read request (survx/reads.mojo READ_CSH): csh_blocks x nt x m words."""
    var words = ReadWords(READ_CSH)
    words.set(R_M, m)
    words.set(R_P, p)
    words.set(R_NT, nt)
    words.set(R_K, k_count)
    words.set(R_WHICH, which)
    words.set(R_NB, u_count)
    words.set(R_X, x)
    words.set(R_MEAN, mean)
    words.set(R_PARAMS, params)
    words.set(R_NPARAMS, k_count * p)
    words.set(R_BASE, base)
    words.set(R_CURVE, hazard)
    words.set(R_TIMES, times)
    words.set(R_DST, dst)
    words.set(R_NDST, csh_blocks(k_count, which) * nt * m)
    return words^
