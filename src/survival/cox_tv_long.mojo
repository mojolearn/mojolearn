# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LONG START-STOP TABLE (lane NEW-BIOMED, 2026-12-06): lifelines' `to_long_format` and
`add_covariate_to_timeline` (lifelines.utils), the two helpers that turn a baseline table and a table of covariate
changes into the (start, stop] rows a time-varying Cox fit reads (survival/cox_tv.mojo).

  to_long_format(df, duration_col)          every subject's one interval (0, duration]: start = 0, stop = duration
  add_covariate_to_timeline(long_form, cv, id_col, duration_col, event_col, start_col, stop_col, add_enum,
                            overwrite, cumulative_sum, cumulative_sum_prefix, delay)
                                            each subject's intervals split at the times its covariates change

THE SPLIT, per subject (one subject per host task item; the subjects are independent units):
  - the BREAKPOINTS are the starts of the subject's base rows and the times of its covariate changes (cv times plus
    `delay`) strictly inside (first start, final stop); equal times are one breakpoint;
  - each breakpoint b_j opens the interval (b_j, b_{j+1}], the last one (b_last, final stop];
  - the base columns of an interval are those of the latest base row starting at or before b_j; its start, stop and
    event columns are rewritten: the event is the subject's final event (its last base row's) on the LAST interval
    only, 0 on every other one (lifelines' `expand`);
  - the covariates of an interval are those of the latest change at or before b_j (a change before entry holds from
    entry), NaN before the first change; with cumulative_sum the running sums of the changes (0 before the first);
  - a change whose values equal the subject's previous change adds no breakpoint (lifelines'
    `remove_redundant_rows`), except with cumulative_sum; a change row holding a NaN is dropped (lifelines'
    `cv.dropna()`); `add_enum` numbers the intervals 1, 2, ... per subject.
DIFFERENCES FROM lifelines 0.30, each where lifelines writes rows its own fitter refuses or that depend on the row
order of other subjects: (1) a change at or after the final stop adds no interval (lifelines' `.loc[:final_stop]`
keeps one AT the stop, a zero-length interval carrying the event, which CoxTimeVaryingFitter then refuses as a
death on the day of entry); (2) a change before entry opens no row (lifelines opens rows before the subject's
first start): a new covariate holds it from entry, and a shared name (below) has the base row's value there, as in lifelines'
row at entry; (3) a redundant change is judged against the same subject's previous change (lifelines compares with
the previous row of the whole sorted table, across subjects). With a base from `to_long_format` and changes inside
(0, duration) the rows are lifelines' rows.
THE COLUMNS (the C form has positions, not names): the output's base block is the long table's columns in their
order; the covariates block is the change table's value columns in their order. `cv_cols` says which column of the long table has
the name of each change column (its position, as id_col and the others are given; -1: none has, a new covariate).
THE REPLACEMENT (overwrite=True with cv_cols; lane w1061): for a shared name both blocks hold lifelines'
`cv.combine_first(df)`, filled forward: at each breakpoint the change that falls there, else the value of the base row that
starts there, else (that value is NaN) the interval before's. So a change holds until the next change or the next base row,
whichever comes first. Without cv_cols nothing is shared: the covariates block holds the changes and the base columns are as given.
THE SUM (overwrite=False; lane w1047): without cv_cols the names are the places, column j of
the change values the j-th covariate column of the long table (its columns besides id, start, stop and event). For a shared name
both blocks hold the sum, as lifelines' `cv.combine(df, s1 + s2, fill_value=0)` forms it: at each breakpoint the base value of a
base row that starts there, else 0, plus the change that falls there, else 0. So a base column is 0 on an interval only a change
opens, and a change is not carried past the next base row, exactly as there; a new covariate is carried on, as with
overwrite=True. With cumulative_sum lifelines renames the change columns, so nothing is shared.

COST: one stable parallel sort of each table, two passes over the subjects (count, fill) across the host cores and
one exclusive prefix over the subjects (serial by nature: each subject's first output row is the sum of the counts
before it; O(subjects), integer). No module state.
BOTH COLUMNS (lane gpu-gaps, 2026-12-08): the per-change and per-subject bodies (`timeline_clean_body`,
`timeline_range_body`, `timeline_subject_rows`, `timeline_subject_fill`) take binary64 words, and
survival/cox_tv_long_device.mojo runs them on the device (one change row or subject per thread) for the GPU
column. The words are the float64 bodies' (the same IEEE comparisons, sums and copies; the NaN before a first
change is survival/common.mojo's canonical NaN word).
"""
from std.math import nan
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, I32P, WP, tasks_for, sort_ids, SURV_NAN_WORD
from survival.cox import stable_by_code
from survival.cox_tv import encode_codes
from survival.w64 import WP64, IP32, BP8, W_ZERO, W_ONE, wadd, wsub, wlt, wle, weq, wint, wp, ip, bp, f2w

#: what `timeline_subject_fill` does with a change column that has a base column's name: nothing is shared, THE SUM, THE REPLACEMENT
comptime TL_APART = 0
comptime TL_ADDS = 1
comptime TL_REPLACES = 2

comptime _DELAY_TEXT = "ValueError: delay parameter must be equal to or greater than 0"


def to_long_format_columns(duration: F64P, n: Int, start_dst: F64P, stop_dst: F64P):
    """lifelines `to_long_format`: start = 0 and stop = the duration of every row, across the host cores."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def fill(unit: Int) {imm n, imm chunk, imm duration, imm start_dst, imm stop_dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            start_dst[unsafe_offset=i] = 0.0
            stop_dst[unsafe_offset=i] = duration[unsafe_offset=i]

    if n > 0:
        host_parallelize(fill, units)


struct Timeline(Movable):
    """The split table: `rows` intervals, the base block (rows x c), the covariates block (rows x q) and the
    interval numbers (rows)."""
    var rows: Int
    var base: List[Float64]
    var covariates: List[Float64]
    var enum: List[Float64]

    def __init__(out self):
        self.rows = 0
        self.base = List[Float64]()
        self.covariates = List[Float64]()
        self.enum = List[Float64]()


#: an Int word pointer at a host or device address (the orders, ranges, kept rows and offsets the bodies read)
comptime IXP = MutPointer[Int, MutAnyOrigin]


@always_inline
def ixp(addr: Int) -> IXP:
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _same_values(cv: WP64, q: Int, a: Int, b: Int) -> Bool:
    for j in range(q):  # the change's value columns
        if not weq(cv[unsafe_offset=a * q + j], cv[unsafe_offset=b * q + j]):
            return False
    return True


@always_inline
def timeline_clean_body(r: Int, q: Int, cv_id: WP64, cv_time: WP64, cv_values: WP64, delay: UInt64, keep: BP8,
                        shifted: WP64):
    """Change row r: kept when it holds no NaN (lifelines' cv.dropna()), its time plus the delay."""
    var ok = weq(cv_id[unsafe_offset=r], cv_id[unsafe_offset=r]) and weq(cv_time[unsafe_offset=r], cv_time[unsafe_offset=r])
    for j in range(q):  # the row's values
        var v = cv_values[unsafe_offset=r * q + j]
        if not weq(v, v):
            ok = False
    keep[unsafe_offset=r] = Int8(1) if ok else Int8(0)
    shifted[unsafe_offset=r] = wadd(cv_time[unsafe_offset=r], delay)


@always_inline
def timeline_range_body(q: Int, n: Int, order: IXP, codes: IP32, ranges: IXP):
    """Sorted position q (rows sorted by code): it starts or ends its code's [lo, hi) range in `ranges` (2 words a
    code)."""
    var c = Int(codes[unsafe_offset=order[unsafe_offset=q]])
    if q == 0 or Int(codes[unsafe_offset=order[unsafe_offset=q - 1]]) != c:
        ranges[unsafe_offset=2 * c] = q
    if q == n - 1 or Int(codes[unsafe_offset=order[unsafe_offset=q + 1]]) != c:
        ranges[unsafe_offset=2 * c + 1] = q + 1


def _ranges(order: List[Int], codes: I32P, k: Int) -> List[Int]:
    """For each code, its [lo, hi) range in `order` (rows sorted by code), -1 / -1 when absent: 2k words. One pass
    across the host cores (a sorted position starts its code's range when the code differs from the previous one)."""
    var n = len(order)
    var out = List[Int](length=max(2 * k, 2), fill=-1)
    var op = ixp(Int(out.unsafe_ptr()))
    var odp = ixp(Int(order.unsafe_ptr()))
    var cdp = ip(Int(codes))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def mark(unit: Int) {imm n, imm chunk, imm op, imm odp, imm cdp}:
        for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            timeline_range_body(q, n, odp, cdp, op)

    if n > 0:
        host_parallelize(mark, units)
    _ = len(order)
    return out^


def timeline_admit(c: Int, id_col: Int, start_col: Int, stop_col: Int, event_col: Int, delay: Float64) raises:
    """The delay and the four role columns, in lifelines' words (both columns' entries, before any row is read)."""
    if not (delay >= 0.0):
        raise Error(_DELAY_TEXT)
    var roles: List[Int] = [id_col, start_col, stop_col, event_col]
    for r in range(len(roles)):  # small-loop(the four role columns)
        var col = roles[r]
        if col < 0 or col >= c:
            raise Error("IndexError: Missing column in long_form_df (column " + String(col) + " of "
                + String(c) + ")")


def covariate_timeline(base: F64P, n: Int, c: Int, id_col: Int, start_col: Int, stop_col: Int, event_col: Int,
                       cv_id: F64P, cv_time: F64P, cv_values: F64P, m: Int, q: Int, cumulative_sum: Bool,
                       delay: Float64, names: Int = 0, replaces: Bool = False) raises -> Timeline:
    """lifelines `add_covariate_to_timeline` (module note, THE SPLIT): `base` the long table (n x c, row-major
    float64; id, start, stop and event columns by position), the changes as `cv_id`, `cv_time` (m each) and
    `cv_values` (m x q). `names`: the address of `timeline_names`' c words (THE SUM, or with `replaces` THE REPLACEMENT);
    0: nothing is shared."""
    timeline_admit(c, id_col, start_col, stop_col, event_col, delay)
    # the change rows that hold no NaN (lifelines' cv.dropna()), their delayed times
    var keep = List[Int8](length=max(m, 1), fill=Int8(0))
    var shifted = List[Float64](length=max(m, 1), fill=0.0)
    var kp = bp(Int(keep.unsafe_ptr()))
    var shp = wp(Int(shifted.unsafe_ptr()))
    var idw = wp(Int(cv_id))
    var tmw = wp(Int(cv_time))
    var cvw = wp(Int(cv_values))
    var dlw = f2w(delay)
    var m_units = tasks_for(m, m * (q + 2))
    var m_chunk = host_predict_chunk(m, m_units)

    def clean(unit: Int) {imm m, imm q, imm m_chunk, imm idw, imm tmw, imm cvw, imm kp, imm shp, imm dlw}:
        for r in range(unit * m_chunk, min((unit + 1) * m_chunk, m)):  # this task's change rows
            timeline_clean_body(r, q, idw, tmw, cvw, dlw, kp, shp)

    if m > 0:
        host_parallelize(clean, m_units)
    # the subjects: the base ids and the kept change ids coded together (ascending id order)
    var keys = List[Float64](length=max(n + m, 1), fill=0.0)
    for i in range(n):  # small-loop(a gather of the base ids into the key list; one word each)
        keys[i] = base[unsafe_offset=i * c + id_col]
    var kept = List[Int]()
    for r in range(m):  # small-loop(the kept change rows, in table order)
        if keep[r] != 0:
            kept.append(r)
    var mk = len(kept)
    for r in range(mk):  # small-loop(a gather of the kept change ids; one word each)
        keys[n + r] = cv_id[unsafe_offset=kept[r]]
    var coded = encode_codes(F64P(unsafe_from_address=Int(keys.unsafe_ptr())), n + mk)
    var codes = coded[0].copy()
    var k = len(coded[1])
    var cp = I32P(unsafe_from_address=Int(codes.unsafe_ptr()))
    # the base rows by (subject, start), the kept changes by (subject, delayed time): stable sorts
    var starts = List[Float64](length=max(n, 1), fill=0.0)
    for i in range(n):  # small-loop(a gather of the base starts; one word each)
        starts[i] = base[unsafe_offset=i * c + start_col]
    var border = stable_by_code(sort_ids(F64P(unsafe_from_address=Int(starts.unsafe_ptr())), n), cp, k)
    var ctimes = List[Float64](length=max(mk, 1), fill=0.0)
    var ccodes = List[Int32](length=max(mk, 1), fill=Int32(0))
    for r in range(mk):  # small-loop(a gather of the kept changes' times and codes; one word each)
        ctimes[r] = shifted[kept[r]]
        ccodes[r] = codes[n + r]
    var ccp = I32P(unsafe_from_address=Int(ccodes.unsafe_ptr()))
    var corder = stable_by_code(sort_ids(F64P(unsafe_from_address=Int(ctimes.unsafe_ptr())), mk), ccp, k)
    var bran = _ranges(border, cp, k)
    var cran = _ranges(corder, ccp, k)
    # pass 1: each subject's interval count
    var counts = List[Int](length=max(k, 1), fill=0)
    var cnp = WP(unsafe_from_address=Int(counts.unsafe_ptr()))
    var bop = ixp(Int(border.unsafe_ptr()))
    var cop = ixp(Int(corder.unsafe_ptr()))
    var brp = ixp(Int(bran.unsafe_ptr()))
    var crp = ixp(Int(cran.unsafe_ptr()))
    var ctp = wp(Int(ctimes.unsafe_ptr()))
    var kep = ixp(Int(kept.unsafe_ptr()))
    var bw = wp(Int(base))
    var k_units = tasks_for(k, n + mk)
    var k_chunk = host_predict_chunk(k, k_units)

    def count(unit: Int) {imm k, imm k_chunk, imm cnp, imm bop, imm cop, imm brp, imm crp, imm ctp, imm kep,
                          imm bw, imm c, imm start_col, imm stop_col, imm cvw, imm q, imm cumulative_sum}:
        for s in range(unit * k_chunk, min((unit + 1) * k_chunk, k)):  # this task's subjects
            cnp[unsafe_offset=s] = timeline_subject_rows(s, bop, cop, brp, crp, ctp, kep, bw, c, start_col, stop_col, cvw, q,
                                           cumulative_sum)

    if k > 0:
        host_parallelize(count, k_units)
    var offsets = List[Int](length=k + 1, fill=0)
    for s in range(k):  # small-loop(subjects: the exclusive prefix, serial by nature; integer)
        offsets[s + 1] = offsets[s] + counts[s]
    var out = Timeline()
    out.rows = offsets[k]
    out.base = List[Float64](length=max(out.rows * c, 1), fill=0.0)
    out.covariates = List[Float64](length=max(out.rows * q, 1), fill=0.0)
    out.enum = List[Float64](length=max(out.rows, 1), fill=0.0)
    var ofp = WP(unsafe_from_address=Int(offsets.unsafe_ptr()))
    var obp = wp(Int(out.base.unsafe_ptr()))
    var ocp = wp(Int(out.covariates.unsafe_ptr()))
    var oep = wp(Int(out.enum.unsafe_ptr()))
    var namep = wp(names if names != 0 else Int(out.enum.unsafe_ptr()))  # (read by THE SUM and THE REPLACEMENT alone)

    def fill(unit: Int) {imm k, imm k_chunk, imm ofp, imm bop, imm cop, imm brp, imm crp, imm ctp, imm kep,
                         imm bw, imm c, imm start_col, imm stop_col, imm event_col, imm cvw, imm q,
                         imm cumulative_sum, imm obp, imm ocp, imm oep, imm names, imm namep, imm replaces}:
        # one covariates-in-force buffer per task, reset by each subject (lane care-survival: it was allocated per
        # subject)
        var current = List[UInt64](length=max(q, 1), fill=W_ZERO)
        var cur = wp(Int(current.unsafe_ptr()))
        if names != 0 and replaces:
            for s in range(unit * k_chunk, min((unit + 1) * k_chunk, k)):  # this task's subjects
                timeline_subject_fill[TL_REPLACES](s, ofp[unsafe_offset=s], bop, cop, brp, crp, ctp, kep, bw, c, start_col,
                                                   stop_col, event_col, cvw, q, cumulative_sum, obp, ocp, oep, cur, namep)
            _ = len(current)
            return
        if names != 0:
            for s in range(unit * k_chunk, min((unit + 1) * k_chunk, k)):  # this task's subjects
                timeline_subject_fill[TL_ADDS](s, ofp[unsafe_offset=s], bop, cop, brp, crp, ctp, kep, bw, c, start_col, stop_col,
                                            event_col, cvw, q, cumulative_sum, obp, ocp, oep, cur, namep)
            _ = len(current)
            return
        for s in range(unit * k_chunk, min((unit + 1) * k_chunk, k)):  # this task's subjects
            timeline_subject_fill(s, ofp[unsafe_offset=s], bop, cop, brp, crp, ctp, kep, bw, c, start_col, stop_col, event_col,
                                  cvw, q, cumulative_sum, obp, ocp, oep, cur, namep)
        _ = len(current)

    if k > 0:
        host_parallelize(fill, k_units)
    _ = len(keep)
    _ = len(shifted)
    _ = len(keys)
    _ = len(codes)
    _ = len(starts)
    _ = len(ctimes)
    _ = len(ccodes)
    _ = len(border)
    _ = len(corder)
    _ = len(bran)
    _ = len(cran)
    _ = len(kept)
    _ = len(counts)
    _ = len(offsets)
    return out^


@always_inline
def timeline_subject_rows(s: Int, bop: IXP, cop: IXP, brp: IXP, crp: IXP, ctp: WP64, kep: IXP, base: WP64, c: Int,
                          start_col: Int, stop_col: Int, cv_values: WP64, q: Int, cumulative_sum: Bool) -> Int:
    """Subject s's interval count (THE SPLIT): its base rows' distinct starts and its non-redundant change times
    strictly inside (first start, final stop), merged. 0 for a subject with no base row (lifelines groups the long
    table). Over binary64 words (lane gpu-gaps: one body for the host and the device column; the same IEEE
    comparisons and operations as the float64 body it replaces)."""
    var b0 = brp[unsafe_offset=2 * s]
    var b1 = brp[unsafe_offset=2 * s + 1]
    if b0 < 0:
        return 0
    var first = base[unsafe_offset=bop[unsafe_offset=b0] * c + start_col]
    var final = base[unsafe_offset=bop[unsafe_offset=b1 - 1] * c + stop_col]
    var c0 = crp[unsafe_offset=2 * s]
    var c1 = crp[unsafe_offset=2 * s + 1]
    var count = 0
    var bi = b0
    var ci = c0 if c0 >= 0 else 0
    var ce = c1 if c0 >= 0 else 0
    var last = wsub(first, W_ONE)
    var have_last = False
    var prev_change = -1
    while bi < b1 or ci < ce:  # the merge of the subject's base starts and change times (ascending)
        var tb = base[unsafe_offset=bop[unsafe_offset=bi] * c + start_col] if bi < b1 else final
        var tc = final
        var take_change = False
        if ci < ce:
            tc = ctp[unsafe_offset=cop[unsafe_offset=ci]]
            take_change = bi >= b1 or wlt(tc, tb)
        var t: UInt64
        if take_change:
            var r = kep[unsafe_offset=cop[unsafe_offset=ci]]
            var redundant = (not cumulative_sum) and prev_change >= 0 and _same_values(cv_values, q, prev_change, r)
            prev_change = r
            ci += 1
            if redundant or not (wlt(first, tc) and wlt(tc, final)):
                continue
            t = tc
        else:
            t = tb
            bi += 1
        if have_last and weq(t, last):
            continue
        count += 1
        last = t
        have_last = True
    return count


@always_inline
def _timeline_add(row: Int, c: Int, q: Int, names: WP64, base: WP64, base_row: Int, starts: Bool, changes: Bool,
                  current: WP64, obp: WP64, ocp: WP64):
    """Output row `row` with overwrite=False (THE SUM, lane w1047): each covariate column of the long table is its value where a
    base row starts at the row's start (`starts`: base row `base_row`), else 0, plus the change value of the same name
    (`names`: `timeline_names`) where a change falls there (`changes`), else 0; a NaN counts 0."""
    for col in range(c):  # the long table's columns
        var named = Int(names[unsafe_offset=col])
        if named == 0:  # id, start, stop or event
            continue
        var value = base[unsafe_offset=base_row * c + col] if starts else W_ZERO
        if not weq(value, value):
            value = W_ZERO
        if named > 1:
            var change = current[unsafe_offset=named - 2]
            if changes and weq(change, change):
                value = wadd(value, change)
            ocp[unsafe_offset=row * q + named - 2] = value
        obp[unsafe_offset=row * c + col] = value


@always_inline
def _timeline_replace(row: Int, c: Int, q: Int, names: WP64, base: WP64, base_row: Int, starts: Bool, changes: Bool,
                      carries: Bool, current: WP64, obp: WP64, ocp: WP64):
    """Output row `row` with overwrite=True and cv_cols (THE REPLACEMENT, lane w1061): each column a change column names is the
    change where one falls at the row's start (`changes`), else the value of the base row that starts there (`starts`), else,
    with an interval before it (`carries`: of a subject that has changes), that interval's."""
    for col in range(c):  # the long table's columns
        var named = Int(names[unsafe_offset=col])
        if named < 2:  # no change column has this name
            continue
        var value = base[unsafe_offset=base_row * c + col]
        if changes:
            value = current[unsafe_offset=named - 2]
        elif carries and not (starts and weq(value, value)):
            value = obp[unsafe_offset=(row - 1) * c + col]
        ocp[unsafe_offset=row * q + named - 2] = value
        obp[unsafe_offset=row * c + col] = value


@always_inline
def _timeline_share[SHARES: Int](row: Int, c: Int, q: Int, names: WP64, base: WP64, base_row: Int, starts: Bool, changes: Bool,
                                 carries: Bool, current: WP64, obp: WP64, ocp: WP64):
    """The shared names' values of output row `row`: THE SUM or THE REPLACEMENT."""
    comptime if SHARES == TL_ADDS:
        _timeline_add(row, c, q, names, base, base_row, starts, changes, current, obp, ocp)
    else:
        _timeline_replace(row, c, q, names, base, base_row, starts, changes, carries, current, obp, ocp)


def timeline_names(c: Int, id_col: Int, start_col: Int, stop_col: Int, event_col: Int, q: Int, cumulative_sum: Bool,
                   given: List[Float64]) raises -> List[UInt64]:
    """The names, one word a column of the long table: 0 id, start, stop or event; 1 a covariate no change column shares;
    2 + j the one that has change column j's name. `given`: cv_cols, a position (or -1) for each change column; empty: the
    places (THE SUM's). Once per call that shares names."""
    var names = List[UInt64](length=max(c, 1), fill=UInt64(1))
    for col in range(c):  # small-loop(the long table's columns)
        if col == id_col or col == start_col or col == stop_col or col == event_col:
            names[col] = 0
    if len(given) > 0:
        if len(given) != q:
            raise Error("ValueError: add_covariate_to_timeline: cv_cols has " + String(len(given)) + " positions for "
                + String(q) + " columns of cv_values")
        for j in range(q):  # small-loop(the change columns)
            if given[j] == -1.0:
                continue
            if not (given[j] >= 0.0 and given[j] < Float64(c)) or Float64(Int(given[j])) != given[j]:
                raise Error("IndexError: add_covariate_to_timeline: cv_cols must hold column positions of long_form, or -1")
            if names[Int(given[j])] != 1:
                raise Error("ValueError: add_covariate_to_timeline: cv_cols names column " + String(Int(given[j]))
                    + " twice, or it is the id, start, stop or event column")
            names[Int(given[j])] = UInt64(2 + j)
    else:
        var j = 0
        for col in range(c):  # small-loop(the long table's columns)
            if names[col] == 1 and j < q:
                names[col] = UInt64(2 + j)
                j += 1
        if j < q and not cumulative_sum:
            raise Error("ValueError: add_covariate_to_timeline: overwrite=False adds each column of cv_values to the covariate"
                + " column of long_form in the same place, or the one cv_cols names; cv_values has " + String(q)
                + " columns and long_form " + String(j) + " covariates")
    if cumulative_sum:  # the running sums have names of their own
        for col in range(c):  # small-loop(the long table's columns)
            names[col] = min(names[col], UInt64(1))
    return names^


@always_inline
def timeline_subject_fill[SHARES: Int = TL_APART](
        s: Int, at: Int, bop: IXP, cop: IXP, brp: IXP, crp: IXP, ctp: WP64, kep: IXP, base: WP64,
        c: Int, start_col: Int, stop_col: Int, event_col: Int, cv_values: WP64, q: Int,
        cumulative_sum: Bool, obp: WP64, ocp: WP64, oep: WP64, current: WP64, names: WP64):
    """Subject s's intervals into output rows at, at + 1, ... (THE SPLIT), in the order `timeline_subject_rows`
    counts. `current`: the calling task's (or device thread's) q-word buffer of the covariates in force, reset here.
    Over binary64 words (one body for both columns, lane gpu-gaps). SHARES: TL_ADDS (THE SUM) or TL_REPLACES (THE REPLACEMENT),
    which alone read `names`."""
    var b0 = brp[unsafe_offset=2 * s]
    var b1 = brp[unsafe_offset=2 * s + 1]
    if b0 < 0:
        return
    var first = base[unsafe_offset=bop[unsafe_offset=b0] * c + start_col]
    var final_row = bop[unsafe_offset=b1 - 1]
    var final = base[unsafe_offset=final_row * c + stop_col]
    var final_event = base[unsafe_offset=final_row * c + event_col]
    var c0 = crp[unsafe_offset=2 * s]
    var c1 = crp[unsafe_offset=2 * s + 1]
    var bi = b0
    var ci = c0 if c0 >= 0 else 0
    var ce = c1 if c0 >= 0 else 0
    var row = at - 1
    var last = wsub(first, W_ONE)
    var have_last = False
    var in_force_base = bop[unsafe_offset=b0]
    var prev_change = -1
    var starts = False  # (SHARES) a base row starts at the open interval's start
    var changes = False  # (SHARES) a change falls there
    # the covariates in force: NaN (or 0 with cumulative_sum) before the first change
    var before = W_ZERO if cumulative_sum else SURV_NAN_WORD
    for j in range(q):  # the subject's starting values
        current[unsafe_offset=j] = before
    while bi < b1 or ci < ce:  # the same merge as `timeline_subject_rows`
        var tb = base[unsafe_offset=bop[unsafe_offset=bi] * c + start_col] if bi < b1 else final
        var tc = final
        var take_change = False
        if ci < ce:
            tc = ctp[unsafe_offset=cop[unsafe_offset=ci]]
            take_change = bi >= b1 or wlt(tc, tb)
        var t: UInt64
        if take_change:
            var r = kep[unsafe_offset=cop[unsafe_offset=ci]]
            var redundant = (not cumulative_sum) and prev_change >= 0 and _same_values(cv_values, q, prev_change, r)
            prev_change = r
            ci += 1
            if not redundant:
                for j in range(q):  # the change's values (its running sums with cumulative_sum)
                    if cumulative_sum:
                        current[unsafe_offset=j] = wadd(current[unsafe_offset=j], cv_values[unsafe_offset=r * q + j])
                    else:
                        current[unsafe_offset=j] = cv_values[unsafe_offset=r * q + j]
            if redundant or not (wlt(first, tc) and wlt(tc, final)):
                # a change at or before entry still holds from entry: its values are already in `current`; the
                # open interval (if any) carries them only from its next breakpoint, as lifelines' forward fill
                if not redundant and wle(tc, first) and row >= at:
                    for j in range(q):  # the first interval takes a change made at or before entry
                        ocp[unsafe_offset=row * q + j] = current[unsafe_offset=j]
                    comptime if SHARES != TL_APART:
                        changes = True
                        _timeline_share[SHARES](row, c, q, names, base, in_force_base, starts, True, False, current, obp, ocp)
                continue
            t = tc
        else:
            t = tb
            in_force_base = bop[unsafe_offset=bi]
            bi += 1
        if have_last and weq(t, last):
            # a base start equal to a change time: one breakpoint; the base row now in force refreshes the copy
            for col in range(c):  # the base row's columns
                obp[unsafe_offset=row * c + col] = base[unsafe_offset=in_force_base * c + col]
            obp[unsafe_offset=row * c + start_col] = t
            obp[unsafe_offset=row * c + event_col] = W_ZERO
            for j in range(q):  # the covariates in force after this time's change
                ocp[unsafe_offset=row * q + j] = current[unsafe_offset=j]
            comptime if SHARES != TL_APART:
                starts = starts or not take_change
                changes = changes or take_change
                _timeline_share[SHARES](row, c, q, names, base, in_force_base, starts, changes, row > at and c0 >= 0, current,
                                        obp, ocp)
            continue
        # close the previous interval at t, open (t, next]
        if row >= at:
            obp[unsafe_offset=row * c + stop_col] = t
        row += 1
        for col in range(c):  # the base row in force
            obp[unsafe_offset=row * c + col] = base[unsafe_offset=in_force_base * c + col]
        obp[unsafe_offset=row * c + start_col] = t
        obp[unsafe_offset=row * c + event_col] = W_ZERO
        for j in range(q):  # the covariates in force
            ocp[unsafe_offset=row * q + j] = current[unsafe_offset=j]
        comptime if SHARES != TL_APART:
            starts = not take_change
            changes = take_change  # (one before entry does not reach the base row's own value at entry)
            _timeline_share[SHARES](row, c, q, names, base, in_force_base, starts, changes, row > at and c0 >= 0, current, obp,
                                    ocp)
        oep[unsafe_offset=row] = wint(row - at + 1)
        last = t
        have_last = True
    if row >= at:
        obp[unsafe_offset=row * c + stop_col] = final
        obp[unsafe_offset=row * c + event_col] = final_event
