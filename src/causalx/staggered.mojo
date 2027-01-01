# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""STAGGERED ADOPTION: Callaway and Sant'Anna's (2021) group-time effects of a balanced panel (lane w1363, 2026-12-31), and through
causalx/covariates.mojo those given covariates (lane w1397). Cohort g is the units treated first at time g; ATT(g, t) is how much more its outcome moved from a base time to t than
that of units not treated:

    ATT(g, t) = mean over cohort g of (Y_t - Y_base) - mean over the controls of (Y_t - Y_base)

the controls the units never treated, or also those not yet treated by the later of t and the base time. The base time is the last one
before g (`universal`), or for a time before the treatment the one just before it (`varying`). `anticipation` moves both back.

ALL CELLS AT ONCE. With N units, c cells and the weights W[i, j] = 1 / n_g for a unit of the cell's cohort, -1 / n_c for a control of it,
ATT = the column sums of W o D, D the differences. Unit i's influence on cell j is N W[i, j] (D[i, j] - its own side's mean), whose
products make the covariance, and standard errors are roots of its diagonal over N^2. An average of cells with weights that are made of
the cohorts' shares moves with those shares too: its influence has one more term, sum_j h_j (1[i in g_j] - p_j) with h_j = (ATT_j -
average) / (sum of the shares).

THE HOST reads the cohorts and the times, a number each, and makes the list of cells: the model's structure. CARE: once a fit; no loop
over units. State: none. Unsafe memory operations: none."""
from causalx.covariates import cv_all
from causalx.groups import cx_counts, cx_groups
from causalx.iv import cx_pvalues
from causalx.panel import cx_indicators
from causalx.steps import cx_errors, cx_field, cx_numbers, cx_ones, cx_product, cx_refused
from checks.numerics import pinned_mul_f64
from decomposition.planar_kit import MxIntPtr, mx_rows
from decomposition.tri_wave_run import Planar
from dmd.steps import dm_matrix as cx_matrix, dm_words as cx_words
from x_decomp.linalg_ops_kit_run import (
    F32_INDEX_MAX, LinKit, OP_ABS, OP_ADD, OP_DIV, OP_LE, OP_MUL, OP_SCALE, OP_SELECT, OP_SUB,
)

comptime ST_NEVER = 0
comptime ST_NOT_YET = 1
comptime ST_VARYING = 0
comptime ST_UNIVERSAL = 1


struct StaggeredMade(Movable):
    """The cells, a number each: their cohort, time, effect and standard error; then the averages."""
    var cohorts: List[Float64]
    var times: List[Float64]
    var att: Int
    var errors: Int
    #: each unit's influence on each cell, (N, c)
    var influence: Int
    #: the averages: of all cells from the treatment on, and by relative time, by cohort and by time (the names, then the numbers)
    var overall: Int
    var overall_error: Int
    var names: List[List[Float64]]
    var effects: List[Int]
    var effect_errors: List[Int]
    #: given a gradient in the effects: those in y (n, 1) and in the covariates (n, k), in the rows' own order; else -1
    var in_y: Int
    var in_x: Int

    def __init__(out self):
        self.in_y = -1
        self.in_x = -1
        self.cohorts = List[Float64]()
        self.times = List[Float64]()
        self.att = -1
        self.errors = -1
        self.influence = -1
        self.overall = -1
        self.overall_error = -1
        self.names = List[List[Float64]]()
        self.effects = List[Int]()
        self.effect_errors = List[Int]()


struct _Cells(Movable):
    """The list of cells (g, t, base), by their places among the times, and each cohort's."""
    var cohort: List[Int]
    var at: List[Float32]
    var base: List[Float32]
    #: the time by which a control of the cell must not have been treated
    var until: List[Float32]
    var time: List[Float64]

    def __init__(out self):
        self.cohort = List[Int]()
        self.at = List[Float32]()
        self.base = List[Float32]()
        self.until = List[Float32]()
        self.time = List[Float64]()


def _cells(cohorts: List[Float64], times: List[Float32], base: Int, anticipation: Int, who: String) raises -> _Cells:
    """Every cohort at every time that has a base time."""
    var made = _Cells()
    var count = len(times)
    for g in range(len(cohorts)):  # small-loop(the cohorts)
        var start = Float32(cohorts[g])
        var first = 0  # how many times lie before the cohort's treatment, less those it is foreseen in
        while first < count and times[first] < start:  # small-loop(the times)
            first += 1
        first -= anticipation
        if first < 1:
            continue  # (treated from the first time on: no time before it to compare with)
        for t in range(count):  # small-loop(the times)
            var from_ = first - 1
            if base == ST_VARYING and t < first:
                from_ = t - 1
            if from_ < 0 or from_ == t:
                continue
            made.cohort.append(g)
            made.at.append(Float32(t))
            made.base.append(Float32(from_))
            made.until.append(times[min(max(t, from_) + anticipation, count - 1)])
            made.time.append(Float64(times[t]))
    if len(made.cohort) == 0:
        raise cx_refused(who, "no cohort was seen before its treatment")
    return made^


def _averages(mut kit: LinKit, att: List[Float32], influence_of: Int, member: Int, shares: List[Float64], cells: _Cells,
              picks: List[List[Int]], units: Int, mut averages: Int, mut errors: Int) raises:
    """The averages of the lists of cells `picks`, each cell by its cohort's share of the units, with their standard errors. att,
    influence_of (N, c): the cells' effects and influences. member (N, c): 1 where the unit is of the cell's cohort."""
    var c = len(cells.cohort)
    var q = len(picks)
    var by = List[Float32](length=c * q, fill=Float32(0.0))  # the weights, (c, q)
    var move = List[Float32](length=c * q, fill=Float32(0.0))  # h, (c, q)
    var found = List[Float32]()
    for j in range(q):  # small-loop(the averages)
        var total = 0.0
        for i in range(len(picks[j])):  # small-loop(its cells)
            total += shares[cells.cohort[picks[j][i]]]
        var mean = 0.0
        for i in range(len(picks[j])):  # small-loop(its cells)
            var cell = picks[j][i]
            var weight = shares[cells.cohort[cell]] / total
            by[cell * q + j] = Float32(weight)
            mean += pinned_mul_f64(weight, Float64(att[cell]))  # (rounded by itself on every host)
        for i in range(len(picks[j])):  # small-loop(its cells)
            var cell = picks[j][i]
            move[cell * q + j] = Float32((Float64(att[cell]) - mean) / total)
        found.append(Float32(mean))
    var p = List[Float32]()
    for i in range(c):  # small-loop(the cells)
        p.append(Float32(shares[cells.cohort[i]]))
    var weights = cx_matrix(kit, by, c, q)
    var moves = cx_matrix(kit, move, c, q)
    var apart = kit.ew(OP_SUB, member, cx_matrix(kit, p, 1, c))
    var influence = kit.ew(OP_ADD, kit.mm(influence_of, weights), kit.mm(apart, moves))
    averages = cx_matrix(kit, found, 1, q)
    errors = cx_errors(kit, cx_product(kit, influence, 1.0 / (Float64(units) * Float64(units))))


def staggered_fit[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, y: Int, entity: Int, time: Int, cohort: Int, never: Float64, control: Int,
                                base: Int, anticipation: Int, covariates: Int, method: Int, who: String,
                                mut held: List[Planar], given_back: Int = -1) raises -> StaggeredMade:
    """The group-time effects of the module note. y, and the numbers of each row's entity, time and cohort, (n, 1); covariates (n, k),
    -1 none, and CV_*, how they are taken into account. given_back (c, 1): a gradient in the effects, for which the gradients in y and the
    covariates are made and nothing beside them."""
    var n = kit.r(y)
    # the panel, a row a unit and a column a time: sorted by time, then (the order is stable) by entity
    var by_time = cx_groups[DEVICE](kit, time, held)
    var then = cx_groups[DEVICE](kit, kit.take_rows(entity, by_time.order), held)
    var order = kit.take_rows(by_time.order, then.order)
    var count = by_time.count
    var units = then.count
    if units * count != n:
        raise cx_refused(who, String(units) + " entities at " + String(count) + " times are not " + String(n)
            + " rows: every entity is seen once at every time")
    var stamps = kit.reshape(kit.take_rows(time, order), units, count)
    var line = mx_rows(kit, stamps, 0, 1)
    var treated = kit.reshape(kit.take_rows(cohort, order), units, count)
    var own = kit.strided(treated, units, count)
    var unit_cohort = kit.reshape(own, units, 1)
    var wrong = kit.words_of([kit.max_of(kit.ew(OP_ABS, kit.ew(OP_SUB, stamps, line))),
                              kit.max_of(kit.ew(OP_ABS, kit.ew(OP_SUB, treated, unit_cohort)))])
    if wrong[0] != Float32(0.0):
        raise cx_refused(who, "an entity is seen twice at one time, and not at all at another")
    if wrong[1] != Float32(0.0):
        raise cx_refused(who, "the cohort of an entity is not the same number in all of its rows")
    var panel = kit.reshape(kit.take_rows(y, order), units, count)
    var times = cx_words(kit, line)
    # the cohorts: a group each among the units, and how many of them
    var groups = cx_groups[DEVICE](kit, unit_cohort, held)
    var names = cx_words(kit, kit.take_rows(kit.take_rows(unit_cohort, groups.order), groups.starts))
    var sizes = cx_words(kit, cx_counts(kit, groups))
    var cohorts = List[Float64]()
    var shares = List[Float64]()
    var nevers = 0
    for g in range(len(names)):  # small-loop(the cohorts)
        if Float64(names[g]) == never or names[g] > times[count - 1]:
            nevers += Int(sizes[g])
            continue
        cohorts.append(Float64(names[g]))
        shares.append(Float64(sizes[g]) / Float64(units))
    if len(cohorts) == 0:
        raise cx_refused(who, "no entity is treated within the times of the panel")
    if control == ST_NEVER and nevers == 0:
        raise cx_refused(who, "no entity is never treated: use control_group = 'not_yet_treated'")
    var cells = _cells(cohorts, times, base, anticipation, who)
    var c = len(cells.cohort)
    if units >= F32_INDEX_MAX or c >= F32_INDEX_MAX // units:
        raise cx_refused(who, String(units) + " entities in " + String(c) + " cells of a cohort and a time pass 2^24 numbers")
    # a unit never treated is one treated after every time; 1 at the cells of its own cohort, and at those it is a control of
    var last = times[count - 1] + Float32(1.0)
    var gap = kit.ew(OP_ABS, kit.ew(OP_SUB, unit_cohort, kit.constant(Float32(never))))
    var when = kit.ew(OP_SELECT, gap, unit_cohort, kit.constant(last), scalar=0.0)
    var wide = kit.ew(OP_MUL, cx_ones(kit, units, c), when)
    var starts = List[Float32]()
    for i in range(c):  # small-loop(the cells)
        starts.append(Float32(cohorts[cells.cohort[i]]))
    var member = cx_indicators(kit, when, cx_matrix(kit, starts, 1, c))
    var bound = cx_matrix(kit, cells.until, 1, c) if control == ST_NOT_YET else kit.constant(times[count - 1])
    var controls = kit.ew(OP_SUB, cx_ones(kit, units, c), kit.ew(OP_LE, wide, bound))
    controls = kit.ew(OP_MUL, controls, kit.ew(OP_SUB, cx_ones(kit, units, c), member))
    var ours = kit._sum(member, True)
    var theirs = kit._sum(controls, True)
    # the cells no unit is left to be a control of are not answered
    var left = cx_words(kit, theirs)
    var kept = _Cells()
    var places = List[Float32]()
    for i in range(c):  # small-loop(the cells)
        if left[i] > Float32(0.0):
            kept.cohort.append(cells.cohort[i])
            kept.at.append(cells.at[i])
            kept.base.append(cells.base[i])
            kept.time.append(cells.time[i])
            places.append(Float32(i))
    if len(places) == 0:
        raise cx_refused(who, "no cell of a cohort and a time has a control")
    if len(places) < c:
        c = len(places)
        var row = cx_matrix(kit, places, 1, c)
        member = kit.take_cols_m(member, row, c)
        controls = kit.take_cols_m(controls, row, c)
        ours = kit.take_cols_m(ours, row, c)
        theirs = kit.take_cols_m(theirs, row, c)
    var moved = kit.ew(OP_SUB, kit.take_cols_m(panel, cx_matrix(kit, kept.at, 1, c), c),
                       kit.take_cols_m(panel, cx_matrix(kit, kept.base, 1, c), c))
    var made = StaggeredMade()
    var moves: Int
    var g = -1
    var in_moved = -1
    if given_back >= 0:
        if kit.n(given_back) != c:
            raise cx_refused(who, "grad_att has " + String(kit.n(given_back)) + " numbers and att has " + String(c))
        g = kit.reshape(given_back, 1, c)
    if covariates >= 0:
        var earlier = List[Float32](capacity=c)  # the covariates are read at the earlier of a cell's two times, as did::att_gt reads them
        for i in range(c):  # small-loop(the cells)
            earlier.append(min(kept.at[i], kept.base[i]))
        var given = cv_all[DEVICE](kit, kit.take_rows(covariates, order), units, count, earlier, member, controls, moved, method, who, held, g)
        made.att = given.att
        moves = given.influence
        in_moved = given.in_moved
        made.in_x = given.in_x
    else:
        var w_ours = kit.ew(OP_DIV, member, ours)
        var w_theirs = kit.ew(OP_DIV, controls, theirs)
        var mean_ours = kit._sum(kit.ew(OP_MUL, moved, w_ours), True)
        var mean_theirs = kit._sum(kit.ew(OP_MUL, moved, w_theirs), True)
        made.att = kit.ew(OP_SUB, mean_ours, mean_theirs)
        var one = kit.ew(OP_MUL, kit.ew(OP_SUB, moved, mean_ours), w_ours)
        var two = kit.ew(OP_MUL, kit.ew(OP_SUB, moved, mean_theirs), w_theirs)
        moves = kit.ew(OP_SUB, one, two)
        if g >= 0:
            in_moved = kit.ew(OP_MUL, kit.ew(OP_SUB, w_ours, w_theirs), g)
    if g >= 0:
        # a cell's change is its time's outcome less its base time's; then the rows' own order
        var ends = List[Float32](length=c * count, fill=Float32(0.0))
        for i in range(c):  # small-loop(the cells)
            ends[i * count + Int(kept.at[i])] += Float32(1.0)
            ends[i * count + Int(kept.base[i])] -= Float32(1.0)
        var back = kit.order(kit.reshape(order, n, 1))
        made.in_y = kit.take_rows(kit.reshape(kit.mm(in_moved, cx_matrix(kit, ends, c, count)), n, 1), back)
        if made.in_x >= 0:
            made.in_x = kit.take_rows(made.in_x, back)
        return made^
    made.influence = kit.ew(OP_SCALE, moves, scalar=Float64(units))
    made.errors = cx_errors(kit, cx_product(kit, made.influence, 1.0 / (Float64(units) * Float64(units))))
    for i in range(c):  # small-loop(the cells)
        made.cohorts.append(cohorts[kept.cohort[i]])
        made.times.append(kept.time[i])
    _summaries(kit, made, member, shares, kept, cohorts, units)
    return made^


def _named(values: List[Float64], value: Float64) -> Int:
    for i in range(len(values)):  # small-loop(a few names)
        if values[i] == value:
            return i
    return -1


def _summaries(mut kit: LinKit, mut made: StaggeredMade, member: Int, shares: List[Float64], cells: _Cells, cohorts: List[Float64],
               units: Int) raises:
    """The averages of Callaway and Sant'Anna's section 3: of all cells from the treatment on, then by the time since the treatment (the
    times before it too), by cohort and by time (from the treatment on)."""
    var after = List[Int]()
    for i in range(len(cells.cohort)):  # small-loop(the cells)
        if cells.time[i] >= cohorts[cells.cohort[i]]:
            after.append(i)
    if len(after) == 0:
        raise cx_refused(String("staggered_did"), "no cell lies at or after its cohort's treatment")
    var att = cx_words(kit, made.att)
    var influence = made.influence
    var every = List[List[Int]]()
    every.append(after.copy())
    var mean = -1
    var error = -1
    _averages(kit, att, influence, member, shares, cells, every, units, mean, error)
    made.overall = mean
    made.overall_error = error
    for kind in range(3):  # small-loop(relative time, cohort, time)
        var names = List[Float64]()
        var picks = List[List[Int]]()
        for i in range(len(cells.cohort)):  # small-loop(the cells)
            var start = cohorts[cells.cohort[i]]
            if kind > 0 and cells.time[i] < start:
                continue
            var name = cells.time[i] - start if kind == 0 else (start if kind == 1 else cells.time[i])
            var at = _named(names, name)
            if at < 0:
                # (kept in ascending order)
                at = 0
                while at < len(names) and names[at] < name:  # small-loop(a few names)
                    at += 1
                names.insert(at, name)
                picks.insert(at, List[Int]())
            picks[at].append(i)
        var averages = -1
        var errors = -1
        _averages(kit, att, influence, member, shares, cells, picks, units, averages, errors)
        made.names.append(names^)
        made.effects.append(averages)
        made.effect_errors.append(errors)


def staggered_answers(a: MxIntPtr, mut kit: LinKit, made: StaggeredMade) raises:
    """The fields of `att_gt` (core/schema/functions/causalx.json)."""
    var c = len(made.cohorts)
    var names = List[Float32](capacity=2 * c)  # (the cells' cohorts, then their times: numbers the caller gave in float32)
    for i in range(c):  # small-loop(the cells)
        names.append(Float32(made.cohorts[i]))
    for i in range(c):  # small-loop(the cells)
        names.append(Float32(made.times[i]))
    var table = cx_matrix(kit, names, 2, c)
    cx_field(a, kit, String("group"), [c], mx_rows(kit, table, 0, 1))
    cx_field(a, kit, String("time"), [c], mx_rows(kit, table, 1, 2))
    cx_field(a, kit, String("att"), [c], made.att)
    cx_field(a, kit, String("std_errors"), [c], made.errors)
    cx_numbers(a, String("pvalues"), [c], cx_pvalues(cx_words(kit, kit.ew(OP_DIV, made.att, made.errors)), 0, False))
    cx_field(a, kit, String("overall_att"), List[Int](), made.overall)
    cx_field(a, kit, String("overall_std_error"), List[Int](), made.overall_error)
    var words: List[String] = [String("event"), String("group"), String("calendar")]
    for kind in range(3):  # small-loop(relative time, cohort, time)
        var q = len(made.names[kind])
        cx_numbers(a, words[kind] + "_names", [q], made.names[kind])
        cx_field(a, kit, words[kind] + "_att", [q], made.effects[kind])
        cx_field(a, kit, words[kind] + "_std_errors", [q], made.effect_errors[kind])
