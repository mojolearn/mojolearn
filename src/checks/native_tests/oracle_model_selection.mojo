# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The splitters of `mojolearn.model_selection` against their pinned scikit-learn fixtures, and the invariants of
the shuffled ones (lane oracle-G7, 2026-12-04).

THE FIXTURES. Each splitter whose rows do not depend on a random stream has one file under
checks/oracle_fixtures/model_selection/ (written once, offline, by tools/oracle/gen_model_selection.py from
scikit-learn; the file names the version): the exact (train, test) row indices of every split, in scikit-learn's
order, and the refusals. The shuffle-split families pin their (n_train, n_test) sizes (scikit-learn's
`_validate_shuffle_split`). A case gives the label / group / fold codes (np.unique's inverse: the door's sorted-order
codes) and the splitter's words; this check builds the plan the door builds (bindings/msel_split_plan_run.mojo
`msel_plan_kfold`, `msel_plan_stratified`, `msel_plan_group_kfold`, `msel_plan_strat_group`, `msel_plan_time_series`,
`msel_plan_leave_one_out`, `msel_plan_leave_p_out`, `msel_plan_select`, `msel_plan_group_set`,
`msel_shuffle_sizes_run`) on the host route (the helper table and the x_metrics host program runner), fills it with
`msel_split_fill` and compares every side.

PARAMETERGRID (lane oracle-G7b): ParameterGrid.oracle pins scikit-learn's enumeration (keys sorted, rightmost
fastest, dictionaries in list order, an empty dictionary one empty candidate) as (dictionary, choice positions);
`_grid` steps the door's odometer (`parameter_grid_advance`) and checks `locate` (grid[i]) at every index, `count`
(len), grid[-1] (list indexing: a recorded difference, scikit-learn does not normalize a negative index) and the
IndexError past the end.

THE INVARIANTS (no reference stream: Mojolearn's shuffled rows are its own counter-based draws, documented):
KFold(shuffle=True), StratifiedKFold(shuffle=True), RepeatedKFold and RepeatedStratifiedKFold give splits whose test
sides partition the rows (each row in exactly one test side per repeat) and whose train side is the complement, with
scikit-learn's fold sizes (KFold: the first n % k folds one larger; StratifiedKFold: each class's rows spread over the
folds within one); ShuffleSplit, StratifiedShuffleSplit and GroupShuffleSplit give disjoint train and test sides of
the sizes the size rule answers, StratifiedShuffleSplit with each class's test share within one row of its
proportion, GroupShuffleSplit never splitting a group. The same seed gives the same rows.

    pixi run mojo run -I . checks/native_tests/oracle_model_selection.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
from model_selection.msel_entry_table import MselEntryKey
from model_selection.msel_helpers_host import publish_msel_helpers_host
from model_selection.msel_helpers_calls import msel_helpers_ref
from x_metrics.descriptor_host import metrics_program_host_v1
from model_selection.msel_split_plan_run import (
    MSEL_LABELS_ALIGNED, MSEL_SIZE_NONE, MSEL_SIZE_INT, MSEL_SIZE_REAL, MselCodes, MselSeed, MselSizeWord,
    MselSplitPlan, MselSplitRoute, msel_plan_kfold, msel_plan_stratified, msel_plan_group_kfold,
    msel_plan_strat_group, msel_plan_time_series, msel_plan_leave_one_out, msel_plan_leave_p_out, msel_plan_select,
    msel_plan_group_set, msel_plan_shuffle, msel_plan_strat_shuffle, msel_plan_group_shuffle, msel_plan_repeat,
    msel_code_counts, msel_split_fill, msel_shuffle_sizes_run,
)
from model_selection.msel_parameter_grid_run import ParameterGridShape, parameter_grid_advance

#: One file per pinned splitter, and ParameterGrid (gen_model_selection.py BUILDERS).
comptime MSEL_ORACLE_FILES = 15


def _route() raises -> MselSplitRoute:
    """The host route: the helper table and the x_metrics host program runner (the door's on the CPU column)."""
    return MselSplitRoute(msel_helpers_ref(MselEntryKey(Int(GLOBAL_NUMERIC_MODE), 0)), metrics_program_host_v1,
                          False, False)


struct _Rows(Movable):
    """Split s's train rows then its test rows, as `msel_split_fill` wrote them."""

    var trains: List[List[Int64]]
    var tests: List[List[Int64]]

    def __init__(out self):
        self.trains = List[List[Int64]]()
        self.tests = List[List[Int64]]()


def _fill(route: MselSplitRoute, mut plan: MselSplitPlan) raises -> _Rows:
    var rows = _Rows()
    for s in range(plan.splits()):  # driver-loop: over splits (destination allocation only)
        rows.trains.append(List[Int64](length=max(plan.train_sizes[s], 1), fill=-1))
        rows.tests.append(List[Int64](length=max(plan.test_sizes[s], 1), fill=-1))
    for s in range(plan.splits()):  # driver-loop: over splits (addresses of the allocated runs)
        plan.train_dst.append(Int(rows.trains[s].unsafe_ptr()))
        plan.test_dst.append(Int(rows.tests[s].unsafe_ptr()))
    msel_split_fill(route, plan)
    return rows^


def _side(rows: List[Int64], count: Int) -> List[Float64]:
    """One side as the fixture's float64 words; an empty side is one -1 word."""
    var res = List[Float64]()
    if count == 0:
        res.append(-1.0)
        return res^
    for i in range(count):  # small-loop(one side's rows: a comparison copy)
        res.append(Float64(rows[i]))
    return res^


def _codes(c: OracleCase, slot: Int) -> List[Int32]:
    """Input slot `slot`'s codes (small non-negative integers, exact as float32 words)."""
    var res = List[Int32]()
    for i in range(len(c.ins[slot].words)):  # small-loop(a case's codes)
        res.append(Int32(Int(c.ins[slot].words[i])))
    return res^


def _sides(route: MselSplitRoute, mut plan: MselSplitPlan) raises -> List[List[Float64]]:
    var rows = _fill(route, plan)
    var res = List[List[Float64]]()
    for s in range(plan.splits()):  # driver-loop: over splits (comparison copies)
        res.append(_side(rows.trains[s], plan.train_sizes[s]))
        res.append(_side(rows.tests[s], plan.test_sizes[s]))
    return res^


def _size_word(c: OracleCase, prefix: String) -> MselSizeWord:
    var kind = c.word(prefix + "_KIND", 0)
    if kind == 1:
        var w = c.word(prefix + "_INT", 0)
        return MselSizeWord(MSEL_SIZE_INT, w, 0.0, 64, String(w))
    if kind == 2:
        var v = c.real(prefix + "_REAL", 0.0)
        return MselSizeWord(MSEL_SIZE_REAL, 0, v, 64, String(v))
    return MselSizeWord(MSEL_SIZE_NONE, 0, 0.0, 64, String("None"))


def _grid_shape(c: OracleCase) -> ParameterGridShape:
    """The prepared grid's shape: input 0 each dictionary's rank, input 1 a placeholder word then the widths in
    sorted-key order (the door's `ParameterGridRow` order)."""
    var shape = ParameterGridShape()
    var at = 1
    for g in range(c.word("GRIDS", 0)):  # small-loop(a case's dictionaries)
        var widths = List[Int]()
        for _ in range(Int(c.ins[0].words[g])):  # small-loop(one dictionary's parameters)
            widths.append(Int(c.ins[1].words[at]))
            at += 1
        shape.add(widths^)
    return shape^


def _grid(c: OracleCase) raises -> List[List[Float64]]:
    """ParameterGrid's RUN (bindings/msel_parameter_grid_run.mojo): `count` (len), the odometer the door's
    `expand` steps (`parameter_grid_advance`, iteration) and `locate` (grid[i]); every candidate's (dictionary,
    positions) by iteration must equal the one `locate` gives at its index."""
    var shape = _grid_shape(c)
    var res = List[List[Float64]]()
    if c.op == "MS_GRID_ITEM":
        var positions = List[Int]()
        var g = shape.locate(c.word("INDEX", 0), positions)
        var one: List[Float64] = [Float64(g)]
        for j in range(len(positions)):  # small-loop(one candidate's positions)
            one.append(Float64(positions[j]))
        res.append(one^)
        return res^
    var count: List[Float64] = [Float64(shape.count())]
    res.append(count^)
    var seq = List[Float64]()
    var index = 0
    for g in range(shape.grids()):  # small-loop(a case's dictionaries)
        var positions = List[Int](length=shape.rank(g), fill=0)
        while True:  # small-loop(one dictionary's candidates, the door's odometer)
            seq.append(Float64(g))
            for j in range(len(positions)):  # small-loop(one candidate's positions)
                seq.append(Float64(positions[j]))
            var located = List[Int]()
            var lg = shape.locate(index, located)
            require(lg == g and len(located) == len(positions), c.label() + ": grid[" + String(index)
                    + "] is not the iteration's candidate")
            for j in range(len(positions)):  # small-loop(one candidate's positions)
                require(located[j] == positions[j], c.label() + ": grid[" + String(index) + "] position "
                        + String(j) + " differs from the iteration's")
            index += 1
            if not parameter_grid_advance(shape.widths[g], positions):
                break
    res.append(seq^)
    return res^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "MS_GRID" or c.op == "MS_GRID_ITEM":
        return _grid(c)
    var route = _route()
    var n = c.word("N", -1)
    var no_seed = MselSeed(0, False)
    if c.op == "MS_SIZES":
        var test = _size_word(c, "TEST")
        var train = _size_word(c, "TRAIN")
        var over = test.kind == MSEL_SIZE_REAL and train.kind == MSEL_SIZE_REAL and test.real + train.real > 1.0
        var sizes = msel_shuffle_sizes_run(n, test, train, over, String(test.real + train.real))
        var res = List[List[Float64]]()
        var pair: List[Float64] = [Float64(sizes[0]), Float64(sizes[1])]
        res.append(pair^)
        return res^
    if c.op == "MS_KFOLD":
        var plan = msel_plan_kfold(route, n, c.word("K", -1), False, no_seed, False)
        return _sides(route, plan)
    if c.op == "MS_TIME_SERIES":
        var plan = msel_plan_time_series(n, c.word("K", -1), c.word("TEST_SIZE", 0), c.word("HAS_TEST", 0) != 0,
                                         c.word("GAP", 0), c.word("MAX_TRAIN", 0))
        return _sides(route, plan)
    if c.op == "MS_LOO":
        var plan = msel_plan_leave_one_out(n)
        return _sides(route, plan)
    if c.op == "MS_LPO":
        var plan = msel_plan_leave_p_out(n, c.word("P", -1))
        return _sides(route, plan)
    var codes = _codes(c, 0)
    var view = MselCodes(Int(codes.unsafe_ptr()), n, c.word("M", -1))
    var res = List[List[Float64]]()
    if c.op == "MS_STRAT":
        var plan = msel_plan_stratified(route, view, MSEL_LABELS_ALIGNED, c.word("K", -1), False, no_seed)
        res = _sides(route, plan)
    elif c.op == "MS_GROUP_KFOLD":
        var plan = msel_plan_group_kfold(route, view, c.word("K", -1), False, no_seed)
        res = _sides(route, plan)
    elif c.op == "MS_STRAT_GROUP":
        var groups = _codes(c, 1)
        var gview = MselCodes(Int(groups.unsafe_ptr()), n, c.word("G", -1))
        var plan = msel_plan_strat_group(route, n, view, MSEL_LABELS_ALIGNED, gview, c.word("K", -1), False,
                                         no_seed)
        res = _sides(route, plan)
        _ = len(groups)  # read through gview's address above
    elif c.op == "MS_LOGO":
        # the door's lazy splits: one plan per group, in code (sorted) order, the group's count as its size
        var counts = msel_code_counts(route, view)
        for g in range(view.m):  # driver-loop: over groups (one split each, as the door makes them)
            var wants: List[Int] = [g]
            var sizes: List[Int] = [Int(counts[g])]
            var plan = msel_plan_select(route, view, wants, False, sizes)
            var one = _sides(route, plan)
            for s in range(len(one)):  # small-loop(the split's two sides)
                res.append(one[s].copy())
    elif c.op == "MS_LPGO":
        # itertools.combinations(range(m), p), each one plan (the door's lazy splits)
        var counts = msel_code_counts(route, view)
        var p = c.word("P", -1)
        var m = view.m
        var combo = List[Int]()
        for i in range(p):  # small-loop(the first combination)
            combo.append(i)
        while True:  # driver-loop: over the combinations, lexicographic
            var size = 0
            for i in range(p):  # small-loop(the chosen groups' rows)
                size += Int(counts[combo[i]])
            var plan = msel_plan_group_set(route, view, combo, size)
            var one = _sides(route, plan)
            for s in range(len(one)):  # small-loop(the split's two sides)
                res.append(one[s].copy())
            var j = p - 1
            while j >= 0 and combo[j] == m - p + j:  # small-loop(the rightmost index that can advance)
                j -= 1
            if j < 0:
                break
            combo[j] += 1
            for i in range(j + 1, p):  # small-loop(reset the tail)
                combo[i] = combo[i - 1] + 1
    elif c.op == "MS_PREDEFINED":
        var neg = c.word("NEG", -1)
        var wants = List[Int]()
        for g in range(view.m):  # small-loop(the fold values other than -1, sorted)
            if g != neg:
                wants.append(g)
        var none = List[Int]()
        var plan = msel_plan_select(route, view, wants, True, none)
        res = _sides(route, plan)
    else:
        raise Error("unknown model_selection operation " + c.op)
    _ = len(codes)  # read through view's address above
    return res^


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) != len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _msel_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("model_selection")
    var fx = oracle_read(paths[unit], "model_selection")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_model_selection_oracle() raises:
    publish_msel_helpers_host()
    var n = len(oracle_index("model_selection"))
    require(n == MSEL_ORACLE_FILES, "src/checks/oracle_fixtures/model_selection/INDEX lists " + String(n)
            + " files, expected " + String(MSEL_ORACLE_FILES))
    check_cases("model_selection oracle", n, _msel_file)


# ---------------------------------------------------------------- the shuffled splitters' invariants


def _partition(what: String, rows: _Rows, plan: MselSplitPlan, first: Int, k: Int, n: Int) raises:
    """Splits first .. first + k - 1: the test sides cover every row exactly once and each train side is the
    complement of its test side."""
    var seen = List[Int](length=n, fill=0)
    for s in range(first, first + k):  # driver-loop: over one repeat's splits
        var mark = List[Int](length=n, fill=0)
        for i in range(plan.test_sizes[s]):  # small-loop(a test side)
            var r = Int(rows.tests[s][i])
            require(r >= 0 and r < n, what + ": a test row out of range")
            seen[r] += 1
            mark[r] += 1
        for i in range(plan.train_sizes[s]):  # small-loop(a train side)
            var r = Int(rows.trains[s][i])
            require(r >= 0 and r < n and mark[r] == 0, what + ": a train row out of range or also in test")
            mark[r] += 1
        for r in range(n):  # small-loop(complement)
            require(mark[r] == 1, what + ": split " + String(s) + " misses row " + String(r))
    for r in range(n):  # small-loop(every row tested once)
        require(seen[r] == 1, what + ": row " + String(r) + " is tested " + String(seen[r]) + " times")


def _kfold_sizes(what: String, plan: MselSplitPlan, first: Int, k: Int, n: Int) raises:
    for f in range(k):  # small-loop(folds)
        var want = n // k + (1 if f < n % k else 0)
        require(plan.test_sizes[first + f] == want, what + ": fold " + String(f) + " has " +
                String(plan.test_sizes[first + f]) + " rows, scikit-learn's size is " + String(want))


def test_shuffled_kfold_invariants() raises:
    publish_msel_helpers_host()
    var route = _route()
    var n = 23
    var k = 5
    var plan = msel_plan_kfold(route, n, k, True, MselSeed(11, False), False)
    var rows = _fill(route, plan)
    _partition("KFold(shuffle)", rows, plan, 0, k, n)
    _kfold_sizes("KFold(shuffle)", plan, 0, k, n)
    var again = msel_plan_kfold(route, n, k, True, MselSeed(11, False), False)
    var rows2 = _fill(route, again)
    for s in range(k):  # small-loop(splits)
        for i in range(plan.test_sizes[s]):  # small-loop(a test side)
            require(rows.tests[s][i] == rows2.tests[s][i], "KFold(shuffle): the same seed gives other rows")
    # RepeatedKFold: three repeats, each a partition
    for r in range(3):  # small-loop(repeats)
        var none = List[Int32](length=1, fill=0)
        var rp = msel_plan_repeat(route, n, MselCodes(Int(none.unsafe_ptr()), n, 1), MSEL_LABELS_ALIGNED, k, False,
                                  MselSeed(5, False), r)
        var rr = _fill(route, rp)
        _partition("RepeatedKFold repeat " + String(r), rr, rp, 0, k, n)
        _ = len(none)


def _strat_check(what: String, rows: _Rows, plan: MselSplitPlan, codes: List[Int32], m: Int, k: Int) raises:
    """Each class's rows are spread over the k test sides within one of each other."""
    for cls in range(m):  # small-loop(classes)
        var lo = len(codes)
        var hi = 0
        for s in range(k):  # small-loop(folds)
            var cnt = 0
            for i in range(plan.test_sizes[s]):  # small-loop(a test side)
                if Int(codes[Int(rows.tests[s][i])]) == cls:
                    cnt += 1
            lo = min(lo, cnt)
            hi = max(hi, cnt)
        require(hi - lo <= 1, what + ": class " + String(cls) + " spread " + String(lo) + ".." + String(hi))


def test_shuffled_stratified_invariants() raises:
    publish_msel_helpers_host()
    var route = _route()
    var codes = List[Int32]()
    for i in range(41):  # small-loop(fixture labels: three classes of 22, 13, 6 rows)
        codes.append(Int32(0 if i % 3 != 2 and i < 32 else (1 if i % 3 == 2 else 2)))
    var view = MselCodes(Int(codes.unsafe_ptr()), 41, 3)
    var k = 4
    var plan = msel_plan_stratified(route, view, MSEL_LABELS_ALIGNED, k, True, MselSeed(3, False))
    var rows = _fill(route, plan)
    _partition("StratifiedKFold(shuffle)", rows, plan, 0, k, 41)
    _strat_check("StratifiedKFold(shuffle)", rows, plan, codes, 3, k)
    for r in range(2):  # small-loop(repeats)
        var rp = msel_plan_repeat(route, 41, view, MSEL_LABELS_ALIGNED, k, True, MselSeed(9, False), r)
        var rr = _fill(route, rp)
        _partition("RepeatedStratifiedKFold repeat " + String(r), rr, rp, 0, k, 41)
        _strat_check("RepeatedStratifiedKFold repeat " + String(r), rr, rp, codes, 3, k)
    # StratifiedShuffleSplit: 3 splits of 28 train and 13 test rows, disjoint, each class's test count within one of
    # its proportional share 13 * count / 41
    var ss = msel_plan_strat_shuffle(route, view, 3, 28, 13, MselSeed(4, False))
    var sr = _fill(route, ss)
    var counts = msel_code_counts(route, view)
    for s in range(3):  # small-loop(splits)
        require(ss.train_sizes[s] == 28 and ss.test_sizes[s] == 13, "StratifiedShuffleSplit: sizes")
        var mark = List[Int](length=41, fill=0)
        for i in range(13):  # small-loop(test rows)
            mark[Int(sr.tests[s][i])] += 1
        for i in range(28):  # small-loop(train rows)
            mark[Int(sr.trains[s][i])] += 1
        for r in range(41):  # small-loop(disjoint)
            require(mark[r] <= 1, "StratifiedShuffleSplit: a row in both sides")
        for cls in range(3):  # small-loop(classes)
            var cnt = 0
            for i in range(13):  # small-loop(test rows)
                if Int(codes[Int(sr.tests[s][i])]) == cls:
                    cnt += 1
            var share = 13.0 * Float64(Int(counts[cls])) / 41.0
            require(Float64(cnt) >= share - 1.0 and Float64(cnt) <= share + 1.0,
                    "StratifiedShuffleSplit: class " + String(cls) + " test count " + String(cnt))
    _ = len(codes)


def test_shuffle_split_invariants() raises:
    publish_msel_helpers_host()
    var route = _route()
    var n = 37
    var plan = msel_plan_shuffle(route, n, 4, 25, 12, MselSeed(21, False))
    var rows = _fill(route, plan)
    for s in range(4):  # small-loop(splits)
        require(plan.train_sizes[s] == 25 and plan.test_sizes[s] == 12, "ShuffleSplit: sizes")
        var mark = List[Int](length=n, fill=0)
        for i in range(12):  # small-loop(test rows)
            mark[Int(rows.tests[s][i])] += 1
        for i in range(25):  # small-loop(train rows)
            mark[Int(rows.trains[s][i])] += 1
        for r in range(n):  # small-loop(disjoint)
            require(mark[r] <= 1, "ShuffleSplit: a row in both sides")
    # GroupShuffleSplit: 8 groups, 2 test groups and 5 train groups; no group split between the sides
    var groups = List[Int32]()
    for i in range(30):  # small-loop(fixture groups)
        groups.append(Int32((i * 5) % 8))
    var gview = MselCodes(Int(groups.unsafe_ptr()), 30, 8)
    var gp = msel_plan_group_shuffle(route, gview, 3, 5, 2, MselSeed(8, False))
    var gr = _fill(route, gp)
    for s in range(3):  # small-loop(splits)
        var side = List[Int](length=8, fill=0)
        for i in range(gp.test_sizes[s]):  # small-loop(test rows)
            var g = Int(groups[Int(gr.tests[s][i])])
            side[g] = side[g] | 1
        for i in range(gp.train_sizes[s]):  # small-loop(train rows)
            var g = Int(groups[Int(gr.trains[s][i])])
            side[g] = side[g] | 2
        var n_test = 0
        var n_train = 0
        for g in range(8):  # small-loop(groups)
            require(side[g] != 3, "GroupShuffleSplit: group " + String(g) + " is on both sides")
            n_test += 1 if side[g] == 1 else 0
            n_train += 1 if side[g] == 2 else 0
        require(n_test == 2 and n_train == 5, "GroupShuffleSplit: 2 test and 5 train groups")
    _ = len(groups)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
