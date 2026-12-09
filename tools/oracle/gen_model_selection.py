#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the splitters of `mojolearn.model_selection` (lane oracle-G7, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_model_selection.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/model_selection/ differ from what it would write
(exit 1 when any does); with --write it rewrites them. scikit-learn (the version on each file's `reference` line) is
called here, offline, once per regeneration; nothing here is imported by a test or by the product.

What is pinned: the exact (train, test) row indices, in scikit-learn's order, of every splitter whose rows do not
depend on a random stream (KFold, StratifiedKFold, GroupKFold and StratifiedGroupKFold without shuffling,
TimeSeriesSplit, LeaveOneOut, LeavePOut, LeaveOneGroupOut, LeavePGroupsOut, PredefinedSplit), the refusals, and the
(n_train, n_test) sizes scikit-learn's `_validate_shuffle_split` gives ShuffleSplit, StratifiedShuffleSplit,
GroupShuffleSplit and train_test_split. Shuffled rows come from Mojolearn's counter-based stream (documented: not the
rows scikit-learn draws); their invariants (each split a partition of the rows, the sizes, each class's share) are
checks/native_tests/oracle_model_selection.mojo's own.

The fixture's words (the check maps them onto model_selection/msel_split_plan_run.mojo's plans): op MS_KFOLD, MS_STRAT,
MS_GROUP_KFOLD, MS_STRAT_GROUP, MS_TIME_SERIES, MS_LOO, MS_LPO, MS_LOGO, MS_LPGO, MS_PREDEFINED, MS_SIZES; words N
(rows), K (n_splits), M (class or group count), G (group count of MS_STRAT_GROUP), P, TEST_SIZE, HAS_TEST, GAP,
MAX_TRAIN, NEG (the code of the fold value -1, or -1), TEST_KIND / TRAIN_KIND (0 none, 1 int, 2 real), TEST_INT /
TRAIN_INT, floats TEST_REAL / TRAIN_REAL; input 0 the label (or group, or fold) codes as np.unique's inverse (sorted
order: the door's codes), input 1 the group codes of MS_STRAT_GROUP; outputs: split s's train rows then its test rows
(float64 words of int64 indices; an empty side is one -1 word), or MS_SIZES's (n_train, n_test).
"""
import itertools
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sklearn
from sklearn import model_selection as ms

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "model_selection"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_model_selection.py --write"
SK = f"scikit-learn {sklearn.__version__} sklearn.model_selection"
WHY = "row indices are integers: exact, in scikit-learn's order"


def fx(name, call):
    return Fixture(FAMILY, "mojolearn.model_selection." + name, f"{SK}.{name}", call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def codes(v):
    """np.unique's inverse (the door's sorted-order codes) and the class count."""
    u, inv = np.unique(np.asarray(v), return_inverse=True)
    return inv.astype(np.float32), len(u)


def side(rows):
    rows = np.asarray(rows, dtype=np.int64)
    return rows if rows.size else np.array([-1])


def splits_out(c, pairs):
    for train, test in pairs:
        c.output(side(train), 1, 0.0, 0.0)
        c.output(side(test), 1, 0.0, 0.0)
    c.word("SPLITS", len(pairs))
    return c.why(WHY)


def gen_kfold():
    fix = fx("KFold", "mojolearn.model_selection.KFold(n_splits).split(X)")
    for n, k in [(10, 3), (7, 7), (23, 5), (2, 2)]:
        X = np.zeros((n, 1))
        c = fix.case(f"n{n}_k{k}").op("MS_KFOLD").word("N", n).word("K", k).items(n).input([0.0], 0)
        splits_out(c, list(ms.KFold(k).split(X)))
    c = fix.case("k_above_n_refused").op("MS_KFOLD").word("N", 3).word("K", 4).items(3).input([0.0], 0)
    c.outslot(1, 1).refuse("Cannot have number of splits n_splits=4 greater than the number of samples")
    return fix


def gen_stratified_kfold():
    fix = fx("StratifiedKFold", "mojolearn.model_selection.StratifiedKFold(n_splits).split(X, y)")
    r = rng("skf")
    cases = [("balanced", np.repeat([0, 1, 2], 10)[r.permutation(30)], 5),
             ("imbalanced", r.choice([3, 7, 9], size=41, p=[0.6, 0.3, 0.1]), 4),
             ("string_order_first_seen", np.array([2, 2, 0, 1, 0, 2, 1, 1, 0, 2, 2, 0]), 3),
             ("small_class_warns", np.array([0] * 9 + [1] * 2), 3)]
    for name, y, k in cases:
        cd, m = codes(y)
        c = fix.case(name).op("MS_STRAT").word("N", y.size).word("K", k).word("M", m).items(y.size).input(cd, 0)
        splits_out(c, list(ms.StratifiedKFold(k).split(np.zeros((y.size, 1)), y)))
    y = np.array([0, 0, 1, 1])
    cd, m = codes(y)
    c = fix.case("every_class_below_k_refused").op("MS_STRAT").word("N", 4).word("K", 3).word("M", m).items(4)
    c.input(cd, 0).outslot(1, 1).refuse("cannot be greater than the number of members in each class")
    return fix


def gen_group_kfold():
    fix = fx("GroupKFold", "mojolearn.model_selection.GroupKFold(n_splits).split(X, y, groups)")
    r = rng("gkf")
    cases = [("sizes_vary", r.integers(0, 9, 60), 3),
             ("equal_sizes_ties", np.repeat(np.arange(6), 4), 3),
             ("string_like_order", np.array([5, 5, 1, 1, 1, 9, 9, 9, 9, 2]), 2)]
    for name, g, k in cases:
        cd, m = codes(g)
        c = fix.case(name).op("MS_GROUP_KFOLD").word("N", g.size).word("K", k).word("M", m).items(g.size)
        c.input(cd, 0)
        splits_out(c, list(ms.GroupKFold(k).split(np.zeros((g.size, 1)), groups=g)))
    g = np.array([0, 0, 1, 1])
    cd, m = codes(g)
    c = fix.case("k_above_groups_refused").op("MS_GROUP_KFOLD").word("N", 4).word("K", 3).word("M", m).items(4)
    c.input(cd, 0).outslot(1, 1).refuse("Cannot have number of splits n_splits=3 greater than the number of groups")
    return fix


def gen_strat_group_kfold():
    fix = fx("StratifiedGroupKFold", "mojolearn.model_selection.StratifiedGroupKFold(n_splits).split(X, y, groups)")
    r = rng("sgkf")
    for name, n, k, ng in [("g12_k3", 48, 3, 12), ("g20_k4", 80, 4, 20)]:
        g = r.integers(0, ng, n)
        y = (r.uniform(size=n) < 0.3).astype(int) + (r.uniform(size=n) < 0.2).astype(int)
        cy, m = codes(y)
        cg, gm = codes(g)
        c = fix.case(name).op("MS_STRAT_GROUP").word("N", n).word("K", k).word("M", m).word("G", gm).items(n)
        c.input(cy, 0).input(cg, 0)
        splits_out(c, list(ms.StratifiedGroupKFold(k).split(np.zeros((n, 1)), y, g)))
    return fix


def gen_time_series():
    fix = fx("TimeSeriesSplit", "mojolearn.model_selection.TimeSeriesSplit(n_splits, max_train_size, test_size,"
             " gap).split(X)")
    for name, n, k, ts, gap, mx in [("default", 10, 3, None, 0, None), ("test_size", 20, 4, 3, 0, None),
                                    ("gap_max_train", 30, 5, 4, 2, 6), ("n13_k5", 13, 5, None, 1, None)]:
        c = fix.case(name).op("MS_TIME_SERIES").word("N", n).word("K", k).word("TEST_SIZE", ts or 0)
        c.word("HAS_TEST", int(ts is not None)).word("GAP", gap).word("MAX_TRAIN", mx or 0).items(n).input([0.0], 0)
        splits_out(c, list(ms.TimeSeriesSplit(k, max_train_size=mx, test_size=ts, gap=gap)
                           .split(np.zeros((n, 1)))))
    c = fix.case("too_many_folds_refused").op("MS_TIME_SERIES").word("N", 3).word("K", 5).word("TEST_SIZE", 0)
    c.word("HAS_TEST", 0).word("GAP", 0).word("MAX_TRAIN", 0).items(3).input([0.0], 0).outslot(1, 1)
    c.refuse("Cannot have number of folds=6 greater than the number of samples=3")
    return fix


def gen_leave_one_out():
    fix = fx("LeaveOneOut", "mojolearn.model_selection.LeaveOneOut().split(X)")
    for n in (2, 5):
        c = fix.case(f"n{n}").op("MS_LOO").word("N", n).items(n).input([0.0], 0)
        splits_out(c, list(ms.LeaveOneOut().split(np.zeros((n, 1)))))
    c = fix.case("one_row_refused").op("MS_LOO").word("N", 1).items(1).input([0.0], 0).outslot(1, 1)
    c.refuse("Cannot perform LeaveOneOut with n_samples=1")
    return fix


def gen_leave_p_out():
    fix = fx("LeavePOut", "mojolearn.model_selection.LeavePOut(p).split(X)")
    for n, p in [(5, 2), (6, 3), (4, 1)]:
        c = fix.case(f"n{n}_p{p}").op("MS_LPO").word("N", n).word("P", p).items(n).input([0.0], 0)
        splits_out(c, list(ms.LeavePOut(p).split(np.zeros((n, 1)))))
    c = fix.case("p_at_n_refused").op("MS_LPO").word("N", 3).word("P", 3).items(3).input([0.0], 0).outslot(1, 1)
    c.refuse("p=3 must be strictly less than the number of samples=3")
    return fix


def gen_leave_one_group_out():
    fix = fx("LeaveOneGroupOut", "mojolearn.model_selection.LeaveOneGroupOut().split(X, y, groups)")
    for name, g in [("unsorted_groups", np.array([3, 1, 3, 2, 1, 1, 7, 2])), ("two_groups", np.array([0, 1] * 4))]:
        cd, m = codes(g)
        c = fix.case(name).op("MS_LOGO").word("N", g.size).word("M", m).items(g.size).input(cd, 0)
        splits_out(c, list(ms.LeaveOneGroupOut().split(np.zeros((g.size, 1)), groups=g)))
    return fix


def gen_leave_p_groups_out():
    fix = fx("LeavePGroupsOut", "mojolearn.model_selection.LeavePGroupsOut(n_groups).split(X, y, groups)")
    for name, g, p in [("p2_of_4", np.array([3, 1, 3, 2, 1, 0, 0, 2, 1]), 2), ("p1_of_3", np.array([2, 0, 1, 2]), 1)]:
        cd, m = codes(g)
        c = fix.case(name).op("MS_LPGO").word("N", g.size).word("M", m).word("P", p).items(g.size).input(cd, 0)
        splits_out(c, list(ms.LeavePGroupsOut(p).split(np.zeros((g.size, 1)), groups=g)))
    return fix


def gen_predefined():
    fix = fx("PredefinedSplit", "mojolearn.model_selection.PredefinedSplit(test_fold).split()")
    for name, tf in [("with_minus_one", np.array([0, 1, -1, 1, 2, 0, -1, 2, 2])), ("no_minus_one", np.array([1, 0, 1, 0]))]:
        cd, m = codes(tf)
        u = list(np.unique(tf))
        neg = u.index(-1) if -1 in u else -1
        c = fix.case(name).op("MS_PREDEFINED").word("N", tf.size).word("M", m).word("NEG", neg).items(tf.size)
        c.input(cd, 0)
        splits_out(c, list(ms.PredefinedSplit(tf).split()))
    return fix


def size_words(c, prefix, v):
    if v is None:
        c.word(prefix + "_KIND", 0)
    elif isinstance(v, float):
        c.word(prefix + "_KIND", 2).float(prefix + "_REAL", v)
    else:
        c.word(prefix + "_KIND", 1).word(prefix + "_INT", v)


def sizes_fixture(name, default_test, call):
    from sklearn.model_selection._split import _validate_shuffle_split
    fix = fx(name, call)
    rows = [("defaults", 100, None, None), ("real_test", 37, 0.3, None), ("real_both", 50, 0.25, 0.5),
            ("int_test", 20, 7, None), ("int_train", 20, None, 13), ("int_both", 30, 5, 10),
            ("ceil_floor", 11, 0.33, 0.33), ("one_test_row", 3, 1, None)]
    for case, n, test, train in rows:
        c = fix.case(case).op("MS_SIZES").word("N", n).items(n).input([0.0], 0)
        t = default_test if (test is None and train is None) else test
        size_words(c, "TEST", t)
        size_words(c, "TRAIN", train)
        n_train, n_test = _validate_shuffle_split(n, test, train, default_test_size=default_test)
        c.output([n_train, n_test], 1, 0.0, 0.0).why("integer sizes: exact")
    for case, n, test, train, words in [("test_too_big", 10, 10, None, "test_size=10 should be either positive"),
                                        ("sum_over_n", 10, 6, 6, "The sum of train_size and test_size = 12"),
                                        ("empty_train", 3, 0.9, None, "the resulting train set will be empty")]:
        c = fix.case(case).op("MS_SIZES").word("N", n).items(n).input([0.0], 0)
        size_words(c, "TEST", test)
        size_words(c, "TRAIN", train)
        c.outslot(2, 1).refuse(words)
    return fix


def gen_shuffle_split():
    return sizes_fixture("ShuffleSplit", 0.1, "mojolearn.model_selection.ShuffleSplit(n_splits, test_size,"
                         " train_size) sizes (scikit-learn's _validate_shuffle_split, default test 0.1)")


def gen_strat_shuffle_split():
    return sizes_fixture("StratifiedShuffleSplit", 0.1, "mojolearn.model_selection.StratifiedShuffleSplit(n_splits,"
                         " test_size, train_size) sizes (_validate_shuffle_split, default test 0.1)")


def gen_group_shuffle_split():
    return sizes_fixture("GroupShuffleSplit", 0.2, "mojolearn.model_selection.GroupShuffleSplit(n_splits, test_size,"
                         " train_size) group-count sizes (_validate_shuffle_split, default test 0.2)")


def gen_train_test_split():
    return sizes_fixture("train_test_split", 0.25, "mojolearn.model_selection.train_test_split(*arrays, test_size,"
                         " train_size) sizes (_validate_shuffle_split, default test 0.25)")


GRID_WHY = "choice positions and dictionary indices are integers: exact, in scikit-learn's enumeration order"


def gen_parameter_grid():
    """ParameterGrid (lane oracle-G7b): the enumeration order of scikit-learn's `__iter__` (keys sorted, the
    rightmost key fastest, the dictionaries in list order, an empty dictionary one empty candidate). Each key's
    values are its choice positions 0..w-1, so a candidate dictionary IS its positions; the widths are given in
    sorted-key order (the door sorts the keys before it builds model_selection/msel_parameter_grid_run.mojo's shape).
    Output 0: the count (`len`); output 1: every candidate in order as (dictionary index, positions...)."""
    f = fx("ParameterGrid", "list(mojolearn.model_selection.ParameterGrid(param_grid)), len(...), grid[i]")
    grids = {
        "one_key": [[3]],
        "two_keys": [[2, 3]],
        "three_keys": [[2, 1, 3]],
        "list_of_dicts": [[2, 2], [3], [1, 4]],
        "empty_dict": [[], [2]],
        "wide": [[5, 4]],
    }
    for name, widths in grids.items():
        params = []
        for ws in widths:
            params.append({f"k{j:02d}": list(range(w)) for j, w in enumerate(ws)})
        grid = ms.ParameterGrid(params)
        cands = list(grid)
        flat = []
        offset = 0
        for g, ws in enumerate(widths):
            size = int(np.prod(ws)) if ws else 1
            for cand in cands[offset:offset + size]:
                flat.append(g)
                flat.extend(cand[f"k{j:02d}"] for j in range(len(ws)))
            offset += size
        assert offset == len(grid) == len(cands)
        for i in range(len(grid)):  # scikit-learn's indexing agrees with its iteration
            assert grid[i] == cands[i]
        ranks = [len(ws) for ws in widths]
        c = f.case(name).op("MS_GRID").word("GRIDS", len(widths))
        c.input(ranks, 1).input([0] + [w for ws in widths for w in ws], 1)
        c.output([len(grid)], 1, 0.0, 0.0).output(flat, 1, 0.0, 0.0).why(GRID_WHY)
        # the last candidate by a negative index: Python list indexing (scikit-learn's __getitem__ does not
        # normalize a negative index; Mojolearn's grid[-1] is list(grid)[-1], a recorded deliberate difference)
        last = cands[-1]
        g_last = len(widths) - 1
        tail = [g_last] + [last[f"k{j:02d}"] for j in range(len(widths[g_last]))]
        c = f.case(name + "_index_minus_one").op("MS_GRID_ITEM").word("GRIDS", len(widths)).word("INDEX", -1)
        c.input(ranks, 1).input([0] + [w for ws in widths for w in ws], 1)
        c.output(tail, 1, 0.0, 0.0).why(GRID_WHY + "; a negative index counts from the end, as list(grid)[i]")
        c = f.case(name + "_index_past_end").op("MS_GRID_ITEM").word("GRIDS", len(widths)).word("INDEX", len(grid))
        c.input(ranks, 1).input([0] + [w for ws in widths for w in ws], 1)
        c.refuse("IndexError")
    return f


BUILDERS = [gen_kfold, gen_stratified_kfold, gen_group_kfold, gen_strat_group_kfold, gen_time_series,
            gen_leave_one_out, gen_leave_p_out, gen_leave_one_group_out, gen_leave_p_groups_out, gen_predefined,
            gen_shuffle_split, gen_strat_shuffle_split, gen_group_shuffle_split, gen_train_test_split,
            gen_parameter_grid]


def build(unit):
    return unit()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
