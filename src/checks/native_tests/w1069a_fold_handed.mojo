# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE FITS OF A SEARCH'S FOLD ARE HANDED (audit w1069a; core/member_fit_handed.mojo `FoldHanded`). Six rows, two folds:
the first trains on the rows 3, 4, 5, the second on 0, 1, 2. Every word is worked by hand from the rule: a keyword with a row
for each row of X keeps the fold's, in their order; a pair stays where both of its rows do, by their new numbers.

  case 0  the arrays: [5, 6, 7, 8, 9, 10], one value a row, is 8, 9, 10 and 5, 6, 7; the rows i, -i of a matrix are 3, -3,
          4, -4, 5, -5 and 0, 0, 1, -1, 2, -2; two values are no row's and reach both folds whole.
  case 1  the group ids 10, 10, 11, 11, 12, 12 are 11, 12, 12 and 10, 10, 11.
  case 2  the pairs (0, 1), (4, 3), (2, 5), (5, 4) of the weights 1, 2, 3, 4: (1, 0) and (2, 1) of 2 and 4; and (0, 1) of 1.
          Rows drawn twice are refused, and so is a fold that holds no pair.
  case 3  held-out rows given as X_val = 0, 10, .. 50, y_val = the codes 0, 1, 2, 2, 0, 2 and weights 1 .. 6: 30, 40, 50 of
          the weights 4, 5, 6. That fold holds the classes 0 and 2, so its codes are 1, 0, 1; the other holds them too, and
          its held-out class 1 is refused.
  case 4  the same rows given as an eval_set, a tuple, reach a fold whole.
  case 5  the rows of case 3 as those of a further step, told in words: cut the same way, the words around them as they were.
  case 6  the held-out codes 2, -1, 0, of which -1 is a row of no label, for a fold of the classes 0 and 2: 1, -1, 0.
Case 0 also: 0.5, 1.5, .. 5.5 as an array of 6 x 1 x 1 for a member that reads float32: 3.5, 4.5, 5.5 and 0.5, 1.5, 2.5.

Fail-proof: w1069a-fold-array-first-rows (case 0), w1069a-fold-groups-first-rows (case 1), w1069a-fold-pairs-unnumbered
(case 2), w1087a-fold-unlabelled-refused (case 6)."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.device_route import DeviceRoute, DEVICE_CPU
from core.member_fit_handed import FoldHanded, MemberFitViews, VIEWS_WORDS

comptime _N = 6


def _rows(fold: Int) -> List[Int32]:
    var first: List[Int32] = [3, 4, 5]
    var second: List[Int32] = [0, 1, 2]
    return first^ if fold == 0 else second^


def _same(got: List[Float64], want: List[Float64], what: String) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " words for " + String(len(want)))
    for i in range(len(want)):  # small-loop(a few words)
        require(got[i] == want[i], what + ", word " + String(i) + ": " + String(got[i]) + " for " + String(want[i]))


def _words(view: MemberMatrix) raises -> List[Float64]:
    """The view's numbers, row by row."""
    var numbers = List[Float64]()
    for i in range(view.rows * view.cols):  # small-loop(a few words)
        if view.dtype == MEMBER_I64:
            numbers.append(Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=view.data)[unsafe_offset=i]))
        elif view.dtype == MEMBER_I32:
            numbers.append(Float64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=view.data)[unsafe_offset=i]))
        else:
            numbers.append(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data)[unsafe_offset=i]))
    return numbers^


def _arrays() raises:
    var kind = Float64(MEMBER_F64)
    var each: List[Float64] = [0.0, kind, 1.0, 6.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    var matrix: List[Float64] = [1.0, kind, 2.0, 6.0, 2.0, 0.0, 0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0]
    var whole: List[Float64] = [2.0, kind, 1.0, 2.0, 7.0, 8.0]
    var cube: List[Float64] = [3.0, Float64(MEMBER_F32), 3.0, 6.0, 1.0, 1.0, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    var given = List[List[Float64]]()
    given.append(each^)
    given.append(matrix^)
    given.append(whole.copy())
    given.append(cube^)
    for fold in range(2):  # small-loop(the folds)
        var handed = FoldHanded()
        handed.fill(MemberFitViews(), given, _rows(fold), _N, List[Int32]())
        var first: List[Float64] = [0.0, kind, 1.0, 3.0, 8.0, 9.0, 10.0]
        var second: List[Float64] = [1.0, kind, 2.0, 3.0, 2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0]
        var third: List[Float64] = [3.5, 4.5, 5.5]
        if fold == 1:
            first = [0.0, kind, 1.0, 3.0, 5.0, 6.0, 7.0]
            second = [1.0, kind, 2.0, 3.0, 2.0, 0.0, 0.0, 1.0, -1.0, 2.0, -2.0]
            third = [0.5, 1.5, 2.5]
        _same(handed.arrays[0], first, "one value a row, fold " + String(fold))
        _same(handed.arrays[1], second, "two values a row, fold " + String(fold))
        _same(handed.arrays[2], whole, "no row's values, fold " + String(fold))
        # (the array of rank 3 as its member is handed it: float32 words of 3 x 1 x 1)
        var fit = MemberCall(DeviceRoute(DEVICE_CPU))
        handed.lend(fit, False)
        require(fit.array_count == 4 and handed.block[0].dtypes[3] == Int64(MEMBER_F32)
                and handed.block[0].ranks[3] == 3 and handed.block[0].extents[3][0] == 3,
                "the array of rank 3 is lent as float32 of 3 x 1 x 1, fold " + String(fold))
        _same(_words(MemberMatrix(handed.block[0].at[3], 3, 1, MEMBER_F32)), third, "its values, fold " + String(fold))
        _ = len(handed.block)  # read through its address above


def _groups() raises:
    var ids: List[Int64] = [10, 10, 11, 11, 12, 12]
    var views = MemberFitViews()
    views.given = True
    views.groups = MemberMatrix(Int(ids.unsafe_ptr()), _N, 1, MEMBER_I64)
    for fold in range(2):  # small-loop(the folds)
        var handed = FoldHanded()
        handed.fill(views, List[List[Float64]](), _rows(fold), _N, List[Int32]())
        var want: List[Float64] = [11.0, 12.0, 12.0]
        if fold == 1:
            want = [10.0, 10.0, 11.0]
        _same(_words(handed.own.cut.groups), want, "group ids, fold " + String(fold))
    _ = len(ids)  # read through its address above


def _pairs() raises:
    var pairs: List[Int64] = [0, 1, 4, 3, 2, 5, 5, 4]
    var weights: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var views = MemberFitViews()
    views.given = True
    views.pairs = MemberMatrix(Int(pairs.unsafe_ptr()), 4, 2, MEMBER_I64)
    views.pairs_weight = MemberMatrix(Int(weights.unsafe_ptr()), 4, 1, MEMBER_F32)
    for fold in range(2):  # small-loop(the folds)
        var handed = FoldHanded()
        handed.fill(views, List[List[Float64]](), _rows(fold), _N, List[Int32]())
        var want: List[Float64] = [1.0, 0.0, 2.0, 1.0]
        var heavy: List[Float64] = [2.0, 4.0]
        if fold == 1:
            want = [0.0, 1.0]
            heavy = [1.0]
        _same(_words(handed.own.cut.pairs), want, "pairs, fold " + String(fold))
        _same(_words(handed.own.cut.pairs_weight), heavy, "their weights, fold " + String(fold))
    var twice: List[Int32] = [0, 1, 1]
    var drawn = FoldHanded()
    drawn.fill(views, List[List[Float64]](), twice, _N, List[Int32]())
    require(drawn.refusal() == "ValueError: a Gbdt member reads pairs only over a fold without repeated rows",
            "rows drawn twice: " + drawn.refusal())
    var apart: List[Int32] = [0, 2]
    var none = FoldHanded()
    none.fill(views, List[List[Float64]](), apart, _N, List[Int32]())
    require(none.refusal() == "ValueError: no pair of the given pairs has both rows in this fold",
            "no pair: " + none.refusal())
    _ = len(pairs)  # read through their addresses above
    _ = len(weights)


def _held_out(tuple: Bool) raises:
    var x: List[Float32] = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    var y: List[Int32] = [0, 1, 2, 2, 0, 2]
    var w: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var views = MemberFitViews()
    views.given = True
    views.apart = not tuple
    views.eval_x = MemberMatrix(Int(x.unsafe_ptr()), _N, 1, MEMBER_F32)
    views.eval_y = MemberMatrix(Int(y.unsafe_ptr()), _N, 1, MEMBER_I32)
    views.eval_weights = MemberMatrix(Int(w.unsafe_ptr()), _N, 1, MEMBER_F32)
    var held: List[Int32] = [0, 2]
    var handed = FoldHanded()
    if tuple:
        handed.fill(views, List[List[Float64]](), _rows(0), _N, List[Int32]())
        _same(_words(handed.own.cut.eval_x), [0.0, 10.0, 20.0, 30.0, 40.0, 50.0], "an eval_set's rows")
        _same(_words(handed.own.cut.eval_y), [0.0, 1.0, 2.0, 2.0, 0.0, 2.0], "an eval_set's codes")
    else:
        handed.fill(views, List[List[Float64]](), _rows(0), _N, held)
        _same(_words(handed.own.cut.eval_x), [30.0, 40.0, 50.0], "X_val")
        _same(_words(handed.own.cut.eval_y), [1.0, 0.0, 1.0], "y_val")
        _same(_words(handed.own.cut.eval_weights), [4.0, 5.0, 6.0], "sample_weight_val")
        var other = FoldHanded()
        other.fill(views, List[List[Float64]](), _rows(1), _N, held)
        require(other.refusal() == "eval_set contains labels outside the training vocabulary", "a class the fold lacks: "
                + other.refusal())
    _ = len(x)  # read through their addresses above
    _ = len(y)
    _ = len(w)


def _further_step() raises:
    """The set of a further step, told in words between a word before and a word after."""
    var x: List[Float32] = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    var y: List[Int32] = [0, 1, 2, 2, 0, 2]
    var views = MemberFitViews()
    views.given = True
    views.apart = True
    views.eval_x = MemberMatrix(Int(x.unsafe_ptr()), _N, 1, MEMBER_F32)
    views.eval_y = MemberMatrix(Int(y.unsafe_ptr()), _N, 1, MEMBER_I32)
    var told: List[Float64] = [-1.0]
    told.extend(views.words(False))
    told.append(-2.0)
    var held: List[Int32] = [0, 2]
    var handed = FoldHanded()
    handed.fill_below(told, [1], _rows(0), _N, held)
    require(len(told) == VIEWS_WORDS + 2 and told[0] == -1.0 and told[len(told) - 1] == -2.0, "the words around it stay")
    var read = MemberFitViews(told, 1)
    _same(_words(read.eval_x), [30.0, 40.0, 50.0], "a further step's X_val")
    _same(_words(read.eval_y), [1.0, 0.0, 1.0], "a further step's y_val")
    require(handed.refusal().byte_length() == 0, "it is handed on")
    var other = FoldHanded()
    var again: List[Float64] = [-1.0]
    again.extend(views.words(False))
    other.fill_below(again, [1], _rows(1), _N, held)
    require(other.refusal() == "eval_set contains labels outside the training vocabulary", "a class the fold lacks: "
            + other.refusal())
    _ = len(handed.below)  # read through the words above
    _ = len(x)
    _ = len(y)


def _unlabelled() raises:
    """Held-out codes of which one says no label (-1), for a fold that holds the classes 0 and 2 of three."""
    var x: List[Float32] = [0.0, 1.0, 2.0]
    var y: List[Int32] = [2, -1, 0]
    var views = MemberFitViews()
    views.given = True
    views.eval_x = MemberMatrix(Int(x.unsafe_ptr()), 3, 1, MEMBER_F32)
    views.eval_y = MemberMatrix(Int(y.unsafe_ptr()), 3, 1, MEMBER_I32)
    var held: List[Int32] = [0, 2]
    var handed = FoldHanded()
    handed.fill(views, List[List[Float64]](), _rows(0), _N, held)
    _same(_words(handed.own.cut.eval_y), [1.0, -1.0, 0.0], "a held-out row of no label")
    require(handed.refusal().byte_length() == 0, "it is handed on")
    _ = len(x)  # read through their addresses above
    _ = len(y)


def test_fold_handed() raises:
    def one_case(which: Int) raises:
        if which == 6:
            _unlabelled()
        elif which == 5:
            _further_step()
        elif which == 0:
            _arrays()
        elif which == 1:
            _groups()
        elif which == 2:
            _pairs()
        else:
            _held_out(which == 4)

    check_cases_serial("w1069a_fold_handed", 7, one_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
