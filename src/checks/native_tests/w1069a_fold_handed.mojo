# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE FITS OF A SEARCH'S FOLD ARE HANDED (audit w1069a; core/member_fit_handed.mojo `FoldHanded`). Six rows, two folds:
the first trains on the rows 3, 4, 5, the second on 0, 1, 2. Every word is worked by hand from the rule: a keyword with a row
for each row of X keeps the fold's, in their order; a pair stays where both of its rows do, by their new numbers.

  case 0  the arrays: [5, 6, 7, 8, 9, 10], one value a row, is 8, 9, 10 and 5, 6, 7; the rows i, -i of a matrix are 3, -3,
          4, -4, 5, -5 and 0, 0, 1, -1, 2, -2; two values are no row's and reach both folds whole, where their keeper has
          them (the merge of lanes w1086a and w1087: an array is read by its address; only a cut is the fold's own).
  case 1  the group ids 10, 10, 11, 11, 12, 12 are 11, 12, 12 and 10, 10, 11.
  case 2  the pairs (0, 1), (4, 3), (2, 5), (5, 4) of the weights 1, 2, 3, 4: (1, 0) and (2, 1) of 2 and 4; and (0, 1) of 1.
          Rows drawn twice are refused, and so is a fold that holds no pair.
  case 3  held-out rows given as X_val = 0, 10, .. 50, y_val = the codes 0, 1, 2, 2, 0, 2 and weights 1 .. 6: 30, 40, 50 of
          the weights 4, 5, 6. That fold holds the classes 0 and 2, so its codes are 1, 0, 1; the other holds them too, and
          its held-out class 1 is refused.
  case 4  the same rows given as an eval_set, a tuple, reach a fold whole.
  case 5  the rows of case 3 as those of a further step, told in words: cut the same way, the words around them as they were.
  case 6  the held-out codes 2, -1, 0, of which -1 is a row of no label, for a fold of the classes 0 and 2: 1, -1, 0.
  case 7  the words a fit is told of six keywords (core/meta_words.mojo THE WORDS OF ONE KEYWORD): where each stands, that
          the weights, the group ids and the arrays' words are named by address and read back at the same address, and
          where a set of held-out rows stands among them (`_step_words` has the count).
  case 8  an address of more than 53 bits, in two words, whole (`_far_address`).
Case 0 also: 0.5, 1.5, .. 5.5 as an array of 6 x 1 x 1 for a member that reads float32: 3.5, 4.5, 5.5 and 0.5, 1.5, 2.5.

Fail-proof: w1069a-fold-array-first-rows (case 0), w1069a-fold-groups-first-rows (case 1), w1069a-fold-pairs-unnumbered
(case 2), w1087a-fold-unlabelled-refused (case 6), w1086a4-steps-wide-row-words (case 7), w1086a4-fold-whole-array-dropped
(case 7), w1086a4-address-one-word (case 8); w1069a-fold-array-first-rows hits case 7 too (the one cut of both callers)."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.abi.abi_core import MemberCall, MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.device_route import DeviceRoute, DEVICE_CPU
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.member_fit_handed import FoldHanded, MemberFitViews, VIEWS_WORDS
from core.member_fit_handed import StepArrays, address_words, address_of_words, step_array_rows
from core.meta_words import (
    MetaStepWeights, meta_steps_words, meta_steps_words_fold, meta_steps_wide, meta_told_given, STEP_TAKES_ARRAY,
    STEP_TAKES_GROUPS, STEP_TAKES_OPTIONS, STEP_TAKES_VIEWS,
)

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
    var given_at = List[Int]()  # (where each one's words are: a fold reads them there and keeps its own cuts alone)
    for k in range(len(given)):  # small-loop(the arrays)
        given_at.append(Int(given[k].unsafe_ptr()))
    for fold in range(2):  # small-loop(the folds)
        var handed = FoldHanded()
        handed.fill(MemberFitViews(), given_at, _rows(fold), _N, List[Int32]())
        var first: List[Float64] = [0.0, kind, 1.0, 3.0, 8.0, 9.0, 10.0]
        var second: List[Float64] = [1.0, kind, 2.0, 3.0, 2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0]
        var third: List[Float64] = [3.5, 4.5, 5.5]
        if fold == 1:
            first = [0.0, kind, 1.0, 3.0, 5.0, 6.0, 7.0]
            second = [1.0, kind, 2.0, 3.0, 2.0, 0.0, 0.0, 1.0, -1.0, 2.0, -2.0]
            third = [0.5, 1.5, 2.5]
        _same(handed.arrays[0], first, "one value a row, fold " + String(fold))
        _same(handed.arrays[1], second, "two values a row, fold " + String(fold))
        # (no row's values are handed whole WHERE THEIR KEEPER HAS THEM: no cut is kept, and the block names the values
        # after the four words before them in the keeper's own words)
        require(len(handed.arrays[2]) == 0 and handed.block[0].at[2] == given_at[2] + 8 * 4,
                "no row's values are handed where they are, fold " + String(fold))
        require(handed.block[0].at[0] == Int(handed.arrays[0].unsafe_ptr()) + 8 * 4,
                "one value a row is handed from the fold's own cut, fold " + String(fold))
        # (the array of rank 3 as its member is handed it: float32 words of 3 x 1 x 1)
        var fit = MemberCall(DeviceRoute(DEVICE_CPU))
        handed.lend(fit, False)
        require(fit.array_count == 4 and handed.block[0].dtypes[3] == Int64(MEMBER_F32)
                and handed.block[0].ranks[3] == 3 and handed.block[0].extents[3][0] == 3,
                "the array of rank 3 is lent as float32 of 3 x 1 x 1, fold " + String(fold))
        _same(_words(MemberMatrix(handed.block[0].at[3], 3, 1, MEMBER_F32)), third, "its values, fold " + String(fold))
        _ = len(handed.block)  # read through its address above
    _ = len(given)  # read through `given_at` above


def _groups() raises:
    var ids: List[Int64] = [10, 10, 11, 11, 12, 12]
    var views = MemberFitViews()
    views.given = True
    views.groups = MemberMatrix(Int(ids.unsafe_ptr()), _N, 1, MEMBER_I64)
    for fold in range(2):  # small-loop(the folds)
        var handed = FoldHanded()
        handed.fill(views, List[Int](),_rows(fold), _N, List[Int32]())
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
        handed.fill(views, List[Int](),_rows(fold), _N, List[Int32]())
        var want: List[Float64] = [1.0, 0.0, 2.0, 1.0]
        var heavy: List[Float64] = [2.0, 4.0]
        if fold == 1:
            want = [0.0, 1.0]
            heavy = [1.0]
        _same(_words(handed.own.cut.pairs), want, "pairs, fold " + String(fold))
        _same(_words(handed.own.cut.pairs_weight), heavy, "their weights, fold " + String(fold))
    var twice: List[Int32] = [0, 1, 1]
    var drawn = FoldHanded()
    drawn.fill(views, List[Int](),twice, _N, List[Int32]())
    require(drawn.refusal() == "ValueError: a Gbdt member reads pairs only over a fold without repeated rows",
            "rows drawn twice: " + drawn.refusal())
    var apart: List[Int32] = [0, 2]
    var none = FoldHanded()
    none.fill(views, List[Int](),apart, _N, List[Int32]())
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
        handed.fill(views, List[Int](),_rows(0), _N, List[Int32]())
        _same(_words(handed.own.cut.eval_x), [0.0, 10.0, 20.0, 30.0, 40.0, 50.0], "an eval_set's rows")
        _same(_words(handed.own.cut.eval_y), [0.0, 1.0, 2.0, 2.0, 0.0, 2.0], "an eval_set's codes")
    else:
        handed.fill(views, List[Int](),_rows(0), _N, held)
        _same(_words(handed.own.cut.eval_x), [30.0, 40.0, 50.0], "X_val")
        _same(_words(handed.own.cut.eval_y), [1.0, 0.0, 1.0], "y_val")
        _same(_words(handed.own.cut.eval_weights), [4.0, 5.0, 6.0], "sample_weight_val")
        var other = FoldHanded()
        other.fill(views, List[Int](),_rows(1), _N, held)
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
    var seen = MemberFitViews(told, 1)  # (never a local named `read`: AGENTS.md part 6; lane w1087 had one here)
    _same(_words(seen.eval_x), [30.0, 40.0, 50.0], "a further step's X_val")
    _same(_words(seen.eval_y), [1.0, 0.0, 1.0], "a further step's y_val")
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
    handed.fill(views, List[Int](),_rows(0), _N, held)
    _same(_words(handed.own.cut.eval_y), [1.0, -1.0, 0.0], "a held-out row of no label")
    require(handed.refusal().byte_length() == 0, "it is handed on")
    _ = len(x)  # read through their addresses above
    _ = len(y)


def _step_words() raises:
    """THE WORDS OF ONE KEYWORD (core/meta_words.mojo), written, walked and read back. Six keywords of a fit on six rows:
    step 0's weights 1 .. 6; the group ids of case 1 for the search at step 1; step 0's array of one value a row (case 0's
    first); two option words of step 0; a set of held-out rows of step 2; step 0's array of two values, no row's.
    Two words open the group (its mark, how many follow); a keyword told by view is [path length, the step, what it takes,
    two words of an address, a count], six words; the option words are [1, 0, 1, 2, 7, 8], six; the set is [1, 2, 3,
    VIEWS_WORDS] and its words. So the keywords begin at 2, 8, 14, 20, 26 and 30 + VIEWS_WORDS, and the set's words stand at
    30."""
    var kind = Float64(MEMBER_F64)
    var x: List[Float32] = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    var views = MemberFitViews()
    views.given = True
    views.apart = True
    views.eval_x = MemberMatrix(Int(x.unsafe_ptr()), _N, 1, MEMBER_F32)
    var weights: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var ids: List[Float64] = [10.0, 10.0, 11.0, 11.0, 12.0, 12.0]
    var each: List[Float64] = [0.0, kind, 1.0, 6.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    var options: List[Float64] = [7.0, 8.0]
    var whole: List[Float64] = [2.0, kind, 1.0, 2.0, 7.0, 8.0]
    var given = MetaStepWeights()
    given.weigh([0], weights^)
    given.give([1], STEP_TAKES_GROUPS, ids^)
    given.give([0], STEP_TAKES_ARRAY, each^)
    given.give([0], STEP_TAKES_OPTIONS, options^)
    given.give([2], STEP_TAKES_VIEWS, views.words(False))
    given.give([0], STEP_TAKES_ARRAY, whole^)
    # (FIRST the walk alone, on words that hold no address a wrong walk could take for a count: a weights keyword, six words
    # from 2 on, then the set, whose words stand at 12, and four of a plan's own option words after the group. A walk that
    # skips a weights keyword as one word a row goes from its `takes` at 4 to 11, reads VIEWS_WORDS there as a path's
    # length, lands on the first word after the group, a 0, takes it for a weights keyword of no row and finds no set: it
    # fails here, before it walks words with addresses in them)
    var pair = MetaStepWeights()
    var pair_weights: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    pair.weigh([0], pair_weights^)
    pair.give([2], STEP_TAKES_VIEWS, views.words(False))
    var pair_told = meta_steps_words(pair)
    require(len(pair_told) == 12 + VIEWS_WORDS and pair_told[7] == 6.0 and pair_told[11] == Float64(VIEWS_WORDS),
            "a weights keyword and a set: " + String(len(pair_told)))
    pair_told.append(0.0)
    pair_told.append(0.0)
    pair_told.append(0.0)
    pair_told.append(0.0)
    var pair_wide = meta_steps_wide(pair_told)
    require(len(pair_wide) == 1 and pair_wide[0] == 12,
            "a set after a weights keyword stands at 12: " + String(pair_wide[0] if len(pair_wide) > 0 else -1))
    _ = pair.count()  # (its weights are named by the words above)
    var told = meta_steps_words(given)
    require(len(told) == 36 + VIEWS_WORDS and told[1] == Float64(34 + VIEWS_WORDS),
            "the words of six keywords: " + String(len(told)))
    require(told[4] == 0.0 and told[7] == 6.0 and told[10] == Float64(STEP_TAKES_GROUPS) and told[13] == 6.0
            and told[16] == Float64(STEP_TAKES_ARRAY) and told[19] == 10.0 and told[23] == 2.0 and told[24] == 7.0
            and told[29] == Float64(VIEWS_WORDS), "each keyword's words stand where the form says")
    require(address_of_words(told[17], told[18]) == given.words_at(2),
            "an array's words are named where their keeper has them, not copied")
    var wide = meta_steps_wide(told)
    require(len(wide) == 1 and wide[0] == 30, "the set's words stand at 30: " + String(wide[0] if len(wide) > 0 else -1))
    # (read back by a fit: the same addresses, no value copied but the option words and the set's)
    var kepts = List[List[Int]]()
    var held = List[Int]()
    var values = List[Float64]()
    var valued = False
    var seen = MetaStepWeights()
    var taken = meta_told_given(Int(told.unsafe_ptr()), len(told), kepts, held, values, valued, seen)
    require(taken == len(told) and seen.count() == 6, "a fit takes every word: " + String(taken))
    require(seen.column_at(0) == given.column_at(0) and seen.column_rows(0) == 6, "the weights by view")
    require(seen.words_at(1) == given.words_at(1) and seen.words_rows(1) == 6, "the group ids by view")
    require(seen.words_at(2) == given.words_at(2) and seen.words_rows(2) == 10, "an array's words by view")
    require(len(seen.words[2]) == 0 and len(seen.words[3]) == 2 and seen.words[3][1] == 8.0, "the option words by value")
    require(len(seen.words[4]) == VIEWS_WORDS and MemberFitViews(seen.words[4], 0).eval_x.data == Int(x.unsafe_ptr()),
            "the set's words by value, its views' addresses whole")
    require(seen.words_at(5) == given.words_at(5) and seen.words_rows(5) == 6, "the second array by view")
    # (the first fold, the rows 3, 4, 5: the weights 4, 5, 6, the ids 11, 12, 12 and the array's 8, 9, 10 are the fold's
    # own cuts; the array of two values is no row's and stays where it is)
    var rows = _rows(0)
    var cut = given.weights_cut(rows)
    var cut_words = given.words_cut(rows, _N)
    require(len(cut_words[5]) == 0 and len(cut_words[3]) == 0 and len(cut_words[4]) == 0, "no cut of what is no row's")
    _same(cut_words[1], [11.0, 12.0, 12.0], "a fold's group ids")
    _same(cut_words[2], [0.0, kind, 1.0, 3.0, 8.0, 9.0, 10.0], "a fold's array")
    var fold = meta_steps_words_fold(given, rows, _N, cut, cut_words)
    var fold_read = MetaStepWeights()
    _ = meta_told_given(Int(fold.unsafe_ptr()), len(fold), kepts, held, values, valued, fold_read)
    require(fold_read.column_at(0) == Int(cut[0].unsafe_ptr()) and fold_read.column_rows(0) == 3, "a fold's weights")
    require(fold_read.words_at(1) == Int(cut_words[1].unsafe_ptr()) and fold_read.words_rows(1) == 3, "its group ids")
    require(fold_read.words_at(2) == Int(cut_words[2].unsafe_ptr()) and fold_read.words_rows(2) == 7, "its array")
    require(fold_read.words_at(5) == given.words_at(5) and fold_read.words_rows(5) == 6, "the whole array, where it is")
    var fold_wide = meta_steps_wide(fold)
    require(len(fold_wide) == 1 and fold_wide[0] == 30, "the set's words stand at 30 in a fold's words too")
    # (what goes below step 0, a Pipeline there: nothing of its own keywords, whose paths end at it; below the search at
    # step 1 its group ids, by view)
    var below = given.below(1, True)
    require(below.count() == 1 and below.takes[0] == STEP_TAKES_GROUPS and below.words_at(0) == given.words_at(1)
            and len(below.words[0]) == 0, "the group ids go below as a view")
    # (a search's own arrays, taken out by their addresses: a keyword it owns is kept by the caller's list)
    var own = MetaStepWeights()
    var own_words: List[Float64] = [1.0, kind, 1.0, 1.0, 2.0]  # (the fit's second array: one value, 2)
    own.give(List[Int](), STEP_TAKES_ARRAY, own_words^)
    own.give_view(List[Int](), STEP_TAKES_ARRAY, given.words_at(2), given.words_rows(2))
    var kept = List[List[Float64]]()
    var arrays = own.take_arrays(kept)
    require(own.count() == 0 and len(arrays) == 2 and len(kept) == 1 and arrays[0] == Int(kept[0].unsafe_ptr())
            and arrays[1] == given.words_at(2), "a search's own arrays: the owned words kept, the viewed ones where they are")
    var block = StepArrays(arrays)
    require(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=block.at[1])[unsafe_offset=0] == 2.0
            and block.at[0] == given.words_at(2) + 8 * 4,
            "the owned array's one value, read where the kept words are; the viewed one's where its keeper has them")
    _ = len(kept)  # read through their addresses above
    _ = given.count()
    _ = len(cut)
    _ = len(cut_words)
    _ = len(told)
    _ = len(fold)
    _ = len(x)


def _far_address() raises:
    """AN ADDRESS IN WORDS (core/member_fit_handed.mojo): 2^60 + 12345 is the words 2^28 and 12345, and comes back whole;
    one float64 has it as 2^60 + 12288 (its neighbours there are 256 apart). No word is read through it."""
    var far = (1 << 60) + 12345
    var told = List[Float64]()
    address_words(told, far)
    require(len(told) == 2 and told[0] == 268435456.0 and told[1] == 12345.0, "an address is its two halves")
    require(address_of_words(told[0], told[1]) == far, "and comes back whole")
    require(Int(Float64(far)) != far, "which one float64 word does not hold")
    var views = MemberFitViews()
    views.given = True
    views.eval_x = MemberMatrix(far, 2, 3, MEMBER_F32)
    var back = MemberFitViews(views.words(False), 0)
    require(back.eval_x.data == far and back.eval_x.rows == 2 and back.eval_x.cols == 3 and back.eval_x.dtype == MEMBER_F32,
            "a view's address among a set's words")
    # (a sparse matrix of 4 x 4: its descriptor's address for values)
    var sparse: List[Float64] = [0.0, Float64(MEMBER_LAYOUT_SPARSE | MEMBER_F32), 2.0, 4.0, 4.0]
    address_words(sparse, far)
    var at: List[Int] = [Int(sparse.unsafe_ptr())]
    var block = StepArrays(at)
    require(block.at[0] == far and block.ranks[0] == 2, "a sparse matrix's descriptor, named whole")
    require(len(step_array_rows(at[0], _rows(0), 4)) == 0, "and never cut")
    _ = len(sparse)  # read through its address above


def test_fold_handed() raises:
    def one_case(which: Int) raises:
        if which == 8:
            _far_address()
        elif which == 7:
            _step_words()
        elif which == 6:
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

    check_cases_serial("w1069a_fold_handed", 9, one_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
