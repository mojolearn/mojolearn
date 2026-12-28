# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A MEMBER'S FIT IS HANDED BESIDE ITS ROWS, ITS y AND ITS OPTION WORDS (lane w1034a; audit w1069a: of a search's
candidates too): the arrays its class's fit declares (`StepArrays`), and the held-out rows, group ids and ranking pairs of a
gradient boosting (`MemberFitViews`, the views of a call). A Pipeline hands them to a step as they are; a search's folds are
each handed theirs (`FoldHanded`), made once a fold and read by every candidate's fit there.

THE CUT (scikit-learn 1.9.1 utils/validation.py `_check_method_params`): a keyword with as many rows as the search's X is one
value a row of X and is cut to the fold's training rows; any other reaches every fit whole. So group_id is cut, and so are
X_val, y_val and sample_weight_val where they have X's row count; an eval_set, which is a tuple of arrays, never is. Pairs
name rows of X by number: a fold's fit is handed those whose two rows it trains on, renumbered as it numbers its rows (what
a member that takes a fold's rows by number does itself: gbdt/gbdt_member.mojo `_fold_pairs`). A classifier's held-out codes
are codes of the search's classes; a fold that lacks a class is handed its own.

COST: once per fold of a fit given such keywords, one pass over each; a unit's fit pays the copy of ten views. Nothing for any
other fit. No state."""
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_HOME_HOST, MEMBER_I32, MEMBER_I64

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


struct StepArrays(Movable):
    """The array block of a fit (`MemberCall.arrays`): each array's address, rank, extents and element type in the fit's
    declared order (address 0: not given). The addresses are of the caller's words ([which, rank, the extents, the values]
    an array: core/meta_words.mojo STEP_TAKES_ARRAY) and of `extents`, both alive past the fit."""
    var at: List[Int]
    var ranks: List[Int64]
    var shapes: List[Int]
    var dtypes: List[Int64]
    var extents: List[List[Int64]]

    def __init__(out self, given: List[List[Float64]]):
        var count = 0
        for k in range(len(given)):  # small-loop(the arrays given: one or two)
            count = max(count, Int(given[k][0]) + 1)
        self.at = List[Int](length=count, fill=0)
        self.ranks = List[Int64](length=count, fill=Int64(0))
        self.shapes = List[Int](length=count, fill=0)
        self.dtypes = List[Int64](length=count, fill=Int64(MEMBER_F64))
        self.extents = List[List[Int64]](capacity=len(given))
        for k in range(len(given)):  # small-loop(the arrays given)
            var which = Int(given[k][0])
            var rank = Int(given[k][1])
            var extent = List[Int64](capacity=rank)
            for axis in range(rank):  # small-loop(one or two)
                extent.append(Int64(Int(given[k][2 + axis])))
            self.shapes[which] = Int(extent.unsafe_ptr())
            self.extents.append(extent^)  # (its elements do not move with it)
            self.ranks[which] = Int64(rank)
            self.at[which] = Int(given[k].unsafe_ptr()) + 8 * (2 + rank)

    def lend(self, mut fit: MemberCall):
        """The block into the call `fit`."""
        fit.arrays = Int(self.at.unsafe_ptr())
        fit.array_count = len(self.at)
        fit.array_ranks = Int(self.ranks.unsafe_ptr())
        fit.array_shapes = Int(self.shapes.unsafe_ptr())
        fit.array_dtypes = Int(self.dtypes.unsafe_ptr())


struct MemberFitViews(Copyable, Movable, Defaultable):
    """The held-out set, group ids and pairs of one fit's call (module note)."""
    var given: Bool
    var apart: Bool  # the held-out rows were given as keywords of their own (X_val, ..), not as an eval_set
    var eval_x: MemberMatrix
    var eval_y: MemberMatrix
    var eval_weights: MemberMatrix
    var eval_x_text: MemberMatrix
    var eval_x_text_info: MemberMatrix
    var groups: MemberMatrix
    var eval_groups: MemberMatrix
    var eval_subgroups: MemberMatrix
    var pairs: MemberMatrix
    var pairs_weight: MemberMatrix

    def __init__(out self):
        self.given = False
        self.apart = False
        self.eval_x = MemberMatrix()
        self.eval_y = MemberMatrix()
        self.eval_weights = MemberMatrix()
        self.eval_x_text = MemberMatrix()
        self.eval_x_text_info = MemberMatrix()
        self.groups = MemberMatrix()
        self.eval_groups = MemberMatrix()
        self.eval_subgroups = MemberMatrix()
        self.pairs = MemberMatrix()
        self.pairs_weight = MemberMatrix()

    def __init__(out self, call: MemberCall, apart: Bool = False):
        """Those of the fit `call`."""
        self.given = True
        self.apart = apart
        self.eval_x = call.eval_x
        self.eval_y = call.eval_y
        self.eval_weights = call.eval_weights
        self.eval_x_text = call.eval_x_text
        self.eval_x_text_info = call.eval_x_text_info
        self.groups = call.group_ids  # (`call.groups` are the splitter's of a search)
        self.eval_groups = call.eval_groups
        self.eval_subgroups = call.eval_subgroups
        self.pairs = call.pairs
        self.pairs_weight = call.pairs_weight

    def lend(self, mut fit: MemberCall):
        """Into the call `fit`."""
        fit.eval_x = self.eval_x
        fit.eval_y = self.eval_y
        fit.eval_weights = self.eval_weights
        fit.eval_x_text = self.eval_x_text
        fit.eval_x_text_info = self.eval_x_text_info
        fit.groups = self.groups
        fit.group_ids = self.groups  # (read by a Pipeline or a search, for the fit below it)
        fit.eval_groups = self.eval_groups
        fit.eval_subgroups = self.eval_subgroups
        fit.pairs = self.pairs
        fit.pairs_weight = self.pairs_weight


def step_array_rows(whole: List[Float64], rows: List[Int32], of: Int) -> List[Float64]:
    """An array of a fit ([which, rank, the extents, the values]) as the fit on `rows` of `of` rows is handed it: those rows
    of one with a value a row, any other whole. One copy of it."""
    if len(rows) == 0 or of <= 0 or Int(whole[2]) != of:
        return whole.copy()
    var rank = Int(whole[1])
    var wide = Int(whole[3]) if rank == 2 else 1
    var cut = List[Float64](capacity=2 + rank + len(rows) * wide)
    cut.append(whole[0])
    cut.append(whole[1])
    cut.append(Float64(len(rows)))
    if rank == 2:
        cut.append(whole[3])
    for i in range(len(rows)):  # driver-loop: over one fold's rows (only for a search given an array of one row a sample)
        for j in range(wide):  # small-loop(the array's columns)
            cut.append(whole[2 + rank + Int(rows[i]) * wide + j])
    return cut^


@always_inline
def _dense_words(view: MemberMatrix) -> Bool:
    """A dense host view of int32 or int64 rows, which the cuts below read; any other is left to the member's refusal."""
    return (view.given() and view.home == MEMBER_HOME_HOST and view.offset == 0 and view.stride == view.cols
            and (view.dtype == MEMBER_I32 or view.dtype == MEMBER_I64))


@always_inline
def _word(view: MemberMatrix, i: Int) -> Int64:
    if view.dtype == MEMBER_I64:
        return _I64P(unsafe_from_address=view.data)[unsafe_offset=i]
    return Int64(_I32P(unsafe_from_address=view.data)[unsafe_offset=i])


struct FoldHanded(Movable, Defaultable):
    """What every fit on one fold's rows is handed (module note): the views as the search was given them (`whole`) and as the
    fold's rows read them (`cut`), the arrays its class declares, and the words the cuts are of. `refusal`: why no fit there
    can be handed them, which is each such fit's failure."""
    var whole: MemberFitViews
    var cut: MemberFitViews
    var arrays: List[List[Float64]]
    var block: List[StepArrays]  # (none, or one: of `arrays`)
    var refusal: String
    var ids: List[Int64]
    var pairs: List[Int64]
    var pair_weights: List[Float32]
    var held_x: List[Float32]
    var held_y: List[Int32]
    var held_w: List[Float32]
    var held_keys: List[Int64]

    def __init__(out self):
        self.whole = MemberFitViews()
        self.cut = MemberFitViews()
        self.arrays = List[List[Float64]]()
        self.block = List[StepArrays]()
        self.refusal = String("")
        self.ids = List[Int64]()
        self.pairs = List[Int64]()
        self.pair_weights = List[Float32]()
        self.held_x = List[Float32]()
        self.held_y = List[Int32]()
        self.held_w = List[Float32]()
        self.held_keys = List[Int64]()

    def fill(mut self, views: MemberFitViews, arrays: List[List[Float64]], rows: List[Int32], of: Int, held: List[Int32]):
        """This fold's: the fits on `rows` of the search's `of` rows (none: on every row, the refit), whose y holds the
        classes `held` alone (none: every class)."""
        self.whole = views.copy()
        self.cut = views.copy()
        for k in range(len(arrays)):  # small-loop(the arrays given: one or two)
            self.arrays.append(step_array_rows(arrays[k], rows, of))
        if len(self.arrays) > 0:
            self.block.append(StepArrays(self.arrays))
        if not views.given:
            return
        if len(rows) > 0:
            self._cut_groups(rows, of)
            self._cut_pairs(rows, of)
            if views.apart and views.eval_x.rows == of:
                self._cut_held_out(rows)
        if len(held) > 0 and self.cut.eval_y.given() and self.cut.eval_y.dtype == MEMBER_I32:
            self._recode(held)

    def _cut_groups(mut self, rows: List[Int32], of: Int):
        var view = self.whole.groups
        if view.rows != of or view.cols != 1 or not _dense_words(view):
            return
        self.ids = List[Int64](capacity=len(rows))
        for i in range(len(rows)):  # driver-loop: over one fold's rows (their group ids)
            self.ids.append(_word(view, Int(rows[i])))
        self.cut.groups = MemberMatrix(Int(self.ids.unsafe_ptr()), len(self.ids), 1, MEMBER_I64)

    def _cut_pairs(mut self, rows: List[Int32], of: Int):
        """The pairs of the fold's rows, in the order they were given. One that names no two rows of X is left for the
        member, which refuses it by its place."""
        var view = self.whole.pairs
        if view.cols != 2 or not _dense_words(view):
            return
        var weighted = self.whole.pairs_weight.rows > 0
        if weighted and not (self.whole.pairs_weight.rows == view.rows and self.whole.pairs_weight.dense_host(MEMBER_F32)):
            return
        var place = List[Int32](length=of, fill=Int32(-1))
        for i in range(len(rows)):  # driver-loop: over one fold's rows (each one's number there)
            if place[Int(rows[i])] >= 0:
                self.refusal = String("ValueError: a Gbdt member reads pairs only over a fold without repeated rows")
                return
            place[Int(rows[i])] = Int32(i)
        self.pairs = List[Int64](capacity=2 * view.rows)
        var weights = _F32P(unsafe_from_address=self.whole.pairs_weight.data)
        for i in range(view.rows):  # driver-loop: over the pairs of a search given them
            var winner = Int(_word(view, 2 * i))
            var loser = Int(_word(view, 2 * i + 1))
            if winner < 0 or winner >= of or loser < 0 or loser >= of or winner == loser:
                self.pairs = List[Int64]()
                return
            if place[winner] < 0 or place[loser] < 0:
                continue
            self.pairs.append(Int64(place[winner]))
            self.pairs.append(Int64(place[loser]))
            if weighted:
                self.pair_weights.append(weights[unsafe_offset=i])
        if len(self.pairs) == 0:
            self.refusal = String("ValueError: no pair of the given pairs has both rows in this fold")
            return
        self.cut.pairs = MemberMatrix(Int(self.pairs.unsafe_ptr()), len(self.pairs) // 2, 2, MEMBER_I64)
        if weighted:
            self.cut.pairs_weight = MemberMatrix(Int(self.pair_weights.unsafe_ptr()), len(self.pair_weights), 1)

    def _cut_held_out(mut self, rows: List[Int32]):
        """The held-out rows at `rows`: their X (dense float32, and the keys of a table's columns of texts), their y (a word
        each: float32, or a class code) and their weights, each where it has a row for each."""
        var x = self.whole.eval_x
        var n = len(rows)
        if not x.dense_host(MEMBER_F32):
            return
        var src = _F32P(unsafe_from_address=x.data)
        self.held_x = List[Float32](capacity=n * x.cols)
        for i in range(n):  # driver-loop: over one fold's rows (the held-out rows of the same numbers)
            for j in range(x.cols):  # small-loop(the columns)
                self.held_x.append(src[unsafe_offset=Int(rows[i]) * x.cols + j])
        self.cut.eval_x = MemberMatrix(Int(self.held_x.unsafe_ptr()), n, x.cols)
        var y = self.whole.eval_y
        if y.rows == x.rows and (y.dense_host(MEMBER_F32) or y.dense_host(MEMBER_I32)):
            var words = _I32P(unsafe_from_address=y.data)
            self.held_y = List[Int32](capacity=n)
            for i in range(n):  # driver-loop: the same
                self.held_y.append(words[unsafe_offset=Int(rows[i])])
            self.cut.eval_y = MemberMatrix(Int(self.held_y.unsafe_ptr()), n, 1, y.dtype)
        var w = self.whole.eval_weights
        if w.rows == x.rows and w.dense_host(MEMBER_F32):
            var each = _F32P(unsafe_from_address=w.data)
            self.held_w = List[Float32](capacity=n)
            for i in range(n):  # driver-loop: the same
                self.held_w.append(each[unsafe_offset=Int(rows[i])])
            self.cut.eval_weights = MemberMatrix(Int(self.held_w.unsafe_ptr()), n, 1)
        var keys = self.whole.eval_x_text  # (a row a column of texts, a column a held-out row)
        if keys.cols == x.rows and keys.dense_host(MEMBER_I64):
            var words = _I64P(unsafe_from_address=keys.data)
            self.held_keys = List[Int64](capacity=keys.rows * n)
            for c in range(keys.rows):  # small-loop(the columns of texts)
                for i in range(n):  # driver-loop: the same
                    self.held_keys.append(words[unsafe_offset=c * keys.cols + Int(rows[i])])
            self.cut.eval_x_text = MemberMatrix(Int(self.held_keys.unsafe_ptr()), keys.rows, n, MEMBER_I64)

    def _recode(mut self, held: List[Int32]):
        """The held-out codes as codes of the classes `held` that the fold's y holds, ascending; one of another class is
        refused as a fit on those rows alone refuses its label."""
        var y = self.cut.eval_y
        var words = _I32P(unsafe_from_address=y.data)
        var codes = List[Int32](capacity=y.rows)
        for i in range(y.rows):  # driver-loop: over the held-out rows (their class among the fold's)
            var code = Int32(-1)
            for c in range(len(held)):  # small-loop(the classes)
                if held[c] == words[unsafe_offset=i]:
                    code = Int32(c)
            if code < 0:
                self.refusal = String("eval_set contains labels outside the training vocabulary")
                return
            codes.append(code)
        self.held_y = codes^
        self.cut.eval_y = MemberMatrix(Int(self.held_y.unsafe_ptr()), y.rows, 1, MEMBER_I32)

    def lend(self, mut fit: MemberCall, by_index: Bool):
        """Into the call of a fit on the fold's rows. `by_index`: the member is handed the whole X and the rows' numbers, by
        which it takes its group ids and pairs too, as it does its y."""
        if self.cut.given:
            self.cut.lend(fit)
            if by_index:
                fit.groups = self.whole.groups
                fit.group_ids = self.whole.groups
                fit.pairs = self.whole.pairs
                fit.pairs_weight = self.whole.pairs_weight
        if len(self.block) > 0:
            self.block[0].lend(fit)
