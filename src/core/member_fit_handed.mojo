# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A MEMBER'S FIT IS HANDED BESIDE ITS ROWS, ITS y AND ITS OPTION WORDS (lane w1034a; audit w1069a: of a search's
candidates too): the arrays its class's fit declares (`StepArrays`), and the held-out rows, group ids and ranking pairs of a
gradient boosting, or the validation_data of a recurrent network (`MemberFitViews`, the views of a call). A Pipeline hands them to a step as they are; a search's folds are
each handed theirs (`FoldHanded`), made once a fold and read by every candidate's fit there.

THE CUT (scikit-learn 1.9.1 utils/validation.py `_check_method_params`): a keyword with as many rows as the search's X is one
value a row of X and is cut to the fold's training rows; any other reaches every fit whole. So group_id is cut, and so are
X_val, y_val and sample_weight_val where they have X's row count; an eval_set or a validation_data, a tuple of arrays, never is. Pairs
name rows of X by number: a fold's fit is handed those whose two rows it trains on, renumbered as it numbers its rows (what
a member that takes a fold's rows by number does itself: gbdt/gbdt_member.mojo `_fold_pairs`). A classifier's held-out codes
are codes of the search's classes; a fold that lacks a class is handed its own. The held-out labels of a classifier step of
Pipelines that end in no classifier are numbers, as their y is, and each fold's fit codes both (audit w1087a).

AN ARRAY'S WORDS (made by core/member_fit_keyword.mojo `_array_given`): [which of the arrays the fit declares (a later item of a variadic one: the next
number), the element type the member reads, the rank, the extents, the values row-major]; a sparse matrix (UMAP's graph,
AgglomerativeClustering's connectivity) has the address of its descriptor for values, two words (AN ADDRESS IN WORDS).
THEY GO BY VIEW (the merge of lanes w1086a and w1087): whoever was given the keyword keeps the words (the C door's fit
frame, core/member_fit_arrays.mojo `FitArraysHeld.step_given`, or core/member_host_door.mojo `_fit_steps`' `step_given`),
and every fit below is told where they are (core/meta_words.mojo STEP_TAKES_ARRAY: an address and a count) and reads them
there; a fold of a search keeps its own cut of one with a value a row (`FoldHanded.arrays`, or the search run's cuts of
its candidates' steps') until its fits have returned. Before, the words were copied into the told words of every fit, with
each candidate's plan, read back a word at a time by each fit and copied once more for each step.

AN ADDRESS IN WORDS (the one form, everywhere an option word names memory): two float64 words, its high and its low 32
bits (`address_words`, `address_of_words`), each a whole number a float64 holds exactly, whatever the address's high bits.
One float64 word holds only the whole numbers of 53 bits: exact for the user addresses of today's 48-bit systems, not for
a tagged address, a 57-bit one or a kernel-half one, so no word here is an address by itself.

SEVERAL STEPS' HELD-OUT ROWS (lane w1087): a call has one set of views, the first step's that was given any; a further step's
are words of their own (`MemberFitViews.words`), addresses of what the fit's frame keeps. Those words go BY VALUE
(VIEWS_WORDS of them, whatever the rows): each fit's copy names the same views, which their keeper holds past the fit.

COST: once per fold of a fit given such keywords, one pass over each array of one value a row; a unit's fit pays the copy
of ten views. Nothing for any other fit. No state."""
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_HOME_HOST, MEMBER_I32, MEMBER_I64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_csr_input import MEMBER_LAYOUT_SPARSE

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


@always_inline
def address_words(mut told: List[Float64], at: Int):
    """The address `at` as the last two of `told` (module note, AN ADDRESS IN WORDS)."""
    told.append(Float64(at >> 32))
    told.append(Float64(at & 0xFFFFFFFF))


@always_inline
def address_of_words(high: Float64, low: Float64) -> Int:
    """The address that `address_words` wrote as `high` and `low`."""
    return (Int(high) << 32) | Int(low)


struct StepArrays(Movable):
    """The array block of a fit (`MemberCall.arrays`): each array's address, rank, extents and element type in the fit's
    declared order (address 0: not given). The addresses are of the words where their keeper has them (module note, AN
    ARRAY'S WORDS, THEY GO BY VIEW; core/meta_words.mojo STEP_TAKES_ARRAY), of `floats` where the member reads float32, and
    of `extents`: the first alive past the fit by their keeper, the others with this value, which the fit's frame names
    after the fit."""
    var at: List[Int]
    var ranks: List[Int64]
    var shapes: List[Int]
    var dtypes: List[Int64]
    var extents: List[List[Int64]]
    var floats: List[List[Float32]]

    def __init__(out self, given: List[Int]):
        """Of the arrays whose words are at the addresses `given`, read where they are (no copy of a float64 array)."""
        var count = 0
        for k in range(len(given)):  # small-loop(the arrays given: one or two)
            count = max(count, Int(_F64P(unsafe_from_address=given[k])[unsafe_offset=0]) + 1)
        self.at = List[Int](length=count, fill=0)
        self.ranks = List[Int64](length=count, fill=Int64(0))
        self.shapes = List[Int](length=count, fill=0)
        self.dtypes = List[Int64](length=count, fill=Int64(MEMBER_F64))
        self.extents = List[List[Int64]](capacity=len(given))
        self.floats = List[List[Float32]]()
        for k in range(len(given)):  # small-loop(the arrays given)
            var words = _F64P(unsafe_from_address=given[k])
            var which = Int(words[unsafe_offset=0])
            var dtype = Int(words[unsafe_offset=1])
            var rank = Int(words[unsafe_offset=2])
            var extent = List[Int64](capacity=rank)
            var values = 1  # (never more than the words hold: core/member_fit_keyword.mojo `_array_given`)
            for axis in range(rank):  # small-loop(up to three)
                extent.append(Int64(Int(words[unsafe_offset=3 + axis])))
                values *= Int(words[unsafe_offset=3 + axis])
            self.shapes[which] = Int(extent.unsafe_ptr())
            self.extents.append(extent^)  # (its elements do not move with it)
            self.ranks[which] = Int64(rank)
            self.dtypes[which] = Int64(dtype)
            if (dtype & MEMBER_LAYOUT_SPARSE) != 0:
                self.at[which] = address_of_words(words[unsafe_offset=3 + rank], words[unsafe_offset=4 + rank])
            elif dtype == MEMBER_F32:
                var floats = List[Float32](capacity=max(values, 0))
                for i in range(values):  # driver-loop: over the values of one keyword array (once per fit)
                    floats.append(Float32(words[unsafe_offset=3 + rank + i]))
                self.at[which] = Int(floats.unsafe_ptr())
                self.floats.append(floats^)  # (nor do these)
            else:
                self.at[which] = given[k] + 8 * (3 + rank)

    def lend(self, mut fit: MemberCall):
        """The block into the call `fit`."""
        fit.arrays = Int(self.at.unsafe_ptr())
        fit.array_count = len(self.at)
        fit.array_ranks = Int(self.ranks.unsafe_ptr())
        fit.array_shapes = Int(self.shapes.unsafe_ptr())
        fit.array_dtypes = Int(self.dtypes.unsafe_ptr())


#: A view among the words of `MemberFitViews.words`: its address in two words (module note, AN ADDRESS IN WORDS; lane
#: w1087 had it in one, exact only below 2^53), rows, columns, stride, element type and steps. The ten stand from word 2
#: on; VIEWS_LABELS says that their held-out y are labels.
comptime _VIEW_WORDS = 7
comptime _VIEWS_AT = 2
comptime VIEWS_LABELS = 1
comptime VIEWS_WORDS = _VIEWS_AT + 10 * _VIEW_WORDS


def _view_words(mut told: List[Float64], view: MemberMatrix):
    address_words(told, view.data)
    told.append(Float64(view.rows))
    told.append(Float64(view.cols))
    told.append(Float64(view.stride))
    told.append(Float64(view.dtype))
    told.append(Float64(view.steps))


def _view_of(words: List[Float64], first: Int, k: Int) -> MemberMatrix:
    """The k-th view of `MemberFitViews.words`, which stand from place `first` of `words` on."""
    var at = first + _VIEWS_AT + k * _VIEW_WORDS
    var view = MemberMatrix(address_of_words(words[at], words[at + 1]), Int(words[at + 2]), Int(words[at + 3]),
                            Int(words[at + 5]))
    view.stride = Int(words[at + 4])
    view.steps = Int(words[at + 6])
    return view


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

    def __init__(out self, words: List[Float64], at: Int):
        """Those that `words` said (the method of that name), from place `at` on."""
        self.given = True
        self.apart = words[at] != 0.0
        self.eval_x = _view_of(words, at, 0)
        self.eval_y = _view_of(words, at, 1)
        self.eval_weights = _view_of(words, at, 2)
        self.eval_x_text = _view_of(words, at, 3)
        self.eval_x_text_info = _view_of(words, at, 4)
        self.groups = _view_of(words, at, 5)
        self.eval_groups = _view_of(words, at, 6)
        self.eval_subgroups = _view_of(words, at, 7)
        self.pairs = _view_of(words, at, 8)
        self.pairs_weight = _view_of(words, at, 9)

    def words(self, labels: Bool) -> List[Float64]:
        """[whether the held-out rows came apart, whether their y are `labels` that the fit's classes have yet to code, the
        ten views, `_VIEW_WORDS` each]: what a step's fit is told that is not the one step whose views its call holds."""
        var told: List[Float64] = [Float64(1.0) if self.apart else Float64(0.0), Float64(1.0) if labels else Float64(0.0)]
        _view_words(told, self.eval_x)
        _view_words(told, self.eval_y)
        _view_words(told, self.eval_weights)
        _view_words(told, self.eval_x_text)
        _view_words(told, self.eval_x_text_info)
        _view_words(told, self.groups)
        _view_words(told, self.eval_groups)
        _view_words(told, self.eval_subgroups)
        _view_words(told, self.pairs)
        _view_words(told, self.pairs_weight)
        return told^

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


def step_array_rows(at: Int, rows: List[Int32], of: Int) -> List[Float64]:
    """The words of an array of a fit (module note, AN ARRAY'S WORDS), which are at `at`, as the fit on `rows` of `of` rows
    is handed them, where that is not as they are: those rows of one with a value a row. EMPTY for any other, which every
    fit is handed whole, where its keeper has it: an array of another first extent, and a sparse matrix (one of a row a
    sample is square, so no fold's fit can read it, and the member says so). One gather of an array that is cut; no copy of
    one that is not (it was copied a fold)."""
    var whole = _F64P(unsafe_from_address=at)
    if (at == 0 or len(rows) == 0 or of <= 0 or Int(whole[unsafe_offset=3]) != of
            or (Int(whole[unsafe_offset=1]) & MEMBER_LAYOUT_SPARSE) != 0):
        return List[Float64]()
    var rank = Int(whole[unsafe_offset=2])
    var wide = 1
    for axis in range(1, rank):  # small-loop(the extents after the first)
        wide *= Int(whole[unsafe_offset=3 + axis])
    var cut = List[Float64](unsafe_uninit_length=3 + rank + len(rows) * wide)  # (every word written below)
    for w in range(3 + rank):  # small-loop(the words before the values)
        cut[w] = whole[unsafe_offset=w]
    cut[3] = Float64(len(rows))
    var values = 8 * (3 + rank)
    _rows_taken[DType.float64, DType.float64](at + values, rows, wide, Int(cut.unsafe_ptr()) + values)
    return cut^


def _rows_taken[S: DType, D: DType](src: Int, rows: List[Int32], width: Int, dst: Int):
    """The rows `rows`, `width` words of S each, of the host block at `src`, one after another at `dst` as words of D (S
    itself, or an int64 for an int32): the one gather of a fold's cuts. Each row is its own words, so the rows are split
    over the host's cores (lane w1155: every cut was a loop of appends on one). Once a fold and array."""
    var n = len(rows)
    if n == 0 or width <= 0:
        return
    var numbers = Int(rows.unsafe_ptr())
    var tasks = max(host_predict_task_count_work(n, n * (width + 1)), 1)  # (a row: its number, then its words moved)
    var chunk = host_predict_chunk(n, tasks)

    def _part(t: Int) {imm src, imm numbers, imm n, imm width, imm dst, imm chunk}:
        var given = MutPointer[Scalar[S], MutUntrackedOrigin](unsafe_from_address=src)
        var taken = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dst)
        var row = _I32P(unsafe_from_address=numbers)
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native input marshaling: this task's rows
            var place = Int(row[unsafe_offset=i]) * width
            for j in range(width):  # small-loop(one row's words)
                taken[unsafe_offset=i * width + j] = given[unsafe_offset=place + j].cast[D]()

    host_parallelize(_part, tasks)
    _ = len(rows)  # read through its address above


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


struct FoldViews(Movable, Defaultable):
    """One set of held-out rows, group ids and pairs for the fits on one fold's rows (module note): the views as the search
    was given them (`whole`) and as the fold's rows read them (`cut`), and the words the cuts are of. `refusal`: why no fit
    there can be handed them, which is each such fit's failure."""
    var whole: MemberFitViews
    var cut: MemberFitViews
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
        self.refusal = String("")
        self.ids = List[Int64]()
        self.pairs = List[Int64]()
        self.pair_weights = List[Float32]()
        self.held_x = List[Float32]()
        self.held_y = List[Int32]()
        self.held_w = List[Float32]()
        self.held_keys = List[Int64]()

    def fill(mut self, views: MemberFitViews, rows: List[Int32], of: Int, held: List[Int32]):
        """This fold's: the fits on `rows` of the search's `of` rows (none: on every row, the refit), whose y holds the
        classes `held` alone (none: every class)."""
        self.whole = views.copy()
        self.cut = views.copy()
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
        self.ids = List[Int64](unsafe_uninit_length=len(rows))  # (every word written below)
        if view.dtype == MEMBER_I64:
            _rows_taken[DType.int64, DType.int64](view.data, rows, 1, Int(self.ids.unsafe_ptr()))
        else:
            _rows_taken[DType.int32, DType.int64](view.data, rows, 1, Int(self.ids.unsafe_ptr()))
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
        self.held_x = List[Float32](unsafe_uninit_length=n * x.cols)  # (every word written below, and so each after it)
        _rows_taken[DType.float32, DType.float32](x.data, rows, x.cols, Int(self.held_x.unsafe_ptr()))
        self.cut.eval_x = MemberMatrix(Int(self.held_x.unsafe_ptr()), n, x.cols)
        var y = self.whole.eval_y
        if y.rows == x.rows and (y.dense_host(MEMBER_F32) or y.dense_host(MEMBER_I32)):
            self.held_y = List[Int32](unsafe_uninit_length=n)
            _rows_taken[DType.int32, DType.int32](y.data, rows, 1, Int(self.held_y.unsafe_ptr()))
            self.cut.eval_y = MemberMatrix(Int(self.held_y.unsafe_ptr()), n, 1, y.dtype)
        var w = self.whole.eval_weights
        if w.rows == x.rows and w.dense_host(MEMBER_F32):
            self.held_w = List[Float32](unsafe_uninit_length=n)
            _rows_taken[DType.float32, DType.float32](w.data, rows, 1, Int(self.held_w.unsafe_ptr()))
            self.cut.eval_weights = MemberMatrix(Int(self.held_w.unsafe_ptr()), n, 1)
        var keys = self.whole.eval_x_text  # (a row a column of texts, a column a held-out row)
        if keys.cols == x.rows and keys.dense_host(MEMBER_I64):
            self.held_keys = List[Int64](unsafe_uninit_length=keys.rows * n)
            var taken = Int(self.held_keys.unsafe_ptr())
            for c in range(keys.rows):  # driver-loop: over the columns of texts (one gather each)
                _rows_taken[DType.int64, DType.int64](keys.data + 8 * c * keys.cols, rows, 1, taken + 8 * c * n)
            self.cut.eval_x_text = MemberMatrix(Int(self.held_keys.unsafe_ptr()), keys.rows, n, MEMBER_I64)

    def _recode(mut self, held: List[Int32]):
        """The held-out codes as codes of the classes `held` that the fold's y holds, ascending; one of another class is
        refused as a fit on those rows alone refuses its label. The code -1, a row of no label (core/meta_words.mojo
        `MetaAdmitFit.unlabelled`), is no class of them and stays (audit w1087a)."""
        var y = self.cut.eval_y
        var n = y.rows
        var k = len(held)
        var codes = List[Int32](unsafe_uninit_length=n)  # (every word written below)
        var tasks = max(host_predict_task_count_work(n, 2 * n * (k + 1)), 1)
        var chunk = host_predict_chunk(n, tasks)
        var outside = List[Int32](length=tasks, fill=Int32(0))  # (a task's own word: a label of no class here)
        var words_at = y.data
        var held_at = Int(held.unsafe_ptr())
        var codes_at = Int(codes.unsafe_ptr())
        var outside_at = Int(outside.unsafe_ptr())

        def _coded(t: Int) {imm words_at, imm held_at, imm codes_at, imm outside_at, imm n, imm k, imm chunk}:
            var words = _I32P(unsafe_from_address=words_at)
            var classes = _I32P(unsafe_from_address=held_at)
            for i in range(t * chunk, min((t + 1) * chunk, n)):  # native input marshaling: this task's held-out rows
                var code = Int32(-1)
                for c in range(k):  # small-loop(the classes)
                    if classes[unsafe_offset=c] == words[unsafe_offset=i]:
                        code = Int32(c)
                if code < 0 and words[unsafe_offset=i] != -1:
                    _I32P(unsafe_from_address=outside_at)[unsafe_offset=t] = Int32(1)
                _I32P(unsafe_from_address=codes_at)[unsafe_offset=i] = code

        host_parallelize(_coded, tasks)
        _ = len(held)  # read through its address above
        for t in range(tasks):  # small-loop(one word a task)
            if outside[t] != 0:
                self.refusal = String("eval_set contains labels outside the training vocabulary")
                return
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


struct FoldHanded(Movable, Defaultable):
    """What every fit on one fold's rows is handed (module note): the arrays its class declares, this fit's own views (`own`),
    and those of the steps below it that were given sets of their own (`below`). `arrays`: the fold's cut of each array of
    one value a row, kept here (an empty one: that array is handed whole, where the search's maker keeps it)."""
    var own: FoldViews
    var below: List[FoldViews]
    var arrays: List[List[Float64]]
    var block: List[StepArrays]  # (none, or one: of the arrays)

    def __init__(out self):
        self.own = FoldViews()
        self.below = List[FoldViews]()
        self.arrays = List[List[Float64]]()
        self.block = List[StepArrays]()

    def fill(mut self, views: MemberFitViews, arrays: List[Int], rows: List[Int32], of: Int, held: List[Int32]):
        """This fold's (`FoldViews.fill`), and the arrays whose words are at the addresses `arrays`, which their keeper
        holds until this fold's fits have returned (module note, THEY GO BY VIEW)."""
        var at = List[Int](capacity=len(arrays))
        for k in range(len(arrays)):  # small-loop(the arrays given: one or two)
            var cut = step_array_rows(arrays[k], rows, of)
            at.append(Int(cut.unsafe_ptr()) if len(cut) > 0 else arrays[k])
            self.arrays.append(cut^)  # (its words do not move with it)
        if len(at) > 0:
            self.block.append(StepArrays(at))
        self.own.fill(views, rows, of, held)

    def fill_below(mut self, mut told: List[Float64], wide: List[Int], rows: List[Int32], of: Int, held: List[Int32]):
        """The sets of the steps below among the words `told` that this fold's fits are told (core/meta_words.mojo), each at
        a place of `wide`: cut to the fold, and the words made the cut's."""
        for w in range(len(wide)):  # small-loop(the further steps given a set)
            var one = FoldViews()
            one.fill(MemberFitViews(told, wide[w]), rows, of, held)
            var cut = one.cut.words(False)
            for k in range(VIEWS_WORDS):  # small-loop(the views' words)
                told[wide[w] + k] = cut[k]
            self.below.append(one^)  # (its words' buffers do not move with it)

    def refusal(self) -> String:
        """Why no fit on the fold can be handed them (empty: each can)."""
        for k in range(len(self.below)):  # small-loop(the further steps given a set: none for most fits)
            if self.below[k].refusal.byte_length() > 0:
                return self.below[k].refusal.copy()
        return self.own.refusal.copy()

    def lend(self, mut fit: MemberCall, by_index: Bool):
        """Into the call of a fit on the fold's rows (`FoldViews.lend`)."""
        self.own.lend(fit, by_index)
        if len(self.block) > 0:
            self.block[0].lend(fit)
