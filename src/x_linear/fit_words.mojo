# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TARGET WORDS OF AN x_linear FIT WHOSE y OR SAMPLE WEIGHTS LIE IN A DEVICE SLOT (lane w1090f; core/member_abi.mojo
MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT): what x_linear/xlinear_member.mojo and door_run.mojo do to host targets before an
entry reads them, done where they lie. An entry reads its targets at ONE address word, [targets | weights | fold ids | ...]:
host words, or THE FOLD X WORD of a slot (core/fold_x_device.mojo `fold_x_fill`), so a joined block is a slot laid out on the
device (`fw_block`, core/member_device_io.mojo `member_handoff_block`), and a cv split's rows are taken there: by the split's
row numbers (`fw_rows`), or by each row's fold where the folds were made there too (`XlFoldSides`).

OWNERSHIP: every slot made here goes into the caller's `held`, freed when that list ends, so the caller keeps it past the
last entry that reads a word of it. A word given is never freed here.

COST: once a fit, or once a split, of a fit given y or weights in a slot. No other fit comes here. No state."""
from core.admitted_weights import WEIGHTS_WORDS_NONFINITE
from core.device_route import DeviceRoute
from core.member_class_weight_there import member_class_counts_there
from core.member_device_io import (
    MemberBlockParts, MemberHandoff, member_handoff_adopt, member_handoff_block, member_handoff_class_rows,
    member_handoff_class_weight_rows, member_handoff_columns, member_handoff_input, member_handoff_new,
    member_handoff_rows_at, member_handoff_weight_marks, member_word_view, member_x_word,
    HANDED_W_NONFINITE, HANDED_W_POSITIVE,
)
from core.member_predict_dst import MemberLeft
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from x_linear.linear_entry_table_ext import XL_FOLD_IDS_ADDRESSES, XL_FOLD_IDS_INTS, XL_OP_FOLD_IDS

#: a training row's mark in `XlFoldSides`, float32 1.0 read as the int32 `member_handoff_class_rows` compares
comptime _TRAIN_MARK = 0x3F800000


def fw_keep(mut held: List[MemberLeft], var slot: MemberHandoff) -> Int:
    """`held` owns `slot` from here on; the word an entry reads it by."""
    var word = member_x_word(slot.view())
    held.append(MemberLeft(slot^))
    return word


def fw_block(route: DeviceRoute, parts: MemberBlockParts, mut held: List[MemberLeft]) raises -> Int:
    """The word of `parts` laid one behind another in one slot."""
    return fw_keep(held, member_handoff_block(route, parts))


def fw_placed(route: DeviceRoute, word: Int, count: Int, mut held: List[MemberLeft]) raises -> Int:
    """`count` words as a slot's: `word` itself where it names one, else one upload of the host words there."""
    if word < 0:
        return word
    return fw_keep(held, member_handoff_input(route, word, count, 1))


def fw_rows(route: DeviceRoute, word: Int, n: Int, width: Int, rows: Int, count: Int,
            mut held: List[MemberLeft]) raises -> Int:
    """The `count` rows (int64 row numbers at the host address `rows`) of the slot of n x `width` words `word` names."""
    return fw_keep(held, member_handoff_rows_at(member_handoff_adopt(route, member_word_view(word, n, width)), rows, count))


def fw_column(route: DeviceRoute, word: Int, n: Int, width: Int, column: Int, mut held: List[MemberLeft]) raises -> Int:
    """One target of the slot of n x `width` targets `word` names, n words of its own (one target: the slot itself)."""
    if width == 1:
        return word
    var own = fw_keep(held, member_handoff_new(route, n, 1))
    var columns: List[Int32] = [Int32(column)]
    member_handoff_columns(route, member_word_view(word, n, width), columns, member_word_view(own, n, 1), 0, 1.0)
    return own


def fw_weights_check(route: DeviceRoute, word: Int, n: Int) raises:
    """x_linear/door_run.mojo `xl_row_weights_check` of n row weights in a slot, in its words: none is a NaN or an
    infinity, and one is above zero (the sample weights and the class weights they are made of were refused a negative
    one before). Three flag words come home."""
    var marks = member_handoff_weight_marks(route, member_word_view(word, n, 1))
    if (marks & HANDED_W_NONFINITE) != 0:
        raise Error(WEIGHTS_WORDS_NONFINITE)
    if (marks & HANDED_W_POSITIVE) == 0:
        raise Error("ValueError: Sample weights must contain at least one non-zero number.")


struct XlFoldSides(Movable):
    """StratifiedKFold(folds)'s splits of class codes in a slot, made there: each row's fold (XL_OP_FOLD_IDS, the body
    LogisticRegressionCV folds by) in a slot, and the rows of either side of a fold taken by it, in row order, as the
    splits' row lists would take them. `sizes`: the test rows of each fold, the few integers that come home. Empty
    (`given()` False) for every cv whose splits are row lists."""
    var ids: Int
    var n: Int
    var sizes: List[Int]
    #: the training rows' marks of fold `turned`, made once a fold
    var marks: List[MemberLeft]
    var turned: Int

    def __init__(out self):
        self.ids = 0
        self.n = 0
        self.sizes = List[Int]()
        self.marks = List[MemberLeft]()
        self.turned = -1

    def given(self) -> Bool:
        return self.ids != 0

    def make(mut self, entry: NativeDescriptorCall, route: DeviceRoute, codes: Int, n: Int, k: Int, folds: Int,
             mut held: List[MemberLeft]) raises:
        """The folds of the n int32 codes of k classes in the slot `codes` names, refused in scikit-learn's words where
        every class holds fewer rows than there are folds."""
        var counts = member_class_counts_there(route, member_word_view(codes, n, 1), k)
        var any_large = False
        for c in range(k):  # small-loop(the classes)
            any_large = any_large or Int(counts[c]) >= folds
        if not any_large:
            raise Error("ValueError: n_splits=" + String(folds) + " cannot be greater than the number of members in each "
                + "class.")
        self.ids = fw_keep(held, member_handoff_new(route, n, 1))
        var addresses: Array[Int, XL_FOLD_IDS_ADDRESSES] = [codes, self.ids]
        var ints: Array[Int, XL_FOLD_IDS_INTS] = [n, k, folds]
        var floats: Array[Float64, 0] = []
        _ = native_descriptor_call_fixed(entry, XL_OP_FOLD_IDS, addresses, ints, floats)
        self.n = n
        var tested = member_class_counts_there(route, member_word_view(self.ids, n, 1), folds)
        for f in range(folds):  # small-loop(the folds)
            self.sizes.append(Int(tested[f]))

    def turn(mut self, fold: Int):
        """`rows` answers fold `fold`'s from here on."""
        self.marks.clear()  # (the fold before's: its slot goes)
        self.turned = fold

    def rows(mut self, route: DeviceRoute, word: Int, width: Int, test: Bool, mut held: List[MemberLeft]) raises -> Int:
        """The turned fold's test or training rows of the slot of n x `width` words `word` names. The side holds a row
        (`sizes`). The fold's first training take marks its training rows, 1.0 a row of another fold and 0.0 a row of its
        own: one launch a fold."""
        var source = member_handoff_adopt(route, member_word_view(word, self.n, width))
        if test:
            var ids = member_handoff_adopt(route, member_word_view(self.ids, self.n, 1))
            return fw_keep(held, member_handoff_class_rows(source, ids, self.turned))
        if len(self.marks) == 0:
            var table = List[Float32](length=len(self.sizes), fill=Float32(1.0))
            table[self.turned] = Float32(0.0)
            self.marks.append(
                MemberLeft(member_handoff_class_weight_rows(route, member_word_view(self.ids, self.n, 1), table, -1)))
        return fw_keep(held, member_handoff_class_rows(source, self.marks[0].slot, _TRAIN_MARK))
