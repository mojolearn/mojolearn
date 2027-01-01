# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT'S HELD-OUT LABELS, WITHOUT THE DOOR (audit w1185a, 2026-12-30): the held-out set of a call, and of each step of a
Pipeline or a search told of its steps' keywords, as codes of the fit's classes or as the numbers they are. The door
runs them after its one encoding of y, and the C fit's steps (core/member_state_ops.mojo) where a fit-time admission
encoded y; they read the label tables (core/member_labels.mojo), the views' words (core/member_fit_handed.mojo) and the
input cast (core/member_host_cast.mojo), and nothing of the door."""
from core.member_dtypes import MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_core import MEMBER_FIT_OPTIONS, MemberCall, MemberMatrix
from core.member_fit_handed import MemberFitViews, VIEWS_LABELS, VIEWS_WORDS
from core.member_host_cast import member_host_cast
from core.member_label_one import member_label_words_read
from core.member_labels import MEMBER_LABELS_TEXT, MemberLabels, member_labels_codes
from core.meta_words import meta_steps_wide
from std.memory import bitcast


struct HeldOutCodes(Movable, Defaultable):
    """The codes of a fit's held-out labels, or the numbers they are where the fit's y is numbers, which its call and its
    option words name: alive past the member's FIT."""
    var own: List[Int32]
    var steps: List[List[Int32]]
    var numbers: List[List[Float32]]

    def __init__(out self):
        self.own = List[Int32]()
        self.steps = List[List[Int32]]()
        self.numbers = List[List[Float32]]()


def _held_out_words(mut call: MemberCall, mut words: List[Float64]) raises -> Bool:
    """The option words that tell a Pipeline or a search its steps' keywords (core/member_fit_arrays.mojo) taken out of the
    call as the last of `words`, where the held-out sets among them are written over; False: it was told none."""
    if (call.flags & MEMBER_FIT_OPTIONS) == 0 or call.param_count <= 0:
        return False
    words.extend(member_label_words_read(MemberMatrix(call.params, call.param_count, 1, MEMBER_F64)))
    call.flags &= ~MEMBER_FIT_OPTIONS
    call.params = 0
    call.param_count = 0
    return True


def member_held_out_codes(labels: MemberLabels, mut call: MemberCall, est: String, mut words: List[Float64],
                          mut held: HeldOutCodes, unlabelled: Bool = False) raises:
    """A classifier's held-out labels as codes of THIS fit's classes `labels`: the call's (`_eval_label_codes`), and, of a
    Pipeline or a search told of its steps' keywords in option words (core/member_fit_arrays.mojo), the further steps' own
    (`_step_label_codes`): those words are then the last of `words`, and the call names them no longer. The door runs it
    after its one encoding of y, and core/member_state_ops.mojo where a fit-time admission encoded y. `unlabelled`: y's
    rows of the label -1 have the code -1 (core/meta_words.mojo `MetaAdmitFit`), and so do held-out ones. Once per fit given
    held-out labels."""
    _eval_label_codes(labels, call.eval_y, est, held.own, unlabelled)
    if _held_out_words(call, words):
        _step_label_codes(labels, words, est, held.steps, unlabelled)


def member_held_out_numbers(mut call: MemberCall, mut words: List[Float64], mut held: HeldOutCodes) raises:
    """The held-out labels of the classifier steps of a fit whose y is numbers (a Pipeline that ends in no classifier, or a
    search of one), cast to float32 as that y is (`member_host_cast`): the Pipeline codes both by one table, the classes of
    the rows it is fitted on (ensemble/meta_pipeline_run.mojo `pipe_held_out`), so each fold of a search by its own.
    scikit-learn 1.9.1 pipeline.py hands a step the keywords that name it, whatever the last step is (audit w1087a: labels
    of int32 were read as codes, any other refused). Labels given as texts stay so, and are refused there. The further
    steps' as `member_held_out_codes` writes them. Once per fit given held-out labels."""
    _held_out_number(call.eval_y, held.numbers)
    if not _held_out_words(call, words):
        return
    var wide = meta_steps_wide(words)
    for w in range(len(wide)):  # small-loop(the further steps given a set: none for most fits)
        if words[wide[w] + VIEWS_LABELS] == 0.0:
            continue
        var views = MemberFitViews(words, wide[w])
        _held_out_number(views.eval_y, held.numbers)
        var told = views.words(False)
        for k in range(VIEWS_WORDS):  # small-loop(the views' words)
            words[wide[w] + k] = told[k]


def _held_out_number(mut y: MemberMatrix, mut held: List[List[Float32]]) raises:
    """One held-out y of `member_held_out_numbers`: a float32 one stays where it is, a cast one is kept in `held`."""
    if (y.dtype & 255) == MEMBER_LABELS_TEXT:
        return
    var words = List[Float32]()
    y = member_host_cast(y, True, words, True)
    held.append(words^)  # (their buffer does not move with the list that holds it)


def _step_label_codes(labels: MemberLabels, mut words: List[Float64], est: String, mut held: List[List[Int32]],
                      unlabelled: Bool) raises:
    """The held-out labels of each further step of a Pipeline given a set of its own (lane w1087: told in `words`,
    core/member_fit_handed.mojo `MemberFitViews.words`), coded as the call's are (`_eval_label_codes`), and the words made
    the codes'. Once per fit given held-out labels by name: a scan of its steps' keywords."""
    var wide = meta_steps_wide(words)
    for w in range(len(wide)):  # small-loop(the further steps given a set: none for most fits)
        if words[wide[w] + VIEWS_LABELS] == 0.0:
            continue
        var views = MemberFitViews(words, wide[w])
        var codes = List[Int32]()
        _eval_label_codes(labels, views.eval_y, est, codes, unlabelled)
        var told = views.words(False)
        for k in range(VIEWS_WORDS):  # small-loop(the views' words)
            words[wide[w] + k] = told[k]
        held.append(codes^)  # the codes' buffer does not move with the list that holds it


def _eval_label_codes(labels: MemberLabels, mut y: MemberMatrix, est: String, mut held: List[Int32],
                      unlabelled: Bool) raises:
    """W4 (lane parity-classic2): a boosting classifier's RAW held-out labels (`y`, the call's `eval_y`, as given) coded
    against THIS fit's classes `labels` (the one encode of y the fit just made), into int32 codes in `held`, which
    `y` then views (the caller keeps `held` alive past FIT): the form the member reads a classifier's
    held-out codes in, as the fit's own (gbdt/gbdt_member.mojo `_fit_body`). The door's words (bindings/
    trees_public_gbdt_fit_door.mojo `_adapter_eval`): labels of another kind (`_label_kind`) or a label outside the
    training classes refuse with "eval_set contains labels outside the training vocabulary". Once per fit given
    eval_set: one binary search per eval label (member_labels_codes), one test per code. Lane w726: they were handed
    as float32, which the member refuses, so no classifier took a held-out set. `unlabelled` (audit w1087a): the label -1
    is y's mark of a row without a label, whose code -1 it has here too: a second search, for such a fit alone."""
    # (lane care-spine: the refusal's text is a literal at its raises; it was a String built before any check)
    if labels.is_text() != ((y.dtype & 255) == MEMBER_LABELS_TEXT):
        raise Error("eval_set contains labels outside the training vocabulary")
    member_labels_codes(labels, y, est, held)
    var marks = List[Int32]()  # 0 for the label -1, where that is no class
    if unlabelled:
        var mark: List[UInt64] = [bitcast[DType.uint64](Int64(-1))]
        member_labels_codes(MemberLabels(MEMBER_I64, mark^), y, est, marks)
    for i in range(len(held)):  # native input marshaling: the eval labels' codes, once per fit given eval_set
        if held[i] < 0 and (not unlabelled or marks[i] != 0):
            raise Error("eval_set contains labels outside the training vocabulary")
    y = MemberMatrix(Int(held.unsafe_ptr()), len(held), 1, MEMBER_I32)
