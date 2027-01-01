# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A member's side of a call that names slots: its views become the words its entries read, and are put back after.

These stay beside their callers and not behind the store's table: a call whose X was tested already asks the store nothing,
and a table call would add a lookup to every such operation."""
from core.io.io_core import (
    member_device_x_bit, member_handoff_finite, member_handoff_home, member_word_view, member_words_view, member_x_word,
)
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.abi.abi_core import (
    MEMBER_HOME_HANDOFF, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_TRANSFORM, MEMBER_X_UNTESTED, MemberCall,
    MemberMatrix,
)
from core.abi.abi_calls import MEMBER_SPLITS_GIVEN


struct MemberHandoffSaved(ImplicitlyCopyable, Movable):
    """What `member_handoff_enter` changed on a call: the caller's X view and flags, and (lane w1090) a fit's y view where
    that was a slot too, and (lane w1090c) its sample weights' view, put back by `restore`."""
    var x: MemberMatrix
    var flags: Int
    var y: MemberMatrix
    var y_there: Bool
    var weights: MemberMatrix
    var w_there: Bool

    def __init__(out self, x: MemberMatrix, flags: Int):
        self.x = x
        self.flags = flags
        self.y = MemberMatrix()
        self.y_there = False
        self.weights = MemberMatrix()
        self.w_there = False

    def restore(self, call: MutPointer[MemberCall, MutUntrackedOrigin]):
        call[].x = self.x
        call[].flags = self.flags
        if self.y_there:
            call[].y = self.y
        if self.w_there:
            call[].weights = self.weights


def member_handoff_enter(call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
                         entry_tests: Bool = False) raises -> MemberHandoffSaved:
    """THE DEVICE HAND-OFF's X for a member whose entries read THE FOLD X WORD (the families whose `_fold_op` hands
    their plain operation `MemberMatrix(fold.word(), rows, cols)`): `call.x`, a whole float32 hand-off view, becomes
    that word's view. A deferred finite test (MEMBER_X_UNTESTED) is made here ON THE DEVICE (XP_DEV_FINITE: one
    status word home) and refused in the entry wording the caller maps ("X contains NaN or infinity"), so no member
    scans a hand-off X on the host; the flag is then cleared for the member's operation. The member restores the
    returned words after its operation (returned or raised: `MemberHandoffSaved.restore`). The rows never visit the
    host: the entry's upload copies the slot device to device (`fold_x_fill`). `entry_tests`: the kind's entries
    test the words they upload themselves (MEMBER_CAN_TEST_ROWS, on the device): no second test here and the flags
    are left as the caller gave them (the kind reads them as for a fold word). THE ONE PLACE a fit's y in a slot is read
    (lane w1090; MEMBER_DEVICE_Y_FIT): its view becomes the slot's word too, of its own dtype, restored with X's. One
    compare for a host y. A fit's sample weights in a slot the same way (lane w1090c; MEMBER_DEVICE_W_FIT): one compare
    for host weights."""
    var x = call[].x
    var saved = MemberHandoffSaved(x, call[].flags)
    if x.home != MEMBER_HOME_HANDOFF:  # (lane w1132c) a fit of a y alone: a series, durations (`MemberHanded`)
        saved.y = call[].y
        saved.y_there = True
        call[].y = MemberMatrix(member_x_word(saved.y), saved.y.rows, saved.y.cols, saved.y.dtype)
        return saved
    # (a fit's splits travel in the column index: MEMBER_SPLITS_GIVEN, index lists on the host, and no index of X)
    var indexed = call[].column_index.rows > 0 and (call[].flags & MEMBER_SPLITS_GIVEN) == 0
    if call[].row_index.rows > 0 or indexed:
        raise Error("TypeError: a " + estimator + " member reads a hand-off X whole (no row or column index)")
    if (x.dtype != MEMBER_F32 and x.dtype != MEMBER_F64) or x.stride != x.cols or x.offset != 0 or x.rows <= 0:
        raise Error("TypeError: a " + estimator + " member reads a hand-off X as float32 rows")
    if not entry_tests and (call[].flags & MEMBER_X_UNTESTED) != 0:
        if not member_handoff_finite(call[].route, x):
            raise Error("ValueError: mojolearn: X contains NaN or infinity (" + estimator + " member)")
        call[].flags = call[].flags & ~MEMBER_X_UNTESTED
    call[].x = MemberMatrix(member_x_word(x), x.rows, x.cols, x.dtype)  # (float64 to a kind that reads X as given alone)
    call[].x.steps = x.steps  # (audit w1108a: a recurrent network's rows x steps x features)
    if call[].y.home == MEMBER_HOME_HANDOFF:
        saved.y = call[].y
        saved.y_there = True
        call[].y = MemberMatrix(member_x_word(saved.y), saved.y.rows, saved.y.cols, saved.y.dtype)
    if call[].weights.home == MEMBER_HOME_HANDOFF:
        saved.weights = call[].weights
        saved.w_there = True
        call[].weights = MemberMatrix(member_x_word(saved.weights), saved.weights.rows, saved.weights.cols, MEMBER_F32)
    return saved


def member_w_home(call: MutPointer[MemberCall, MutUntrackedOrigin], mut held: List[Float32]) raises:
    """`member_y_home` of a fit's sample weights (lane w1090c): the weights `member_handoff_enter` left as a slot's word,
    brought home into `held` for a setting whose fit reads them on the host; counted. One compare for host weights."""
    var w = call[].weights
    if w.data >= 0:
        return
    held = member_handoff_home(call[].route, member_word_view(w.data, w.rows, w.cols))
    call[].weights = MemberMatrix(member_words_view(held, w.rows, w.cols).data, w.rows, w.cols, MEMBER_F32)


def member_y_home(call: MutPointer[MemberCall, MutUntrackedOrigin], mut held: List[Float32]) raises:
    """A fit's y that `member_handoff_enter` left as a slot's word, brought home into `held` for a setting whose fit reads y
    on the host (a class weight, a row weight, several targets): counted (`member_handoff_home`), and `call.y` is the host
    view until the member restores its call. The caller names `held` after its fit. One compare for a host y."""
    var y = call[].y
    if y.data >= 0:
        return
    held = member_handoff_home(call[].route, member_word_view(y.data, y.rows, y.cols))
    call[].y = MemberMatrix(member_words_view(held, y.rows, y.cols).data, y.rows, y.cols, y.dtype)


def member_handoff_fit(call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
                       refusal: String) raises -> MemberHandoffSaved:
    """`member_handoff_enter` for an operation whose class refuses a non-finite X in words of its own (`refusal`): the
    deferred test on the device first, before anything of the call has changed (lane w928). The member restores the answer
    after its operation, returned or raised: X, the flags, and (lane w1132c: they were left as the slots' words) a y and
    sample weights in slots."""
    var flags = call[].flags
    if (flags & MEMBER_X_UNTESTED) != 0:
        if not member_handoff_finite(call[].route, call[].x):
            raise Error(refusal)
        call[].flags = flags & ~MEMBER_X_UNTESTED
    var saved = member_handoff_enter(call, estimator)
    saved.flags = flags
    return saved


struct MemberHanded(Movable):
    """THE ONE DOOR of a prediction's hand-off X (lane w833), for the families whose entries read THE FOLD X WORD in
    PREDICT / PREDICT_PROBA / DECISION / SCORE / SCORE_SAMPLES (MEMBER_DEVICE_X_PREDICT): the family's ABI entry opens it
    before its operation and closes it after, returned or raised, and the operation finds the word where it finds a host
    address (`member_handoff_enter`, whose parameters the two after the operation are). `fits`: the family's fits read the
    word too and keep nothing of the slot (MEMBER_DEVICE_X_FIT), and so do its partial fits where it has any
    (MEMBER_DEVICE_X_STEP). Any other call pays one compare."""
    var given: Bool
    var saved: MemberHandoffSaved

    def __init__(out self, call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int, estimator: StaticString,
                 entry_tests: Bool = False, fits: Bool = False, transforms: Bool = False) raises:
        # (`transforms`, lane w1132c: and so does the family's transform, MEMBER_DEVICE_X_TRANSFORM)
        self.given = (call[].x.home == MEMBER_HOME_HANDOFF
                      and (member_device_x_bit(operation) == MEMBER_DEVICE_X_PREDICT
                           or (transforms and operation == MEMBER_OP_TRANSFORM)
                           or (fits and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PARTIAL_FIT))))
        if not self.given and fits and call[].y.home == MEMBER_HOME_HANDOFF and operation == MEMBER_OP_FIT:
            self.given = True  # (lane w1132c) a fit of a y alone, in a slot
        self.saved = MemberHandoffSaved(call[].x, call[].flags)
        if self.given:
            self.saved = member_handoff_enter(call, String(estimator), entry_tests)

    def close(self, call: MutPointer[MemberCall, MutUntrackedOrigin]):
        if self.given:
            self.saved.restore(call)
