# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF A PREDICTION THAT STAY ON THE DEVICE (lane w1041), for the member families whose PREDICT / PREDICT_PROBA /
DECISION leave their answer in a slot of the hand-off store (the door of that answer is core/member_handed_dst.mojo
`MemberHandedDst`): a slot of the call's own (`MemberLeft`), a float64 step rounded into the caller's slot
(`member_handoff_narrowed`), a kernel's class blocks put in the member's column layout there (`member_handoff_placed`).

And `member_call_at`: the one place these families' ABI entries make the caller's `MemberCall` of its address."""
from core.member_abi import MemberCall
from core.device_route import DeviceRoute
from core.fold_x_word import fold_x_slot
from core.prep_entry_table import xp_transport_call
from core.store_entry_table import xp_store_ref
from core.transport_abi import XP_DEV_NARROWED, XP_DEV_PLACED
from core.member_device_io import MemberHandoff, member_handoff_free, member_handoff_new, member_x_word
from core.member_device_io import MemberLent, member_handoff_infinite, member_y_floats  # lane w1143: `member_lent_floats`
from core.member_dtypes import MEMBER_I32


@always_inline
def member_call_at(address: Int) -> MutPointer[MemberCall, MutUntrackedOrigin]:
    """The caller's `MemberCall` at the address core/member_abi.mojo `member_call_from_spans` admitted; the caller's frame
    holds it for the whole operation (`member_call`)."""
    return MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=address)


struct MemberLeft(Movable):
    """A slot of one call's own (a step of a prediction left on the device for the next), freed when this value ends,
    returned or raised; `MemberHandoff()`: none."""
    var slot: MemberHandoff

    def __init__(out self, var slot: MemberHandoff):
        self.slot = slot^

    def __deinit__(deinit self):
        try:
            member_handoff_free(self.slot)  # (nothing without one)
        except:
            pass  # (the call's own answer or refusal stands; the store keeps the slot)


def member_left_keep(mut held: List[MemberLeft], var slot: MemberHandoff) -> Int:
    """`held` owns `slot` from here on (a fit's: until it returned); the word an entry reads it by."""
    var word = member_x_word(slot.view())
    held.append(MemberLeft(slot^))
    return word


def member_handoff_narrowed(route: DeviceRoute, src: MemberHandoff, dst: Int, words: Int) raises:
    """The slot the negative word `dst` names holds the `words` float64 words of `src` (two of its words each) as float32,
    rounded once, on the device (XP_DEV_NARROWED). One store call."""
    _ = xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_NARROWED, List[Int](),
                          [src.slot, words, fold_x_slot(dst)])


def member_lent_floats(route: DeviceRoute, mut lent: MemberLent) raises -> Bool:
    """The int32 or float64 matrix a session lent an estimator that reads float32 rows, as those rows (lane w1143): a slot of
    them made on the device (XP_DEV_INTS_F32, XP_DEV_NARROWED: each number rounded once, as the host's cast rounds it), which
    `lent` owns in the place of the first. False for a float64 matrix with a number float32 cannot hold, `lent` as it was:
    the host's cast refuses it in its words. One launch, and one test for float64."""
    var made = MemberHandoff()
    if lent.slot.dtype == MEMBER_I32:
        made = member_y_floats(route, lent.slot.view())
    else:
        made = member_handoff_new(route, lent.slot.rows, lent.slot.cols)
        member_handoff_narrowed(route, lent.slot, member_x_word(made.view()), lent.slot.rows * lent.slot.cols)
        if member_handoff_infinite(route, made.view()):  # (an infinity of the matrix's own too: the host says which)
            member_handoff_free(made)
            return False
    swap(lent.slot, made)
    member_handoff_free(made)
    return True


def member_handoff_placed(route: DeviceRoute, src: MemberHandoff, dst: Int, rows: Int, starts: List[Int],
                          steps: List[Int]) raises:
    """The slot the negative word `dst` names holds rows x len(starts) four-byte words: column c read from `src` at
    starts[c] + row * steps[c], or 0 for a negative start (XP_DEV_PLACED, x_prep/placed_device.mojo): a kernel's class
    blocks in a member's own column layout, on the device. One store call."""
    var words: List[Int] = [src.slot, src.rows * src.cols, rows, len(starts), fold_x_slot(dst)]
    for c in range(len(starts)):  # small-loop(the answer's columns, once per call)
        words.append(starts[c])
    for c in range(len(steps)):  # small-loop(the answer's columns, once per call)
        words.append(steps[c])
    _ = xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_PLACED, List[Int](), words)


def member_handoff_zeros(route: DeviceRoute, dst: Int, rows: Int, cols: Int) raises:
    """Zeros in the rows x cols slot the negative word `dst` names, made on the device (`member_handoff_placed` with no
    column taken: the one-word slot beside it is never read)."""
    var none = MemberLeft(member_handoff_new(route, 1, 1))
    member_handoff_placed(route, none.slot, dst, rows, List[Int](length=cols, fill=-1), List[Int](length=cols, fill=0))
    _ = none.slot.given()  # the slot is held up to here
