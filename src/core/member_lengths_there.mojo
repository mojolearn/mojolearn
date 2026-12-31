# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SEQUENCES' LENGTHS WHERE THEY LIE (lane w1183): what a recurrent network's fit, prediction and score ask of the float32
lengths of `n` sequences of `steps` steps, answered on the device of a hand-off route (core/transport_abi.mojo
XP_DEV_STEPS_FILLED, x_prep/fit_words_device.mojo). `lengths` is an address word: a host address, or, below 0, the slot
that holds them (core/fold_x_word.mojo). A leaf: two store calls, one launch and one wait each. No state."""
from core.device_route import DeviceRoute
from core.member_device_io import MemberHandoff
from core.prep_entry_table import xp_transport_call
from core.resident_upload_count import handoff_slot_note
from core.store_entry_table import xp_store_ref
from core.transport_abi import STEPS_OF_CHECK, STEPS_OF_MARKS, XP_DEV_STEPS_FILLED


def member_lengths_check(route: DeviceRoute, lengths: Int, n: Int, steps: Int, operation: String,
                         padded: Bool = False) raises:
    """Refuses, in the words of sequence/lengths.mojo `check_recurrent_lengths` (`padded` as there), a length that is no
    whole number from 1 to `steps`: made before anything reads by one. One flag comes home."""
    var at: List[Int] = [lengths]
    if xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_STEPS_FILLED, at,
                         [STEPS_OF_CHECK, n * steps, steps]) != 0:
        raise Error("ValueError: " + operation + ": every length must be a whole number from 1 to the "
            + ("padded sequence length " if padded else "sequence length ") + String(steps))


def member_lengths_marks(route: DeviceRoute, lengths: Int, n: Int, steps: Int) raises -> MemberHandoff:
    """A fresh slot of n x `steps` float32 words, one column: 1 at a sequence's valid steps, 0 at its padded ones, as
    sequence/xseq_steps.mojo's step weights with no weight given. The lengths are checked ones. The caller frees it."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = n * steps
    h.cols = 1
    var at: List[Int] = [lengths]
    h.slot = xp_transport_call(h.store, XP_DEV_STEPS_FILLED, at, [STEPS_OF_MARKS, n * steps, steps])
    handoff_slot_note()
    return h^
