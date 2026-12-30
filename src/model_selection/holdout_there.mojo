# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOLD-OUT SPLIT OF CLASS CODES THAT LIE IN A DEVICE SLOT (lane w1090e wrote it for the SGD family, x_linear/
sgd_member.mojo; lane w1108 moved it here unchanged for the MLPs, training/mlp_member.mojo): model_selection/holdout_split.mojo's
split with no code on the host. No state."""
from std.memory import bitcast
from core.device_route import DeviceRoute
from core.member_abi import MEMBER_I32
from core.member_device_io import (
    MemberHandoff, member_handoff_adopt, member_handoff_class_counts, member_handoff_class_rows, member_handoff_free,
    member_handoff_input, member_handoff_part, member_handoff_rows, member_word_view,
)
from model_selection.holdout_split import holdout_codes_words, holdout_draw, holdout_quota, holdout_sizes_check


def holdout_mask_there(route: DeviceRoute, word: Int, n: Int, n_val: Int, k: Int, seed: UInt64) raises -> List[UInt8]:
    """model_selection/holdout_split.mojo `holdout_mask` of a classifier whose n int32 codes of k classes lie in a slot (`word`, THE
    FOLD X WORD of it): the same refusals in the same order, the same draw, the same rows held out, with no code on the
    host. The classes' rows are counted where they lie (k integers home: their quotas); the draw reads no label
    (`holdout_draw`); the codes are gathered in the drawn order on the device, and for each class the rows of that class in
    that order are taken there (core/member_device_io.mojo `member_handoff_class_rows`), of which the first `quota` are the
    class's held-out rows: their numbers come home, n_val in all, which is the split itself. A gather, an upload of the
    drawn row numbers and, a class, one launch and one read of a few words; once per fit that stops early."""
    holdout_sizes_check(n, n_val)
    var codes = member_word_view(word, n, 1)
    codes.dtype = MEMBER_I32
    var counted = List[Int64]()
    if not member_handoff_class_counts(route, codes, k, counted):
        raise Error(holdout_codes_words(k))
    var counts = List[Int](capacity=k)
    for c in range(k):  # small-loop(classes)
        counts.append(Int(counted[c]))
    var quota = holdout_quota(counts, n, n_val)
    var order = holdout_draw(n, seed)
    var numbers = List[Int64](capacity=n)
    var ids = List[Int32](capacity=n)
    for t in range(n):  # native input marshaling: the drawn order's row numbers, once per fit
        numbers.append(Int64(order[t]))
        ids.append(Int32(order[t]))
    var held = List[UInt8](length=n, fill=0)
    var drawn = member_handoff_rows(member_handoff_adopt(route, codes), numbers)  # the codes in the drawn order
    var rows = MemberHandoff()
    var own = MemberHandoff()
    try:
        rows = member_handoff_input(route, Int(ids.unsafe_ptr()), n, 1)  # the drawn rows' numbers, four bytes each
        for c in range(k):  # small-loop(classes: one launch and one short read each)
            if quota[c] < 1:
                continue
            own = member_handoff_class_rows(rows, drawn, c)
            var first = member_handoff_part(own, 0, quota[c])
            for q in range(quota[c]):  # native data loop (the class's held-out rows: a mark each)
                held[Int(bitcast[DType.int32](first[q]))] = 1
            member_handoff_free(own)
    finally:
        try:
            member_handoff_free(own)
            member_handoff_free(rows)
            member_handoff_free(drawn)
        except:
            pass  # (the fit's own answer or refusal stands; the store keeps the slot)
    _ = len(ids)  # read through its address by the upload above
    return held^
