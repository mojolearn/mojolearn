# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOLD-OUT SPLIT OF CLASS CODES THAT LIE IN A DEVICE SLOT (lane w1090e wrote it for the SGD family, x_linear/
sgd_member.mojo; lane w1108 moved it here unchanged for the MLPs, training/mlp_member.mojo): model_selection/holdout_split.mojo's
split, which reads the codes of the first rows of the drawn order on the host, and no other word of y (of a few dozen rows
that may be every code). As the row numbers it read before, they are not counted as an array brought home. No state."""
from core.device_route import DeviceRoute
from core.member_dtypes import MEMBER_I32
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_words import member_handoff_class_counts
from core.io.io_core import member_handoff_free, member_word_view
from core.io.io_inspection import member_handoff_part
from core.io.io_columns import member_handoff_rows
from model_selection.holdout_split import holdout_codes_words, holdout_draw, holdout_quota, holdout_sizes_check

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def holdout_mask_there(route: DeviceRoute, word: Int, n: Int, n_val: Int, k: Int, seed: UInt64,
                       sample: Bool = False) raises -> List[UInt8]:
    """model_selection/holdout_split.mojo `holdout_mask` of a classifier whose n int32 codes of k classes lie in a slot (`word`, THE
    FOLD X WORD of it): the same refusals in the same order, the same draw, the same rows held out. The classes' rows are
    counted where they lie (k integers home: their quotas); the draw reads no label (`holdout_draw`); the codes are gathered
    in the drawn order on the device, and the first of them come home, a little more than the n_val rows to hold out, each
    held out while its class has a quota left, as `holdout_mask` walks the whole order. Where a class's last held-out row
    stands further on, the next part comes home, twice as long. A gather and, mostly, one or two reads, however many classes
    there are (sweep w1168: it was two launches and three waits a class); once per fit that stops early. `sample`:
    `holdout_mask`'s (lane w1179: a scorer's training rows, gbdt/stage_scorer.mojo)."""
    holdout_sizes_check(n, n_val)
    var codes = member_word_view(word, n, 1)
    codes.dtype = MEMBER_I32
    var counted = List[Int64]()
    if not member_handoff_class_counts(route, codes, k, counted):
        raise Error(holdout_codes_words(k))
    var counts = List[Int](capacity=k)
    for c in range(k):  # small-loop(classes)
        counts.append(Int(counted[c]))
    var quota = holdout_quota(counts, n, n_val, sample)
    var order = holdout_draw(n, seed)
    var numbers = List[Int64](capacity=n)
    for t in range(n):  # native input marshaling: the drawn order's row numbers, once per fit
        numbers.append(Int64(order[t]))
    var held = List[UInt8](length=n, fill=0)
    var left = 0
    for c in range(k):  # small-loop(classes)
        left += max(quota[c], 0)
    var drawn = member_handoff_rows(member_handoff_adopt(route, codes), numbers)  # the codes in the drawn order
    try:
        var at = 0
        var part = n_val + n_val // 4 + 64
        while left > 0 and at < n:  # driver-loop: over the parts read of the drawn order, each twice the one before
            var count = min(part, n - at)
            var words = member_handoff_part(drawn, at, count)
            var labels = _I32P(unsafe_from_address=Int(words.unsafe_ptr()))  # (integer words, never read as float32)
            for t in range(count):  # native data loop (one part of the drawn order, one test per row)
                var c = Int(labels[unsafe_offset=t])
                if quota[c] > 0:
                    held[order[at + t]] = 1
                    quota[c] -= 1
                    left -= 1
            _ = len(words)  # read through its address above
            at += count
            part *= 2
    finally:
        try:
            member_handoff_free(drawn)
        except:
            pass  # (the fit's own answer or refusal stands; the store keeps the slot)
    return held^
