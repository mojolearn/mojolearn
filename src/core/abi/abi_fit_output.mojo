# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A fit that holds its own output, or makes the slot it leaves it in."""

#: fix-csmoke audit (a CAPABILITY bit, never a call flag; the call word's 2^38 is MEMBER_SEEDS_LENT, another word): THE FIT
#: HOLDS ITS OWN OUTPUT. A kind whose fit output is not its fitted state's operation over the training rows
#: (TargetEncoder's cross-fitted encoding, IterativeImputer's last imputation round) and whose width only its fit
#: decides: given a FIT with `fit_output` and NO dst (`dst` not given) and `result_sink` set, it appends that output as
#: ONE rank-2 field (core/sparse_result.mojo `dense_f32_result`) to the caller's result list instead of writing a dst.
#: The C root's fit output asked with no dst (capi/mojolearn_core_capi.mojo `_fit_output_result`) then fits ONCE. A
#: kind without it whose width its fit decides is fitted once and its operation run on the fitted state
comptime MEMBER_FIT_OUTPUT_HELD = 274877906944  # 2^38 (capability)
#: lane w1027 (a CAPABILITY bit, never a call flag: the call word's 2^48 is each family's own; KIND-EXACT and
#: ROUTE-EXACT, as the device hand-off bits below): THE FIT MAKES ITS OUTPUT'S SLOT. A kind with
#: MEMBER_FIT_OUTPUT_HELD whose fit computes that output on the device: given a FIT with `fit_output` TRANSFORM and a
#: dst that is a hand-off view of NO slot (`home` MEMBER_HOME_HANDOFF, `data` MEMBER_SLOT_UNMADE, `rows` the fit's
#: rows, `cols` 0: core/member_device_io.mojo `member_slot_unmade`), it makes a slot of the hand-off store once it
#: knows the width, leaves its own training output there (float32 rows x cols; none of those words comes to the host)
#: and answers the slot in `call.dst` (`data` the slot, `cols` the width) with `call.out_cols`. The CALLER owns the
#: slot from the member's return (core/member_device_io.mojo `member_handoff_adopt`, freed as any hand-off slot); a
#: fit that raises after making it frees it itself. A fit whose output has no word (rows x cols 0) answers `data`
#: MEMBER_SLOT_UNMADE with its `cols`. Asked only by a carrier whose next step reads that block on the device
#: (core/member_chain.mojo `member_fit_slotted`); every other caller keeps the host result of MEMBER_FIT_OUTPUT_HELD.
comptime MEMBER_FIT_OUTPUT_SLOT = 281474976710656  # 2^48 (capability)
#: the `data` word of a hand-off dst whose slot the fit makes (MEMBER_FIT_OUTPUT_SLOT; a slot id is never negative)
comptime MEMBER_SLOT_UNMADE = -1
