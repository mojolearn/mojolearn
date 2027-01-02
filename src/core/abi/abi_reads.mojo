# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A FAMILY READS FROM SLOTS, SAID BY ITS OWN UNIT. A member answers these words in `call.reads` beside its capability
mask (MEMBER_OP_CAPABILITIES); the host door and the C library read them there (core/member_host_make.mojo
`member_host_said`), kept once per state in its record (`MemberSchemaRecord.reads`). They were lists of family numbers in
the host door and the C library, so a device form added to one family rebuilt every library that holds the door.

ADDING A ROW for one family: the word in that family's member, at its MEMBER_OP_CAPABILITIES answer. No other file changes,
but for four words that a composition asks of a member it has made no state of, by its family's number: Y_COLUMNS and
LABEL_COLUMNS also stand in core/member_y_columns.mojo, FIT_LABELS and FIT_MARKS in core/device_array_rule.mojo
`member_fit_labels_there` (tools/tests/test_abi_split_apply.py holds each pair equal). A word that no list here has goes at the end, at the next free bit; 0, a member that says nothing, is the host path.

THE WORD (audit w1185a): ONE 64-bit word, one encoding, written by the member and read by the host door and the C
library. Bits 0 to 31: one row each (0 to 20 are taken, 21 to 31 are free). Bits 32 to 62: the family query whose second
operand is read in a slot, plus one (0: none); bit 63 is an Int's sign and is never set. It is NOT the capability mask
and shares no number space with it or with `call.flags`: MEMBER_READS_Y_GIVEN, a capability bit
(core/abi/abi_given.mojo), is another word and no bit of this one.
ASKED ONCE A STATE: the member writes it in the capability call the construction makes anyway
(core/member_host_make.mojo `member_host_said`) and the record keeps it; a call that asks the state's mask anyway
(core/member_host_door.mojo `member_answers_there`) reads the word off that same call. No capability call is added.
A leaf: it imports nothing.
"""

#: a fit reads several columns of targets in a slot, rows x targets words row by row
comptime MEMBER_READS_Y_COLUMNS = 1
#: a fit reads several columns of class codes in a slot, rows x outputs int32 words
comptime MEMBER_READS_LABEL_COLUMNS = 2
#: inverse_transform reads its input in a slot, and leaves its answer in one, where transform does
comptime MEMBER_READS_INVERSE = 4
#: the arrays of a method that answers a RESULT may stay on the device
comptime MEMBER_READS_RESULT_THERE = 8
#: an n x n matrix ('precomputed') is read in a slot by every operation that reads rows in one
comptime MEMBER_READS_SQUARE = 16
#: ... by the fit alone
comptime MEMBER_READS_SQUARE_FIT = 32
#: a fit reads its series y in a slot, and no X
comptime MEMBER_READS_SERIES = 64
#: a slot of float64 words is read as given
comptime MEMBER_READS_WIDE = 128
#: an operation reads a slot before any fit
comptime MEMBER_READS_UNFITTED = 256
#: a fit takes its y in a slot though it is given no X
comptime MEMBER_READS_Y_ALONE = 512
#: a fit that draws splits reads y in a slot under them
comptime MEMBER_READS_Y_SPLIT = 1024
#: transform reads a second operand, y, in a slot
comptime MEMBER_READS_PAIR = 2048
#: predict_std reads its rows where predict does
comptime MEMBER_READS_STD = 4096
#: a fit_predict leaves its int32 labels in a slot
comptime MEMBER_READS_FIT_LABELS = 8192
#: decision_function and score_samples are float32 values, which the public float64 answer holds exactly
comptime MEMBER_READS_SCORES_EXACT = 16384
#: X is a vector of times, read in a slot in its own width (float32, int32 or float64), at a fit and at a predict
comptime MEMBER_READS_TIMES = 32768
#: a fit's y is read as given from a slot of float64 words, whose X beside it is made float32 rows
comptime MEMBER_READS_Y_WIDE = 65536
#: an X of int32 or float64 numbers may be made float32 rows on the device though the kind's mask says it reads X as given
comptime MEMBER_READS_X_ROUNDED = 131072
#: a fit_predict leaves an outlier detector's -1 and 1, int64 in its public answer, in an int32 slot
comptime MEMBER_READS_FIT_MARKS = 262144
#: KIND-EXACT, asked of a live state: the kind answers the operation of several members (core/abi/abi_members.mojo:
#: MEMBER_OP_FIT with MEMBER_FIT_MEMBERS). It may still refuse the whole operation on a route (raised), and answer
#: MEMBERS_ALONE of any member. A kind that does not say it is never sent the flag. (lane w1431: the word stood in
#: abi_members.mojo, where the next lane to take "the next free bit" here would not have seen it.)
comptime MEMBER_READS_MEMBERS = 524288
#: KIND-EXACT, asked of a live state: the kind scores several members in one operation (core/abi/abi_members.mojo THE
#: SCORES: MEMBER_OP_SCORE with MEMBER_FIT_MEMBERS). It may answer MEMBERS_ALONE of any member (lane w1443)
comptime MEMBER_READS_SCORE_MEMBERS = 1048576
#: KIND-EXACT, asked of a live state: the kind predicts for several members in one operation (core/abi/abi_members.mojo THE
#: PREDICTIONS: MEMBER_OP_PREDICT with MEMBER_FIT_MEMBERS). It may answer MEMBERS_ALONE of any member (lane w1448)
comptime MEMBER_READS_PREDICT_MEMBERS = 2097152
#: the family query, plus one, whose second operand is read in a slot, in the bits from here on (0: none)
comptime MEMBER_READS_QUERY_SHIFT = 32
