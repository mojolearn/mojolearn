# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The words of the resample table's operation RS_OP_LENT_ROWS (lane w1280; resample/lent_rows.mojo has what each does), read by the
function entry (resample/fn_entry.mojo) and by both columns' tables. No import."""

comptime RS_OP_LENT_ROWS = 14

#: host words into device words
comptime LR_UP = 0
#: device words as they are
comptime LR_COPY = 1
#: value i at place 2 i + word 2 (one sample of a pair)
comptime LR_PAIR = 2
#: value i is the source's i // word 2
comptime LR_REPEAT = 3
#: the source's lines, word 3 values each, laid with word 2 lines side by side: value i is line (i mod word 2)'s value i // word 2
comptime LR_TURN = 4
#: every value the float32 the call gives
comptime LR_FILL = 5
#: slices one after another, word 2 values each, word 3 words of the source from one to the next
comptime LR_LAY = 6
