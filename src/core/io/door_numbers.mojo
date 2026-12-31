# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE DOOR's numbers: the first integer of an XP_DEV_DOOR call (core/transport_abi.mojo) names the work, which
x_prep/device_door.mojo does in the library that owns the store. A leaf: it imports nothing.

    number                addresses                                   integers after the number         answer
    DOOR_LABEL_CODES      [List[UInt64] of classes]                   [src, n, kind]                   slot, or -1
    DOOR_RECODED         [table int32 x (k + 1)]                     [codes, n, k]                    slot, or -1
    DOOR_LABELLED         [table int32 x k words]                     [src, n, width, k, words]        slot, or -1
    DOOR_WIDENED          []                                          [src, n_words]                   slot
    DOOR_SHUFFLES         []                                          [m, repeats, seed, stream]       slot
    DOOR_ENTRIES          [List[Int32] of starts, of columns,         [src, n, d]                      the entries
                           List[Float32] of values]

`kind`: what the labels are, x_prep/label_codes_device.mojo LABEL_WORDS_* (0 float32 classes, 1 int32, 3 any finite number).
"""
comptime DOOR_LABEL_CODES = 0
comptime DOOR_RECODED = 1
comptime DOOR_LABELLED = 2
comptime DOOR_WIDENED = 3
comptime DOOR_SHUFFLES = 4
comptime DOOR_ENTRIES = 5
comptime DOOR_COUNT = 6
