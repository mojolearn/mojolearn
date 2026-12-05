# SPDX-License-Identifier: Apache-2.0
"""RUN of a classifier's per-output target columns in model selection's one fit (lane MSL, wave 6; the two row
loops moved unchanged out of bindings/msel_member_units_door.mojo `_encode_outputs` / `_encode_text_outputs`, THE
2-D y and THE LABEL TABLE of a search, a cv tool's carrier or a member fit over a classifier).

The door allocates every buffer (PACK / UNPACK: the column vector the label encoder reads, the rows x outputs int32
codes block) and hands addresses here; the label encoder runs in the door between the two steps of each output, so
each step is one pass over one output's rows, called once per output per fit. Serial by nature at this size: a
memory-bound copy of `rows` elements of a few bytes each, between two encoder calls that need its whole result.
No Python object is read, built or called here.
"""
from std.memory import unsafe_memcpy


def msel_output_column_copy(src: Int, dst: Int, rows: Int, outputs: Int, column: Int, width: Int):
    """Column `column` of the C-order rows x `outputs` matrix of `width`-byte elements at `src`, copied element by
    element (its bytes, no conversion) into the `rows` contiguous elements at `dst`. The caller keeps both buffers
    alive."""
    for i in range(rows):  # driver-loop: over the rows of one output column (its elements' bytes)
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst + i * width),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src + (i * outputs + column) * width),
                      count=width)


def msel_output_codes_place(codes: Int, dst: Int, rows: Int, outputs: Int, column: Int):
    """The `rows` int32 codes at `codes` written into column `column` of the C-order rows x `outputs` int32 block at
    `dst`. The caller keeps both buffers alive."""
    var got = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes)
    var block = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
    for i in range(rows):  # driver-loop: over the rows (output `column`'s codes into its column of the block)
        block[i * outputs + column] = got[i]
