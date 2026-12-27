# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A BYTE LANGUAGE MODEL'S PARAMETERS AS THEY WERE GIVEN, BLOCK-SCALED FP8 / FP4 (lane w965, 2026-12-27;
docs/plans/OPEN_WORK_0.9.2.md section E1b): what a model made by for_inference keeps on the host of a GPU column when its
tensors were given packed (gemm/mx_cells.mojo: element codes and one scale byte a block of 32), in place of the float32
vector. The device session decodes them into its own float32 parameters (training/byte_lm_inference.mojo
`byte_inference_open_packed`), so the host holds no float32 copy of them. The CPU column decodes into the float32 vector
its inference reads and keeps nothing packed.

WHY THE HOST KEEPS THEM: the caller's arrays are lent for the load alone, and a model that was closed opens its session again
at its next call (`close`), from here, as one given numbers does from its float32 vector. So each packed array is copied
once at the load (a quarter of the float32 bytes, or an eighth), and goes up in the one copy of the open.

THE LAYOUT. `payload`: every tensor's bytes one after the other, in registry order, each array starting at a multiple of
256 (the strictest offset a device view may need). `table`: BYTE_PACKED_WORDS words a tensor: its form (BYTE_PACKED_F32,
or gemm/mx_words.mojo's element), its rows and columns (a vector is one row), the offset of its float32 values or element
codes, the offset of its block scales (0 for float32).

A LEAF: it imports the format's sizes and nothing else. State: none."""
from gemm.mx_words import MX_E4M3, MX_E2M1, mx_blocks, mx_code_bytes

#: the form of a tensor given as numbers
comptime BYTE_PACKED_F32 = -1
#: words of one tensor in the table
comptime BYTE_PACKED_WORDS = 5
comptime _ALIGN = 256


def _aligned(bytes: Int) -> Int:
    return (bytes + _ALIGN - 1) // _ALIGN * _ALIGN


def byte_packed_bytes(form: Int, rows: Int, cols: Int) -> Int:
    """The payload bytes of one tensor, its gaps included."""
    if form == BYTE_PACKED_F32:
        return _aligned(rows * cols * 4)
    return _aligned(rows * mx_code_bytes(form, cols)) + _aligned(rows * mx_blocks(cols))


struct BytePacked(Movable):
    """One model's packed parameters (module note), added in registry order; empty: the model holds float32 parameters."""
    var payload: List[UInt8]
    var table: List[Int]

    def __init__(out self, bytes: Int = 0):
        """Room for `bytes` payload bytes (the sum of `byte_packed_bytes`), so that no tensor added moves another."""
        self.payload = List[UInt8](capacity=bytes)
        self.table = List[Int]()

    def given(self) -> Bool:
        return len(self.table) > 0

    def _row(mut self, form: Int, rows: Int, cols: Int):
        """The next tensor's row of the table, whose first array starts here (zeros in the gap before it)."""
        self.payload.resize(_aligned(len(self.payload)), UInt8(0))
        self.table.append(form)
        self.table.append(rows)
        self.table.append(cols)
        self.table.append(len(self.payload))

    def add_packed(mut self, form: Int, rows: Int, cols: Int, codes: Span[UInt8, _], scales: Span[UInt8, _]):
        """A block-scaled tensor: its codes and its scales, copied as they are."""
        self._row(form, rows, cols)
        self.payload.extend(codes)
        self.payload.resize(_aligned(len(self.payload)), UInt8(0))
        self.table.append(len(self.payload))
        self.payload.extend(scales)

    def add_numbers(mut self, rows: Int, cols: Int) -> Int:
        """A tensor given as numbers: the address its rows x cols float32 values are written at, by the caller, before the
        next tensor is added."""
        self._row(BYTE_PACKED_F32, rows, cols)
        self.table.append(0)
        var at = len(self.payload)
        self.payload.resize(unsafe_uninit_length=at + rows * cols * 4)
        return Int(self.payload.unsafe_ptr()) + at


def byte_packed_element_name(form: Int) -> String:
    """The `weight_format` word of a form."""
    if form == MX_E2M1:
        return String("mxfp4_e2m1")
    return String("mxfp8_e4m3") if form == MX_E4M3 else String("mxfp8_e5m2")
