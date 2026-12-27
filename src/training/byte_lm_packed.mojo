# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A BYTE LANGUAGE MODEL'S PARAMETERS AS THEY WERE GIVEN, BLOCK-SCALED FP8 / FP4 (lane w965, 2026-12-27;
docs/plans/OPEN_WORK_0.9.2.md section E1b): what a model made by for_inference keeps on the host of a GPU column when its
tensors were given packed (gemm/mx_cells.mojo: element codes and one scale byte a block of 32), in place of the float32
vector. The device session decodes them into its own float32 parameters (training/byte_lm_inference.mojo
`byte_inference_open_packed`), so the host holds no float32 copy of them. The CPU column decodes into the float32 vector
its inference reads and keeps nothing packed.

THE LAYOUT. `payload`: every tensor's bytes one after the other, in registry order, each array starting at a multiple of
256 (the strictest offset a device view may need). `table`: BYTE_PACKED_WORDS words a tensor: its form (BYTE_PACKED_F32,
or gemm/mx_cells.mojo's element), its rows and columns (a vector is one row), the offset of its float32 values or element
codes, the offset of its block scales (0 for float32).

A LEAF: it imports the format's sizes and nothing else. State: none."""
from gemm.mx_cells import MX_E4M3, MX_E2M1, mx_blocks, mx_code_bytes

#: the form of a tensor given as numbers
comptime BYTE_PACKED_F32 = -1
#: words of one tensor in the table
comptime BYTE_PACKED_WORDS = 5
comptime _ALIGN = 256


def _aligned(bytes: Int) -> Int:
    return (bytes + _ALIGN - 1) // _ALIGN * _ALIGN


struct BytePacked(Movable):
    """One model's packed parameters (module note); empty: the model holds float32 parameters."""
    var payload: List[UInt8]
    var table: List[Int]
    var _bytes: Int

    def __init__(out self):
        self.payload = List[UInt8]()
        self.table = List[Int]()
        self._bytes = 0

    def given(self) -> Bool:
        return len(self.table) > 0

    def tensors(self) -> Int:
        return len(self.table) // BYTE_PACKED_WORDS

    def add(mut self, form: Int, rows: Int, cols: Int) raises:
        """The next tensor's row of the table; its bytes are written after `reserve`."""
        if form < BYTE_PACKED_F32 or form > MX_E2M1:
            raise Error("RuntimeError: byte LM: unknown packed form " + String(form))
        self.table.append(form)
        self.table.append(rows)
        self.table.append(cols)
        self.table.append(self._bytes)
        if form == BYTE_PACKED_F32:
            self._bytes += _aligned(rows * cols * 4)
            self.table.append(0)
            return
        self._bytes += _aligned(rows * mx_code_bytes(form, cols))
        self.table.append(self._bytes)
        self._bytes += _aligned(rows * mx_blocks(cols))

    def reserve(mut self):
        """The payload for every tensor added, zeros where nothing is written (the gaps between arrays)."""
        self.payload = List[UInt8](length=max(self._bytes, 1), fill=UInt8(0))

    def at(self, tensor: Int, scales: Bool = False) -> Int:
        """The address of tensor `tensor`'s values or codes, or of its scales."""
        return Int(self.payload.unsafe_ptr()) + self.table[BYTE_PACKED_WORDS * tensor + (4 if scales else 3)]


def byte_packed_element_name(form: Int) -> String:
    """The `weight_format` word of a form."""
    if form == MX_E2M1:
        return String("mxfp4_e2m1")
    return String("mxfp8_e4m3") if form == MX_E4M3 else String("mxfp8_e5m2")
