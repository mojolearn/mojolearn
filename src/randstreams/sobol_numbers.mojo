# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SOBOL'S NUMBERS PAST THE COMPILED DIMENSIONS (lane w788, 2026-12-23): the primitive polynomial and the initial
direction numbers of dimensions 2 to 21,201 (S. Joe and F. Y. Kuo's new-joe-kuo-6.21201, as SciPy ships them), 1.6 MB, a
data file beside the packaged models (core/package_models.mojo `package_model_path` finds it as it finds those), written
with its size and sha256 (randstreams/sobol_file.mojo) by tools/ops/gen_sobol_table.py. randstreams/qmc.mojo `sobol_table`
is the one reader; dimensions up to 37 never come here.

THE FILE. SOBOL_FILE_DIMS - 1 rows of SOBOL_FILE_ROW little-endian uint32 words, dimension 2 first: the polynomial, whose
bit s is its leading term and bit 0 its constant one, then m_1 .. m_18, zeros past the degree s.

ONCE PER PROCESS. The slot's value reads the file while it is built (core/shared_slot.mojo FIRST CREATION: two threads that
meet there may both read it, one value is kept and never changes after), so no lock is taken. A file that is missing or is
not the one this library was built with leaves its refusal in the value, and every engine that needs the file gives it.
Serial by nature: one file read and one sha256 chain."""
from core.host_file_read import host_file_bytes
from core.package_models import package_model_path
from core.sha256 import sha256_hex
from core.shared_slot import SharedSlot
from randstreams.sobol_file import SOBOL_FILE_BYTES, SOBOL_FILE_NAME, SOBOL_FILE_ROW, SOBOL_FILE_SHA256


def _file_bytes() raises -> List[UInt8]:
    """The file's bytes, checked against the size and sha256 this library was built with."""
    var path = package_model_path(String(SOBOL_FILE_NAME))
    var bytes = host_file_bytes(path)
    if len(bytes) != SOBOL_FILE_BYTES or sha256_hex(bytes) != String(SOBOL_FILE_SHA256):
        raise Error("RuntimeError: the Sobol' direction numbers at " + path + " are not the ones this library was built "
                    + "with (the size or the sha256 differs): reinstall the package")
    return bytes^


struct SobolNumbers(Defaultable, Movable):
    """The file's bytes, or the words of why there are none. Never changed after it is built."""
    var bytes: List[UInt8]
    var refusal: String

    def __init__(out self):
        self.bytes = List[UInt8]()
        self.refusal = String("")
        try:
            self.bytes = _file_bytes()
        except problem:
            self.refusal = String(problem)

    @always_inline
    def word(self, dimension: Int, which: Int) -> UInt32:
        """Word `which` of dimension `dimension` (2 the first): 0 the polynomial, k its m_k."""
        var at = 4 * ((dimension - 2) * SOBOL_FILE_ROW + which)
        return (UInt32(self.bytes[at]) | (UInt32(self.bytes[at + 1]) << 8) | (UInt32(self.bytes[at + 2]) << 16)
                | (UInt32(self.bytes[at + 3]) << 24))


comptime SobolNumbersPtr = UnsafePointer[SobolNumbers, MutUntrackedOrigin]
comptime _SLOT = SharedSlot[SobolNumbers, "MojolearnSobolNumbersV1", 1]


def sobol_numbers() raises -> SobolNumbersPtr:
    """The process's numbers, read at the first call. Once per engine of more dimensions than are compiled in."""
    var slot = _SLOT.get_or_create_ptr()
    if slot[].refusal.byte_length() > 0:
        raise Error(slot[].refusal)
    return slot
