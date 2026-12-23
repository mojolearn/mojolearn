# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SOBOL'S NUMBERS PAST THE COMPILED DIMENSIONS (lane w788, 2026-12-23): the primitive polynomial and the initial
direction numbers of dimensions 2 to 21,201 (S. Joe and F. Y. Kuo's new-joe-kuo-6.21201, as SciPy ships them), 1.6 MB, a
data file beside the packaged models (core/package_models.mojo `package_model_path` finds it as it finds those), written
with its size and sha256 (randstreams/sobol_file.mojo) by tools/ops/gen_sobol_table.py. randstreams/qmc.mojo `sobol_table`
is the one reader; dimensions up to 37 never come here.

THE FILE. SOBOL_FILE_DIMS - 1 rows of SOBOL_FILE_ROW little-endian uint32 words, dimension 2 first: the polynomial, whose
bit s is its leading term and bit 0 its constant one, then m_1 .. m_s, zeros past the degree s.

ONCE PER PROCESS. The slot's value reads the file while it is built (core/shared_slot.mojo FIRST CREATION: two threads that
meet there may both read it, one value is kept and never changes after), so no lock is taken. A first read that fails
leaves a value without bytes: each later call then reads the file for itself, so a file that is put in its place is taken
without a new process (audit w789), and a call that finds none is refused in the reader's words. Serial by nature: one
file read and one sha256 chain."""
from core.host_file_read import host_file_bytes
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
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
    """The file's bytes, none when it could not be read. Never changed after it is built."""
    var bytes: List[UInt8]

    def __init__(out self):
        self.bytes = List[UInt8]()
        try:
            self.bytes = _file_bytes()
        except:
            pass  # (the caller reads it again, and gives the refusal)


comptime _SLOT = SharedSlot[SobolNumbers, "MojolearnSobolNumbersV2", 2]  # V2 (audit w789): the refusal's text left the value


def _rows_from(bytes: List[UInt8], mut words: List[UInt32], at: Int, first: Int, last: Int):
    """`sobol_rows_into` from the file's bytes, a part of the words a core."""
    var source = 4 * (first - 2) * SOBOL_FILE_ROW
    var count = (last - first + 1) * SOBOL_FILE_ROW
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)

    def task(u: Int) {imm bytes, mut words, imm at, imm source, imm count, imm chunk}:
        for e in range(u * chunk, min((u + 1) * chunk, count)):  # this task's words
            var b = source + 4 * e
            words[at + e] = (UInt32(bytes[b]) | (UInt32(bytes[b + 1]) << 8) | (UInt32(bytes[b + 2]) << 16)
                             | (UInt32(bytes[b + 3]) << 24))

    host_parallelize(task, tasks)


def sobol_rows_into(mut words: List[UInt32], at: Int, first: Int, last: Int) raises:
    """The rows of dimensions first .. last (2 the first of all) into words[at ..], SOBOL_FILE_ROW a dimension. Once per
    engine of more dimensions than are compiled in."""
    var slot = _SLOT.get_or_create_ptr()
    if len(slot[].bytes) > 0:
        _rows_from(slot[].bytes, words, at, first, last)
        return
    var bytes = _file_bytes()
    _rows_from(bytes, words, at, first, last)
