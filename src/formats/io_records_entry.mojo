# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF scipy.io's FILES OF RECORDS: the table "mojolearn.io.records.v1" (core/schema/functions/io_records.json) over
formats/io_sav.mojo (IDL's .sav) and io_fortran.mojo (Fortran's unformatted sequential files), and over io_mat_read.mojo's two
questions about a whole .mat file. Beside formats/io_entry.mojo, whose request has no room for a list of numbers.

THE OPERATIONS: 0 readsav, 1 FortranFile, 2 fortran_write, 3 matfile_version, 4 varmats_from_mat.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (IO_REC_ADDRESSES): 0 the path, 1 a file's bytes (`content`), 2 the table of the list of arrays to write, 3 the dtypes
    (joined by chr(31)), 4 the marks' type, 5 the arrays of each record (float64 elements)
  ints (IO_REC_INTS): 0 the path's bytes, 1 the count of `content`, 2 the dtypes' bytes and 3 their count, 4 the marks' type's bytes,
    5 the count of address 5's numbers, 6 whether they were given, 7 appendmat
THE RESULT: a reader's fields; the writer with no path answers the file as `content`, and with one nothing.

A file is read and written on the host on every column. Once per call; no state."""
from core.fn_entry_kit import FnArray, FnIntPtr, fields_mint, fn_numbers, fn_text
from core.host_ran import HOST_RAN_REPORTS
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import result_ran_on_cpu
from formats.io_entry import mat_path
from formats.io_fortran import fortran_read, fortran_written
from formats.io_mat_four import mat_is_four
from formats.io_mat_hdf import mat_is_hdf
from formats.io_mat_read import mat_apart, mat_version
from formats.io_sav import sav_read
from formats.io_words import IoAnswer, io_bytes, io_store

comptime IO_REC_ABI = "mojolearn.io.records.v1"
comptime IO_REC_OPERATION_COUNT = 5
comptime IO_REC_OPERATIONS = "0 readsav -;1 FortranFile -;2 fortran_write -;3 matfile_version -;4 varmats_from_mat -"
comptime IO_REC_ADDRESSES = 6
comptime IO_REC_INTS = 8
comptime IO_REC_FLOATS = 0

comptime _READSAV = 0
comptime _FORTRAN_READ = 1
comptime _MAT_VERSION = 3
comptime _MAT_APART = 4

#: the words of an item of a list without names (core/function_call.mojo THE ARRAY LISTs' TABLES): address, columns, dtype, the shape
#: block's address
comptime _LIST_WORDS = 4


def _arrays(table: Int) -> List[FnArray]:
    """The list whose table is at the address `table`, in the caller's order."""
    var items = List[FnArray]()
    if table == 0:
        return items^
    var words = FnIntPtr(unsafe_from_address=table)
    for k in range(words[unsafe_offset=0]):  # small-loop(the caller's arrays)
        var at = 1 + k * _LIST_WORDS
        var block = FnIntPtr(unsafe_from_address=words[unsafe_offset=at + 3])
        var dims = List[Int]()
        for e in range(block[unsafe_offset=0]):  # small-loop(the axes: at most 8)
            dims.append(block[unsafe_offset=1 + e])
        items.append(FnArray(words[unsafe_offset=at], words[unsafe_offset=at + 2], dims^))
    return items^


def _header(a: FnIntPtr, q: FnIntPtr) raises -> String:
    """The marks' type, uint32 where the caller names none."""
    var text = fn_text(a[unsafe_offset=4], q[unsafe_offset=4])
    if text.byte_length() == 0:
        return String("uint32")
    return text^


def _dtypes(a: FnIntPtr, q: FnIntPtr) raises -> List[String]:
    var held = List[String]()
    if q[unsafe_offset=3] < 1:
        return held^
    var joined = fn_text(a[unsafe_offset=3], q[unsafe_offset=2])
    for part in joined.split("\x1f"):  # small-loop(the dtypes)
        held.append(String(part))
    return held^


def _groups(a: FnIntPtr, q: FnIntPtr) raises -> List[Int]:
    """arrays_per_record; none: a record an array."""
    var sizes = List[Int]()
    if q[unsafe_offset=6] == 0:
        return sizes^
    var given = fn_numbers(a[unsafe_offset=5], q[unsafe_offset=5])
    for k in range(len(given)):  # small-loop(the records)
        if not (given[k] >= 1.0 and given[k] < 4503599627370496.0) or Float64(Int(given[k])) != given[k]:
            raise Error("ValueError: mojolearn.io.fortran_write: arrays_per_record must be whole numbers of at least 1")
        sizes.append(Int(given[k]))
    if len(sizes) == 0:
        raise Error("ValueError: mojolearn.io.fortran_write: arrays_per_record is empty; leave it out for a record an array")
    return sizes^


def io_records_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                        sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.io.records.v1" (module note)."""
    try:
        if na != IO_REC_ADDRESSES or np != IO_REC_INTS or nf != IO_REC_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn.io records entry: the request layout differs")
        if operation < 0 or operation >= IO_REC_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.io records entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var given = a[unsafe_offset=0] != 0
        var path = fn_text(a[unsafe_offset=0], q[unsafe_offset=0])
        var answer = IoAnswer()
        if operation == _READSAV:
            sav_read(answer, io_bytes("readsav", path, given, a[unsafe_offset=1], q[unsafe_offset=1]))
        elif operation == _MAT_VERSION:
            var data = io_bytes("matfile_version", mat_path(path, q[unsafe_offset=7] != 0), given, a[unsafe_offset=1], q[unsafe_offset=1])
            mat_version(answer, data, mat_is_four(data))
        elif operation == _MAT_APART:
            var data = io_bytes("varmats_from_mat", path, given, a[unsafe_offset=1], q[unsafe_offset=1])
            if mat_is_four(data) or mat_is_hdf(data):
                raise Error("NotImplementedError: mojolearn.io.varmats_from_mat: a file of version 5 is taken apart; loadmat reads one "
                            + "variable of the others with variable_names")
            mat_apart(answer, data^)
        elif operation == _FORTRAN_READ:
            var data = io_bytes("FortranFile", path, given, a[unsafe_offset=1], q[unsafe_offset=1])
            fortran_read(answer, data, _header(a, q), _dtypes(a, q))
        else:
            io_store(answer, path, given, fortran_written(_arrays(a[unsafe_offset=2]), _groups(a, q), _header(a, q)))
        var fields = answer.finished()
        comptime if HOST_RAN_REPORTS:
            result_ran_on_cpu(fields, "a file is host bytes")
        # (a file written to a path leaves a RESULT without fields: the call marks its one output absent there)
        FnIntPtr(unsafe_from_address=result)[] = fields_mint(fields^)
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
