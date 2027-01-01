# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF scipy.io's FILES: the table "mojolearn.io.functions.v1" (core/schema/functions/io.json, io_wavfile.json and
io_arff.json describe it) over formats/io_market.mojo, io_wave.mojo, io_arff.mojo, io_harwell.mojo, io_mat_read.mojo (version 4:
io_mat_four.mojo; version 7.3: io_mat_hdf.mojo), io_mat_write.mojo and io_netcdf.mojo.

THE OPERATIONS: 0 mmread, 1 mminfo, 2 mmwrite, 3 wavfile.read, 4 wavfile.write, 5 arff.loadarff, 6 loadmat, 7 whosmat, 8 savemat,
9 hb_read, 10 hb_write, 11 netcdf_file, 12 netcdf_write, 13 arff.savearff.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (IO_ADDRESSES): 0 the path, 1 a file's bytes (`content`), 2 the array to write, or the table of the named list of them;
    3, 4, 5 texts: mmwrite's comment, hb_write's title and key, loadmat's variable_names, netcdf_write's dimensions, attributes and
    record dimension, savearff's types and relation (several joined by chr(31))
  ints (IO_INTS): 0 the path's bytes, 1 the count of `content`; the array's dtype word 2, its rank 3, extents 4 .. 11, or a matrix's rows
    and columns 4 and 5; the texts' bytes 12, 13, 14 and their counts 15, 16, 17; 18 a field or -1, 19 a symmetry, 20 the digits,
    21 appendmat, 22 mat_dtype, long_field_names or maskandscale, 23 squeeze_me or do_compression, 24 oned_as='column', 25 the rate, the version, or
    whether savemat writes version 4, 26 whether the digits are given
THE RESULT: the reader's fields; a writer with no path answers the file as `content`, and with one nothing.

A path is None (address 0) where `content` is given. A file is read and written on the host on every column. Once per call; no state."""
from core.fn_entry_kit import FnArray, FnIntPtr, fields_mint, fn_array, fn_text
from core.host_ran import HOST_RAN_REPORTS
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_MAT_WRITE
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import result_ran_on_cpu
from formats.formats_io import mi_ends_with
from formats.io_arff import arff_read, arff_write
from formats.io_harwell import harwell_read, harwell_write
from formats.io_market import market_info, market_read, market_write
from formats.io_mat_four import mat_four_listing, mat_four_read, mat_four_write, mat_is_four
from formats.io_mat_hdf import mat_hdf_listing, mat_hdf_read, mat_is_hdf
from formats.io_mat_read import MatAsk, mat_listing, mat_read
from formats.io_mat_write import MatItem, MatLaid, mat_write
from formats.io_netcdf import NcArray, netcdf_read_all, netcdf_written
from formats.io_wave import wave_read, wave_write
from formats.io_words import IoAnswer, io_bytes, io_store

comptime IO_ABI = "mojolearn.io.functions.v1"
comptime IO_OPERATION_COUNT = 14
comptime IO_OPERATIONS = "0 mmread -;1 mminfo -;2 mmwrite -;3 read -;4 write -;5 loadarff -;6 loadmat -;7 whosmat -;8 savemat -;9 hb_read -;10 hb_write -;11 netcdf_file -;12 netcdf_write -;13 savearff -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime IO_ADDRESSES = 6
comptime IO_INTS = 27
comptime IO_FLOATS = 0

comptime IO_MMREAD = 0
comptime IO_MMINFO = 1
comptime IO_MMWRITE = 2
comptime IO_WAV_READ = 3
comptime IO_WAV_WRITE = 4
comptime IO_LOADARFF = 5
comptime IO_LOADMAT = 6
comptime IO_WHOSMAT = 7
comptime IO_SAVEMAT = 8
comptime IO_HB_READ = 9
comptime IO_HB_WRITE = 10
comptime IO_NETCDF_FILE = 11
comptime IO_SAVEARFF = 13

#: the words of a named list's item (core/function_call.mojo THE ARRAY LISTs' TABLES): address, columns, dtype, the name's address and
#: bytes, the shape block's address
comptime _LIST_WORDS = 6


struct _Named(Copyable, Movable):
    """One array of a named list."""
    var name: String
    var x: FnArray

    def __init__(out self, var name: String, var x: FnArray):
        self.name = name^
        self.x = x^


def _named_arrays(table: Int, who: String) raises -> List[_Named]:
    """The named list whose table is at the address `table`, in the caller's order."""
    var items = List[_Named]()
    if table == 0:
        return items^
    var words = FnIntPtr(unsafe_from_address=table)
    for k in range(words[unsafe_offset=0]):  # small-loop(the caller's arrays)
        var at = 1 + k * _LIST_WORDS
        if words[unsafe_offset=at + 3] == 0:
            raise Error("TypeError: mojolearn.io." + who + ": the arrays are given by name, as a mapping")
        var block = FnIntPtr(unsafe_from_address=words[unsafe_offset=at + 5])
        var dims = List[Int]()
        for e in range(block[unsafe_offset=0]):  # small-loop(the axes: at most 8)
            dims.append(block[unsafe_offset=1 + e])
        items.append(_Named(fn_text(words[unsafe_offset=at + 3], words[unsafe_offset=at + 4]),
                            FnArray(words[unsafe_offset=at], words[unsafe_offset=at + 2], dims^)))
    return items^


def _texts(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> List[String]:
    """Text k (0, 1 or 2) of the request as a list."""
    var held = List[String]()
    if q[unsafe_offset=15 + k] < 1:
        return held^
    var joined = fn_text(a[unsafe_offset=3 + k], q[unsafe_offset=12 + k])
    for part in joined.split("\x1f"):  # small-loop(the texts)
        held.append(String(part))
    return held^


def mat_path(path: String, append: Bool) -> String:
    """The path with .mat behind it (appendmat) where it has no such end."""
    var bare = append and path.byte_length() > 0 and not mi_ends_with(path, ".mat")
    return path + ".mat" if bare else path


def _read(operation: Int, a: FnIntPtr, q: FnIntPtr, mut answer: IoAnswer) raises:
    var all = String("mmread,mminfo,,wavfile.read,,arff.loadarff,loadmat,whosmat,,hb_read,,netcdf_file")
    var names = all.split(",")
    var who = String(names[operation])
    var given = a[unsafe_offset=0] != 0
    var path = fn_text(a[unsafe_offset=0], q[unsafe_offset=0])
    if operation == IO_LOADMAT or operation == IO_WHOSMAT:
        path = mat_path(path, q[unsafe_offset=21] != 0)
    var data = io_bytes(who, path, given, a[unsafe_offset=1], q[unsafe_offset=1])
    if operation == IO_MMREAD:
        market_read(answer, data)
    elif operation == IO_MMINFO:
        market_info(answer, data)
    elif operation == IO_WAV_READ:
        wave_read(answer, data)
    elif operation == IO_LOADARFF:
        arff_read(answer, data)
    elif operation == IO_HB_READ:
        harwell_read(answer, data)
    elif operation == IO_LOADMAT:
        var ask = MatAsk(q[unsafe_offset=22] != 0, q[unsafe_offset=23] != 0, _texts(a, q, 0), a[unsafe_offset=3] != 0)
        if mat_is_four(data):
            mat_four_read(answer, data, ask)
        elif mat_is_hdf(data):
            mat_hdf_read(answer, data^, ask)
        else:
            mat_read(answer, data^, ask)
    elif operation == IO_WHOSMAT:
        if mat_is_four(data):
            mat_four_listing(answer, data)
        elif mat_is_hdf(data):
            mat_hdf_listing(answer, data^)
        else:
            mat_listing(answer, data^)
    else:
        netcdf_read_all(answer, path if given else String("content"), data^, q[unsafe_offset=22] != 0)


def _save_items(a: FnIntPtr, mut left: List[String]) raises -> List[MatItem]:
    """savemat's arrays; a name that begins with an underscore is left out, as in SciPy, and listed in `left`."""
    var named = _named_arrays(a[unsafe_offset=2], "savemat")
    var items = List[MatItem]()
    for k in range(len(named)):  # small-loop(the caller's arrays)
        if named[k].name.startswith("_"):
            left.append(named[k].name)
        else:
            items.append(MatItem(named[k].name, named[k].x.copy()))
    return items^


def _write(operation: Int, a: FnIntPtr, q: FnIntPtr, mut answer: IoAnswer) raises:
    var given = a[unsafe_offset=0] != 0
    var path = fn_text(a[unsafe_offset=0], q[unsafe_offset=0])
    var data: List[UInt8]
    if operation == IO_MMWRITE:
        var x = FnArray(a[unsafe_offset=2], q[unsafe_offset=2], [q[unsafe_offset=4], q[unsafe_offset=5]])
        data = market_write(x, fn_text(a[unsafe_offset=3], q[unsafe_offset=12]), q[unsafe_offset=18], q[unsafe_offset=20], q[unsafe_offset=19])
    elif operation == IO_WAV_WRITE:
        data = wave_write(q[unsafe_offset=25], fn_array(a, q, 2, 3, 2))
    elif operation == IO_HB_WRITE:
        var x = FnArray(a[unsafe_offset=2], q[unsafe_offset=2], [q[unsafe_offset=4], q[unsafe_offset=5]])
        data = harwell_write(x, fn_text(a[unsafe_offset=3], q[unsafe_offset=12]), fn_text(a[unsafe_offset=4], q[unsafe_offset=13]))
    elif operation == IO_SAVEMAT:
        var left = List[String]()
        var items = _save_items(a, left)
        var laid = MatLaid(q[unsafe_offset=24] != 0, 63 if q[unsafe_offset=22] != 0 else 31, q[unsafe_offset=23] != 0)
        if q[unsafe_offset=25] == 0:
            data = mat_write(items, laid)
        else:
            if q[unsafe_offset=22] != 0:
                raise Error("ValueError: Long field names are not available for version 4 files")
            if laid.packed:
                raise Error("ValueError: mojolearn.io.savemat: version 4 files are not compressed; give do_compression=False")
            data = mat_four_write(items, laid.column)
        path = mat_path(path, q[unsafe_offset=21] != 0)
        for k in range(len(left)):  # small-loop(the names left out)
            answer.notices.append("Starting field name with a underscore (" + left[k] + ") is ignored")
            answer.categories.append(MEMBER_NOTICE_CATEGORY_MAT_WRITE)
    elif operation == IO_SAVEARFF:
        var named = _named_arrays(a[unsafe_offset=2], "arff.savearff")
        var names = List[String]()
        var columns = List[FnArray]()
        for k in range(len(named)):  # small-loop(the caller's arrays)
            names.append(named[k].name)
            columns.append(named[k].x.copy())
        data = arff_write(names, columns, fn_text(a[unsafe_offset=4], q[unsafe_offset=13]), _texts(a, q, 0))
    else:
        var named = _named_arrays(a[unsafe_offset=2], "netcdf_write")
        var arrays = List[NcArray]()
        for k in range(len(named)):  # small-loop(the caller's arrays)
            arrays.append(NcArray(named[k].name.copy(), named[k].x.copy()))
        data = netcdf_written(arrays^, _texts(a, q, 0), _texts(a, q, 1), fn_text(a[unsafe_offset=5], q[unsafe_offset=14]), q[unsafe_offset=25])
    io_store(answer, path, given, data^)


def io_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                   sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.io.functions.v1" (module note)."""
    try:
        if na != IO_ADDRESSES or np != IO_INTS or nf != IO_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn.io entry: the request layout differs")
        if operation < 0 or operation >= IO_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.io entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var answer = IoAnswer()
        if (operation == IO_MMWRITE or operation == IO_WAV_WRITE or operation == IO_SAVEMAT or operation == IO_HB_WRITE
                or operation > IO_NETCDF_FILE):
            _write(operation, a, q, answer)
        else:
            _read(operation, a, q, answer)
        var fields = answer.finished()
        comptime if HOST_RAN_REPORTS:
            result_ran_on_cpu(fields, "a file is host bytes")
        # (a file written to a path leaves a RESULT without fields: the call marks its one output absent there)
        FnIntPtr(unsafe_from_address=result)[] = fields_mint(fields^)
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
