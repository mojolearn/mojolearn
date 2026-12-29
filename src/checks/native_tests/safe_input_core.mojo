# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A damaged or hostile model file ends in one error, never in a crash, a huge allocation or a read outside its bytes: the
ZIP directory, the npy headers, the four decoders, the decoded members as import blocks and class tables, and the plans
of core/native_archive_reader.mojo.

A small valid input of each reader still loads; every damaged copy of it (checks/native_tests/damaged_bytes.mojo) is then
given to the reader, which may answer or refuse; and one hand-made file per gap closed on 2026-12-17 is refused in words.
The format of an earlier version is refused by its version (core/archive_words.mojo `archive_replaced_by`).
The readers of a whole state (the mojolearn-meta-1 file and the state blob) are checked by core_state_check.mojo, which
compiles the member route they need. Host only; the cases run over the host cores.
"""
from std.ffi import c_uint
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.damaged_bytes import damaged_cases
from checks.native_tests.archive_codec_vectors import archive_codec_fixture
from core.archive_member_common import (
    ArchiveLoad, archive_block_of, archive_i64_vector, archive_load_class_codes, archive_load_classes, archive_members_of,
    archive_shape_whole, archive_value_whole, archive_zip_bytes,
)
from core.archive_words import archive_pending, archive_tag_family
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_BYTES, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR_LIST,
)
from core.native_archive_codec import ArchiveCodecLibraries, archive_codec_library, archive_inflate
from core.native_archive_npy import native_npy_layout
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    ArchiveClass, native_archive_gpc_plan, native_archive_gpr_plan, native_archive_svm_plan, native_archive_svm_tail,
)
from tsa.native_archive_arima import native_archive_arima_plan
from core.native_archive_span import ArchiveSpan
from core.native_archive_write import (
    ArchiveLibraries, NativeArchiveMember, archive_string, archive_unicode, archive_zlib,
)
from core.native_archive_writer import archive_f32_words, archive_f64_words, archive_i32_words

comptime _CASES = 400
comptime _HUGE = 1 << 40
comptime _ZEROS = 4 << 20


# ---- the inputs ----


def _npy(descr: String, fortran: Bool, shape: String, payload: Int) -> List[UInt8]:
    var bytes: List[UInt8] = [147, 78, 85, 77, 80, 89, 1, 0]
    var header = ("{'descr': '" + descr + "', 'fortran_order': " + ("True" if fortran else "False") + ", 'shape': "
                  + shape + ", }\n")
    var text = header.as_bytes()
    bytes.append(UInt8(len(text) & 255))
    bytes.append(UInt8(len(text) >> 8))
    for i in range(len(text)):
        bytes.append(text[i])
    for i in range(payload):
        bytes.append(UInt8(i & 127))
    _ = header.byte_length()
    return bytes^


def _file() raises -> List[UInt8]:
    """A small model file: texts, a float vector, an int vector and a text list."""
    var members = List[NativeArchiveMember]()
    members.append(archive_i64_vector(String("classes"), [0, 1, 2]))
    members.append(archive_f32_words(String("coef"), [0.5, -1.0, 2.0, 4.0]))
    members.append(archive_string(String("format"), String("mojolearn-linear-2")))
    var names = List[List[UInt32]]()
    names.append([UInt32(97), UInt32(98)])
    names.append([UInt32(99)])
    members.append(archive_unicode(String("names"), names))
    return archive_zip_bytes(members)


def _read_file(bytes: List[UInt8]) raises -> Int:
    """Every member of a model file decoded, its numbers as an import block, its texts as a class table."""
    var members = archive_members_of(Int(bytes.unsafe_ptr()), len(bytes))
    for i in range(len(members)):
        if members[i].layout.kind == 0:
            var block = archive_block_of(0, members[i], members[i].layout.count, 1)
            require(block.rows == members[i].layout.count, "the block's rows")
        else:
            var load = ArchiveLoad(String("KMeans"))
            archive_load_classes(load, members[i])
    _ = len(bytes)
    return len(members)


def _deflated_zeros() raises -> List[UInt8]:
    """_ZEROS zero bytes as a raw deflate stream (zlib's own encoder)."""
    var slot = MutPointer[ArchiveLibraries, MutUntrackedOrigin](unsafe_from_address=archive_zlib())
    ref library = slot[].zlib.value()
    var plain = List[UInt8](length=_ZEROS, fill=0)
    var packed = List[UInt8](length=1 << 16, fill=0)
    var state = List[UInt64](length=14, fill=0)  # z_stream, as core/native_archive_codec.mojo lays it out
    var ptr = state.unsafe_ptr()
    var u32 = ptr.unsafe_bitcast[UInt32]()
    var version = library.get_function[Int]("zlibVersion")()
    require(library.get_function[Int32]("deflateInit2_")(ptr, Int32(9), Int32(8), Int32(-15), Int32(8), Int32(0), version,
                                                        Int32(112)) == 0, "deflateInit2")
    state[0] = UInt64(Int(plain.unsafe_ptr()))
    u32[2] = UInt32(len(plain))
    state[3] = UInt64(Int(packed.unsafe_ptr()))
    u32[8] = UInt32(len(packed))
    var status = library.get_function[Int32]("deflate")(ptr, Int32(4))
    var size = len(packed) - Int(u32[8])
    _ = library.get_function[Int32]("deflateEnd")(ptr)
    _ = len(state)
    _ = len(plain)
    require(status == 1, "deflate ended with " + String(status))
    packed.resize(size, UInt8(0))
    return packed^


def _bzipped_zeros() raises -> List[UInt8]:
    """_ZEROS zero bytes as a bzip2 stream (libbz2's own encoder)."""
    var slot = MutPointer[ArchiveCodecLibraries, MutUntrackedOrigin](unsafe_from_address=archive_codec_library(12))
    ref library = slot[].bzip.value()
    var plain = List[UInt8](length=_ZEROS, fill=0)
    var packed = List[UInt8](length=1 << 16, fill=0)
    var size = List[UInt32](length=1, fill=UInt32(1 << 16))
    var status = library.get_function[Int32]("BZ2_bzBuffToBuffCompress")(
        packed.unsafe_ptr(), size.unsafe_ptr(), plain.unsafe_ptr(), c_uint(_ZEROS), Int32(9), Int32(0), Int32(0))
    _ = len(plain)
    require(status == 0, "BZ2_bzBuffToBuffCompress ended with " + String(status))
    packed.resize(Int(size[0]), UInt8(0))
    return packed^


def _lzma_zeros() raises -> List[UInt8]:
    """_ZEROS zero bytes as a ZIP LZMA member (liblzma's own LZMA1 encoder, preset 6): the version and property-size
    words, the five property bytes, then the raw stream. Its dictionary (8 MiB) is above the member's length, so the
    load also holds the decoder's window to the length."""
    var slot = MutPointer[ArchiveCodecLibraries, MutUntrackedOrigin](unsafe_from_address=archive_codec_library(14))
    ref library = slot[].lzma.value()
    var options = List[UInt64](length=32, fill=0)  # lzma_options_lzma (112 bytes in liblzma 5), preset below
    require(library.get_function[UInt8]("lzma_lzma_preset")(options.unsafe_ptr(), UInt32(6)) == 0, "lzma_lzma_preset")
    var filters: List[UInt64] = [0x4000000000000001, UInt64(Int(options.unsafe_ptr())), 0xFFFFFFFFFFFFFFFF, 0]
    var properties = List[UInt8](length=5, fill=0)
    require(library.get_function[Int32]("lzma_properties_encode")(filters.unsafe_ptr(), properties.unsafe_ptr()) == 0,
            "lzma_properties_encode")
    var plain = List[UInt8](length=_ZEROS, fill=0)
    var packed = List[UInt8](length=1 << 16, fill=0)
    var written = List[Int](length=1, fill=0)
    var status = library.get_function[Int32]("lzma_raw_buffer_encode")(
        filters.unsafe_ptr(), Int(0), plain.unsafe_ptr(), len(plain), packed.unsafe_ptr(), written.unsafe_ptr(),
        len(packed))
    _ = len(options)
    _ = len(filters)
    _ = len(plain)
    require(status == 0, "lzma_raw_buffer_encode ended with " + String(status))
    var bytes: List[UInt8] = [9, 4, 5, 0]
    for i in range(5):
        bytes.append(properties[i])
    for i in range(written[0]):
        bytes.append(packed[i])
    return bytes^


def _zstd_zeros() -> List[UInt8]:
    """_ZEROS zero bytes as a Zstandard frame of repeated-byte blocks of 128 KiB (the published format)."""
    var bytes: List[UInt8] = [0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x38]  # the magic, no content size, a 128 KiB window
    var blocks = _ZEROS >> 17
    for b in range(blocks):
        var head = (131072 << 3) | (1 << 1) | (1 if b == blocks - 1 else 0)
        for k in range(3):
            bytes.append(UInt8((head >> (8 * k)) & 255))
        bytes.append(0)
    return bytes^


# ---- valid inputs ----


def _valid(which: Int) raises:
    if which == 0:
        require(_read_file(_file()) == 4, "the small file's members")
    elif which == 1:
        # a Fortran-ordered matrix reaches the import in C order
        var bytes = _npy(String("|u1"), True, String("(2, 3)"), 6)
        var member = NativeArchiveDecoded()
        member.layout = native_npy_layout(ArchiveSpan(Int(bytes.unsafe_ptr()), len(bytes)), 12)
        var block = archive_block_of(0, member, 2, 3)
        var want: List[Int] = [0, 2, 4, 1, 3, 5]
        for i in range(6):
            require(Int(block.owned[i]) == want[i], "C-order element " + String(i))
        _ = len(bytes)
        # rank 3, 4-byte items (the gather over the host's cores: every byte of an item from its Fortran place)
        var wide = _npy(String("<i4"), True, String("(2, 3, 2)"), 48)
        var cube = NativeArchiveDecoded()
        cube.layout = native_npy_layout(ArchiveSpan(Int(wide.unsafe_ptr()), len(wide)), 12)
        var cells = archive_block_of(0, cube, 12, 1)
        require(len(cells.owned) == 48, "the C-order bytes")
        for i in range(2):
            for j in range(3):
                for k in range(2):
                    var c = i * 6 + j * 2 + k
                    var f = i + 2 * j + 6 * k
                    for b in range(4):
                        require(Int(cells.owned[4 * c + b]) == 4 * f + b, "C-order byte " + String(4 * c + b))
        _ = len(wide)
    elif which == 2:
        # no element, and dimensions that multiply: what numpy.save writes for an empty array
        var bytes = _npy(String("<f4"), False, String("(0, 1099511627776)"), 0)
        var layout = native_npy_layout(ArchiveSpan(Int(bytes.unsafe_ptr()), len(bytes)), 12)
        require(layout.count == 0 and layout.payload.size == 0, "an empty array")
        _ = len(bytes)
    else:
        # output far past the first buffer (64 bytes a compressed byte and 1 MiB): bzip2, Zstandard and LZMA grow to the
        # member's length and hold every byte; deflate is allocated whole within its codec's ratio
        var method = 8 if which == 3 else (12 if which == 4 else (93 if which == 5 else 14))
        var packed = _deflated_zeros() if which == 3 else (
            _bzipped_zeros() if which == 4 else (_zstd_zeros() if which == 5 else _lzma_zeros()))
        var plain = archive_inflate(ArchiveSpan(Int(packed.unsafe_ptr()), len(packed)), method, _ZEROS)
        _ = len(packed)
        require(len(plain) == _ZEROS, "the inflated length " + String(len(plain)))
        for i in range(len(plain)):
            if plain[i] != 0:
                raise Error("inflated byte " + String(i) + " is not 0")


# ---- damaged inputs ----


def test_damaged_files() raises:
    var cases = damaged_cases(_file(), 460, _CASES)
    var cp = cases.unsafe_ptr()
    def one(k: Int) raises {imm cp}:
        try:
            _ = _read_file(cp[unsafe_offset=k])
        except:
            pass  # a refusal is an answer; a crash is not
    check_cases("damaged model files", _CASES, one)
    _ = len(cases)


def test_damaged_npy() raises:
    # the members themselves: a file's CRC refuses most damage before the header is read
    var cases = damaged_cases(_npy(String("<f4"), True, String("(2, 3, 4)"), 96), 461, _CASES)
    var texts = damaged_cases(_npy(String("<U2"), False, String("(3,)"), 24), 462, _CASES)
    for k in range(_CASES):  # both lists as one
        cases.append(texts[k].copy())
    var cp = cases.unsafe_ptr()
    def one(k: Int) raises {imm cp}:
        ref bytes = cp[unsafe_offset=k]
        try:
            var member = NativeArchiveDecoded()
            member.layout = native_npy_layout(ArchiveSpan(Int(bytes.unsafe_ptr()), len(bytes)), 12)
            require(member.layout.payload.size <= len(bytes), "a payload past the bytes")
            if member.layout.kind == 0:
                _ = archive_block_of(0, member, 1, member.layout.count)
        except problem:
            require(String(problem) != "a payload past the bytes", String(problem))
    check_cases("damaged npy members", 2 * _CASES, one)
    _ = len(cases)


def test_damaged_streams() raises:
    var methods: List[Int] = [8, 12, 14, 93]
    var cases = List[List[UInt8]]()
    for m in range(4):
        # the library is found here: an absent one is red, never taken for a refusal
        _ = archive_zlib() if methods[m] == 8 else archive_codec_library(methods[m])
        var some = damaged_cases(archive_codec_fixture(methods[m], 2), 463 + m, _CASES // 4)
        for k in range(len(some)):
            cases.append(some[k].copy())
    var cp = cases.unsafe_ptr()
    def one(k: Int) raises {imm cp}:
        ref bytes = cp[unsafe_offset=k]
        var which = k // (_CASES // 4)
        var method = 8 if which == 0 else (12 if which == 1 else (14 if which == 2 else 93))
        var size = 65536
        if k % 2 == 1:
            size = _HUGE  # and a directory length no such stream gives
        try:
            var plain = archive_inflate(ArchiveSpan(Int(bytes.unsafe_ptr()), len(bytes)), method, size)
            require(len(plain) == size, "a decoder answered another length")
        except problem:
            require(String(problem) != "a decoder answered another length", String(problem))
    check_cases("damaged compressed members", len(cases), one)
    _ = len(cases)


# ---- one hand-made input per gap ----


def _gap_npy(shape: String, descr: String) raises:
    var bytes = _npy(descr, False, shape, 0)
    _ = native_npy_layout(ArchiveSpan(Int(bytes.unsafe_ptr()), len(bytes)), 12)
    _ = len(bytes)


def _gap(which: Int) raises:
    if which == 0:
        _gap_npy(String("(0, 4611686018427387904, 4)"), String("<f4"))  # no element, strides that wrap
    elif which == 1:
        _gap_npy(String("(4611686018427387904, 4, 0)"), String("<f4"))
    elif which == 2:
        _gap_npy(String("(1099511627776,)"), String("|S0"))  # 2^40 cells with no bytes behind them
    elif which < 7:
        # a stream of a few bytes whose directory says 2^40: sized the output before
        var method = 8 if which == 3 else (12 if which == 4 else (14 if which == 5 else 93))
        var packed = archive_codec_fixture(method, 0)
        _ = archive_inflate(ArchiveSpan(Int(packed.unsafe_ptr()), len(packed)), method, _HUGE)
        _ = len(packed)
    elif which == 7:
        # 2^32 x 2^32 wrapped to the 0 elements the member holds
        var bytes = _npy(String("<f4"), False, String("(0,)"), 0)
        var member = NativeArchiveDecoded()
        member.layout = native_npy_layout(ArchiveSpan(Int(bytes.unsafe_ptr()), len(bytes)), 12)
        _ = archive_block_of(0, member, 1 << 32, 1 << 32)
        _ = len(bytes)
    elif which == 8:
        # outputs counting -4 and 8 classes of 4: the second output's words began before the table
        var members = List[NativeArchiveMember]()
        members.append(archive_i64_vector(String("class_codes"), [1]))
        var bytes = archive_zip_bytes(members)
        var decoded = archive_members_of(Int(bytes.unsafe_ptr()), len(bytes))
        var load = ArchiveLoad(String("KNeighborsClassifier"))
        load.labels_i64([0, 1, 2, 3])
        load.class_counts = [-4, 8]
        archive_load_class_codes(load, decoded, String("KNeighborsClassifier"))
        _ = len(bytes)
    elif which == 9:
        archive_value_whole(SchemaValue(SCHEMA_VALUE_ARRAY, [1.0, 2.0, 3.0, 4.0], 3, List[String]()))
    elif which == 10:
        archive_value_whole(SchemaValue(SCHEMA_VALUE_DICT, [1.0], 0, [String("a"), String("b")]))
    elif which == 11:
        var value = SchemaValue(SCHEMA_VALUE_BYTES, 1.0, String(""))
        value.texts = [String("abc")]
        value.exact = [Int64(9)]  # nine bytes of a text of three
        archive_value_whole(value)
    elif which == 12:
        var value = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, 2.0, String(""))
        value.handles = [Int64(0), Int64(0)]
        value.keys = [String("one")]
        archive_value_whole(value)
    elif which == 13:
        archive_shape_whole([4, 1, 65], 64)  # more classes than the arrays that hold the model have bytes
    elif which == 14:
        # two kernel nodes whose scale counts are -1 and 2: they sum to the table's 1
        var members = List[NativeArchiveMember]()
        members.append(archive_i64_vector(String("ints"), [1, 0, 0, 1]))
        members.append(archive_f64_words(String("reals"), [0.0, 0.0, 0.0, 0.0]))
        var x = archive_f32_words(String("X_train"), [1.0])
        x.shape = [1, 1]
        x.strides = [4, 4]
        members.append(x^)
        members.append(archive_f32_words(String("L"), [1.0]))
        members.append(archive_f32_words(String("alpha"), [1.0]))
        members.append(archive_i32_words(String("kinds"), [0, 0]))
        members.append(archive_f64_words(String("params"), [1.0, 1.0]))
        members.append(archive_i32_words(String("ls_len"), [-1, 2]))
        members.append(archive_f64_words(String("ls"), [1.0]))
        var bytes = archive_zip_bytes(members)
        _ = native_archive_gpr_plan(archive_members_of(Int(bytes.unsafe_ptr()), len(bytes)))
        _ = len(bytes)
    elif which >= 16 and which <= 18:
        # GaussianProcessClassifier kernel nodes whose scale counts are -1 and 2 (they sum to meta's 1), or 2 scales
        # counted where the table holds 1: a node's scales were read outside the table; or no node at all, whose root
        # was read before the first
        var meta: List[Int] = [1, 1, 1, 1, 1, 2]
        var kinds: List[Int] = [0, 0]
        var kparams: List[Float64] = [1.0, 1.0]
        var lengths: List[Int] = [-1, 2]
        if which == 17:
            meta[4] = 2
            kinds = [0]
            kparams = [1.0]
            lengths = [2]
        elif which == 18:
            meta[4] = 0
            kinds = List[Int]()
            kparams = List[Float64]()
            lengths = List[Int]()
        var members = List[NativeArchiveMember]()
        members.append(archive_string(String("numeric_mode"), String("identical")))
        members.append(archive_i64_vector(String("meta"), meta))
        members.append(archive_i32_words(String("kinds"), kinds))
        members.append(archive_f32_words(String("kparams"), kparams))
        members.append(archive_i32_words(String("ls_len"), lengths))
        var scales: List[Float64] = [1.0]
        members.append(archive_f32_words(String("ls"), scales))
        var bytes = archive_zip_bytes(members)
        _ = native_archive_gpc_plan(archive_members_of(Int(bytes.unsafe_ptr()), len(bytes)), False, 0)
        _ = len(bytes)
    else:
        # no series, so every array is empty whatever the orders say
        var members = List[NativeArchiveMember]()
        members.append(archive_i64_vector(String("meta"), [_HUGE, 0, 0, 0, 0, 0, 0, 1, 0, 8, 0, 0]))
        var bytes = archive_zip_bytes(members)
        _ = native_archive_arima_plan(archive_members_of(Int(bytes.unsafe_ptr()), len(bytes)), False, 0, False,
                                      ArchiveClass(List[String](), String("")))
        _ = len(bytes)


def _refuses(which: Int) raises:
    var want: List[String] = [
        "larger than any memory", "larger than any memory", "cells of no width", "length differs", "length differs",
        "length differs", "length differs", "larger than any memory", "saved outputs' classes", "does not hold the elements",
        "does not hold the elements", "does not hold the elements", "does not hold the elements", "the fitted shape holds",
        "malformed kernel spec", "records 0 series", "kernel arrays disagree", "kernel arrays disagree",
        "kernel arrays disagree",
    ]
    var words = String("")
    try:
        _gap(which)
    except problem:
        words = String(problem)
    require(words.find(want[which]) >= 0, "gap " + String(which) + ": '" + words + "', not '" + want[which] + "'")


def test_svc_layout_rows() raises:
    """Three pair machines over rows 5, 7 and 2^31 - 1 (a layout table up to the greatest row took 32 GB): support_ is
    class-major and ascending, with the counts and the negated coefficients of `fit`'s layout."""
    var members = List[NativeArchiveMember]()
    var top = 2147483647
    members.append(archive_i64_vector(String("meta"), [1, 3, 0, 0, 0, 0]))
    members.append(archive_f64_words(String("hyper"), [1.0, 0.5, 0.001, 0.0]))
    members.append(archive_string(String("gamma"), String("scale")))
    members.append(archive_string(String("kernel"), String("rbf")))
    members.append(archive_i64_vector(String("classes"), [0, 1, 2]))
    members.append(archive_i64_vector(String("pair_meta"), [0, 1, 2, 9, 0, 2, 2, 9, 1, 2, 2, 9]))
    members.append(archive_f32_words(String("pair_b"), [0.0, 0.0, 0.0]))
    members.append(archive_i32_words(String("pair_support"), [top, 5, 5, 7, top, 7]))
    members.append(archive_f32_words(String("pair_dual"), [1.0, -1.0, -2.0, 2.0, -3.0, 3.0]))
    members.append(archive_f32_words(String("pair_sv"), [0.1, 0.2, 0.2, 0.3, 0.1, 0.3]))
    members.append(archive_string(String("shape"), String("ovo")))
    members.append(archive_i64_vector(String("break_ties"), [0]))
    var bytes = archive_zip_bytes(members)
    var decoded = archive_members_of(Int(bytes.unsafe_ptr()), len(bytes))
    var plan = native_archive_svm_plan(decoded, False, 0, True)
    native_archive_svm_tail(decoded, plan, False, 0, True, False)
    var want: List[Int] = [5, top, 7, 1, 1, 1]
    require(len(plan.words) == 12, "the layout holds " + String(len(plan.words)) + " words")
    for i in range(6):
        require(Int(plan.words[i]) == want[i], "layout word " + String(i) + " is " + String(plan.words[i]))
    var dual: List[Float32] = [1.0, -1.0, -2.0, 2.0, 3.0, -3.0]
    for i in range(6):
        require(bitcast[DType.float32](plan.words[6 + i]) == dual[i], "dual coefficient " + String(i))
    _ = len(bytes)


def test_valid_inputs() raises:
    check_cases("valid inputs", 7, _valid)


def test_gaps_refused() raises:
    check_cases("hand-made hostile inputs", 19, _refuses)


def _replaced(which: Int) raises:
    """A format an earlier version wrote is read by no family and refused with the tag found and the tag read."""
    var old: List[String] = ["mojolearn-linear-1", "mojolearn-iforest-1", "mojolearn-umap-1", "mojolearn-hdbscan-1",
                             "mojolearn-hdbscan-2", "mojolearn-hdbscan-3", "mojolearn-knn-1", "mojolearn-radius-1"]
    var now: List[String] = ["mojolearn-linear-2", "mojolearn-iforest-2", "mojolearn-umap-2", "mojolearn-hdbscan-4",
                             "mojolearn-hdbscan-4", "mojolearn-hdbscan-4", "mojolearn-knn-2", "mojolearn-knn-2"]
    require(archive_tag_family(old[which]) == -1, old[which] + " has a reader")
    require(archive_tag_family(now[which]) >= 0, now[which] + " has no reader")
    var want = "the model file is " + old[which] + "; this library reads " + now[which] + ":"
    var words = archive_pending(old[which])
    require(words.startswith("ValueError") and words.find(want) >= 0, old[which] + ": '" + words + "'")


def test_replaced_formats_refused() raises:
    check_cases("replaced model file formats", 8, _replaced)


def test_every_written_format_has_a_reader() raises:
    """The Gaussian process formats, once refused as having no reader, have one; a tag no release wrote is refused by its
    name."""
    require(archive_tag_family("mojolearn-gp-1") >= 0 and archive_tag_family("mojolearn.gpc.v1") >= 0,
            "a Gaussian process format has no reader")
    require(archive_tag_family("mojolearn-holtwinters-1") >= 0 and archive_tag_family("mojolearn-embedding-1") >= 0,
            "ExponentialSmoothing's or Embedding's format has no reader")
    var words = archive_pending("mojolearn-other-9")
    require(words.startswith("ValueError") and "'mojolearn-other-9', which this library does not know" in words, words)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
