# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HDF5 WRITER (lane w631, 2026-12-23; plan docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md item 5, Design 3,
task L8): the subset of the HDF5 File Format Specification 3.0 that our own reader (formats/hdf5_file.mojo,
hdf5_heap.mojo, hdf5_read.mojo, hdf5_data.mojo) AND libhdf5 (h5py, AnnData, Scanpy, HDF5.jl, the R and MATLAB readers)
read, written from the same layouts the reader parses. ONE HDF5 implementation: the metadata checksum is the reader's
`h5_lookup3`, the datatype class codes and the layout / chunk index / dataspace codes are the reader's (imported, never
restated), and a written file is judged by reading it back through the reader. Python-free, no HDF5 library.

WHAT IS WRITTEN (one fixed layout; every choice is the simplest form both readers take):
  superblock   version 2 at byte 0 (offsets and lengths of 8 bytes, base address 0, no superblock extension, the end
               of file address, the root group's object header, the lookup3 checksum); libhdf5 1.8 and later read it
  object       version 2 headers ("OHDR": no times, no attribute phase words, chunk 0's size in 4 bytes, the lookup3
  headers      checksum), every message in chunk 0 (no continuation); a message holds at most 65535 bytes (the format's
               16-bit size), a larger attribute is refused by name
  groups       new style, compact: a link info message (no fractal heap, no name index), a group info message, one
               hard link message per member in byte order of the UTF-8 names (h5py's listing order), the names' UTF-8
               character set stated
  datasets     a version 2 dataspace (scalar, or simple without maximum dimensions), the datatype, a version 3 fill
               value message (nothing defined: zeros), and a version 3 layout: CONTIGUOUS (the bytes back to back in
               C order; an empty dataset names no address) or, with deflate, CHUNKED through a version 1 B-tree of
               chunks (node type 1, libhdf5's default 2K = 64 entries a node, each node at its full size, as libhdf5
               reads it), every chunk deflated (zlib, the filter pipeline message version 2, filter 1 with its level) or
               in h5py's lzf code (formats/lzf.mojo, filter 32000; its bytes are ours and the same on every host)
  datatypes    little-endian fixed-point (int8 .. int64, uint8 .. uint64), IEEE half / single / double, numpy's bool as
               h5py writes it (an enumeration FALSE = 0, TRUE = 1 over int8), and variable-length UTF-8 strings (a
               global heap object per string)
  attributes   version 3 attribute messages (compact, in the header): variable-length UTF-8 strings (scalar or a
               list), int64 arrays, a bool scalar, an empty float64 array
  global heap  collections ("GCOL" version 1) of at most 65535 objects, each at least 4096 bytes (libhdf5's
               H5HG_MINSIZE: libhdf5 reads a collection's first 4096 bytes before its size), its free space as object 0
DETERMINISTIC BYTES: no time, no random word, no address of this process enters a file; the layout is a fixed order
  (the caller's order of the objects it writes); so the same content gives the same file on every platform and every
  column, judged by digest. With deflate the chunks are zlib's output, which depends on the zlib the process loads:
  such a file is judged by the data read back, not by its bytes. THE ZLIB (lane w631a): the deflate is the system
  zlib's, loaded once per process through core/native_archive_write.mojo `archive_zlib`, the same library the reader
  inflates every HDF5 chunk with (hdf5_data.mojo), the medical image and DICOM writers deflate with
  (formats_io.mojo `mi_deflate`) and the archives use: the tree's ONE deflate, not a second implementation. zlib's
  output can differ between zlib versions (Apple's and Linux's), so no digest, test or verify lane ever judges a gzip
  file's bytes: the gzip verify test and native check judge the data read back (inflate is exact on every zlib).
SETTLED FROM THE SPECIFICATION (HDF5 File Format Specification 3.0; lane w631a, 2026-12-23), each against what libhdf5
  itself writes and what our reader parses:
  floats       datatype class 1, version 1: bit field byte 0 = 0x20 (bit 0 little-endian, bits 1-3 no padding, bits 4-5
               = 2 "the mantissa's leading bit implied", bit 6 not VAX), byte 1 the sign bit's place (15 / 31 / 63);
               properties bit offset 0, precision 16 / 32 / 64, exponent at 10 / 23 / 52 of 5 / 8 / 11 bits, mantissa
               at 0 of 10 / 23 / 52 bits, bias 15 / 127 / 1023: H5T_IEEE_F16LE / F32LE / F64LE exactly (spec IV.A.2.d,
               the floating-point property table); the reader's IEEE test (hdf5_read.mojo h5_parse_type) is the same.
  vlen string  class 9, version 1: bits 0-3 the type (1 a string), bits 4-7 the padding (0 null-terminated: h5py's
               string_dtype() is H5T_C_S1 with STR_NULLTERM), bits 8-11 the character set (1 UTF-8): bytes 0x01 0x01
               0x00, as libhdf5's H5O__dtype_decode_helper reads them (type = flags & 0x0f, pad = flags >> 4 & 0x0f,
               cset = flags >> 8 & 0x0f) and our reader does; size 16 (H5T__vlen_set_loc on disk: 4 + an address + 4);
               the base type unsigned 8-bit little-endian fixed point: libhdf5's H5T__set_size makes a variable string
               a VLEN over H5T_NATIVE_UCHAR and H5O_dtype_encode writes that parent.
  empty string a zero-size global heap object and a record of length 0 naming it: libhdf5's H5T__vlen_disk_write
               writes seq_len, then H5VL_blob_put / H5HG_insert of seq_len * 1 = 0 bytes (an object of size 0), so an
               h5py-written "" is this form; h5py and our reader read length 0 as "" without looking the object up.
  global heap  "GCOL" version 1, objects 16-byte headers then their bytes padded to 8; a collection at least 4096 bytes:
               libhdf5 allocates every collection with MAX(H5HG_MINSIZE 4096, need) (H5HG__create) and its cache reads a
               collection's first H5HG_MINSIZE bytes before its size word (H5HG__cache_heap_get_initial_load_size);
               the free space is object 0 whose size counts its own header (H5HG__cache_heap_deserialize), or zeros
               when under 16 bytes remain.
  chunk B-tree version 1, node type 1, K = 32 (HDF5_BTREE_CHUNK_IK_DEF; a version 2 superblock carries no K, libhdf5
               uses the default), every node at its full size 24 + 64 * 8 + 65 * key bytes; a key is the chunk's stored
               bytes (4), filter mask (4), and rank + 1 offsets of 8 bytes, the last the element dimension's. The RIGHT
               KEY after a node's last chunk: libhdf5's H5D__btree_new_node sets every scaled offset to the chunk's + 1
               (the element dimension too) and H5D__btree_encode_key writes scaled * dim, so its element dimension is
               the element size (written so: `_btree`); interior keys are the next node's first chunk's (element
               dimension 0). A tree of more than 64 chunks has internal levels (each child one level down, as libhdf5's
               H5B_find descends); each level's nodes are linked by their left / right sibling addresses as libhdf5's
               splits link them (libhdf5 1.8's H5B_iterate walks the leaves by right sibling).
  layout       version 3: contiguous = address + size (an empty dataset: the undefined address and 0, as an unwritten
               late-allocated dataset); chunked = rank + 1, the B-tree's address, rank + 1 four-byte dims (the last the
               element size). Fill value version 3: flags = allocation time (2 late contiguous, 3 incremental chunked,
               libhdf5's defaults) | fill write time 2 (if set) << 2, no value defined: 0x0A / 0x0B. Filter pipeline
               version 2: filter 1 (a predefined id: no name length), flags 1 (H5Z_FLAG_OPTIONAL, as H5Pset_deflate
               adds it), one client value (the level), no padding (version 2 pads nothing).
  groups       new-style compact groups need a link info message (version 0, no creation order, the fractal heap and
               name index undefined) and a group info message (version 0, flags 0): both written; link messages
               version 1 with the character set stated (flags bit 4) and no link type (a hard link). All of it needs a
               version 2 superblock and version 2 object headers (libhdf5 1.8's "latest format"), which is what is
               written; the object header flags 0x02 (chunk 0's size in 4 bytes, no times: bit 5 clear).
  attributes   version 3 (the name's character set byte; name, datatype and dataspace not padded), datatype and
               dataspace unshared; an empty array is a version 2 simple dataspace of extent 0 with no value bytes.
NOT WRITTEN (the reader reads them in files others write; the writer never needs them): superblocks 0 / 1, version 1
  object headers, symbol-table groups, dense links and attributes (fractal heaps, version 2 B-trees), compact datasets,
  the version 4 chunk indexes, the shuffle and other filters, fixed-length strings, compound and other datatypes.

THE FILE IS WRITTEN FROM THE CALLER'S BUFFERS IN PLACE (Care): an uncompressed numeric dataset's bytes are the caller's
  buffer, LENT to the file (H5WFile.lend: an address and a byte count), never copied; the metadata (headers, heap
  collections, B-tree nodes, the string records, deflated chunks) are the file's own pieces. `h5w_write` writes every
  piece in order with one open, `write` calls and one close (THE GATHER WRITE below).

CARE: once per file: one plan, each dataset's bytes lent (or deflated once, the chunks in parallel across the host's
workers, one zlib stream per worker), each string dataset's records and heap built in two parallel passes over its
values, each header checksummed once. Nothing here runs on a reader's path. State: none outside the H5WFile the caller
holds."""
from std.collections import Dict
from std.ffi import c_int, external_call
from std.memory import unsafe_memcpy
from std.math import log, exp2
from std.sys.info import CompilationTarget
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.native_archive_write import ArchiveLibraries, archive_zlib
from core.native_posix_transport_run import posix_errno
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8, MEMBER_F16, MEMBER_BOOL,
    MEMBER_I16, MEMBER_U16, MEMBER_U64, member_dtype_bytes,
)
from tokenizer.lm_corpus_files_run import corpus_os_error
from formats.hdf5_file import H5U8P, H5T_FIXED, H5T_FLOAT, H5T_STRING, H5T_ENUM, H5T_VLEN, h5_lookup3, h5_pad8
from formats.hdf5_read import H5S_SCALAR, H5S_SIMPLE, H5D_CONTIGUOUS, H5D_CHUNKED, H5Z_LZF
from formats.lzf import LzfBytes, LZF_PLACES, lzf_encoded

comptime H5W_SO = 8  # size of offsets
comptime H5W_SL = 8  # size of lengths
comptime H5W_UNDEF = -1
comptime H5W_SUPERBLOCK_BYTES = 48
comptime H5W_GCOL_MIN = 4096  # libhdf5 H5HG_MINSIZE
comptime H5W_GCOL_OBJECTS = 65535  # a global heap object index is 16 bits; 0 is the free space
comptime H5W_GCOL_OBJECT_HEADER = 16  # index (2), reference count (2), reserved (4), size (8)
comptime H5W_VLEN_RECORD = 16  # a variable-length element: length (4), collection address (8), object index (4)
comptime H5W_BTREE_K = 32  # libhdf5's default rank of the chunk B-tree (HDF5_BTREE_CHUNK_IK_DEF): 2K entries a node
comptime H5W_MESSAGE_MAX = 65535
#: a dataset's `level` for h5py's compression='lzf' (-1: none, 0 to 9: gzip's)
comptime H5W_LZF = H5Z_LZF
comptime H5W_TEXT = 5  # FN_TEXT / MEMBER TEXT: NUL-ended UTF-8 values back to back (core/fn_entry_kit.mojo)
comptime _ZSTREAM_WORDS = 14  # the z_stream of the public zlib.h LP64 ABI (formats/hdf5_data.mojo, the reader's)

#: object header message types (the reader's `_message` codes)
comptime _MSG_DATASPACE = 0x01
comptime _MSG_LINK_INFO = 0x02
comptime _MSG_DATATYPE = 0x03
comptime _MSG_FILL = 0x05
comptime _MSG_LINK = 0x06
comptime _MSG_LAYOUT = 0x08
comptime _MSG_GROUP_INFO = 0x0A
comptime _MSG_PIPELINE = 0x0B
comptime _MSG_ATTRIBUTE = 0x0C

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


# ---- bytes


struct H5WBytes(Movable):
    """Bytes appended field by field, little-endian words (the reader's `le`, inverted)."""
    var b: List[UInt8]

    def __init__(out self):
        self.b = List[UInt8]()

    def __init__(out self, capacity: Int):
        self.b = List[UInt8](capacity=capacity)

    def at(self) -> Int:
        return len(self.b)

    def u8(mut self, v: Int):
        self.b.append(UInt8(v & 255))

    def le(mut self, v: Int, n: Int):
        for k in range(n):  # small-loop(one word's bytes)
            self.b.append(UInt8((v >> (8 * k)) & 255))

    def undef(mut self):
        """The undefined address (every bit set)."""
        for _ in range(H5W_SO):  # small-loop(one address's bytes)
            self.b.append(UInt8(255))

    def address(mut self, v: Int):
        if v == H5W_UNDEF:
            self.undef()
        else:
            self.le(v, H5W_SO)

    def zeros(mut self, n: Int):
        for _ in range(n):  # small-loop(a header's padding: at most a node's unused entries)
            self.b.append(UInt8(0))

    def text(mut self, t: String):
        var s = t.as_bytes()
        for k in range(len(s)):  # small-loop(one name's bytes)
            self.b.append(s[k])

    def extend(mut self, other: List[UInt8]):
        for k in range(len(other)):  # small-loop(a message body: at most 65535 bytes, once per message)
            self.b.append(other[k])

    def set_le(mut self, at: Int, v: Int, n: Int):
        for k in range(n):  # small-loop(one word's bytes)
            self.b[at + k] = UInt8((v >> (8 * k)) & 255)

    def take(mut self) -> List[UInt8]:
        var out = List[UInt8]()
        swap(out, self.b)
        return out^


# ---- the file: its pieces, in order


struct H5WFile(Movable):
    """The file being built (module note): its pieces in file order, each the file's own bytes (`owned[kind]`) or a
    caller's buffer LENT by address (`kind` -1); `size` the bytes so far, which is the next piece's address (the base
    address is 0). Piece 0 is the superblock, written last (`h5w_finish`). `strings` the attribute strings (added by
    the caller's plan, put by `h5w_attr_strings` before the first header that names one)."""
    var owned: List[List[UInt8]]
    var kinds: List[Int]
    var addresses: List[Int]
    var counts: List[Int]
    var size: Int
    var strings: H5WStrings

    def __init__(out self):
        self.owned = List[List[UInt8]]()
        self.kinds = List[Int]()
        self.addresses = List[Int]()
        self.counts = List[Int]()
        self.size = 0
        self.strings = H5WStrings()
        _ = self.put(List[UInt8](length=H5W_SUPERBLOCK_BYTES, fill=UInt8(0)))

    def put(mut self, var bytes: List[UInt8]) -> Int:
        """`bytes` as the next piece (moved, never copied): its address."""
        var at = self.size
        var n = len(bytes)
        self.kinds.append(len(self.owned))
        self.addresses.append(0)
        self.counts.append(n)
        self.owned.append(bytes^)
        self.size += n
        return at

    def lend(mut self, address: Int, count: Int) -> Int:
        """`count` bytes of a caller's buffer at `address` as the next piece (the caller keeps the buffer alive until
        h5w_write returns): its address."""
        var at = self.size
        self.kinds.append(-1)
        self.addresses.append(address)
        self.counts.append(count)
        self.size += count
        return at


def h5w_attr_strings(mut file: H5WFile):
    """The collections of every attribute string added (in order of first use), put into the file: once, before the
    first header."""
    var n = len(file.strings.values)
    var c = 0
    while c * H5W_GCOL_OBJECTS < n:  # small-loop(the attribute strings' collections: one for 65535 strings)
        var bytes = file.strings.collection(c)
        var at = file.put(bytes^)
        file.strings.collections.append(at)
        c += 1


def h5w_finish(mut file: H5WFile, root: Int):
    """The superblock (version 2; module note) of a file whose root group's object header is at `root`, its end of
    file address the file's size, its checksum the reader's lookup3 over its first 44 bytes."""
    var s = H5WBytes(H5W_SUPERBLOCK_BYTES)
    var signature: List[Int] = [0x89, 0x48, 0x44, 0x46, 0x0D, 0x0A, 0x1A, 0x0A]
    for k in range(8):  # small-loop(the 8-byte signature)
        s.u8(signature[k])
    s.u8(2)  # version
    s.u8(H5W_SO)
    s.u8(H5W_SL)
    s.u8(0)  # file consistency flags
    s.address(0)  # base address
    s.undef()  # superblock extension address
    s.address(file.size)  # end of file address
    s.address(root)
    var sum = h5_lookup3(Int(s.b.unsafe_ptr()), s.at(), -1)
    s.le(Int(sum), 4)
    file.owned[0] = s.take()


def h5w_write(path: String, file: H5WFile) raises:
    """THE GATHER WRITE: create or truncate `path` (mode 0666 before the umask) and write every piece in order, the
    lent ones from the caller's buffers in place. One open, the `write` calls each piece needs (partial writes taken
    up), one close; an OSError in errno's words (tokenizer/lm_corpus_files_run.mojo `corpus_os_error`, the one POSIX
    writer's). Written here, not through `corpus_run_write`: that one writes ONE buffer, and the file's numeric data
    are the caller's buffers, which are not copied into one (Care: no copy of X to write it)."""
    var target = path.copy()
    var cwd_fd = -100  # AT_FDCWD
    var flags = 1 | 0x40 | 0x200 | 0x80000  # O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC
    comptime if CompilationTarget.is_macos():
        cwd_fd = -2
        flags = 1 | 0x200 | 0x400 | 0x1000000
    var fd = -1
    while fd < 0:  # small-loop(an interrupted open is taken up again)
        fd = Int(external_call["openat", c_int, num_fixed_args=3](c_int(cwd_fd), target.as_c_string_span().ptr(),
                                                                 c_int(flags), c_int(438)))
        if fd < 0:
            var number = posix_errno()
            if number != 4:
                raise corpus_os_error(path, number)
    var failed = 0
    for k in range(len(file.kinds)):  # driver-loop: over the file's pieces (headers, heaps, lent buffers)
        var address = file.addresses[k]
        if file.kinds[k] >= 0:
            address = Int(file.owned[file.kinds[k]].unsafe_ptr())
        var count = file.counts[k]
        var done = 0
        while done < count:  # driver-loop: over partial writes of one piece
            var put = external_call["write", Int](Int32(fd), H5U8P(unsafe_from_address=address + done), count - done)
            if put > 0:
                done += put
            elif put == 0:
                failed = 5
                break
            else:
                var number = posix_errno()
                if number != 4:
                    failed = number
                    break
        if failed != 0:
            break
    if external_call["close", c_int](c_int(fd)) != 0 and failed == 0:
        failed = posix_errno()
    if failed != 0:
        raise corpus_os_error(path, failed)
    _ = file.owned[0].unsafe_ptr()


# ---- datatypes (the reader's h5_parse_type, inverted)


def h5w_type(dtype: Int) raises -> List[UInt8]:
    """The datatype message of a MEMBER dtype (module note, datatypes): H5W_TEXT a variable-length UTF-8 string."""
    var t = H5WBytes(40)
    if dtype == MEMBER_F16 or dtype == MEMBER_F32 or dtype == MEMBER_F64:
        var size = 2 if dtype == MEMBER_F16 else (4 if dtype == MEMBER_F32 else 8)
        t.u8((1 << 4) | H5T_FLOAT)
        t.u8(0x20)  # little-endian, no padding, the mantissa's leading bit implied
        t.u8(8 * size - 1)  # the sign bit
        t.u8(0)
        t.le(size, 4)
        t.le(0, 2)  # bit offset
        t.le(8 * size, 2)  # precision
        # exponent location, exponent size, mantissa location, mantissa size, exponent bias (the reader's IEEE test)
        var exp_at = 10 if size == 2 else (23 if size == 4 else 52)
        var exp_size = 5 if size == 2 else (8 if size == 4 else 11)
        var bias = 15 if size == 2 else (127 if size == 4 else 1023)
        t.u8(exp_at)
        t.u8(exp_size)
        t.u8(0)
        t.u8(exp_at)
        t.le(bias, 4)
        return t.take()
    if dtype == MEMBER_BOOL:
        # h5py's numpy bool: an enumeration (version 1: names padded to 8 bytes) of 2 members over int8
        t.u8((1 << 4) | H5T_ENUM)
        t.le(2, 2)  # member count
        t.u8(0)
        t.le(1, 4)
        t.extend(_fixed(1, True))
        t.text("FALSE")
        t.zeros(3)
        t.text("TRUE")
        t.zeros(4)
        t.u8(0)
        t.u8(1)
        return t.take()
    if dtype == H5W_TEXT:
        t.u8((1 << 4) | H5T_VLEN)
        t.u8(0x01)  # a string, null-terminated padding
        t.u8(0x01)  # UTF-8
        t.u8(0)
        t.le(H5W_VLEN_RECORD, 4)
        t.extend(_fixed(1, False))  # libhdf5's base of a variable-length string: unsigned char
        return t.take()
    var item = _int_bytes(dtype)
    if item == 0:
        raise Error("TypeError: write_h5ad: a dtype code " + String(dtype) + " has no HDF5 datatype here")
    return _fixed(item, _int_signed(dtype))


def _fixed(size: Int, signed: Bool) -> List[UInt8]:
    var t = H5WBytes(12)
    t.u8((1 << 4) | H5T_FIXED)
    t.u8(0x08 if signed else 0)
    t.u8(0)
    t.u8(0)
    t.le(size, 4)
    t.le(0, 2)
    t.le(8 * size, 2)
    return t.take()


def _int_bytes(dtype: Int) -> Int:
    if dtype == MEMBER_I8 or dtype == MEMBER_U8:
        return 1
    if dtype == MEMBER_I16 or dtype == MEMBER_U16:
        return 2
    if dtype == MEMBER_I32 or dtype == MEMBER_U32:
        return 4
    if dtype == MEMBER_I64 or dtype == MEMBER_U64:
        return 8
    return 0


def _int_signed(dtype: Int) -> Bool:
    return dtype == MEMBER_I8 or dtype == MEMBER_I16 or dtype == MEMBER_I32 or dtype == MEMBER_I64


def h5w_item(dtype: Int) -> Int:
    """The stored bytes of one element (a string: its 16-byte variable-length record)."""
    if dtype == H5W_TEXT:
        return H5W_VLEN_RECORD
    if dtype == MEMBER_BOOL:
        return 1
    return member_dtype_bytes(dtype)


def h5w_space(dims: List[Int], scalar: Bool) -> List[UInt8]:
    """A version 2 dataspace: scalar, or simple of `dims` without maximum dimensions."""
    var s = H5WBytes(4 + 8 * len(dims))
    s.u8(2)
    s.u8(0 if scalar else len(dims))
    s.u8(0)
    s.u8(H5S_SCALAR if scalar else H5S_SIMPLE)
    if not scalar:
        for k in range(len(dims)):  # small-loop(the dataspace's axes)
            s.le(dims[k], H5W_SL)
    return s.take()


# ---- attributes


comptime H5WA_TEXT = 0  # a variable-length UTF-8 string scalar
comptime H5WA_TEXTS = 1  # a list of them
comptime H5WA_INTS = 2  # an int64 array
comptime H5WA_BOOL = 3  # a bool scalar
comptime H5WA_EMPTY = 4  # an empty float64 array (h5py's `attrs[k] = []`, AnnData's empty column-order)


struct H5WAttr(Copyable, Movable):
    """One attribute to write: its name, form (H5WA_*), texts or ints."""
    var name: String
    var form: Int
    var texts: List[String]
    var ints: List[Int]

    def __init__(out self, var name: String, form: Int):
        self.name = name^
        self.form = form
        self.texts = List[String]()
        self.ints = List[Int]()


def h5w_attr_text(var name: String, var value: String) -> H5WAttr:
    var a = H5WAttr(name^, H5WA_TEXT)
    a.texts.append(value^)
    return a^


struct H5WStrings(Movable):
    """THE ATTRIBUTES' STRINGS: every distinct attribute string of the file once (an object of one global heap
    collection set written before every header that names them), with its collection's address and object index.
    The values recur (every element's "encoding-type"): one object each, found by a dictionary lookup once per
    attribute value (never per row)."""
    var values: List[String]
    var index: Dict[String, Int]
    var collections: List[Int]

    def __init__(out self):
        self.values = List[String]()
        self.index = Dict[String, Int]()
        self.collections = List[Int]()

    def add(mut self, value: String):
        if value not in self.index:
            self.index[value.copy()] = len(self.values)
            self.values.append(value.copy())

    def collection(self, c: Int) -> List[UInt8]:
        """Collection c's bytes: values [c * 65535, ...) as objects 1, 2, ... (module note, global heap)."""
        var n = len(self.values)
        var begin = c * H5W_GCOL_OBJECTS
        var end = min(n, begin + H5W_GCOL_OBJECTS)
        var used = 16
        for k in range(begin, end):  # small-loop(the file's distinct attribute strings)
            used += H5W_GCOL_OBJECT_HEADER + h5_pad8(self.values[k].byte_length())
        var size = _gcol_size(used)
        var g = H5WBytes(size)
        _gcol_header(g, size)
        for k in range(begin, end):  # small-loop(the file's distinct attribute strings)
            var v = self.values[k].as_bytes()
            g.le(k - begin + 1, 2)
            g.le(0, 2)
            g.le(0, 4)
            g.le(len(v), H5W_SL)
            for j in range(len(v)):  # small-loop(one attribute string's bytes)
                g.u8(Int(v[j]))
            g.zeros(h5_pad8(len(v)) - len(v))
        _gcol_free(g, size)
        return g.take()

    def record(self, mut b: H5WBytes, value: String) raises:
        """The 16-byte variable-length element of `value` (added, and its collection put, before)."""
        var k = self.index[value]
        b.le(self.values[k].byte_length(), 4)
        b.address(self.collections[k // H5W_GCOL_OBJECTS])
        b.le(k % H5W_GCOL_OBJECTS + 1, 4)


@always_inline
def _gcol_size(used: Int) -> Int:
    """A collection's bytes: its header and objects, at least H5W_GCOL_MIN (module note), a multiple of 8."""
    return max(H5W_GCOL_MIN, h5_pad8(used))


def _gcol_header(mut g: H5WBytes, size: Int):
    g.text("GCOL")
    g.u8(1)
    g.zeros(3)
    g.le(size, H5W_SL)


def _gcol_free(mut g: H5WBytes, size: Int):
    """The collection's free space after its objects: object 0 naming the rest (its header included, as libhdf5's
    H5HG__cache_heap_deserialize reads it) when 16 bytes or more remain, else zeros."""
    var rest = size - g.at()
    if rest >= H5W_GCOL_OBJECT_HEADER:
        g.le(0, 2)
        g.le(0, 2)
        g.le(0, 4)
        g.le(rest, H5W_SL)
        rest -= H5W_GCOL_OBJECT_HEADER
    g.zeros(rest)


def h5w_attr_message(a: H5WAttr, strings: H5WStrings) raises -> List[UInt8]:
    """A version 3 attribute message (the reader's `_attribute`): name (UTF-8 stated when not ASCII), datatype,
    dataspace, value."""
    var dt = List[UInt8]()
    var ds = List[UInt8]()
    var value = H5WBytes()
    var none = List[Int]()
    if a.form == H5WA_TEXT:
        dt = h5w_type(H5W_TEXT)
        ds = h5w_space(none, True)
        strings.record(value, a.texts[0])
    elif a.form == H5WA_TEXTS:
        dt = h5w_type(H5W_TEXT)
        var dims: List[Int] = [len(a.texts)]
        ds = h5w_space(dims, False)
        for k in range(len(a.texts)):  # small-loop(a list attribute's values: a frame's column names)
            strings.record(value, a.texts[k])
    elif a.form == H5WA_INTS:
        dt = h5w_type(MEMBER_I64)
        var dims: List[Int] = [len(a.ints)]
        ds = h5w_space(dims, False)
        for k in range(len(a.ints)):  # small-loop(a sparse matrix's two extents)
            value.le(a.ints[k], 8)
    elif a.form == H5WA_BOOL:
        dt = h5w_type(MEMBER_BOOL)
        ds = h5w_space(none, True)
        value.u8(1 if len(a.ints) > 0 and a.ints[0] != 0 else 0)
    else:
        dt = h5w_type(MEMBER_F64)
        var dims: List[Int] = [0]
        ds = h5w_space(dims, False)
    var name = a.name.as_bytes()
    var ascii = True
    for k in range(len(name)):  # small-loop(one attribute name's bytes)
        if Int(name[k]) >= 128:
            ascii = False
    var m = H5WBytes(9 + len(name) + len(dt) + len(ds) + value.at())
    m.u8(3)
    m.u8(0)
    m.le(len(name) + 1, 2)
    m.le(len(dt), 2)
    m.le(len(ds), 2)
    m.u8(0 if ascii else 1)
    m.text(a.name)
    m.u8(0)
    m.extend(dt)
    m.extend(ds)
    m.extend(value.b)
    if m.at() > H5W_MESSAGE_MAX:
        raise Error("ValueError: write_h5ad: attribute '" + a.name + "' needs " + String(m.at())
            + " bytes; an HDF5 header message holds at most 65535 (a frame of that many column names)")
    return m.take()


# ---- object headers


struct H5WHeader(Movable):
    """The messages of one version 2 object header, appended in order."""
    var body: H5WBytes

    def __init__(out self):
        self.body = H5WBytes(256)

    def message(mut self, mtype: Int, data: List[UInt8], flags: Int = 0) raises:
        if len(data) > H5W_MESSAGE_MAX:
            raise Error("ValueError: write_h5ad: an HDF5 header message of " + String(len(data))
                + " bytes (at most 65535)")
        self.body.u8(mtype)
        self.body.le(len(data), 2)
        self.body.u8(flags)
        self.body.extend(data)

    def put(mut self, mut file: H5WFile) -> Int:
        """The header ("OHDR", version 2, flags 2: chunk 0's size in 4 bytes; its messages; the lookup3 checksum) put
        into the file: its address."""
        var size = self.body.at()
        var h = H5WBytes(10 + size + 4)
        h.text("OHDR")
        h.u8(2)
        h.u8(0x02)
        h.le(size, 4)
        h.extend(self.body.b)
        var sum = h5_lookup3(Int(h.b.unsafe_ptr()), h.at(), -1)
        h.le(Int(sum), 4)
        return file.put(h.take())


def h5w_group(mut file: H5WFile, names: List[String], addresses: List[Int], attrs: List[H5WAttr]) raises -> Int:
    """A new-style compact group (module note, groups): its members `names` (already in byte order) at `addresses`,
    its attributes; the address of its header."""
    var h = H5WHeader()
    var linfo = H5WBytes(18)
    linfo.u8(0)
    linfo.u8(0)
    linfo.undef()  # no fractal heap: the links are messages
    linfo.undef()  # no name index
    h.message(_MSG_LINK_INFO, linfo.b)
    var ginfo: List[UInt8] = [0, 0]
    h.message(_MSG_GROUP_INFO, ginfo)
    for k in range(len(names)):  # small-loop(the group's members)
        var n = names[k].byte_length()
        var width = 0 if n < 256 else (1 if n < 65536 else 2)
        var link = H5WBytes(12 + n)
        link.u8(1)
        link.u8(width | 0x10)  # the length's width, the character set stated
        link.u8(1)  # UTF-8
        link.le(n, 1 << width)
        link.text(names[k])
        link.address(addresses[k])
        h.message(_MSG_LINK, link.b)
    for k in range(len(attrs)):  # small-loop(the group's attributes)
        h.message(_MSG_ATTRIBUTE, h5w_attr_message(attrs[k], file.strings))
    return h.put(file)


struct H5WData(Movable):
    """One dataset's elements to write: `dtype` (MEMBER_*, H5W_TEXT), `dims` (C order; `scalar` a rank 0 dataspace),
    and its stored bytes: LENT from the caller (`address`, `nbytes`) or the file's own (`owned`, when `own`)."""
    var dtype: Int
    var dims: List[Int]
    var scalar: Bool
    var address: Int
    var nbytes: Int
    var own: Bool
    var owned: List[UInt8]

    def __init__(out self, dtype: Int, var dims: List[Int], scalar: Bool, address: Int, nbytes: Int):
        self.dtype = dtype
        self.dims = dims^
        self.scalar = scalar
        self.address = address
        self.nbytes = nbytes
        self.own = False
        self.owned = List[UInt8]()

    def count(self) -> Int:
        var n = 1
        for k in range(len(self.dims)):  # small-loop(the dataset's axes)
            n *= self.dims[k]
        return n

    def at(self) -> Int:
        """The address of the stored bytes (valid while `self` lives)."""
        if self.own:
            return Int(self.owned.unsafe_ptr())
        return self.address


def h5w_dataset(mut file: H5WFile, mut data: H5WData, attrs: List[H5WAttr], level: Int) raises -> Int:
    """A dataset (module note, datasets): its bytes put first (lent, owned, or deflated chunks when `level` >= 0, chunks in
    the lzf code when it is H5W_LZF, and the dataset is not a scalar or empty), then its header; the header's address. A
    string dataset's `data` holds its records (h5w_strings)."""
    var item = h5w_item(data.dtype)
    var count = data.count()
    if data.nbytes != count * item:
        raise Error("ValueError: write_h5ad: a dataset of " + String(count) + " elements holds " + String(data.nbytes)
            + " bytes (" + String(item) + " an element)")
    var h = H5WHeader()
    h.message(_MSG_DATASPACE, h5w_space(data.dims, data.scalar))
    h.message(_MSG_DATATYPE, h5w_type(data.dtype), 1)
    var chunked = level >= 0 and not data.scalar and count > 0
    # allocation incremental / late, fill written if set (a conditional inside a typed list literal does not
    # compile: "no matching function in initialization"; first local compile, 2026-12-23)
    var fill_flags: UInt8 = 0x0B if chunked else 0x0A
    var fill: List[UInt8] = [3, fill_flags]
    h.message(_MSG_FILL, fill)
    var layout = H5WBytes(40)
    layout.u8(3)
    if chunked:
        var plan = h5w_chunk_shape(data.dims, item)
        var btree = _chunked(file, data, plan, item, level)
        var pipeline = H5WBytes(26)
        pipeline.u8(2)  # version
        pipeline.u8(1)  # one filter
        if level == H5W_LZF:
            pipeline.le(H5Z_LZF, 2)
            pipeline.le(4, 2)  # its name's bytes, stated for a filter HDF5 does not define itself
            pipeline.le(1, 2)  # optional, as h5py adds it
            pipeline.le(3, 2)  # three client values: h5py's filter's revision, the LZF code's version, a chunk's bytes
            pipeline.text("lzf")
            pipeline.u8(0)
            pipeline.le(4, 4)
            pipeline.le(0x0105, 4)
            var chunk_bytes = item
            for k in range(len(plan)):  # small-loop(the chunk's axes)
                chunk_bytes *= plan[k]
            pipeline.le(chunk_bytes, 4)
        else:
            pipeline.le(1, 2)  # deflate
            pipeline.le(1, 2)  # optional, as H5Pset_deflate adds it
            pipeline.le(1, 2)  # one client value
            pipeline.le(level, 4)
        h.message(_MSG_PIPELINE, pipeline.b)
        layout.u8(H5D_CHUNKED)
        layout.u8(len(plan) + 1)
        layout.address(btree)
        for k in range(len(plan)):  # small-loop(the chunk's axes)
            layout.le(plan[k], 4)
        layout.le(item, 4)
    else:
        var at = H5W_UNDEF
        if data.nbytes > 0:
            if data.own:
                var bytes = List[UInt8]()
                swap(bytes, data.owned)
                at = file.put(bytes^)
                data.own = False
            else:
                at = file.lend(data.address, data.nbytes)
        layout.u8(H5D_CONTIGUOUS)
        layout.address(at)
        layout.le(data.nbytes, H5W_SL)
    h.message(_MSG_LAYOUT, layout.b)
    for k in range(len(attrs)):  # small-loop(the dataset's attributes)
        h.message(_MSG_ATTRIBUTE, h5w_attr_message(attrs[k], file.strings))
    return h.put(file)


# ---- strings (variable-length UTF-8: one global heap object a value)


def h5w_text_places(address: Int, nbytes: Int, count: Int, what: String) raises -> Tuple[List[Int], List[Int]]:
    """The byte offset and length of each of the `count` values of a TEXT buffer (NUL-ended values back to back, the
    core's one string-column form), in two parallel passes over its bytes: each task counts the NULs of its stretch,
    a running sum over the tasks gives each stretch's first value, then each task records its values' ends. Refused
    when the NULs are not `count`."""
    var starts = List[Int](length=max(count, 1), fill=0)
    var lengths = List[Int](length=max(count, 1), fill=0)
    if count == 0:
        return (starts^, lengths^)
    var tasks = host_predict_task_count_work(nbytes, nbytes)
    var per = host_predict_chunk(nbytes, tasks)
    var counts = List[Int](length=max(tasks, 1), fill=0)
    var counts_at = Int(counts.unsafe_ptr())

    def tally(worker: Int) {imm address, imm nbytes, imm per, imm counts_at}:
        var begin = worker * per
        var end = min(begin + per, nbytes)
        var s = H5U8P(unsafe_from_address=address)
        var c = 0
        for i in range(begin, end):
            if s[unsafe_offset=i] == 0:
                c += 1
        _IntP(unsafe_from_address=counts_at)[unsafe_offset=worker] = c

    host_parallelize(tally, tasks)
    var firsts = List[Int](length=max(tasks, 1), fill=0)
    var total = 0
    for w in range(tasks):  # small-loop(the tasks: a running sum)
        firsts[w] = total
        total += counts[w]
    if total != count:
        raise Error("ValueError: write_h5ad: '" + what + "' holds " + String(total) + " NUL-ended values; its count says "
            + String(count))
    var starts_at = Int(starts.unsafe_ptr())
    var lengths_at = Int(lengths.unsafe_ptr())
    var firsts_at = Int(firsts.unsafe_ptr())

    def ends(worker: Int) {imm address, imm nbytes, imm per, imm firsts_at, imm starts_at, imm lengths_at, imm count}:
        var begin = worker * per
        var end = min(begin + per, nbytes)
        var s = H5U8P(unsafe_from_address=address)
        var k = _IntP(unsafe_from_address=firsts_at)[unsafe_offset=worker]
        for i in range(begin, end):
            if s[unsafe_offset=i] == 0:
                # value k ends here; value k + 1 starts after it
                if k + 1 < count:
                    _IntP(unsafe_from_address=starts_at)[unsafe_offset=k + 1] = i + 1
                _IntP(unsafe_from_address=lengths_at)[unsafe_offset=k] = i  # its end, made a length below
                k += 1

    host_parallelize(ends, tasks)
    var tasks2 = host_predict_task_count_work(count, count)
    var per2 = host_predict_chunk(count, tasks2)

    def spans(worker: Int) {imm starts_at, imm lengths_at, imm count, imm per2}:
        var begin = worker * per2
        var end = min(begin + per2, count)
        for k in range(begin, end):
            _IntP(unsafe_from_address=lengths_at)[unsafe_offset=k] -= _IntP(unsafe_from_address=starts_at)[unsafe_offset=k]

    host_parallelize(spans, tasks2)
    _ = counts.unsafe_ptr()
    _ = firsts.unsafe_ptr()
    return (starts^, lengths^)


def h5w_arrow_places(offsets: Int, wide: Bool, count: Int, what: String) raises -> Tuple[List[Int], List[Int]]:
    """The byte offset and length of each of the `count` values of a text column in Arrow's form (lane w630's borrowed
    text columns, formats/single_cell_data.mojo TEXT COLUMNS: `offsets` count + 1 int32 (utf8) or int64 (large_utf8,
    `wide`) values; value i is bytes [offsets[i], offsets[i + 1]) from the bytes' first address): one parallel pass
    over the offsets, no scan of the bytes. Refused when an offset runs backwards (the set checked only the first and
    the last)."""
    var starts = List[Int](length=max(count, 1), fill=0)
    var lengths = List[Int](length=max(count, 1), fill=0)
    if count == 0:
        return (starts^, lengths^)
    var tasks = host_predict_task_count_work(count, count)
    var per = host_predict_chunk(count, tasks)
    var bad = List[Int](length=1, fill=-1)
    var bad_at = Int(bad.unsafe_ptr())
    var starts_at = Int(starts.unsafe_ptr())
    var lengths_at = Int(lengths.unsafe_ptr())

    def span(worker: Int) {imm offsets, imm wide, imm count, imm per, imm starts_at, imm lengths_at, imm bad_at}:
        var begin = worker * per
        var end = min(begin + per, count)
        var st = _IntP(unsafe_from_address=starts_at)
        var ln = _IntP(unsafe_from_address=lengths_at)
        if wide:  # the offsets' width tested once a task, never per value
            var o = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=offsets)
            for i in range(begin, end):
                var lo = Int(o[unsafe_offset=i])
                var hi = Int(o[unsafe_offset=i + 1])
                if hi < lo:
                    _IntP(unsafe_from_address=bad_at)[unsafe_offset=0] = i
                st[unsafe_offset=i] = lo
                ln[unsafe_offset=i] = max(hi - lo, 0)
        else:
            var o = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=offsets)
            for i in range(begin, end):
                var lo = Int(o[unsafe_offset=i])
                var hi = Int(o[unsafe_offset=i + 1])
                if hi < lo:
                    _IntP(unsafe_from_address=bad_at)[unsafe_offset=0] = i
                st[unsafe_offset=i] = lo
                ln[unsafe_offset=i] = max(hi - lo, 0)

    host_parallelize(span, tasks)
    _ = starts.unsafe_ptr()
    _ = lengths.unsafe_ptr()
    if bad[0] >= 0:
        raise Error("ValueError: write_h5ad: '" + what + "' has text offsets that run backwards at value "
            + String(bad[0]))
    return (starts^, lengths^)


def h5w_strings(mut file: H5WFile, address: Int, starts: List[Int], lengths: List[Int], count: Int) raises -> List[UInt8]:
    """The global heap collections of `count` string values (value k: `lengths[k]` bytes at `address + starts[k]`),
    one object per value in value order, 65535 a collection (module note, global heap), put into the file as one
    piece; returns the values' 16-byte variable-length records (the dataset's stored bytes). Each object's place is a
    running sum (one add a value); the bytes are copied and the records written in parallel."""
    var records = List[UInt8](length=max(count * H5W_VLEN_RECORD, 1), fill=UInt8(0))
    if count == 0:
        records.resize(0, UInt8(0))
        return records^
    var collections = (count + H5W_GCOL_OBJECTS - 1) // H5W_GCOL_OBJECTS
    var places = List[Int](length=count, fill=0)  # each object's offset in the piece
    var bases = List[Int](length=collections + 1, fill=0)  # each collection's offset in the piece
    var at = 0
    for c in range(collections):  # driver-loop: over the collections (a running sum over their values)
        bases[c] = at
        var p = at + 16
        var end = min(count, (c + 1) * H5W_GCOL_OBJECTS)
        for k in range(c * H5W_GCOL_OBJECTS, end):  # driver-loop: over the values (a prefix sum: each place the last's)
            places[k] = p
            p += H5W_GCOL_OBJECT_HEADER + h5_pad8(lengths[k])
        at += _gcol_size(p - at)
    bases[collections] = at
    var piece = List[UInt8](length=max(at, 1), fill=UInt8(0))
    var piece_at = Int(piece.unsafe_ptr())
    var offset = file.size  # the piece's address in the file: it is put next
    for c in range(collections):  # small-loop(the collections' headers and free space)
        var g = H5WBytes(32)
        _gcol_header(g, bases[c + 1] - bases[c])
        var head = H5U8P(unsafe_from_address=piece_at + bases[c])
        for j in range(16):  # small-loop(a collection header's bytes)
            head[unsafe_offset=j] = g.b[j]
        var last = min(count, (c + 1) * H5W_GCOL_OBJECTS) - 1
        var used = places[last] + H5W_GCOL_OBJECT_HEADER + h5_pad8(lengths[last])
        var rest = bases[c + 1] - used
        if rest >= H5W_GCOL_OBJECT_HEADER:
            var free = H5WBytes(16)
            free.le(0, 2)
            free.le(0, 2)
            free.le(0, 4)
            free.le(rest, H5W_SL)
            var fp = H5U8P(unsafe_from_address=piece_at + used)
            for j in range(16):  # small-loop(the free space object's header)
                fp[unsafe_offset=j] = free.b[j]
    var places_at = Int(places.unsafe_ptr())
    var bases_at = Int(bases.unsafe_ptr())
    var starts_at = Int(starts.unsafe_ptr())
    var lengths_at = Int(lengths.unsafe_ptr())
    var records_at = Int(records.unsafe_ptr())
    var tasks = host_predict_task_count_work(count, count)
    var per = host_predict_chunk(count, tasks)

    def fill(worker: Int) {imm per, imm count, imm piece_at, imm places_at, imm bases_at, imm starts_at, imm lengths_at,
                           imm records_at, imm address, imm offset}:
        var begin = worker * per
        var end = min(begin + per, count)
        for k in range(begin, end):
            var p = _IntP(unsafe_from_address=places_at)[unsafe_offset=k]
            var n = _IntP(unsafe_from_address=lengths_at)[unsafe_offset=k]
            var index = k % H5W_GCOL_OBJECTS + 1
            var o = H5U8P(unsafe_from_address=piece_at + p)
            o[unsafe_offset=0] = UInt8(index & 255)
            o[unsafe_offset=1] = UInt8(index >> 8)
            for j in range(8):  # small-loop(the object's size word)
                o[unsafe_offset=8 + j] = UInt8((n >> (8 * j)) & 255)
            if n > 0:
                unsafe_memcpy(dest=H5U8P(unsafe_from_address=piece_at + p + H5W_GCOL_OBJECT_HEADER),
                              src=H5U8P(unsafe_from_address=address + _IntP(unsafe_from_address=starts_at)[unsafe_offset=k]), count=n)
            var collection = offset + _IntP(unsafe_from_address=bases_at)[unsafe_offset=k // H5W_GCOL_OBJECTS]
            var r = H5U8P(unsafe_from_address=records_at + k * H5W_VLEN_RECORD)
            for j in range(4):  # small-loop(the record's length word)
                r[unsafe_offset=j] = UInt8((n >> (8 * j)) & 255)
            for j in range(8):  # small-loop(the record's collection address)
                r[unsafe_offset=4 + j] = UInt8((collection >> (8 * j)) & 255)
            for j in range(4):  # small-loop(the record's object index)
                r[unsafe_offset=12 + j] = UInt8((index >> (8 * j)) & 255)

    host_parallelize(fill, tasks)
    _ = places.unsafe_ptr()
    _ = bases.unsafe_ptr()
    _ = starts.unsafe_ptr()
    _ = lengths.unsafe_ptr()
    _ = records.unsafe_ptr()
    var put_at = file.put(piece^)
    if put_at != offset:
        raise Error("RuntimeError: write_h5ad: a global heap piece was placed at " + String(put_at) + ", not "
            + String(offset))
    return records^


# ---- chunked datasets (deflate)


def h5w_chunk_shape(dims: List[Int], item: Int) -> List[Int]:
    """h5py's chunk guess (h5py/_hl/filters.py `guess_chunk`, read for its rule, never run): from the dataset's
    shape (an extent 0 counted as 1024) and element bytes, a target of 16 KiB * 2 ** log10(size / 1 MiB) bounded to
    [8 KiB, 1 MiB]; the axes halved in turn (ceil), the first first, until the chunk is under the target or within
    half of it, and under 1 MiB, or one element. The chunk then shrinks to the dataset's extents (an axis of 0 keeps
    1). Once per dataset."""
    var rank = len(dims)
    var chunks = List[Float64](capacity=rank)
    for k in range(rank):  # small-loop(the dataset's axes)
        chunks.append(Float64(dims[k] if dims[k] != 0 else 1024))
    var product = 1.0
    for k in range(rank):  # small-loop(the dataset's axes)
        product *= chunks[k]
    var dset = product * Float64(item)
    var target = 16.0 * 1024.0 * exp2(log(dset / (1024.0 * 1024.0)) / log(10.0))
    if target > 1024.0 * 1024.0:
        target = 1024.0 * 1024.0
    elif target < 8.0 * 1024.0:
        target = 8.0 * 1024.0
    var idx = 0
    while True:  # small-loop(the halvings: at most the bits of the extents)
        var elements = 1.0
        for k in range(rank):  # small-loop(the dataset's axes)
            elements *= chunks[k]
        var bytes = elements * Float64(item)
        if (bytes < target or abs(bytes - target) / target < 0.5) and bytes < 1024.0 * 1024.0:
            break
        if elements == 1.0:
            break
        var a = idx % rank
        chunks[a] = Float64(Int((chunks[a] + 1.0) / 2.0))  # ceil(x / 2) of a whole number
        idx += 1
    var out = List[Int](capacity=rank)
    for k in range(rank):  # small-loop(the dataset's axes)
        out.append(max(1, min(Int(chunks[k]), max(dims[k], 1))))
    return out^


struct _Deflate(Movable):
    """One chunked write's plan: the dataset's dims, the chunk's, every chunk's origin in grid C order, the source,
    and each chunk's deflated bytes (filled by the workers, one slot each)."""
    var rank: Int
    var item: Int
    var dims: List[Int]
    var chunk: List[Int]
    var chunk_bytes: Int
    var origin: List[Int]
    var count: Int
    var src: Int
    var level: Int
    var zlib: Int
    var bound: Int
    var outputs: List[List[UInt8]]
    var errors: List[String]

    def __init__(out self, var dims: List[Int], var chunk: List[Int], item: Int, src: Int, level: Int):
        self.rank = len(dims)
        self.item = item
        self.dims = dims^
        self.chunk = chunk^
        var b = item
        for k in range(self.rank):  # small-loop(the chunk's axes)
            b *= self.chunk[k]
        self.chunk_bytes = b
        self.origin = List[Int]()
        self.count = 0
        self.src = src
        self.level = level
        self.zlib = 0
        self.bound = 0
        self.outputs = List[List[UInt8]]()
        self.errors = List[String]()


def _chunked(mut file: H5WFile, data: H5WData, chunk: List[Int], item: Int, level: Int) raises -> Int:
    """Every chunk of `data` deflated (in parallel: one zlib stream a worker, deflateReset between its chunks) and put
    into the file in grid C order, then the version 1 B-tree over them (module note); the B-tree root's address."""
    var lzf = level == H5W_LZF
    if level < 0 or (level > 9 and not lzf):
        raise Error("ValueError: write_h5ad: compression_opts must be a gzip level 0 to 9, got " + String(level))
    var plan = _Deflate(data.dims.copy(), chunk.copy(), item, data.at(), level)
    var grid = List[Int](capacity=plan.rank)
    var total = 1
    for k in range(plan.rank):  # small-loop(the grid's axes)
        grid.append((plan.dims[k] + plan.chunk[k] - 1) // plan.chunk[k])
        total *= grid[k]
    var o = List[Int](length=plan.rank, fill=0)  # one chunk's origin, reused (no allocation per chunk)
    plan.origin = List[Int](capacity=total * plan.rank)
    for linear in range(total):  # driver-loop: over the chunk grid (origins only; the chunks are deflated in parallel)
        var rest = linear
        for k in range(plan.rank - 1, -1, -1):  # small-loop(the grid's axes)
            o[k] = (rest % grid[k]) * plan.chunk[k]
            rest //= grid[k]
        for k in range(plan.rank):  # small-loop(the grid's axes)
            plan.origin.append(o[k])
    plan.count = total
    if not lzf:
        plan.zlib = archive_zlib()
    plan.outputs = List[List[UInt8]](length=total, fill=List[UInt8]())
    var tasks = host_predict_task_count_work(total, total * plan.chunk_bytes)
    var per = host_predict_chunk(total, tasks)
    plan.errors = List[String](length=max(tasks, 1), fill=String(""))
    var plan_at = Int(Pointer(to=plan))

    def task(worker: Int) {imm plan_at, imm per}:
        ref p = MutPointer[_Deflate, MutUntrackedOrigin](unsafe_from_address=plan_at)[]
        var begin = worker * per
        var end = min(begin + per, p.count)
        try:
            if p.level == H5W_LZF:
                _lzf_chunks(p, begin, end)
            else:
                _deflate_worker(p, begin, end)
        except error:
            p.errors[worker] = String(error)

    host_parallelize(task, tasks)
    _ = data.owned.unsafe_ptr()
    for w in range(len(plan.errors)):  # small-loop(the workers, the first refusal in chunk order)
        if plan.errors[w].byte_length() > 0:
            raise Error("RuntimeError: write_h5ad: " + plan.errors[w])
    # the chunks into the file in grid order, then the B-tree's nodes, leaves first
    var addresses = List[Int](capacity=total)
    var sizes = List[Int](capacity=total)
    for k in range(total):  # driver-loop: over the chunks (each its own piece, moved)
        sizes.append(len(plan.outputs[k]))
        var bytes = List[UInt8]()
        swap(bytes, plan.outputs[k])
        addresses.append(file.put(bytes^))
    if lzf:
        for k in range(total):  # driver-loop: over the chunks (a chunk stored as it is: bit 0 of its filter mask)
            if sizes[k] == plan.chunk_bytes:
                sizes[k] |= 1 << 32
    return _btree(file, plan, addresses, sizes)


def _lzf_chunks(mut p: _Deflate, begin: Int, end: Int):
    """Chunks [begin, end) gathered as `_deflate_worker` gathers them and written in the LZF code (formats/lzf.mojo); a chunk
    the code does not make smaller is stored as it is, as h5py's filter leaves it (`_chunked` marks it by its size)."""
    if begin >= end:
        return
    var cb = p.chunk_bytes
    var scratch = List[UInt8](length=max(cb, 1), fill=UInt8(0))
    var scratch_at = Int(scratch.unsafe_ptr())
    var places = List[Int32](length=LZF_PLACES, fill=Int32(-1))
    for k in range(begin, end):  # driver-loop: over this worker's chunks
        _gather(p, k, scratch_at)
        var code = List[UInt8](unsafe_uninit_length=max(cb, 1))  # unfilled: cut to what is written below
        var size = lzf_encoded(LzfBytes(scratch.unsafe_ptr()), cb, LzfBytes(code.unsafe_ptr()), cb - 1, places)
        if size == 0:
            p.outputs[k] = scratch.copy()
        else:
            code.resize(size, UInt8(0))
            p.outputs[k] = code^
    _ = len(scratch)  # written through its address above


def _deflate_worker(mut p: _Deflate, begin: Int, end: Int) raises:
    """Chunks [begin, end): each gathered into one scratch chunk (its edge past the dataset zeros, the fill value)
    and deflated by the worker's one stream (zlib's functions resolved once a worker)."""
    if begin >= end:
        return
    var cb = p.chunk_bytes
    var scratch = List[UInt8](length=max(cb, 1), fill=UInt8(0))
    var scratch_at = Int(scratch.unsafe_ptr())
    var slot = MutPointer[ArchiveLibraries, MutUntrackedOrigin](unsafe_from_address=p.zlib)
    ref library = slot[].zlib.value()
    var deflate = library.get_function[Int32]("deflate")
    var reset = library.get_function[Int32]("deflateReset")
    var state = List[UInt64](length=_ZSTREAM_WORDS, fill=0)
    var zp = state.unsafe_ptr()
    var u32 = zp.unsafe_bitcast[UInt32]()
    var version = library.get_function[Int]("zlibVersion")()
    var status = library.get_function[Int32]("deflateInit2_")(zp, Int32(p.level), Int32(8), Int32(15), Int32(8),
                                                               Int32(0), version, Int32(112))
    if status != 0:
        raise Error("zlib initialization failed: " + String(status))
    try:
        var bound = Int(library.get_function[UInt64]("deflateBound")(zp, UInt64(cb))) + 64
        for k in range(begin, end):  # driver-loop: over this worker's chunks
            _gather(p, k, scratch_at)
            _ = reset(zp)
            var out = List[UInt8](unsafe_uninit_length=bound)  # unfilled: deflate writes what is kept (cut below)
            state[0] = UInt64(scratch_at)
            u32[unsafe_offset=2] = UInt32(cb)
            state[3] = UInt64(Int(out.unsafe_ptr()))
            u32[unsafe_offset=8] = UInt32(bound)
            status = deflate(zp, Int32(4))
            if status != 1:
                raise Error("zlib deflate of chunk " + String(k) + " failed (status " + String(status) + ")")
            out.resize(bound - Int(u32[unsafe_offset=8]), UInt8(0))
            p.outputs[k] = out^
    finally:
        _ = library.get_function[Int32]("deflateEnd")(zp)
        _ = state
        _ = scratch.unsafe_ptr()


def _gather(p: _Deflate, k: Int, dst: Int):
    """Chunk k's elements from the C-order source into `dst` (C order over the chunk dims): each run along the last
    axis copied whole, clipped at the dataset's edge, the rest zeros (the reader's `_place`, inverted)."""
    var rank = p.rank
    var item = p.item
    var last = rank - 1
    var o_last = p.origin[k * rank + last]
    var run = min(p.chunk[last], p.dims[last] - o_last)
    var partial = False
    for d in range(rank):  # small-loop(the chunk's axes)
        if p.origin[k * rank + d] + p.chunk[d] > p.dims[d]:
            partial = True
    if partial:
        var z = H5U8P(unsafe_from_address=dst)
        for i in range(p.chunk_bytes):  # an edge chunk's bytes cleared (the fill value) before its rows
            z[unsafe_offset=i] = 0
    var rows = 1
    for d in range(last):  # small-loop(the chunk's leading axes)
        rows *= p.chunk[d]
    for r in range(rows):  # driver-loop: over the chunk's rows (each one copy)
        var rest = r
        var inside = True
        var src_stride = p.dims[last]
        var src_index = o_last
        for d in range(last - 1, -1, -1):  # small-loop(the leading axes)
            var c = rest % p.chunk[d]
            rest //= p.chunk[d]
            var g = p.origin[k * rank + d] + c
            if g >= p.dims[d]:
                inside = False
            src_index += g * src_stride
            src_stride *= p.dims[d]
        if not inside:
            continue
        unsafe_memcpy(dest=H5U8P(unsafe_from_address=dst + r * p.chunk[last] * item),
                      src=H5U8P(unsafe_from_address=p.src + src_index * item), count=run * item)


def _key(mut b: H5WBytes, size: Int, origin: List[Int], at: Int, rank: Int, item: Int):
    """A chunk B-tree key: the chunk's stored bytes and, in the high four bytes of `size`, its filter mask (0: every filter
    applied), its offsets and the element dimension's 0."""
    b.le(size, 8)
    for d in range(rank):  # small-loop(the chunk's axes)
        b.le(origin[at + d], 8)
    b.le(0, 8)
    _ = item


def _btree(mut file: H5WFile, p: _Deflate, addresses: List[Int], sizes: List[Int]) raises -> Int:
    """The version 1 B-tree of chunks (node type 1) over the chunks in grid order: leaves of at most 2K chunks, then
    each level's nodes of at most 2K children, until one root; every node at libhdf5's full node size. A node's keys
    are its children's first chunk's key, then the right bound of its last chunk (each offset + the chunk's extent,
    libhdf5's H5D__btree_new_node rule). The root's address."""
    var rank = p.rank
    var two_k = 2 * H5W_BTREE_K
    var key_bytes = 8 + 8 * (rank + 1)
    var node_bytes = 8 + 2 * H5W_SO + two_k * H5W_SO + (two_k + 1) * key_bytes
    var right = List[Int](capacity=rank)
    var last = (p.count - 1) * rank
    for d in range(rank):  # small-loop(the chunk's axes)
        right.append(p.origin[last + d] + p.chunk[d])
    # level 0: the children are chunks; above, nodes. first[c] is child c's first chunk (its left key)
    var children = addresses.copy()
    var first = List[Int](capacity=p.count)
    for k in range(p.count):  # driver-loop: over the chunks (their indexes)
        first.append(k)
    var level = 0
    while True:  # driver-loop: over the tree's levels (log base 64 of the chunks)
        var nodes = List[Int]()
        var node_first = List[Int]()
        var n = len(children)
        var count = (n + two_k - 1) // two_k  # this level's nodes
        # this level's nodes are put back to back from here (nothing else is put between them): node j at
        # base + j * node_bytes, which names its siblings before they are put (module note, chunk B-tree)
        var base = file.size
        var j = 0
        var start = 0
        while start < n:  # driver-loop: over one level's nodes
            var end = min(n, start + two_k)
            var b = H5WBytes(node_bytes)
            b.text("TREE")
            b.u8(1)
            b.u8(level)
            b.le(end - start, 2)
            b.address(base + (j - 1) * node_bytes if j > 0 else H5W_UNDEF)  # the left sibling
            b.address(base + (j + 1) * node_bytes if j + 1 < count else H5W_UNDEF)  # the right sibling
            for c in range(start, end):  # small-loop(one node's children: at most 64)
                var chunk = first[c]
                _key(b, sizes[chunk] if level == 0 else 0, p.origin, chunk * rank, rank, p.item)
                b.address(children[c])
            # the right bound after the node's last child: the next node's first chunk, or the whole grid's end
            if end < n:
                var nxt = first[end]
                _key(b, 0, p.origin, nxt * rank, rank, p.item)
            else:
                b.le(0, 4)
                b.le(0, 4)
                for d in range(rank):  # small-loop(the chunk's axes)
                    b.le(right[d], 8)
                b.le(p.item, 8)
            b.zeros(node_bytes - b.at())
            var at = file.put(b.take())
            if at != base + j * node_bytes:
                raise Error("RuntimeError: write_h5ad: a chunk B-tree node was placed at " + String(at) + ", not "
                    + String(base + j * node_bytes))
            nodes.append(at)
            node_first.append(first[start])
            start = end
            j += 1
        if len(nodes) == 1:
            return nodes[0]
        children = nodes^
        first = node_first^
        level += 1
