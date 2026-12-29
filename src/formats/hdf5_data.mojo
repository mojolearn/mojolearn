# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""HDF5 DATASET BYTES AND ELEMENT CONVERSIONS (lane hdf5, 2026-12-07; core/hdf5_file.mojo has the module map), from
the HDF5 File Format Specification 3.0 (the data layout message, the version 1 B-tree of chunks, the fixed array
chunk index, the filter pipeline). Python-free, no HDF5 library.

THE BYTES OF A DATASET (h5_read_data), in C order of its dataspace:
  compact      in the layout message, read in place
  contiguous   at the layout's address, read in place (never written: the fill value)
  chunked      the chunks found through the index - the version 1 B-tree (layout versions 1-3; node type 1: each
               key the chunk's stored size, filter mask and offsets), or a version 4 index: single chunk, implicit
               (the chunks back to back in grid order over the maximum dimensions), fixed array ("FAHD" / "FADB",
               paged or not, filtered entries with their own size and mask), extensible array (one unlimited dimension:
               "EAHD", "EAIB", "EASB", "EADB", `_extensible_array_chunks`) or version 2 B-tree (several unlimited
               dimensions: record types 10 and 11, `_btree2_chunks`) - each chunk read, its filters undone in
               reverse order (a filter whose bit is set in the chunk's mask was skipped when it was written; a partial
               edge chunk stored unfiltered when the layout's flag says so) and its rows copied into place, the edge
               chunks clipped. A chunk the index does not name holds the fill value (h5py's default: zeros).
  REFUSED BY NAME: every filter but deflate (1), shuffle (2), fletcher32 (3) and h5py's lzf (32000) (szip, nbit,
  scaleoffset, blosc, lz4, zstd, ... by their registered names), a pipeline of both deflate and lzf, external data files.
THE FILTERS: deflate is zlib's inflate (the zlib wrapper, windowBits 15) of the system zlib the archive reader and
  the medical image files already load (core/native_archive_write.mojo `archive_zlib`: one handle per process);
  shuffle puts byte b of element i back from byte plane b (the trailing bytes that are not a whole element unmoved);
  lzf is formats/lzf.mojo's (`_tracked_worker`: a pipeline with it has a loop of its own, the others' do not test for it);
  fletcher32 is a checksum of four bytes behind the chunk, compared and cut off (`_summed_bytes`).
PARALLEL: the chunks are independent units: they are split across the host's workers (host_parallelize), each worker
  resolving zlib's functions and opening one inflate stream once for all its chunks (inflateReset between them), with
  its own two scratch chunks; a chunk is written where it belongs in the output, so no task count moves a byte. The
  conversions below split their elements the same way.

ELEMENT CONVERSIONS (h5_numbers_into, h5_text_bytes): a numeric element (fixed-point, IEEE half / single / double,
  either byte order; an enumeration as its base integer) into a float32, float64, int8, int16, int32, int64, uint8,
  uint16, uint32 or uint64 word, or (lane w675) copied as itself into its own word (h5_natural: float16 included; one
  memcpy for a contiguous little-endian dataset, else its bytes placed, reversed for big-endian, per element); lane
  w675a: a contiguous little-endian integer of 1, 2 or 4 bytes asked as int32 / int64 is one typed load and cast per
  element, its type chosen once per worker;
  a string element (its bytes without trailing NULs, numpy's 'S' rule: a fixed-length one's own, a variable-length one's
  global heap object; a NUL before the end is refused) into a NUL-ended TEXT value; each at a byte offset in an element
  of a given stride (a compound's member).

CARE: once per dataset: its index walked once, each chunk read and inflated once, its bytes written once into the one
output; a contiguous or compact dataset is not copied at all (a view of the file's bytes). Element loops split across
the host's workers. No state."""
from std.memory import bitcast, unsafe_memcpy
from core.memory_room import memory_room
from std.builtin.sort import sort
from std.collections import Dict
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.native_archive_write import ArchiveLibraries, archive_zlib
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32, FN_I64, FN_U8, FN_U32
from core.member_dtypes import MEMBER_F16, MEMBER_I8, MEMBER_I16, MEMBER_U16, MEMBER_U64, member_dtype_bytes
from core.text_utf8 import text_utf8_values_end  # the text rule: a file's string elements checked where they enter
from formats.hdf5_file import (
    H5File, H5Type, H5_UNDEF, H5U8P, h5_log2, h5_pad8, H5T_FIXED, H5T_FLOAT, H5T_STRING, H5T_COMPOUND, H5T_ENUM, H5T_VLEN,
    h5_class_name,
)
from formats.hdf5_heap import h5_gcol_index, h5_gcol_late, h5_btree2_records
from formats.hdf5_read import (
    H5Object, H5Attr, H5Space, H5S_NULL, H5D_COMPACT, H5D_CONTIGUOUS, H5D_CHUNKED, H5I_BTREE1, H5I_SINGLE,
    H5I_IMPLICIT, H5I_FIXED_ARRAY, H5I_EXT_ARRAY, H5Z_LZF, H5Z_FLETCHER32, h5_filter_name, h5_int_at,
)
from formats.lzf import LzfBytes, LZF_RATIO, lzf_decoded

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]
comptime _I8P = MutPointer[Int8, MutUntrackedOrigin]
comptime _I16P = MutPointer[Int16, MutUntrackedOrigin]
comptime _U16P = MutPointer[UInt16, MutUntrackedOrigin]
comptime _U64P = MutPointer[UInt64, MutUntrackedOrigin]
comptime _ZSTREAM_WORDS = 14  # the z_stream of the public zlib.h LP64 ABI: 112 bytes (core/native_archive_codec.mojo)


struct H5Data(Movable):
    """A dataset's (or an attribute's) elements in C order: `type_index` their datatype, `dims` the dataspace's,
    `count` the elements, `item` their bytes; the bytes are `owned` (an assembled chunked dataset, a fill) or lie in
    the file at absolute byte `at` (`at` -1 when owned)."""
    var type_index: Int
    var dims: List[Int]
    var count: Int
    var item: Int
    var owned: List[UInt8]
    var at: Int

    def __init__(out self, type_index: Int, var dims: List[Int], count: Int, item: Int):
        self.type_index = type_index
        self.dims = dims^
        self.count = count
        self.item = item
        self.owned = List[UInt8]()
        self.at = -1

    def address(self, f: H5File) -> Int:
        """The address of the first element's first byte (valid while `self` and `f` live)."""
        if self.at >= 0:
            return f.at_address() + self.at
        return Int(self.owned.unsafe_ptr())


def h5_attr_data(f: H5File, a: H5Attr) raises -> H5Data:
    """An attribute's value, in place in the file's bytes (its datatype's refusal when that was refused)."""
    if a.type_index < 0:
        raise Error(a.refusal.copy())
    var count = a.space.count()
    var item = f.types[a.type_index].size
    var d = H5Data(a.type_index, a.space.dims.copy(), count, item)
    # audit-dist: count * item checked (the product wrapped past need's test)
    f.need(a.data_at, f.mul(count, item, "attribute '" + a.name + "'s value", a.data_at),
           "attribute '" + a.name + "'s value")
    d.at = a.data_at
    return d^


def h5_read_data(f: H5File, o: H5Object, name: String) raises -> H5Data:
    """The elements of the dataset `o` (module note, THE BYTES OF A DATASET); `name` its path, for refusals."""
    if not o.is_dataset():
        raise Error("TypeError: " + "'" + name + "' in " + f.path + " is not a dataset")
    if o.external_at >= 0:
        raise f.refuse("a dataset stored in external data files ('" + name + "')", "an external data files message",
                       o.external_at)
    var count = o.space.count()
    var item = f.types[o.type_index].size
    var d = H5Data(o.type_index, o.space.dims.copy(), count, item)
    var nbytes = f.mul(count, item, "dataset '" + name + "'", o.addr)  # audit-dist: was an unchecked product
    if count == 0:
        return d^
    if o.layout == H5D_COMPACT:
        f.need(o.data_at, nbytes, "dataset '" + name + "'s compact data")
        d.at = o.data_at
        return d^
    if o.layout == H5D_CONTIGUOUS:
        if o.data_at == H5_UNDEF:
            d.owned = _filled(f, o, count, item)
            return d^
        f.need(o.data_at, nbytes, "dataset '" + name + "'s contiguous data")
        d.at = o.data_at
        return d^
    if o.layout == H5D_CHUNKED:
        d.owned = _chunked(f, o, count, item, name)
        return d^
    raise f.refuse("data layout class " + String(o.layout) + " ('" + name + "')", "a data layout message",
                   o.layout_at)


def _room(f: H5File, nbytes: Int) raises:
    """SAFE INPUT (w462a, 2026-12-17): refused with MemoryError, as h5py's NumPy allocation is, when the system will
    not give `nbytes` (core/memory_room.mojo, once per dataset; the List allocation that follows aborts the process
    on failure). A dataset with no stored data (storage not allocated, or chunks missing) is filled from its
    dataspace alone, which the file's bytes do not bound: the HDF5 meaning, so no quota, but a tiny file naming an
    impossible size gets an error, not an abort."""
    if not memory_room(nbytes):
        raise Error("MemoryError: " + f.path + ": unable to allocate " + String(nbytes) + " bytes for a dataset")


def _filled(f: H5File, o: H5Object, count: Int, item: Int) raises -> List[UInt8]:
    """`count` elements of the fill value (zeros when none is defined), written in parallel."""
    _room(f, count * item)
    var nonzero = False
    if o.fill_at >= 0 and o.fill_size == item and item > 0:
        for k in range(item):  # small-loop(the fill value's bytes)
            if f.data[o.fill_at + k] != 0:
                nonzero = True
    if not nonzero:
        return List[UInt8](length=max(count * item, 1), fill=UInt8(0))
    var out = List[UInt8](unsafe_uninit_length=max(count * item, 1))  # unfilled: the pass writes every element
    var src = f.at_address() + o.fill_at
    var dst = Int(out.unsafe_ptr())
    var tasks = host_predict_task_count_work(count, count * item)
    var chunk = host_predict_chunk(count, tasks)

    def task(worker: Int) {imm chunk, imm count, imm item, imm src, imm dst}:
        var begin = worker * chunk
        var end = min(begin + chunk, count)
        for i in range(begin, end):
            unsafe_memcpy(dest=H5U8P(unsafe_from_address=dst + i * item), src=H5U8P(unsafe_from_address=src),
                          count=item)

    host_parallelize(task, tasks)
    _ = f.data.unsafe_ptr()
    return out^


# ---- chunked datasets


struct _Chunks(Movable):
    """The plan of one chunked read: the dataset's dims and chunk dims, every chunk the index names (its offsets
    `origin[k * rank + d]`, file address, stored bytes and filter mask), the filters, and the output."""
    var rank: Int
    var item: Int
    var dims: List[Int]
    var chunk: List[Int]
    var chunk_bytes: Int
    var limit: Int  # the most bytes a chunk has between two filters: a chunk and the checksums behind it
    var summed: Bool  # the pipeline has a checksum filter
    var origin: List[Int]
    var address: List[Int]
    var stored: List[Int]
    var mask: List[Int]
    var filter_ids: List[Int]
    var filter_value: List[Int]
    var edge_raw: Bool
    var file_at: Int
    var file_len: Int
    var dst: Int
    var zlib: Int
    var lzf: Bool
    var errors: List[String]

    def __init__(out self, rank: Int, item: Int, var dims: List[Int], var chunk: List[Int]):
        self.rank = rank
        self.item = item
        self.dims = dims^
        self.chunk = chunk^
        var b = item
        for d in range(rank):  # small-loop(the chunk's axes)
            b *= self.chunk[d]
        self.chunk_bytes = b
        self.limit = b
        self.summed = False
        self.origin = List[Int]()
        self.address = List[Int]()
        self.stored = List[Int]()
        self.mask = List[Int]()
        self.filter_ids = List[Int]()
        self.filter_value = List[Int]()
        self.edge_raw = False
        self.file_at = 0
        self.file_len = 0
        self.dst = 0
        self.zlib = 0
        self.lzf = False
        self.errors = List[String]()

    def add(mut self, origin: List[Int], address: Int, stored: Int, mask: Int):
        for d in range(self.rank):  # small-loop(the chunk's axes)
            self.origin.append(origin[d])
        self.address.append(address)
        self.stored.append(stored)
        self.mask.append(mask)

    def count(self) -> Int:
        return len(self.address)

    def grid(self, extents: List[Int]) -> List[Int]:
        """The chunks along each axis over `extents` (ceil(extent / chunk))."""
        var g = List[Int]()
        for d in range(self.rank):  # small-loop(the chunk's axes)
            g.append((extents[d] + self.chunk[d] - 1) // self.chunk[d] if self.chunk[d] > 0 else 0)
        return g^

    def partial(self, k: Int) -> Bool:
        """Chunk k runs past the dataset's edge on some axis."""
        for d in range(self.rank):  # small-loop(the chunk's axes)
            if self.origin[k * self.rank + d] + self.chunk[d] > self.dims[d]:
                return True
        return False


def _chunked(f: H5File, o: H5Object, count: Int, item: Int, name: String) raises -> List[UInt8]:
    var rank = len(o.space.dims)
    if len(o.chunk) != rank or rank < 1:  # (a scalar is one element, never a grid of chunks)
        raise f.bad("a chunked layout of " + String(len(o.chunk)) + " axes for a dataspace of " + String(rank),
                    o.layout_at)
    var chunk_bytes = item
    for d in range(rank):  # small-loop(the chunk's axes)
        if o.chunk[d] < 1:
            raise f.bad("a chunk dimension below 1", o.layout_at)
        chunk_bytes = f.mul(chunk_bytes, o.chunk[d], "a chunk", o.layout_at)
    # audit-dist: HDF5's own bound on a chunk (H5O_LAYOUT_... 2**32 - 1 bytes); zlib's 32-bit counts and the two scratch
    # chunks a worker holds rely on it (a chunk of unchecked dims wrapped the product and the scratch size)
    if chunk_bytes > 0xFFFFFFFF:
        raise f.bad("a chunk of " + String(chunk_bytes) + " bytes (HDF5 chunks hold under 4 GiB)", o.layout_at)
    var plan = _Chunks(rank, item, o.space.dims.copy(), o.chunk.copy())
    for k in range(len(o.filter_ids)):  # small-loop(the pipeline's filters)
        var fid = o.filter_ids[k]
        if fid == H5Z_LZF:
            plan.lzf = True
        elif fid == H5Z_FLETCHER32:
            plan.summed = True
            plan.limit += 4
        elif fid != 1 and fid != 2:
            raise f.refuse("the " + h5_filter_name(fid) + " filter ('" + name + "')", "a filter pipeline message",
                           o.filters_at)
        plan.filter_ids.append(fid)
        plan.filter_value.append(o.filter_value[k])
    if plan.limit > 0xFFFFFFFF:  # (zlib's count of the room it is given is a 32-bit word)
        raise f.bad("a chunk of " + String(plan.limit) + " bytes with its checksums (HDF5 chunks hold under 4 GiB)", o.layout_at)
    plan.edge_raw = (o.chunk_flags & 1) != 0
    if o.index == H5I_BTREE1:
        _btree1_chunks(f, o, plan)
    elif o.index == H5I_SINGLE:
        if o.data_at != H5_UNDEF:
            var zero = List[Int](length=rank, fill=0)
            plan.add(zero, o.data_at, o.single_size if len(plan.filter_ids) > 0 else plan.chunk_bytes, o.single_mask)
    elif o.index == H5I_IMPLICIT:
        _implicit_chunks(f, o, plan)
    elif o.index == H5I_FIXED_ARRAY:
        _fixed_array_chunks(f, o, plan)
    elif o.index == H5I_EXT_ARRAY:
        _extensible_array_chunks(f, o, plan)
    else:
        _btree2_chunks(f, o, plan)
    # the output: pre-filled with the fill value only when the index leaves a chunk out
    var grid = plan.grid(plan.dims)
    var total = 1
    for d in range(rank):  # small-loop(the chunk grid's axes)
        total *= grid[d]
    # audit-dist: every chunk the index names stands inside the grid once (an index naming one chunk twice left
    # another cell unwritten in an unfilled output); one sort of the named cells, once per dataset
    var covered = _grid_once(f, plan, grid, o.layout_at)
    # SAFE INPUT (w462a, 2026-12-17): before the output is sized, every named chunk's stored bytes can hold its chunk:
    # whole when the pipeline has no deflate (moved here from _chunk_source, where the decode checked it after the
    # allocation), else at deflate's largest ratio (1032 output bytes a byte, plus the stream's framing: the bound of
    # core/native_archive_codec.mojo). A header naming 4 GiB chunks over a few stored bytes is refused here. One
    # compare a chunk, once per dataset, in chunk order (the decode's first refusal in chunk order is kept).
    var deflated = False
    for k in range(len(plan.filter_ids)):  # small-loop(the pipeline's filters)
        if plan.filter_ids[k] == 1:
            deflated = True
    var least = (plan.chunk_bytes - 1024 + 1031) // 1032 if deflated else plan.chunk_bytes
    if plan.lzf:
        if deflated:
            raise f.refuse("a pipeline of both the deflate and the lzf filter ('" + name + "')", "a filter pipeline message",
                           o.filters_at)
        least = (plan.chunk_bytes + LZF_RATIO - 1) // LZF_RATIO
    for k in range(plan.count()):  # driver-loop: over the named chunks, one compare each
        if plan.stored[k] < least:
            raise Error("ValueError: " + f.path + ": dataset '" + name + "': chunk " + String(k) + " holds "
                + String(plan.stored[k]) + " bytes; a chunk is " + String(plan.chunk_bytes))
    # a scratch chunk a worker (the second is written by a pipeline of two filters alone): a dataset of a few elements may
    # state chunks of 4 GiB
    if len(plan.filter_ids) > 0 and plan.count() > 0:
        _room(f, plan.limit * host_predict_task_count_work(plan.count(), plan.count() * plan.chunk_bytes))
    var out = List[UInt8]()
    if covered < total:
        out = _filled(f, o, count, item)
    else:
        _room(f, count * item)
        out = List[UInt8](unsafe_uninit_length=max(count * item, 1))  # unfilled: every byte is a chunk's
    plan.file_at = f.at_address()
    plan.file_len = len(f.data)
    plan.dst = Int(out.unsafe_ptr())
    if len(plan.filter_ids) > 0:
        for k in range(len(plan.filter_ids)):  # small-loop(the pipeline's filters)
            if plan.filter_ids[k] == 1:
                plan.zlib = archive_zlib()
    _decode_chunks(plan)
    _ = f.data.unsafe_ptr()
    _ = out.unsafe_ptr()
    for k in range(len(plan.errors)):  # small-loop(the workers, the first refusal in chunk order)
        if plan.errors[k].byte_length() > 0:
            raise Error("ValueError: " + f.path + ": dataset '" + name + "': " + plan.errors[k])
    return out^


def _grid_once(f: H5File, plan: _Chunks, grid: List[Int], at: Int) raises -> Int:
    """audit-dist (2026-12-07): every named chunk's offsets on the chunk grid (non-negative multiples of the chunk
    dims; a chunk wholly past the dataset's edge, left by a shrinking resize, is skipped as `_place` skips it) and no
    cell named twice; returns the cells inside the dataset the index covers (the caller fills the output first when
    they are fewer than the grid's). One sort of the named cells, once per dataset."""
    var n = plan.count()
    var rank = plan.rank
    var cells = List[Int](capacity=max(n, 1))
    for k in range(n):  # driver-loop: over the named chunks (once per dataset)
        var lin = 0
        var inside = True
        for d in range(rank):  # small-loop(the chunk's axes)
            var o = plan.origin[k * rank + d]
            if o < 0 or o % plan.chunk[d] != 0:
                raise f.bad("a chunk at offset " + String(o) + " on axis " + String(d) + " (chunks of "
                    + String(plan.chunk[d]) + ")", at)
            if o >= plan.dims[d]:
                inside = False
            lin = lin * grid[d] + o // plan.chunk[d]
        if inside:
            cells.append(lin)
    var m = len(cells)

    def ascending(a: Int, b: Int) {imm m} -> Bool:
        _ = m
        return a < b

    sort(Span(unsafe_ptr=cells.unsafe_ptr(), length=m), ascending)
    for k in range(1, m):  # driver-loop: over the sorted cells (adjacent duplicates)
        if cells[k] == cells[k - 1]:
            raise f.bad("a chunk index that names one chunk twice", at)
    return m


def _btree1_chunks(f: H5File, o: H5Object, mut plan: _Chunks) raises:
    """Every chunk of the version 1 B-tree of chunks (node type 1) at the layout's address."""
    if o.data_at == H5_UNDEF:
        return
    var rank = plan.rank
    var key = 8 + 8 * (rank + 1)
    # audit-dist: a child one level below its parent, no node met twice (a node pointing back up looped forever)
    var seen = Dict[Int, Bool]()
    var stack: List[Int] = [o.data_at]
    var levels: List[Int] = [-1]
    var origin = List[Int](length=rank, fill=0)
    while len(stack) > 0:  # driver-loop: over the chunk B-tree's nodes
        var node = stack.pop()
        var want = levels.pop()
        if node in seen:
            raise f.bad("a chunk B-tree node reached twice (a cycle)", node)
        seen[node] = True
        f.need(node, 8 + 2 * f.so, "a chunk B-tree node")
        f.expect(node, "TREE", "a chunk B-tree node")
        if f.u8(node + 4) != 1:
            raise f.bad("a chunk B-tree node of another tree type", node)
        var level = f.u8(node + 5)
        if want >= 0 and level != want:
            raise f.bad("a chunk B-tree node at level " + String(level) + " under a node of level "
                + String(want + 1), node)
        var used = f.le(node + 6, 2)
        var entries = node + 8 + 2 * f.so
        f.need(entries, used * (key + f.so) + key, "a chunk B-tree node's entries")
        for i in range(used):  # small-loop(one node's children)
            var k_at = entries + i * (key + f.so)
            var child = f.address(k_at + key)
            if level > 0:
                stack.append(child)
                levels.append(level - 1)
                continue
            for d in range(rank):  # small-loop(the chunk's offsets)
                origin[d] = f.le(k_at + 8 + 8 * d, 8)
            plan.add(origin, child, f.le(k_at, 4), f.le(k_at + 4, 4))


def _implicit_chunks(f: H5File, o: H5Object, mut plan: _Chunks) raises:
    """The implicit index: every chunk back to back from the layout's address, in C order of the chunk grid over the
    maximum dimensions (no filters: the format allows none here)."""
    if o.data_at == H5_UNDEF:
        return
    var rank = plan.rank
    var extents = List[Int]()
    for d in range(rank):  # small-loop(the dataspace's axes)
        var m = o.space.maxdims[d] if d < len(o.space.maxdims) else plan.dims[d]
        extents.append(m if m >= 0 else plan.dims[d])
    var grid = plan.grid(extents)
    var real = plan.grid(plan.dims)
    var total = 1
    for d in range(rank):  # small-loop(the grid's axes)
        total = f.mul(total, grid[d], "an implicit chunk index", o.layout_at)
    # audit-dist: the implicit index's chunks are all allocated, back to back: they must lie in the file (a maximum
    # dimension from the file sized a loop of 2**40 chunks and addresses past the end)
    f.need(o.data_at, f.mul(total, plan.chunk_bytes, "an implicit chunk index", o.layout_at), "the implicit chunks")
    var origin = List[Int](length=rank, fill=0)
    for linear in range(total):  # driver-loop: over the chunk grid (addresses only; the bytes are read in parallel)
        var rest = linear
        var inside = True
        for d in range(rank - 1, -1, -1):  # small-loop(the grid's axes)
            var c = rest % grid[d]
            rest //= grid[d]
            origin[d] = c * plan.chunk[d]
            if c >= real[d]:
                inside = False
        if inside:
            plan.add(origin, o.data_at + linear * plan.chunk_bytes, plan.chunk_bytes, 0)


def _fixed_array_chunks(f: H5File, o: H5Object, mut plan: _Chunks) raises:
    """The fixed array index ("FAHD" header, "FADB" data block, paged when it holds more than 2**page_bits entries;
    a page's bit in the block's page bitmap, most significant bit first, says whether it was written)."""
    var header = o.data_at
    if header == H5_UNDEF:
        return
    f.need(header, 8 + f.sl + f.so, "a fixed array header")
    f.expect(header, "FAHD", "a fixed array header")
    if f.u8(header + 4) != 0:
        raise f.refuse("fixed array version " + String(f.u8(header + 4)), "a fixed array header", header + 4)
    # audit-dist: the header's checksum (signature .. data block address; the sum after it)
    f.verify_sum(header, 8 + f.sl + f.so, "a fixed array header")
    var client = f.u8(header + 5)
    var entry = f.u8(header + 6)
    var page_bits = f.u8(header + 7)
    var n = f.length(header + 8)
    var block = f.address(header + 8 + f.sl)
    if block == H5_UNDEF:
        return
    # audit-dist: the entry's form (client 0: an address; client 1: an address, a chunk size of 1 .. 8 bytes and a
    # 4-byte filter mask) and the page size checked before they size a read
    if client == 0:
        if entry != f.so:
            raise f.bad("a fixed array of " + String(entry) + "-byte chunk addresses", header + 6)
    elif client == 1:
        if entry < f.so + 5 or entry > f.so + 12:
            raise f.bad("a fixed array of " + String(entry) + "-byte filtered chunk entries", header + 6)
    else:
        raise f.bad("a fixed array of client " + String(client), header + 5)
    if page_bits > 32:
        raise f.bad("a fixed array of 2**" + String(page_bits) + "-entry pages", header + 7)
    f.need(block, 6 + f.so, "a fixed array data block")
    f.expect(block, "FADB", "a fixed array data block")
    var per_page = 1 << page_bits
    var paged = n > per_page
    var pages = (n + per_page - 1) // per_page
    var bitmap = block + 6 + f.so
    var elements = bitmap
    var rank = plan.rank
    var extents = List[Int]()
    for d in range(rank):  # small-loop(the dataspace's axes)
        var m = o.space.maxdims[d] if d < len(o.space.maxdims) else plan.dims[d]
        extents.append(m if m >= 0 else plan.dims[d])
    var grid = plan.grid(extents)
    var real = plan.grid(plan.dims)
    var cells = 1
    for d in range(rank):  # small-loop(the grid's axes)
        cells = f.mul(cells, grid[d], "a fixed array chunk index", o.layout_at)
    # audit-dist: one entry per chunk of the grid over the maximum dimensions (libhdf5 sizes the array so): a larger
    # count from the file sized a loop and reads past the block
    if n > cells:
        raise f.bad("a fixed array of " + String(n) + " entries for a grid of " + String(cells) + " chunks", header + 8)
    if paged:
        # the data block: prefix, the page bitmap, its checksum; the pages follow it, each its entries and a checksum
        f.verify_sum(block, 6 + f.so + (pages + 7) // 8, "a fixed array data block")
        elements = bitmap + (pages + 7) // 8 + 4
    else:
        f.verify_sum(block, 6 + f.so + n * entry, "a fixed array data block")
    var checked_page = -1
    var origin = List[Int](length=rank, fill=0)
    var size_bytes = entry - f.so - 4
    for i in range(n):  # driver-loop: over the index's entries (addresses only; the bytes are read in parallel)
        var at = elements + i * entry
        if paged:
            var page = i // per_page
            if (f.u8(bitmap + page // 8) & (0x80 >> (page % 8))) == 0:
                continue
            var page_at = elements + page * (per_page * entry + 4)
            at = page_at + (i % per_page) * entry
            if page != checked_page:
                # each written page's checksum once (its entries: a whole page, or the rest on the last)
                f.verify_sum(page_at, min(per_page, n - page * per_page) * entry, "a fixed array data block page")
                checked_page = page
        f.need(at, entry, "a fixed array entry")
        var address = f.address(at)
        if address == H5_UNDEF:
            continue
        var rest = i
        var inside = True
        for d in range(rank - 1, -1, -1):  # small-loop(the grid's axes)
            var c = rest % grid[d]
            rest //= grid[d]
            origin[d] = c * plan.chunk[d]
            if c >= real[d]:
                inside = False
        if not inside:
            continue
        if client == 1:
            plan.add(origin, address, f.le(at + f.so, size_bytes), f.le(at + f.so + size_bytes, 4))
        else:
            plan.add(origin, address, plan.chunk_bytes, 0)


struct _ExtArray(Movable):
    """What the entries of an extensible array's blocks are read by: an entry's `entry` bytes (its address; with `size_bytes`
    > 0, the chunk's stored size in so many and its filter mask in 4), the chunk grids over the maximum dimensions and over
    the dataset, the unlimited axis, and the structures met (each has one place in the array)."""
    var entry: Int
    var size_bytes: Int
    var grid: List[Int]
    var real: List[Int]
    var axis: Int
    var origin: List[Int]
    var seen: Dict[Int, Bool]

    def __init__(out self, entry: Int, size_bytes: Int, var grid: List[Int], var real: List[Int], axis: Int):
        self.entry = entry
        self.size_bytes = size_bytes
        self.origin = List[Int](length=len(grid), fill=0)
        self.grid = grid^
        self.real = real^
        self.axis = axis
        self.seen = Dict[Int, Bool]()

    def once(mut self, f: H5File, block: Int) raises:
        """Refuse a block two pointers name: the walk is over the file's bytes, once each."""
        if block in self.seen:
            raise f.bad("an extensible array block reached twice", block)
        self.seen[block] = True

    def take(mut self, f: H5File, mut plan: _Chunks, base: Int, first: Int, count: Int) raises:
        """Entries `first` ..< `first + count` of the array, which lie at byte `base` (the caller held them to the file): an
        entry's number is its chunk's place in the C order of the grid with the unlimited axis moved to the front."""
        for i in range(count):  # driver-loop: over a block's entries (addresses only; the bytes are read in parallel)
            var at = base + i * self.entry
            var address = f.address(at)
            if address == H5_UNDEF:
                continue
            var rest = first + i
            var inside = True
            for d in range(plan.rank - 1, -1, -1):  # small-loop(the grid's axes)
                if d == self.axis:
                    continue
                var c = rest % self.grid[d]
                rest //= self.grid[d]
                self.origin[d] = c * plan.chunk[d]
                if c >= self.real[d]:
                    inside = False
            if not inside or rest >= self.real[self.axis]:
                continue
            self.origin[self.axis] = rest * plan.chunk[self.axis]
            if self.size_bytes > 0:
                plan.add(self.origin, address, f.le(at + f.so, self.size_bytes), f.le(at + f.so + self.size_bytes, 4))
            else:
                plan.add(self.origin, address, plan.chunk_bytes, 0)


def _extensible_array_chunks(f: H5File, o: H5Object, mut plan: _Chunks) raises:
    """The extensible array index (HDF5 File Format Specification, "Extensible Array Index"), for a dataset with one
    unlimited dimension. The header ("EAHD") names an index block ("EAIB"), which holds the first entries, then the addresses
    of data blocks ("EADB"), then those of super blocks ("EASB"), each of which holds the addresses of further data blocks.
    The data blocks come in groups: group u has 2^(u // 2) blocks of 2^((u + 1) // 2) times the least block's entries, and the
    first 2 log2(P) groups are named by the index block itself, P the least pointers of a super block. A data block of more
    entries than a page is written page by page, its super block's bits saying which."""
    var header = o.data_at
    if header == H5_UNDEF:
        return
    var body = 12 + 6 * f.sl + f.so
    f.need(header, body, "an extensible array header")
    f.expect(header, "EAHD", "an extensible array header")
    if f.u8(header + 4) != 0:
        raise f.refuse("extensible array version " + String(f.u8(header + 4)), "an extensible array header", header + 4)
    f.verify_sum(header, body, "an extensible array header")
    var client = f.u8(header + 5)
    var entry = f.u8(header + 6)
    var bits = f.u8(header + 7)
    var held = f.u8(header + 8)
    var least = f.u8(header + 9)
    var pointers = f.u8(header + 10)
    var page_bits = f.u8(header + 11)
    var block = f.address(header + 12 + 6 * f.sl)
    if block == H5_UNDEF:
        return
    # the fields that size a read or a shift, before they do
    if client > 1 or (client == 0 and entry != f.so) or (client == 1 and (entry < f.so + 5 or entry > f.so + 12)):
        raise f.bad("an extensible array of client " + String(client) + " and " + String(entry) + "-byte entries", header + 5)
    if least < 1 or least & (least - 1) != 0 or pointers < 1 or pointers & (pointers - 1) != 0:
        raise f.bad("an extensible array whose least data block or super block is no power of two", header + 9)
    var groups = 1 + bits - h5_log2(least)
    var direct = 2 * h5_log2(pointers)
    if bits > 60 or groups < direct or page_bits > 32:
        raise f.bad("an extensible array of 2**" + String(bits) + " entries, " + String(direct) + " groups of blocks in its "
            + "index block and pages of 2**" + String(page_bits), header + 7)
    var axis = -1
    var unlimited = 0
    var extents = List[Int]()
    for d in range(plan.rank):  # small-loop(the dataspace's axes)
        var m = o.space.maxdims[d] if d < len(o.space.maxdims) else plan.dims[d]
        if m < 0:
            axis = d
            unlimited += 1
        extents.append(m if m >= 0 else plan.dims[d])
    if unlimited != 1:
        raise f.bad("an extensible array index of a dataset with " + String(unlimited) + " unlimited dimensions", o.layout_at)
    var grid = plan.grid(extents)
    var cells = 1
    for d in range(plan.rank):  # small-loop(the grid's axes)
        if d != axis and grid[d] < 1:
            raise f.bad("a maximum dimension of 0", o.layout_at)
        cells = f.mul(cells, grid[d], "an extensible array chunk index", o.layout_at)
    var array = _ExtArray(entry, entry - f.so - 4 if client == 1 else 0, grid^, plan.grid(plan.dims), axis)
    var prefix = 6 + f.so  # a block's signature, version, client and header address
    var placed = prefix + (bits + 7) // 8  # and, for a data or super block, its first entry's number
    f.need(block, prefix, "an extensible array index block")
    f.expect(block, "EAIB", "an extensible array index block")
    f.verify_sum(block, prefix + held * entry + (2 * (pointers - 1) + groups - direct) * f.so, "an extensible array index block")
    array.take(f, plan, block + prefix, 0, held)
    var word = block + prefix + held * entry
    var first = held
    for u in range(groups):  # small-loop(the groups of data blocks: at most 61)
        var blocks = 1 << (u // 2)
        var each = (1 << ((u + 1) // 2)) * least
        if u < direct:
            for _ in range(blocks):  # small-loop(at most 128 pointers a group, all in the index block)
                var data = f.address(word)
                word += f.so
                if data != H5_UNDEF:
                    _ext_data_block(f, plan, array, data, placed, first, each, page_bits, -1, 0)
                first += each
            continue
        var upper = f.address(word)
        word += f.so
        if upper == H5_UNDEF:
            first += blocks * each
            continue
        array.once(f, upper)
        f.need(upper, placed, "an extensible array super block")
        f.expect(upper, "EASB", "an extensible array super block")
        var pages = each >> page_bits if each > 1 << page_bits else 0
        var marks = upper + placed
        var names = marks + blocks * ((pages + 7) // 8)
        f.verify_sum(upper, names - upper + blocks * f.so, "an extensible array super block")
        for b in range(blocks):  # driver-loop: over a super block's pointers, all in its bytes
            var data = f.address(names + b * f.so)
            if data != H5_UNDEF:
                _ext_data_block(f, plan, array, data, placed, first, each, page_bits, marks, b * pages)
            first += each


def _ext_data_block(f: H5File, mut plan: _Chunks, mut array: _ExtArray, data: Int, placed: Int, first: Int, each: Int, page_bits: Int,
                    marks: Int, mark: Int) raises:
    """One data block of an extensible array: the `each` entries from number `first` on, behind `placed` bytes of prefix; in
    pages where they are more than a page's, page p written where bit `mark + p` from byte `marks` on (the high bit of a byte
    first) is set."""
    array.once(f, data)
    f.need(data, placed, "an extensible array data block")
    f.expect(data, "EADB", "an extensible array data block")
    var page = 1 << page_bits
    if each <= page:
        f.verify_sum(data, placed + f.mul(each, array.entry, "an extensible array data block", data),
                     "an extensible array data block")
        array.take(f, plan, data + placed, first, each)
        return
    if marks < 0:
        raise f.bad("a paged data block in an extensible array's index block, which has no page bits", data)
    f.verify_sum(data, placed, "an extensible array data block")
    var span = page * array.entry + 4
    var pages = each >> page_bits
    f.need(data + placed + 4, f.mul(pages, span, "an extensible array data block", data), "an extensible array data block's pages")
    for p in range(pages):  # driver-loop: over the block's pages, all in the file
        var bit = mark + p
        if f.u8(marks + (bit >> 3)) & (0x80 >> (bit & 7)) == 0:
            continue
        var at = data + placed + 4 + p * span
        f.verify_sum(at, page * array.entry, "an extensible array data block page")
        array.take(f, plan, at, first + p * page, page)


def _btree2_chunks(f: H5File, o: H5Object, mut plan: _Chunks) raises:
    """The version 2 B-tree index, for a dataset with more than one unlimited dimension: a record a chunk (formats/
    hdf5_heap.mojo `h5_btree2_records`, which holds every record to the file), of type 10 its address and its place in the
    chunk grid, 8 bytes an axis; of type 11, for a filtered dataset, its address, stored size, filter mask and place."""
    if o.data_at == H5_UNDEF:
        return
    var records = h5_btree2_records(f, o.data_at)
    var kind = f.u8(o.data_at + 5)
    var size = f.le(o.data_at + 10, 2)
    var size_bytes = size - f.so - 4 - 8 * plan.rank if kind == 11 else 0
    if (kind != 10 and kind != 11) or (kind == 10 and size != f.so + 8 * plan.rank) or (kind == 11 and (
            size_bytes < 1 or size_bytes > 8)):
        raise f.bad("a chunk index B-tree of type " + String(kind) + " and " + String(size) + "-byte records", o.data_at)
    var real = plan.grid(plan.dims)
    var origin = List[Int](length=plan.rank, fill=0)
    for k in range(len(records)):  # driver-loop: over the index's records (addresses only; the bytes are read in parallel)
        var at = records[k]
        var place = at + size - 8 * plan.rank
        var inside = True
        for d in range(plan.rank):  # small-loop(the grid's axes)
            var c = f.le(place + 8 * d, 8)
            if c < 0:
                raise f.bad("a chunk at a place of 2**63 or more", at)
            if c >= real[d]:
                inside = False
                break
            origin[d] = c * plan.chunk[d]
        if not inside:
            continue
        if kind == 11:
            plan.add(origin, f.address(at), f.le(at + f.so, size_bytes), f.le(at + f.so + size_bytes, 4))
        else:
            plan.add(origin, f.address(at), plan.chunk_bytes, 0)


def _decode_chunks(mut plan: _Chunks):
    """Every chunk of `plan` undone and written into place, split across the host's workers (module note,
    PARALLEL); a worker's first refusal is kept in plan.errors."""
    var n = plan.count()
    if n == 0:
        return
    var tasks = host_predict_task_count_work(n, n * plan.chunk_bytes)
    var per = host_predict_chunk(n, tasks)
    plan.errors = List[String](length=max(tasks, 1), fill=String(""))
    var plan_at = Int(Pointer(to=plan))

    def task(worker: Int) {imm plan_at, imm per}:
        ref p = MutPointer[_Chunks, MutUntrackedOrigin](unsafe_from_address=plan_at)[]
        var begin = worker * per
        var end = min(begin + per, p.count())
        try:
            if p.lzf or (p.summed and p.zlib == 0):
                _tracked_worker(p, begin, end)
            else:
                _chunk_worker(p, begin, end)
        except error:
            p.errors[worker] = String(error)

    host_parallelize(task, tasks)
    _ = plan.address.unsafe_ptr()


def _chunk_worker(p: _Chunks, begin: Int, end: Int) raises:
    """Chunks [begin, end) of one worker: one inflate stream for them all, two scratch chunks."""
    if begin >= end:
        return
    var cb = p.chunk_bytes
    var limit = p.limit
    var scratch_a = List[UInt8](unsafe_uninit_length=max(limit, 1))
    var scratch_b = List[UInt8](unsafe_uninit_length=max(limit, 1))
    var a_at = Int(scratch_a.unsafe_ptr())
    var b_at = Int(scratch_b.unsafe_ptr())
    var nf = len(p.filter_ids)
    if p.zlib == 0:
        # no deflate in the pipeline: shuffle (or nothing) undone per chunk
        for k in range(begin, end):  # driver-loop: over this worker's chunks
            var at = _chunk_source(p, k)
            # audit-dist: shuffle keeps a chunk's size; fewer stored bytes were read past the chunk (checked once per
            # dataset before the output is sized: _chunked, every chunk's stored bytes at least a chunk without deflate)
            var skip_all = p.edge_raw and p.partial(k)
            for j in range(nf - 1, -1, -1):  # small-loop(the pipeline's filters, undone in reverse order)
                if skip_all or ((p.mask[k] >> j) & 1) == 1:
                    continue
                var target = a_at if at != a_at else b_at
                _unshuffle(at, target, cb, p.filter_value[j])
                at = target
            _place(p, k, at)
        _ = len(scratch_a)
        _ = len(scratch_b)
        return
    # zlib's functions resolved ONCE per worker, one stream for all its chunks (inflateReset between them)
    var slot = MutPointer[ArchiveLibraries, MutUntrackedOrigin](unsafe_from_address=p.zlib)
    ref library = slot[].zlib.value()
    var inflate = library.get_function[Int32]("inflate")
    var reset = library.get_function[Int32]("inflateReset")
    var state = List[UInt64](length=_ZSTREAM_WORDS, fill=0)
    var zp = state.unsafe_ptr()
    var u32 = zp.unsafe_bitcast[UInt32]()
    var version = library.get_function[Int]("zlibVersion")()
    var status = library.get_function[Int32]("inflateInit2_")(zp, Int32(15), version, Int32(112))
    if status != 0:
        raise Error("zlib initialization failed: " + String(status))
    try:
        for k in range(begin, end):  # driver-loop: over this worker's chunks
            var at = _chunk_source(p, k)
            var bytes = p.stored[k]
            var skip_all = p.edge_raw and p.partial(k)
            for j in range(nf - 1, -1, -1):  # small-loop(the pipeline's filters, undone in reverse order)
                if skip_all or ((p.mask[k] >> j) & 1) == 1:
                    continue
                var target = a_at if at != a_at else b_at
                if p.filter_ids[j] == 1:
                    _ = reset(zp)
                    state[0] = UInt64(at)
                    u32[unsafe_offset=2] = UInt32(bytes)
                    state[3] = UInt64(target)
                    u32[unsafe_offset=8] = UInt32(limit)
                    status = inflate(zp, Int32(4))
                    var produced = limit - Int(u32[unsafe_offset=8])
                    if status != 1:
                        raise Error("chunk " + String(k) + " holds a corrupt deflate stream (zlib status "
                            + String(status) + ")")
                    if produced < cb:  # (never more than `limit`, the room given)
                        raise Error("chunk " + String(k) + " inflates to " + String(produced) + " bytes; a chunk is "
                            + String(cb))
                    bytes = produced
                elif p.filter_ids[j] == H5Z_FLETCHER32:
                    bytes = _summed_bytes(at, bytes, k)  # (compared where it lies: nothing moves)
                    continue
                else:
                    # audit-dist: the shuffle undone into a chunk-sized scratch: `bytes` (the stored size when the
                    # deflate was skipped by the mask) may not pass it
                    if bytes < cb:
                        raise Error("chunk " + String(k) + " holds " + String(bytes) + " bytes; a chunk is "
                            + String(cb))
                    bytes = min(bytes, limit)
                    _unshuffle(at, target, bytes, p.filter_value[j])
                at = target
            if bytes < cb:
                # audit-dist: every filter skipped by the mask: the stored bytes are the chunk and must hold it (and so
                # must what is left in front of a checksum)
                raise Error("chunk " + String(k) + " holds " + String(bytes) + " bytes; a chunk is " + String(cb))
            _place(p, k, at)
    finally:
        _ = library.get_function[Int32]("inflateEnd")(zp)
        _ = state
        _ = len(scratch_a)
        _ = len(scratch_b)


@always_inline
def _bytes_at(address: Int) -> LzfBytes:
    """The bytes from a memory address on (a stored chunk in the file's bytes, or a worker's scratch chunk)."""
    return LzfBytes(H5U8P(unsafe_from_address=address))


def _fletcher32(words: LzfBytes, count: Int) -> Int:
    """The Fletcher-32 checksum of `count` bytes as HDF5 stores it: two sums mod 65535 over their 16-bit words, high byte
    first (a last odd byte is a high byte), the second sum in the high half; a sum that is a multiple of 65535 and not 0
    is written 65535."""
    var a = UInt64(0)
    var b = UInt64(0)
    var i = 0
    var whole = count - count % 2
    while i < whole:  # (65,536 words a turn: `a` stays under 2^33 and `b` under 2^49, so neither wraps before it is folded)
        var stop = min(whole, i + 131072)
        while i < stop:  # serial by nature: the second sum is of the first one's values
            a += (UInt64(words.load(i)) << UInt64(8)) | UInt64(words.load(i + 1))
            b += a
            i += 2
        a = _folded(a)
        b = _folded(b)
    if whole < count:
        a += UInt64(words.load(whole)) << UInt64(8)
        b += a
    return Int((_folded(b) << UInt64(16)) | _folded(a))


@always_inline
def _folded(sum: UInt64) -> UInt64:
    """`sum` mod 65535, 65535 itself for its other multiples."""
    var v = sum
    while v > UInt64(0xFFFF):  # small-loop(at most four turns)
        v = (v & UInt64(0xFFFF)) + (v >> UInt64(16))
    return v


def _summed_bytes(at: Int, bytes: Int, k: Int) raises -> Int:
    """The fletcher32 filter undone: the checksum in the last four of chunk k's `bytes` bytes at memory address `at`
    compared with that of the others; how many the others are. (HDF5 before 1.6.3 wrote the two bytes of each half the
    other way round on little-endian machines; both are read, as HDF5 does.)"""
    if bytes < 4:
        raise Error("chunk " + String(k) + " holds " + String(bytes) + " bytes, fewer than its checksum's 4")
    var stated = _u32_at(at + bytes - 4)
    var sum = _fletcher32(_bytes_at(at), bytes - 4)
    if stated != sum and stated != (((sum & 0x00FF00FF) << 8) | ((sum >> 8) & 0x00FF00FF)):
        raise Error("chunk " + String(k) + "'s Fletcher-32 checksum is not its bytes'")
    return bytes - 4


def _tracked_worker(p: _Chunks, begin: Int, end: Int) raises:
    """Chunks [begin, end) of one worker for a pipeline without deflate whose filters change a chunk's length: lzf, a checksum,
    shuffle or not. `_chunk_worker`'s loop with formats/lzf.mojo in zlib's place. h5py stores a chunk that lzf does not make
    smaller as it is, the filter's bit set in its mask."""
    if begin >= end:
        return
    var cb = p.chunk_bytes
    var limit = p.limit
    var scratch_a = List[UInt8](unsafe_uninit_length=max(limit, 1))
    var scratch_b = List[UInt8](unsafe_uninit_length=max(limit, 1))
    var a_at = Int(scratch_a.unsafe_ptr())
    var b_at = Int(scratch_b.unsafe_ptr())
    for k in range(begin, end):  # driver-loop: over this worker's chunks
        var at = _chunk_source(p, k)
        var bytes = p.stored[k]
        var skip_all = p.edge_raw and p.partial(k)
        for j in range(len(p.filter_ids) - 1, -1, -1):  # small-loop(the pipeline's filters, undone in reverse order)
            if skip_all or ((p.mask[k] >> j) & 1) == 1:
                continue
            var fid = p.filter_ids[j]
            if fid == H5Z_FLETCHER32:
                bytes = _summed_bytes(at, bytes, k)  # (compared where it lies: nothing moves)
                continue
            var target = a_at if at != a_at else b_at
            if fid == H5Z_LZF:
                bytes = lzf_decoded(_bytes_at(at), bytes, _bytes_at(target), limit)
            if bytes < cb:
                raise Error("chunk " + String(k) + " holds " + String(bytes) + " bytes; a chunk is " + String(cb))
            if fid != H5Z_LZF:
                bytes = min(bytes, limit)
                _unshuffle(at, target, bytes, p.filter_value[j])
            at = target
        if bytes < cb:
            raise Error("chunk " + String(k) + " holds " + String(bytes) + " bytes; a chunk is " + String(cb))
        _place(p, k, at)
    _ = len(scratch_a)  # read and written through their addresses above
    _ = len(scratch_b)


def _chunk_source(p: _Chunks, k: Int) raises -> Int:
    """The memory address of chunk k's stored bytes, refused when they run past the file (an unfiltered chunk must
    hold a whole chunk)."""
    var src = p.address[k]
    var size = p.stored[k]
    # audit-dist: `size > len - src` (was `src + size > len`, which a huge stored size wrapped); a filtered chunk's
    # stored size feeds zlib's 32-bit count
    if src < 0 or size < 0 or src > p.file_len or size > p.file_len - src or size > 0xFFFFFFFF:
        raise Error("chunk " + String(k) + " at byte " + String(src) + " (" + String(size)
            + " bytes) runs past the end of the file")
    # an unfiltered chunk holds a whole chunk: checked once per dataset in _chunked, before the output is sized
    if len(p.filter_ids) > 0 and p.edge_raw and p.partial(k) and size < p.chunk_bytes:
        raise Error("chunk " + String(k) + " holds " + String(size) + " bytes; a chunk is " + String(p.chunk_bytes))
    return p.file_at + src


@always_inline
def _unshuffle(src: Int, dst: Int, nbytes: Int, size: Int):
    """The shuffle filter undone: byte b of element i comes from byte plane b (src[b * n + i]); the bytes after the
    last whole element are copied as they are."""
    var s = H5U8P(unsafe_from_address=src)
    var d = H5U8P(unsafe_from_address=dst)
    if size <= 1 or size > nbytes:  # (no whole element: a size of 4 GiB from the file is not walked)
        unsafe_memcpy(dest=d, src=s, count=nbytes)
        return
    var n = nbytes // size
    for b in range(size):  # small-loop(the element's bytes)
        for i in range(n):
            d[unsafe_offset=i * size + b] = s[unsafe_offset=b * n + i]
    for r in range(n * size, nbytes):  # small-loop(the trailing bytes)
        d[unsafe_offset=r] = s[unsafe_offset=r]


def _place(p: _Chunks, k: Int, src: Int):
    """Chunk k's bytes (at `src`, C order over the chunk dims) written into the output: each run along the last axis
    copied whole, clipped at the dataset's edge."""
    var rank = p.rank
    var item = p.item
    var last = rank - 1
    var o_last = p.origin[k * rank + last]
    var run = min(p.chunk[last], p.dims[last] - o_last)
    if run <= 0:
        return
    var rows = 1
    for d in range(last):  # small-loop(the chunk's leading axes)
        rows *= p.chunk[d]
    for r in range(rows):  # driver-loop: over the chunk's rows (each one copy)
        var rest = r
        var inside = True
        # the row's place: its chunk-local index along each leading axis
        var dst_stride = p.dims[last]
        var dst_index = o_last
        for d in range(last - 1, -1, -1):  # small-loop(the leading axes)
            var c = rest % p.chunk[d]
            rest //= p.chunk[d]
            var g = p.origin[k * rank + d] + c
            if g >= p.dims[d]:
                inside = False
            dst_index += g * dst_stride
            dst_stride *= p.dims[d]
        if not inside:
            continue
        unsafe_memcpy(dest=H5U8P(unsafe_from_address=p.dst + dst_index * item),
                      src=H5U8P(unsafe_from_address=src + r * p.chunk[last] * item), count=run * item)


# ---- element conversions


def h5_natural(f: H5File, type_index: Int) -> Int:
    """A numeric datatype's OWN word (lane w675: the file's own width, as h5py hands numpy the stored dtype; before,
    int8 / int16 / uint16 were widened to int32, uint64 read as int64 and float16 as float32): float16 MEMBER_F16,
    float32 FN_F32, float64 FN_F64, int8 MEMBER_I8, int16 MEMBER_I16, int32 FN_I32, int64 FN_I64, uint8 and h5py's
    bool enumeration FN_U8, uint16 MEMBER_U16, uint32 FN_U32, uint64 MEMBER_U64; an integer of another byte width
    (HDF5 allows any) the smallest of int32 / int64 that holds it (FN_I32 below 4 bytes, FN_I64 below 8); -1 for a
    datatype that is not a number, an integer wider than 8 bytes or a float other than 2, 4 or 8 bytes."""
    ref t = f.types[type_index]
    if t.cls == H5T_FLOAT:
        if t.size == 8:
            return FN_F64
        if t.size == 4:
            return FN_F32
        return MEMBER_F16 if t.size == 2 else -1
    if t.cls == H5T_ENUM:
        if h5_is_bool(f, type_index):
            return FN_U8
        return h5_natural(f, t.base)
    if t.cls == H5T_FIXED:
        if t.size == 1:
            return MEMBER_I8 if t.signed else FN_U8
        if t.size == 2:
            return MEMBER_I16 if t.signed else MEMBER_U16
        if t.size == 4:
            return FN_I32 if t.signed else FN_U32
        if t.size == 8:
            return FN_I64 if t.signed else MEMBER_U64
        if t.size < 4:
            return FN_I32
        if t.size < 8:
            return FN_I64
        return -1
    return -1


def h5_is_bool(f: H5File, type_index: Int) -> Bool:
    """h5py's numpy bool: an enumeration FALSE = 0, TRUE = 1."""
    ref t = f.types[type_index]
    if t.cls != H5T_ENUM or len(t.names) != 2:
        return False
    for k in range(2):  # small-loop(the two names)
        if not ((t.names[k] == "FALSE" and t.values[k] == 0) or (t.names[k] == "TRUE" and t.values[k] == 1)):
            return False
    return True


def h5_is_text(f: H5File, type_index: Int) -> Bool:
    ref t = f.types[type_index]
    return t.cls == H5T_STRING or (t.cls == H5T_VLEN and t.vlen_string)


@always_inline
def _half(h: Int) -> Float64:
    """An IEEE half-precision word as its value."""
    var sign = -1.0 if (h >> 15) & 1 == 1 else 1.0
    var e = (h >> 10) & 31
    var m = h & 1023
    if e == 0:
        return sign * Float64(m) * 5.9604644775390625e-08  # 2**-24
    if e == 31:
        if m != 0:
            return bitcast[DType.float64](UInt64(0x7FF8000000000000))
        return sign * bitcast[DType.float64](UInt64(0x7FF0000000000000))
    return sign * Float64(1024 + m) * _pow2(e - 25)  # 1.m * 2**(e - 15) = (1024 + m) * 2**(e - 25), exact


@always_inline
def _pow2(e: Int) -> Float64:
    var r = 1.0
    if e >= 0:
        for _ in range(e):  # small-loop(a half word's exponent: at most 30)
            r *= 2.0
    else:
        for _ in range(-e):  # small-loop(a half word's exponent: at most 25)
            r *= 0.5
    return r


@always_inline
def _element_f64(at: Int, size: Int, big: Bool, is_float: Bool, signed: Bool) -> Float64:
    var s = H5U8P(unsafe_from_address=at)
    var u = UInt64(0)
    for k in range(size):  # small-loop(one element's bytes)
        u = (u << 8) | UInt64(s[unsafe_offset=k if big else size - 1 - k])
    if is_float:
        if size == 8:
            return bitcast[DType.float64](u)
        if size == 4:
            return Float64(bitcast[DType.float32](UInt32(u)))
        return _half(Int(u))
    if signed:
        if size == 8:
            return Float64(bitcast[DType.int64](u))
        var v = Int(u)
        if (v >> (8 * size - 1)) & 1 == 1:
            v -= 1 << (8 * size)
        return Float64(v)
    return Float64(u)


@always_inline
def h5_element_f64(at: Int, size: Int, big: Bool, is_float: Bool, signed: Bool) -> Float64:
    """One numeric element at memory address `at` as a float64 (exact for integers below 2**53): the conversion every
    reader of HDF5 or NetCDF numbers shares (medimg/formats_minc.mojo)."""
    return _element_f64(at, size, big, is_float, signed)


@always_inline
def _element_i64(at: Int, size: Int, big: Bool, is_float: Bool, signed: Bool) -> Int64:
    if is_float:
        return Int64(_element_f64(at, size, big, True, signed))
    var s = H5U8P(unsafe_from_address=at)
    var u = UInt64(0)
    for k in range(size):  # small-loop(one element's bytes)
        u = (u << 8) | UInt64(s[unsafe_offset=k if big else size - 1 - k])
    if signed and size < 8:
        var v = Int(u)
        if (v >> (8 * size - 1)) & 1 == 1:
            v -= 1 << (8 * size)
        return Int64(v)
    return bitcast[DType.int64](u)


@always_inline
def _widen_typed[S: DType, D: DType](src: Int, dst: Int, begin: Int, end: Int):
    """Elements begin ..< end of a contiguous native-order array of S cast to D (an integer widening: exact, or the
    two's-complement wrap `Int32(...)` of the general path gives for a uint32 asked as int32). The source is read
    unaligned (a dataset lies at any byte offset of the file's bytes); `dst` is the reader's own buffer."""
    var s = MutPointer[Scalar[S], MutUntrackedOrigin](unsafe_from_address=src)
    var o = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dst)
    for i in range(begin, end):
        o[unsafe_offset=i] = s.unsafe_load[alignment=1](i).cast[D]()


@always_inline
def _widen_into[D: DType](src: Int, dst: Int, begin: Int, end: Int, size: Int, signed: Bool):
    """`h5_numbers_into`'s widen path (lane w675a): the stored integer type (1, 2 or 4 bytes, signed or not) chosen
    once per worker, then one typed loop."""
    if size == 1:
        if signed:
            _widen_typed[DType.int8, D](src, dst, begin, end)
        else:
            _widen_typed[DType.uint8, D](src, dst, begin, end)
    elif size == 2:
        if signed:
            _widen_typed[DType.int16, D](src, dst, begin, end)
        else:
            _widen_typed[DType.uint16, D](src, dst, begin, end)
    elif signed:
        _widen_typed[DType.int32, D](src, dst, begin, end)
    else:
        _widen_typed[DType.uint32, D](src, dst, begin, end)


def h5_numbers_into(f: H5File, d: H5Data, type_index: Int, stride: Int, offset: Int, dst: Int, dst_code: Int) raises:
    """d.count numeric elements (each at `offset` in an element of `stride` bytes, of datatype `type_index`) written
    into `dst` as `dst_code` words, split across the host's workers (module note, ELEMENT CONVERSIONS)."""
    var tid = type_index
    while f.types[tid].cls == H5T_ENUM:  # small-loop(an enumeration's base)
        tid = f.types[tid].base
    ref t = f.types[tid]
    if t.cls != H5T_FIXED and t.cls != H5T_FLOAT:
        raise Error("TypeError: " + f.path + ": a " + h5_class_name(t.cls) + " element is not a number")
    var size = t.size
    var big = t.big and size > 1
    var is_float = t.cls == H5T_FLOAT
    var signed = t.signed
    var src = d.address(f) + offset
    var n = d.count
    if n == 0:
        return
    var natural = h5_natural(f, tid)
    # lane w675: `same` - the element is already the destination word (h5_natural is the stored type's own word now,
    # so the byte width is compared too): a contiguous little-endian dataset is one memcpy per worker (as before),
    # any other (big-endian, a compound's member) its bytes placed per element, no conversion
    # (uint64 asked as int64: the same eight bytes, copied as the old body copied them)
    var same = (natural == dst_code or (natural == MEMBER_U64 and dst_code == FN_I64)) and (
        member_dtype_bytes(dst_code) == size)
    var copy = same and (not big) and stride == size
    if dst_code == MEMBER_F16 and not same:
        raise Error("TypeError: " + f.path + ": a float16 word is read only from float16 elements")
    # lane w675a: `widen` - a contiguous little-endian integer dataset of 1, 2 or 4 bytes asked as int32 / int64 (read_h5ad's
    # index rule for another writer's int8 / uint8 / int16 / uint16 / uint32 indices, anndata's optional unsigned
    # minimal-width indices, the codes rule for unsigned codes): one typed load and cast per element, its source type
    # chosen once per worker (`_widen_into`), never the per-element byte assembly and its tests of the stored type
    var widen = (not same and not big and not is_float and stride == size and (dst_code == FN_I32 or dst_code == FN_I64)
                 and (size == 1 or size == 2 or size == 4))
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(worker: Int) {imm chunk, imm n, imm src, imm stride, imm size, imm big, imm is_float, imm signed,
                           imm dst, imm dst_code, imm copy, imm same, imm widen}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        if begin >= end:
            return
        if copy:
            unsafe_memcpy(dest=H5U8P(unsafe_from_address=dst + begin * size),
                          src=H5U8P(unsafe_from_address=src + begin * size), count=(end - begin) * size)
            return
        if widen:
            if dst_code == FN_I32:
                _widen_into[DType.int32](src, dst, begin, end, size, signed)
            else:
                _widen_into[DType.int64](src, dst, begin, end, size, signed)
            return
        # lane w675: the destination word chosen once per worker, then one loop of one conversion (the old body
        # compared dst_code once per ELEMENT; every caller now pays fewer compares, none more)
        # (lane w675a: the byte order chosen once per worker too: a little-endian member of a compound is one copy of
        # its bytes per element, a big-endian element its bytes reversed; no per-byte test of `big`)
        if same and big:
            for i in range(begin, end):
                var s = H5U8P(unsafe_from_address=src + i * stride)
                var o = H5U8P(unsafe_from_address=dst + i * size)
                for k in range(size):  # small-loop(one element's bytes: at most 8)
                    o[unsafe_offset=k] = s[unsafe_offset=size - 1 - k]
            return
        if same:
            for i in range(begin, end):
                unsafe_memcpy(dest=H5U8P(unsafe_from_address=dst + i * size),
                              src=H5U8P(unsafe_from_address=src + i * stride), count=size)
            return
        if dst_code == FN_F32:
            var o = _F32P(unsafe_from_address=dst)
            for i in range(begin, end):
                o[unsafe_offset=i] = Float32(_element_f64(src + i * stride, size, big, is_float, signed))
        elif dst_code == FN_F64:
            var o = _F64P(unsafe_from_address=dst)
            for i in range(begin, end):
                o[unsafe_offset=i] = _element_f64(src + i * stride, size, big, is_float, signed)
        elif dst_code == FN_I64:
            var o = _I64P(unsafe_from_address=dst)
            for i in range(begin, end):
                o[unsafe_offset=i] = _element_i64(src + i * stride, size, big, is_float, signed)
        elif dst_code == FN_I32:
            var o = _I32P(unsafe_from_address=dst)
            for i in range(begin, end):
                o[unsafe_offset=i] = Int32(_element_i64(src + i * stride, size, big, is_float, signed))
        elif dst_code == FN_U32:
            var o = _U32P(unsafe_from_address=dst)
            for i in range(begin, end):
                o[unsafe_offset=i] = UInt32(_element_i64(src + i * stride, size, big, is_float, signed))
        elif dst_code == MEMBER_I16:
            var o = _I16P(unsafe_from_address=dst)
            for i in range(begin, end):
                o[unsafe_offset=i] = Int16(_element_i64(src + i * stride, size, big, is_float, signed))
        elif dst_code == MEMBER_I8:
            var o = _I8P(unsafe_from_address=dst)
            for i in range(begin, end):
                o[unsafe_offset=i] = Int8(_element_i64(src + i * stride, size, big, is_float, signed))
        elif dst_code == MEMBER_U16:
            var o = _U16P(unsafe_from_address=dst)
            for i in range(begin, end):
                o[unsafe_offset=i] = UInt16(_element_i64(src + i * stride, size, big, is_float, signed))
        elif dst_code == MEMBER_U64:
            var o = _U64P(unsafe_from_address=dst)
            for i in range(begin, end):
                o[unsafe_offset=i] = bitcast[DType.uint64](_element_i64(src + i * stride, size, big, is_float, signed))
        else:
            var o = H5U8P(unsafe_from_address=dst)
            for i in range(begin, end):
                o[unsafe_offset=i] = UInt8(_element_i64(src + i * stride, size, big, is_float, signed))

    host_parallelize(task, tasks)
    _ = d.owned.unsafe_ptr()
    _ = f.data.unsafe_ptr()


def h5_f64_values(f: H5File, d: H5Data, type_index: Int) raises -> List[Float64]:
    """A few numeric elements as float64 (an attribute's value, a dimension's cosines)."""
    var out = List[Float64](length=max(d.count, 1), fill=0.0)
    h5_numbers_into(f, d, type_index, f.types[type_index].size, 0, Int(out.unsafe_ptr()), FN_F64)
    out.resize(d.count, 0.0)
    return out^


def h5_text_bytes(f: H5File, d: H5Data, type_index: Int, stride: Int, offset: Int, name: String = "") raises -> List[UInt8]:
    """d.count string elements (each at `offset` in an element of `stride` bytes) as one TEXT field's bytes: each
    value NUL-ended, back to back (module note). Lengths, then places (a running sum), then the copies: the first and
    the last split across the host's workers. `name`: the element, for a refusal's words."""
    ref t = f.types[type_index]
    var n = d.count
    if n > len(f.data):  # (a filled dataset, whose elements are not in the file: three words of 8 bytes each below)
        _room(f, 24 * n)
    var src = d.address(f) + offset
    var starts =List[Int](length=max(n, 1), fill=0)
    var lengths = List[Int](length=max(n, 1), fill=0)
    var starts_at = Int(starts.unsafe_ptr())
    var lengths_at = Int(lengths.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    if t.cls == H5T_STRING:
        var size = t.size
        var base = src

        def fixed(worker: Int) {imm chunk, imm n, imm base, imm stride, imm size, imm starts_at, imm lengths_at}:
            var begin = worker * chunk
            var end = min(begin + chunk, n)
            for i in range(begin, end):
                var at = base + i * stride
                _IntP(unsafe_from_address=starts_at)[unsafe_offset=i] = at
                _IntP(unsafe_from_address=lengths_at)[unsafe_offset=i] = _unpadded(at, size)

        host_parallelize(fixed, tasks)
    elif t.cls == H5T_VLEN and t.vlen_string:
        _vlen_places(f, src, stride, n, starts, lengths)
    else:
        raise Error("TypeError: " + f.path + ": a " + h5_class_name(t.cls) + " element is not a string")
    # the running sum: each value's place in the field (one add per element)
    var places = List[Int](length=n + 1, fill=0)
    for i in range(n):  # driver-loop: over the values (a prefix sum: each place depends on the last)
        places[i + 1] = places[i] + lengths[i] + 1
    if places[n] > len(f.data):  # (many elements may name one object of the global heap)
        _room(f, places[n])
    # unfilled: the copy below writes every byte (each value's bytes, then its NUL; the places tile the field)
    var out = List[UInt8](unsafe_uninit_length=max(places[n], 1))
    var dst = Int(out.unsafe_ptr())
    var places_at = Int(places.unsafe_ptr())
    # THE TEXT RULE (core/text_utf8.mojo): each value is checked as UTF-8 once, here, where the file's text enters, by
    # the worker that copies it (its bytes just written); a worker keeps the first of its elements that is not text, or
    # that holds a NUL before its end (a TEXT field's value ends at its first NUL, so such a value would read as two):
    # 2 i, or 2 i + 1 for the NUL. One pass finds both: the value's first NUL must be the one written after it
    var flagged = List[Int](length=max(tasks, 1), fill=-1)
    var flagged_at = Int(flagged.unsafe_ptr())

    def copy(worker: Int) {imm chunk, imm n, imm starts_at, imm lengths_at, imm places_at, imm dst, imm flagged_at}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        for i in range(begin, end):
            var m = _IntP(unsafe_from_address=lengths_at)[unsafe_offset=i]
            var at = _IntP(unsafe_from_address=places_at)[unsafe_offset=i]
            H5U8P(unsafe_from_address=dst + at + m)[unsafe_offset=0] = 0
            if m > 0:
                unsafe_memcpy(dest=H5U8P(unsafe_from_address=dst + at),
                              src=H5U8P(unsafe_from_address=_IntP(unsafe_from_address=starts_at)[unsafe_offset=i]), count=m)
                var bad = -1
                var ends = text_utf8_values_end(dst + at, 1, m + 1, bad)
                if ends != m + 1 and _IntP(unsafe_from_address=flagged_at)[unsafe_offset=worker] < 0:
                    _IntP(unsafe_from_address=flagged_at)[unsafe_offset=worker] = 2 * i + (1 if bad < 0 else 0)

    host_parallelize(copy, tasks)
    _ = starts.unsafe_ptr()
    _ = lengths.unsafe_ptr()
    _ = places.unsafe_ptr()
    _ = d.owned.unsafe_ptr()
    _ = f.data.unsafe_ptr()
    for w in range(len(flagged)):  # small-loop(the workers, in element order: the first element that is not text)
        if flagged[w] >= 0:
            var said = f.path + ": "
            if name.byte_length() > 0:
                said += "element '" + name + "': "
            raise Error("ValueError: " + said + "string element " + String(flagged[w] // 2)
                + String(" holds a NUL byte before its end, which no text value here carries" if flagged[w] % 2 == 1
                         else " is not valid UTF-8 text"))
    if n == 0:
        out.resize(0, UInt8(0))
    else:
        out.resize(places[n], UInt8(0))
    return out^


def _vlen_places(f: H5File, src: Int, stride: Int, n: Int, mut starts: List[Int], mut lengths: List[Int]) raises:
    """Each variable-length string's bytes in the file: its global heap collection indexed once (the collections in
    parallel), then each element's object found (the elements in parallel). An element is a 4-byte length, the
    collection's address and the object's 4-byte index."""
    var so = f.so
    var base = f.base
    var file_at = f.at_address()
    # the collections the elements name: one compare per element (consecutive elements share one), then sorted
    var named = List[Int]()
    var last = -2
    for i in range(n):  # driver-loop: over the elements (a scan for the distinct collections: not independent)
        var at = src + i * stride
        var length = _u32_at(at)
        var addr = _addr_at(at + 4, so)
        if length == 0 or addr < 0:
            continue
        if addr != last:
            named.append(addr)
            last = addr

    def ascending(a: Int, b: Int) {imm so} -> Bool:
        _ = so
        return a < b

    sort(Span(unsafe_ptr=named.unsafe_ptr(), length=len(named)), ascending)
    var unique = List[Int]()
    for k in range(len(named)):  # small-loop(the collections named: a few per thousand strings)
        if len(unique) == 0 or unique[len(unique) - 1] != named[k]:
            unique.append(named[k])
    var m = len(unique)
    # collections lie apart, so what is kept of them all is held to the file's bytes and not to each one's stated size
    var clear = 0
    for k in range(m):  # driver-loop: over the collections in the file's order (one length word each)
        var at = base + unique[k]
        f.need(at, 8 + f.sl, "a global heap collection")
        if at < clear:
            raise f.bad("a global heap collection inside the one before it", at)
        var size = f.length(at + 8)
        f.need(at, size, "a global heap collection")
        clear = at + size
    var index = List[List[Int]](length=max(m, 1), fill=List[Int]())
    var errors = List[String](length=max(m, 1), fill=String(""))
    var f_at = Int(Pointer(to=f))
    var unique_at = Int(unique.unsafe_ptr())
    var index_at = Int(index.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())

    def collection(k: Int) {imm f_at, imm unique_at, imm index_at, imm errors_at, imm base}:
        ref file = MutPointer[H5File, MutUntrackedOrigin](unsafe_from_address=f_at)[]
        try:
            MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=index_at)[unsafe_offset=k] = h5_gcol_index(
                file, base + _IntP(unsafe_from_address=unique_at)[unsafe_offset=k])
        except error:
            MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at)[unsafe_offset=k] = String(error)

    host_parallelize(collection, m)
    for k in range(m):  # small-loop(the collections, the first refusal)
        if errors[k].byte_length() > 0:
            raise Error(errors[k].copy())
    var bad = List[Int](length=1, fill=-1)
    var bad_at = Int(bad.unsafe_ptr())
    var starts_at = Int(starts.unsafe_ptr())
    var lengths_at = Int(lengths.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def place(worker: Int) {imm chunk, imm n, imm src, imm stride, imm so, imm unique_at, imm m, imm index_at,
                            imm starts_at, imm lengths_at, imm bad_at, imm file_at}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        for i in range(begin, end):
            var at = src + i * stride
            var length = _u32_at(at)
            var addr = _addr_at(at + 4, so)
            var obj = _u32_at(at + 4 + so)
            _IntP(unsafe_from_address=starts_at)[unsafe_offset=i] = 0
            _IntP(unsafe_from_address=lengths_at)[unsafe_offset=i] = 0
            if length == 0 or addr < 0:
                continue
            # the collection's slot: a binary search over the sorted addresses
            var lo = 0
            var hi = m - 1
            while lo < hi:  # small-loop(a binary search over the collections)
                var mid = (lo + hi) // 2
                if _IntP(unsafe_from_address=unique_at)[unsafe_offset=mid] < addr:
                    lo = mid + 1
                else:
                    hi = mid
            ref objects = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=index_at)[unsafe_offset=lo]
            var where = 2 * obj
            if where + 1 >= objects[1]:
                where = h5_gcol_late(objects, obj)
            if objects[where] < 0 or objects[where + 1] < length:
                _IntP(unsafe_from_address=bad_at)[unsafe_offset=0] = i
                continue
            var start = file_at + objects[where]
            _IntP(unsafe_from_address=starts_at)[unsafe_offset=i] = start
            # (a writer that counts the string's own NUL stores it: padding, as a fixed-length value's trailing NULs are)
            _IntP(unsafe_from_address=lengths_at)[unsafe_offset=i] = _unpadded(start, length)

    host_parallelize(place, tasks)
    _ = unique.unsafe_ptr()
    _ = index.unsafe_ptr()
    if bad[0] >= 0:
        raise f.bad("variable-length string " + String(bad[0]) + " names a global heap object its collection does "
            + "not hold", src + bad[0] * stride)
    _ = f.data.unsafe_ptr()


@always_inline
def _unpadded(at: Int, size: Int) -> Int:
    """The bytes of the string of `size` bytes at memory address `at`, without its trailing NULs."""
    var s = H5U8P(unsafe_from_address=at)
    var m = size
    while m > 0 and s[unsafe_offset=m - 1] == 0:  # small-loop(one value's trailing NULs)
        m -= 1
    return m


@always_inline
def _u32_at(at: Int) -> Int:
    """A little-endian 32-bit word at memory address `at` (read bytewise: a compound member need not be aligned)."""
    var s = H5U8P(unsafe_from_address=at)
    return Int(s[unsafe_offset=0]) | (Int(s[unsafe_offset=1]) << 8) | (Int(s[unsafe_offset=2]) << 16) | (Int(s[unsafe_offset=3]) << 24)


@always_inline
def _addr_at(at: Int, so: Int) -> Int:
    """A little-endian address word at memory address `at`; -1 for the undefined address (and for 0: h5py's empty
    variable-length element names no collection)."""
    var s = H5U8P(unsafe_from_address=at)
    var undefined = True
    var v = 0
    for k in range(so):  # small-loop(one address's bytes)
        if s[unsafe_offset=k] != 255:
            undefined = False
        v |= Int(s[unsafe_offset=k]) << (8 * k)
    if undefined or v == 0:
        return -1
    return v


def h5_texts(f: H5File, d: H5Data, type_index: Int) raises -> List[String]:
    """A few string elements as texts (an attribute's value)."""
    var bytes = h5_text_bytes(f, d, type_index, f.types[type_index].size, 0)
    var out = List[String]()
    var start = 0
    for k in range(len(bytes)):  # small-loop(a few short values)
        if bytes[k] == 0:
            if k > start:
                var span = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](
                    unsafe_from_address=Int(bytes.unsafe_ptr()) + start), length=k - start)
                # (checked as UTF-8 by `h5_text_bytes` above, once: the checking constructor here read it twice)
                out.append(String(StringSlice(unsafe_from_utf8=span)))
            else:
                out.append(String(""))
            start = k + 1
    return out^
