# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HDF5 HEAPS AND THE VERSION 2 B-TREE (lane hdf5, 2026-12-07; core/hdf5_file.mojo has the module map), from the
HDF5 File Format Specification 3.0, sections III.D (local heap), III.E (global heap), III.G (fractal heap) and
III.A.2 (version 2 B-trees). Python-free, no library.

  LOCAL HEAP ("HEAP")   a symbol-table group's link names: the data segment's address; a name is the NUL-terminated
                        text at a symbol's name offset in it.
  GLOBAL HEAP ("GCOL")  variable-length data (h5py's strings, AnnData's string arrays): a collection is indexed once
                        (object index -> its bytes' place and size); a variable-length element names its collection
                        and index.
  FRACTAL HEAP ("FRHP") a new-style group's dense links and an object's dense attributes: a managed object's heap ID
                        (offset, length) found through the doubling table (root direct block, or the root indirect
                        block and its children: direct block rows, then indirect block rows); a tiny object's bytes in
                        its ID. REFUSED BY NAME: huge objects (their own B-tree), I/O-filtered heaps, a maximum heap
                        size above 2**62 bytes.
  V2 B-TREE ("BTHD")    every record of a tree (leaf "BTLF" and internal "BTIN" nodes; the child pointer's record
                        counts sized as libhdf5's H5B2__hdr_init sizes them: a node at depth d > 1 holds its children's
                        totals in node_info[d - 1].cum_max_nrec_size bytes, H5B2__cache_int_deserialize), for the
                        link-name (type 5), link creation-order (type 6), attribute-name (type 8) and attribute
                        creation-order (type 9) indexes: the heap ID each record holds.

CHECKSUMS AND BOUNDS (audit-dist, 2026-12-07; core/hdf5_file.mojo METADATA CHECKSUMS): the fractal heap header, every
indirect block on an object's path and (header flag bit 1) every direct block holding an object are summed (a block
once per heap value: `verified`); the B-tree's header and every node are summed. A node's record count is bounded by
its level's maximum (H5B2__hdr_init), the records found by the header's total, a node met twice is refused (a cycle),
and the tree's depth by the records an Int can count. A fractal heap's root rows are bounded by its maximum heap size
(H5HF__dtable_init's max_root_rows); a child indirect block has fewer rows than its parent (the walk ends); an object
must lie inside its direct block.

CARE: once per group or attribute listing: one header parse and one walk over the tree's nodes; a heap object is read
in place. The global heap's collections are indexed once per dataset that uses them, in parallel by the caller."""
from std.collections import Dict
from formats.hdf5_file import H5File, H5_UNDEF, h5_pad8, h5_log2, h5_enc_size


# ---- local heap


def h5_local_heap_data(f: H5File, heap: Int) raises -> Int:
    """The absolute address of a local heap's data segment."""
    f.need(heap, 8 + 2 * f.sl + f.so, "a local heap")
    f.expect(heap, "HEAP", "a local heap")
    if f.u8(heap + 4) != 0:
        raise f.refuse("local heap version " + String(f.u8(heap + 4)), "a symbol-table group's local heap", heap + 4)
    return f.address(heap + 8 + 2 * f.sl)


# ---- global heap


def h5_gcol_index(f: H5File, collection: Int) raises -> List[Int]:
    """The objects of the global heap collection at `collection`: word 2 i the absolute offset of object i's bytes, word
    2 i + 1 its size; -1 / 0 for an index the collection does not hold. An object is named by any index to 65535, and a
    collection has room for one object in 8 + the size of lengths of its bytes: an index past that many (objects were freed
    before it) stands behind the others as three words, itself, offset and size (`h5_gcol_late`), so the words are no more
    than the collection's bytes can account for. Word 1 (no object is 0) says where those start."""
    f.need(collection, 8 + f.sl, "a global heap collection")
    f.expect(collection, "GCOL", "a global heap collection")
    if f.u8(collection + 4) != 1:
        raise f.refuse("global heap version " + String(f.u8(collection + 4)), "a global heap collection",
                       collection + 4)
    var size = f.length(collection + 8)
    f.need(collection, size, "a global heap collection")
    var end = collection + size
    var objects: List[Int] = [-1, 0]
    var late = List[Int]()
    var most = size // (8 + f.sl)
    var at = collection + 8 + f.sl
    while at + 8 + f.sl <= end:  # small-loop(one collection's objects: a few kilobytes)
        var index = f.le(at, 2)
        if index == 0:
            break  # the free space: the rest of the collection
        var bytes = f.length(at + 8)
        var start = at + 8 + f.sl
        if bytes > end - start:  # audit-dist: was `start + bytes > end` (a size near 2**63 wrapped past the test)
            raise f.bad("a global heap object past its collection's end", at)
        at = start + h5_pad8(bytes)
        if index > most:
            late.append(index)
            late.append(start)
            late.append(bytes)
            continue
        while len(objects) < 2 * (index + 1):  # small-loop(the index's slots)
            objects.append(-1)
            objects.append(0)
        objects[2 * index] = start
        objects[2 * index + 1] = bytes
    objects[1] = len(objects)
    objects.extend(Span(late))
    return objects^


def h5_gcol_late(objects: List[Int], index: Int) -> Int:
    """The place in `h5_gcol_index`'s words of the offset of an object whose index is past the first of them; 0, whose word is
    -1, for one the collection does not hold."""
    for k in range(objects[1], len(objects), 3):  # small-loop(the objects of such an index: none in most files)
        if objects[k] == index:
            return k + 1
    return 0


# ---- fractal heap


struct H5FHeap(Movable):
    """A fractal heap's header words (module note): `id_len` heap ID bytes, `off_size` / `len_size` a managed ID's
    offset and length bytes, `width` the doubling table's width, `start` its starting block size, `max_direct` its
    largest direct block, `max_dblock_rows` its direct block rows, `max_root_rows` the most rows an indirect block may
    have, `root` / `root_rows` the root block and its rows (0: the root is a direct block), `checksummed` the direct
    blocks carry checksums, `verified` the blocks already summed."""
    var at: Int
    var id_len: Int
    var off_size: Int
    var len_size: Int
    var width: Int
    var start: Int
    var max_direct: Int
    var max_dblock_rows: Int
    var max_root_rows: Int
    var root: Int
    var root_rows: Int
    var checksummed: Bool
    var verified: Dict[Int, Bool]

    def __init__(out self, f: H5File, at: Int) raises:
        f.need(at, 22 + 12 * f.sl + 3 * f.so, "a fractal heap header")
        f.expect(at, "FRHP", "a fractal heap header")
        if f.u8(at + 4) != 0:
            raise f.refuse("fractal heap version " + String(f.u8(at + 4)), "a fractal heap header", at + 4)
        self.at = at
        var p = at + 5
        self.id_len = f.le(p, 2)
        var filters = f.le(p + 2, 2)
        var flags = f.u8(p + 4)
        self.checksummed = (flags & 2) != 0
        var max_managed = f.le(p + 5, 4)
        p += 9
        # next huge ID, huge B-tree, free space, free-space manager, managed space, allocated, iterator, managed
        # objects, huge size, huge objects, tiny size, tiny objects
        p += 10 * f.sl + 2 * f.so
        self.width = f.le(p, 2)
        p += 2
        self.start = f.length(p)
        self.max_direct = f.length(p + f.sl)
        p += 2 * f.sl
        var max_heap_bits = f.le(p, 2)
        p += 4  # maximum heap size, starting rows of the root indirect block
        self.root = f.address(p)
        self.root_rows = f.le(p + f.so, 2)
        self.verified = Dict[Int, Bool]()
        if filters != 0:
            raise f.refuse("an I/O-filtered fractal heap", "a fractal heap header", at + 7)
        # audit-dist: the header's checksum (no filter information: the sum follows the root's rows word)
        f.verify_sum(at, 22 + 12 * f.sl + 3 * f.so, "a fractal heap header")
        if (self.width < 1 or self.start < 1 or self.max_direct < self.start or (self.width & (self.width - 1)) != 0
                or (self.start & (self.start - 1)) != 0 or (self.max_direct & (self.max_direct - 1)) != 0):
            raise f.bad("a fractal heap with an impossible doubling table", at)
        if max_heap_bits > 62:
            raise f.refuse("a fractal heap of maximum size 2**" + String(max_heap_bits) + " bytes (2**62 is read)",
                           "a fractal heap header", at)
        self.off_size = (max_heap_bits + 7) // 8
        self.len_size = min((h5_log2(self.max_direct) + 7) // 8, h5_enc_size(max_managed))
        self.max_dblock_rows = h5_log2(self.max_direct) - h5_log2(self.start) + 2
        # H5HF__dtable_init: max_root_rows = max_index - (start_bits + log2(width)) + 1
        self.max_root_rows = max_heap_bits - h5_log2(self.start) - h5_log2(self.width) + 1
        if self.root_rows < 0 or self.root_rows > self.max_root_rows:
            raise f.bad("a fractal heap root block of " + String(self.root_rows) + " rows (at most "
                + String(self.max_root_rows) + ")", at)

    def row_size(self, row: Int) -> Int:
        """A doubling-table row's block size: the starting size for rows 0 and 1, doubling after."""
        if row <= 1:
            return self.start
        return self.start << (row - 1)

    def object(mut self, f: H5File, id_at: Int) raises -> Tuple[Int, Int]:
        """(absolute offset, length) of the object whose heap ID is at byte `id_at` (module note)."""
        f.need(id_at, self.id_len, "a fractal heap ID")
        if self.id_len < 1:
            raise f.bad("a fractal heap ID of no bytes", id_at)
        var first = f.u8(id_at)
        if (first >> 6) != 0:
            raise f.refuse("fractal heap ID version " + String(first >> 6), "a heap ID", id_at)
        var kind = (first >> 4) & 3
        if kind == 2:
            # a tiny object: its bytes are in the ID (an extended length when the ID is over 18 bytes)
            if self.id_len <= 18:
                var n = (first & 15) + 1
                if n > self.id_len - 1:
                    raise f.bad("a tiny fractal heap object longer than its ID", id_at)
                return (id_at + 1, n)
            var n2 = (((first & 15) << 8) | f.u8(id_at + 1)) + 1
            if n2 > self.id_len - 2:
                raise f.bad("a tiny fractal heap object longer than its ID", id_at)
            return (id_at + 2, n2)
        if kind == 1:
            raise f.refuse("a huge fractal heap object", "a heap ID", id_at)
        if kind != 0:
            raise f.bad("a heap ID of an unknown kind", id_at)
        if 1 + self.off_size + self.len_size > self.id_len:
            raise f.bad("a managed fractal heap ID shorter than its offset and length", id_at)
        var offset = f.le(id_at + 1, self.off_size)
        var length = f.le(id_at + 1 + self.off_size, self.len_size)
        var place = self._locate(f, offset)
        # the object inside its direct block (place[1] the bytes of the block from the object on)
        if length > place[1]:
            raise f.bad("a fractal heap object past its direct block", id_at)
        f.need(place[0], length, "a fractal heap object")
        return (place[0], length)

    def _direct(mut self, f: H5File, block: Int, size: Int) raises:
        """A direct block's signature and (when the header says so) its checksum, once per block: the whole block
        summed with its checksum field as zeros (libhdf5 H5HF__cache_dblock_verify_chksum)."""
        if block in self.verified:
            return
        f.need(block, size, "a fractal heap direct block")
        f.expect(block, "FHDB", "a fractal heap direct block")
        if self.checksummed:
            f.verify_sum(block, size, "a fractal heap direct block", 5 + f.so + self.off_size)
        self.verified[block] = True

    def _indirect(mut self, f: H5File, block: Int, rows: Int) raises:
        """An indirect block's signature and checksum, once per block: the prefix, the direct block entries of its
        first rows and the indirect block entries of the rest, then the sum."""
        if block in self.verified:
            return
        f.need(block, 5 + f.so + self.off_size, "a fractal heap indirect block")
        f.expect(block, "FHIB", "a fractal heap indirect block")
        var direct = min(rows, self.max_dblock_rows) * self.width
        var indirect = max(rows - self.max_dblock_rows, 0) * self.width
        f.verify_sum(block, 5 + f.so + self.off_size + (direct + indirect) * f.so, "a fractal heap indirect block")
        self.verified[block] = True

    def _locate(mut self, f: H5File, offset: Int) raises -> Tuple[Int, Int]:
        """(the absolute byte of heap offset `offset`, the bytes of its direct block from there on): the direct block
        that holds it, through the indirect blocks."""
        if self.root == H5_UNDEF:
            raise f.bad("an object of an empty fractal heap", self.at)
        if self.root_rows == 0:
            # the root is one direct block of the starting size at heap offset 0 (its header counted)
            self._direct(f, self.root, self.start)
            if offset < 0 or offset >= self.start:
                raise f.bad("a fractal heap offset past its root direct block", self.root)
            return (self.root + offset, self.start - offset)
        var block = self.root
        var rows = self.root_rows
        var block_offset = 0
        while True:  # small-loop(the indirect blocks on the object's path: each has fewer rows than its parent)
            self._indirect(f, block, rows)
            var entries = block + 5 + f.so + self.off_size
            var rel = offset - block_offset
            var acc = 0
            var row = -1
            var col = 0
            for r in range(rows):  # small-loop(the block's rows)
                var size = self.row_size(r)
                var span = self.width * size
                if rel < acc + span:
                    row = r
                    col = (rel - acc) // size
                    break
                acc += span
            if row < 0 or rel < 0:
                raise f.bad("a fractal heap offset past its indirect block", block)
            var size = self.row_size(row)
            var child_offset = block_offset + acc + col * size
            if row < self.max_dblock_rows:
                var child = f.address(entries + (row * self.width + col) * f.so)
                if child == H5_UNDEF:
                    raise f.bad("a fractal heap object in an unallocated direct block", block)
                self._direct(f, child, size)
                return (child + (offset - child_offset), size - (offset - child_offset))
            var direct = min(rows, self.max_dblock_rows) * self.width
            var child = f.address(entries + (direct + (row - self.max_dblock_rows) * self.width + col) * f.so)
            if child == H5_UNDEF:
                raise f.bad("a fractal heap object in an unallocated indirect block", block)
            var child_rows = h5_log2(size) - h5_log2(self.start * self.width) + 1
            if child_rows >= rows:
                raise f.bad("a fractal heap indirect block no smaller than its parent", block)
            block = child
            rows = child_rows
            block_offset = child_offset


# ---- version 2 B-tree


def h5_btree2_records(f: H5File, header: Int) raises -> List[Int]:
    """The absolute offsets of every record of the version 2 B-tree whose header is at `header` (module note)."""
    f.need(header, 22 + f.so + f.sl, "a version 2 B-tree header")
    f.expect(header, "BTHD", "a version 2 B-tree header")
    if f.u8(header + 4) != 0:
        raise f.refuse("version 2 B-tree version " + String(f.u8(header + 4)), "a B-tree header", header + 4)
    # audit-dist: the header's checksum (signature .. total records)
    f.verify_sum(header, 18 + f.so + f.sl, "a version 2 B-tree header")
    var node_size = f.le(header + 6, 4)
    var record_size = f.le(header + 10, 2)
    var depth = f.le(header + 12, 2)
    var root = f.address(header + 16)
    var root_records = f.le(header + 16 + f.so, 2)
    var total = f.length(header + 18 + f.so)
    var out = List[Int]()
    if root == H5_UNDEF or root_records == 0:
        return out^
    if record_size < 1 or node_size <= 10:
        raise f.bad("a version 2 B-tree with an impossible node", header)
    # libhdf5's H5B2__hdr_init: the leaf's record count, the child pointer's count bytes, each level's most records,
    # cumulative records and their bytes
    var leaf_max = (node_size - 10) // record_size
    if leaf_max < 1:
        raise f.bad("a version 2 B-tree whose leaf holds no record", header)
    var count_bytes = h5_enc_size(leaf_max)
    var cum = List[Int](length=depth + 1, fill=0)
    var cum_bytes = List[Int](length=depth + 1, fill=0)
    var most = List[Int](length=depth + 1, fill=0)
    cum[0] = leaf_max
    most[0] = leaf_max
    for u in range(1, depth + 1):  # small-loop(the tree's levels: at most ~62, the Int bound below)
        var pointer = f.so + count_bytes + (cum_bytes[u - 1] if u > 1 else 0)
        var m = (node_size - 10 - pointer) // (record_size + pointer)
        if m < 1:
            raise f.bad("a version 2 B-tree of depth " + String(depth) + " whose internal node holds no record",
                        header)
        if cum[u - 1] > ((1 << 62) - m) // (m + 1):
            raise f.bad("a version 2 B-tree of depth " + String(depth) + " (more records than a file holds)", header)
        cum[u] = (m + 1) * cum[u - 1] + m
        cum_bytes[u] = h5_enc_size(cum[u])
        most[u] = m
    # the walk: (node, records, depth) on a stack; a node met twice is a cycle (a tree has one parent per node)
    var seen = Dict[Int, Bool]()
    var nodes: List[Int] = [root]
    var counts: List[Int] = [root_records]
    var depths: List[Int] = [depth]
    while len(nodes) > 0:  # driver-loop: over the tree's nodes
        var node = nodes.pop()
        var n = counts.pop()
        var d = depths.pop()
        if node in seen:
            raise f.bad("a version 2 B-tree node reached twice (a cycle)", node)
        seen[node] = True
        if n < 0 or n > most[d]:
            raise f.bad("a version 2 B-tree node of " + String(n) + " records (at most " + String(most[d]) + ")", node)
        if n > total - len(out):
            raise f.bad("a version 2 B-tree with more records than its header's " + String(total), node)
        if d == 0:
            f.expect(node, "BTLF", "a version 2 B-tree leaf")
            f.verify_sum(node, 6 + n * record_size, "a version 2 B-tree leaf")
        else:
            f.expect(node, "BTIN", "a version 2 B-tree internal node")
            var ptr = f.so + count_bytes + (cum_bytes[d - 1] if d > 1 else 0)
            f.verify_sum(node, 6 + n * record_size + (n + 1) * ptr, "a version 2 B-tree internal node")
        for i in range(n):  # small-loop(one node's records)
            out.append(node + 6 + i * record_size)
        if d > 0:
            var p = node + 6 + n * record_size
            var pointer = f.so + count_bytes + (cum_bytes[d - 1] if d > 1 else 0)
            for i in range(n + 1):  # small-loop(one node's children)
                var q = p + i * pointer
                var child = f.address(q)
                if child == H5_UNDEF:
                    raise f.bad("a version 2 B-tree internal node with an undefined child", node)
                nodes.append(child)
                counts.append(f.le(q + f.so, count_bytes))
                depths.append(d - 1)
    return out^
