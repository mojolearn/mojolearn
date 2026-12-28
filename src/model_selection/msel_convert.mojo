# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Element loads and widenings shared by the model-selection device kernels
(`core/msel_device.mojo`) and their host column (`core/msel_host.mojo`)
(lane cpu2-l4-modelsel, 2026-10-04).

Integers, shifts and bit moves only: float64 is handled as its 64-bit word
(the Apple GPU has no float64), through `core/soft_f64.mojo` for the
float32 widening and narrowing and through `msel_i64_to_f64_bits` for an
integer, so the device and the host column write the same bytes on NVIDIA,
AMD, Apple and the CPU. Every function is `@always_inline` (a pointer must
not cross a non-inlined call on Metal).

The dtype codes are those of `bindings/hotpath_helpers.mojo` (HP_F32 ...).
"""

from std.memory import bitcast

from core.soft_f64 import _clz64, sf64_to_f32

comptime MSEL_F32 = 0
comptime MSEL_F64 = 1
comptime MSEL_I32 = 2
comptime MSEL_I64 = 3
comptime MSEL_U32 = 4
comptime MSEL_U8 = 5

#: A fold-store id (core/msel_device.mojo, core/msel_host.mojo) is
#: `generation << MSEL_ID_SLOT_BITS | slot` (lane r2-known, 2026-11-22): a
#: freed slot is handed out again with its generation raised, so an id kept
#: past its free (or a wrong caller's id) is refused as not live instead of
#: reading or releasing the slot's next holder. Generations start at 1, so
#: every id is positive; 2^31 slots and 2^31 reuses per slot fit an Int.
comptime MSEL_ID_SLOT_BITS = 32
comptime MSEL_ID_SLOT_MASK = (1 << MSEL_ID_SLOT_BITS) - 1


struct MselIdTable[B: Copyable & Movable & Deinitable](Movable):
    """A fold store's shared id table (the `MselStore` / `MselHostStore` note, THE TABLE IS BEHIND A POINTER),
    generic over the buffer an id holds: `DeviceBuffer[DType.uint8]` in model_selection/msel_device.mojo,
    `List[UInt8]` in model_selection/msel_host.mojo. Until lane dedup-core (2026-12-10) each store carried its own
    copy of this table (`_MselTable`, `_MselHostTable`) with byte-identical `check_held` and `_insert`
    (dup-mojo-functions.tsv). Every method runs with the store's lock held by the caller; bookkeeping only (a
    few list operations per put / alloc / read / free, never per row)."""
    var bufs: List[Self.B]
    #: bytes held by each id; -1 for a freed id
    var nbytes: List[Int]
    var released: List[Int]
    #: generation of each slot, raised on every reuse (MSEL_ID_SLOT_BITS)
    var gens: List[Int]
    var live: Int

    def __init__(out self):
        self.bufs = List[Self.B]()
        self.nbytes = List[Int]()
        self.released = List[Int]()
        self.gens = List[Int]()
        self.live = 0

    def check_held(self, id: Int, need: Int) raises -> Int:
        """The store's `check` with its lock held by the caller."""
        # Returns the id's slot. An id whose slot was freed and handed out
        # again carries the old generation and is refused, never read as the
        # new holder's bytes (MSEL_ID_SLOT_BITS).
        var slot = id & MSEL_ID_SLOT_MASK
        if (id < 0 or slot >= len(self.nbytes) or self.nbytes[slot] < 0
                or self.gens[slot] != (id >> MSEL_ID_SLOT_BITS)):
            raise Error(String("msel store: id ", id, " is not live"))
        if self.nbytes[slot] < need:
            raise Error(String("msel store: id ", id, " holds ", self.nbytes[slot], " bytes, ", need, " read"))
        return slot

    def insert(mut self, var buf: Self.B, n: Int) -> Int:
        """A new id holding `buf` (`n` bytes), with the store's lock held by the caller: a released slot is
        reused with its generation raised (a reused id's placeholder buffer is dropped here), else one is
        appended."""
        var slot: Int
        if len(self.released) > 0:
            slot = self.released.pop()
            self.bufs[slot] = buf^
            self.nbytes[slot] = n
            self.gens[slot] += 1
        else:
            self.bufs.append(buf^)
            self.nbytes.append(n)
            self.gens.append(1)
            slot = len(self.nbytes) - 1
        var id = (self.gens[slot] << MSEL_ID_SLOT_BITS) | slot
        self.live += 1
        return id

comptime _FRAC = UInt64(0x000FFFFFFFFFFFFF)


@always_inline
def msel_valid_code(code: Int) -> Bool:
    return code >= MSEL_F32 and code <= MSEL_U8


@always_inline
def msel_itemsize(code: Int) -> Int:
    if code == MSEL_F64 or code == MSEL_I64:
        return 8
    if code == MSEL_U8:
        return 1
    return 4


@always_inline
def msel_is_int(code: Int) -> Bool:
    return code == MSEL_I32 or code == MSEL_I64 or code == MSEL_U32 or code == MSEL_U8


@always_inline
def msel_i64_to_f64_bits(v: Int64) -> UInt64:
    """The float64 word of an int64, rounded to nearest even (the C cast,
    and numpy's `astype('<f8')`), for every int64 including |v| >= 2^53."""
    if v == 0:
        return UInt64(0)
    var neg = v < 0
    var u = bitcast[DType.uint64](v)
    if neg:
        u = (~u) + UInt64(1)
    var lz = _clz64(u)
    var e = UInt64(1023 + 63 - lz)
    var m: UInt64
    if lz >= 11:
        m = u << UInt64(lz - 11)
    else:
        var drop = 11 - lz
        m = u >> UInt64(drop)
        var rem = u & ((UInt64(1) << UInt64(drop)) - UInt64(1))
        var half = UInt64(1) << UInt64(drop - 1)
        if rem > half or (rem == half and (m & UInt64(1)) == UInt64(1)):
            m += UInt64(1)
            if m == (UInt64(1) << 53):
                m >>= 1
                e += UInt64(1)
    var s = (UInt64(1) << 63) if neg else UInt64(0)
    return s | (e << 52) | (m & _FRAC)


@always_inline
def msel_load_i64(src: MutPointer[UInt8, MutAnyOrigin], code: Int, e: Int) -> Int64:
    """Element `e` of an integer buffer of dtype `code`, widened to int64
    (sign extension for int32, zero extension for uint32 and uint8)."""
    if code == MSEL_I64:
        return src.unsafe_bitcast[Int64]().unsafe_load(e)
    if code == MSEL_I32:
        return Int64(src.unsafe_bitcast[Int32]().unsafe_load(e))
    if code == MSEL_U32:
        return Int64(src.unsafe_bitcast[UInt32]().unsafe_load(e))
    return Int64(src.unsafe_load(e))


@always_inline
def msel_load_f32(src: MutPointer[UInt8, MutAnyOrigin], code: Int, e: Int) -> Float32:
    """Element `e` of a float32 or float64 buffer as float32: float32 as is,
    float64 narrowed to nearest even (`sf64_to_f32`)."""
    if code == MSEL_F32:
        return src.unsafe_bitcast[Float32]().unsafe_load(e)
    return sf64_to_f32(src.unsafe_bitcast[UInt64]().unsafe_load(e))
