# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FLOAT32 AND INT32 ARRAYS LENT ON THE DEVICE TO AN ENTRY THAT READS FLOAT64 THERE: the family computes in float64 words and
already reads a float64 array where it lies (its schema's "device_read"; core/device_lent.mojo); a session's tensor is float32
or int32. `LentWide` hands such an entry its own request with each of these arrays widened, exactly, by one launch into device
words of the call's own, so that the entry reads one form: what the call's cast makes of a host array, made where the array lies.

  var wide = LentWide(aa, na, pp, np)
  wide.array(address_slot, dtype_slot, count)     for each array the schema lends as float32 or int32
  .. the entry reads its addresses at `wide.aa` and its ints at `wide.pp` ..
  wide.keep()                                     named after the entry's last wait

A request that lends none of them is the caller's own, not copied: one test an array. The launch is on the session's context
(core/session_context.mojo), which is the one the family's own kernels run on where it reads a lent array.
CARE: once per array per call. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import dfrom_int
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.lent_operand import _launch_recast
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _TPB = 256
#: the grid's block bound (the kernel strides over the rest)
comptime _MAX_BLOCKS = 65535


def whole_wide_kernel(src: MutPointer[Int32, MutAnyOrigin], dst: MutPointer[UInt64, MutAnyOrigin], count: Int64):
    """One int32 number a thread as a float64 word, grid-stride."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(count):
        dst[unsafe_offset=i] = dfrom_int(Int(src[unsafe_offset=i]))
        i += Int(grid_dim.x) * Int(block_dim.x)


struct LentWide(Movable):
    """The request of one call with its narrow lent arrays widened (module note)."""
    #: the addresses and the ints the entry reads
    var aa: Int
    var pp: Int
    var _na: Int
    var _np: Int
    #: a copy of the two, once an array was widened
    var _a: List[Int]
    var _q: List[Int]
    var _made: List[DeviceBuffer[DType.uint64]]
    #: the session's context, asked at the first widened array of the call (core/device_lent.mojo LentAnswers' form)
    var _ctx: Optional[DeviceContext]

    def __init__(out self, aa: Int, na: Int, pp: Int, np: Int):
        self.aa = aa
        self.pp = pp
        self._na = na
        self._np = np
        self._a = List[Int]()
        self._q = List[Int]()
        self._made = List[DeviceBuffer[DType.uint64]]()
        self._ctx = Optional[DeviceContext]()

    def array(mut self, address_slot: Int, dtype_slot: Int, count: Int) raises:
        """The array of `count` numbers at address word `address_slot`, its dtype word int `dtype_slot`."""
        var word = _IntP(unsafe_from_address=self.pp)[unsafe_offset=dtype_slot]
        if not on_device(word):
            return
        var dtype = word & ~DEVICE_ARRAY_BIT
        var address = _IntP(unsafe_from_address=self.aa)[unsafe_offset=address_slot]
        if address == 0 or (dtype != MEMBER_F32 and dtype != MEMBER_I32):
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            if len(self._a) == 0:
                self._own()
            self._q[dtype_slot] = MEMBER_F64 | DEVICE_ARRAY_BIT
            if count <= 0:  # (an address that is never read)
                return
            if not self._ctx:
                self._ctx = sequence_ctx()
            var ctx = self._ctx.value().copy()
            var made = ctx.enqueue_create_buffer[DType.uint64](count)
            var to = made.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
            if dtype == MEMBER_F32:
                _launch_recast[True](ctx, address, to, count)
            else:
                ctx.enqueue_function[whole_wide_kernel](
                    MutPointer[Int32, MutAnyOrigin](unsafe_from_address=address), to, Int64(count),
                    grid_dim=max(1, min(_MAX_BLOCKS, (count + _TPB - 1) // _TPB)), block_dim=_TPB)
            self._a[address_slot] = Int(made.unsafe_ptr())
            self._made.append(made^)

    def ranked(mut self, address_slot: Int, dtype_slot: Int, rank_slot: Int) raises:
        """The same of an array whose rank is int `rank_slot`, its extents after it."""
        var q = _IntP(unsafe_from_address=self.pp)
        if not on_device(q[unsafe_offset=dtype_slot]):
            return
        var count = 1
        for k in range(q[unsafe_offset=rank_slot]):  # small-loop(the array's axes: at most 8)
            count *= q[unsafe_offset=rank_slot + 1 + k]
        self.array(address_slot, dtype_slot, count)

    def _own(mut self):
        """The request copied, a few dozen words, for the first array that is widened."""
        var a = _IntP(unsafe_from_address=self.aa)
        var q = _IntP(unsafe_from_address=self.pp)
        # (lane w1351: the two copies sized once; each grew a word at a time, an allocation and a move at each doubling)
        self._a.reserve(max(self._na, 1))
        self._q.reserve(max(self._np, 1))
        for k in range(self._na):  # small-loop(the request's addresses)
            self._a.append(a[unsafe_offset=k])
        for k in range(self._np):  # small-loop(the request's ints)
            self._q.append(q[unsafe_offset=k])
        self.aa = Int(self._a.unsafe_ptr())  # (the words do not move with the list that holds them)
        self.pp = Int(self._q.unsafe_ptr())

    def keep(self):
        """Named after the entry's last wait: the words are read until then."""
        pass
