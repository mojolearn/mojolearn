# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ANSWERS OF A scipy.optimize CALL THAT STAY ON THE DEVICE (lane w922, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d) T2, the recipe's step 5). A run writes rows: one start's or one problem's answer after another, the vectors and,
between or behind them, the few numbers the host reads (a status, a count). Of a call that was lent an array:

  row     a field made of the same words of every row (`width` of them from word `first` of a row of `stride`), gathered by one
          launch into device words the RESULT owns (core/device_lent.mojo `LentAnswers`) and published there
  numbers those words of every row brought to the host, packed first by the same launch: what the entry decides by
  give    the one wait, then the fields handed to the RESULT in the places a host call has them

A call that was lent nothing holds an empty value and downloads its rows as it did. The launches read the run's own words,
held here until the wait. CARE: once per field of a lent call. No state."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import dto_int
from core.device_lent import LentAnswers, device_view, publish_words
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_dtypes import member_dtype_bytes
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_store import ResultArray
from optimize.device import OPT_TPB, _gid, _grid
from optimize.search_run import SearchRun


def opt_rows_kernel[U: DType](src: MutPointer[Scalar[U], MutAnyOrigin], dst: MutPointer[Scalar[U], MutAnyOrigin],
                              first: Int64, width: Int64, stride: Int64, words: Int64):
    """Thread t: word t of the packed rows (row t // width, its word first + t % width)."""
    var t = _gid()
    if t >= Int(words):
        return
    var row = t // Int(width)
    dst[unsafe_offset=t] = src[unsafe_offset=Int(first) + row * Int(stride) + t - row * Int(width)]


def opt_whole_kernel[W: DType](src: MutPointer[Scalar[W], MutAnyOrigin], dst: MutPointer[Int32, MutAnyOrigin], count: Int64):
    """Thread t: the whole number a word holds (float32, or binary64 in 64 bits: lane S10e), as an int32."""
    var t = _gid()
    if t < Int(count):
        comptime if W == DType.uint64:
            dst[unsafe_offset=t] = Int32(dto_int(rebind[UInt64](src[unsafe_offset=t])))
        else:
            dst[unsafe_offset=t] = src[unsafe_offset=t].cast[DType.int32]()


def opt_rows_launch[U: DType](ctx: DeviceContext, mut src: DeviceBuffer[U], mut dst: DeviceBuffer[U], first: Int,
                              width: Int, stride: Int, count: Int) raises:
    """The one launch of `opt_rows_kernel`: `count` rows, enqueued on `ctx`. The caller holds both to its wait (`mut`: a
    launch takes the pointer of a buffer it may write, with no cast; `src` is only read)."""
    var words = width * count
    if words < 1:
        return
    comptime if MEMBER_ROUTE_COLUMN_HOST:  # (no launch is compiled in a CPU library)
        raise Error("RuntimeError: mojolearn core: rows on a device in the CPU library")
    else:
        ctx.enqueue_function[opt_rows_kernel[U]](
            src.unsafe_ptr(), dst.unsafe_ptr(), Int64(first), Int64(width), Int64(stride), Int64(words),
            grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))


struct RowAnswers(Movable):
    """The device answers of one call (module note); `there` False: a call lent nothing, whose value is never asked."""

    var there: Bool
    var made: LentAnswers
    var rows: List[DeviceBuffer[DType.float32]]  # the run's words, then the fields' views, to the wait
    var ctx: List[DeviceContext]

    def __init__(out self, there: Bool):
        self.there = there
        self.made = LentAnswers(there)
        self.rows = List[DeviceBuffer[DType.float32]]()
        self.ctx = List[DeviceContext]()

    def hold[DEVICE: Bool](mut self, run: SearchRun[DEVICE]):
        """The words of `run`, whose launches are queued: the rows `row` and `numbers` read."""
        comptime if DEVICE:
            self.rows.append(run.s.held[0].copy())
            self.ctx.append(run.ctx[0].copy())

    def row(mut self, fields: List[ResultArray], var name: String, first: Int, width: Int, stride: Int, count: Int,
            shape: List[Int]) raises:
        """The next field of the RESULT, after the host fields it has so far: float32, of `shape`."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: an answer on a device in the CPU library")
        else:
            var words = width * count
            var address = self.made.make(name^, MEMBER_F32, shape, 4 * words, len(fields))
            var view = device_view[DType.float32](self.ctx[0], address, words)
            opt_rows_launch[DType.float32](self.ctx[0], self.rows[0], view, first, width, stride, count)
            publish_words(self.ctx[0], address, words, MEMBER_F32)
            self.rows.append(view^)

    def wholes(mut self, fields: List[ResultArray], var name: String, first: Int, count: Int) raises:
        """The next field: `count` whole numbers of the rows' words from `first` on, int32."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: an answer on a device in the CPU library")
        else:
            var address = self.made.make(name^, MEMBER_I32, List[Int](length=1, fill=count), 4 * count, len(fields))
            var source = self.rows[0].create_sub_buffer[DType.float32](first, count)
            var view = device_view[DType.int32](self.ctx[0], address, count)
            self.ctx[0].enqueue_function[opt_whole_kernel[DType.float32]](
                source.unsafe_ptr(), view.unsafe_ptr(), Int64(count), grid_dim=(_grid(count), 1, 1),
                block_dim=(OPT_TPB, 1, 1))
            self.rows.append(source^)
            _ = view^  # a view: the words are the answer's own, freed after the wait at the earliest

    def numbers(mut self, first: Int, width: Int, stride: Int, count: Int) raises -> List[Float32]:
        """Words first .. first + width - 1 of every row, one row behind another, on the host; waits."""
        var words = width * count
        var home = List[Float32](length=max(words, 1), fill=Float32(0))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: rows on a device in the CPU library")
        else:
            var packed = self.ctx[0].enqueue_create_buffer[DType.float32](max(words, 1))
            opt_rows_launch[DType.float32](self.ctx[0], self.rows[0], packed, first, width, stride, count)
            self.ctx[0].enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=packed)
            self.ctx[0].synchronize()
            _ = packed^
        return home^

    def told(mut self, vectors: Int, stride: Int, count: Int) raises -> List[Float32]:
        """The rows of a kept call as its entry reads them on the host (lane w1278): `count` rows of `stride` words in
        their places, of which the first `vectors` words a row, the vectors that the RESULT keeps on the device, are
        zeros that nobody reads, and the others are the run's (`numbers`: one launch, one wait). The entry read every
        row whole before, the kept vectors among them."""
        var own = stride - vectors
        var home = self.numbers(vectors, own, stride, count)
        var words = List[Float32](length=max(stride * count, 1), fill=Float32(0))
        for t in range(count):  # driver-loop: over the rows (a start's, a problem's)
            for k in range(own):  # small-loop(one row's own words: a handful)
                words[t * stride + vectors + k] = home[t * own + k]
        return words^

    def give(mut self, mut fields: List[ResultArray]) raises:
        """The queue's one wait, then every field made here in its place. Nothing for a call lent nothing (one test)."""
        if not self.there:
            return
        self.ctx[0].synchronize()
        self.made.give_into(fields)
        self.rows.clear()


def opt_wide_row[U: DType](mut made: LentAnswers, ctx: DeviceContext, mut src: DeviceBuffer[U], fields: List[ResultArray],
                           var name: String, first: Int, width: Int, stride: Int, count: Int, shape: List[Int]) raises:
    """`RowAnswers.row` for a run of 64-bit words (U uint64: a float64 field; linprog's 'pdlp' keeps float32 words): the next
    field, made from the rows in `src`. Enqueued; the caller holds `src` to its wait, then gives `made`."""
    comptime dtype = MEMBER_F64 if U == DType.uint64 else MEMBER_F32
    var words = width * count
    var address = made.make(name^, dtype, shape, member_dtype_bytes(dtype) * words, len(fields))
    var view = device_view[U](ctx, address, words)
    opt_rows_launch[U](ctx, src, view, first, width, stride, count)
    publish_words(ctx, address, words, dtype)
    _ = view^  # a view: the words are the answer's own
