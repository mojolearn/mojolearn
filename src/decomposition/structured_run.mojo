# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RUN OF linalg's STRUCTURED SOLVES, QR UPDATES, SPECIAL MATRICES AND STRUCTURE TESTS (lane w746a, 2026-12-23) on the
host column and on this library's GPU, through the one body decomposition/structured_cells.mojo. Every unit is a function
of that file, called by the host's tasks and by the kernels alike, so every column makes the same words.

THE GPU. An entry, a row or a line is one thread of one launch over the whole stack (`sgk_`, `bdk_`, `sfk_`, `suk_`).
Pascal's triangle is one launch per wave. A CHAIN (a banded factorization or substitution, Levinson's recursion, the
rotations of a QR update) is one team of ST_TEAM threads per system, right-hand side or matrix: the team walks the steps,
shares each phase's units and meets at a barrier after it (`tmk_kernel`), ST_STEPS steps a launch, so no launch, wait or
host read is paid per step. One upload of the inputs, one download of the answers with the failure words beside them;
qr_insert of a column into an economic Q reads one word per column, whether the column lies in Q's span.
THE HOST COLUMN. Rows, entries and lines are split over the cores; one long chain splits a phase whose work is worth it.

CARE: once per call. A caller's lists are read through their addresses until the run's last wait: the caller names them
after it. No state: a second binary compiling this file holds nothing; the device context is the tridiagonal functions'
(decomposition/tridiag_fn_run.mojo TD_CTX_SLOT)."""
from std.memory import bitcast, unsafe_memcpy, unsafe_memset_zero
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, dcanon, deq, dfrom_int, dmul, dneg, dto_f32, dw
from core.device_lent import answer_land, answer_words, device_answer_end, device_view, device_words_copy, lent_words
from core.fn_entry_kit import FN_C64, FN_F32, FN_F64, FN_I32, FN_I64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.lent_operand import _launch_recast
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.structured_cells import (
    BD_AT, BD_WORDS, PA_SYMMETRIC, SF_INVHILBERT_WHOLE, ST_BAND, ST_FAILED, StIntPtr, StPtr, SU_ADD_ROW,
    SU_BAND_IN, SU_CHUNK, SU_DOT_FOLD, SU_DOT_PART, SU_FINISH_Q, SU_FINISH_R, SU_LENGTH, SU_LESS, SU_LINE_IN, SU_OPEN,
    SU_OUTSIDE, SU_PUT_COLUMN, SU_PUT_ROW, SU_PUT_SIZE, SU_RESIZE, SU_REST, SU_SCALE, SU_SIGN, SU_SQUARE_PART, SU_UNIT,
    TM_BAND_CHOLESKY, TM_BAND_LU, TM_CHOLESKY_SOLVE, TM_FULL_LU, TM_LEVINSON, TM_LU_SOLVE, TM_RESTORE, TM_TURN_COLUMN,
    TM_TURN_NEW, TM_TURN_ROW, TM_TURN_W, bd_block, bd_line, cr_value, cr_vector, lv_words, pa_out_word, pa_units, pa_wave_unit, pa_waves,
    sf_first, sf_second, sf_word, sg_line, sg_word, ss_band_unit, ss_parts, ss_symmetric_unit, su_chunks, su_unit, tm_count, tm_phases,
    tm_steps, tm_unit, tm_where, tm_words,
)
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import F32Ptr, I32Ptr
from core.block_barrier import team_barrier as dev_barrier

#: The threads of a team, and the steps it takes in one launch (a launch stays short of a display GPU's time limit)
comptime ST_TEAM = 64
comptime ST_STEPS = 256
#: Float64 operations of a phase below which the host does not look for a second core
comptime ST_HOST_PHASE = 32768


# ---------------------------------------------------------------- the words of a run


struct StWords[T: DType, DEVICE: Bool](Movable):
    """`count` words of the run on its own column: a list on the host, a buffer on the GPU (held[0]; after it the views of
    its partial copies). A GPU buffer is named after the wait that ends its last launch (`keep`)."""
    var count: Int
    var host: List[Scalar[Self.T]]
    var held: List[DeviceBuffer[Self.T]]

    def __init__(out self, count: Int, address: Int = 0, zeros: Bool = True) raises:
        """The words at `address` (borrowed until the run's wait), or zeros (zeros False: words the caller loads or a
        launch writes before any is read)."""
        self.count = max(count, 1)
        self.host = List[Scalar[Self.T]]()
        self.held = List[DeviceBuffer[Self.T]]()
        var given = address != 0 and count > 0
        comptime if Self.DEVICE:
            var ctx = process_ctx[TD_CTX_SLOT]()
            self.held.append(ctx.enqueue_create_buffer[Self.T](self.count))
            if zeros and not given:
                self.held[0].enqueue_fill(Scalar[Self.T](0))
        else:
            if zeros and not given:
                self.host = List[Scalar[Self.T]](length=self.count, fill=Scalar[Self.T](0))
            else:
                self.host = List[Scalar[Self.T]](unsafe_uninit_length=self.count)
        if given:
            self.load(address, count)

    def __init__(out self, words: DeviceBuffer[Self.T]):
        """A GPU run's words that are a buffer already (lane w910a: a lent array's, `StNumbers`): the run may write them."""
        self.count = len(words)
        self.host = List[Scalar[Self.T]]()
        self.held = List[DeviceBuffer[Self.T]]()
        self.held.append(words)

    def load(mut self, address: Int, count: Int, offset: Int = 0) raises:
        """`count` words from `address` (borrowed until the run's wait on the GPU) to the words from `offset` on."""
        var src = MutPointer[Scalar[Self.T], MutUntrackedOrigin](unsafe_from_address=address)
        comptime if Self.DEVICE:
            self.load_on(process_ctx[TD_CTX_SLOT](), src, count, offset)
        else:
            var dst = MutPointer[Scalar[Self.T], MutUntrackedOrigin](unsafe_from_address=Int(self.host.unsafe_ptr()))
            unsafe_memcpy(dest=dst.unsafe_offset(offset), src=src, count=count)

    def load_on(mut self, ctx: DeviceContext, src: MutPointer[Scalar[Self.T], MutUntrackedOrigin], count: Int,
                offset: Int = 0) raises:
        """`load` of a GPU's words through the run's context, for a caller that holds it."""
        if count == self.count:
            ctx.enqueue_copy(dst_buf=self.held[0], src_ptr=src)
            return
        var part = self.held[0].create_sub_buffer[Self.T](offset, count)
        ctx.enqueue_copy(dst_buf=part, src_ptr=src)
        self.held.append(part^)

    def load_from(mut self, address: Int, count: Int, offset: Int, there: Bool) raises:
        """`load`, or (there, a GPU's run) `count` words at device `address`, by one device copy."""
        comptime if Self.DEVICE:
            if there:
                var ctx = process_ctx[TD_CTX_SLOT]()
                var theirs = device_view[Self.T](ctx, address, count)
                var part = self.held[0].create_sub_buffer[Self.T](offset, count)
                ctx.enqueue_copy(dst_buf=part, src_buf=theirs)
                self.held.append(part^)
                _ = theirs^  # a view: its owner keeps the words past the call
                return
        self.load(address, count, offset)

    @always_inline
    def at(self) -> MutPointer[Scalar[Self.T], MutAnyOrigin]:
        comptime if Self.DEVICE:
            return self.held[0].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        else:
            return self.host.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    def store(mut self, address: Int, count: Int) raises:
        """The first `count` words to `address` (there after the run's wait)."""
        var dst = MutPointer[Scalar[Self.T], MutUntrackedOrigin](unsafe_from_address=address)
        comptime if Self.DEVICE:
            var ctx = process_ctx[TD_CTX_SLOT]()
            if count == self.count:
                ctx.enqueue_copy(dst_ptr=dst, src_buf=self.held[0])
                return
            var part = self.held[0].create_sub_buffer[Self.T](0, count)
            ctx.enqueue_copy(dst_ptr=dst, src_buf=part)
            self.held.append(part^)
        else:
            var src = MutPointer[Scalar[Self.T], MutUntrackedOrigin](unsafe_from_address=Int(self.host.unsafe_ptr()))
            unsafe_memcpy(dest=dst, src=src, count=count)

    def keep(self):
        """Named after the wait."""
        pass


def st_wait[DEVICE: Bool]() raises:
    """The end of the queued launches and copies."""
    comptime if DEVICE:
        process_ctx[TD_CTX_SLOT]().synchronize()


# ---------------------------------------------------------------- the numbers of a call's arrays (lane w910a)
#
# The runs take a call's arrays as float64 words. `StNumbers` holds them where the array lies: a host list (the entry's one
# conversion), or, for an array lent on the device, a buffer of the run's own made there by one launch or one device copy.
# A run takes that buffer as its words, so nothing of a lent array crosses. A GPU's runs keep what one hands to the next
# (the real forms of a complex system) the same way. A host array pays one Bool test at its upload.


struct StNumbers[DEVICE: Bool](Movable):
    """`count` float64 words: `host`'s, or `held[0]`'s on the GPU."""
    var count: Int
    var host: List[Float64]
    var held: List[DeviceBuffer[DType.uint64]]

    def __init__(out self, var host: List[Float64]):
        self.count = len(host)
        self.host = host^
        self.held = List[DeviceBuffer[DType.uint64]]()

    def __init__(out self, words: DeviceBuffer[DType.uint64], count: Int):
        self.count = count
        self.host = List[Float64]()
        self.held = List[DeviceBuffer[DType.uint64]]()
        self.held.append(words)

    @staticmethod
    def room(count: Int) raises -> Self:
        """`count` words that a run writes and another reads: on the run's column."""
        comptime if Self.DEVICE:
            return Self(process_ctx[TD_CTX_SLOT]().enqueue_create_buffer[DType.uint64](max(count, 1)), count)
        else:
            return Self(List[Float64](length=max(count, 1), fill=Float64(0.0)))

    @always_inline
    def there(self) -> Bool:
        return Self.DEVICE and len(self.held) > 0

    @always_inline
    def address(self) -> Int:
        """The words' address on the side they lie."""
        return Int(self.held[0].unsafe_ptr()) if self.there() else Int(self.host.unsafe_ptr())

    def words(self) raises -> StWords[DType.uint64, Self.DEVICE]:
        """The numbers as a run's words: the one upload, or the buffer itself."""
        if self.there():
            return StWords[DType.uint64, Self.DEVICE](self.held[0])
        return StWords[DType.uint64, Self.DEVICE](self.count, self.address())

    def into(self, mut dst: StWords[DType.uint64, Self.DEVICE], count: Int, first: Int = 0) raises:
        """`count` of the words from `first` on to the first words of `dst`; the caller keeps both to its wait."""
        comptime if Self.DEVICE:
            if self.there():
                var theirs = self.held[0].create_sub_buffer[DType.uint64](first, count)
                var own = dst.held[0].create_sub_buffer[DType.uint64](0, count)
                process_ctx[TD_CTX_SLOT]().enqueue_copy(dst_buf=own, src_buf=theirs)
                dst.held.append(own^)
                dst.held.append(theirs^)
                return
        dst.load(self.address() + 8 * first, count)

    def keep(self):
        """Named after the wait."""
        pass


comptime _TWO_TO_32 = dw(4294967296.0)


def stk_whole_kernel[T: DType](src: MutPointer[Scalar[T], MutAnyOrigin], dst: StPtr, total: Int64):
    """A whole number a thread, as the nearest float64 (ties to even): the sum of its two halves, each exact, rounds once."""
    var t = _gid()
    if t < Int(total):
        var i = Int(src.unsafe_load(t))
        dst.unsafe_store(t, dadd(dmul(dfrom_int(i >> 32), _TWO_TO_32), dfrom_int(i & 0xFFFFFFFF)))


def stk_pairs_kernel[COMPLEX: Bool](src: StPtr, dst: StPtr, conjugate: Int32, total: Int64):
    """A (re, im) pair a thread: a real number with a zero, or a complex one or its conjugate."""
    var t = _gid()
    if t < Int(total):
        comptime if COMPLEX:
            var im = src.unsafe_load(2 * t + 1)
            dst.unsafe_store(2 * t, src.unsafe_load(2 * t))
            dst.unsafe_store(2 * t + 1, dneg(im) if conjugate != Int32(0) else im)
        else:
            dst.unsafe_store(2 * t, src.unsafe_load(t))
            dst.unsafe_store(2 * t + 1, D64_ZERO)


def stk_lines_kernel(src: StPtr, dst: StPtr, parts: Int64, length: Int64, first: Int64, step: Int64, total: Int64):
    """Word (k, i) of the vectors of an update, each number `parts` words: number k first + i step of the array."""
    var t = _gid()
    if t < Int(total):
        var number = t // Int(parts)
        var k = number // Int(length)
        var from_at = k * Int(first) + (number - k * Int(length)) * Int(step)
        dst.unsafe_store(t, src.unsafe_load(from_at * Int(parts) + t - number * Int(parts)))


def stk_zero_kernel(src: StPtr, found: I32Ptr, width: Int64, parts: Int64, total: Int64):
    """found[0] = 1 when the first number (parts words) of a line of `width` words is zero; only 1 is ever stored."""
    var t = _gid()
    if t < Int(total):
        var at = t * Int(width)
        if deq(src.unsafe_load(at), D64_ZERO) and (parts == 1 or deq(src.unsafe_load(at + 1), D64_ZERO)):
            found.unsafe_store(0, Int32(1))


@always_inline
def _words_of(buf: DeviceBuffer[DType.uint64]) -> StPtr:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def st_widened[DEVICE: Bool](address: Int, dtype: Int, count: Int) raises -> StNumbers[DEVICE]:
    """The `count` >= 1 words of a float32, float64, int32 or int64 array lent at device `address`, as float64 words of the
    run's own: what the entry's `_wide` makes of a host array. Enqueued: the caller of the function owns the array past it."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    var made = ctx.enqueue_create_buffer[DType.uint64](count)
    if dtype == FN_F32:
        _launch_recast[True](ctx, address, _words_of(made), count)
    elif dtype == FN_F64:
        var theirs = device_view[DType.uint64](ctx, address, count)
        ctx.enqueue_copy(dst_buf=made, src_buf=theirs)
        _ = theirs^  # a view: its owner keeps the words past the call
    elif dtype == FN_I32:
        ctx.enqueue_function[stk_whole_kernel[DType.int32]](
            I32Ptr(unsafe_from_address=address), _words_of(made), Int64(count), grid_dim=_grid(count), block_dim=GE_TPB)
    elif dtype == FN_I64:
        ctx.enqueue_function[stk_whole_kernel[DType.int64]](
            MutPointer[Int64, MutAnyOrigin](unsafe_from_address=address), _words_of(made), Int64(count),
            grid_dim=_grid(count), block_dim=GE_TPB)
    else:
        raise Error("TypeError: mojolearn.linalg: an array of dtype code " + String(dtype) + " is not a real array")
    return StNumbers[DEVICE](made, count)


def st_paired[DEVICE: Bool](address: Int, dtype: Int, count: Int, complex: Bool, conjugate: Bool) raises \
        -> StNumbers[DEVICE]:
    """The `count` >= 1 numbers of an array lent at device `address` (or their conjugates) as (re, im) pairs: what the
    entry's `_pairs` makes of a host array."""
    var given = List[StNumbers[DEVICE]]()
    if complex:
        given.append(st_widened[DEVICE](address, FN_F32 if dtype == FN_C64 else FN_F64, 2 * count))
        if not conjugate:
            return given.pop()
    else:
        given.append(st_widened[DEVICE](address, dtype, count))
    var ctx = process_ctx[TD_CTX_SLOT]()
    var made = ctx.enqueue_create_buffer[DType.uint64](2 * count)
    if complex:
        ctx.enqueue_function[stk_pairs_kernel[True]](_words_of(given[0].held[0]), _words_of(made),
                                                     Int32(1 if conjugate else 0), Int64(count), grid_dim=_grid(count),
                                                     block_dim=GE_TPB)
    else:
        ctx.enqueue_function[stk_pairs_kernel[False]](_words_of(given[0].held[0]), _words_of(made), Int32(0), Int64(count),
                                                      grid_dim=_grid(count), block_dim=GE_TPB)
    ctx.synchronize()
    _ = given^  # read by the launch the wait ended
    return StNumbers[DEVICE](made, 2 * count)


def st_lines[DEVICE: Bool](x: StNumbers[DEVICE], parts: Int, count: Int, length: Int, first: Int, step: Int) raises \
        -> StNumbers[DEVICE]:
    """The `count` vectors of `length` numbers (parts words each) of the array x on the device, one after another: number i of
    vector k is number k first + i step of x."""
    var total = count * length * parts
    var ctx = process_ctx[TD_CTX_SLOT]()
    var made = ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
    if total > 0:
        ctx.enqueue_function[stk_lines_kernel](_words_of(x.held[0]), _words_of(made), Int64(parts), Int64(length),
                                               Int64(first), Int64(step), Int64(total), grid_dim=_grid(total),
                                               block_dim=GE_TPB)
        ctx.synchronize()  # (x is the caller's temporary)
    return StNumbers[DEVICE](made, total)


def st_zero_lead[DEVICE: Bool](x: StNumbers[DEVICE], lines: Int, width: Int, parts: Int) raises -> Bool:
    """Whether the first number of one of the `lines` lines of `width` words of x, on the device, is zero. Waits."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    var found = StWords[DType.int32, True](1)
    ctx.enqueue_function[stk_zero_kernel](_words_of(x.held[0]), found.at(), Int64(width), Int64(parts), Int64(lines),
                                          grid_dim=_grid(lines), block_dim=GE_TPB)
    var home = List[Int32](length=1, fill=Int32(0))
    found.store(_i32_at(home), 1)
    ctx.synchronize()
    found.keep()
    return home[0] != Int32(0)


def st_narrowed[DEVICE: Bool, //](x: StNumbers[DEVICE]) raises -> DeviceBuffer[DType.uint64]:
    """The (re, im) pairs of x, on the device, as complex64 numbers of one 8 byte word each, every part rounded once."""
    var ctx = process_ctx[TD_CTX_SLOT]()
    var made = ctx.enqueue_create_buffer[DType.uint64](max(x.count // 2, 1))
    if x.count > 0:
        _launch_recast[False](ctx, x.address(), _words_of(made), x.count)
    return made^


@always_inline
def _published[T: DType](w: D64) -> Scalar[T]:
    """A float64 word as the answer's word: rounded once to float32 (T uint32), or itself; one NaN."""
    comptime if T == DType.uint32:
        return bitcast[DType.uint32](dto_f32(dcanon(w))).cast[T]()
    else:
        return dcanon(w).cast[T]()


def _i32_at(words: List[Int32]) -> Int:
    return Int(words.unsafe_ptr())


# ---------------------------------------------------------------- copied entries


def sgk_kernel[OP: Int, T: DType](a: MutPointer[Scalar[T], MutAnyOrigin], b: MutPointer[Scalar[T], MutAnyOrigin],
                                  ao: I32Ptr, bo: I32Ptr, dst: MutPointer[Scalar[T], MutAnyOrigin], rows: Int64,
                                  cols: Int64, na: Int64, nb: Int64, shift: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var r = t // Int(cols)
        var k = r // Int(rows)
        dst.unsafe_store(t, sg_word[OP, T](r - k * Int(rows), t - r * Int(cols), sg_line[T](k, a, ao, Int(na)),
                                           sg_line[T](k, b, bo, Int(nb)), Int(na), Int(nb), Int(shift)))


def sg_run[OP: Int, T: DType, DEVICE: Bool](a_at: Int, a_lines: Int, na: Int, b_at: Int, b_lines: Int, nb: Int,
                                            a_of: List[Int32], b_of: List[Int32], rows: Int, cols: Int, shift: Int,
                                            dst: Int, there: Int = 0, form: Int = FN_I64) raises:
    """The stack of len(a_of) matrices of `sg_word` (a's a_lines lines of na words at a_at, b's at b_at; nb 0: no b) at
    dst. there (lane w910a, a GPU's run): bit 0 a's words, bit 1 b's lie on the device, bit 2 dst is the answer's own device
    memory, its words numbers of MEMBER dtype `form` one a word."""
    var items = len(a_of)
    var total = items * rows * cols
    if total == 0:
        return
    comptime P = MutPointer[Scalar[T], MutAnyOrigin]
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var ab = StWords[T, True](lent_words[T](ctx, a_at, a_lines * na, there & 1 != 0))
        var bb = StWords[T, True](lent_words[T](ctx, b_at, b_lines * nb, there & 2 != 0))
        var ao = StWords[DType.int32, True](items, _i32_at(a_of))
        var bo = StWords[DType.int32, True](len(b_of), _i32_at(b_of))
        var db = answer_words[T](ctx, dst, total, there & 4 != 0)
        var dp = db.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[sgk_kernel[OP, T]](ab.at(), bb.at(), ao.at(), bo.at(), dp, Int64(rows), Int64(cols),
                                                Int64(na), Int64(nb), Int64(shift), Int64(total), grid_dim=_grid(total),
                                                block_dim=GE_TPB)
        answer_land(ctx, db, dst, total, there & 4 != 0, form)
        ctx.synchronize()
        ab.keep()
        bb.keep()
        ao.keep()
        bo.keep()
        _ = db^
    else:
        var a = P(unsafe_from_address=a_at)
        var b = P(unsafe_from_address=b_at if nb > 0 else a_at)
        var ao = I32Ptr(unsafe_from_address=_i32_at(a_of))
        var bo = I32Ptr(unsafe_from_address=_i32_at(b_of))
        var dp = P(unsafe_from_address=dst)

        def row(r: Int) {imm a, imm b, imm ao, imm bo, imm dp, imm rows, imm cols, imm na, imm nb, imm shift}:
            var k = r // rows
            var line = sg_line[T](k, a, ao, na)
            var other = sg_line[T](k, b, bo, nb)
            for j in range(cols):  # parallel: this task's row
                dp.unsafe_store(r * cols + j, sg_word[OP, T](r - k * rows, j, line, other, na, nb, shift))

        host_parallelize(row, items * rows, total)
    _ = len(a_of)  # read through their pointers above
    _ = len(b_of)


def bdk_kernel[T: DType](src: MutPointer[Scalar[T], MutAnyOrigin], table: StIntPtr, items: I32Ptr,
                         dst: MutPointer[Scalar[T], MutAnyOrigin], blocks: Int64, rows: Int64, cols: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var r = t // Int(cols)
        var k = r // Int(rows)
        var i = r - k * Int(rows)
        var line = bd_line(bd_block(i, table, Int(blocks)), k, i, table, items, Int(blocks))
        var c = t - r * Int(cols) - Int(line[0])
        var v = Scalar[T](0)
        if c >= 0 and c < Int(line[1]):
            v = src.unsafe_load(Int(line[2]) + c)
        dst.unsafe_store(t, v)


def bd_run[T: DType, DEVICE: Bool](srcs: List[Int], sizes: List[Int], words: Int, table: List[Int64], items: List[Int32],
                                   stack: Int, rows: Int, cols: Int, dst: Int, there: List[Bool], form: Int) raises:
    """block_diag: block b's sizes[b] words at srcs[b] (read there: one upload a block on the GPU, no copy that joins them
    first), `words` of them all, `table` BD_WORDS words a block, items[k blocks + b] the matrix of block b's stack that
    matrix k of the answer holds. there (lane w910a, a GPU's run; empty: a call given host arrays): srcs[b] is device memory,
    and dst the answer's own, its words numbers of MEMBER dtype `form` one a word."""
    var total = stack * rows * cols
    if total == 0:
        return
    var blocks = len(table) // BD_WORDS
    comptime P = MutPointer[Scalar[T], MutAnyOrigin]
    var sb = StWords[T, DEVICE](words, 0, False)
    if len(there) == 0:
        for k in range(blocks):  # driver-loop: over the call's blocks, one copy each
            if sizes[k] > 0:
                sb.load(srcs[k], sizes[k], Int(table[k * BD_WORDS + BD_AT]))
    else:
        for k in range(blocks):  # driver-loop: over the blocks of a call given one on the device, one copy each
            if sizes[k] > 0:
                sb.load_from(srcs[k], sizes[k], Int(table[k * BD_WORDS + BD_AT]), there[k])
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var stays = len(there) > 0
        var tb = StWords[DType.int64, True](len(table), Int(table.unsafe_ptr()))
        var ib = StWords[DType.int32, True](len(items), _i32_at(items))
        var db = answer_words[T](ctx, dst, total, stays)
        var dp = db.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[bdk_kernel[T]](sb.at(), tb.at(), ib.at(), dp, Int64(blocks), Int64(rows), Int64(cols),
                                            Int64(total), grid_dim=_grid(total), block_dim=GE_TPB)
        answer_land(ctx, db, dst, total, stays, form)
        ctx.synchronize()
        tb.keep()
        ib.keep()
        _ = db^
    else:
        var sp = sb.at()
        var tp = StIntPtr(unsafe_from_address=Int(table.unsafe_ptr()))
        var ip = I32Ptr(unsafe_from_address=_i32_at(items))
        var dp = P(unsafe_from_address=dst)

        def row(r: Int) {imm sp, imm tp, imm ip, imm dp, imm blocks, imm rows, imm cols}:
            var k = r // rows
            var i = r - k * rows
            var line = bd_line(bd_block(i, tp, blocks), k, i, tp, ip, blocks)
            # this task's row: zeros, the block's words, zeros
            var to = dp.unsafe_offset(r * cols)
            var first = Int(line[0])
            var after = min(first + Int(line[1]), cols)
            unsafe_memset_zero(to, first)
            unsafe_memcpy(dest=to.unsafe_offset(first), src=sp.unsafe_offset(Int(line[2])), count=after - first)
            unsafe_memset_zero(to.unsafe_offset(after), cols - after)

        host_parallelize(row, stack * rows, total)
    sb.keep()
    _ = len(table)  # read through their pointers above
    _ = len(items)


# ---------------------------------------------------------------- formulas


@always_inline
def _formula[OP: Int, T: DType](i: Int, j: Int, line: StPtr, other: StPtr, p0: Int, p1: Int) -> Scalar[T]:
    comptime if OP == SF_INVHILBERT_WHOLE:
        return sf_word[OP](i, j, line, other, p0, p1).cast[T]()
    else:
        return _published[T](sf_word[OP](i, j, line, other, p0, p1))


def sfk_kernel[OP: Int, T: DType](a: StPtr, b: StPtr, ao: I32Ptr, bo: I32Ptr, dst: MutPointer[Scalar[T], MutAnyOrigin],
                                  rows: Int64, cols: Int64, p0: Int64, p1: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var r = t // Int(cols)
        var k = r // Int(rows)
        var i = r - k * Int(rows)
        dst.unsafe_store(t, _formula[OP, T](i, t - r * Int(cols), sf_first[OP](k, i, a, ao, Int(p0), Int(p1)),
                                            sf_second[OP](k, i, b, bo, Int(p0), Int(p1)), Int(p0), Int(p1)))


def sf_run[OP: Int, T: DType, DEVICE: Bool](x: StNumbers[DEVICE], y: StNumbers[DEVICE], a_of: List[Int32],
                                            b_of: List[Int32], rows: Int, cols: Int, p0: Int, p1: Int, work: Int,
                                            dst: Int, there: Bool = False, whole: Bool = False) raises:
    """The stack of len(a_of) matrices of `sf_word` at dst, float32 (T uint32) or 8 byte words, of the numbers x and y (no
    words: none). work: about how many operations an entry takes. there (lane w910a): dst is the answer's own device memory,
    float32 or float64, or (whole) int64, whose words are not published as numbers' are."""
    var items = len(a_of)
    var total = items * rows * cols
    if total == 0:
        return
    var ab = x.words()
    var bb = y.words()
    var aw = StWords[DType.int32, DEVICE](items, _i32_at(a_of))
    var bw = StWords[DType.int32, DEVICE](len(b_of), _i32_at(b_of))
    var a = ab.at()
    var b = bb.at()
    var ao = aw.at()
    var bo = bw.at()
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var db = answer_words[T](ctx, dst, total, there)
        var dp = db.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[sfk_kernel[OP, T]](a, b, ao, bo, dp, Int64(rows), Int64(cols), Int64(p0), Int64(p1),
                                                Int64(total), grid_dim=_grid(total), block_dim=GE_TPB)
        answer_land(ctx, db, dst, total, there, FN_I64 if whole else (FN_F32 if T == DType.uint32 else FN_F64))
        ctx.synchronize()
        _ = db^
    else:
        var dp = MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=dst)

        def row(r: Int) {imm a, imm b, imm ao, imm bo, imm dp, imm rows, imm cols, imm p0, imm p1}:
            var k = r // rows
            var i = r - k * rows
            var line = sf_first[OP](k, i, a, ao, p0, p1)
            var other = sf_second[OP](k, i, b, bo, p0, p1)
            for j in range(cols):  # parallel: this task's row
                dp.unsafe_store(r * cols + j, _formula[OP, T](i, j, line, other, p0, p1))

        host_parallelize(row, items * rows, total * work)
    ab.keep()
    bb.keep()
    aw.keep()
    bw.keep()
    _ = len(a_of)  # read through their pointers above
    _ = len(b_of)


# ---------------------------------------------------------------- Pascal's matrices


def pak_wave_kernel[WHOLE: Bool](p: StPtr, d: Int64, n: Int64, symmetric: Int32, units: Int64):
    var t = _gid()
    if t < Int(units):
        pa_wave_unit[WHOLE](t, Int(d), Int(n), symmetric != Int32(0), p)


def pak_out_kernel[WHOLE: Bool](low: StPtr, dst: StPtr, n: Int64, kind: Int32, inverse: Int32, total: Int64):
    var t = _gid()
    if t < Int(total):
        var i = t // Int(n)
        dst.unsafe_store(t, pa_out_word[WHOLE](i, t - i * Int(n), Int(n), Int(kind), inverse != Int32(0), low))


def pa_run[WHOLE: Bool, DEVICE: Bool](n: Int, kind: Int, inverse: Bool, dst: Int, there: Bool = False) raises:
    """Pascal's matrix of order n >= 1 or its inverse, int64 (WHOLE) or float64, at dst (there: the answer's own device
    memory): the triangle by waves, then (not for the symmetric matrix itself) one pass for the answer."""
    var direct = kind == PA_SYMMETRIC and not inverse
    var cells = n * n
    var words = StWords[DType.uint64, DEVICE](cells)
    var p = words.at()
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        for d in range(pa_waves(n, direct)):  # driver-loop: over the waves (each reads the ones before it)
            var units = pa_units(d, n, direct)
            ctx.enqueue_function[pak_wave_kernel[WHOLE]](p, Int64(d), Int64(n), Int32(1 if direct else 0), Int64(units),
                                                         grid_dim=_grid(units), block_dim=GE_TPB)
    else:
        for d in range(pa_waves(n, direct)):  # driver-loop: over the waves (each reads the ones before it)
            var units = pa_units(d, n, direct)
            var tasks = host_predict_task_count_work(units, units)
            var chunk = host_predict_chunk(units, tasks)

            def entries(u: Int) {imm p, imm d, imm n, imm direct, imm units, imm chunk}:
                for t in range(u * chunk, min((u + 1) * chunk, units)):  # parallel: this task's entries of the wave
                    pa_wave_unit[WHOLE](t, d, n, direct, p)

            host_parallelize(entries, tasks, units)
    comptime if DEVICE:
        if there:
            var ctx = process_ctx[TD_CTX_SLOT]()
            var form = FN_I64 if WHOLE else FN_F64
            if direct:
                device_words_copy(ctx, dst, Int(p), cells, form)
            else:
                ctx.enqueue_function[pak_out_kernel[WHOLE]](p, StPtr(unsafe_from_address=dst), Int64(n), Int32(kind),
                                                            Int32(1 if inverse else 0), Int64(cells), grid_dim=_grid(cells),
                                                            block_dim=GE_TPB)
                device_answer_end(ctx, dst, cells, form)
            words.keep()  # read by the launch the wait ended
            return
    if direct:
        words.store(dst, cells)
        st_wait[DEVICE]()
        words.keep()
        return
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var made = StWords[DType.uint64, True](cells)
        ctx.enqueue_function[pak_out_kernel[WHOLE]](p, made.at(), Int64(n), Int32(kind), Int32(1 if inverse else 0),
                                                    Int64(cells), grid_dim=_grid(cells), block_dim=GE_TPB)
        made.store(dst, cells)
        ctx.synchronize()
        made.keep()
    else:
        var dp = StPtr(unsafe_from_address=dst)

        def row(i: Int) {imm p, imm dp, imm n, imm kind, imm inverse}:
            for j in range(n):  # parallel: this task's row
                dp.unsafe_store(i * n + j, pa_out_word[WHOLE](i, j, n, kind, inverse, p))

        host_parallelize(row, n, 2 * cells * (n if kind == PA_SYMMETRIC else 1))
    words.keep()


# ---------------------------------------------------------------- cdf2rdf


def crk_kernel(w: MutPointer[UInt32, MutAnyOrigin], v: F32Ptr, other: I32Ptr, wr: MutPointer[UInt32, MutAnyOrigin],
               vr: F32Ptr, n: Int64, w_step: Int64, v_step: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var r = t // Int(n)
        var j = t - r * Int(n)
        var base = (r // Int(n)) * Int(n)
        wr.unsafe_store(t, cr_value(r, j, base, w, Int(w_step), other))
        vr.unsafe_store(t, cr_vector(r, j, base, Int(n), v, Int(v_step), other))


def cr_run[DEVICE: Bool](w: Int, w_step: Int, v: Int, v_step: Int, other: List[Int32], n: Int, wr: Int, vr: Int,
                         there: Int = 0) raises:
    """The real forms of len(other) / n matrices of order n: other[r] is the partner of eigenvalue r in its matrix (itself
    for a real one). there (lane w910a, a GPU's run): bit 0 w's words, bit 1 v's lie on the device; not 0: wr and vr are the
    answers' own device memory."""
    var lines = len(other)
    var total = lines * n
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var stays = there != 0
        var wb = StWords[DType.uint32, True](lent_words[DType.uint32](ctx, w, w_step * lines, there & 1 != 0))
        var vb = StWords[DType.float32, True](lent_words[DType.float32](ctx, v, v_step * total, there & 2 != 0))
        var ob = StWords[DType.int32, True](lines, _i32_at(other))
        var wo = StWords[DType.uint32, True](answer_words[DType.uint32](ctx, wr, total, stays))
        var vo = StWords[DType.float32, True](answer_words[DType.float32](ctx, vr, total, stays))
        ctx.enqueue_function[crk_kernel](wb.at(), vb.at(), ob.at(), wo.at(), vo.at(), Int64(n), Int64(w_step),
                                         Int64(v_step), Int64(total), grid_dim=_grid(total), block_dim=GE_TPB)
        answer_land(ctx, wo.held[0], wr, total, stays, FN_F32)
        answer_land(ctx, vo.held[0], vr, total, stays, FN_F32)
        ctx.synchronize()
        wb.keep()
        vb.keep()
        ob.keep()
        wo.keep()
        vo.keep()
    else:
        var wp = MutPointer[UInt32, MutAnyOrigin](unsafe_from_address=w)
        var vp = F32Ptr(unsafe_from_address=v)
        var op = I32Ptr(unsafe_from_address=_i32_at(other))
        var wo = MutPointer[UInt32, MutAnyOrigin](unsafe_from_address=wr)
        var vo = F32Ptr(unsafe_from_address=vr)

        def row(r: Int) {imm wp, imm vp, imm op, imm wo, imm vo, imm n, imm w_step, imm v_step}:
            var base = (r // n) * n
            for j in range(n):  # parallel: this task's row
                wo.unsafe_store(r * n + j, cr_value(r, j, base, wp, w_step, op))
                vo.unsafe_store(r * n + j, cr_vector(r, j, base, n, vp, v_step, op))

        host_parallelize(row, lines, 4 * total)
    _ = len(other)  # read through its pointer above


# ---------------------------------------------------------------- the structure tests


def ssk_band_kernel[DT: Int, T: DType](a: MutPointer[Scalar[T], MutAnyOrigin], lows: I32Ptr, highs: I32Ptr, rows: Int64,
                                       cols: Int64):
    var i = _gid()
    if i < Int(rows):
        ss_band_unit[DT, T](i, a, Int(cols), lows, highs)


def ss_band_run[DT: Int, T: DType, DEVICE: Bool](a: Int, rows: Int, cols: Int, mut lower: Int, mut upper: Int,
                                                 there: Bool = False) raises:
    """The largest i - j and j - i of an entry that is not zero: one unit per row, then the largest of the rows' words. there
    (lane w910a, a GPU's run): the matrix lies on the device."""
    comptime width = ss_parts[DT]()
    var lows = List[Int32](length=rows, fill=Int32(0))
    var highs = List[Int32](length=rows, fill=Int32(0))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var ab = StWords[T, True](lent_words[T](ctx, a, width * rows * cols, there))
        var lb = StWords[DType.int32, True](rows)
        var hb = StWords[DType.int32, True](rows)
        ctx.enqueue_function[ssk_band_kernel[DT, T]](ab.at(), lb.at(), hb.at(), Int64(rows), Int64(cols),
                                                     grid_dim=_grid(rows), block_dim=GE_TPB)
        lb.store(_i32_at(lows), rows)
        hb.store(_i32_at(highs), rows)
        ctx.synchronize()
        ab.keep()
        lb.keep()
        hb.keep()
    else:
        var ap = MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=a)
        var lp = I32Ptr(unsafe_from_address=_i32_at(lows))
        var hp = I32Ptr(unsafe_from_address=_i32_at(highs))

        def row(i: Int) {imm ap, imm lp, imm hp, imm cols}:
            ss_band_unit[DT, T](i, ap, cols, lp, hp)

        host_parallelize(row, rows, rows * cols)
    lower = 0
    upper = 0
    for i in range(rows):  # small-loop(one pair of words per row, once per call)
        lower = max(lower, Int(lows[i]))
        upper = max(upper, Int(highs[i]))


def ssk_symmetric_kernel[DT: Int, T: DType](a: MutPointer[Scalar[T], MutAnyOrigin], bad: I32Ptr, n: Int64,
                                            conjugate: Int32, close: Int32, atol: UInt64, rtol: UInt64):
    var i = _gid()
    if i < Int(n):
        ss_symmetric_unit[DT, T](i, a, Int(n), conjugate != Int32(0), close != Int32(0), atol, rtol, bad)


def ss_symmetric_run[DT: Int, T: DType, DEVICE: Bool](a: Int, n: Int, conjugate: Bool, close: Bool, atol: D64,
                                                      rtol: D64, there: Bool = False) raises -> Bool:
    """Whether a_ij = a_ji (its conjugate) for every pair, or is within the tolerance: one unit per row. there (lane w910a, a
    GPU's run): the matrix lies on the device."""
    comptime width = ss_parts[DT]()
    var bad = List[Int32](length=n, fill=Int32(0))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var ab = StWords[T, True](lent_words[T](ctx, a, width * n * n, there))
        var bb = StWords[DType.int32, True](n)
        ctx.enqueue_function[ssk_symmetric_kernel[DT, T]](ab.at(), bb.at(), Int64(n), Int32(1 if conjugate else 0),
                                                          Int32(1 if close else 0), atol, rtol, grid_dim=_grid(n),
                                                          block_dim=GE_TPB)
        bb.store(_i32_at(bad), n)
        ctx.synchronize()
        ab.keep()
        bb.keep()
    else:
        var ap = MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=a)
        var bp = I32Ptr(unsafe_from_address=_i32_at(bad))

        def row(i: Int) {imm ap, imm bp, imm n, imm conjugate, imm close, imm atol, imm rtol}:
            ss_symmetric_unit[DT, T](i, ap, n, conjugate, close, atol, rtol, bp)

        host_parallelize(row, n, 2 * n * n)
    for i in range(n):  # small-loop(one word per row, once per call)
        if bad[i] != Int32(0):
            return False
    return True


# ---------------------------------------------------------------- one pass, and one chain


def suk_kernel[OP: Int](a: StPtr, b: StPtr, c: StPtr, mp: I32Ptr, p0: Int64, p1: Int64, p2: Int64, p3: Int64, p4: Int64,
                        p5: Int64, p6: Int64, cols: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var i = t // Int(cols)
        su_unit[OP](i, t - i * Int(cols), a, b, c, mp, Int(p0), Int(p1), Int(p2), Int(p3), Int(p4), Int(p5), Int(p6))


def su_launch[OP: Int](ctx: DeviceContext, rows: Int, cols: Int, a: StPtr, b: StPtr, c: StPtr, mp: I32Ptr, p0: Int,
                       p1: Int, p2: Int, p3: Int, p4: Int, p5: Int, p6: Int) raises:
    """`su_run`'s launch on a context the caller holds."""
    var total = rows * cols
    if total <= 0:
        return
    ctx.enqueue_function[suk_kernel[OP]](a, b, c, mp, Int64(p0), Int64(p1), Int64(p2), Int64(p3), Int64(p4), Int64(p5),
                                         Int64(p6), Int64(cols), Int64(total), grid_dim=_grid(total), block_dim=GE_TPB)


def su_run[OP: Int, DEVICE: Bool](rows: Int, cols: Int, work: Int, a: StPtr, b: StPtr, c: StPtr, mp: I32Ptr, p0: Int = 0,
                                  p1: Int = 0, p2: Int = 0, p3: Int = 0, p4: Int = 0, p5: Int = 0, p6: Int = 0) raises:
    """The rows x cols units of one pass (a unit about `work` operations). Three buffers: never one of them twice."""
    var total = rows * cols
    if total <= 0:
        return
    comptime if DEVICE:
        su_launch[OP](process_ctx[TD_CTX_SLOT](), rows, cols, a, b, c, mp, p0, p1, p2, p3, p4, p5, p6)
    else:

        def row(i: Int) {imm a, imm b, imm c, imm mp, imm p0, imm p1, imm p2, imm p3, imm p4, imm p5, imm p6, imm cols}:
            for j in range(cols):  # parallel: this task's row
                su_unit[OP](i, j, a, b, c, mp, p0, p1, p2, p3, p4, p5, p6)

        host_parallelize(row, rows, total * work)


def tmk_kernel[OP: Int](a: StPtr, b: StPtr, c: StPtr, d: StPtr, st: I32Ptr, mp: I32Ptr, p0: Int64, p1: Int64, p2: Int64,
                        p3: Int64, p4: Int64, p5: Int64, first: Int64, last: Int64, lines: Int64):
    """One team per line: steps first .. last - 1, a barrier that orders the device's memory after each phase."""
    var line = Int(block_idx.x)
    if line >= Int(lines):
        return
    var me = Int(thread_idx.x)
    for s in range(Int(first), Int(last)):
        var place = tm_where[OP](s, line, mp, Int(p0), Int(p1), Int(p2), Int(p3), Int(p4), Int(p5))
        comptime for PHASE in range(tm_phases[OP]()):
            var units = tm_count[OP, PHASE](s, line, st, d, Int(p0), Int(p1), Int(p2), Int(p3), Int(p4), Int(p5))
            var t = me
            if t < units:
                # (after the barrier of the phase before: what this phase's units all read)
                var words = tm_words[OP, PHASE](s, line, b, c, d, Int(p0))
                while t < units:
                    tm_unit[OP, PHASE](t, s, line, place, words, a, b, c, d, st, Int(p0), Int(p1), Int(p2), Int(p3),
                                       Int(p4), Int(p5))
                    t += ST_TEAM
            dev_barrier()


@always_inline
def _phase_work[OP: Int, PHASE: Int](units: Int, s: Int, p1: Int, p2: Int) -> Int:
    """About how many operations a phase takes."""
    comptime if OP == TM_BAND_LU or OP == TM_FULL_LU:
        return units * (p1 + p2)
    elif OP == TM_BAND_CHOLESKY:
        return units * p2 // 2
    elif OP == TM_LEVINSON:
        return 3 * s
    else:
        return 2 * units


def _host_phase[OP: Int, PHASE: Int](s: Int, line: Int, place: SIMD[DType.int64, 4], a: StPtr, b: StPtr, c: StPtr,
                                     d: StPtr, st: I32Ptr, p0: Int, p1: Int, p2: Int, p3: Int, p4: Int, p5: Int):
    var units = tm_count[OP, PHASE](s, line, st, d, p0, p1, p2, p3, p4, p5)
    if units <= 0:
        return
    var words = tm_words[OP, PHASE](s, line, b, c, d, p0)
    var work = _phase_work[OP, PHASE](units, s, p1, p2)
    if units < 2 or work < ST_HOST_PHASE:
        for t in range(units):  # (one line's phase: below one core's worth of work)
            tm_unit[OP, PHASE](t, s, line, place, words, a, b, c, d, st, p0, p1, p2, p3, p4, p5)
        return
    var tasks = host_predict_task_count_work(units, work)
    var chunk = host_predict_chunk(units, tasks)

    def part(u: Int) {imm a, imm b, imm c, imm d, imm st, imm place, imm words, imm p0, imm p1, imm p2, imm p3, imm p4,
                      imm p5, imm s, imm line, imm units, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, units)):  # parallel: this task's units of the phase
            tm_unit[OP, PHASE](t, s, line, place, words, a, b, c, d, st, p0, p1, p2, p3, p4, p5)

    host_parallelize(part, tasks, work)


def tm_launch[OP: Int](ctx: DeviceContext, lines: Int, a: StPtr, b: StPtr, c: StPtr, d: StPtr, st: I32Ptr, mp: I32Ptr,
                       p0: Int, p1: Int, p2: Int, p3: Int, p4: Int, p5: Int) raises:
    """`tm_run`'s launches on a context the caller holds."""
    var steps = tm_steps[OP](p0, p1, p2, p3, p4, p5)
    if steps <= 0 or lines <= 0:
        return
    for first in range(0, steps, ST_STEPS):  # driver-loop: over the launches of a long chain
        ctx.enqueue_function[tmk_kernel[OP]](a, b, c, d, st, mp, Int64(p0), Int64(p1), Int64(p2), Int64(p3), Int64(p4),
                                             Int64(p5), Int64(first), Int64(min(first + ST_STEPS, steps)), Int64(lines),
                                             grid_dim=lines, block_dim=ST_TEAM)


def tm_run[OP: Int, DEVICE: Bool](lines: Int, work: Int, a: StPtr, b: StPtr, c: StPtr, d: StPtr, st: I32Ptr, mp: I32Ptr,
                                  p0: Int, p1: Int, p2: Int, p3: Int, p4: Int, p5: Int) raises:
    """Every step of OP for each of `lines` independent lines (work: about the operations of them all)."""
    var steps = tm_steps[OP](p0, p1, p2, p3, p4, p5)
    if steps <= 0 or lines <= 0:
        return
    comptime if DEVICE:
        tm_launch[OP](process_ctx[TD_CTX_SLOT](), lines, a, b, c, d, st, mp, p0, p1, p2, p3, p4, p5)
    else:

        def line(k: Int) {imm a, imm b, imm c, imm d, imm st, imm mp, imm p0, imm p1, imm p2, imm p3, imm p4, imm p5,
                          imm steps}:
            for s in range(steps):  # (one line: a chain)
                var place = tm_where[OP](s, k, mp, p0, p1, p2, p3, p4, p5)
                comptime for PHASE in range(tm_phases[OP]()):
                    _host_phase[OP, PHASE](s, k, place, a, b, c, d, st, p0, p1, p2, p3, p4, p5)

        if lines == 1:
            line(0)  # (on the calling thread, so that a long phase can take the cores)
        else:
            host_parallelize(line, lines, work)


# ---------------------------------------------------------------- the answers of a solve


def pok_kernel[T: DType](src: StPtr, dst: MutPointer[Scalar[T], MutAnyOrigin], n: Int64, nrhs: Int64, stride: Int64,
                         offset: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var r = t // Int(nrhs)
        var at = _place(r, Int(n), Int(nrhs), Int(stride), Int(offset))
        dst.unsafe_store(t, _published[T](src.unsafe_load(at + (t - r * Int(nrhs)) * _step(Int(stride)))))


@always_inline
def _place(r: Int, n: Int, nrhs: Int, stride: Int, offset: Int) -> Int:
    """Where row r of a stack of n x nrhs answers begins among the lines of the run: one line of `stride` words per
    right-hand side, the answer `offset` words in, so the row's words are `_step` apart. stride 0: the words as they are."""
    if stride == 0:
        return r * nrhs
    var item = r // n
    return item * nrhs * stride + offset + r - item * n


@always_inline
def _step(stride: Int) -> Int:
    return stride if stride > 0 else 1


def po_run[T: DType, DEVICE: Bool](src: StPtr, total: Int, dst: Int, n: Int = 1, nrhs: Int = 1, stride: Int = 0,
                                   offset: Int = 0, there: Bool = False) raises:
    """`total` words of the run at dst, each rounded once to float32 (T uint32) or float64, and the run's wait. there (lane
    w924): dst is the answer's own device memory, which the launch writes and which is published."""
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var db = answer_words[T](ctx, dst, total, there)
        var dp = db.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        if total > 0:
            ctx.enqueue_function[pok_kernel[T]](src, dp, Int64(n), Int64(nrhs), Int64(stride), Int64(offset), Int64(total),
                                                grid_dim=_grid(total), block_dim=GE_TPB)
            answer_land(ctx, db, dst, total, there, FN_F32 if T == DType.uint32 else FN_F64)
        ctx.synchronize()
        _ = db^
    else:
        var dp = MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=dst)
        var rows = total // nrhs
        var tasks = host_predict_task_count_work(rows, total)
        var chunk = host_predict_chunk(rows, tasks)

        def part(u: Int) {imm src, imm dp, imm n, imm nrhs, imm stride, imm offset, imm rows, imm chunk}:
            var step = _step(stride)
            for r in range(u * chunk, min((u + 1) * chunk, rows)):  # parallel: this task's rows
                var at = _place(r, n, nrhs, stride, offset)
                for c in range(nrhs):
                    dp.unsafe_store(r * nrhs + c, _published[T](src.unsafe_load(at + c * step)))

        host_parallelize(part, tasks, total)


def _put_out[DEVICE: Bool](src: StPtr, total: Int, dst: Int, single: Bool, there: Bool, n: Int = 1, nrhs: Int = 1,
                           stride: Int = 0, offset: Int = 0) raises:
    if single:
        po_run[DType.uint32, DEVICE](src, total, dst, n, nrhs, stride, offset, there)
    else:
        po_run[DType.uint64, DEVICE](src, total, dst, n, nrhs, stride, offset, there)


# ---------------------------------------------------------------- banded and Toeplitz systems


def _failure[DEVICE: Bool](mut st: StWords[DType.int32, DEVICE], systems: Int, words: Int) raises -> Int:
    """The step of the first system that failed (0: none)."""
    var found = List[Int32](length=st.count, fill=Int32(0))
    st.store(_i32_at(found), st.count)
    st_wait[DEVICE]()
    for k in range(systems):  # small-loop(one word per system)
        if found[k * words + ST_FAILED] != Int32(0):
            return Int(found[k * words + ST_FAILED])
    return 0


def st_band_cholesky[DEVICE: Bool](ab: StNumbers[DEVICE], systems: Int, rows: Int, n: Int, lower: Bool, single: Bool,
                                   dst: Int, there: Bool) raises -> Int:
    """The Cholesky factors of a stack of banded matrices, each (rows, n) in its own form, at dst; the order of the first
    leading minor that is not positive definite, or 0. there, here and below (lane w910a): dst is device memory."""
    var cells = systems * rows * n
    var w = ab.words()
    var st = StWords[DType.int32, DEVICE](systems * (ST_BAND + n))
    var z1 = StWords[DType.uint64, DEVICE](1)
    var z2 = StWords[DType.uint64, DEVICE](1)
    var z3 = StWords[DType.uint64, DEVICE](1)
    var zi = StWords[DType.int32, DEVICE](1)
    tm_run[TM_BAND_CHOLESKY, DEVICE](systems, 2 * cells * rows, w.at(), z1.at(), z2.at(), z3.at(), st.at(), zi.at(), n,
                                     1 if lower else 0, rows - 1, rows, 0, 0)
    _put_out[DEVICE](w.at(), cells, dst, single, there)
    var failed = _failure(st, systems, ST_BAND + n)
    w.keep()
    st.keep()
    z1.keep()
    z2.keep()
    z3.keep()
    zi.keep()
    ab.keep()  # a host list is read through its address until the wait
    return failed


def st_band_solve[GENERAL: Bool, DEVICE: Bool](ab: StNumbers[DEVICE], systems: Int, rows: Int, l: Int, u: Int, lower: Bool,
                                               made: Bool, b: StNumbers[DEVICE], n: Int, nrhs: Int, a_of: List[Int32],
                                               b_of: List[Int32], single: Bool, dst: Int, there: Bool) raises -> Int:
    """The solutions of len(a_of) banded systems, system a_of[k] of ab's (each (rows, n)) with the n x nrhs words b_of[k]
    of b, at dst. GENERAL: l + u + 1 diagonals, by LU with partial pivoting; else a positive definite matrix in upper or
    `lower` form by Cholesky (made: ab is the factor already). The step at which a factorization failed, or 0. The band is
    never widened to a full matrix: LU keeps l more rows for the fill."""
    var items = len(a_of)
    var stored = 2 * l + u + 1 if GENERAL else rows
    var given = ab.words()
    var filled = StWords[DType.uint64, DEVICE](systems * stored * n if GENERAL else 1)
    var st = StWords[DType.int32, DEVICE](systems * (ST_BAND + n))
    var right = b.words()
    var y = StWords[DType.uint64, DEVICE](items * nrhs * n)
    var systems_of = List[Int32](length=items * nrhs, fill=Int32(0))
    for t in range(items * nrhs):  # small-loop(one index per right-hand side)
        systems_of[t] = a_of[t // nrhs]
    var line_of = StWords[DType.int32, DEVICE](items * nrhs, _i32_at(systems_of))
    var from_b = StWords[DType.int32, DEVICE](items, _i32_at(b_of))
    var z1 = StWords[DType.uint64, DEVICE](1)
    var z2 = StWords[DType.uint64, DEVICE](1)
    var low = 1 if lower else 0
    var factor_work = 2 * systems * stored * stored * n
    var solve_work = 4 * items * nrhs * n * stored
    su_run[SU_LINE_IN, DEVICE](items * nrhs, n, 1, y.at(), right.at(), z1.at(), from_b.at(), n, nrhs, n)
    comptime if GENERAL:
        su_run[SU_BAND_IN, DEVICE](systems * stored, n, 1, given.at(), filled.at(), z1.at(), from_b.at(), n, l, stored, rows)
        tm_run[TM_BAND_LU, DEVICE](systems, factor_work, filled.at(), y.at(), z1.at(), z2.at(), st.at(), line_of.at(), n, l,
                                   u, stored, 0, 0)
        tm_run[TM_LU_SOLVE, DEVICE](items * nrhs, solve_work, filled.at(), y.at(), z1.at(), z2.at(), st.at(), line_of.at(),
                                    n, l, u, stored, 0, 0)
    else:
        if not made:
            tm_run[TM_BAND_CHOLESKY, DEVICE](systems, factor_work, given.at(), y.at(), z1.at(), z2.at(), st.at(),
                                             line_of.at(), n, low, u, stored, 0, 0)
        tm_run[TM_CHOLESKY_SOLVE, DEVICE](items * nrhs, solve_work, given.at(), y.at(), z1.at(), z2.at(), st.at(),
                                          line_of.at(), n, low, u, stored, 0, 0)
    # (a system that failed has no solution to read: its words are finite or not, and the caller refuses)
    _put_out[DEVICE](y.at(), items * nrhs * n, dst, single, there, n, nrhs, n, 0)
    var failed = _failure(st, systems, ST_BAND + n)
    given.keep()
    filled.keep()
    st.keep()
    right.keep()
    y.keep()
    line_of.keep()
    from_b.keep()
    z1.keep()
    z2.keep()
    ab.keep()  # host lists are read through their addresses until the wait
    b.keep()
    _ = len(a_of)
    _ = len(b_of)
    _ = len(systems_of)
    return failed


def st_toeplitz_solve[DEVICE: Bool](c: StNumbers[DEVICE], r: StNumbers[DEVICE], b: StNumbers[DEVICE], n: Int, nrhs: Int,
                                    c_of: List[Int32], r_of: List[Int32], b_of: List[Int32], dst: Int,
                                    there: Bool) raises -> Bool:
    """The solutions of len(c_of) Toeplitz systems (first columns c, first rows r: lines of n words) at dst, float64, one
    recursion per right-hand side; False when a leading minor is exactly singular."""
    var items = len(c_of)
    var lines = items * nrhs
    var stride = lv_words(n)
    var cw = c.words()
    var rw = r.words()
    var right = b.words()
    var y = StWords[DType.uint64, DEVICE](lines * stride)
    var pairs = List[Int32](length=2 * lines, fill=Int32(0))
    for t in range(lines):  # small-loop(two indices per right-hand side)
        pairs[2 * t] = c_of[t // nrhs]
        pairs[2 * t + 1] = r_of[t // nrhs]
    var line_of = StWords[DType.int32, DEVICE](2 * lines, _i32_at(pairs))
    var from_b = StWords[DType.int32, DEVICE](items, _i32_at(b_of))
    var st = StWords[DType.int32, DEVICE](lines)
    var z = StWords[DType.uint64, DEVICE](1)
    su_run[SU_LINE_IN, DEVICE](lines, n, 1, y.at(), right.at(), z.at(), from_b.at(), n, nrhs, stride)
    tm_run[TM_LEVINSON, DEVICE](lines, 6 * lines * n * n, cw.at(), rw.at(), y.at(), z.at(), st.at(), line_of.at(), n, 0, 0,
                                0, 0, 0)
    _put_out[DEVICE](y.at(), lines * n, dst, False, there, n, nrhs, stride, n)
    var failed = _failure(st, lines, 1)
    cw.keep()
    rw.keep()
    right.keep()
    y.keep()
    line_of.keep()
    from_b.keep()
    st.keep()
    z.keep()
    c.keep()  # host lists are read through their addresses until the wait
    r.keep()
    b.keep()
    _ = len(b_of)
    _ = len(pairs)
    return failed == 0


# ---------------------------------------------------------------- the QR updates


comptime StLent = MutPointer[UInt64, MutUntrackedOrigin]


@always_inline
def _line_at[DEVICE: Bool](lines: StNumbers[DEVICE], first: Int) -> StLent:
    """The host words of a caller's lines from `first` on, read until the run's wait."""
    return StLent(unsafe_from_address=lines.address() + 8 * first)


struct QrWork[DEVICE: Bool](Movable):
    """The factors of one update on the run's column, Q (qm x qn) and R (rm x rn, rm = qn), float64, row-major; each has a
    second buffer that a pass which moves entries writes. The passes and rotations are structured_cells.mojo's. The device's
    context is looked up once, here: an update takes it from `ctx` (empty on the host)."""
    var ctx: List[DeviceContext]
    var q: List[StWords[DType.uint64, Self.DEVICE]]
    var r: List[StWords[DType.uint64, Self.DEVICE]]
    var q_now: Int
    var r_now: Int
    var qm: Int
    var qn: Int
    var rm: Int
    var rn: Int
    var w: StWords[DType.uint64, Self.DEVICE]  # Q^T u, then the length of the rest
    var rest: StWords[DType.uint64, Self.DEVICE]
    var parts: StWords[DType.uint64, Self.DEVICE]
    var dots: StWords[DType.uint64, Self.DEVICE]
    var sizes: StWords[DType.uint64, Self.DEVICE]
    var turn: StWords[DType.uint64, Self.DEVICE]
    var line: StWords[DType.uint64, Self.DEVICE]
    var z1: StWords[DType.uint64, Self.DEVICE]
    var z2: StWords[DType.uint64, Self.DEVICE]
    var zi: StWords[DType.int32, Self.DEVICE]
    var zj: StWords[DType.int32, Self.DEVICE]
    var rcond: List[UInt64]

    def __init__(out self, q: StNumbers[Self.DEVICE], r: StNumbers[Self.DEVICE], qm: Int, qn: Int, rn: Int, more: Int,
                 rcond: UInt64) raises:
        """more: how many rows or columns the update adds. The buffers hold one line more than the largest factors."""
        self.ctx = List[DeviceContext]()
        comptime if Self.DEVICE:
            self.ctx.append(process_ctx[TD_CTX_SLOT]())
        var rows = qm + more + 1
        var cols = qn + more + 1
        var wide = rn + more + 1
        var q_first = StWords[DType.uint64, Self.DEVICE](rows * cols)
        q.into(q_first, qm * qn)
        var r_first = StWords[DType.uint64, Self.DEVICE](cols * wide)
        r.into(r_first, qn * rn)
        var q_both = List[StWords[DType.uint64, Self.DEVICE]]()
        q_both.append(q_first^)
        q_both.append(StWords[DType.uint64, Self.DEVICE](rows * cols))
        var r_both = List[StWords[DType.uint64, Self.DEVICE]]()
        r_both.append(r_first^)
        r_both.append(StWords[DType.uint64, Self.DEVICE](cols * wide))
        self.q = q_both^
        self.r = r_both^
        self.q_now = 0
        self.r_now = 0
        self.qm = qm
        self.qn = qn
        self.rm = qn
        self.rn = rn
        self.w = StWords[DType.uint64, Self.DEVICE](cols)
        self.rest = StWords[DType.uint64, Self.DEVICE](rows)
        self.parts = StWords[DType.uint64, Self.DEVICE](su_chunks(rows) * cols)
        self.dots = StWords[DType.uint64, Self.DEVICE](cols)
        self.sizes = StWords[DType.uint64, Self.DEVICE](3)
        self.turn = StWords[DType.uint64, Self.DEVICE](2)
        self.line = StWords[DType.uint64, Self.DEVICE](max(rows, wide))
        self.z1 = StWords[DType.uint64, Self.DEVICE](1)
        self.z2 = StWords[DType.uint64, Self.DEVICE](1)
        self.zi = StWords[DType.int32, Self.DEVICE](1)
        self.zj = StWords[DType.int32, Self.DEVICE](1)
        self.rcond = List[UInt64](length=1, fill=rcond)

    def thin(self) -> Bool:
        return self.qm > self.qn

    @always_inline
    def _q(self) -> StPtr:
        return self.q[self.q_now].at()

    @always_inline
    def _r(self) -> StPtr:
        return self.r[self.r_now].at()

    @always_inline
    def _pass[OP: Int](self, rows: Int, cols: Int, work: Int, a: StPtr, b: StPtr, c: StPtr, mp: I32Ptr, p0: Int = 0,
                       p1: Int = 0, p2: Int = 0, p3: Int = 0, p4: Int = 0, p5: Int = 0, p6: Int = 0) raises:
        """`su_run` on this run's column and context."""
        comptime if Self.DEVICE:
            su_launch[OP](self.ctx[0], rows, cols, a, b, c, mp, p0, p1, p2, p3, p4, p5, p6)
        else:
            su_run[OP, False](rows, cols, work, a, b, c, mp, p0, p1, p2, p3, p4, p5, p6)

    def _rest_from(mut self, u: StNumbers[Self.DEVICE], i: Int) raises:
        """rest = vector i of u, lines of qm words."""
        comptime if Self.DEVICE:
            if u.there():
                u.into(self.rest, self.qm, i * self.qm)
                return
            self.rest.load_on(self.ctx[0], _line_at(u, i * self.qm), self.qm)
        else:
            self.rest.load(u.address() + 8 * i * self.qm, self.qm)

    def _line_of(mut self, v: StNumbers[Self.DEVICE], i: Int) raises:
        """line = vector i of v, lines of rn words."""
        comptime if Self.DEVICE:
            if v.there():
                v.into(self.line, self.rn, i * self.rn)
                return
        self._line_from(_line_at(v, i * self.rn), self.rn)

    def _line_from(mut self, src: StLent, count: Int) raises:
        """line = the `count` words at `src`."""
        comptime if Self.DEVICE:
            self.line.load_on(self.ctx[0], src, count)
        else:
            self.line.load(Int(src), count)

    def _resize_q(mut self, rows: Int, cols: Int, skip_row: Int, skip_rows: Int, skip_col: Int, skip_cols: Int) raises:
        """Q in rows x cols, without its rows skip_row .. + skip_rows - 1 and its columns skip_col .. + skip_cols - 1; the
        lines past it are zeros."""
        self._pass[SU_RESIZE](rows, cols, 1, self._q(), self.q[1 - self.q_now].at(), self.z1.at(), self.zi.at(),
                                       self.qm, self.qn, cols, skip_row, skip_rows, skip_col, skip_cols)
        self.q_now = 1 - self.q_now
        self.qm = rows
        self.qn = cols

    def _resize_r(mut self, rows: Int, cols: Int, skip_row: Int, skip_rows: Int, skip_col: Int, skip_cols: Int) raises:
        self._pass[SU_RESIZE](rows, cols, 1, self._r(), self.r[1 - self.r_now].at(), self.z1.at(), self.zi.at(),
                                       self.rm, self.rn, cols, skip_row, skip_rows, skip_col, skip_cols)
        self.r_now = 1 - self.r_now
        self.rm = rows
        self.rn = cols

    def _narrow(mut self, by: Int) raises:
        """The last `by` columns of Q and rows of R taken off (an economic factorization's, whose rows of R are zeros)."""
        self._resize_q(self.qm, self.qn - by, self.qm, 0, self.qn, 0)
        self._resize_r(self.rm - by, self.rn, self.rm, 0, self.rn, 0)

    def _clear_w(mut self) raises:
        self._pass[SU_UNIT](self.w.count, 1, 1, self.w.at(), self.z1.at(), self.z2.at(), self.zi.at(), -1)

    def _dot(mut self) raises:
        """dots = Q^T rest, added to w: chunks of rows, each column's chunks folded in order."""
        var chunks = su_chunks(self.qm)
        self._pass[SU_DOT_PART](chunks, self.qn, 2 * SU_CHUNK, self._q(), self.rest.at(), self.parts.at(),
                                         self.zi.at(), self.qm, self.qn)
        self._pass[SU_DOT_FOLD](self.qn, 1, chunks, self.parts.at(), self.dots.at(), self.w.at(), self.zi.at(),
                                         chunks, self.qn)

    def _length(mut self, to: Int) raises:
        """sizes[to] = the length of rest."""
        var chunks = su_chunks(self.qm)
        self._pass[SU_SQUARE_PART](chunks, 1, 2 * SU_CHUNK, self.rest.at(), self.parts.at(), self.z1.at(),
                                            self.zi.at(), self.qm)
        self._pass[SU_LENGTH](1, 1, chunks, self.parts.at(), self.sizes.at(), self.z1.at(), self.zi.at(), chunks,
                                       to)

    def _against(mut self) raises:
        """w = Q^T u and rest = u - Q w scaled to length 1, u in rest before, both taken twice (Daniel, Gragg, Kaufman and
        Stewart: one more pass makes rest orthogonal to rounding); sizes[1] its length before the scaling, 0 (and rest 0)
        when u lies in Q's span."""
        self._clear_w()
        self._length(0)
        for _ in range(2):  # driver-loop: over the two passes
            self._dot()
            self._pass[SU_LESS](self.qm, 1, 2 * self.qn, self._q(), self.rest.at(), self.dots.at(), self.zi.at(), 0,
                                         self.qn)
        self._length(1)
        self._pass[SU_REST](1, 1, 1, self.sizes.at(), self.z1.at(), self.z2.at(), self.zi.at(), self.qm)
        self._pass[SU_SCALE](self.qm, 1, 1, self.sizes.at(), self.rest.at(), self.z1.at(), self.zi.at())

    def _widen(mut self) raises:
        """Q with the column rest, R with a row of zeros, w with rest's length."""
        self._pass[SU_PUT_SIZE](1, 1, 1, self.sizes.at(), self.w.at(), self.z1.at(), self.zi.at(), self.qn)
        self._resize_q(self.qm, self.qn + 1, self.qm, 0, self.qn, 0)
        self._pass[SU_PUT_COLUMN](self.qm, 1, 1, self._q(), self.rest.at(), self.z1.at(), self.zi.at(), self.qn,
                                           self.qn - 1)
        self._resize_r(self.rm + 1, self.rn, self.rm + 1, 0, self.rn, 0)

    def _turns[OP: Int](mut self, p4: Int = 0, p5: Int = 0) raises:
        """The rotations of OP, on Q's columns and R's rows together."""
        comptime if Self.DEVICE:
            tm_launch[OP](self.ctx[0], 1, self._q(), self._r(), self.w.at(), self.turn.at(), self.zi.at(), self.zj.at(),
                          self.qm, self.qn, self.rm, self.rn, p4, p5)
        else:
            tm_run[OP, False](1, 0, self._q(), self._r(), self.w.at(), self.turn.at(), self.zi.at(), self.zj.at(), self.qm,
                              self.qn, self.rm, self.rn, p4, p5)

    def rank_one(mut self, u: StNumbers[Self.DEVICE], v: StNumbers[Self.DEVICE], i: Int) raises:
        """Q R + u v^T, u and v the vectors i. An economic Q is widened by u's part outside its span for the update."""
        var thin = self.thin()
        self._rest_from(u, i)
        if thin:
            self._against()
            self._widen()
        else:
            self._clear_w()
            self._dot()
        self._turns[TM_TURN_W]()  # (w becomes a multiple of e1, R upper Hessenberg)
        self._line_of(v, i)
        self._pass[SU_ADD_ROW](self.rn, 1, 2, self._r(), self.line.at(), self.w.at(), self.zi.at())
        self._turns[TM_RESTORE](0, 1)
        if thin:
            self._narrow(1)

    def remove_row(mut self, k: Int) raises:
        """Q R without row k."""
        if self.thin():
            self._pass[SU_UNIT](self.qm, 1, 1, self.rest.at(), self.z1.at(), self.z2.at(), self.zi.at(), k)
            self._against()
            self._widen()
        self._turns[TM_TURN_ROW](k)  # (row k of Q becomes a multiple of e1, R upper Hessenberg)
        self._resize_q(self.qm - 1, self.qn - 1, k, 1, 0, 1)
        self._resize_r(self.rm - 1, self.rn, 0, 1, self.rn, 0)

    def remove_columns(mut self, k: Int, p: Int) raises:
        """Q R without columns k .. k + p - 1."""
        var thin = self.thin()
        self._resize_r(self.rm, self.rn - p, self.rm, 0, k, p)
        self._turns[TM_RESTORE](k, p)
        if thin:
            self._narrow(p)

    def add_row(mut self, k: Int, u: StNumbers[Self.DEVICE], i: Int) raises:
        """Q R with the row that is vector i of u put before row k."""
        var thin = self.thin()
        self._pass[SU_OPEN](self.qm + 1, self.qn + 1, 1, self._q(), self.q[1 - self.q_now].at(), self.z1.at(),
                                     self.zi.at(), self.qm, self.qn, self.qn + 1, k, self.qn)
        self.q_now = 1 - self.q_now
        self.qm += 1
        self.qn += 1
        self._pass[SU_UNIT](self.qm, 1, 1, self.rest.at(), self.z1.at(), self.z2.at(), self.zi.at(), k)
        self._pass[SU_PUT_COLUMN](self.qm, 1, 1, self._q(), self.rest.at(), self.z1.at(), self.zi.at(), self.qn,
                                           self.qn - 1)
        self._resize_r(self.rm + 1, self.rn, self.rm + 1, 0, self.rn, 0)
        self._line_of(u, i)
        self._pass[SU_PUT_ROW](self.rn, 1, 1, self._r(), self.line.at(), self.z1.at(), self.zi.at(), self.rn,
                                        self.rm - 1)
        self._turns[TM_TURN_NEW]()
        if thin:
            self._narrow(1)

    def add_column(mut self, k: Int, u: StNumbers[Self.DEVICE], i: Int) raises -> Bool:
        """Q R with the column that is vector i of u put before column k; False when an economic Q's span holds it to
        rcond."""
        self._rest_from(u, i)
        if self.thin():
            self._against()
            var bound = self.rcond.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
            self._line_from(bound, 1)
            self._pass[SU_OUTSIDE](1, 1, 2 * self.qn, self.sizes.at(), self.line.at(), self.w.at(), self.zi.at(),
                                            self.qn)
            var found = List[UInt64](length=3, fill=UInt64(0))
            comptime if Self.DEVICE:
                self.ctx[0].enqueue_copy(dst_ptr=found.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                                         src_buf=self.sizes.held[0])
                self.ctx[0].synchronize()
            else:
                self.sizes.store(Int(found.unsafe_ptr()), 3)
            if found[2] != D64_ONE:
                return False
            self._widen()
        else:
            self._clear_w()
            self._dot()
        self._pass[SU_OPEN](self.rm, self.rn + 1, 1, self._r(), self.r[1 - self.r_now].at(), self.z1.at(),
                                     self.zi.at(), self.rm, self.rn, self.rn + 1, self.rm, k)
        self.r_now = 1 - self.r_now
        self.rn += 1
        self._pass[SU_PUT_COLUMN](self.rm, 1, 1, self._r(), self.w.at(), self.z1.at(), self.zi.at(), self.rn, k)
        self._turns[TM_TURN_COLUMN](k)  # (the new column's entries below row k, from the bottom)
        return True

    def finish(mut self, single: Bool, q_at: Int, r_at: Int, there: Bool) raises:
        """R exactly upper trapezoidal, linalg.qr's sign rule (R's diagonal not negative), and the answers at q_at and
        r_at, float32 or float64 (there: in their own device memory). Ends with the wait."""
        var lines = min(self.rm, self.rn)
        self._pass[SU_SIGN](lines, 1, 1, self._r(), self.z1.at(), self.dots.at(), self.zi.at(), self.rn)
        self._pass[SU_FINISH_R](self.rm, self.rn, 1, self._r(), self.r[1 - self.r_now].at(), self.dots.at(),
                                         self.zi.at(), lines, self.rn)
        self.r_now = 1 - self.r_now
        self._pass[SU_FINISH_Q](self.qm, self.qn, 1, self._q(), self.q[1 - self.q_now].at(), self.dots.at(),
                                         self.zi.at(), lines, self.qn)
        self.q_now = 1 - self.q_now
        _put_out[Self.DEVICE](self._q(), self.qm * self.qn, q_at, single, there)
        _put_out[Self.DEVICE](self._r(), self.rm * self.rn, r_at, single, there)
