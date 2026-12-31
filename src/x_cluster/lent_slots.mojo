# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARRAYS OF A CLUSTER FUNCTION'S CALL AS SLOTS, AND ITS ANSWERS FROM SLOTS (lane w913b, 2026-12-25;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2): what the entries of cluster, cluster.vq and cluster.hierarchy do with an
array their schema marks "device_read" and with the answers of a call that was lent one. The mechanism is
core/device_lent.mojo's and core/session_queue.mojo's; this file joins it to the slots of `ClusterOps`.

  GivenWords      a float32 array of the call: its slot, made once when first asked, or its words on the host for a step
                  that reads a list.
  words_finite    NumPy's asarray_chkfinite where the array lies.
  lend_index      an array of row numbers (int64; on the device int32 too) as an int slot, each checked.
  ClusterAnswers  the call's answers from slots: host fields, or, when an array was lent, device fields.

A function's run is on `x_cluster_fn_ctx` (x_cluster/device_ops.mojo), the session's queue, so a copy made here follows the
launches that wrote the slot. CARE: once per array or answer of a call; a host array pays one Bool test. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from core.device_lent import (
    LENT_INFINITE, LENT_NAN, LentAnswers, device_view, lent_home_counted, lent_marks, publish_words,
)
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.host_finite_scan import host_all_finite_f32
from core.hostptr import f32_ptr, read_f32
from core.lent_operand import _launch_recast
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray
from core.result_words import result_words
from x_cluster.device_ops import x_cluster_fn_ctx
from x_cluster.ops import ClusterOps

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32K = MutPointer[Int32, MutAnyOrigin]
comptime _TPB = 256
comptime LENT_IN_CPU = "RuntimeError: mojolearn core: a CPU library was lent an array on a device"


struct GivenWords(Movable):
    """`count` float32 words of the call at `address`, on the device when `there`."""
    var address: Int
    var count: Int
    var there: Bool
    #: the slot, once made
    var made: Int

    def __init__(out self, address: Int, count: Int, there: Bool):
        self.address = address
        self.count = count
        self.there = there
        self.made = -1

    def slot[O: ClusterOps](mut self, mut ops: O) raises -> Int:
        if self.made < 0:
            self.made = ops.lend(self.address, self.count, self.there)
        return self.made

    def host[O: ClusterOps](mut self, mut ops: O) raises -> List[Float32]:
        """The words as a list, for a step that reads one. Lent ones come home once, counted (lane w928)."""
        if self.there:
            lent_home_counted()
            return ops.get(self.slot(ops), self.count)
        return read_f32(self.address, self.count) if self.count > 0 else List[Float32]()


def words_finite(address: Int, count: Int, there: Bool) raises -> Bool:
    """No NaN and no infinity among `count` float32 words."""
    if there:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error(LENT_IN_CPU)
        else:
            return (lent_marks(x_cluster_fn_ctx(), address, count) & (LENT_NAN | LENT_INFINITE)) == 0
    return count <= 0 or host_all_finite_f32(f32_ptr(address), count)


# ---------------------------------------------------------------- row numbers


@always_inline
def _index_word(v: Int64, low: Int, n: Int) raises -> Int32:
    """A row number as an int32 word; one outside [low, n) is refused."""
    if v < Int64(low) or v >= Int64(n):
        raise Error("ValueError: mojolearn: an index " + String(v) + " is outside [" + String(low) + ", " + String(n) + ")")
    return Int32(v)


def index_kernel[S: DType](src: MutPointer[Scalar[S], MutAnyOrigin], dst: _I32K, bad: _I32K, low: Int32, count: Int32):
    """`_index_word`'s test and word, one thread a number (int64 or int32); an outside one sets the flag."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        var v = src[unsafe_offset=t].cast[DType.int64]()
        if v < Int64(low) or v >= Int64(count):
            bad[unsafe_offset=0] = Int32(1)
            dst[unsafe_offset=t] = Int32(-1)
        else:
            dst[unsafe_offset=t] = v.cast[DType.int32]()


def _lend_index_there[S: DType, O: ClusterOps](mut ops: O, address: Int, low: Int, n: Int) raises -> Int:
    """`lend_index` of n >= 1 numbers of dtype S on the device."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error(LENT_IN_CPU)
    else:
        var ctx = x_cluster_fn_ctx()
        var slot = ops.zeros_i(n)
        var bad = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(bad, Int32(0))
        var theirs = device_view[S](ctx, address, n)
        var words = device_view[DType.int32](ctx, ops.at_i(slot), n)
        ctx.enqueue_function[index_kernel[S]](
            theirs.unsafe_ptr(), words.unsafe_ptr(), bad.unsafe_ptr(), Int32(low), Int32(n),
            grid_dim=(n + _TPB - 1) // _TPB, block_dim=_TPB)
        var found = List[Int32](length=1, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=found.unsafe_ptr(), src_buf=bad)
        ctx.synchronize()
        _ = bad^  # written by the launch and read by the copy: named after the wait
        _ = words^
        if found[0] != 0:
            # the refusal names the first such number: the numbers come home for its words alone
            var home = List[Scalar[S]](length=n, fill=Scalar[S](0))
            ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=theirs)
            ctx.synchronize()
            for q in range(n):  # small-loop(the refused call's numbers, up to the first outside)
                _ = _index_word(home[q].cast[DType.int64](), low, n)
        _ = theirs^
        return slot


def lend_index[O: ClusterOps](mut ops: O, address: Int, low: Int, n: Int, word: Int) raises -> Int:
    """The int slot of the n row numbers at `address`, int64, or, lent on the device, int64 or int32 (`word`: the array's
    dtype word); a number outside [low, n) is refused. `low`: -1 where the body reads -1 as "none" (OPTICS' predecessors), 0
    where it indexes by every number (an ordering: a -1 was let through until lane w932, and the bodies read and wrote the
    word before their arrays)."""
    if on_device(word) and n > 0:
        if (word & ~DEVICE_ARRAY_BIT) == MEMBER_I32:
            return _lend_index_there[DType.int32](ops, address, low, n)
        return _lend_index_there[DType.int64](ops, address, low, n)
    var given = _I64P(unsafe_from_address=address)
    var into = List[Int32](capacity=n)
    for q in range(n):  # small-loop(n indices of one array, once per call)
        into.append(_index_word(given[unsafe_offset=q], low, n))
    return ops.put_i(into)


# ---------------------------------------------------------------- the answers


def widened_field(var name: String, words: List[Float32], count: Int, cols: Int = 0) -> ResultArray:
    """The first `count` float32 words as a float64 field (exact), rows of `cols` when it is above 0: SciPy answers
    float64. One copy."""
    var bytes = List[UInt8](unsafe_uninit_length=max(count * 8, 8))
    var dst = bytes.unsafe_ptr().unsafe_bitcast[Float64]()
    for k in range(count):  # small-loop(one answer's words, one widening copy per call)
        dst[unsafe_offset=k] = Float64(words[k])
    if cols == 0:
        return ResultArray(name^, MEMBER_F64, 1, count, 0, bytes^)
    return ResultArray(name^, MEMBER_F64, 2, count // cols, cols, bytes^)


def _leave[D: DType](src: Int, dst: Int, count: Int, dtype: Int) raises:
    """`count` words of the slot at device `src` to the answer at device `dst`, published, enqueued."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error(LENT_IN_CPU)
    else:
        var ctx = x_cluster_fn_ctx()
        var to = device_view[D](ctx, dst, count)
        var source = device_view[D](ctx, src, count)
        ctx.enqueue_copy(dst_buf=to, src_buf=source)
        publish_words(ctx, dst, count, dtype)
        _ = to^  # views: the slot lives as long as the ops, the answer with its owner
        _ = source^


def _leave_wide(src: Int, dst: Int, count: Int) raises:
    """The same with each float32 word widened to float64, by the one launch."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error(LENT_IN_CPU)
    else:
        var ctx = x_cluster_fn_ctx()
        _launch_recast[True](ctx, src, MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=dst), count)
        publish_words(ctx, dst, count, MEMBER_F64)


def _count(shape: List[Int]) -> Int:
    var count = 1
    for k in range(len(shape)):  # small-loop(the field's axes: one or two)
        count *= shape[k]
    return count


struct ClusterAnswers(Movable):
    """The answers of one call, in the order the reference returns them: a host field each, or, when the call was lent an
    array (`there`), a device field each, handed over by `done` after the queue's one wait. An answer of no element is a
    host field."""
    var held: LentAnswers

    def __init__(out self, there: Bool):
        self.held = LentAnswers(there)

    def _host(self, count: Int) -> Bool:
        return not self.held.there or count == 0

    def floats[O: ClusterOps](
        mut self, mut ops: O, var name: String, slot: Int, shape: List[Int], mut fields: List[ResultArray]
    ) raises:
        """The first words of a float slot, float32."""
        var count = _count(shape)
        if self._host(count):
            fields.append(result_words(name^, ops.get(slot, count), len(shape), shape[1] if len(shape) == 2 else 0))
            return
        _leave[DType.float32](ops.at(slot), self.held.make(name^, MEMBER_F32, shape, 4 * count, len(fields)), count,
                              MEMBER_F32)

    def ints[O: ClusterOps](
        mut self, mut ops: O, var name: String, slot: Int, count: Int, mut fields: List[ResultArray]
    ) raises:
        """The first `count` words of an int slot, int32."""
        if self._host(count):
            fields.append(result_words(name^, ops.get_i(slot, count)))
            return
        _leave[DType.int32](ops.at_i(slot), self.held.make(name^, MEMBER_I32, [count], 4 * count, len(fields)), count,
                            MEMBER_I32)

    def wide[O: ClusterOps](
        mut self, mut ops: O, var name: String, slot: Int, shape: List[Int], mut fields: List[ResultArray]
    ) raises:
        """The first words of a float slot, float64."""
        var count = _count(shape)
        if self._host(count):
            fields.append(widened_field(name^, ops.get(slot, count), count, shape[1] if len(shape) == 2 else 0))
            return
        _leave_wide(ops.at(slot), self.held.make(name^, MEMBER_F64, shape, 8 * count, len(fields)), count)

    def numbers[O: ClusterOps](
        mut self, mut ops: O, var name: String, words: List[Float64], cols: Int, mut fields: List[ResultArray]
    ) raises:
        """A matrix of `cols` columns the host assembled, float64: one upload when the answers stay on the device."""
        var count = len(words)
        if self._host(count):
            fields.append(result_words(name^, words, 2, cols))
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error(LENT_IN_CPU)
        else:
            var address = self.held.make(name^, MEMBER_F64, [count // cols, cols], 8 * count, len(fields))
            var ctx = x_cluster_fn_ctx()
            # (as 64-bit words: Apple's GPU has no float64)
            var to = device_view[DType.uint64](ctx, address, count)
            ctx.enqueue_copy(dst_buf=to, src_ptr=words.unsafe_ptr().unsafe_bitcast[UInt64]())
            ops.settle()
            _ = to^  # written by the copy, as `words` is read by it: named after the wait
            _ = len(words)

    def done[O: ClusterOps](mut self, mut ops: O, mut fields: List[ResultArray]) raises:
        """The call's end: every device answer is complete and `fields` owns it."""
        if len(self.held.made) > 0:
            ops.settle()
        self.held.give_into(fields)
