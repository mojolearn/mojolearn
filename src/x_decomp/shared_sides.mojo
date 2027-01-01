# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE MATRIX AND SEVERAL SYSTEMS OF IT (lane w1437; linalg.solve of a stack whose systems share a matrix, numpy's broadcast, where
x_decomp/lu_stack.mojo does not take the stack): the matrix is factored and measured once, and the systems' right-hand sides go to its
solve side by side, as one right-hand side of more columns. A column of a solve is a chain of its own, whatever stands beside it, so
every word is the one that system has alone; the factor and the estimate of the condition number, which the sequence of one system made
again for each, are the matrix's.

  `systems_by_matrix`           which systems each matrix has, in the order the matrices appear
  `sides_joined`, `sides_parted`                 n x nrhs arrays into one n x (count nrhs) array, and its answer back, on the host
  `sides_joined_there`, `sides_parted_there`     the same on the device, one launch each, and its wait

No state: a second binary compiling this file holds nothing. The context is the linear algebra's (core/session_queue.mojo)."""
from std.memory import unsafe_memcpy
from max.gpu.host import DeviceBuffer

from core.device_lent import device_view
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.launch_words import launch_tid
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.session_queue import XDECOMP_CTX_SLOT
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.lu_rect import LUR_TPB, _dfp, _dip, _grid


def systems_by_matrix(a_of: List[Int]) -> List[List[Int]]:
    """The systems of each different matrix of `a_of` (system m is of matrix a_of[m]), ascending."""
    var most = 0
    for m in range(len(a_of)):  # small-loop(the stack's systems)
        most = max(most, a_of[m])
    var place = List[Int](length=most + 1, fill=-1)
    var made = List[List[Int]]()
    for m in range(len(a_of)):  # small-loop(the stack's systems)
        if place[a_of[m]] < 0:
            place[a_of[m]] = len(made)
            made.append(List[Int]())
        made[place[a_of[m]]].append(m)
    return made^


def _rows(n: Int, count: Int, nrhs: Int, joined: Int, apart: Int, places: List[Int], joins: Bool):
    """Every row of `count` arrays of n x nrhs words, array k at place places[k] of `apart`, into (`joins`) or out of the rows of the
    one array at `joined`."""
    var tasks = max(host_predict_task_count_work(n, n * count * nrhs), 1)
    var chunk = host_predict_chunk(n, tasks)
    var one = F32Ptr(unsafe_from_address=joined)
    var many = F32Ptr(unsafe_from_address=apart)

    def part(t: Int) {imm one, imm many, imm places, imm n, imm count, imm nrhs, imm chunk, imm joins}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's rows
            for k in range(count):
                var own = many.unsafe_offset((places[k] * n + i) * nrhs)
                var beside = one.unsafe_offset((i * count + k) * nrhs)
                if joins:
                    unsafe_memcpy(dest=beside, src=own, count=nrhs)
                else:
                    unsafe_memcpy(dest=own, src=beside, count=nrhs)

    host_parallelize(part, tasks)


def sides_joined(b_at: Int, places: List[Int], n: Int, nrhs: Int, joined: Int):
    """The right-hand sides `places` of the array at b_at side by side at `joined`, n x (len(places) nrhs) words."""
    _rows(n, len(places), nrhs, joined, b_at, places, True)


def sides_parted(joined: Int, places: List[Int], n: Int, nrhs: Int, x_at: Int):
    """Each system's columns of the answer at `joined` into its place of the array at x_at."""
    _rows(n, len(places), nrhs, joined, x_at, places, False)


def sides_rows_kernel(joined: F32Ptr, apart: F32Ptr, places: I32Ptr, count: Int64, nrhs: Int64, n: Int64, joins: Int64, total: Int64):
    """`_rows`, one word a thread."""
    var t = launch_tid()
    if t < Int(total):
        var across = Int(count) * Int(nrhs)
        var i = t // across
        var c = t - i * across
        var k = c // Int(nrhs)
        var own = (Int(places.unsafe_load(k)) * Int(n) + i) * Int(nrhs) + c - k * Int(nrhs)
        if joins != 0:
            joined.unsafe_store(t, apart.unsafe_load(own))
        else:
            apart.unsafe_store(own, joined.unsafe_load(t))


def _rows_there(joined: DeviceBuffer[DType.float32], apart: Int, places: List[Int], n: Int, nrhs: Int, joins: Bool) raises:
    comptime if not MEMBER_ROUTE_COLUMN_HOST:  # (nothing is lent to a CPU library)
        var ctx = process_ctx[XDECOMP_CTX_SLOT]()
        var count = len(places)
        var last = 0
        var words = List[Int32](capacity=count)
        for k in range(count):  # small-loop(the matrix's systems)
            last = max(last, places[k])
            words.append(Int32(places[k]))
        var placed = ctx.enqueue_create_buffer[DType.int32](count)
        ctx.enqueue_copy(dst_buf=placed, src_ptr=words.unsafe_ptr())
        var theirs = device_view[DType.float32](ctx, apart, (last + 1) * n * nrhs)
        var total = n * count * nrhs
        ctx.enqueue_function[sides_rows_kernel](_dfp(joined), _dfp(theirs), _dip(placed), Int64(count), Int64(nrhs), Int64(n),
                                                Int64(1 if joins else 0), Int64(total), grid_dim=_grid(total), block_dim=LUR_TPB)
        ctx.synchronize()
        _ = len(words)  # read by the upload the wait ended
        _ = placed^  # read by the launch
        _ = theirs^


def sides_room(words: Int) raises -> DeviceBuffer[DType.float32]:
    """A buffer of `words` words for a joined array."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn.linalg.solve: a CPU library was lent an array on a device")
    else:
        return process_ctx[XDECOMP_CTX_SLOT]().enqueue_create_buffer[DType.float32](max(words, 1))


def sides_joined_there(b_at: Int, places: List[Int], n: Int, nrhs: Int, joined: DeviceBuffer[DType.float32]) raises:
    """`sides_joined` of an array on the device. Waits."""
    _rows_there(joined, b_at, places, n, nrhs, True)


def sides_parted_there(joined: DeviceBuffer[DType.float32], places: List[Int], n: Int, nrhs: Int, x_at: Int) raises:
    """`sides_parted` of an array on the device, after every launch queued before it. Waits."""
    _rows_there(joined, x_at, places, n, nrhs, False)
