# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MATRIX OF INTERACTIONS WHERE THE LAUNCHES READ IT: the stored entries by rows and, for a fit, by columns too, in one run of int32
words (recsys/words.mojo THE MATRIX' INTS) and one of float32 values, side 0's and then side 1's.

GIVEN AS a CSR, CSC or COO matrix (core/sparse_admit.mojo: the structure checked once; a COO's repeated entries summed, those of a CSR or a
CSC kept as entries of their own) or a dense array, whose numbers that are not 0 are the entries. In both sides the entries of a line ascend.

ON A DEVICE every array of a matrix is read where it lies, or goes up once; the structure is checked there (formats/sparse_lent.mojo), a COO
matrix is put in order and summed there (core/coo_order.mojo), and the transpose and a dense array's entries are made there
(operators/held.mojo `csr_turned`, `dense_csr`). What comes home is the checks' few words and how many entries there are.

CARE: once a call, before the first launch of a fit. No state. Unsafe memory operations: addresses of this value's own words."""
from std.memory import unsafe_memcpy
from cde.column import Words
from cde.request import all_finite
from core.coo_order import coo_on_host, coo_ordered
from core.csr_structure_check import CSR_STRUCTURE_COLUMN, CSR_STRUCTURE_LAST, CSR_STRUCTURE_OFFSETS
from core.device_lent import device_view, lent_words
from core.device_write import on_device
from core.fn_f5_shared import F5IntPtr, f5_rank_shape, f5_shape_text
from core.launch_words import launch_tid
from core.lent_sparse import HomeSparse
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.sparse_admit import (
    SPARSE_COO, SPARSE_CSC, SPARSE_LAYOUT_BIT, SparseCsr32, _bound_text, _coo_bounds_text, _index_words, _structure_text, _values_f32,
    sparse_admit_csr32, sparse_desc_read, sparse_rows_canonical,
)
from core.sparse_coo_csr_impl import sparse_csc_to_csr, sparse_dense_fill, sparse_dense_row_counts
from formats.sparse_lent import LP_INDICES, LP_INDPTR, LentParts, lent_lines_fault, lent_outside
from max.gpu.host import DeviceBuffer, DeviceContext
from operators.held import csr_turned, dense_csr
from pkpd.bodies import FPtr, IPtr
from recsys.draws import rs_seed_parts
from recsys.words import (
    I_DTYPE, I_EXTENTS, RI_A, RI_B, RI_COLS, RI_ENTRIES, RI_FIXED, RI_HEAD, RI_IDX, RI_K, RI_PTR, RI_ROWS, RI_SEED,
)

comptime _MOST = 2147483647
comptime _I32H = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32H = MutPointer[Float32, MutUntrackedOrigin]
comptime _I64H = MutPointer[Int64, MutUntrackedOrigin]


def rs_shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    """Array k's shape as the caller gave it."""
    return f5_rank_shape(q, k, I_EXTENTS + 8 * k)


def rs_named(who: String) -> String:
    """A function of mojolearn.recsys, or what has its whole name already (the estimator mojolearn.AlternatingLeastSquares)."""
    return who.copy() if who.startswith("mojolearn.") else String("mojolearn.recsys.") + who


def rs_refused(who: String, text: String) -> Error:
    return Error("ValueError: " + rs_named(who) + ": " + text)


def whole_numbers_kernel(src: IPtr, dst: FPtr, count: Int64):
    """An int32 matrix' numbers as float32, one a thread (the host casts such an array before the entry sees it)."""
    var t = launch_tid()
    if t < Int(count):
        dst[unsafe_offset=t] = Float32(src[unsafe_offset=t])


def _numbers_there(ctx: DeviceContext, address: Int, count: Int, there: Bool, dtype: Int) raises -> DeviceBuffer[DType.float32]:
    """`count` float32 numbers on the device: the lent ones themselves, the float32 of lent int32 ones, or the one upload."""
    if there and dtype == MEMBER_I32 and count > 0:
        var made = ctx.enqueue_create_buffer[DType.float32](count)
        ctx.enqueue_function[whole_numbers_kernel](IPtr(unsafe_from_address=address), FPtr(unsafe_from_address=Int(made.unsafe_ptr())), Int64(count),
                                                   grid_dim=(count + 255) // 256, block_dim=256)
        return made^
    return lent_words[DType.float32](ctx, address, count, there)


struct RunHead(ImplicitlyCopyable, Movable):
    """What a run's launches read beside the matrix (RI_SEED .. RI_B)."""

    var seed: UInt64
    var k: Int
    var fixed_user: Int
    var fixed_item: Int
    var a: Int
    var b: Int

    def __init__(out self, seed: UInt64, k: Int):
        self.seed = seed
        self.k = k
        self.fixed_user = -1
        self.fixed_item = -1
        self.a = 0
        self.b = 0


struct Interactions(Movable):
    """A rows x cols matrix of `entries` stored numbers (module note)."""

    var rows: Int
    var cols: Int
    var entries: Int
    var both: Bool
    var ints: Words
    var values: Words  # side 0's, then side 1's
    var host_ints: List[Int32]
    var host_values: List[Float32]
    var on_ints: List[DeviceBuffer[DType.int32]]
    var on_values: List[DeviceBuffer[DType.float32]]

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, slot: Int, name: String, who: String, both: Bool, head: RunHead) raises:
        """The array at address `slot`; `both`: held by its columns too."""
        var shape = rs_shape(q, slot)
        if a[unsafe_offset=slot] == 0:
            raise Error("TypeError: " + rs_named(who) + ": " + name + " is required")
        if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
            raise rs_refused(who, name + " must be a matrix with a row and a column or more, got shape " + f5_shape_text(shape))
        self.rows = shape[0]
        self.cols = shape[1]
        self.entries = 0
        self.both = both
        self.ints = Words()
        self.values = Words()
        self.host_ints = List[Int32]()
        self.host_values = List[Float32]()
        self.on_ints = List[DeviceBuffer[DType.int32]]()
        self.on_values = List[DeviceBuffer[DType.float32]]()
        var dtype = q[unsafe_offset=I_DTYPE + slot]
        if (dtype & SPARSE_LAYOUT_BIT) == 0 and self.rows > _MOST // self.cols:
            raise rs_refused(who, name + " has more than 2^31 - 1 numbers: give it as a sparse matrix")
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self._on_host(a[unsafe_offset=slot], dtype, rs_named(who), name, who, head)
        else:
            self._on_device(a[unsafe_offset=slot], dtype, rs_named(who), name, who, head)
        if not all_finite(self.values.at, self.entries, not MEMBER_ROUTE_COLUMN_HOST):
            raise rs_refused(who, name + " must not contain infs or NaNs")

    def __init__(out self, offsets: Words, places: List[Words], rows: Int, cols: Int, head: RunHead) raises:
        """A matrix with one entry a row, in the column that the whole numbers `places` name, one run behind another, where the column has them;
        `offsets`: 0, 1, .. rows. Held both ways; its values are zeros, which nothing reads."""
        self.rows = rows
        self.cols = cols
        self.entries = rows
        self.both = True
        self.ints = Words()
        self.values = Words()
        self.host_ints = List[Int32]()
        self.host_values = List[Float32]()
        self.on_ints = List[DeviceBuffer[DType.int32]]()
        self.on_values = List[DeviceBuffer[DType.float32]]()
        var who = String("the gradient")
        var name = String("the pairs")
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var columns = List[Int32](length=rows, fill=Int32(0))
            var numbers = List[Float32](length=rows, fill=Float32(0))
            var at = 0
            for k in range(len(places)):  # small-loop(one or two runs)
                unsafe_memcpy(dest=columns.unsafe_ptr().unsafe_offset(at), src=_I32H(unsafe_from_address=places[k].at), count=places[k].count)
                at += places[k].count
            var made = self._head(head)
            made.resize(self._room(name, who), Int32(0))
            var values = List[Float32](length=2 * rows, fill=Float32(0))
            self._both_sides(Int(made.unsafe_ptr()), Int(values.unsafe_ptr()), offsets.at, Int(columns.unsafe_ptr()), Int(numbers.unsafe_ptr()),
                             True, String("mojolearn.recsys"))
            _ = len(columns)  # read through their addresses above
            _ = len(numbers)
            self.ints = Words(Int(made.unsafe_ptr()), len(made))
            self.values = Words(Int(values.unsafe_ptr()), len(values))
            self.host_ints = made^
            self.host_values = values^
        else:
            var ctx = sequence_ctx()
            var starts = device_view[DType.int32](ctx, offsets.at, rows + 1)
            var columns = ctx.enqueue_create_buffer[DType.int32](rows)
            var numbers = ctx.enqueue_create_buffer[DType.float32](rows)
            numbers.enqueue_fill(Float32(0))
            var at = 0
            for k in range(len(places)):  # small-loop(one or two runs)
                var part = columns.create_sub_buffer[DType.int32](at, places[k].count)
                var run = device_view[DType.int32](ctx, places[k].at, places[k].count)
                ctx.enqueue_copy(dst_buf=part, src_buf=run)
                ctx.synchronize()
                _ = part^  # views, read by the copy the wait ended
                _ = run^
                at += places[k].count
            self._gathered(ctx, starts, columns, numbers, False, True, name, who, head)
            _ = starts^  # a view of the caller's words
            _ = columns^
            _ = numbers^

    def _head(self, head: RunHead) -> List[Int32]:
        var made = List[Int32](length=RI_HEAD, fill=Int32(0))
        made[RI_ROWS] = Int32(self.rows)
        made[RI_COLS] = Int32(self.cols)
        made[RI_ENTRIES] = Int32(self.entries)
        made[RI_PTR] = Int32(RI_HEAD)
        made[RI_PTR + 1] = Int32(RI_HEAD + self.rows + 1)
        made[RI_IDX] = Int32(self.columns_at())
        made[RI_IDX + 1] = Int32(self.columns_at() + self.entries)
        var parts = rs_seed_parts(head.seed)
        for k in range(4):  # small-loop(a seed's parts)
            made[RI_SEED + k] = Int32(parts[k])
        made[RI_K] = Int32(head.k)
        made[RI_FIXED] = Int32(head.fixed_user)
        made[RI_FIXED + 1] = Int32(head.fixed_item)
        made[RI_A] = Int32(head.a)
        made[RI_B] = Int32(head.b)
        return made^

    def columns_at(self) -> Int:
        """Where side 0's columns begin among the ints."""
        return RI_HEAD + self.rows + 1 + (self.cols + 1 if self.both else 0)

    def _room(self, name: String, who: String) raises -> Int:
        """The ints in all."""
        var count = self.columns_at() + (2 if self.both else 1) * self.entries
        if count > _MOST:
            raise rs_refused(who, name + " has more entries than one call's 32-bit places hold")
        return count

    def keep(self):
        """Named after the last wait for a launch that reads the matrix through its addresses."""
        pass

    def value(self, side: Int) -> Words:
        """The values of side `side`, in the order of its entries."""
        return self.values.part(side * self.entries, self.entries)

    # ---------------------------------------------------------------- the host column

    def _on_host(mut self, address: Int, dtype: Int, full: String, name: String, who: String, head: RunHead) raises:
        var held = SparseCsr32()
        var offsets = List[Int32]()
        var columns = List[Int32]()
        var numbers = List[Float32]()
        var ptr = 0
        var idx = 0
        var val = 0
        var ascend = True
        # (each list has its last size before its address is taken)
        if (dtype & SPARSE_LAYOUT_BIT) == 0:
            offsets = List[Int32](length=self.rows + 1, fill=Int32(0))
            ptr = Int(offsets.unsafe_ptr())
            self.entries = sparse_dense_row_counts(self.rows, self.cols, address, ptr)
            columns = List[Int32](length=max(self.entries, 1), fill=Int32(0))
            numbers = List[Float32](length=max(self.entries, 1), fill=Float32(0))
            idx = Int(columns.unsafe_ptr())
            val = Int(numbers.unsafe_ptr())
            if self.entries > 0:
                sparse_dense_fill(self.rows, self.cols, address, ptr, idx, val)
        else:
            var d = sparse_desc_read(address, self.rows, self.cols, full)
            if d.layout == SPARSE_COO:
                self.entries = coo_on_host(d, full, offsets, columns, numbers)
                ptr = Int(offsets.unsafe_ptr())
                idx = Int(columns.unsafe_ptr())
                val = Int(numbers.unsafe_ptr())
            else:
                held = sparse_admit_csr32(d, full, True, False, False)
                self.entries = held.nnz
                ascend = sparse_rows_canonical(held)
                ptr = held.block[0]
                idx = held.block[1]
                val = held.block[2]
        var made = self._head(head)
        made.resize(self._room(name, who), Int32(0))
        var values = List[Float32](length=max((2 if self.both else 1) * self.entries, 1), fill=Float32(0))
        var at = Int(made.unsafe_ptr())
        var to = Int(values.unsafe_ptr())
        if self.entries > 0:
            self._both_sides(at, to, ptr, idx, val, ascend, full)
        _ = len(held.block)  # read through the three addresses above
        _ = len(offsets)
        _ = len(columns)
        _ = len(numbers)
        self.ints = Words(at, len(made))
        self.values = Words(to, len(values))
        self.host_ints = made^
        self.host_values = values^

    def _both_sides(self, at: Int, to: Int, ptr: Int, idx: Int, val: Int, ascend: Bool, full: String) raises:
        """The sides written at `at` and `to` from a CSR's three arrays: side 0 as it is, or, of lines that do not ascend, as the transpose's
        transpose."""
        var n = self.entries
        var first = at + 4 * RI_HEAD
        var across = at + 4 * self.columns_at()
        var t_ptr = first + 4 * (self.rows + 1)
        var t_idx = across + 4 * n
        var t_val = to + 4 * n
        var spare_ptr = List[Int32]()
        var spare_idx = List[Int32]()
        var spare_val = List[Float32]()
        var status = 0
        if not self.both and not ascend:
            spare_ptr = List[Int32](length=self.cols + 1, fill=Int32(0))
            spare_idx = List[Int32](length=n, fill=Int32(0))
            spare_val = List[Float32](length=n, fill=Float32(0))
            t_ptr = Int(spare_ptr.unsafe_ptr())
            t_idx = Int(spare_idx.unsafe_ptr())
            t_val = Int(spare_val.unsafe_ptr())
        if self.both or not ascend:
            # (a CSR's arrays are the CSC arrays of its transpose)
            status = sparse_csc_to_csr[False](self.cols, self.rows, n, ptr, idx, val, t_ptr, t_idx, t_val, 0)
        if ascend:
            unsafe_memcpy(dest=_I32H(unsafe_from_address=first), src=_I32H(unsafe_from_address=ptr), count=self.rows + 1)
            unsafe_memcpy(dest=_I32H(unsafe_from_address=across), src=_I32H(unsafe_from_address=idx), count=n)
            unsafe_memcpy(dest=_F32H(unsafe_from_address=to), src=_F32H(unsafe_from_address=val), count=n)
        elif status == 0:
            status = sparse_csc_to_csr[False](self.rows, self.cols, n, t_ptr, t_idx, t_val, first, across, to, 0)
        _ = len(spare_ptr)  # read through their addresses above
        _ = len(spare_idx)
        _ = len(spare_val)
        if status != 0:
            raise Error("RuntimeError: " + full + ": the matrix' entries could not be put in order")

    # ---------------------------------------------------------------- the device column

    def _on_device(mut self, address: Int, dtype: Int, full: String, name: String, who: String, head: RunHead) raises:
        var ctx = sequence_ctx()
        var offsets = ctx.enqueue_create_buffer[DType.int32](1)  # (each of the three is made below)
        var columns = ctx.enqueue_create_buffer[DType.int32](1)
        var numbers = ctx.enqueue_create_buffer[DType.float32](1)
        var ascend = True
        var turned = False  # the three are the matrix by its columns
        if (dtype & SPARSE_LAYOUT_BIT) == 0:
            var dense = _numbers_there(ctx, address, self.rows * self.cols, on_device(dtype), dtype & 255)
            self.entries = dense_csr(ctx, Int(dense.unsafe_ptr()), self.rows, self.cols, False, offsets, columns, numbers)
            ctx.synchronize()
            _ = dense^  # read by the launches the wait ended
            self._gathered(ctx, offsets, columns, numbers, turned, ascend, name, who, head)
            return
        var w = _I64H(unsafe_from_address=address)
        var d = sparse_desc_read(address, self.rows, self.cols, full)
        var v_there = on_device(Int(w[unsafe_offset=5]))
        var i_there = on_device(Int(w[unsafe_offset=7]))
        var p_there = on_device(Int(w[unsafe_offset=9]))
        var home = HomeSparse()
        if ((i_there and d.index_dtype != MEMBER_I32) or (p_there and d.pointer_dtype != MEMBER_I32)
                or (v_there and d.data_dtype != MEMBER_F32 and d.data_dtype != MEMBER_I32) or ((i_there or p_there) and d.shift() != 0)):
            # (places wider than the launches read, or counted from 1: home once, counted)
            d = sparse_desc_read(home.address_of(address), self.rows, self.cols, full)
            v_there = False
            i_there = False
            p_there = False
        if d.nnz > _MOST or max(self.rows, self.cols) > _MOST - 1:
            raise Error(_bound_text(full))
        self.entries = d.nnz
        var p_held = List[Int32]()
        var i_held = List[Int32]()
        var v_held = List[Float32]()
        # each of the three arrays there: itself, or its one upload
        var starts = lent_words[DType.int32](
            ctx, d.pointers if p_there else _index_words(d.pointers, d.pointer_dtype, d.pointer_count(), d.shift(), p_held, full), d.pointer_count(), p_there)
        var across = lent_words[DType.int32](
            ctx, d.indices if i_there else _index_words(d.indices, d.index_dtype, d.nnz, d.shift(), i_held, full), d.nnz, i_there)
        var values = _numbers_there(ctx, d.data if v_there else _values_f32(d, v_held), d.nnz, v_there, d.data_dtype if v_there else MEMBER_F32)
        if d.layout == SPARSE_COO:
            if d.nnz > 0:
                var outside = 0
                if (lent_outside(Int(starts.unsafe_ptr()), d.nnz, self.rows, outside)
                        or lent_outside(Int(across.unsafe_ptr()), d.nnz, self.cols, outside)):
                    raise Error(_coo_bounds_text(full, self.rows, self.cols))
                self.entries = coo_ordered(ctx, self.rows, d.nnz, Int(starts.unsafe_ptr()), Int(across.unsafe_ptr()), Int(values.unsafe_ptr()),
                                           offsets, columns, numbers)
        else:
            turned = d.layout == SPARSE_CSC  # (its arrays are the CSR arrays of the transpose)
            var lines = self.cols if turned else self.rows
            var wide = self.rows if turned else self.cols
            var parts = LentParts()
            parts.put(LP_INDPTR, Int(starts.unsafe_ptr()), lines + 1)
            parts.put(LP_INDICES, Int(across.unsafe_ptr()), d.nnz)
            var at = 0
            var fault = lent_lines_fault(parts, p_held, i_held, lines, wide, at)
            if fault != 0:
                var code = CSR_STRUCTURE_LAST if fault == 1 else (CSR_STRUCTURE_OFFSETS if fault == 2 else CSR_STRUCTURE_COLUMN)
                raise Error(_structure_text(code, d.layout, lines, wide, d.nnz, full))
            ascend = parts.ascends
            swap(offsets, starts)
            swap(columns, across)
            swap(numbers, values)
        ctx.synchronize()
        _ = len(p_held)  # read by the uploads the wait ended, as the caller's own arrays and those brought home are
        _ = len(i_held)
        _ = len(v_held)
        _ = len(home.words)
        self._gathered(ctx, offsets, columns, numbers, turned, ascend, name, who, head)
        _ = starts^  # a COO's arrays, read by the launches the waits above ended
        _ = across^
        _ = values^

    def _gathered(mut self, ctx: DeviceContext, offsets: DeviceBuffer[DType.int32], columns: DeviceBuffer[DType.int32],
                  numbers: DeviceBuffer[DType.float32], turned: Bool, ascend: Bool, name: String, who: String, head: RunHead) raises:
        """The run of ints and the values, from a CSR on the device (`turned`: of the transpose)."""
        var made = ctx.enqueue_create_buffer[DType.int32](self._room(name, who))
        var values = ctx.enqueue_create_buffer[DType.float32](max((2 if self.both else 1) * self.entries, 1))
        made.enqueue_fill(Int32(0))
        var words = self._head(head)
        var top = made.create_sub_buffer[DType.int32](0, RI_HEAD)
        ctx.enqueue_copy(dst_buf=top, src_ptr=words.unsafe_ptr())
        var lines = self.cols if turned else self.rows
        var wide = self.rows if turned else self.cols
        var other_offsets = ctx.enqueue_create_buffer[DType.int32](1)  # (`csr_turned` makes the three)
        var other_columns = ctx.enqueue_create_buffer[DType.int32](1)
        var other_numbers = ctx.enqueue_create_buffer[DType.float32](1)
        if self.entries > 0:
            if self.both or turned or not ascend:
                csr_turned(ctx, lines, wide, self.entries, Int(offsets.unsafe_ptr()), Int(columns.unsafe_ptr()), Int(numbers.unsafe_ptr()),
                           other_offsets, other_columns, other_numbers)
                self._laid(ctx, made, values, 0 if turned else 1, other_offsets, other_columns, other_numbers)
            if ascend:
                self._laid(ctx, made, values, 1 if turned else 0, offsets, columns, numbers)
            elif not turned or self.both:
                # (the transpose of what was just made, whose lines ascend whatever the given ones did)
                var own_offsets = ctx.enqueue_create_buffer[DType.int32](1)
                var own_columns = ctx.enqueue_create_buffer[DType.int32](1)
                var own_numbers = ctx.enqueue_create_buffer[DType.float32](1)
                csr_turned(ctx, wide, lines, self.entries, Int(other_offsets.unsafe_ptr()), Int(other_columns.unsafe_ptr()),
                           Int(other_numbers.unsafe_ptr()), own_offsets, own_columns, own_numbers)
                self._laid(ctx, made, values, 1 if turned else 0, own_offsets, own_columns, own_numbers)
                ctx.synchronize()
                _ = own_offsets^  # read by the copies the wait ended
                _ = own_columns^
                _ = own_numbers^
        ctx.synchronize()
        _ = len(words)
        _ = top^
        _ = other_offsets^
        _ = other_columns^
        _ = other_numbers^
        self.ints = Words(Int(made.unsafe_ptr()), len(made))
        self.values = Words(Int(values.unsafe_ptr()), len(values))
        self.on_ints.append(made^)
        self.on_values.append(values^)

    def _laid(self, ctx: DeviceContext, mut made: DeviceBuffer[DType.int32], mut values: DeviceBuffer[DType.float32], side: Int,
              offsets: DeviceBuffer[DType.int32], columns: DeviceBuffer[DType.int32], numbers: DeviceBuffer[DType.float32]) raises:
        """One side's three arrays copied to their places; nothing for side 1 of a matrix held by its rows alone. The views are of `made`'s and
        `values`' words, which outlive the copies."""
        if side == 1 and not self.both:
            return
        var count = (self.cols if side == 1 else self.rows) + 1
        var first = made.create_sub_buffer[DType.int32](RI_HEAD + side * (self.rows + 1), count)
        var across = made.create_sub_buffer[DType.int32](self.columns_at() + side * self.entries, self.entries)
        var own = values.create_sub_buffer[DType.float32](side * self.entries, self.entries)
        ctx.enqueue_copy(dst_buf=first, src_buf=offsets)
        ctx.enqueue_copy(dst_buf=across, src_buf=columns)
        ctx.enqueue_copy(dst_buf=own, src_buf=numbers)
        ctx.synchronize()
        _ = first^  # views, read by the copies the wait ended
        _ = across^
        _ = own^


struct HeldInts(Movable):
    """The caller's int32 arrays where the launches read them."""

    var on: List[DeviceBuffer[DType.int32]]

    def __init__(out self):
        self.on = List[DeviceBuffer[DType.int32]]()

    def keep(self):
        """Named after the last wait for a launch that reads one of the arrays."""
        pass

    def take(mut self, address: Int, count: Int, there: Bool) raises -> Words:
        """`count` whole numbers at `address`: themselves, or uploaded once. Waits for an upload."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return Words(address, count)
        else:
            if there or count < 1:
                return Words(address, count)
            var ctx = sequence_ctx()
            var made = lent_words[DType.int32](ctx, address, count, False)
            ctx.synchronize()
            var at = Int(made.unsafe_ptr())
            self.on.append(made^)
            return Words(at, count)
