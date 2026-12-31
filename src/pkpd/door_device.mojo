# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PASSES AROUND THE ENGINE WHERE THE CALLER'S ARRAYS LIE (pharmacometrics.simulate, pharmadev.pbpk_simulate given an array
on the device): what pkpd/door_run.mojo does over the host's cores, one launch each on the session's queue. The subjects
found from ID, the per-subject rows, the rate matrices, the statistics' columns and the tangent units; a unit's numbers are
made by door_run.mojo's own bodies. One word comes home for the number of subjects and one for each step that can refuse.

`PkLent` is the call's record: whether an array is lent, the words the call makes for itself, the hand-off words the engine's
table takes (core/device_lent.mojo). A call given host arrays makes one and asks it once a step. Enqueued work reads rooms of
the record only, so nothing here waits but the two words. No module state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.device_fold import device_exclusive_scan_total, scan_total_blocks
from core.device_lent import LentAnswers, LentSlots, device_view, words_home
from core.device_write import on_device
from core.member_dtypes import MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.transfer import transfer_download_list
from pkpd.codes import PK3_PARAMS, PK_STAT_WORDS
from pkpd.door_run import pk_catalogue_fill, pk_tangent_unit

comptime _F = MutPointer[Float32, MutAnyOrigin]
comptime _I = MutPointer[Int32, MutAnyOrigin]
comptime _L = MutPointer[Int64, MutAnyOrigin]
comptime _TPB = 128

#: `rows_kernel`'s modes: every word `value`, one row for every subject, a row a subject, every word the one at `src`
comptime ROWS_VALUE = 0
comptime ROWS_SHARED = 1
comptime ROWS_EACH = 2
comptime ROWS_ONE = 3


@always_inline
def _thread() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(n: Int) -> Int:
    return max((n + _TPB - 1) // _TPB, 1)


@always_inline
def _fp(address: Int) -> _F:
    return _F(unsafe_from_address=address)


@always_inline
def _ip(address: Int) -> _I:
    return _I(unsafe_from_address=address)


def _host_library() raises:
    raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")


# ---------------------------------------------------------------- the kernels


def id_change_kernel[D: DType](ids: MutPointer[Scalar[D], MutAnyOrigin], flags: _I, rows: Int32):
    """One record a thread: 1 where its ID differs from the one before it."""
    var r = _thread()
    if r < Int(rows):
        flags[unsafe_offset=r] = Int32(1) if r > 0 and ids[unsafe_offset=r] != ids[unsafe_offset=r - 1] else Int32(0)


def subject_place_kernel[D: DType](ids: MutPointer[Scalar[D], MutAnyOrigin], before: _I, offsets: _I, names: _L, rows: Int32,
                                   s: Int32):
    """One record a thread: a subject's first record writes its offset and its ID (`before`: the changes before a record)."""
    var r = _thread()
    if r >= Int(rows):
        return
    if r == 0:
        offsets[unsafe_offset=0] = Int32(0)
        offsets[unsafe_offset=Int(s)] = rows
        names[unsafe_offset=0] = Int64(ids[unsafe_offset=0])
    elif ids[unsafe_offset=r] != ids[unsafe_offset=r - 1]:
        var at = Int(before[unsafe_offset=r]) + 1
        offsets[unsafe_offset=at] = Int32(r)
        names[unsafe_offset=at] = Int64(ids[unsafe_offset=r])


def rows_kernel(dst: _F, src: _F, mode: Int32, value: Float32, s: Int32, width: Int32, stride: Int32, at: Int32):
    """One word a thread: word k of subject i's row at dst[i stride + at + k]."""
    var t = _thread()
    var w = Int(width)
    if t >= Int(s) * w:
        return
    var i = t // w
    var k = t - i * w
    var v = value
    if mode == ROWS_SHARED:
        v = src[unsafe_offset=k]
    elif mode == ROWS_EACH:
        v = src[unsafe_offset=t]
    elif mode == ROWS_ONE:
        v = src[unsafe_offset=0]
    dst[unsafe_offset=i * Int(stride) + Int(at) + k] = v


def rate_rows_kernel(dst: _F, src: _F, shared: Int32, n: Int32, stride: Int32, s: Int32):
    """One word a thread: `pk_rate_rows`, the row-major K into each subject's column-major words."""
    var t = _thread()
    var m = Int(n)
    if t >= Int(s) * m * m:
        return
    var i = t // (m * m)
    var r = (t - i * m * m) // m
    var c = t - i * m * m - r * m
    dst[unsafe_offset=i * Int(stride) + r + c * m] = src[unsafe_offset=(0 if shared != 0 else i * m * m) + r * m + c]


def catalogue_kernel(given: _F, dst: _F, refused: _I, code: Int32, w: Int32, n: Int32, stride: Int32, s: Int32):
    """One subject a thread: `pk_catalogue_fill`; 1 at refused[i], and at refused[s], where a parameter is refused."""
    var i = _thread()
    if i >= Int(s):
        return
    if not pk_catalogue_fill(Int(code), given, i * Int(w), Int(n), dst, i * Int(stride)):
        refused[unsafe_offset=i] = Int32(1)
        refused[unsafe_offset=Int(s)] = Int32(1)


def reorder3_kernel(given: _F, dst: _F, s: Int32):
    """One word a thread: `pk_reorder3`, (KA, CL .. V3) into (CL .. V3, KA)."""
    var t = _thread()
    if t >= Int(s) * PK3_PARAMS:
        return
    var i = t // PK3_PARAMS
    var k = t - i * PK3_PARAMS
    dst[unsafe_offset=t] = given[unsafe_offset=i * PK3_PARAMS + (k + 1 if k < PK3_PARAMS - 1 else 0)]


def status_any_kernel(stats: _I, flag: _I, units: Int32):
    var i = _thread()
    if i < Int(units) and stats[unsafe_offset=i * PK_STAT_WORDS] != 0:
        flag[unsafe_offset=0] = Int32(1)


def stats_pack_kernel(stats: _I, nfev: _I, njev: _I, nlu: _I, nsteps: _I, s: Int32):
    """One subject a thread: its four counters into the four answers."""
    var i = _thread()
    if i >= Int(s):
        return
    nfev[unsafe_offset=i] = stats[unsafe_offset=i * PK_STAT_WORDS + 2]
    njev[unsafe_offset=i] = stats[unsafe_offset=i * PK_STAT_WORDS + 3]
    nlu[unsafe_offset=i] = stats[unsafe_offset=i * PK_STAT_WORDS + 4]
    nsteps[unsafe_offset=i] = stats[unsafe_offset=i * PK_STAT_WORDS + 5]


def tangent_unit_kernel(base: _F, given: _F, dmod: _F, x0: _F, row: _F, tdmod: _F, tx0: _F, scratch: _F, group: Int32,
                        three: Int32, code: Int32, ka_first: Int32, linear: Int32, m: Int32, s: Int32, dirs: Int32,
                        base_stride: Int32, given_w: Int32, row_stride: Int32, half: Int32):
    """One unit a thread: pkpd/door_run.mojo `pk_tangent_unit`."""
    var u = _thread()
    if u < Int(dirs) * Int(s):
        pk_tangent_unit(base, given, dmod, x0, row, tdmod, tx0, scratch, u * 2 * Int(m) * Int(m), Int(group), three != 0,
                        Int(code), ka_first != 0, linear != 0, Int(m), Int(s), Int(base_stride), Int(given_w),
                        Int(row_stride), Int(half), u)


def tile_kernel(src: _I, dst: _I, rows: Int32, total: Int64):
    """One record a thread: a 4-byte column repeated once a direction (`pk_tangent_columns`)."""
    var r = _thread()
    if r < Int(total):
        dst[unsafe_offset=r] = src[unsafe_offset=r % Int(rows)]


def unit_offsets_kernel(offsets: _I, dst: _I, s: Int32, rows: Int32, units: Int32):
    """One unit a thread, and one for the end: `pk_tangent_offsets`."""
    var u = _thread()
    if u < Int(units):
        dst[unsafe_offset=u] = Int32((u // Int(s)) * Int(rows)) + offsets[unsafe_offset=u % Int(s)]
    elif u == Int(units):
        dst[unsafe_offset=u] = Int32((u // Int(s)) * Int(rows))


def tangent_pack_kernel(src: _F, dst: _F, rows: Int64, m: Int32, dirs: Int32):
    """One word a thread: `pk_tangent_pack`."""
    var t = _thread()
    if t >= Int(rows) * Int(m) * Int(dirs):
        return
    var d = t % Int(dirs)
    var ri = t // Int(dirs)
    var r = ri // Int(m)
    var i = ri - r * Int(m)
    dst[unsafe_offset=t] = src[unsafe_offset=(d * Int(rows) + r) * 2 * Int(m) + Int(m) + i]


# ---------------------------------------------------------------- the call


struct PkLent(Movable):
    """One call of the engine's entries (module note). Named after its last run by `keep`."""
    var there: Bool
    var rooms: LentAnswers
    var slots: LentSlots

    def __init__(out self, there: Bool):
        self.there = there
        self.rooms = LentAnswers(there)
        self.slots = LentSlots()

    def keep(self):
        pass

    def room(mut self, words: Int, zeros: Bool = False) raises -> Int:
        return self.rooms.room(words, zeros)

    def word(mut self, address: Int, words: Int) raises -> Int:
        """What the engine's table takes for `words` 4-byte words: a hand-off word in a lent call, else the host address."""
        return self.slots.word(address, words, self.there)

    def source(mut self, address: Int, words: Int, dtype_word: Int) raises -> Int:
        """The device address of an array of a lent call: its own where it is lent, a host one's words sent there once. 0 for
        an array not given."""
        if address == 0 or words < 1 or on_device(dtype_word):
            return address
        var at = self.rooms.room(words)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host_library()
        else:
            var ctx = sequence_ctx()
            var to = device_view[DType.float32](ctx, at, words)
            ctx.enqueue_copy(dst_buf=to, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address))
            ctx.synchronize()  # (the host words may be a list of the caller of this function)
            _ = to^  # a view of the room, written by the copy above
        return at

    # ---- the subjects

    def subjects(mut self, ids: Int, dtype_word: Int, rows: Int, mut names: Int, mut offsets: Int) raises -> Int:
        """The subjects of the `rows` >= 1 records: their count s, their IDs (int64) at `names` and the s + 1 int32 offsets
        of their records at `offsets`, on the device. A new one wherever the ID changes; one, numbered 1, for `ids` 0."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host_library()
            return 0
        else:
            var ctx = sequence_ctx()
            if ids == 0:
                var ends: List[Int32] = [Int32(0), Int32(rows)]
                var one: List[Int64] = [Int64(1)]
                offsets = self.source(Int(ends.unsafe_ptr()), 2, 0)
                names = self.source(Int(one.unsafe_ptr()), 2, 0)
                _ = len(ends)  # read by the copies, which have waited
                _ = len(one)
                return 1
            # (the generated call widens a host int32 ID; one lent on the device comes in its own width)
            var wide = not on_device(dtype_word) or (dtype_word & 0xFF) == MEMBER_I64
            var at = self.source(ids, rows * (2 if wide else 1), dtype_word)
            var flags = ctx.enqueue_create_buffer[DType.int32](rows + 1)
            var blocks = ctx.enqueue_create_buffer[DType.int32](scan_total_blocks(rows))
            if wide:
                ctx.enqueue_function[id_change_kernel[DType.int64]](
                    _L(unsafe_from_address=at), flags.unsafe_ptr(), Int32(rows), grid_dim=_grid(rows), block_dim=_TPB)
            else:
                ctx.enqueue_function[id_change_kernel[DType.int32]](
                    _ip(at), flags.unsafe_ptr(), Int32(rows), grid_dim=_grid(rows), block_dim=_TPB)
            device_exclusive_scan_total(ctx, flags, rows, blocks)
            var end = flags.create_sub_buffer[DType.int32](rows, 1)
            var s = 1 + Int(transfer_download_list[DType.int32](ctx, end, 1)[0])
            _ = end^
            _ = blocks^
            offsets = self.rooms.room(s + 1)
            names = self.rooms.room(2 * s)
            if wide:
                ctx.enqueue_function[subject_place_kernel[DType.int64]](
                    _L(unsafe_from_address=at), flags.unsafe_ptr(), _ip(offsets), _L(unsafe_from_address=names), Int32(rows),
                    Int32(s), grid_dim=_grid(rows), block_dim=_TPB)
            else:
                ctx.enqueue_function[subject_place_kernel[DType.int32]](
                    _ip(at), flags.unsafe_ptr(), _ip(offsets), _L(unsafe_from_address=names), Int32(rows), Int32(s),
                    grid_dim=_grid(rows), block_dim=_TPB)
            ctx.synchronize()
            _ = flags^  # read by the launch above
            return s

    def name(self, names: Int, i: Int) raises -> String:
        """Subject i's ID, for the words of a refusal."""
        return String(words_home[DType.int64](names + 8 * i, 1)[0])

    # ---- the per-subject rows

    def rows(self, dst: Int, src: Int, mode: Int, value: Float32, s: Int, width: Int, stride: Int, at: Int) raises:
        """`pk_rows_fill` / `pk_rows_copy` into the room at `dst` (ROWS_*; `src` on the device)."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host_library()
        else:
            sequence_ctx().enqueue_function[rows_kernel](
                _fp(dst), _fp(src if src != 0 else dst), Int32(mode), value, Int32(s), Int32(width), Int32(stride), Int32(at),
                grid_dim=_grid(s * width), block_dim=_TPB)

    def rate_rows(self, dst: Int, src: Int, shared: Bool, n: Int, stride: Int, s: Int) raises:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host_library()
        else:
            sequence_ctx().enqueue_function[rate_rows_kernel](
                _fp(dst), _fp(src), Int32(1 if shared else 0), Int32(n), Int32(stride), Int32(s), grid_dim=_grid(s * n * n),
                block_dim=_TPB)

    def catalogue(mut self, code: Int, given: Int, w: Int, s: Int, n: Int, dst: Int, stride: Int) raises -> Int:
        """`pk_catalogue_matrices`: the lowest refused subject, or -1. Waits for one word; for the subjects' own only where
        one is refused."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host_library()
            return -1
        else:
            var ctx = sequence_ctx()
            var refused = self.rooms.room(s + 1, True)
            ctx.enqueue_function[catalogue_kernel](
                _fp(given), _fp(dst), _ip(refused), Int32(code), Int32(w), Int32(n), Int32(stride), Int32(s),
                grid_dim=_grid(s), block_dim=_TPB)
            if words_home[DType.int32](refused + 4 * s, 1)[0] == 0:
                return -1
            return _first(words_home[DType.int32](refused, s), s, 1)

    def reorder3(self, given: Int, dst: Int, s: Int) raises:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host_library()
        else:
            sequence_ctx().enqueue_function[reorder3_kernel](
                _fp(given), _fp(dst), Int32(s), grid_dim=_grid(s * PK3_PARAMS), block_dim=_TPB)

    # ---- the answers

    def failure(mut self, stats: Int, units: Int, mut code: Int, mut row: Int) raises -> Int:
        """The lowest unit whose status word is not 0 (its code and record), or -1. Waits for one word."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host_library()
            return -1
        else:
            var ctx = sequence_ctx()
            var flag = self.rooms.room(1, True)
            ctx.enqueue_function[status_any_kernel](_ip(stats), _ip(flag), Int32(units), grid_dim=_grid(units), block_dim=_TPB)
            if words_home[DType.int32](flag, 1)[0] == 0:
                return -1
            var home = words_home[DType.int32](stats, units * PK_STAT_WORDS)  # (a refused call: its words)
            var i = _first(home, units, PK_STAT_WORDS)
            code = Int(home[i * PK_STAT_WORDS])
            row = Int(home[i * PK_STAT_WORDS + 1])
            return i

    def pack_stats(self, stats: Int, nfev: Int, njev: Int, nlu: Int, nsteps: Int, s: Int) raises:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host_library()
        else:
            sequence_ctx().enqueue_function[stats_pack_kernel](
                _ip(stats), _ip(nfev), _ip(njev), _ip(nlu), _ip(nsteps), Int32(s), grid_dim=_grid(s), block_dim=_TPB)

    def copy(self, dst: Int, src: Int, words: Int) raises:
        """`words` 4-byte whole-number words from device to device."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host_library()
        else:
            sequence_ctx().enqueue_function[tile_kernel](
                _ip(src), _ip(dst), Int32(words), Int64(words), grid_dim=_grid(words), block_dim=_TPB)

    # ---- the tangent units

    def tangent_columns(mut self, columns: List[Int], rows: Int, dirs: Int, mut tiled: List[Int]) raises:
        """`pk_tangent_columns` of columns on the device (0: not given)."""
        for k in range(len(columns)):  # small-loop(the eight record columns)
            if columns[k] == 0:
                tiled.append(0)
                continue
            var to = self.rooms.room(rows * dirs)
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                sequence_ctx().enqueue_function[tile_kernel](
                    _ip(columns[k]), _ip(to), Int32(rows), Int64(rows * dirs), grid_dim=_grid(rows * dirs), block_dim=_TPB)
            tiled.append(to)

    def tangent_offsets(mut self, offsets: Int, s: Int, rows: Int, dirs: Int) raises -> Int:
        var units = dirs * s
        var to = self.rooms.room(units + 1)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host_library()
        else:
            sequence_ctx().enqueue_function[unit_offsets_kernel](
                _ip(offsets), _ip(to), Int32(s), Int32(rows), Int32(units), grid_dim=_grid(units + 1), block_dim=_TPB)
        return to

    def tangent_pack(self, amounts: Int, rows: Int, m: Int, dirs: Int, dst: Int) raises:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host_library()
        else:
            sequence_ctx().enqueue_function[tangent_pack_kernel](
                _fp(amounts), _fp(dst), Int64(rows), Int32(m), Int32(dirs), grid_dim=_grid(rows * m * dirs), block_dim=_TPB)


def _first(words: List[Int32], units: Int, stride: Int) -> Int:
    """The lowest unit whose word is not 0 (a refused call's words)."""
    for i in range(units):  # small-loop(a refused call: up to its first refused unit)
        if words[i * stride] != 0:
            return i
    return -1


def pk_tangent_units_device(ctx: DeviceContext, group: Int, three: Bool, code: Int, ka_first: Bool, linear: Bool, m: Int,
                            s: Int, dirs: Int, base: Int, base_stride: Int, given: Int, given_w: Int, dmod: Int, x0: Int,
                            row: Int, row_stride: Int, tdmod: Int, tx0: Int, half: Int) raises:
    """`pk_tangent_units` over device addresses, one launch on `ctx` (`given` 0 where the group reads none). Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _host_library()
    else:
        var units = dirs * s
        var scratch = ctx.enqueue_create_buffer[DType.float32](max(units * 2 * m * m, 1))
        ctx.enqueue_function[tangent_unit_kernel](
            _fp(base), _fp(given if given != 0 else base), _fp(dmod), _fp(x0), _fp(row), _fp(tdmod), _fp(tx0),
            scratch.unsafe_ptr(), Int32(group), Int32(1 if three else 0), Int32(code), Int32(1 if ka_first else 0),
            Int32(1 if linear else 0), Int32(m), Int32(s), Int32(dirs), Int32(base_stride), Int32(given_w),
            Int32(row_stride), Int32(half), grid_dim=_grid(units), block_dim=_TPB)
        ctx.synchronize()
        _ = scratch^  # written by the launch above
