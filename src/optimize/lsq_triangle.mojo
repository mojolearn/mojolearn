# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TRIANGLE OF A TALL MATRIX OF BINARY64 WORDS, for the least-squares solves in float64 (lane S10e, 2027-01-02): what x_decomp/householder_qr.mojo
`qr_factor` and its host twin are to a float32 solve. Those kernels are tuned (slabs of 32 float32 words in a block's shared memory) and stay as they
are; `triangle_enqueue` and `lsq_host_factor` (optimize/lsq_point.mojo) choose by the word when they are compiled.

THE ORDER, from the sizes alone. The `tall` x `wide` matrix is cut into blocks of TG_ROWS `wide` consecutive rows (the last one shorter); each block is
brought to a triangle by Householder reflections, a column after a column; the triangles' rows are the next level's matrix, until one block is left.
Every block of a level at once. Nothing moves between levels: triangle b stays at the head of its block, `span` rows from the next one's.

A REFLECTION of column j is three steps, and their arithmetic is optimize/lsq_chain_cells.mojo `chain_reflect`'s:
  open    a unit a block: the size of the column below row j, the reflection's scalar, the column over its first word
  gather  a unit a block and a column k > j: the sum of that column against the reflection, and row j's own word
  sweep   a unit a block and a row below j: the row less its share
Few columns: one unit does the steps of a whole block, in one launch a level. More: each step is a launch. THE COST RULE (`_by_columns`): a thread's
words of a block against three launches a column (optimize/words.mojo OPT_LP_LAUNCH_WORDS). REASONED, NOT MEASURED; the words are the same either way.

No allocation, no state. The matrix is destroyed."""
from std.math import ceildiv
from max.gpu.host import DeviceContext
from core.host_column import host_items
from core.launch_words import launch_tid as _gid
from core.width_words import ueq, uneg
from optimize.lsq_chain_cells import _fma, _mul, _reflector, _root, _scaled, _sub
from optimize.width_vectors import is_zero, word_at, wone, wzero
from optimize.words import OPT_LP_LAUNCH_WORDS
from pkpd.width_steps import WPtr

#: the rows of a block, in the matrix's widths
comptime TG_ROWS = 4
#: threads a block of a launch
comptime _TPB = 64
#: a block's words in `room` behind its `wide` shares: the reflection's scalar, and whether there is one
comptime _TAU = 0
comptime _LIVE = 1
comptime _OWN = 2


struct TriangleLevel(ImplicitlyCopyable, Movable):
    """One level: `rows` rows of `wide` words in runs of `wide`, each run `span` rows behind the one before it (at first `wide`: the matrix itself)."""

    var rows: Int
    var wide: Int
    var span: Int

    @always_inline
    def __init__(out self, rows: Int, wide: Int, span: Int):
        self.rows = rows
        self.wide = wide
        self.span = span

    @always_inline
    def blocks(self) -> Int:
        return ceildiv(self.rows, TG_ROWS * self.wide)

    @always_inline
    def held(self, b: Int) -> Int:
        """Block b's rows."""
        return min(TG_ROWS * self.wide, self.rows - b * TG_ROWS * self.wide)

    @always_inline
    def row(self, b: Int, i: Int) -> Int:
        """The first word of block b's row i."""
        var run = i // self.wide
        return ((TG_ROWS * b + run) * self.span + i - run * self.wide) * self.wide

    @always_inline
    def next(self) -> Self:
        var last = self.blocks() - 1
        return Self(last * self.wide + min(self.wide, self.held(last)), self.wide, TG_ROWS * self.span)


@always_inline
def triangle_room(tall: Int, wide: Int) -> Int:
    """The words the reductions work in."""
    return ceildiv(max(tall, 1), TG_ROWS * wide) * (wide + _OWN)


@always_inline
def _by_columns(wide: Int) -> Bool:
    return 4 * TG_ROWS * wide * wide > 3 * OPT_LP_LAUNCH_WORDS


# ---------------------------------------------------------------- the steps


@always_inline
def triangle_open[W: DType, //](a: WPtr[W], room: WPtr[W], s: TriangleLevel, b: Int, j: Int):
    """Block b's column j: its reflection, left below row j, its scalar and mark in the block's own words. A column of zeros is left."""
    var own = room.unsafe_offset(b * (s.wide + _OWN) + s.wide)
    var rows = s.held(b)
    var rest = wzero[W]()
    for i in range(j + 1, rows):  # the column, ascending
        var v = a[unsafe_offset=s.row(b, i) + j]
        rest = _fma[W](v, v, rest)
    if is_zero(rest):
        own[unsafe_offset=_LIVE] = wzero[W]()
        return
    var x0 = a[unsafe_offset=s.row(b, j) + j]
    var diagonal = wzero[W]()
    var tau = wzero[W]()
    var over = _reflector[W](x0, _root[W](_fma[W](x0, x0, rest)), diagonal, tau)
    for i in range(j + 1, rows):  # the rows below
        var at = s.row(b, i) + j
        a[unsafe_offset=at] = _mul[W](a[unsafe_offset=at], over)
    a[unsafe_offset=s.row(b, j) + j] = diagonal
    own[unsafe_offset=_TAU] = tau
    own[unsafe_offset=_LIVE] = wone[W]()


@always_inline
def triangle_gather[W: DType, //](a: WPtr[W], room: WPtr[W], s: TriangleLevel, b: Int, j: Int, k: Int):
    """Column k > j of block b against the reflection: its share, and row j's word less it."""
    var mine = room.unsafe_offset(b * (s.wide + _OWN))
    if ueq(mine[unsafe_offset=s.wide + _LIVE], wzero[W]()):
        return
    var top = s.row(b, j) + k
    var acc = a[unsafe_offset=top]
    for i in range(j + 1, s.held(b)):  # the rows below, ascending
        var at = s.row(b, i)
        acc = _fma[W](a[unsafe_offset=at + j], a[unsafe_offset=at + k], acc)
    var share = _scaled[W](mine[unsafe_offset=s.wide + _TAU], acc)
    mine[unsafe_offset=k] = share
    a[unsafe_offset=top] = _sub[W](a[unsafe_offset=top], share)


@always_inline
def triangle_sweep[W: DType, //](a: WPtr[W], room: WPtr[W], s: TriangleLevel, b: Int, j: Int, i: Int):
    """Row i > j of block b less its share, and 0 in column j."""
    var mine = room.unsafe_offset(b * (s.wide + _OWN))
    if ueq(mine[unsafe_offset=s.wide + _LIVE], wzero[W]()):
        return
    var at = s.row(b, i)
    var v = uneg(a[unsafe_offset=at + j])
    for k in range(j + 1, s.wide):  # one row
        a[unsafe_offset=at + k] = _fma[W](v, mine[unsafe_offset=k], a[unsafe_offset=at + k])
    a[unsafe_offset=at + j] = wzero[W]()


@always_inline
def triangle_block[W: DType, //](a: WPtr[W], room: WPtr[W], s: TriangleLevel, b: Int):
    """Block b whole, in one unit."""
    var rows = s.held(b)
    for j in range(min(s.wide, rows - 1)):  # the columns
        triangle_open(a, room, s, b, j)
        for k in range(j + 1, s.wide):  # the columns behind it
            triangle_gather(a, room, s, b, j, k)
        for i in range(j + 1, rows):  # the rows below it
            triangle_sweep(a, room, s, b, j, i)


@always_inline
def triangle_word[W: DType, //](a: WPtr[W], rows: Int, wide: Int, t: Int) -> Scalar[W]:
    """Word t of the wide x wide triangle, from the last block's first rows (`rows` of them hold something)."""
    var i = t // wide
    return a[unsafe_offset=t] if t - i * wide >= i and i < rows else wzero[W]()


# ---------------------------------------------------------------- the device


def triangle_block_kernel[W: DType](a: WPtr[W], room: WPtr[W], rows: Int64, wide: Int32, span: Int64):
    var s = TriangleLevel(Int(rows), Int(wide), Int(span))
    var b = _gid()
    if b < s.blocks():
        triangle_block(a, room, s, b)


def triangle_open_kernel[W: DType](a: WPtr[W], room: WPtr[W], rows: Int64, wide: Int32, span: Int64, column: Int32):
    var s = TriangleLevel(Int(rows), Int(wide), Int(span))
    var b = _gid()
    if b < s.blocks():
        if Int(column) < s.held(b) - 1:
            triangle_open(a, room, s, b, Int(column))
        else:  # (a short block has no row below this column)
            room[unsafe_offset=b * (s.wide + _OWN) + s.wide + _LIVE] = wzero[W]()


def triangle_gather_kernel[W: DType](a: WPtr[W], room: WPtr[W], rows: Int64, wide: Int32, span: Int64, column: Int32):
    var s = TriangleLevel(Int(rows), Int(wide), Int(span))
    var j = Int(column)
    var each = s.wide - j - 1
    var t = _gid()
    if t < s.blocks() * each:
        var b = t // each
        triangle_gather(a, room, s, b, j, j + 1 + t - b * each)


def triangle_sweep_kernel[W: DType](a: WPtr[W], room: WPtr[W], rows: Int64, wide: Int32, span: Int64, column: Int32):
    """Thread t: row t of the level (the blocks' rows, one behind another)."""
    var s = TriangleLevel(Int(rows), Int(wide), Int(span))
    var t = _gid()
    if t < s.rows:
        var b = t // (TG_ROWS * s.wide)
        var i = t - b * TG_ROWS * s.wide
        if i > Int(column):
            triangle_sweep(a, room, s, b, Int(column), i)


def triangle_copy_kernel[W: DType](a: WPtr[W], r: WPtr[W], rows: Int64, wide: Int32):
    var t = _gid()
    if t < Int(wide) * Int(wide):
        r[unsafe_offset=t] = triangle_word(a, Int(rows), Int(wide), t)


@always_inline
def _grid(count: Int) -> Int:
    return ceildiv(max(count, 1), _TPB)


def triangle_enqueue[W: DType, //](ctx: DeviceContext, a: WPtr[W], room: WPtr[W], r: WPtr[W], tall: Int, wide: Int) raises:
    """R (wide x wide, zeros below its diagonal) of the `tall` x `wide` matrix at a, `tall` at least 1, into r; `room`: `triangle_room` words. Enqueued
    only: the caller names the three buffers past its wait."""
    var s = TriangleLevel(tall, wide, wide)
    while True:  # driver-loop: over the levels (the logarithm of the rows over the columns)
        var blocks = s.blocks()
        var rows = Int64(s.rows)
        var span = Int64(s.span)
        if not _by_columns(wide):
            ctx.enqueue_function[triangle_block_kernel[W]](a, room, rows, Int32(wide), span, grid_dim=_grid(blocks), block_dim=_TPB)
        else:
            for j in range(min(wide, s.held(0) - 1)):  # driver-loop: over the columns
                ctx.enqueue_function[triangle_open_kernel[W]](a, room, rows, Int32(wide), span, Int32(j), grid_dim=_grid(blocks), block_dim=_TPB)
                if j + 1 < wide:
                    ctx.enqueue_function[triangle_gather_kernel[W]](a, room, rows, Int32(wide), span, Int32(j), grid_dim=_grid(blocks * (wide - j - 1)),
                                                                    block_dim=_TPB)
                ctx.enqueue_function[triangle_sweep_kernel[W]](a, room, rows, Int32(wide), span, Int32(j), grid_dim=_grid(s.rows), block_dim=_TPB)
        if blocks == 1:
            break
        s = s.next()
    ctx.enqueue_function[triangle_copy_kernel[W]](a, r, Int64(s.rows), Int32(wide), grid_dim=_grid(wide * wide), block_dim=_TPB)


# ---------------------------------------------------------------- the host twin


def triangle_host[W: DType](a_at: Int, tall: Int, wide: Int) -> List[Scalar[W]]:
    """`triangle_enqueue` in a CPU library, a host item a block: a new list of wide x wide words."""
    var room = List[Scalar[W]](length=triangle_room(tall, wide), fill=wzero[W]())
    var room_at = Int(room.unsafe_ptr())
    var s = TriangleLevel(tall, wide, wide)
    while True:  # driver-loop: over the levels (the logarithm of the rows over the columns)
        var blocks = s.blocks()
        var level = s

        def one(b: Int) {imm a_at, imm room_at, imm level}:
            triangle_block(word_at[W](a_at), word_at[W](room_at), level, b)

        host_items(one, blocks, 4 * s.rows * wide * wide)
        if blocks == 1:
            break
        s = s.next()
    _ = len(room)
    var r = List[Scalar[W]](length=wide * wide, fill=wzero[W]())
    for t in range(wide * wide):  # small-loop(over the triangle's words)
        r[t] = triangle_word(word_at[W](a_at), s.rows, wide, t)
    return r^
