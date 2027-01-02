# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FACTORED STEPS OF A MULTIPLE-SHOOTING FIT: `SegmentFactor`, what optimize/lsq_model.mojo asks where a fit's rows are in blocks and its method
factors them (tr_solver 'exact', solver 'lm', dogbox's free columns). The elimination is optimize/lsq_chain.mojo's, the cells between the fit's
unknowns and the chain's optimize/shooting_chain_cells.mojo's.

    compress   after a linearization: each segment's rows into a triangle. No damping reads the rows again
    solve      the least |[J diag(d); diag(root^2 + diag)^1/2] s - [r; 0]| and R^-T s, into the model's vectors
    over_free  dogbox's: the same over the unknowns that are not held, a ridge below them

Each is a few launches behind everything queued, and a CPU library runs the same cells across the host's workers. CARE: a solve's words are made once;
no operation allocates. State: none beyond this value's. UNSAFE MEMORY OPERATIONS: the addresses of the solve's own words, each alive to its end."""
from max.gpu.host import DeviceBuffer
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.linalg_body import PF, PI
from optimize.lsq_cells import lsq_at, lsq_ints_at
from optimize.lsq_chain import CH_D, CH_E, CH_PIVOTS, CH_R, CH_TRIANGLE, CH_X, CH_Z, ChainFactor
from optimize.lsq_device import LSQ_TPB, _ctx, _gid, _grid
from optimize.shooting_cells import SH_X, sh
from optimize.shooting_chain_cells import (
    shoot_chain, shoot_chain_free_cell, shoot_chain_lay_cell, shoot_chain_take_cell, shoot_chain_taken_cell, shoot_compress_cell, shoot_stack_at,
)


def shoot_compress_kernel(h: PI, rows: PF, stack: PF, triangles: PF, count: Int32):
    var g = _gid()
    if g < Int(count):
        shoot_compress_cell(h, rows, stack, triangles, g)


def shoot_chain_lay_kernel(h: PI, scale: PF, diag: PF, boxed: Int32, root: Float32, d: PF, e: PF, count: Int64):
    var t = _gid()
    if t < Int(count):
        shoot_chain_lay_cell(h, scale, diag, boxed != Int32(0), root, d, e, t)


def shoot_chain_free_kernel(h: PI, held: PF, ridge: Float32, d: PF, e: PF, count: Int64):
    var t = _gid()
    if t < Int(count):
        shoot_chain_free_cell(h, held, ridge, d, e, t)


def shoot_chain_take_kernel(h: PI, pivots: PF, border: PF, x: PF, z: PF, home: PF, count: Int64):
    var u = _gid()
    if u < Int(count):
        shoot_chain_take_cell(h, pivots, border, x, z, home, u)


def shoot_chain_taken_kernel(h: PI, pivots: PF, border: PF, x: PF, free: PI, kept: Int32, home: PF):
    var c = _gid()
    if c < Int(kept):
        shoot_chain_taken_cell(h, pivots, border, x, free, Int(kept), home, c)


struct SegmentFactor(Movable):
    """One solve's factorizations (module note). `stack`, `stack_host`: where the segments' rows are gathered, on this library's column."""

    var chain: ChainFactor
    var size: Int
    var stack: List[DeviceBuffer[DType.float32]]
    var stack_host: List[Float32]

    def __init__(out self, h: List[Int32]) raises:
        """`h`: the fit's description (optimize/shooting_cells.mojo SH_*). Enqueued; no wait."""
        var ints = lsq_ints_at(Int(h.unsafe_ptr()))
        var s = shoot_chain(ints)
        var words = shoot_stack_at(ints, s.B, 0) * s.wide()
        self.size = sh(ints, SH_X)
        self.chain = ChainFactor(s, False)
        self.stack = List[DeviceBuffer[DType.float32]]()
        self.stack_host = List[Float32]()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.stack_host = List[Float32](length=words, fill=Float32(0))
        else:
            self.stack.append(_ctx().enqueue_create_buffer[DType.float32](words))
        _ = len(h)  # read through its address above

    def compress(mut self, h_at: Int, rows_at: Int) raises:
        """The triangles of the rows in blocks at rows_at; `h_at`: the description, on this library's column. Enqueued."""
        var count = self.chain.s.nodes()
        var triangles = self.chain.words_at(CH_TRIANGLE)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var stack = Int(self.stack_host.unsafe_ptr())

            def one(g: Int) {imm h_at, imm rows_at, imm stack, imm triangles}:
                shoot_compress_cell(lsq_ints_at(h_at), lsq_at(rows_at), lsq_at(stack), lsq_at(triangles), g)

            host_items(one, count, 4 * len(self.stack_host) * self.chain.s.wide())
        else:
            var stack = self.stack[0].copy()
            _ctx().enqueue_function[shoot_compress_kernel](
                lsq_ints_at(h_at), lsq_at(rows_at), lsq_at(Int(stack.unsafe_ptr())), lsq_at(triangles), Int32(count), grid_dim=(_grid(count), 1, 1),
                block_dim=(LSQ_TPB, 1, 1))
            _ = stack^  # (this value's own buffer)

    def solve(mut self, h_at: Int, scale_at: Int, diag_at: Int, boxed: Bool, root: Float32, home_at: Int) raises:
        """The solve of one damping into the first three vectors' places at home_at: the diagonal, s and R^-T s (`shoot_chain_take_cell`). Enqueued."""
        var words = self.chain.s.unknowns()
        var count = 3 * self.size
        var d = self.chain.words_at(CH_D)
        var e = self.chain.words_at(CH_E)
        var pivots = self.chain.words_at(CH_PIVOTS)
        var border = self.chain.words_at(CH_R)
        var x = self.chain.words_at(CH_X)
        var z = self.chain.words_at(CH_Z)
        comptime if MEMBER_ROUTE_COLUMN_HOST:

            def lay(t: Int) {imm h_at, imm scale_at, imm diag_at, imm boxed, imm root, imm d, imm e}:
                shoot_chain_lay_cell(lsq_ints_at(h_at), lsq_at(scale_at), lsq_at(diag_at), boxed, root, lsq_at(d), lsq_at(e), t)

            host_items(lay, words, 8 * words)
        else:
            _ctx().enqueue_function[shoot_chain_lay_kernel](
                lsq_ints_at(h_at), lsq_at(scale_at), lsq_at(diag_at), Int32(1 if boxed else 0), root, lsq_at(d), lsq_at(e), Int64(words),
                grid_dim=(_grid(words), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        self.chain.factor()
        self.chain.solve()
        self.chain.turned()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            border = self.chain.words_at(CH_R)  # (a CPU library's triangle is a new list at each factorization)

            def take(u: Int) {imm h_at, imm pivots, imm border, imm x, imm z, imm home_at}:
                shoot_chain_take_cell(lsq_ints_at(h_at), lsq_at(pivots), lsq_at(border), lsq_at(x), lsq_at(z), lsq_at(home_at), u)

            host_items(take, count, 8 * count)
        else:
            _ctx().enqueue_function[shoot_chain_take_kernel](
                lsq_ints_at(h_at), lsq_at(pivots), lsq_at(border), lsq_at(x), lsq_at(z), lsq_at(home_at), Int64(count),
                grid_dim=(_grid(count), 1, 1), block_dim=(LSQ_TPB, 1, 1))

    def over_free(mut self, h_at: Int, held_at: Int, ridge: Float32, free_at: Int, kept: Int, home_at: Int) raises:
        """`LsqModel.newton`'s answer, of the `kept` unknowns numbered at free_at, which are those with 0 at held_at. Enqueued."""
        var words = self.chain.s.unknowns()
        var d = self.chain.words_at(CH_D)
        var e = self.chain.words_at(CH_E)
        var pivots = self.chain.words_at(CH_PIVOTS)
        var border = self.chain.words_at(CH_R)
        var x = self.chain.words_at(CH_X)
        comptime if MEMBER_ROUTE_COLUMN_HOST:

            def lay(t: Int) {imm h_at, imm held_at, imm ridge, imm d, imm e}:
                shoot_chain_free_cell(lsq_ints_at(h_at), lsq_at(held_at), ridge, lsq_at(d), lsq_at(e), t)

            host_items(lay, words, 8 * words)
        else:
            _ctx().enqueue_function[shoot_chain_free_kernel](
                lsq_ints_at(h_at), lsq_at(held_at), ridge, lsq_at(d), lsq_at(e), Int64(words), grid_dim=(_grid(words), 1, 1),
                block_dim=(LSQ_TPB, 1, 1))
        self.chain.factor()
        self.chain.solve()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            border = self.chain.words_at(CH_R)  # (as in `solve`)

            def take(c: Int) {imm h_at, imm pivots, imm border, imm x, imm free_at, imm kept, imm home_at}:
                shoot_chain_taken_cell(lsq_ints_at(h_at), lsq_at(pivots), lsq_at(border), lsq_at(x), lsq_ints_at(free_at), kept, lsq_at(home_at), c)

            host_items(take, kept, 8 * kept)
        else:
            _ctx().enqueue_function[shoot_chain_taken_kernel](
                lsq_ints_at(h_at), lsq_at(pivots), lsq_at(border), lsq_at(x), lsq_ints_at(free_at), Int32(kept), lsq_at(home_at),
                grid_dim=(_grid(kept), 1, 1), block_dim=(LSQ_TPB, 1, 1))
