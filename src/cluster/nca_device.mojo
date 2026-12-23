# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NEIGHBORHOOD COMPONENTS ANALYSIS ON THE DEVICE COLUMN (lane w738, 2026-12-23): the launches of
cluster/nca_objective.mojo's cells, one thread a unit, as an `LbObjective` of the device L-BFGS
(x_linear/lbfgs_device.mojo), and the transform. The words are the host column's.

ONE EVALUATION is five launches: the map z = A x (a thread a word), the pair of n^2 passes (a thread a row; a thread
NCA_LANES components of a row), the blocks' partials and their folds. The L-BFGS queues evaluations ahead of the one
flag it reads back, and a kernel queued after the halt word does nothing (`lbd_live`). Nothing but the flags and the
fitted transformation comes to the host (four words once per LBD_BATCH accepted steps in an `identical` build on NVIDIA
and AMD, once per trial elsewhere; the objective stays on the device); X and the class codes go up once per fit.

The family's own process context. A kernel argument is a buffer's own pointer; offsets are Int32 words added inside the
kernel (Metal)."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from cluster.nca_objective import (
    NCA_DECREASE, nca_fold_cell, nca_groups, nca_map_cell, nca_part_cell, nca_pull_cell, nca_row_cell, nca_work,
)
from core.neural_context import process_ctx
from x_decomp.ops import FP, IP, st
from x_linear.lbfgs_device import LbObjective, lbd_live, lbd_th, lbd_witness_words, lbd_words, lbfgs_device
from x_linear.tops import fold_blocks
from x_linear.witness import Witness, witness_end

comptime NCA_DEVCTX_SLOT = (
    "MojolearnNcaContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnNcaContextFastV1"
)
comptime NCA_TPB = 256


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(units: Int) -> Int:
    return max((units + NCA_TPB - 1) // NCA_TPB, 1)


def nca_map_kernel(x: FP, th: FP, w: FP, n: Int32, d: Int32, nc: Int32, wf: IP, woff: Int32, nonce: Int32, halt: FP,
                   gated: Int32):
    var u = _tid()
    if u < Int(n) * Int(nc) and lbd_live(halt, gated):
        nca_map_cell(x, th, 0, Int(d), Int(nc), u, w)
    witness_end(wf, woff, nonce)


def nca_row_kernel(w: FP, labels: IP, n: Int32, nc: Int32, wf: IP, woff: Int32, nonce: Int32, halt: FP, gated: Int32):
    var i = _tid()
    if i < Int(n) and lbd_live(halt, gated):
        nca_row_cell(w, labels, Int(n), Int(nc), i)
    witness_end(wf, woff, nonce)


def nca_pull_kernel(w: FP, labels: IP, n: Int32, nc: Int32, wf: IP, woff: Int32, nonce: Int32, halt: FP,
                    gated: Int32):
    var u = _tid()
    if u < Int(n) * nca_groups(Int(nc)) and lbd_live(halt, gated):
        nca_pull_cell(w, labels, Int(n), Int(nc), u)
    witness_end(wf, woff, nonce)


def nca_part_kernel(x: FP, w: FP, parts: FP, n: Int32, d: Int32, nc: Int32, blocks: Int32, wf: IP, woff: Int32,
                    nonce: Int32, halt: FP, gated: Int32):
    var u = _tid()
    var nb = Int(blocks)
    if u < (Int(nc) * Int(d) + 1) * nb and lbd_live(halt, gated):
        var o = u // nb
        st(parts, u, nca_part_cell(x, w, Int(n), Int(d), Int(nc), o, u - o * nb))
    witness_end(wf, woff, nonce)


def nca_fold_kernel(parts: FP, g: FP, f: FP, cells: Int32, blocks: Int32, wf: IP, woff: Int32, nonce: Int32, halt: FP,
                    gated: Int32):
    var o = _tid()
    if o <= Int(cells) and lbd_live(halt, gated):
        nca_fold_cell(parts, Int(blocks), Int(cells), o, g, 0, f, 0)
    witness_end(wf, woff, nonce)


def nca_transform_kernel(x: FP, a: FP, y_out: FP, n: Int32, d: Int32, nc: Int32):
    """z = A x, a thread a word: the evaluation's map cell."""
    var u = _tid()
    if u < Int(n) * Int(nc):
        nca_map_cell(x, a, 0, Int(d), Int(nc), u, y_out)


struct NcaObjective(LbObjective):
    """-F and its gradient for the device L-BFGS: X, the class codes and the work words on the device."""
    var x: DeviceBuffer[DType.float32]
    var labels: DeviceBuffer[DType.int32]
    var w: DeviceBuffer[DType.float32]
    var parts: DeviceBuffer[DType.float32]
    var n: Int
    var d: Int
    var nc: Int

    def __init__(out self, mut ctx: DeviceContext, x: Int, codes: List[Int32], n: Int, d: Int, nc: Int) raises:
        self.x = ctx.enqueue_create_buffer[DType.float32](n * d)
        self.labels = ctx.enqueue_create_buffer[DType.int32](n)
        self.w = ctx.enqueue_create_buffer[DType.float32](nca_work(n, nc))
        self.parts = ctx.enqueue_create_buffer[DType.float32]((nc * d + 1) * fold_blocks(n))
        ctx.enqueue_copy(dst_buf=self.x, src_ptr=FP(unsafe_from_address=x))
        ctx.enqueue_copy(dst_buf=self.labels, src_ptr=codes.unsafe_ptr())
        ctx.synchronize()  # the caller's words were read
        self.n = n
        self.d = d
        self.nc = nc

    def _units(self) -> Tuple[Int, Int, Int, Int, Int]:
        """The blocks of the five launches."""
        var cells = self.nc * self.d
        return (_grid(self.n * self.nc), _grid(self.n), _grid(self.n * nca_groups(self.nc)),
                _grid((cells + 1) * fold_blocks(self.n)), _grid(cells + 1))

    def blocks(self) -> Int:
        var b = self._units()
        return b[0] + b[1] + b[2] + b[3] + b[4]

    def enqueue(mut self, mut ctx: DeviceContext, th: FP, g: FP, f: FP, wf: IP, woff: Int, nonce: Int32,
                halt: FP, gated: Int32) raises:
        var b = self._units()
        var n = Int32(self.n)
        var d = Int32(self.d)
        var nc = Int32(self.nc)
        var nb = Int32(fold_blocks(self.n))
        var at = woff
        ctx.enqueue_function[nca_map_kernel](
            self.x.unsafe_ptr(), th, self.w.unsafe_ptr(), n, d, nc, wf, Int32(at), nonce, halt, gated,
            grid_dim=b[0], block_dim=NCA_TPB)
        at += b[0]
        ctx.enqueue_function[nca_row_kernel](
            self.w.unsafe_ptr(), self.labels.unsafe_ptr(), n, nc, wf, Int32(at), nonce, halt, gated,
            grid_dim=b[1], block_dim=NCA_TPB)
        at += b[1]
        ctx.enqueue_function[nca_pull_kernel](
            self.w.unsafe_ptr(), self.labels.unsafe_ptr(), n, nc, wf, Int32(at), nonce, halt, gated,
            grid_dim=b[2], block_dim=NCA_TPB)
        at += b[2]
        ctx.enqueue_function[nca_part_kernel](
            self.x.unsafe_ptr(), self.w.unsafe_ptr(), self.parts.unsafe_ptr(), n, d, nc, nb, wf, Int32(at), nonce,
            halt, gated, grid_dim=b[3], block_dim=NCA_TPB)
        at += b[3]
        ctx.enqueue_function[nca_fold_kernel](
            self.parts.unsafe_ptr(), g, f, Int32(self.nc * self.d), nb, wf, Int32(at), nonce, halt, gated,
            grid_dim=b[4], block_dim=NCA_TPB)


def nca_fit_device(x: Int, codes: List[Int32], n: Int, d: Int, nc: Int, max_iter: Int, tol: Float32,
                   mut theta: List[Float32]) raises -> Int:
    """The fit from the start in `theta` (nc x d), which holds the fitted transformation at the end; returns the
    iterations run (negative when max_iter ended them)."""
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var p = nc * d
    var objective = NcaObjective(ctx, x, codes, n, d, nc)
    var witness = Witness(ctx, lbd_witness_words(objective.blocks(), p))
    var words = ctx.enqueue_create_buffer[DType.float32](lbd_words(p))
    words.enqueue_fill(Float32(0))
    var start = words.create_sub_buffer[DType.float32](lbd_th(p, 0), p)
    ctx.enqueue_copy(dst_buf=start, src_ptr=theta.unsafe_ptr())
    ctx.synchronize()
    var run = lbfgs_device[NcaObjective, NCA_DECREASE](ctx, objective, witness, words, p, max_iter, tol,
                                                       "NeighborhoodComponentsAnalysis fit")
    var last = words.create_sub_buffer[DType.float32](lbd_th(p, run[1]), p)
    ctx.enqueue_copy(dst_ptr=theta.unsafe_ptr(), src_buf=last)
    ctx.synchronize()
    _ = start^
    _ = last^
    _ = words^
    _ = witness^
    _ = objective^
    return run[0]


def nca_transform_device(x: Int, components: List[Float32], n: Int, d: Int, nc: Int, dst: Int) raises:
    """X A' into the caller's n x nc float32 words at `dst`."""
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var dx = ctx.enqueue_create_buffer[DType.float32](n * d)
    var da = ctx.enqueue_create_buffer[DType.float32](nc * d)
    var dy = ctx.enqueue_create_buffer[DType.float32](n * nc)
    ctx.enqueue_copy(dst_buf=dx, src_ptr=FP(unsafe_from_address=x))
    ctx.enqueue_copy(dst_buf=da, src_ptr=components.unsafe_ptr())
    ctx.enqueue_function[nca_transform_kernel](
        dx.unsafe_ptr(), da.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), Int32(nc), grid_dim=_grid(n * nc),
        block_dim=NCA_TPB)
    ctx.enqueue_copy(dst_ptr=FP(unsafe_from_address=dst), src_buf=dy)
    ctx.synchronize()
    _ = dx^
    _ = da^
    _ = dy^
