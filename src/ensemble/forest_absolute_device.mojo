# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ABSOLUTE-ERROR TREES ON A GPU (criterion='absolute_error'): the launches of the search
(ensemble/forest_absolute_body.mojo, one thread a unit) between the per-level decisions of forest_absolute_plan.mojo.
GPU only and parallel: every pass over rows is a launch (the quantization, each tree's arrangement by a stable radix
sort, the cells, the candidates, the stable partition by a flag launch, a device scan and a scatter launch); the host
keeps the tree structure, as the other tree builders' node queues do, and reads a few words a node a level (driver
loops over nodes, column slots and trees, never over rows or a downloaded row buffer).

THE LAUNCHES OF A LEVEL, in order (the CPU column's stages, ensemble/forest_absolute_host.mojo):
  a round of candidates (as many (node, column slot) items as the cell budget holds):
    [drawn thresholds only: the leaf blocks' least and greatest values; a threshold a column slot]
    the leaf blocks' cells; the super blocks; the nodes; a score a (column slot, bin); the best bin a column slot;
    the best column an item, merged into its node's words;
  a round of details (the chosen splits' children: weights, deviations, median rows): the chosen column's cells
    again, then one thread a node;
  ONE download of the detail words (a few a node); the host decides; ONE upload of the split nodes;
  an output at a time: the left flags, their exclusive scan (core/fast_radix_sort.mojo), the scatter.
A wait ends each round, so a round's buffers live through its launches and the next round may replace them.

No atomic sum anywhere: a thread owns the cells it writes. The one atomic is the largest-magnitude scan's integer max.

No unsafe memory operation of this file's own (audit w1048a: it had three one-line helpers): a buffer goes to a
launch through the tree family's one helper (xtrees/ops_device.mojo `_dp`, which the forest image imports already), a host
list goes up and a buffer's words come home through the one form of the transfers (core/transfer.mojo: each waits
inside, so the queue never reads a list after the call and a read-back is complete on return)."""
from max.gpu import block_dim, grid_dim
from core.launch_words import launch_tid as _gid
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import ftz, GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.stable_radix_sort import (
    key_bits_for, stable_radix_bsum_len, stable_radix_counts_len, stable_radix_sort_pairs_u32,
)
from core.transfer import transfer_download_list, transfer_upload_list
from ensemble.forest_absolute_body import (
    AI, AL, AF, AU, AbsView, ABS_BEST, ABS_CELL, ABS_MODE_CAND, ABS_MODE_SELF, ABS_MODE_WINNER, ST_FILL, ST_SUPER,
    ST_NODE, ST_MINMAX, ST_DRAW, ST_BIN, ST_COL, ST_MERGE, ST_DETAIL, ST_FLAG, ST_SCATTER, abs_code_cell, abs_detail,
    abs_flag_rows, abs_magnitude, abs_merge_item, abs_place_word, abs_quant_row, abs_scatter_rows, abs_sort_word,
    abs_tree_word, abs_unit_bin, abs_unit_col, abs_unit_draw, abs_unit_fill, abs_unit_minmax, abs_unit_node,
    abs_unit_super, abs_view,
)
from ensemble.forest_absolute_plan import AbsForest, AbsGrower, AbsParams, abs_scales, abs_weights_enter
from xtrees.ops_device import _dp

comptime KI = MutPointer[Int32, MutAnyOrigin]
comptime KL = MutPointer[Int64, MutAnyOrigin]
comptime KF = MutPointer[Float32, MutAnyOrigin]
comptime KU = MutPointer[UInt32, MutAnyOrigin]

comptime ABS_TPB = 256
#: the blocks of the largest-magnitude scan: each thread strides the values and makes one integer max
comptime ABS_SCAN_BLOCKS = 64


def _up[dt: DType](ctx: DeviceContext, held: List[Scalar[dt]]) raises -> DeviceBuffer[dt]:
    """A new buffer holding the list's words (one word for an empty list), by the transfers' one upload: copied from
    the list's storage in place and waited for inside."""
    return transfer_upload_list[dt](ctx, held, len(held), max(len(held), 1))


def _grow[dt: DType](ctx: DeviceContext, mut held: DeviceBuffer[dt], words: Int) raises:
    """Room for at least `words` words in a round's scratch buffer: the one the rounds before used where it holds them
    (each word a round reads it has written first). Called after a wait: no launch in flight reads the old one."""
    if len(held) < words:
        held = ctx.enqueue_create_buffer[dt](words)


@always_inline
def _kview[M: Bool](order: KI, yq: KI, wq: KI, codes: KI, x: KF, yv: KF, nbins: KI, nodes: KI, bounds: KF,
                    node_cols: KI, items: KI, cells: KL, thr: KF, best: KL, cst: KI, plan: KI) -> AbsView[M]:
    return abs_view[M](AI(order), AI(yq), AI(wq), AI(codes), AF(x), AF(yv), AI(nbins), AI(nodes), AF(bounds),
                       AI(node_cols), AI(items), AL(cells), AF(thr), AL(best), AI(cst), AI(plan))


# ---- the stage kernels: one signature (the view's sixteen arrays, the stage's own la, lb, fa, ia, ib, ic, three
# counts), one thread a unit, the unit's cell of the body. M: the fit's X holds a NaN (`grow_group` picks the form once
# a group). The merge and the scatter read no word a missing value changes, so they have one form.

def abs_fill_kernel[M: Bool](order: KI, yq: KI, wq: KI, codes: KI, x: KF, yv: KF, nbins: KI, nodes: KI, bounds: KF,
                    node_cols: KI, items: KI, cells: KL, thr: KF, best: KL, cst: KI, plan: KI, la: KL, lb: KL, fa: KF,
                    ia: KI, ib: KI, ic: KI, n_items: Int32, units: Int32, o: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    abs_unit_fill(_kview[M](order, yq, wq, codes, x, yv, nbins, nodes, bounds, node_cols, items, cells, thr, best, cst,
                         plan), Int(n_items), u)


def abs_super_kernel[M: Bool](order: KI, yq: KI, wq: KI, codes: KI, x: KF, yv: KF, nbins: KI, nodes: KI, bounds: KF,
                     node_cols: KI, items: KI, cells: KL, thr: KF, best: KL, cst: KI, plan: KI, la: KL, lb: KL,
                     fa: KF, ia: KI, ib: KI, ic: KI, n_items: Int32, units: Int32, o: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    abs_unit_super(_kview[M](order, yq, wq, codes, x, yv, nbins, nodes, bounds, node_cols, items, cells, thr, best, cst,
                          plan), Int(n_items), u)


def abs_node_kernel[M: Bool](order: KI, yq: KI, wq: KI, codes: KI, x: KF, yv: KF, nbins: KI, nodes: KI, bounds: KF,
                    node_cols: KI, items: KI, cells: KL, thr: KF, best: KL, cst: KI, plan: KI, la: KL, lb: KL, fa: KF,
                    ia: KI, ib: KI, ic: KI, n_items: Int32, units: Int32, o: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    abs_unit_node(_kview[M](order, yq, wq, codes, x, yv, nbins, nodes, bounds, node_cols, items, cells, thr, best, cst,
                         plan), Int(n_items), u)


def abs_minmax_kernel[M: Bool](order: KI, yq: KI, wq: KI, codes: KI, x: KF, yv: KF, nbins: KI, nodes: KI, bounds: KF,
                      node_cols: KI, items: KI, cells: KL, thr: KF, best: KL, cst: KI, plan: KI, la: KL, lb: KL,
                      fa: KF, ia: KI, ib: KI, ic: KI, n_items: Int32, units: Int32, o: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    abs_unit_minmax(_kview[M](order, yq, wq, codes, x, yv, nbins, nodes, bounds, node_cols, items, cells, thr, best, cst,
                           plan), Int(n_items), u, AF(fa))


def abs_draw_kernel[M: Bool](order: KI, yq: KI, wq: KI, codes: KI, x: KF, yv: KF, nbins: KI, nodes: KI, bounds: KF,
                    node_cols: KI, items: KI, cells: KL, thr: KF, best: KL, cst: KI, plan: KI, la: KL, lb: KL, fa: KF,
                    ia: KI, ib: KI, ic: KI, n_items: Int32, units: Int32, o: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    abs_unit_draw(_kview[M](order, yq, wq, codes, x, yv, nbins, nodes, bounds, node_cols, items, cells, thr, best, cst,
                         plan), Int(n_items), u, AF(fa))


def abs_bin_kernel[M: Bool](order: KI, yq: KI, wq: KI, codes: KI, x: KF, yv: KF, nbins: KI, nodes: KI, bounds: KF,
                   node_cols: KI, items: KI, cells: KL, thr: KF, best: KL, cst: KI, plan: KI, la: KL, lb: KL, fa: KF,
                   ia: KI, ib: KI, ic: KI, n_items: Int32, units: Int32, o: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    abs_unit_bin(_kview[M](order, yq, wq, codes, x, yv, nbins, nodes, bounds, node_cols, items, cells, thr, best, cst,
                        plan), Int(n_items), u, AL(la))


def abs_col_kernel[M: Bool](order: KI, yq: KI, wq: KI, codes: KI, x: KF, yv: KF, nbins: KI, nodes: KI, bounds: KF,
                   node_cols: KI, items: KI, cells: KL, thr: KF, best: KL, cst: KI, plan: KI, la: KL, lb: KL, fa: KF,
                   ia: KI, ib: KI, ic: KI, n_items: Int32, units: Int32, o: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    abs_unit_col(_kview[M](order, yq, wq, codes, x, yv, nbins, nodes, bounds, node_cols, items, cells, thr, best, cst,
                        plan), Int(n_items), u, AL(la), AL(lb))


def abs_merge_kernel(order: KI, yq: KI, wq: KI, codes: KI, x: KF, yv: KF, nbins: KI, nodes: KI, bounds: KF,
                     node_cols: KI, items: KI, cells: KL, thr: KF, best: KL, cst: KI, plan: KI, la: KL, lb: KL,
                     fa: KF, ia: KI, ib: KI, ic: KI, n_items: Int32, units: Int32, o: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    abs_merge_item(_kview[False](order, yq, wq, codes, x, yv, nbins, nodes, bounds, node_cols, items, cells, thr, best, cst,
                          plan), u, AL(lb))


def abs_detail_kernel[M: Bool](order: KI, yq: KI, wq: KI, codes: KI, x: KF, yv: KF, nbins: KI, nodes: KI, bounds: KF,
                      node_cols: KI, items: KI, cells: KL, thr: KF, best: KL, cst: KI, plan: KI, la: KL, lb: KL,
                      fa: KF, ia: KI, ib: KI, ic: KI, n_items: Int32, units: Int32, o: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    abs_detail(_kview[M](order, yq, wq, codes, x, yv, nbins, nodes, bounds, node_cols, items, cells, thr, best, cst,
                      plan), u, AL(la))


def abs_flag_kernel[M: Bool](order: KI, yq: KI, wq: KI, codes: KI, x: KF, yv: KF, nbins: KI, nodes: KI, bounds: KF,
                    node_cols: KI, items: KI, cells: KL, thr: KF, best: KL, cst: KI, plan: KI, la: KL, lb: KL, fa: KF,
                    ia: KI, ib: KI, ic: KI, n_items: Int32, units: Int32, o: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    abs_flag_rows(_kview[M](order, yq, wq, codes, x, yv, nbins, nodes, bounds, node_cols, items, cells, thr, best, cst,
                         plan), AI(ia), Int(n_items), u, Int(o), AI(ib))


def abs_scatter_kernel(order: KI, yq: KI, wq: KI, codes: KI, x: KF, yv: KF, nbins: KI, nodes: KI, bounds: KF,
                       node_cols: KI, items: KI, cells: KL, thr: KF, best: KL, cst: KI, plan: KI, la: KL, lb: KL,
                       fa: KF, ia: KI, ib: KI, ic: KI, n_items: Int32, units: Int32, o: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    abs_scatter_rows(_kview[False](order, yq, wq, codes, x, yv, nbins, nodes, bounds, node_cols, items, cells, thr, best,
                            cst, plan), AI(ia), Int(n_items), u, Int(o), AI(ib), AI(ic))


# ---- once a fit, a group or a tree

def abs_top_kernel(values: KF, n: Int64, top: KI, slot: Int32):
    """top[slot] = the largest magnitude's bit pattern of n float32 values; top[slot + 1] = 1 when one is below 0;
    top[slot + 2] = 1 when one is not exactly 1 (the host's `_largest` makes the same three words)."""
    var i = _gid()
    var step = Int(grid_dim.x) * Int(block_dim.x)
    var words = AF(values)
    var best = Int32(0)
    var below = False
    var apart = False
    while i < Int(n):  # small-loop(this thread's stride of the values)
        var value = words.load(i)
        best = max(best, abs_magnitude(value))
        if value < Float32(0):
            below = True
        if value != Float32(1):
            apart = True
        i += step
    if best > Int32(0):
        AI(top).raise_to(Int(slot), best)
    if below:
        AI(top).raise_to(Int(slot) + 1, Int32(1))
    if apart:
        AI(top).raise_to(Int(slot) + 2, Int32(1))


def abs_quant_kernel(yv: KF, w: KF, yq: KI, wq: KI, n_rows: Int32, n_out: Int32, y_top: Int32, y_frac: Int32,
                     w_top: Int32, w_frac: Int32, weighted: Int32):
    """One row a thread: its quantized targets and weight."""
    var row = _gid()
    if row >= Int(n_rows):
        return
    abs_quant_row(row, Int(n_out), AF(yv), AF(w), AI(yq), AI(wq), Int(n_rows), Int(y_top), Int(y_frac), Int(w_top),
                  Int(w_frac), weighted != Int32(0))


def abs_code_kernel[MISSING: Bool](x: KF, values: KF, nbins: KI, codes: KI, cells: Int64, n_rows: Int32,
                                   stride: Int32):
    """One cell of the column-major X a thread: its bin among its column's split values (any n_bins: a word a cell)."""
    var cell = _gid()
    if cell >= Int(cells):
        return
    abs_code_cell[MISSING](cell, Int(n_rows), Int(stride), AF(x), AF(values), AI(nbins), AI(codes))


def abs_copy_rows_kernel(src: KI, dst: KI, base: Int32, n: Int32):
    """A tree's drawn rows into the group's slots from `base`."""
    var i = _gid()
    if i >= Int(n):
        return
    AI(dst).store(Int(base) + i, AI(src).load(i))


def abs_sort_key_kernel(drawn: KI, yv: KF, keys: KU, values: KU, n: Int32, o: Int32, n_out: Int32):
    var p = _gid()
    if p >= Int(n):
        return
    abs_sort_word(p, Int(o), Int(n_out), AI(drawn), AF(yv), AU(keys), AU(values))


def abs_tree_key_kernel(values: KU, keys: KU, n: Int32, sampled: Int32):
    var p = _gid()
    if p >= Int(n):
        return
    abs_tree_word(p, Int(sampled), AU(values), AU(keys))


def abs_place_kernel(drawn: KI, values: KU, order: KI, n: Int32, o: Int32, slots: Int32):
    var p = _gid()
    if p >= Int(n):
        return
    abs_place_word(p, Int(o), Int(slots), AI(drawn), AU(values), AI(order))


def abs_flush_kernel(x: KF, n: Int64):
    """One cell of X a thread, flushed in place (the forests' rule for the feature matrix in `identical`: a value a
    threshold is drawn from, a partition compares and the predict walk reads is one value on every device)."""
    var i = _gid()
    if i >= Int(n):
        return
    AF(x).store(i, ftz(AF(x).load(i)))


def abs_sequence_kernel(dst: KI, n: Int32):
    """dst[i] = i: a tree grown on every row."""
    var i = _gid()
    if i >= Int(n):
        return
    AI(dst).store(i, Int32(i))


@always_inline
def _grid(units: Int) -> Int:
    return (max(units, 1) + ABS_TPB - 1) // ABS_TPB


def abs_device_flush(ctx: DeviceContext, x: DeviceBuffer[DType.float32], n: Int) raises:
    """X flushed in place on the device, in an `identical` build only (a `fast` build flushes nothing, as the
    forests')."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        ctx.enqueue_function[abs_flush_kernel](_dp(x), Int64(n), grid_dim=_grid(n), block_dim=ABS_TPB)


def abs_device_codes(ctx: DeviceContext, x: DeviceBuffer[DType.float32], values: DeviceBuffer[DType.float32],
                     nbins: DeviceBuffer[DType.int32], codes: DeviceBuffer[DType.int32], n_rows: Int, n_cols: Int,
                     stride: Int, missing: Bool) raises:
    """Every cell's bin into `codes` by one launch: `values` the forest's quantile table (`stride` split values a
    column), `nbins` a column's bins (`missing`: the last is the missing rows'; the kernel's form is chosen here, once).
    The caller holds the four buffers past its next wait."""
    var cells = n_rows * n_cols
    if missing:
        ctx.enqueue_function[abs_code_kernel[True]](_dp(x), _dp(values), _dp(nbins), _dp(codes), Int64(cells),
                                                    Int32(n_rows), Int32(stride), grid_dim=_grid(cells),
                                                    block_dim=ABS_TPB)
        return
    ctx.enqueue_function[abs_code_kernel[False]](_dp(x), _dp(values), _dp(nbins), _dp(codes), Int64(cells),
                                                 Int32(n_rows), Int32(stride), grid_dim=_grid(cells),
                                                 block_dim=ABS_TPB)


def abs_device_sequence(ctx: DeviceContext, dst: DeviceBuffer[DType.int32], n: Int) raises:
    """The rows 0 .. n - 1 into `dst` by one launch."""
    ctx.enqueue_function[abs_sequence_kernel](_dp(dst), Int32(n), grid_dim=_grid(n), block_dim=ABS_TPB)


struct AbsDeviceFit(Movable):
    """One absolute-error fit on a device: the fit's buffers, a group's arrangement and scratch, a level's tables and
    a round's cells. Every buffer a launch reads is a field, replaced only after the wait that follows its launches."""

    var grower: AbsGrower
    var slots: Int
    var flipped: Bool
    # the fit's
    var x: DeviceBuffer[DType.float32]
    var codes: DeviceBuffer[DType.int32]
    var nbins: DeviceBuffer[DType.int32]
    var yv: DeviceBuffer[DType.float32]
    var yq: DeviceBuffer[DType.int32]
    var wq: DeviceBuffer[DType.int32]
    var cst: DeviceBuffer[DType.int32]
    var no_la: DeviceBuffer[DType.int64]
    var no_lb: DeviceBuffer[DType.int64]
    var no_fa: DeviceBuffer[DType.float32]
    var no_ia: DeviceBuffer[DType.int32]
    var no_ib: DeviceBuffer[DType.int32]
    var no_ic: DeviceBuffer[DType.int32]
    # the group's
    var plan: DeviceBuffer[DType.int32]
    var order_a: DeviceBuffer[DType.int32]
    var order_b: DeviceBuffer[DType.int32]
    var drawn: DeviceBuffer[DType.int32]
    var keys: DeviceBuffer[DType.uint32]
    var values: DeviceBuffer[DType.uint32]
    var keys2: DeviceBuffer[DType.uint32]
    var values2: DeviceBuffer[DType.uint32]
    var counts: DeviceBuffer[DType.int32]
    var bsum: DeviceBuffer[DType.int32]
    var flags: DeviceBuffer[DType.int32]
    var fsum: DeviceBuffer[DType.int32]
    # the level's
    var nodes: DeviceBuffer[DType.int32]
    var bounds: DeviceBuffer[DType.float32]
    var node_cols: DeviceBuffer[DType.int32]
    var best: DeviceBuffer[DType.int64]
    var det: DeviceBuffer[DType.int64]
    var pnodes: DeviceBuffer[DType.int32]
    # the round's
    var items: DeviceBuffer[DType.int32]
    var cells: DeviceBuffer[DType.int64]
    var thr: DeviceBuffer[DType.float32]
    var mm: DeviceBuffer[DType.float32]
    var cand: DeviceBuffer[DType.int64]
    var colbest: DeviceBuffer[DType.int64]

    def __init__(out self, ctx: DeviceContext, var params: AbsParams, var yv: DeviceBuffer[DType.float32],
                 w: DeviceBuffer[DType.float32], var codes: DeviceBuffer[DType.int32],
                 var x: DeviceBuffer[DType.float32], var nbins: DeviceBuffer[DType.int32],
                 var quantiles: List[Float32], q_stride: Int, var cst: List[Int32]) raises:
        """`yv` the fit's rows x n_out targets, on the device alone (the medians' values come home in the nodes'
        detail words); `w` the rows' weights (read only when they enter the criterion); `codes`
        (columns x rows bins, column-major) for the binned splitter or `x` (column-major) for the drawn-threshold
        one, the other a one-word buffer. The fixed point is chosen (one scan launch each of the targets and the
        weights, two words read back) and every row quantized by one launch."""
        var n_rows = params.n_rows
        var n_out = params.n_out
        var weighted = params.weighted
        var tops = ctx.enqueue_create_buffer[DType.int32](6)
        ctx.enqueue_memset(tops, Int32(0))
        ctx.enqueue_function[abs_top_kernel](_dp(yv), Int64(n_rows * n_out), _dp(tops), Int32(0),
                                             grid_dim=ABS_SCAN_BLOCKS, block_dim=ABS_TPB)
        if weighted:
            ctx.enqueue_function[abs_top_kernel](_dp(w), Int64(n_rows), _dp(tops), Int32(3),
                                                 grid_dim=ABS_SCAN_BLOCKS, block_dim=ABS_TPB)
        var top_words = transfer_download_list[DType.int32](ctx, tops, 6)  # waits inside: the two scans are done
        if top_words[4] != Int32(0):
            raise Error("sample weights must be finite and nonnegative")
        # (audit w1048a) weights that are all exactly 1 are no weights: the host column's rule, the one function
        weighted = abs_weights_enter(weighted, top_words[5])
        params.weighted = weighted
        var scales = abs_scales(top_words[0], top_words[3], weighted, params.sampled, n_out)
        var yq = ctx.enqueue_create_buffer[DType.int32](max(n_rows * n_out, 1))
        var wq = ctx.enqueue_create_buffer[DType.int32](max(n_rows, 1) if weighted else 1)
        ctx.enqueue_function[abs_quant_kernel](
            _dp(yv), _dp(w), _dp(yq), _dp(wq), Int32(n_rows), Int32(n_out), Int32(scales.y_top),
            Int32(scales.y_frac), Int32(scales.w_top), Int32(scales.w_frac), Int32(1) if weighted else Int32(0),
            grid_dim=_grid(n_rows), block_dim=ABS_TPB)
        var constraints = _up[DType.int32](ctx, cst)
        ctx.synchronize()
        _ = len(top_words)
        _ = tops^
        self.yq = yq^  # moved after the wait that ended the launch writing them
        self.wq = wq^
        self.cst = constraints^
        self.grower = AbsGrower(params^, scales, cst^, quantiles^, q_stride)
        self.slots = 1
        self.flipped = False
        self.x = x^
        self.codes = codes^
        self.nbins = nbins^
        self.yv = yv^
        self.no_la = ctx.enqueue_create_buffer[DType.int64](1)
        self.no_lb = ctx.enqueue_create_buffer[DType.int64](1)
        self.no_fa = ctx.enqueue_create_buffer[DType.float32](1)
        self.no_ia = ctx.enqueue_create_buffer[DType.int32](1)
        self.no_ib = ctx.enqueue_create_buffer[DType.int32](1)
        self.no_ic = ctx.enqueue_create_buffer[DType.int32](1)
        self.plan = ctx.enqueue_create_buffer[DType.int32](1)
        self.order_a = ctx.enqueue_create_buffer[DType.int32](1)
        self.order_b = ctx.enqueue_create_buffer[DType.int32](1)
        self.drawn = ctx.enqueue_create_buffer[DType.int32](1)
        self.keys = ctx.enqueue_create_buffer[DType.uint32](1)
        self.values = ctx.enqueue_create_buffer[DType.uint32](1)
        self.keys2 = ctx.enqueue_create_buffer[DType.uint32](1)
        self.values2 = ctx.enqueue_create_buffer[DType.uint32](1)
        self.counts = ctx.enqueue_create_buffer[DType.int32](1)
        self.bsum = ctx.enqueue_create_buffer[DType.int32](1)
        self.flags = ctx.enqueue_create_buffer[DType.int32](1)
        self.fsum = ctx.enqueue_create_buffer[DType.int32](1)
        self.nodes = ctx.enqueue_create_buffer[DType.int32](1)
        self.bounds = ctx.enqueue_create_buffer[DType.float32](1)
        self.node_cols = ctx.enqueue_create_buffer[DType.int32](1)
        self.best = ctx.enqueue_create_buffer[DType.int64](1)
        self.det = ctx.enqueue_create_buffer[DType.int64](1)
        self.pnodes = ctx.enqueue_create_buffer[DType.int32](1)
        self.items = ctx.enqueue_create_buffer[DType.int32](1)
        self.cells = ctx.enqueue_create_buffer[DType.int64](1)
        self.thr = ctx.enqueue_create_buffer[DType.float32](1)
        self.mm = ctx.enqueue_create_buffer[DType.float32](1)
        self.cand = ctx.enqueue_create_buffer[DType.int64](1)
        self.colbest = ctx.enqueue_create_buffer[DType.int64](1)

    def group_trees(self) -> Int:
        return self.grower.group_trees()

    def begin_group(mut self, ctx: DeviceContext, first_tree: Int, trees: Int) raises:
        """A group of `trees` trees from the fit's tree `first_tree`: its arrangement's buffers, its sort's and
        partition's scratch, its plan words and its roots. The buffers of the group before it are done (a wait)."""
        ctx.synchronize()
        var n_out = self.grower.params.n_out
        var slots = trees * self.grower.params.sampled
        self.slots = slots
        self.order_a = ctx.enqueue_create_buffer[DType.int32](max(slots * n_out, 1))
        self.order_b = ctx.enqueue_create_buffer[DType.int32](max(slots * n_out, 1))
        self.drawn = ctx.enqueue_create_buffer[DType.int32](max(slots, 1))
        self.keys = ctx.enqueue_create_buffer[DType.uint32](max(slots, 1))
        self.values = ctx.enqueue_create_buffer[DType.uint32](max(slots, 1))
        self.keys2 = ctx.enqueue_create_buffer[DType.uint32](max(slots, 1))
        self.values2 = ctx.enqueue_create_buffer[DType.uint32](max(slots, 1))
        self.counts = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_counts_len(slots), 1))
        self.bsum = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_bsum_len(slots), 1))
        self.flags = ctx.enqueue_create_buffer[DType.int32](slots + 1)
        self.fsum = ctx.enqueue_create_buffer[DType.int32](max(frs_scan_blocks(slots + 1), 1))
        self.flipped = False
        var words = self.grower.plan_words(slots)
        self.plan = _up[DType.int32](ctx, words)
        ctx.synchronize()
        _ = len(words)
        self.grower.begin_group(first_tree, trees)

    def take_rows(mut self, ctx: DeviceContext, tree: Int, rows: DeviceBuffer[DType.int32]) raises:
        """The rows tree `tree` of the group is grown on: the first `sampled` words of its draw's buffer, device to
        device. The caller holds `rows` until the group's first wait (`grow_group` waits before it reads them)."""
        var sampled = self.grower.params.sampled
        ctx.enqueue_function[abs_copy_rows_kernel](_dp(rows), _dp(self.drawn), Int32(tree * sampled), Int32(sampled),
                                                   grid_dim=_grid(sampled), block_dim=ABS_TPB)

    def _launch[M: Bool](mut self, ctx: DeviceContext, stage: Int, n_items: Int, units: Int, o: Int) raises:
        """One stage's launch over `units` threads: the view's sixteen arrays and the stage's own (module note)."""
        if units <= 0:
            return
        var order = _dp(self.order_b) if self.flipped else _dp(self.order_a)
        var other = _dp(self.order_a) if self.flipped else _dp(self.order_b)
        var g = _grid(units)
        if stage == ST_FILL:
            ctx.enqueue_function[abs_fill_kernel[M]](
                order, _dp(self.yq), _dp(self.wq), _dp(self.codes), _dp(self.x), _dp(self.yv), _dp(self.nbins),
                _dp(self.nodes), _dp(self.bounds), _dp(self.node_cols), _dp(self.items), _dp(self.cells),
                _dp(self.thr), _dp(self.best), _dp(self.cst), _dp(self.plan), _dp(self.no_la), _dp(self.no_lb),
                _dp(self.no_fa), _dp(self.no_ia), _dp(self.no_ib), _dp(self.no_ic), Int32(n_items), Int32(units),
                Int32(o), grid_dim=g, block_dim=ABS_TPB)
        elif stage == ST_SUPER:
            ctx.enqueue_function[abs_super_kernel[M]](
                order, _dp(self.yq), _dp(self.wq), _dp(self.codes), _dp(self.x), _dp(self.yv), _dp(self.nbins),
                _dp(self.nodes), _dp(self.bounds), _dp(self.node_cols), _dp(self.items), _dp(self.cells),
                _dp(self.thr), _dp(self.best), _dp(self.cst), _dp(self.plan), _dp(self.no_la), _dp(self.no_lb),
                _dp(self.no_fa), _dp(self.no_ia), _dp(self.no_ib), _dp(self.no_ic), Int32(n_items), Int32(units),
                Int32(o), grid_dim=g, block_dim=ABS_TPB)
        elif stage == ST_NODE:
            ctx.enqueue_function[abs_node_kernel[M]](
                order, _dp(self.yq), _dp(self.wq), _dp(self.codes), _dp(self.x), _dp(self.yv), _dp(self.nbins),
                _dp(self.nodes), _dp(self.bounds), _dp(self.node_cols), _dp(self.items), _dp(self.cells),
                _dp(self.thr), _dp(self.best), _dp(self.cst), _dp(self.plan), _dp(self.no_la), _dp(self.no_lb),
                _dp(self.no_fa), _dp(self.no_ia), _dp(self.no_ib), _dp(self.no_ic), Int32(n_items), Int32(units),
                Int32(o), grid_dim=g, block_dim=ABS_TPB)
        elif stage == ST_MINMAX:
            ctx.enqueue_function[abs_minmax_kernel[M]](
                order, _dp(self.yq), _dp(self.wq), _dp(self.codes), _dp(self.x), _dp(self.yv), _dp(self.nbins),
                _dp(self.nodes), _dp(self.bounds), _dp(self.node_cols), _dp(self.items), _dp(self.cells),
                _dp(self.thr), _dp(self.best), _dp(self.cst), _dp(self.plan), _dp(self.no_la), _dp(self.no_lb),
                _dp(self.mm), _dp(self.no_ia), _dp(self.no_ib), _dp(self.no_ic), Int32(n_items), Int32(units),
                Int32(o), grid_dim=g, block_dim=ABS_TPB)
        elif stage == ST_DRAW:
            ctx.enqueue_function[abs_draw_kernel[M]](
                order, _dp(self.yq), _dp(self.wq), _dp(self.codes), _dp(self.x), _dp(self.yv), _dp(self.nbins),
                _dp(self.nodes), _dp(self.bounds), _dp(self.node_cols), _dp(self.items), _dp(self.cells),
                _dp(self.thr), _dp(self.best), _dp(self.cst), _dp(self.plan), _dp(self.no_la), _dp(self.no_lb),
                _dp(self.mm), _dp(self.no_ia), _dp(self.no_ib), _dp(self.no_ic), Int32(n_items), Int32(units),
                Int32(o), grid_dim=g, block_dim=ABS_TPB)
        elif stage == ST_BIN:
            ctx.enqueue_function[abs_bin_kernel[M]](
                order, _dp(self.yq), _dp(self.wq), _dp(self.codes), _dp(self.x), _dp(self.yv), _dp(self.nbins),
                _dp(self.nodes), _dp(self.bounds), _dp(self.node_cols), _dp(self.items), _dp(self.cells),
                _dp(self.thr), _dp(self.best), _dp(self.cst), _dp(self.plan), _dp(self.cand), _dp(self.no_lb),
                _dp(self.no_fa), _dp(self.no_ia), _dp(self.no_ib), _dp(self.no_ic), Int32(n_items), Int32(units),
                Int32(o), grid_dim=g, block_dim=ABS_TPB)
        elif stage == ST_COL:
            ctx.enqueue_function[abs_col_kernel[M]](
                order, _dp(self.yq), _dp(self.wq), _dp(self.codes), _dp(self.x), _dp(self.yv), _dp(self.nbins),
                _dp(self.nodes), _dp(self.bounds), _dp(self.node_cols), _dp(self.items), _dp(self.cells),
                _dp(self.thr), _dp(self.best), _dp(self.cst), _dp(self.plan), _dp(self.cand), _dp(self.colbest),
                _dp(self.no_fa), _dp(self.no_ia), _dp(self.no_ib), _dp(self.no_ic), Int32(n_items), Int32(units),
                Int32(o), grid_dim=g, block_dim=ABS_TPB)
        elif stage == ST_MERGE:
            ctx.enqueue_function[abs_merge_kernel](
                order, _dp(self.yq), _dp(self.wq), _dp(self.codes), _dp(self.x), _dp(self.yv), _dp(self.nbins),
                _dp(self.nodes), _dp(self.bounds), _dp(self.node_cols), _dp(self.items), _dp(self.cells),
                _dp(self.thr), _dp(self.best), _dp(self.cst), _dp(self.plan), _dp(self.no_la), _dp(self.colbest),
                _dp(self.no_fa), _dp(self.no_ia), _dp(self.no_ib), _dp(self.no_ic), Int32(n_items), Int32(units),
                Int32(o), grid_dim=g, block_dim=ABS_TPB)
        elif stage == ST_DETAIL:
            ctx.enqueue_function[abs_detail_kernel[M]](
                order, _dp(self.yq), _dp(self.wq), _dp(self.codes), _dp(self.x), _dp(self.yv), _dp(self.nbins),
                _dp(self.nodes), _dp(self.bounds), _dp(self.node_cols), _dp(self.items), _dp(self.cells),
                _dp(self.thr), _dp(self.best), _dp(self.cst), _dp(self.plan), _dp(self.det), _dp(self.no_lb),
                _dp(self.no_fa), _dp(self.no_ia), _dp(self.no_ib), _dp(self.no_ic), Int32(n_items), Int32(units),
                Int32(o), grid_dim=g, block_dim=ABS_TPB)
        elif stage == ST_FLAG:
            ctx.enqueue_function[abs_flag_kernel[M]](
                order, _dp(self.yq), _dp(self.wq), _dp(self.codes), _dp(self.x), _dp(self.yv), _dp(self.nbins),
                _dp(self.nodes), _dp(self.bounds), _dp(self.node_cols), _dp(self.items), _dp(self.cells),
                _dp(self.thr), _dp(self.best), _dp(self.cst), _dp(self.plan), _dp(self.no_la), _dp(self.no_lb),
                _dp(self.no_fa), _dp(self.pnodes), _dp(self.flags), _dp(self.no_ic), Int32(n_items), Int32(units),
                Int32(o), grid_dim=g, block_dim=ABS_TPB)
        else:
            ctx.enqueue_function[abs_scatter_kernel](
                order, _dp(self.yq), _dp(self.wq), _dp(self.codes), _dp(self.x), _dp(self.yv), _dp(self.nbins),
                _dp(self.nodes), _dp(self.bounds), _dp(self.node_cols), _dp(self.items), _dp(self.cells),
                _dp(self.thr), _dp(self.best), _dp(self.cst), _dp(self.plan), _dp(self.no_la), _dp(self.no_lb),
                _dp(self.no_fa), _dp(self.pnodes), _dp(self.flags), other, Int32(n_items), Int32(units), Int32(o),
                grid_dim=g, block_dim=ABS_TPB)

    def _arrange(mut self, ctx: DeviceContext) raises:
        """Each tree's draw in ascending target order, an output at a time: the (target key, slot) pairs sorted by a
        stable radix sort, then (more than one tree) by their tree, so a tree's run is ascending with ties in the
        draw's order; the slots' rows into the arrangement."""
        var sampled = self.grower.params.sampled
        var n_out = self.grower.params.n_out
        var slots = self.slots
        var trees = slots // max(sampled, 1)
        for o in range(n_out):  # driver-loop: over the outputs
            ctx.enqueue_function[abs_sort_key_kernel](
                _dp(self.drawn), _dp(self.yv), _dp(self.keys), _dp(self.values), Int32(slots), Int32(o), Int32(n_out),
                grid_dim=_grid(slots), block_dim=ABS_TPB)
            stable_radix_sort_pairs_u32(ctx, slots, 32, self.keys, self.values, self.keys2, self.values2,
                                        self.counts, self.bsum)
            if trees > 1:
                ctx.enqueue_function[abs_tree_key_kernel](_dp(self.values), _dp(self.keys), Int32(slots),
                                                          Int32(sampled), grid_dim=_grid(slots), block_dim=ABS_TPB)
                stable_radix_sort_pairs_u32(ctx, slots, max(key_bits_for(trees - 1), 1), self.keys, self.values,
                                            self.keys2, self.values2, self.counts, self.bsum)
            ctx.enqueue_function[abs_place_kernel](_dp(self.drawn), _dp(self.values), _dp(self.order_a), Int32(slots),
                                                   Int32(o), Int32(slots), grid_dim=_grid(slots), block_dim=ABS_TPB)
        ctx.synchronize()
        self.flipped = False

    def _level_tables(mut self, ctx: DeviceContext) raises:
        """The pending nodes' tables as the grower planned them, uploaded. The buffers of the level before are done: every
        caller comes from a wait (`_arrange`'s, the details' read-back or `_partition`'s)."""
        self.nodes = _up[DType.int32](ctx, self.grower.nodes)
        self.bounds = _up[DType.float32](ctx, self.grower.bounds)
        self.node_cols = _up[DType.int32](ctx, self.grower.node_cols)

    def _fill[M: Bool](mut self, ctx: DeviceContext) raises:
        """The round's cells: the leaf blocks, the super blocks, the nodes."""
        var n_items = self.grower.n_items()
        if self.grower.u1 == 0:
            return
        self._launch[M](ctx, ST_FILL, n_items, self.grower.u1, 0)
        self._launch[M](ctx, ST_SUPER, n_items, self.grower.u2, 0)
        self._launch[M](ctx, ST_NODE, n_items, self.grower.u3, 0)

    def _details[M: Bool](mut self, ctx: DeviceContext, mode: Int) raises:
        """The pending nodes' detail words (of their chosen splits, or of the nodes themselves), a round at a time,
        then read back: the one download of the pass."""
        var pending = len(self.grower.pending)
        var words = max(pending * self.grower.detail_width(), 1)
        _grow[DType.int64](ctx, self.det, words)  # (every pending node has an item, which writes what is read of its words)
        self.grower.start_items()
        while self.grower.plan_items(mode):  # driver-loop: over the launch rounds
            self.items = _up[DType.int32](ctx, self.grower.items)
            _grow[DType.int64](ctx, self.cells, self.grower.round_cells * ABS_CELL)
            self._fill[M](ctx)
            self._launch[M](ctx, ST_DETAIL, self.grower.n_items(), self.grower.n_items(), 0)
            # (no wait here: the next round's upload waits before its items take the old ones' place, and the download
            # below waits for the last round)
        self.grower.det = transfer_download_list[DType.int64](ctx, self.det, words)  # waits inside

    def _candidates[M: Bool](mut self, ctx: DeviceContext) raises:
        """The pending nodes' best splits among their round's columns into `best`, a round of items at a time."""
        var pending = len(self.grower.pending)
        var none = List[Int64](length=max(pending, 1) * ABS_BEST, fill=Int64(0))
        for f in range(pending):  # driver-loop: over the level's nodes (no split yet)
            none[f * ABS_BEST] = Int64(-1)
        self.best = _up[DType.int64](ctx, none)  # (waits inside: the queue does not read the list after it)
        var random = self.grower.params.random
        var wide = self.grower.candidate_words()
        self.grower.start_items()
        while self.grower.plan_items(ABS_MODE_CAND):  # driver-loop: over the launch rounds
            var n_items = self.grower.n_items()
            var u1 = self.grower.u1
            var u3 = self.grower.u3
            var u4 = self.grower.u4
            self.items = _up[DType.int32](ctx, self.grower.items)
            _grow[DType.int64](ctx, self.cells, self.grower.round_cells * ABS_CELL)
            _grow[DType.int64](ctx, self.cand, u4 * wide)
            _grow[DType.int64](ctx, self.colbest, 2 * u3)
            if random:
                _grow[DType.float32](ctx, self.thr, u3)
                _grow[DType.float32](ctx, self.mm, 2 * u1)
                self._launch[M](ctx, ST_MINMAX, n_items, u1, 0)
                self._launch[M](ctx, ST_DRAW, n_items, u3, 0)
            self._fill[M](ctx)
            self._launch[M](ctx, ST_BIN, n_items, u4 * wide, 0)
            self._launch[M](ctx, ST_COL, n_items, u3, 0)
            self._launch[M](ctx, ST_MERGE, n_items, n_items, 0)
            # (no wait here: the next round's upload, or that of the details' first round, waits before a buffer goes)

    def _partition[M: Bool](mut self, ctx: DeviceContext) raises:
        """The level's split nodes' rows to their children's runs in the other copy of the arrangement, both sides in
        their old order: an output at a time the left flags, their exclusive scan and the scatter."""
        var n_out = self.grower.params.n_out
        var count = self.grower.n_pnodes()
        var units = self.grower.part_units
        self.pnodes = _up[DType.int32](ctx, self.grower.pnodes)
        for o in range(n_out):  # driver-loop: over the outputs
            ctx.enqueue_memset(self.flags, Int32(0))
            self._launch[M](ctx, ST_FLAG, count, units, o)
            frs_exclusive_scan(ctx, self.flags, self.slots + 1, self.fsum)
            self._launch[M](ctx, ST_SCATTER, count, units, o)
        ctx.synchronize()
        self.flipped = not self.flipped

    def grow_group(mut self, ctx: DeviceContext) raises:
        """The group's trees grown level by level, by the form of the search the fit's X asks for (one test a group)."""
        if self.grower.params.missing:
            self._grow_trees[True](ctx)
        else:
            self._grow_trees[False](ctx)

    def _grow_trees[M: Bool](mut self, ctx: DeviceContext) raises:
        """`grow_group`'s sequence, the one the CPU column runs. M: X holds a NaN."""
        self._arrange(ctx)
        self._level_tables(ctx)
        self._details[M](ctx, ABS_MODE_SELF)
        self.grower.take_roots()
        while self.grower.open_level():  # driver-loop: over the levels
            var more = True
            while more:  # driver-loop: over the column rounds of the level's nodes
                self._level_tables(ctx)
                self._candidates[M](ctx)
                self._details[M](ctx, ABS_MODE_WINNER)
                more = self.grower.take_splits[M]()
            if self.grower.n_pnodes() > 0:
                self._partition[M](ctx)
        self.grower.end_group[M]()

    def finish(mut self) -> AbsForest:
        """The fitted forest, moved out (the fit holds an empty one after)."""
        var done = AbsForest(self.grower.params.n_out)
        swap(done, self.grower.forest)
        return done^
